"""fp64 oracle for fixtures, and error statistics against it.

YAML trees load as fp32 because TorchCAD builds its constants with the torch default dtype
(and a few with an explicit float32). Loading under torch.set_default_dtype(float64) makes
every constant fp64, so a fixture can run end to end in fp64 in eager TorchCAD, with no change
to TorchCAD. Params are passed as explicit tensors (numeric_params), points as given.

Caveat: a few TorchCAD paths hard-code float32 (e.g. bounds in boolean shape pairs). If one
touches the field, run_eager in fp64 raises a dtype error or shows a large error.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from functools import reduce

import torch
from fixture_files import FIXTURES
from torch import Tensor

from torchcad.compiler.program import body_outputs, numeric_params
from torchcad.program import CADProgram

# Body whose field is used per fixture. Missing = union (minimum) of all bodies.
# coldplate3d: the plate box hides the channels in a union, so test the channels body.
FIELD_BODY = {"coldplate3d.yaml": "channels"}


@contextmanager
def default_dtype(dtype: torch.dtype) -> Iterator[None]:
    """Set the torch default dtype inside the block (restored after)."""
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


def load_program(fixture: str, device: str, dtype: torch.dtype) -> CADProgram:
    """Load a fixture with all constants in dtype.

    Args:
        fixture: File name under fixtures/.
        device: Torch device.
        dtype: torch.float32 or torch.float64.

    Returns:
        Program.
    """
    with default_dtype(dtype):
        return CADProgram.load_from_yaml(FIXTURES / fixture, device=device)


def union_field(fixture: str, bodies: dict[str, Tensor]) -> Tensor:
    """[B, N] field of the fixture from its bodies: the FIELD_BODY entry, else the union."""
    body = FIELD_BODY.get(fixture)
    return (
        bodies[body]
        if body is not None
        else reduce(torch.minimum, list(bodies.values()))
    )


def _outputs(fixture: str, call, prog: CADProgram, points: Tensor) -> dict[str, Tensor]:
    """Field and gradients of sum(field) for call(points, **leaves) -> {body: [1, N]}."""
    leaves = {
        k: v.clone().requires_grad_(True)
        for k, v in numeric_params(prog, str(points.device), points.dtype).items()
    }
    pts = points.clone().requires_grad_(True)
    field = union_field(fixture, call(pts, leaves))[0]
    field.sum().backward()
    assert pts.grad is not None
    out = {"field": field.detach(), "grad_points": pts.grad}
    for k, v in leaves.items():
        assert v.grad is not None
        out[f"param {k}"] = v.grad[0]
    return out


def run_eager(fixture: str, prog: CADProgram, points: Tensor) -> dict[str, Tensor]:
    """Eager TorchCAD field and gradients (sum of the field as loss), all in points.dtype.

    Args:
        fixture: Fixture name (see FIELD_BODY).
        prog: Program loaded in points.dtype (load_program).
        points: [N, 3] points.

    Returns:
        "field" [N], "grad_points" [N, 3], and "param <name>" [K]: d sum(field) / d param.
    """
    return _outputs(
        fixture, lambda pts, leaves: body_outputs(prog, pts, leaves), prog, points
    )


def run_tape(fixture: str, prog: CADProgram, points: Tensor) -> dict[str, Tensor]:
    """Same outputs as run_eager, from the tape kernel (compiler.compile, CUDA) and torch autograd.

    Args:
        fixture: Fixture name.
        prog: Program loaded in points.dtype.
        points: [N, 3] CUDA points.

    Returns:
        See run_eager.
    """
    from torchcad import compiler

    fn = compiler.compile(prog, str(points.device), points.dtype)
    return _outputs(fixture, lambda pts, leaves: fn(pts, **leaves), prog, points)


def join_params(out: dict[str, Tensor]) -> dict[str, Tensor]:
    """Outputs of run_eager / run_tape with all param gradients joined into one "grad_params" vector."""
    params = torch.cat([v for k, v in out.items() if k.startswith("param ")])
    return {
        "field": out["field"],
        "grad_points": out["grad_points"],
        "grad_params": params,
    }


def error_stats(ref: Tensor, value: Tensor) -> dict[str, float]:
    """Error of value against the oracle ref (both cast to fp64).

    Args:
        ref: Oracle.
        value: Tensor of the same shape.

    Returns:
        max_abs, p999_abs (99.9 % quantile of |error|), max_rel = max |error| / max |ref|
        (scale-relative: a per-entry relative error is meaningless where ref crosses zero),
        n_diff: number of entries that differ from ref (0 = identical).
    """
    ref, value = ref.double().flatten(), value.double().flatten()
    err = (value - ref).abs()
    p999 = err.kthvalue(max(1, int(0.999 * err.numel()))).values.item()
    return {
        "max_abs": err.max().item(),
        "p999_abs": p999,
        "max_rel": err.max().item() / max(ref.abs().max().item(), 1e-300),
        "n_diff": int((err != 0).sum()),
    }
