"""Programs with params as tape inputs: one compile, any param values, batched designs, checks.

Reference: eager TorchCAD with the same param tensors (prog.with_params). Needs the
TorchCAD branch with traceable param checks (torchcad.utils.checks).
"""

from functools import reduce

import pytest
import torch
from fixture_files import FIXTURES
from slice_tree import diff_report
from test_frontend import bounded_points

from torchcad.compiler.ad import reverse
from torchcad.compiler.backends.cuda import runtime as runtime_cuda
from torchcad.compiler.frontend.lower import lower_fn
from torchcad.compiler.program import body_outputs, compile_program, numeric_params
from torchcad.program import CADProgram

needs_cuda = pytest.mark.cuda
PROGRAMS = [
    "lidar_module.yaml",
    "roofpod-assembly/assembly_full.yaml",
    "coldplate3d.yaml",
]
N_DESIGNS = 4
# TorchCAD's blend_union takes k as a float, but with_params turns the literal k into a
# [B, 1] tensor, so eager cannot build B > 1 designs: build the reference one design at a time.
ONE_DESIGN_AT_A_TIME = {"coldplate3d.yaml"}


def perturbed(
    defaults: dict[str, torch.Tensor], n_designs: int, scale: float = 0.01
) -> dict[str, torch.Tensor]:
    """n_designs copies of the defaults; designs 1.. get small relative random changes."""
    g = torch.Generator().manual_seed(0)
    values = {}
    for name, value in defaults.items():
        noise = torch.randn(n_designs, value.shape[1], generator=g).to(value) * scale
        noise[0] = 0
        values[name] = value.expand(n_designs, -1) * (1 + noise)
    return values


def eager_bodies(
    fixture: str,
    prog: CADProgram,
    points: torch.Tensor,
    values: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Eager field of every body for B designs (one build per design if needed).

    Args:
        fixture: Fixture name (see ONE_DESIGN_AT_A_TIME).
        prog: Program.
        points: [N, 3].
        values: Param name -> [B, K].

    Returns:
        Body name -> [B, N].
    """
    if fixture not in ONE_DESIGN_AT_A_TIME:
        return body_outputs(prog, points, values)
    n_designs = next(iter(values.values())).shape[0]
    rows = [
        body_outputs(prog, points, {name: v[m : m + 1] for name, v in values.items()})
        for m in range(n_designs)
    ]
    return {name: torch.cat([row[name] for row in rows]) for name in rows[0]}


@needs_cuda
@pytest.mark.parametrize("fixture", PROGRAMS)
def test_batched_designs_match_eager(fixture: str) -> None:
    """One compile; B designs with different params; every body bit-identical to eager."""
    prog = CADProgram.load_from_yaml(FIXTURES / fixture, device="cuda")
    compiled = compile_program(prog, "cuda", torch.float32)
    print(
        f"\n{fixture}: {sum(len(s) for s in compiled.lowered.param_slots.values())} param slots, "
        f"{len(compiled.lowered.tape.instrs)} instructions, "
        f"{0 if compiled.lowered.check_tape is None else len(compiled.lowered.check_tape.outputs)} checks"
    )
    points = bounded_points(prog, "cuda", torch.float32)
    values = perturbed(compiled.defaults, N_DESIGNS)
    out = compiled.run(points, compiled.param_buffer(values))
    ref = eager_bodies(fixture, prog, points, values)
    bad = [
        diff_report(f"{fixture} {name}", ref[name], out[name])
        for name in ref
        if not torch.equal(ref[name], out[name])
    ]
    assert not bad, "\n".join(bad)


@needs_cuda
def test_failing_check_raises_eager_error() -> None:
    """Design 1 has height = 0, so the loft gets min == max: same ValueError as eager TorchCAD."""
    prog = CADProgram.load_from_yaml(FIXTURES / "loft_basic.yaml", device="cuda")
    compiled = compile_program(prog, "cuda", torch.float32)
    height = torch.tensor([[3.0], [0.0]], device="cuda")
    params = compiled.param_buffer({"height": height})
    points = bounded_points(prog, "cuda", torch.float32)
    with pytest.raises(ValueError, match="requires min != max"):
        compiled.run(points, params)


@needs_cuda
@pytest.mark.parametrize(
    ("fixture", "body"),
    # coldplate3d: the plate box hides the channels in a union, so test the channels body.
    [
        ("lidar_module.yaml", None),
        ("loft_basic.yaml", None),
        ("coldplate3d.yaml", "channels"),
    ],
)
def test_param_gradients_match_eager(fixture: str, body: str | None) -> None:
    """d field / d params per point (Jacobian rows) and d field / d point vs eager autograd.

    The field is one body, or the union of all bodies if body is None.
    Point m gets its own design (row m of the params), and only the diagonal of the
    [M, M] field is backpropagated, so eager gives one Jacobian row per point.
    Goal is parity: report bit identity, require closeness.
    """
    prog = CADProgram.load_from_yaml(FIXTURES / fixture, device="cuda")
    defaults = numeric_params(prog, "cuda", torch.float32)

    def field(
        points: torch.Tensor, values: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        bodies = eager_bodies(fixture, prog, points, values)
        return {
            "field": bodies[body]
            if body is not None
            else reduce(torch.minimum, list(bodies.values()))
        }

    lowered = lower_fn(field, defaults, "cuda", torch.float32)
    tape = reverse(lowered.tape, "field")
    n_points = 256
    points = bounded_points(prog, "cuda", torch.float32)[:n_points]
    values = perturbed(defaults, n_points)

    leaves = {
        name: value.clone().requires_grad_(True) for name, value in values.items()
    }
    eager_points = points.clone().requires_grad_(True)
    eager_field = field(eager_points, leaves)["field"].diagonal()
    eager_field.sum().backward()
    assert eager_points.grad is not None

    params = torch.cat([values[name] for name in lowered.param_slots], dim=1)
    out = {
        name: v.diagonal() for name, v in runtime_cuda.run(tape, points, params).items()
    }
    ref = {"field": eager_field.detach()} | {
        f"grad_point{a}": eager_points.grad[:, a] for a in range(3)
    }
    for name, slots in lowered.param_slots.items():
        for j, slot in enumerate(slots):
            grad = leaves[name].grad
            assert grad is not None
            ref[f"grad_param{slot}"] = grad[:, j]
    n_same = sum(torch.equal(ref[k], out[k]) for k in ref)
    worst = max(
        ((ref[k] - out[k]).abs().max() / ref[k].abs().max().clamp_min(1e-30)).item()
        for k in ref
    )
    print(
        f"\n{fixture}: {n_same} of {len(ref)} outputs bit-identical, worst relative diff {worst:.1e}"
    )
    bad = [
        k
        for k in ref
        if not torch.allclose(
            ref[k], out[k], rtol=1e-5, atol=1e-5 * ref[k].abs().max().item()
        )
    ]
    assert not bad, f"not close: {bad[:10]}"
