"""Loop-invariant hoisting (passes.split_uniform item tables) on the rolled fixture tapes.

Fixtures with loops, params as tape inputs (lower_fn), 4 designs: cst_airfoil_2d, bezier_surface (control
net and curve mode), coldplate3d. Forward tape and reverse tape (field, d/d point, d/d params).
Rule: hoist on (prologue with item tables + main kernel) gives the same bits as hoist off (single
kernel), on CUDA. Eager parity of the single kernels is tested in test_cst, test_bezier
and test_loop_detect.
"""

from functools import cache, reduce

import pytest
import torch
from fixture_files import FIXTURES
from test_frontend import bounded_points
from torch import Tensor

from torchcad.compiler.ad import reverse
from torchcad.compiler.backends.cuda import runtime as runtime_cuda
from torchcad.compiler.frontend.lower import lower_fn
from torchcad.compiler.ir import Tape
from torchcad.compiler.program import body_outputs, numeric_params
from torchcad.program import CADProgram

NAMES = ["cst_airfoil_2d", "bezier_surface", "bezier_surface_curves", "coldplate3d"]
WITH_TABLES = (
    "cst_airfoil_2d",
    "bezier_surface",
    "bezier_surface_curves",
)  # coldplate: tables printed, not asserted
N_DESIGNS = 4
DEVICES = [pytest.param("cuda", marks=pytest.mark.cuda)]


@cache
def lowered(name: str, device: str) -> tuple[Tape, Tape, Tensor, Tensor]:
    """(forward tape, reverse tape, [B, P] params of 4 perturbed designs, points) of a fixture, traced on a device."""
    prog = CADProgram.load_from_yaml(FIXTURES / f"{name}.yaml", device=device)
    defaults = numeric_params(prog, device, torch.float32)

    def field(points: Tensor, values: dict[str, Tensor]) -> dict[str, Tensor]:
        return {
            "field": reduce(torch.minimum, body_outputs(prog, points, values).values())
        }

    low = lower_fn(field, defaults, device, torch.float32)
    params = torch.cat([defaults[n] for n in low.param_slots], dim=1)
    g = torch.Generator().manual_seed(0)
    params = params * (
        1 + 0.01 * torch.randn(N_DESIGNS, params.shape[1], generator=g).to(params)
    )
    points = bounded_points(prog, device, torch.float32)[:4096]
    return low.tape, reverse(low.tape, "field"), params, points


def same_bits(a: Tensor, b: Tensor) -> bool:
    """Bit-identical (NaN payloads and the sign of zero included)."""
    return a.shape == b.shape and torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("kernel", ["fwd", "grad"])
@pytest.mark.parametrize("name", NAMES)
def test_hoist_loops_same_bits(
    name: str, kernel: str, device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hoist on vs off: every output bit-identical; CST and Bezier get item tables."""
    fwd, grad, params, points = lowered(name, device)
    tape = fwd if kernel == "fwd" else grad
    split = runtime_cuda.split_tape(tape)
    tables = split.tables if split else ()
    print(
        f"\n{name} {kernel} {device}: {len(tables)} item tables, "
        f"{sum(t.size for t in tables)} values per design, {split.n_uniform if split else 0} uniform values"
    )
    if name in WITH_TABLES:
        assert tables
    run = runtime_cuda.run
    monkeypatch.setattr(
        runtime_cuda, "HOIST_MIN_THREADS", 0
    )  # small test call: use the prologue even without tables
    off, on = run(tape, points, params, hoist=False), run(tape, points, params)
    bad = [k for k in off if not same_bits(off[k], on[k])]
    assert not bad, f"{len(bad)} of {len(off)} outputs differ: {bad[:5]}"
