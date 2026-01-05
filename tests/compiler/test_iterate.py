"""Fixed-count iterations (torchcad/compiler/macros/iterate.py, torchcad/compiler/frontend/iterate_region.py): rolled vs unrolled tapes vs eager.

Test program: closest point on the parabola y = a x^2 (a = param) to the point (p0, p1)
by 4 marked Newton steps (fixed_iterations) on the tape (no detach), then the distance. Its gradient goes through the
loop (iterate_grad); the detached variant gives the envelope gradient (no iterate_grad).
Rule: rolled == unrolled bit for bit (forward and gradient); vs eager: report bits, require parity.
"""

from collections.abc import Callable

import pytest
import torch
from torch import Tensor

from torchcad.compiler import interp
from torchcad.compiler.ad import forward, point_seeds, reverse
from torchcad.compiler.backends.cuda import runtime as runtime_cuda
from torchcad.compiler.frontend import iterate_detect
from torchcad.compiler.frontend.lower import lower_fn
from torchcad.compiler.ir import Tape
from torchcad.utils.iteration import fixed_iterations

needs_cuda = pytest.mark.cuda
RUNS: dict[str, Callable[[Tape, Tensor, Tensor], dict[str, Tensor]]] = {
    "interp": interp.run,
    "cuda": runtime_cuda.run,
}
N_STEPS = 4


def count(tape: Tape, op: str) -> int:
    """Number of instructions with this op."""
    return sum(ins.op == op for ins in tape.instrs)


def parabola(detach: bool, device: str = "cuda"):
    """fn(points, params) -> {"field": distance to y = a x^2 in the (x, y) plane}, and default params on a device."""

    def fn(points: Tensor, values: dict[str, Tensor]) -> dict[str, Tensor]:
        a = values["a"]  # [B, 1]
        px, py = points[:, 0].unsqueeze(0), points[:, 1].unsqueeze(0)  # [1, N]

        def step(x: Tensor) -> tuple[Tensor]:
            r = a * x * x - py
            d = 2.0 * a * x
            g = (x - px) + r * d
            gp = 1.0 + d * d + r * (2.0 * a)
            return ((x - g / gp.clamp(min=1e-3)).clamp(-3.0, 3.0),)

        (x,) = fixed_iterations(
            step, (px.clamp(-3.0, 3.0),), N_STEPS
        )  # marked: rolled into one iterate
        if detach:
            x = x.detach()
        dx, dy = x - px, a * x * x - py
        return {"field": torch.sqrt(dx * dx + dy * dy + 1e-30)}

    return fn, {"a": torch.tensor([[0.7]], device=device, dtype=torch.float64)}


def lowered_pair(
    fn, defaults: dict[str, Tensor], dtype: torch.dtype, device: str = "cuda"
) -> tuple[Tape, Tape]:
    """(rolled, unrolled) forward tapes, traced on a device."""
    defaults = {k: v.to(dtype) for k, v in defaults.items()}
    rolled = lower_fn(fn, defaults, device, dtype).tape
    with iterate_detect.unrolled():
        unrolled = lower_fn(fn, defaults, device, dtype).tape
    return rolled, unrolled


def inputs(n: int, dtype: torch.dtype, device: str = "cuda") -> tuple[Tensor, Tensor]:
    """n points in [-2, 2] x [-1, 3] and one design per point (a near 0.7)."""
    g = torch.Generator().manual_seed(0)
    points = torch.rand(n, 3, generator=g, dtype=torch.float64) * torch.tensor(
        [4.0, 4.0, 1.0]
    ) - torch.tensor([2.0, 1.0, 0.0])
    a = 0.7 * (1 + 0.1 * torch.randn(n, 1, generator=g, dtype=torch.float64))
    return points.to(device, dtype), a.to(device, dtype)


def eager_rows(fn, points: Tensor, a: Tensor) -> dict[str, Tensor]:
    """Eager field, d/d point and d/d a, with design m at point m."""
    leaf, pts = a.clone().requires_grad_(True), points.clone().requires_grad_(True)
    field = fn(pts, {"a": leaf})["field"].diagonal()
    field.sum().backward()
    assert pts.grad is not None and leaf.grad is not None
    return (
        {"field": field.detach()}
        | {f"grad_point{i}": pts.grad[:, i] for i in range(3)}
        | {"grad_param0": leaf.grad[:, 0]}
    )


@needs_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("detach", [False, True])
def test_parabola_newton(dtype: torch.dtype, detach: bool) -> None:
    fn, defaults = parabola(detach)
    rolled, unrolled = lowered_pair(fn, defaults, dtype)
    assert count(rolled, "iterate") == 1 and count(unrolled, "iterate") == 0
    body = next(ins.imm for ins in rolled.instrs if ins.op == "iterate")
    print(
        f"\nparabola [{dtype}, detach={detach}]: rolled {len(rolled.instrs)} + {len(body.body.instrs)} body "
        f"({body.n_steps} steps, {body.n_carry} carries, {body.n_inv} invariants), unrolled {len(unrolled.instrs)}",
        end="",
    )
    grad_rolled, grad_unrolled = reverse(rolled, "field"), reverse(unrolled, "field")
    assert count(grad_rolled, "iterate_grad") == (0 if detach else 1)
    points, a = inputs(512, dtype)
    ref = eager_rows(fn, points, a)
    for run_name, run in RUNS.items():
        out_r = {k: v.diagonal() for k, v in run(grad_rolled, points, a).items()}
        out_u = {k: v.diagonal() for k, v in run(grad_unrolled, points, a).items()}
        for name in ref:
            assert torch.equal(out_r[name], out_u[name]), (
                f"{run_name} {name}: rolled != unrolled"
            )
        same = [name for name in ref if torch.equal(ref[name], out_r[name])]
        print(f"\n  {run_name}: bit-identical to eager: {same}", end="")
        assert torch.equal(ref["field"], out_r["field"])
        for name, value in ref.items():
            assert torch.allclose(
                value, out_r[name], rtol=1e-5, atol=1e-6 * value.abs().max().item()
            ), name


@needs_cuda
def test_forward_mode_raises() -> None:
    """Forward mode (ad.forward) through an iterate loop is not implemented: clear error, also behind detach."""
    fn, defaults = parabola(detach=True)
    rolled, _ = lowered_pair(fn, defaults, torch.float64)
    with pytest.raises(NotImplementedError, match="iterate"):
        forward(rolled, point_seeds())
