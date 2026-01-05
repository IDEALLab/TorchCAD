"""Automatic loop detection (torchcad/compiler/frontend/loop_detect.py): frontend tapes with loops vs eager TorchCAD and vs the unrolled tapes.

Rule: forward bit-identical to eager; gradients at parity (bit identity reported, closeness required).
"""

from collections.abc import Callable
from functools import reduce

import pytest
import torch
from capsule_loop import cable_points, make_cable
from fixture_files import FIXTURES
from slice_tree import diff_report
from test_frontend import bounded_points
from torch import Tensor

from torchcad.compiler import interp
from torchcad.compiler.ad import reverse
from torchcad.compiler.backends.cuda import runtime as runtime_cuda
from torchcad.compiler.frontend import loop_detect
from torchcad.compiler.frontend import lower as frontend
from torchcad.compiler.frontend.lower import lower_fn
from torchcad.compiler.ir import Tape
from torchcad.program import CADProgram

needs_cuda = pytest.mark.cuda
RUNS: dict[str, Callable[[Tape, Tensor, Tensor], dict[str, Tensor]]] = {
    "interp": interp.run,
    "cuda": runtime_cuda.run,
}


def n_loops(tape: Tape) -> int:
    """Number of loop instructions in a tape."""
    return sum(ins.op == "loop" for ins in tape.instrs)


def report(label: str, ref: dict[str, Tensor], out: dict[str, Tensor]) -> list[str]:
    """Print bit identity per output; return the outputs that are not close (parity)."""
    bad = []
    for name, value in ref.items():
        got = out[name].reshape(value.shape)
        print(f"\n  {diff_report(f'{label} {name}', value, got)}", end="")
        scale = value.abs().max().item()
        if not torch.allclose(value, got, rtol=1e-5, atol=1e-6 * scale, equal_nan=True):
            bad.append(f"{label} {name}")
    return bad


def assert_equal(label: str, ref: dict[str, Tensor], out: dict[str, Tensor]) -> None:
    """Bit identity per output."""
    bad = [
        diff_report(f"{label} {n}", v, out[n].reshape(v.shape))
        for n, v in ref.items()
        if not torch.equal(v, out[n].reshape(v.shape))
    ]
    assert not bad, "\n".join(bad)


def eager_grads(field, points: Tensor) -> dict[str, Tensor]:
    """Eager field and d field / d point, each [1, N]."""
    points = points.clone().requires_grad_(True)
    value = field(points)
    value.sum().backward()
    assert points.grad is not None
    return {"field": value.detach()} | {
        f"grad_point{a}": points.grad[:, a].unsqueeze(0) for a in range(3)
    }


def coldplate():
    """coldplate3d shapes (plate, channels) and the union field min(plate, channels)."""
    prog = CADProgram.load_from_yaml(FIXTURES / "coldplate3d.yaml", device="cuda")
    shapes = [prog.get_shape(n) for n in prog.body_names]

    def field(p: Tensor) -> Tensor:
        return reduce(torch.minimum, [s(p) for s in shapes])

    return prog, shapes, field


@needs_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_cable_rolls_to_one_loop(dtype: torch.dtype) -> None:
    """One cable_path: one loop of 64 items; forward and winner vs eager, grad = reverse of the unrolled tape."""
    cable = make_cable(64, "cuda", dtype)
    points = cable_points(cable, 20_000, "cuda", dtype)
    params = torch.zeros(1, 0, device="cuda", dtype=dtype)
    tape = frontend.lower({"f": cable}, "cuda", dtype)
    with loop_detect.unrolled():
        unrolled = frontend.lower({"f": cable}, "cuda", dtype)
    assert n_loops(tape) == 1 and n_loops(unrolled) == 0
    loop = next(ins.imm for ins in tape.instrs if ins.op == "loop")
    print(
        f"\ncable [{dtype}]: loop tape {len(tape.instrs)} + {len(loop.body.instrs)} body instr, width {loop.width}, "
        f"unrolled {len(unrolled.instrs)} instr",
        end="",
    )
    for run_name, run in RUNS.items():
        assert_equal(f"fwd {run_name}", {"f": cable(points)}, run(tape, points, params))
        assert_equal(
            f"grad loop vs unrolled {run_name}",
            run(reverse(unrolled, "f"), points, params),
            run(reverse(tape, "f"), points, params),
        )
    ref = eager_grads(cable, points)
    out = runtime_cuda.run(reverse(tape, "f"), points, params)
    assert not report(f"cable grad vs eager [{dtype}]", ref, out | {"field": out["f"]})


@needs_cuda
def test_min_dim_indices_become_winner() -> None:
    """getitem(min.dim, 1) lowers to the loop's winner: same index as eager."""
    cable = make_cable(64, "cuda", torch.float64)
    seg_a = cable.centerline[:, :-1]
    seg_b = cable.centerline[:, 1:]

    def fn(p: Tensor, _: dict) -> dict[str, Tensor]:
        pa = p.unsqueeze(0).unsqueeze(2) - seg_a.unsqueeze(1)
        ba = (seg_b - seg_a).unsqueeze(1)
        h = ((pa * ba).sum(-1) / (ba * ba).sum(-1).clamp(min=1e-12)).clamp(0.0, 1.0)
        dist = (pa - h.unsqueeze(-1) * ba).norm(dim=-1)
        best = dist.min(dim=2)
        return {"f": best.values, "index": best.indices}

    tape = lower_fn(fn, {}, "cuda", torch.float64).tape
    assert n_loops(tape) == 1
    points = cable_points(cable, 20_000, "cuda", torch.float64)
    ref = fn(points, {})
    params = torch.zeros(1, 0, device="cuda", dtype=torch.float64)
    for run_name, run in RUNS.items():
        out = run(tape, points, params)
        assert_equal(
            f"winner {run_name}", {"f": ref["f"], "index": ref["index"].double()}, out
        )


@needs_cuda
def test_few_items_stay_unrolled() -> None:
    cable = make_cable(loop_detect.MIN_ITEMS - 1, "cuda", torch.float32)
    assert n_loops(frontend.lower({"f": cable}, "cuda", torch.float32)) == 0


@needs_cuda
def test_coldplate_forward_loops() -> None:
    """coldplate3d, both bodies: 7 cable loops; forward bit-identical to eager (interp and CUDA)."""
    prog, shapes, _ = coldplate()
    named = dict(zip(prog.body_names, shapes))
    tape = frontend.lower(named, "cuda", torch.float32)
    print(
        f"\ncoldplate3d: {n_loops(tape)} loops, {len(tape.instrs)} outer instr", end=""
    )
    assert n_loops(tape) == 7
    points = bounded_points(prog, "cuda", torch.float32)
    params = torch.zeros(1, 0, device="cuda")
    ref = {name: s(points) for name, s in named.items()}
    for run_name, run in RUNS.items():
        assert_equal(f"coldplate fwd {run_name}", ref, run(tape, points, params))


@needs_cuda
@pytest.mark.parametrize("which", ["union", "channels"])
def test_coldplate_grad_loops(which: str) -> None:
    """Reverse tape (with loops) vs eager and vs the unrolled reverse.

    union = min(plate, channels): the plate wins at most points. channels alone: every
    point differentiates the 7 cables (smooth union) at their winning segments.
    """
    prog, shapes, union = coldplate()
    field = union if which == "union" else shapes[1]
    points = bounded_points(prog, "cuda", torch.float32)
    params = torch.zeros(1, 0, device="cuda")
    ref = eager_grads(field, points)
    tape = reverse(frontend.lower({"field": field}, "cuda", torch.float32), "field")
    with loop_detect.unrolled():
        unrolled = reverse(
            frontend.lower({"field": field}, "cuda", torch.float32), "field"
        )
    assert n_loops(tape) == 7
    outs = {
        "loop reverse cuda": runtime_cuda.run(tape, points, params),
        "loop reverse interp": interp.run(tape, points, params),
        "unrolled reverse cuda": runtime_cuda.run(unrolled, points, params),
    }
    bad = []
    for label, out in outs.items():
        assert torch.equal(ref["field"], out["field"]), label
        bad += report(f"coldplate {which} {label} vs eager", ref, out)
    report(
        f"coldplate {which} loop reverse vs unrolled reverse",
        outs["unrolled reverse cuda"],
        outs["loop reverse cuda"],
    )
    assert not bad, bad


def two_span_field(dtype: torch.dtype):
    """Params-mode test field: min over 32 balls on a polyline through 3 knots (param [B, 9]) minus radius ([B, 1]).

    Balls 0..15 lie between knots 0 and 1, balls 16..31 between knots 1 and 2: the item
    values depend on params, and the two halves read different params (two runs, two loops).
    """
    weights = [i / 16 for i in range(16)]

    def fn(points: Tensor, values: dict[str, Tensor]) -> dict[str, Tensor]:
        knots, radius = values["knots"], values["radius"]
        w = torch.tensor(weights, dtype=dtype, device=points.device).unsqueeze(
            -1
        )  # [16, 1]
        p0, p1, p2 = knots[:, 0:3], knots[:, 3:6], knots[:, 6:9]  # [B, 3]
        first = (1 - w) * p0.unsqueeze(1) + w * p1.unsqueeze(1)  # [B, 16, 3]
        second = (1 - w) * p1.unsqueeze(1) + w * p2.unsqueeze(1)
        centers = torch.cat([first, second], dim=1)  # [B, 32, 3]
        dist = (points.unsqueeze(0).unsqueeze(2) - centers.unsqueeze(1)).norm(
            dim=-1
        ) - radius.unsqueeze(-1)
        return {"field": dist.min(dim=2).values}  # [B, N]

    defaults = {
        "knots": torch.tensor(
            [[0.0, 0.0, 0.0, 5.0, 2.0, 1.0, 10.0, 0.0, 2.0]], device="cuda", dtype=dtype
        ),
        "radius": torch.tensor([[0.5]], device="cuda", dtype=dtype),
    }
    return fn, defaults


@needs_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_param_dependent_items(dtype: torch.dtype) -> None:
    """Params as inputs: item values computed in the body per thread; one design per point (Jacobian rows)."""
    fn, defaults = two_span_field(dtype)
    lowered = lower_fn(fn, defaults, "cuda", dtype)
    assert n_loops(lowered.tape) == 2
    n = 256
    g = torch.Generator().manual_seed(0)
    points = (
        torch.rand(n, 3, generator=g, dtype=torch.float64)
        * torch.tensor([14.0, 8.0, 6.0])
        - 2
    ).to("cuda", dtype)
    values = {
        k: v.expand(n, -1)
        * (
            1
            + 0.05 * torch.randn(n, v.shape[1], generator=g, dtype=torch.float64).to(v)
        )
        for k, v in defaults.items()
    }

    leaves = {k: v.clone().requires_grad_(True) for k, v in values.items()}
    eager_points = points.clone().requires_grad_(True)
    eager = fn(eager_points, leaves)["field"].diagonal()
    eager.sum().backward()
    assert eager_points.grad is not None
    ref = {"field": eager.detach()} | {
        f"grad_point{a}": eager_points.grad[:, a] for a in range(3)
    }
    for name, slots in lowered.param_slots.items():
        for j, slot in enumerate(slots):
            grad = leaves[name].grad
            assert grad is not None
            ref[f"grad_param{slot}"] = grad[:, j]

    params = torch.cat([values[name] for name in lowered.param_slots], dim=1)
    tape = reverse(lowered.tape, "field")
    bad = []
    for run_name, run in RUNS.items():
        out = {k: v.diagonal() for k, v in run(tape, points, params).items()}
        assert torch.equal(ref["field"], out["field"]), run_name
        bad += report(f"two spans {run_name} [{dtype}]", ref, out)
    assert not bad, bad
