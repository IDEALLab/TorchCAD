"""Enclosures (compiler.bounds): |f(p) - v| <= L * r on every box, per op and on whole programs."""

import math
from pathlib import Path

import pytest
import torch
from fixture_files import FIXTURES

from torchcad.compiler import dispatch, interp
from torchcad.compiler.bounds.enclosure import ROUNDING, enclosure
from torchcad.compiler.ir import Tape, TapeBuilder
from torchcad.compiler.macros.loop import Loop
from torchcad.compiler.program import compile_program
from torchcad.program import CADProgram

ROOT = Path(__file__).parents[2]


def one_op_tape(make) -> Tape:
    """Tape f = make(builder, x, y, z) with output "f"."""
    b = TapeBuilder()
    f = make(b, b.point(0), b.point(1), b.point(2))
    b.output("f", f)
    return b.build()


def c(b: TapeBuilder, v: float) -> int:
    return b.const(v)


def loop_tape() -> Tape:
    """min over 3 items of |x - a_i| + y * b_i (loop macro), plus the winner's b through table_at."""
    body = TapeBuilder()
    x, y, a, w = (body.emit("local", imm=s) for s in range(4))
    body.output(
        "f",
        body.emit(
            "add", body.emit("abs", body.emit("sub", x, a)), body.emit("mul", y, w)
        ),
    )
    loop = Loop(body.build(), n_args=2, width=2, table=(0.0, 0.5, 1.0, -0.3, 2.0, 0.1))
    b = TapeBuilder()
    k = b.emit("loop", b.point(0), b.point(1), imm=loop)
    win = b.emit("table_at", b.emit("winner", k), imm=(loop, 1))
    b.output("f", b.emit("add", k, b.emit("mul", win, b.point(2))))
    return b.build()


OPS = {
    "tan": lambda b, x, y, z: b.emit("tan", b.emit("mul", x, c(b, 0.4))),
    "reciprocal": lambda b, x, y, z: b.emit("reciprocal", b.emit("add", x, c(b, 3.0))),
    "pow": lambda b, x, y, z: b.emit("pow", b.emit("add", x, c(b, 2.5)), c(b, 1.7)),
    "pow_scalar": lambda b, x, y, z: b.emit(
        "pow_scalar", b.emit("add", y, c(b, 2.5)), imm=-0.5
    ),
    "lgamma": lambda b, x, y, z: b.emit("lgamma", b.emit("add", x, c(b, 2.2))),
    "dot3": lambda b, x, y, z: b.emit("dot3", x, y, z, y, z, x),
    "cross": lambda b, x, y, z: b.emit("cross", x, y, z, z, c(b, 0.3), x, imm=1.0),
    "softmax3": lambda b, x, y, z: b.emit(
        "softmax3", x, b.emit("mul", y, c(b, 2.0)), z, imm=1
    ),
    "atan2": lambda b, x, y, z: b.emit("atan2", b.emit("add", y, c(b, 2.5)), x),
    "clamp_tensor": lambda b, x, y, z: b.emit(
        "clamp_tensor", x, b.emit("neg", y), b.emit("add", y, c(b, 2.0))
    ),
    "logsumexp": lambda b, x, y, z: b.emit("logsumexp3", x, y, b.emit("neg", z)),
    # disjoint point axes: orthogonal gradients (sum, norm); an interval-valued arg (max) must not use that
    "disjoint_norm": lambda b, x, y, z: b.emit(
        "norm3", b.emit("sub", x, c(b, 0.3)), b.emit("abs", y), z
    ),
    "interval_plus_axis": lambda b, x, y, z: b.emit(
        "add", b.emit("max", x, c(b, 0.2)), b.emit("max", y, c(b, -0.1))
    ),
    "box_sdf": lambda b, x, y, z: b.emit(
        "add",
        b.emit(
            "min",
            b.emit(
                "max",
                b.emit("sub", b.emit("abs", x), c(b, 0.4)),
                b.emit("sub", b.emit("abs", y), c(b, 0.3)),
            ),
            c(b, 0.0),
        ),
        b.emit(
            "norm2",
            b.emit("clamp_min", b.emit("sub", b.emit("abs", x), c(b, 0.4)), imm=0.0),
            b.emit("clamp_min", b.emit("sub", b.emit("abs", y), c(b, 0.3)), imm=0.0),
        ),
    ),
}


def boxes(n: int, radius: float, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """n box centres in [-1, 1]^3 and, per box, 64 sample points inside (cube of half-diagonal radius)."""
    gen = torch.Generator().manual_seed(seed)
    centres = 2 * torch.rand(n, 3, generator=gen, dtype=torch.float64) - 1
    half_side = radius / math.sqrt(3)
    samples = centres[:, None] + half_side * (
        2 * torch.rand(n, 64, 3, generator=gen, dtype=torch.float64) - 1
    )
    return centres, samples


def check(
    tape: Tape,
    centres: torch.Tensor,
    samples: torch.Tensor,
    radius: float,
    params: torch.Tensor,
) -> float:
    """Assert the enclosure holds on every box; return the mean bound width over the true range."""
    bound, _ = enclosure(tape)
    n = centres.shape[0]
    r = torch.full((params.shape[0], n), radius, dtype=centres.dtype)
    out = interp.run(bound, centres, params, local=[r])
    v, L = out["v"][0], out["L"][0]
    f = interp.run(tape, samples.reshape(-1, 3), params)["f"][0].reshape(n, -1)
    finite = torch.isfinite(f).all(1)
    gap = (f - v[:, None]).abs().amax(1)
    ok = ~finite | (gap <= L * radius * (1 + ROUNDING) + 1e-12)
    assert ok.all(), (
        f"{int((~ok).sum())} of {n} boxes violated (worst gap {gap[~ok].max():.3g})"
    )
    spread = (f.amax(1) - f.amin(1)).clamp(min=1e-12)
    tight = torch.isfinite(L) & finite
    return (
        float((2 * L[tight] * radius / spread[tight]).mean())
        if tight.any()
        else math.inf
    )


@pytest.mark.parametrize("op", sorted(OPS))
@pytest.mark.parametrize("radius", [0.02, 0.3])
def test_op_rule_encloses(op: str, radius: float) -> None:
    centres, samples = boxes(400, radius, seed=hash(op) % 1000)
    check(
        one_op_tape(OPS[op]),
        centres,
        samples,
        radius,
        torch.zeros(1, 0, dtype=torch.float64),
    )


@pytest.mark.parametrize("radius", [0.02, 0.3])
def test_clamp_bounds_a_value_without_a_bound(radius: float) -> None:
    """clamp(1 / x, y - 1, y + 1): finite and sound also on boxes that contain the pole."""
    tape = one_op_tape(
        lambda b, x, y, z: b.emit(
            "clamp_tensor",
            b.emit("reciprocal", x),
            b.emit("sub", y, c(b, 1.0)),
            b.emit("add", y, c(b, 1.0)),
        )
    )
    centres, samples = boxes(400, radius, seed=3)
    params = torch.zeros(1, 0, dtype=torch.float64)
    check(tape, centres, samples, radius, params)
    r = torch.full((1, 400), radius, dtype=torch.float64)
    L = interp.run(enclosure(tape)[0], centres, params, local=[r])["L"]
    assert (L * radius <= 1 + radius + 1e-12).all()


CUBE = {"cube": {"type": "box", "size": [1.2, 1.0, 0.8], "center": [0, 0, 0]}}
BOSS = {
    "plate": {"type": "box", "size": [1.4, 1.2, 0.4], "center": [0, 0, -0.2]},
    "disk": {"type": "circle", "radius": 0.3, "center": [0, 0], "plane": "xy"},
    "boss": {"type": "extrude", "shape": "disk", "axis": "z", "min": -0.4, "max": 0.6},
    "bracket": {"type": "union", "shapes": ["plate", "boss"]},
}
FILLETS = {  # shapes, the sharp one, edges, smallest part of the boxes that must be pruned
    "one edge": (CUBE, "cube", [["top", "right"]], 0.93),
    "two kinds of edges": (
        BOSS,
        "bracket",
        [["plate/top", "disk"], ["boss/end", "disk"]],
        0.8,
    ),
}


@pytest.mark.parametrize("name", FILLETS)
def test_fillet_can_be_pruned(name: str) -> None:
    """The enclosure of a filleted body is sound, and away from the edge as good as that of the sharp body."""
    shapes, sharp, edges, smallest = FILLETS[name]
    part = {"type": "fillet", "shape": sharp, "edges": edges, "radius": "$r"}
    axis = [-1, 1]
    config = {
        "params": {"r": 0.12},
        "bounds": {"x": axis, "y": axis, "z": axis, "resolution": 32, "batch_size": 1},
        "shapes": {**shapes, "part": part},
        "output": "part",
    }
    prog = CADProgram(config, {"r": torch.tensor([[0.12]], dtype=torch.float64)})
    compiled = compile_program(prog, "cpu", torch.float64)
    ((_, out),) = compiled.lowered.tape.outputs
    b = TapeBuilder.from_tape(compiled.lowered.tape)
    b.output("f", out)
    tape, params = b.build(), compiled.param_buffer()

    n, radius = 3000, math.sqrt(3) / 64
    centres, samples = boxes(n, radius, seed=5)
    r = torch.full((1, n), radius, dtype=torch.float64)
    bound = interp.run(enclosure(tape)[0], centres, params, local=[r])
    v, L = bound["v"][0], bound["L"][0]
    f = interp.run(tape, samples.reshape(-1, 3), params)["f"][0].reshape(n, -1)
    gap = (f - v[:, None]).abs().amax(1)
    bounded = torch.isfinite(L)  # else the box is kept
    assert (gap <= L * radius * (1 + ROUNDING) + 1e-12)[bounded].all()
    assert (v.abs() > L * radius).double().mean() > smallest


def test_distance_to_a_point_is_1_lipschitz() -> None:
    """norm3 of p - c: the args depend on disjoint axes, so L = 1 (not sqrt(3))."""
    bound, _ = enclosure(one_op_tape(OPS["disjoint_norm"]))
    centres = torch.tensor([[0.9, 0.8, 0.7]], dtype=torch.float64)
    out = interp.run(
        bound,
        centres,
        torch.zeros(1, 0, dtype=torch.float64),
        local=[torch.full((1, 1), 0.01, dtype=torch.float64)],
    )
    assert float(out["L"][0, 0]) == pytest.approx(1.0)


@pytest.mark.parametrize("radius", [0.02, 0.3])
def test_loop_and_winner_enclose(radius: float) -> None:
    centres, samples = boxes(400, radius, seed=7)
    check(loop_tape(), centres, samples, radius, torch.zeros(1, 0, dtype=torch.float64))


@pytest.mark.cuda
@pytest.mark.parametrize(
    "path",
    [
        FIXTURES / "lidar_module.yaml",
        FIXTURES / "stingray_uav.yaml",
        ROOT / "tests/programs/aero/yaml/bwb_cst.yaml",
        FIXTURES / "bezier_pods.yaml",
    ],
    ids=["lidar", "stingray", "bwb_cst", "bezier_pods"],
)
def test_program_bounds_hold_on_cuda(path: Path) -> None:
    """Every body of a program: the device enclosure holds at sampled points of random boxes (all levels)."""
    prog = CADProgram.load_from_yaml(path, device="cuda")
    names: list[str | None] = list(prog.body_names)
    field = dispatch.indexed_field(prog, names)
    assert field is not None
    lo, hi = (
        torch.tensor(prog.xyz_min, device="cuda"),
        torch.tensor(prog.xyz_max, device="cuda"),
    )
    extent = float((hi - lo).norm())
    gen = torch.Generator(device="cuda").manual_seed(0)
    for scale in (1 / 16, 1 / 128):
        n, radius = 2000, scale * extent
        centres = lo + (hi - lo) * torch.rand(n, 3, device="cuda", generator=gen)
        slot = torch.randint(
            0, field.slot_body.shape[0], (n,), device="cuda", generator=gen
        )
        v, L = field.bound(centres, slot, torch.full((n,), radius, device="cuda"))
        side = radius / math.sqrt(3)
        samples = centres[:, None] + side * (
            2 * torch.rand(n, 32, 3, device="cuda", generator=gen) - 1
        )
        f = field.value(samples.reshape(-1, 3), slot.repeat_interleave(32)).reshape(
            n, 32
        )
        gap = (f - v[:, None]).abs().amax(1)
        ok = (
            (gap <= L * radius * (1 + ROUNDING) + ROUNDING * extent)
            | torch.isnan(L)
            | torch.isinf(L)
        )
        assert ok.all(), (
            f"scale {scale}: {int((~ok).sum())} boxes violated, worst {float(gap[~ok].max()):.3g}"
        )
