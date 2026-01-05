"""prog.evaluate_interferences and the interference metric (torchcad/constraints/interference.py): parity with the
overlap lab, touch, onset, clearance, thin walls, symmetry, continuity, and the YAML API (errors, dtype, batch)."""

import math

import numpy as np
import pytest
import torch

from torchcad.constraints import Residual
from torchcad.constraints.interference import interference
from torchcad.core import Shape
from torchcad.program import CADProgram

F64 = torch.float64
BOUNDS = ([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])

# overlap-lab-3d-exact olab3d/exact_overlap.py (kkt5 term 2 slope + one curvature per field, 2026-11-26), float64 on
# the Mac: value and the slope to body b's center. Made by the lab on the scenes of lab_scene().
LAB = {
    "point": (
        1.5259643254392268e-09,
        [-3.693914116605003e-11, 1.8324038183088146e-11, -1.5262779466882793e-05],
    ),
    "face_tilted": (
        1.6514231152815329e-06,
        [1.6879723834183383e-05, 1.1023668313680577e-06, -0.00023332347709818216],
    ),
    "deep_clearance": (
        0.0002682670217457513,
        [1.061474937855878e-06, -2.8179009068765045e-06, -0.007660005413188312],
    ),
    "slab_pierced": (
        0.00012477542980772772,
        [8.209685683500526e-07, 2.7252963306303975e-06, -0.0005061320915260166],
    ),
}


def sphere(center, r):
    return lambda p: (p - center).norm(dim=-1) - r


def box(half, center, w=0.0):
    """Box rotated by w about y."""
    ct, st = math.cos(w), math.sin(w)
    R = torch.tensor([[ct, 0, st], [0, 1, 0], [-st, 0, ct]], dtype=F64)
    h = torch.tensor(half, dtype=F64)

    def f(p):
        q = ((p - center) @ R).abs() - h
        return q.clamp(min=0).norm(dim=-1) + q.amax(-1).clamp(max=0)

    return f


def plane(p):
    return p[..., 2]


def lab_scene(name):
    """(a, b as a function of its center, center, resolution, clearance)."""
    return {
        "point": (
            plane,
            lambda c: sphere(c, 0.3),
            (0.021, -0.017, 0.3 - 1e-4),
            64,
            0.0,
        ),
        "face_tilted": (
            plane,
            lambda c: box((0.2, 0.15, 0.15), c, 0.1),
            (0.021, -0.017, 0.15 - 1e-3),
            64,
            0.0,
        ),
        "deep_clearance": (
            plane,
            lambda c: sphere(c, 0.3),
            (0.013, 0.007, 0.2),
            32,
            0.02,
        ),
        "slab_pierced": (
            lambda p: p[..., 2].abs() - 0.02,
            lambda c: box((0.2, 0.2, 0.4), c),
            (0.011, 0.007, 0.3),
            64,
            0.0,
        ),
    }[name]


def run(a, b, res=64, c=0.0):
    return interference(Shape(a), Shape(b), BOUNDS, c, resolution=res, dtype=F64)


def value(a, b, res=64, c=0.0):
    return float(run(a, b, res, c).value)


# ---- parity with the lab ----


@pytest.mark.parametrize("name", list(LAB))
def test_matches_the_lab(name):
    a, make_b, center, res, c = lab_scene(name)
    center = torch.tensor(center, dtype=F64, requires_grad=True)
    result = run(a, lambda p: make_b(center)(p), res, c)
    (slope,) = torch.autograd.grad(result.value.sum(), center)
    want, want_slope = LAB[name]
    assert abs(float(result.value) - want) <= 1e-12 * abs(want)
    assert torch.allclose(
        slope, torch.tensor(want_slope, dtype=F64), rtol=1e-9, atol=1e-15
    )


# ---- touch, onset, clearance ----


@pytest.mark.parametrize("kind", ["point", "face"])
def test_exactly_zero_at_touch_and_apart(kind):
    """Dyadic poses (exact in float): touching and apart read exactly 0 (resolution 128, as the lab test)."""
    for gap in (0.0, 2.0**-10, 2.0**-4):
        if kind == "point":
            b = sphere(torch.tensor([2.0**-6, 2.0**-7, 0.25 + gap], dtype=F64), 0.25)
        else:
            b = box(
                (0.25, 0.125, 0.125),
                torch.tensor([2.0**-6, 2.0**-7, 0.125 + gap], dtype=F64),
            )
        assert value(plane, b, res=128) == 0.0, gap


@pytest.mark.parametrize("kind", ["point", "face"])
def test_linear_onset(kind):
    """depth / delta stays near 1/2 .. 1/3 from delta 1e-6 to 1e-2 (the value starts linear, not with a power)."""
    ratios = []
    for delta in (1e-6, 1e-4, 1e-2):
        if kind == "point":
            b = sphere(torch.tensor([0.021, -0.017, 0.3 - delta], dtype=F64), 0.3)
        else:
            b = box(
                (0.2, 0.15, 0.15),
                torch.tensor([0.021, -0.017, 0.15 - delta], dtype=F64),
            )
        ratios.append(float(run(plane, b).depth) / delta)
    assert 0.25 < min(ratios) and max(ratios) < 0.55, ratios


def test_clearance_shifts_the_level():
    """c > 0: clear at a gap >= c, positive below."""
    c = 0.01
    above = sphere(torch.tensor([0.021, -0.017, 0.3 + c + 1e-4], dtype=F64), 0.3)
    below = sphere(torch.tensor([0.021, -0.017, 0.3 + c - 1e-4], dtype=F64), 0.3)
    assert value(plane, above, c=c) == 0.0
    assert value(plane, below, c=c) > 0.0


# ---- thin walls, symmetry, continuity ----


def test_thin_wall_pierced_deep_keeps_a_restoring_slope():
    """A box pushed through a thin slab (0.04) ever deeper: the value keeps growing and the slope keeps its sign (the
    tanh weighting; a plain harmonic mean goes flat here)."""
    values, slopes = [], []
    for depth in (0.04, 0.08, 0.16):
        z = torch.tensor(0.02 + 0.4 - depth, dtype=F64, requires_grad=True)
        center = torch.stack(
            [torch.tensor(0.011, dtype=F64), torch.tensor(0.007, dtype=F64), z]
        )
        result = run(lambda p: p[..., 2].abs() - 0.02, box((0.2, 0.2, 0.4), center))
        (slope,) = torch.autograd.grad(result.value.sum(), z)
        values.append(float(result.value))
        slopes.append(float(slope))
    assert values[0] < values[1] < values[2], values
    assert all(s < -1e-4 for s in slopes), slopes


def test_symmetric_in_a_and_b():
    a = sphere(torch.tensor([0.013, 0.007, -0.1], dtype=F64), 0.3)
    b = box((0.2, 0.15, 0.15), torch.tensor([0.021, -0.017, 0.3], dtype=F64), 0.2)
    assert value(a, b) == pytest.approx(value(b, a), rel=1e-12)


def test_sliding_across_cells_is_continuous():
    """Point contact (delta 1e-4) slid over 2 cells in 21 steps: no jumps (largest step < 4x the median)."""
    cell = 2 / 64
    values = [
        value(
            plane,
            sphere(torch.tensor([k * cell / 10, 0.0037, 0.3 - 1e-4], dtype=F64), 0.3),
        )
        for k in range(21)
    ]
    steps = np.abs(np.diff(values))
    assert steps.max() < 4 * np.median(steps), (steps.max(), np.median(steps))


# ---- term 2 slope at kinks (from the lab's tests) ----


def rotation(axis, angle):
    k = torch.tensor(axis, dtype=F64)
    k = k / k.norm()
    K = torch.tensor([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], dtype=F64)
    return torch.eye(3, dtype=F64) + math.sin(angle) * K + (1 - math.cos(angle)) * K @ K


def corner_into_floor(kind, delta, tz):
    """A ground box with its top face exactly on z = 0 and a box from above, its lowest edge or vertex delta
    into it (tz: a [1] z offset of the upper box)."""
    R = {
        "edge": rotation((1.0, 0.0, 0.0), math.pi / 4),
        "vertex": rotation((1.0, -1.0, 0.0), math.acos(1 / math.sqrt(3))),
    }[kind]
    half = torch.tensor((0.2, 0.15, 0.1), dtype=F64)
    lowest = float((R[2].abs() * half).sum())
    center = torch.stack(
        [
            torch.tensor(0.021, dtype=F64),
            torch.tensor(-0.017, dtype=F64),
            lowest - delta + tz[0],
        ]
    )

    def upper(p):
        q = ((p - center) @ R).abs() - half
        return q.clamp(min=0).norm(dim=-1) + q.amax(-1).clamp(max=0)

    ground = box((0.5, 0.5, 0.25), torch.tensor([0.013, 0.007, -0.25], dtype=F64))
    return ground, upper


def test_cell_grad_does_not_depend_on_other_cells():
    """A box edge 1e-4 into a box face, alone and batched with a vertex 1e-6 in (more search steps): the edge
    design's term2 and its slope stay the same (a cell that stops keeps its search state while others go on)."""
    tz = torch.zeros(1, dtype=F64, requires_grad=True)
    ground, edge = corner_into_floor("edge", 1e-4, tz)
    _, vertex = corner_into_floor("vertex", 1e-6, torch.zeros(1, dtype=F64))
    alone = run(ground, edge, res=128)
    (g_alone,) = torch.autograd.grad(alone.term2.sum(), tz)

    def both(p):
        p = p.expand(2, -1, -1)
        return torch.cat([edge(p[:1]), vertex(p[1:])])

    batched = run(ground, both, res=128)
    (g_batched,) = torch.autograd.grad(batched.term2[0], tz)
    assert batched.stats["solve_steps"] > alone.stats["solve_steps"], batched.stats
    assert float(batched.term2[0]) == pytest.approx(float(alone.term2[0]), rel=1e-12)
    assert float(g_batched) == pytest.approx(float(g_alone), rel=1e-9)


@pytest.mark.parametrize("delta", [1e-4, 1e-6])
def test_edge_term2_slope_matches_fd(delta):
    """A box edge delta into a box face, float64: every depth cell's minimizer sits on the edge kink, so the
    slope comes from the KKT multipliers of both bodies. term2's autograd z slope matches its central FD
    (h = delta / 100) within 1e-6 (lab: 2.5e-9, 2.1e-8; one-sided multipliers: 2.5e-2, 0.71)."""

    def term2(dz, grad=False):
        tz = torch.tensor([dz], dtype=F64, requires_grad=grad)
        result = run(*corner_into_floor("edge", delta, tz), res=128)
        if grad:
            return float(torch.autograd.grad(result.term2.sum(), tz)[0])
        return float(result.term2)

    h = delta / 100
    fd = (term2(h) - term2(-h)) / (2 * h)
    slope = term2(0.0, grad=True)
    assert abs(slope - fd) < 1e-6 * abs(fd), (slope, fd)


def pocket_corner():
    """A box in the corner of a pocket (floor z = 0, wall x = 0.1), 1e-3 into the floor. Before the touch rule, its
    coincident faces next to the concave edge split the depth search into millions of cells."""
    center = torch.tensor([0.021, -0.017, 0.15 - 1e-3], dtype=F64, requires_grad=True)
    b = lambda p: box((0.2, 0.15, 0.15), center, 0.1)(p)
    corner = lambda p: torch.minimum(p[..., 2], -p[..., 0] + 0.1)
    return corner, b, center


def test_pocket_corner_needs_few_splits():
    corner, b, _ = pocket_corner()
    result = run(corner, b)
    assert float(result.value) > 0
    assert sum(result.stats["splits"]) < 100, result.stats["splits"]


def test_chunks_give_the_same_value_and_slope(monkeypatch):
    """With little free memory every stage runs in many chunks: the value is the same bit for bit (the cells are
    independent and every sum runs after the join), the slope within rounding (the chunks are recomputed in
    backward)."""
    from torchcad.utils import memory

    def value_and_slope():
        corner, b, center = pocket_corner()
        result = run(corner, b)
        return float(result.value), torch.autograd.grad(result.value.sum(), center)[0]

    value, slope = value_and_slope()
    monkeypatch.setattr(memory, "SMALL_ITEMS", 64)
    monkeypatch.setattr(memory, "free_bytes", lambda device: 20_000_000)
    chunked_value, chunked_slope = value_and_slope()
    assert chunked_value == value
    assert torch.allclose(chunked_slope, slope, rtol=1e-10, atol=1e-14), (
        chunked_slope,
        slope,
    )


def test_level_larger_than_the_memory_raises(monkeypatch):
    from torchcad.utils import memory

    monkeypatch.setattr(memory, "free_bytes", lambda device: 1000)
    corner, b, _ = pocket_corner()
    with pytest.raises(MemoryError, match="free memory"):
        run(corner, b)


def flush_blade(y: float, resolution: int) -> CADProgram:
    """A thin box blade, its top 0.004 into the curved roof of a ball hole. For y = 0.3 its end faces sit at
    y = 0.05 and 0.55, on cell boundaries of the bounds [-0.8, 0.8] (cell 0.025 / 2^k), with float64 rounding."""
    config = {
        "bounds": {
            "x": [-0.8, 0.8],
            "y": [-0.8, 0.8],
            "z": [-0.8, 0.8],
            "resolution": 64,
            "batch_size": 1,
        },
        "params": {"y": y},
        "shapes": {
            "block": {"type": "box", "min": [-0.7, -0.7, -0.7], "max": [0.7, 0.7, 0.3]},
            "hole": {"type": "sphere", "radius": 0.5, "center": [0.0, 0.3, -0.5]},
            "a": {"type": "difference", "shapes": ["block", "hole"]},
            "blade_box": {
                "type": "box",
                "min": [-0.006, -0.25, -0.3],
                "max": [0.006, 0.25, 0.0],
            },
            "b": {
                "type": "translate",
                "shape": "blade_box",
                "offset": [0.05, "$y", 0.004],
            },
        },
        "output": ["a", "b"],
    }
    return CADProgram(config, {"y": torch.tensor([[y]], dtype=F64)})


@pytest.mark.parametrize("resolution", [32, 64, 128])
def test_faces_on_cell_boundaries_do_not_split_without_end(resolution):
    """Box end faces exactly on cell faces (float64) against a curved body: the cells just past a face touch
    the overlap at 0 (up to rounding). One curvature shared by both fields never let them clear, so they split
    x3.5 per level until MAX_SPLIT_CELLS raised (wing_blade.yaml). Now: few splits, the value of a pose 1e-4 off."""
    from torchcad.compiler.dispatch import body_shape

    def measure(y):
        prog = flush_blade(y, resolution)
        a, b = body_shape(prog, "a"), body_shape(prog, "b")
        return interference(
            a, b, ([-0.8] * 3, [0.8] * 3), resolution=resolution, dtype=F64
        )

    on_grid, off_grid = measure(0.3), measure(0.3001)
    assert len(on_grid.stats["splits"]) <= 2 and sum(on_grid.stats["splits"]) <= 50
    assert float(on_grid.value) > 0
    assert float(on_grid.value) == pytest.approx(float(off_grid.value), rel=1e-2)


# ---- YAML API ----


def two_boxes(
    entry: dict | None = None, b_z: float = 0.2, dtype=F64, batch: int = 1, **more
) -> CADProgram:
    """Box a (top at z = 0.25) and box b (bottom at b_z - 0.125), entries under `constraints:`."""
    config = {
        "bounds": {
            "x": [-1, 1],
            "y": [-1, 1],
            "z": [-1, 1],
            "resolution": 32,
            "batch_size": batch,
        },
        "params": {"b_z": b_z},
        "shapes": {
            "a": {"type": "box", "size": [0.5, 0.5, 0.5], "center": [0, 0, 0]},
            "b_box": {"type": "box", "size": [0.25, 0.25, 0.25], "center": [0, 0, 0]},
            "b": {
                "type": "translate",
                "shape": "b_box",
                "offset": [0.0137, -0.0071, "$b_z"],
            },
        },
        "output": ["a", "b"],
        "constraints": {
            "clear": entry
            or {"type": "interference", "bodies": ["a", "b"], "resolution": 32},
            **more,
        },
    }
    steps = torch.arange(batch, dtype=dtype)[:, None] * 0.01
    params = {"b_z": (torch.tensor([[b_z]], dtype=dtype) + steps).requires_grad_(True)}
    return CADProgram(config, params)


def test_residual_rows_points_and_graph():
    prog = two_boxes(b_z=0.3)  # b sinks 0.075 into a
    rows = prog.evaluate_interferences()
    assert list(rows) == ["clear", "within bounds"]
    row = rows["clear"]
    assert isinstance(row, Residual)
    assert row.equalities.shape == (1, 0) and row.inequalities.shape == (1, 1)
    assert row.faces == []
    assert float(row.inequalities) > 0
    (point,) = row.points
    assert point.shape == (1, 3) and not point.requires_grad
    assert 0.1 < float(point[0, 2]) < 0.3  # inside both boxes
    (slope,) = torch.autograd.grad(row.inequalities.sum(), prog.params["b_z"])
    assert float(slope) < 0  # lifting b lowers the overlap


def test_apart_is_zero_with_no_points():
    row = two_boxes(b_z=0.5).evaluate_interferences()["clear"]
    assert float(row.inequalities) == 0.0 and row.points == []


def test_clearance_from_the_yaml():
    entry = {
        "type": "interference",
        "bodies": ["a", "b"],
        "resolution": 32,
        "clearance": 0.1,
    }
    gap = 0.05  # b's bottom 0.05 above a's top
    prog = two_boxes(entry, b_z=0.25 + 0.125 + gap)
    assert float(prog.evaluate_interferences()["clear"].inequalities) > 0


def test_dtype_follows_the_params():
    row64 = two_boxes(b_z=0.3).evaluate_interferences()["clear"]
    row32 = two_boxes(b_z=0.3, dtype=torch.float32).evaluate_interferences()["clear"]
    assert (
        row64.inequalities.dtype == torch.float64
        and row32.inequalities.dtype == torch.float32
    )
    assert float(row32.inequalities) == pytest.approx(
        float(row64.inequalities), rel=1e-3
    )


def test_batch_matches_single_designs():
    rows = two_boxes(b_z=0.3, batch=2).evaluate_interferences()["clear"].inequalities
    assert rows.shape == (2, 1)
    for i in range(2):
        single = (
            two_boxes(b_z=0.3 + 0.01 * i).evaluate_interferences()["clear"].inequalities
        )
        assert float(rows[i]) == pytest.approx(float(single), rel=1e-12)


def test_names_and_face_constraints_kept_apart():
    touch = {"type": "touch", "face_a": "a/top", "face_b": "b_box/bottom"}
    prog = two_boxes(b_z=0.3, top=touch)
    assert list(prog.evaluate_interferences()) == ["clear", "within bounds"]
    assert list(prog.evaluate_interferences(["clear"])) == ["clear", "within bounds"]
    assert list(prog.evaluate_constraints()) == ["top", "within bounds"]
    with pytest.raises(KeyError, match="not declared as interferences"):
        prog.evaluate_interferences(["top"])


@pytest.mark.parametrize(
    "entry, match",
    [
        ({"type": "interference", "bodies": ["a", "b"]}, "resolution"),
        (
            {"type": "interference", "bodies": ["a", "b"], "resolution": 48},
            "16 times a power of 2",
        ),
        (
            {"type": "interference", "bodies": ["a", "b"], "resolution": 8},
            "16 times a power of 2",
        ),
        ({"type": "interference", "bodies": ["a"], "resolution": 32}, "two body names"),
        (
            {"type": "interference", "bodies": ["a", "a"], "resolution": 32},
            "two different bodies",
        ),
        (
            {
                "type": "interference",
                "bodies": ["a", "b"],
                "resolution": 32,
                "clearance": -0.1,
            },
            ">= 0",
        ),
        (
            {
                "type": "interference",
                "bodies": ["a", "b"],
                "resolution": 32,
                "region": [[0, 0, 0], [1, 1, 1]],
            },
            "unknown keys",
        ),
        ({"type": "overlap", "bodies": ["a", "b"], "resolution": 32}, "is not one of"),
        ({"type": "interference", "bodies": ["a", "nope"], "resolution": 32}, "nope"),
    ],
)
def test_bad_entries_raise(entry, match):
    with pytest.raises(ValueError, match=match):
        two_boxes(entry).evaluate_interferences()
