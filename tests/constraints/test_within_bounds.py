"""The automatic within-bounds row (torchcad/constraints/bounds.py): 0 inside, s^3 * reach past the bounds outside,
monotone sweeps through a face, an edge and a corner, exact values, slopes vs central FD, flush, a thin pin, the
sum over bodies, the row next to the face and interference rows, statelessness."""

import math

import pytest
import torch

from torchcad.constraints import bounds
from torchcad.constraints.declare import evaluate as face_rows
from torchcad.constraints.interference import evaluate as interference_rows
from torchcad.constraints.interference import touch_tolerance
from torchcad.program import CADProgram

F64 = torch.float64
S = 2 / 16  # bounds [-1, 1], no interference: BASE_RES 16
POSE = ("mx", "my", "mz", "mrx", "mry", "mrz")
DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
FACE, EDGE, CORNER = (0.0, 0.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 1.0)
SHAPES = {
    "ball": {"type": "sphere", "radius": 0.3, "center": [0, 0, 0]},
    "box": {
        "type": "box",
        "size": [0.5, 0.5, 0.5],
        "center": [0, 0, 0],
    },  # exact in float32 (YAML literals)
}


def config(shape: dict, batch: int = 1, constraints: dict | None = None) -> dict:
    """Body m = translate(rotate(shape)) posed by POSE, in the bounds [-1, 1]^3."""
    return {
        "bounds": {
            "x": [-1, 1],
            "y": [-1, 1],
            "z": [-1, 1],
            "resolution": 64,
            "batch_size": batch,
        },
        "params": {name: 0.0 for name in POSE},
        "shapes": {
            "m_shape": shape,
            "m_turned": {
                "type": "rotate",
                "shape": "m_shape",
                "rotation_vector": ["$mrx", "$mry", "$mrz"],
            },
            "m": {
                "type": "translate",
                "shape": "m_turned",
                "offset": ["$mx", "$my", "$mz"],
            },
        },
        "output": ["m"],
        **({"constraints": constraints} if constraints else {}),
    }


def program(shape: dict, poses, device="cpu", grad=False) -> CADProgram:
    """One design per pose (6 numbers: offset, rotation vector in degrees)."""
    poses = torch.as_tensor(poses, dtype=F64, device=device).reshape(-1, 6)
    params = {
        name: poses[:, i : i + 1].clone().requires_grad_(grad)
        for i, name in enumerate(POSE)
    }
    return CADProgram(config(shape, poses.shape[0]), params)


def row(prog: CADProgram):
    return bounds.evaluate(prog, ["m"])["within bounds"]


def unit(direction):
    norm = math.sqrt(sum(v * v for v in direction))
    return [v / norm for v in direction]


@pytest.mark.parametrize("name", ["ball", "box"])
@pytest.mark.parametrize(
    "direction", [FACE, EDGE, CORNER], ids=["face", "edge", "corner"]
)
def test_sweep_out_is_monotone_continuous_and_points_back(name, direction):
    """From the centre to fully outside in steps of 0.02: 0 inside, never falls, no jump (a step of h moves no face
    by more than h), and the slope to the pose points back in wherever the value is > 0."""
    d = unit(direction)
    h = 0.02
    ts = [h * i for i in range(126)]  # up to 2.5: fully outside through any face
    poses = [[t * d[0], t * d[1], t * d[2], 10.0, -20.0, 30.0] for t in ts]
    prog = program(SHAPES[name], poses, grad=True)
    value = row(prog).inequalities[:, 0]
    (dx, dy, dz) = torch.autograd.grad(
        value.sum(), [prog.params[k] for k in ("mx", "my", "mz")]
    )
    v = value.detach() / S**3  # reach past the worst face
    steps = v[1:] - v[:-1]
    assert float(v[0]) == 0.0
    assert float(steps.min()) >= -1e-12  # never falls
    assert float(steps.max()) <= h * (1 + 1e-9)  # no jump
    assert float(steps[-1]) > h / 2  # fully outside (the last poses): still rising
    outward = d[0] * dx[:, 0] + d[1] * dy[:, 0] + d[2] * dz[:, 0]
    out = v > 1e-9
    assert bool(out.any())
    assert bool((outward[out] > 0).all())  # descent moves the body back in


@pytest.mark.parametrize("delta", [1e-3, 0.1, 0.7])
@pytest.mark.parametrize(
    "direction", [FACE, EDGE, CORNER], ids=["face", "edge", "corner"]
)
def test_box_sticking_out_by_delta(direction, delta):
    """An axis-aligned box (half size 0.25) poking delta past one, two or three bounds faces: s^3 delta."""
    centre = [(0.75 + delta) * k for k in direction]
    value = float(row(program(SHAPES["box"], [*centre, 0, 0, 0])).inequalities)
    assert value == pytest.approx(S**3 * delta, rel=1e-12, abs=1e-15 * S**3)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "name, pose",
    [
        ("ball", [0.0, 0.0, 0.85, 0, 0, 0]),  # through a face
        ("ball", [0.8, 0.0, 0.8, 0, 0, 0]),  # an edge
        ("ball", [1.5, 1.4, -1.3, 0, 0, 0]),  # fully outside past a corner
        (
            "box",
            [0.0, 0.0, 0.9, 3.0, 2.0, 0],
        ),  # turned a little: a box vertex past a face
        ("box", [0.85, 0.83, 0.9, 5.0, -4.0, 3.0]),  # box vertex past a bounds corner
        (
            "box",
            [0.3, -0.2, 0.75, 12.0, -25.0, 37.0],
        ),  # turned: a box vertex is the farthest point
        ("box", [0.5, 2.0, 0.1, 40.0, 10.0, -15.0]),  # turned, fully outside
    ],
)
def test_slope_matches_central_differences(device, name, pose):
    prog = program(SHAPES[name], [pose], device=device, grad=True)
    value = row(prog).inequalities.sum()
    assert float(value) > 0
    slopes = torch.autograd.grad(value, [prog.params[k] for k in POSE])
    for i, key in enumerate(POSE):
        h = 1e-6 if i < 3 else 1e-4  # degrees
        up, down = list(pose), list(pose)
        up[i] += h
        down[i] -= h
        fd = (
            float(row(program(SHAPES[name], [up], device)).inequalities)
            - float(row(program(SHAPES[name], [down], device)).inequalities)
        ) / (2 * h)
        assert float(slopes[i]) == pytest.approx(fd, rel=1e-5, abs=1e-6 * S**3), key


@pytest.mark.parametrize("dtype", [torch.float32, F64])
def test_flush_reads_touch(dtype):
    """Box faces on the bounds faces (one, and three at a corner) and a box filling the bounds read touch."""
    region = ([-1.0] * 3, [1.0] * 3)
    limit = touch_tolerance(region, 16, dtype)
    for centre, size in [
        ([0, 0, 0.75], 0.5),
        ([0.75, -0.75, 0.75], 0.5),
        ([0, 0, 0], 2.0),
    ]:
        shape = {"type": "box", "size": [size] * 3, "center": [0, 0, 0]}
        poses = torch.tensor([[*centre, 0, 0, 0]], dtype=dtype)
        params = {n: poses[:, i : i + 1] for i, n in enumerate(POSE)}
        value = row(CADProgram(config(shape), params)).inequalities
        assert value.dtype == dtype
        assert 0.0 <= float(value) <= limit, (centre, size)


def test_thin_pin_through_a_face_is_caught():
    """A plate with a pin of radius 0.01 poking 0.0625 past the top face, away from every seed."""
    shapes = {
        "plate": {"type": "box", "size": [1.6, 1.6, 0.1], "center": [0, 0, 0.55]},
        "pin_disk": {
            "type": "circle",
            "radius": 0.01,
            "center": [0.37, -0.23],
            "plane": "xy",
        },
        "pin": {
            "type": "extrude",
            "shape": "pin_disk",
            "axis": "z",
            "min": 0.55,
            "max": 1.0625,
        },
        "body": {"type": "union", "shapes": ["plate", "pin"]},
    }
    cfg = {
        "bounds": {
            "x": [-1, 1],
            "y": [-1, 1],
            "z": [-1, 1],
            "resolution": 64,
            "batch_size": 1,
        },
        "params": {},
        "shapes": shapes,
        "output": ["body"],
    }
    value = bounds.evaluate(CADProgram(cfg, {}), ["body"])["within bounds"]
    assert float(value.inequalities) == pytest.approx(S**3 * 0.0625, rel=1e-9)


def test_rows_come_after_the_declared_rows_and_leave_them_unchanged():
    """evaluate_constraints and evaluate_interferences return the declared rows bit for bit, then one row summed
    over the bodies."""
    touch = {"type": "touch", "face_a": "m_shape/top", "face_b": "anchor/bottom"}
    clear = {"type": "interference", "bodies": ["m", "anchor"], "resolution": 32}
    cfg = config(SHAPES["box"], constraints={"t": touch, "c": clear})
    cfg["shapes"]["anchor"] = {
        "type": "box",
        "size": [0.2, 0.2, 0.2],
        "center": [0, 0, 0.5],
    }
    cfg["output"] = ["m", "anchor"]
    params = {
        n: torch.tensor([[v]], dtype=F64) for n, v in zip(POSE, [0, 0, 0.75, 5, 0, 0])
    }
    prog = CADProgram(cfg, params)
    faces, overlaps = prog.evaluate_constraints(), prog.evaluate_interferences()
    assert list(faces) == ["t", "within bounds"]
    assert list(overlaps) == ["c", "within bounds"]
    plain_t, plain_c = face_rows(prog)["t"], interference_rows(prog)["c"]
    assert torch.equal(faces["t"].equalities, plain_t.equalities)
    assert torch.equal(faces["t"].inequalities, plain_t.inequalities)
    assert torch.equal(overlaps["c"].inequalities, plain_c.inequalities)
    within = faces["within bounds"]
    assert torch.equal(within.inequalities, overlaps["within bounds"].inequalities)
    assert within.faces == ["m", "anchor"] and len(within.points) == 4
    s = 2 / 32  # the interference's resolution sets s
    assert bool(within.points[0].isfinite().all())  # m reaches past
    assert bool(within.points[2].isnan().all())  # anchor is inside
    tilt = math.radians(
        5
    )  # m turned 5 degrees about x: top corner at 0.75 + 0.25 (cos + sin)
    reach = 0.75 + 0.25 * (math.cos(tilt) + math.sin(tilt)) - 1
    assert float(within.inequalities) == pytest.approx(s**3 * reach, rel=1e-9)


def test_two_bodies_outside_sum_and_keep_their_own_slopes():
    """Two boxes each poking past a face: the row is s^3 times the sum of the reaches, and each box's offset has
    slope s^3 along its own face normal."""
    cfg = config(SHAPES["box"])
    cfg["params"]["az"] = 0.0
    cfg["shapes"]["a"] = {
        "type": "box",
        "size": [0.5, 0.5, 0.5],
        "center": [0, 0, "$az"],
    }
    cfg["output"] = ["m", "a"]
    params = {
        n: torch.tensor([[v]], dtype=F64) for n, v in zip(POSE, [0.8, 0, 0, 0, 0, 0])
    }
    params["az"] = torch.tensor([[-0.9]], dtype=F64)
    for p in params.values():
        p.requires_grad_(True)
    prog = CADProgram(cfg, params)
    within = bounds.evaluate(prog, ["m", "a"])["within bounds"]
    assert float(within.inequalities) == pytest.approx(S**3 * (0.05 + 0.15), rel=1e-12)
    dmx, daz = torch.autograd.grad(
        within.inequalities.sum(), [params["mx"], params["az"]]
    )
    assert float(dmx) == pytest.approx(S**3, rel=1e-9)
    assert float(daz) == pytest.approx(-(S**3), rel=1e-9)


def test_a_constraint_named_like_a_row_raises():
    cfg = config(
        SHAPES["box"],
        constraints={
            "within bounds": {
                "type": "touch",
                "face_a": "m_shape/top",
                "face_b": "m_shape/bottom",
            }
        },
    )
    with pytest.raises(ValueError, match="automatic within-bounds row"):
        params = {n: torch.zeros(1, 1, dtype=F64) for n in POSE}
        CADProgram(cfg, params).evaluate_constraints()


def test_stateless_alone_or_in_a_batch():
    """The same pose alone and as design 1 of 3, each called twice: bitwise equal values and slopes."""
    pose = [0.3, -0.2, 0.75, 12.0, -25.0, 37.0]
    batch = [[0.0, 0.0, 0.0, 0, 0, 0], pose, [1.5, 1.4, -1.3, 3, 4, 5]]

    def run(poses, i):
        prog = program(SHAPES["box"], poses, grad=True)
        value = row(prog).inequalities
        slopes = torch.autograd.grad(value.sum(), [prog.params[k] for k in POSE])
        return value[i].detach(), torch.stack([g[i] for g in slopes])

    alone = [run([pose], 0) for _ in range(2)]
    batched = [run(batch, 1) for _ in range(2)]
    for value, slope in alone[1:] + batched:
        assert torch.equal(value, alone[0][0]) and torch.equal(slope, alone[0][1])
