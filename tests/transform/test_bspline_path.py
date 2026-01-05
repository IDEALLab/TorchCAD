"""BSplinePath, pose_at of every path type, and the private spline form (speed bound, bending energy)."""

from typing import Any

import pytest
import torch

from torchcad.program import CADProgram
from torchcad.stdlib import box
from torchcad.transform import BSplinePath, CubicBezierPath, LinearPath, move_along_path

F64 = torch.float64


def _random(*shape: int, seed: int = 0) -> torch.Tensor:
    return torch.randn(*shape, generator=torch.Generator().manual_seed(seed), dtype=F64)


def _t(values: list[float], batch: int = 2) -> list[torch.Tensor]:
    return [torch.full((batch, 1), v, dtype=F64) for v in values]


def test_degree_3_with_3_points_is_the_bezier() -> None:
    """A clamped cubic with 4 control points is the Bezier curve: same pose at every t."""
    p1, p2, p3 = _random(2, 3, seed=1), _random(2, 3, seed=2), _random(2, 3, seed=3)
    bezier = CubicBezierPath(p1, p2, p3)
    spline = BSplinePath(torch.stack([p1, p2, p3], 1), degree=3)
    for t in _t([0.0, 0.1, 0.5, 0.77, 1.0]):
        torch.testing.assert_close(
            spline.pose_at(t)[0], bezier.transform_at(t)[0], atol=1e-12, rtol=0
        )


@pytest.mark.parametrize("degree", [1, 2, 3, 4])
def test_ends_and_partition_of_unity(degree: int) -> None:
    """p(0) = origin with no rotation, p(1) = last point with the last rotation, basis sums to 1."""
    points, rotations = _random(2, 6, 3), 30 * _random(2, 6, 3, seed=5)
    path = BSplinePath(points, degree, rotations)
    start, end = _t([0.0, 1.0])
    assert torch.equal(path.pose_at(start)[0], torch.zeros(2, 3, dtype=F64))
    start_rotation = path.pose_at(start)[1]
    assert start_rotation is not None
    assert torch.equal(start_rotation, torch.zeros(2, 3, dtype=F64))
    torch.testing.assert_close(path.pose_at(end)[0], points[:, -1], atol=1e-14, rtol=0)
    torch.testing.assert_close(
        path.pose_at(end)[1], rotations[:, -1], atol=1e-12, rtol=0
    )
    basis = path._spline().basis(torch.rand(2, 500, dtype=F64))
    torch.testing.assert_close(basis.sum(-1), torch.ones(2, 500, dtype=F64))


@pytest.mark.parametrize("path_type", ["linear", "bezier"])
def test_pose_at_matches_transform_at(path_type: str) -> None:
    """linear and bezier: pose_at gives the old translation and the fixed-axis angle as a rotation vector."""
    angle = 40 * _random(2, 1, seed=7)
    if path_type == "linear":
        path: LinearPath | CubicBezierPath = LinearPath(_random(2, 3), "y", angle)
    else:
        path = CubicBezierPath(
            _random(2, 3), _random(2, 3, seed=1), _random(2, 3, seed=2), "y", angle
        )
    for t in _t([0.0, 0.3, 0.9, 1.0]):
        translation, _, angle_t = path.transform_at(t)
        pose, rotation = path.pose_at(t)
        assert rotation is not None and angle_t is not None
        torch.testing.assert_close(pose, translation, atol=1e-14, rtol=0)
        torch.testing.assert_close(rotation[:, 1:2], angle_t, atol=1e-12, rtol=0)
        assert torch.equal(rotation[:, [0, 2]], torch.zeros(2, 2, dtype=F64))


def test_move_along_path_turns_with_the_rotation_vector() -> None:
    """move_along_path of a rotating B-spline = rotate by pose_at's vector, then translate."""
    from torchcad.stdlib import rotate, translate

    shape = box(
        size=torch.tensor([[1.0, 0.4, 0.2]], dtype=F64),
        center=torch.tensor([[0.3, 0.0, 0.0]], dtype=F64),
    )
    path = BSplinePath(_random(1, 4, 3), 2, 60 * _random(1, 4, 3, seed=3))
    t = torch.tensor([[0.4]], dtype=F64)
    translation, rotation = path.pose_at(t)
    expected = translate(rotate(shape, rotation_vector=rotation), offset=translation)
    pts = _random(1, 200, 3, seed=9)
    torch.testing.assert_close(move_along_path(shape, path, t)(pts), expected(pts))


def test_transform_at_with_rotations_raises() -> None:
    path = BSplinePath(_random(1, 3, 3), 2, _random(1, 3, 3))
    with pytest.raises(ValueError, match="pose_at"):
        path.transform_at(torch.zeros(1, 1, dtype=F64))


@pytest.mark.parametrize(
    ("points", "degree", "rotations", "match"),
    [
        (torch.zeros(1, 3), 2, None, r"\[B, K - 1, 3\]"),
        (torch.zeros(1, 2, 3), 3, None, "at least 3 points"),
        (torch.zeros(1, 3, 3), 0, None, "int >= 1"),
        (torch.zeros(1, 3, 3), 2.0, None, "int >= 1"),
        (torch.zeros(1, 3, 3), 2, torch.zeros(1, 2, 3), "rotations"),
    ],
)
def test_bad_arguments_raise(points, degree, rotations, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        BSplinePath(points, degree, rotations)


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_speed_bound_holds(degree: int) -> None:
    """The slab speed bound is >= the speed |p'(t)| and the rotation rate |w'(t)| sampled on the slab."""
    spline = BSplinePath(
        _random(2, 5, 3), degree, 50 * _random(2, 5, 3, seed=4)
    )._spline()
    t = (
        torch.linspace(0, 1, 10001, dtype=F64)
        .expand(2, -1)
        .clone()
        .requires_grad_(True)
    )
    position, rotation = spline.pose(t)
    assert rotation is not None

    def rate(curve: torch.Tensor) -> torch.Tensor:
        grads = [
            torch.autograd.grad(curve[..., k].sum(), t, retain_graph=True)[0]
            for k in range(3)
        ]
        return torch.stack(grads, -1).norm(dim=-1)  # [2, 10001]

    speed, turn = rate(position), rate(rotation) * torch.pi / 180
    edges = torch.linspace(0, 1, 8, dtype=F64)
    speed_bound, turn_bound = spline.speed_bound(edges[:-1], edges[1:])
    assert turn_bound is not None
    for slab in range(7):
        inside = (t.detach()[0] >= edges[slab]) & (t.detach()[0] <= edges[slab + 1])
        assert (speed_bound[:, slab] >= speed[:, inside].amax(-1) - 1e-12).all()
        assert (turn_bound[:, slab] >= turn[:, inside].amax(-1) - 1e-12).all()


def test_bending_energy_matches_quadrature() -> None:
    """Exact bending energy vs a fine midpoint sum of |p''|^2; 0 for linear and degree 1 paths."""
    spline = BSplinePath(_random(2, 6, 3), 3)._spline()
    t = (torch.arange(200000, dtype=F64) + 0.5) / 200000
    second, _ = spline.derivative().derivative().pose(t.expand(2, -1))
    torch.testing.assert_close(
        spline.bending_energy(), (second**2).sum(-1).mean(-1), rtol=1e-8, atol=0
    )
    assert torch.equal(
        LinearPath(_random(2, 3))._spline().bending_energy(), torch.zeros(2, dtype=F64)
    )
    assert torch.equal(
        BSplinePath(_random(2, 4, 3), 1)._spline().bending_energy(),
        torch.zeros(2, dtype=F64),
    )


YAML: dict[str, Any] = {
    "bounds": {
        "x": [-3, 3],
        "y": [-3, 3],
        "z": [-3, 3],
        "resolution": 32,
        "batch_size": 1,
    },
    "params": {"lift": 1.5, "corner": [1.0, 0.0, 1.0]},
    "shapes": {"part": {"type": "box", "size": [1, 1, 1], "center": [0, 0, 0]}},
    "paths": {
        "out": {
            "type": "bspline",
            "shape": "part",
            "degree": 2,
            "points": [[0, 0, "$lift"], "$corner", [2, 0, 1]],
            "rotations": [[0, 0, 0], [0, 0, 45], [0, 0, 90]],
        }
    },
    "output": "part",
}


def test_yaml_bspline_and_bending_energy_slope() -> None:
    """A YAML bspline (scalar and vector params as points) builds, and its bending energy has param slopes."""
    prog = CADProgram(YAML, dict(YAML["params"]))
    path, shape_name = prog._build_paths()["out"]
    assert shape_name == "part" and isinstance(path, BSplinePath)
    assert path.points.shape == (1, 3, 3) and path.rotations is not None
    lift = torch.tensor([[1.5]], requires_grad=True)
    energy = prog.with_params(lift=lift).path_bending_energy("out")
    assert energy.shape == (1,)
    (slope,) = torch.autograd.grad(energy.sum(), lift)
    assert slope.abs().item() > 0
    with pytest.raises(ValueError, match="Declared paths"):
        prog.path_bending_energy("missing")


def test_yaml_bspline_rejects_rotate_by() -> None:
    config = {
        **YAML,
        "paths": {
            "out": {**YAML["paths"]["out"], "rotate_by": {"axis": "z", "angle": 90}}
        },
    }
    with pytest.raises(ValueError, match="not 'rotate_by'"):
        CADProgram(config, dict(YAML["params"]))._build_paths()
