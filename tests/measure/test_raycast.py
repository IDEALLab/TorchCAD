"""CADProgram.ray_cast against analytic hits: spheres, an ellipsoid (a scaled sphere, its field only a bound) and a
box. Values, normals, misses, batched designs, and slopes against the closed form and finite differences."""

import math

import pytest
import torch

from torchcad.program import CADProgram

BOUNDS = {"x": [-3.0, 3.0], "y": [-3.0, 3.0], "z": [-3.0, 3.0], "resolution": 32}


def program(shapes: dict, params: dict, batch_size: int = 1) -> CADProgram:
    config = {
        "bounds": {**BOUNDS, "batch_size": batch_size},
        "params": {k: 0.0 for k in params},
        "shapes": shapes,
        "output": "body",
    }
    return CADProgram(config, params)


def sphere(r: torch.Tensor, batch_size: int = 1) -> CADProgram:
    return program(
        {"body": {"type": "sphere", "radius": "$r", "center": [0, 0, 0]}},
        {"r": r},
        batch_size,
    )


def rays(origins, directions) -> tuple[torch.Tensor, torch.Tensor]:
    o = torch.tensor(origins, dtype=torch.float32)[None]
    d = torch.tensor(directions, dtype=torch.float32)[None]
    return o, d / d.norm(dim=-1, keepdim=True)


def sphere_t(o: torch.Tensor, d: torch.Tensor, r: float) -> torch.Tensor:
    """First root of |o + t d| = r, from outside (d need not be unit)."""
    a = (d * d).sum(-1)
    b = (o * d).sum(-1)
    c = (o * o).sum(-1) - r * r
    return (-b - torch.sqrt(b * b - a * c)) / a


def test_sphere_hits_and_normals():
    o, d = rays(
        [[2.5, 0.3, -0.2], [0.0, -2.8, 0.5], [1.5, 1.5, 1.5]],
        [[-1, 0, 0], [0.1, 1, -0.1], [-1, -1, -1]],
    )
    hit = sphere(torch.tensor([[1.0]])).ray_cast(None, o, d)
    assert hit.mask.all()
    torch.testing.assert_close(hit.t, sphere_t(o, d, 1.0), atol=1e-5, rtol=0)
    torch.testing.assert_close(
        hit.normal, hit.point / hit.point.norm(dim=-1, keepdim=True), atol=1e-5, rtol=0
    )


def test_misses_are_masked():
    o, d = rays(
        [[2.5, 0.0, 0.0], [2.5, 1.5, 0.0], [0.0, 0.0, 2.5]],
        [[1, 0, 0], [-1, 0, 0], [0, 0, -1]],
    )
    hit = sphere(torch.tensor([[1.0]])).ray_cast(
        None, o, d, max_distance=1.0
    )  # the last one would hit at 1.5
    assert hit.mask.tolist() == [[False, False, False]]
    assert sphere(torch.tensor([[1.0]])).ray_cast(None, o, d).mask.tolist() == [
        [False, False, True]
    ]


def test_inside_leaves_the_body():
    o, d = rays([[0.0, 0.0, 0.0], [0.3, -0.2, 0.1]], [[0, 1, 0], [1, 1, 0]])
    hit = sphere(torch.tensor([[1.0]])).ray_cast(None, o, d, inside=True)
    assert hit.mask.all()
    torch.testing.assert_close(
        hit.point.norm(dim=-1), torch.ones(1, 2), atol=1e-5, rtol=0
    )
    assert ((hit.normal * d).sum(-1) > 0).all()  # outward normal, along the leaving ray


def test_batched_designs_each_their_own_radius():
    o, d = rays([[2.5, 0.2, 0.0]], [[-1, 0, 0]])
    radii = torch.tensor([[0.5], [1.0], [1.5]])
    hit = sphere(radii, batch_size=3).ray_cast(
        None, o.expand(3, 1, 3), d.expand(3, 1, 3)
    )
    expected = torch.stack([sphere_t(o[0], d[0], float(r)) for r in radii[:, 0]])
    torch.testing.assert_close(hit.t, expected, atol=1e-5, rtol=0)


def test_slope_in_the_radius_is_the_closed_form():
    """Ray at height h along -x from x0: t = x0 - sqrt(r^2 - h^2), so dt/dr = -r / sqrt(r^2 - h^2)."""
    r, h = torch.tensor([[1.0]], requires_grad=True), 0.6
    o, d = rays([[2.5, h, 0.0]], [[-1, 0, 0]])
    hit = sphere(r).ray_cast(None, o, d)
    (grad,) = torch.autograd.grad(hit.t.sum(), r)
    assert float(grad) == pytest.approx(-1.0 / math.sqrt(1.0 - h * h), rel=1e-4)


def test_slopes_in_origin_and_direction_match_finite_differences():
    prog = sphere(torch.tensor([[1.0]]))
    o, d = rays([[2.2, 0.4, -0.3]], [[-1, -0.1, 0.15]])
    o, d = o.requires_grad_(True), d.requires_grad_(True)
    hit = prog.ray_cast(None, o, d)
    go, gd = torch.autograd.grad(hit.t.sum(), [o, d])
    h = 1e-3
    for grad, which in ((go, "origin"), (gd, "direction")):
        for k in range(3):
            step = torch.zeros(1, 1, 3)
            step[0, 0, k] = h
            plus = (o + step, d) if which == "origin" else (o, d + step)
            minus = (o - step, d) if which == "origin" else (o, d - step)
            fd = (sphere_t(*plus, 1.0) - sphere_t(*minus, 1.0)) / (
                2 * h
            )  # t of an unnormalized d, as the cast
            assert float(grad[0, 0, k]) == pytest.approx(float(fd), abs=2e-3)


def test_normal_slope_in_the_radius():
    """At the hit on a sphere the normal is point / r. Along -x at height h it is (sqrt(r^2-h^2), h, 0) / r."""
    r, h = torch.tensor([[1.2]], requires_grad=True), 0.5
    o, d = rays([[2.5, h, 0.0]], [[-1, 0, 0]])
    hit = sphere(r).ray_cast(None, o, d)
    (grad,) = torch.autograd.grad(hit.normal[0, 0, 1], r)
    assert float(grad) == pytest.approx(-h / 1.2**2, rel=1e-3)


def test_scaled_sphere_is_an_ellipsoid():
    """A scaled sphere's field is only a lower bound: the march needs more steps but finds the true hit."""
    shapes = {
        "unit": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
        "body": {"type": "scale", "shape": "unit", "factor": [2.0, 0.5, 1.0]},
    }
    prog = program(shapes, {})
    o, d = rays([[0.3, 2.5, 0.2], [2.8, 0.1, 0.0]], [[0, -1, 0], [-1, 0, 0]])
    hit = prog.ray_cast(None, o, d)
    assert hit.mask.all()
    p = hit.point[0]
    torch.testing.assert_close(
        (p / torch.tensor([2.0, 0.5, 1.0])).norm(dim=-1),
        torch.ones(2),
        atol=1e-4,
        rtol=0,
    )


def test_box_face_and_missed_rays_keep_finite_gradients():
    shapes = {"body": {"type": "box", "size": ["$w", 1.0, 1.0], "center": [0, 0, 0]}}
    w = torch.tensor([[2.0]], requires_grad=True)
    o, d = rays(
        [[2.5, 0.1, 0.2], [2.5, 2.0, 0.0], [0.0, 0.0, 2.5]],
        [[-1, 0, 0], [-1, 0, 0], [0, 0, -1]],
    )
    hit = program(shapes, {"w": w}).ray_cast(None, o, d)
    assert hit.mask.tolist() == [[True, False, True]]
    torch.testing.assert_close(
        hit.t[0, [0, 2]], torch.tensor([1.5, 2.0]), atol=1e-5, rtol=0
    )
    (grad,) = torch.autograd.grad(hit.t.sum(), w)
    assert float(grad) == pytest.approx(
        -0.5, abs=1e-4
    )  # only the +x face moves with w: t = 2.5 - w / 2


def test_bad_shapes_raise():
    with pytest.raises(ValueError, match=r"\[B, N, 3\]"):
        sphere(torch.tensor([[1.0]])).ray_cast(
            None, torch.zeros(4, 3), torch.ones(4, 3)
        )
