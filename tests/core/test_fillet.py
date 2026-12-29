"""fillet: single edges rounded with a rolling ball, against exact answers.

The optional comparison with another implementation runs only if TORCHCAD_FILLET_ORACLE names a directory with its
files (edge_blend.py, fillet.py).

Run with: python -m pytest tests/core/test_fillet.py -v
"""

import importlib.util
import math
import os
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import Tensor

from torchcad.compiler import interp, taps
from torchcad.compiler.frontend import incremental
from torchcad.compiler.program import body_outputs, compile_program
from torchcad.core import Shape
from torchcad.loader import NODE_SCHEMA, SHAPE_LOADERS
from torchcad.program import CADProgram
from torchcad.stdlib import (
    add_port,
    blend_union,
    box,
    box_sharp,
    circle,
    difference,
    extrude,
    fillet,
    intersection,
    inverse,
    mirror,
    rectangle,
    revolve,
    rotate,
    scale,
    shell,
    smooth_difference,
    sphere,
    translate,
    union,
)
from torchcad.stdlib.face_tree import Tree, record_tree
from torchcad.stdlib.primitives import FACE_NAMES

RADIUS = 0.2
BOX_EDGES = [
    [first, second]
    for i in range(3)
    for j in range(i)
    for first in FACE_NAMES[i]
    for second in FACE_NAMES[j]
]


@pytest.fixture(autouse=True)
def _float64():
    before = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    yield
    torch.set_default_dtype(before)


def _t(*values: float) -> Tensor:
    return torch.tensor([list(values)])


def _named(shape: Shape, name: str) -> Shape:
    shape.name = name
    return shape


def _box(name: str, size, center=(0.0, 0.0, 0.0)) -> Shape:
    return _named(box(size=_t(*size), center=_t(*center)), name)


def _cylinder(name: str, radius: float, low: float, high: float) -> Shape:
    """A cylinder along z. Its side face is <name>_circle."""
    disk = _named(
        circle(radius=_t(radius), center=_t(0.0, 0.0), plane="xy"), f"{name}_circle"
    )
    return _named(extrude(disk, axis="z", min=_t(low), max=_t(high)), name)


def _plate() -> Shape:
    """A plate with its top at z = 0."""
    return _box("plate", (4.0, 4.0, 0.8), (0.0, 0.0, -0.4))


def _points(n: int, half: float, center=(0.0, 0.0, 0.0)) -> Tensor:
    return (torch.rand(n, 3) - 0.5) * 2 * half + torch.tensor(center)


def _round(shape: Shape, edges, radius: float = RADIUS) -> Shape:
    return fillet(shape, edges=edges, radius=_t(radius))


def _set_steps(monkeypatch, steps: int) -> None:
    module = sys.modules["torchcad.stdlib.operations.fillet"]
    monkeypatch.setattr(module, "CURVED_STEPS", steps)


# ---- flat faces: exact ----


@pytest.mark.parametrize("make", [box, box_sharp])
def test_box_with_all_edges_is_the_rounded_box(make):
    size = torch.tensor([1.0, 1.2, 1.4])
    p = _points(20000, 1.0)
    q = p.abs() - size / 2 + RADIUS
    exact = q.clamp(min=0).norm(dim=-1) + q.amax(dim=-1).clamp(max=0) - RADIUS
    error = (_round(make(size=size[None]), BOX_EDGES)(p)[0] - exact).abs()
    # box_sharp is no distance outside where only one face counts, but it is on the surface
    assert error[exact.abs() < 0.05].max() < 1e-12
    if make is box:
        assert error.max() < 1e-12


def test_one_box_edge_is_an_arc_and_the_rest_is_untouched():
    cube = _box("cube", (1.0, 1.0, 1.0))
    p = _points(20000, 0.8)
    sharp, out = cube(p)[0], _round(cube, [["top", "right"]])(p)[0]
    x, z, y = p[:, 0] - 0.5 + RADIUS, p[:, 2] - 0.5 + RADIUS, p[:, 1]
    in_wedge = (x > 0) & (z > 0)
    torch.testing.assert_close(out[~in_wedge], sharp[~in_wedge], rtol=0, atol=0)
    inside = in_wedge & (y.abs() < 0.5)
    arc = torch.hypot(x, z) - RADIUS
    exact = torch.maximum(arc, y.abs() - 0.5)
    torch.testing.assert_close(out[inside], exact[inside], rtol=0, atol=1e-13)


@pytest.mark.parametrize("angle", [35.0, 90.0, 145.0])
def test_wedge_surface_is_the_circle(angle):
    """Two half-spaces that enclose `angle` at the z axis. The arc's circle touches both."""
    half = _box("first", (4.0, 4.0, 4.0), (0.0, -2.0, 0.0))  # y < 0
    other = _named(
        rotate(
            _box("second", (4.0, 4.0, 4.0), (0.0, 2.0, 0.0)),  # y > 0
            axis="z",
            angle=_t(angle),
        ),
        "turned",
    )
    # y < 0 and above the line at `angle`: the wedge between the directions angle - 180 and 0, or its mirror image
    part = _named(intersection(half, other), "part")
    out = _round(part, [["first/back", "second/front"]])
    bisector = math.radians(angle / 2 - 180.0)
    far = RADIUS / math.sin(math.radians(angle / 2))
    center = far * torch.tensor([math.cos(bisector), math.sin(bisector)])
    # the arc spans 180 - angle, around the direction from the center to the sharp edge
    t = (torch.rand(2000) - 0.5) * math.radians(180.0 - angle) * 0.999
    direction = bisector + math.pi + t
    ring = torch.stack([direction.cos(), direction.sin()], dim=-1)
    p = torch.cat([center + RADIUS * ring, torch.rand(2000, 1) - 0.5], dim=-1)
    assert out(p).abs().max() < 1e-12
    assert part(p)[0].max() < 1e-12  # the arc lies in the sharp solid


def test_flat_faces_at_any_angle_equal_the_general_solve(monkeypatch):
    """Two edges and the corner of a tilted cut: the constant normals against autograd's, values and gradients."""
    p = _points(20000, 1.0)

    def run() -> list[Tensor]:
        points = p.clone().requires_grad_()
        angle, radius = _t(30.0).requires_grad_(), _t(RADIUS).requires_grad_()
        cutter = _box("cutter", (3.0, 3.0, 1.0), (0.0, 0.0, 0.8))
        tilted = _named(rotate(cutter, axis="y", angle=angle), "tilted")
        grown = _named(scale(tilted, factor=_t(1.1)), "grown")
        part = _named(difference(_box("cube", (1.0, 1.2, 1.0)), grown), "part")
        pairs = ["cube/top", "cube/front"]
        edges = [["cutter/bottom", face] for face in pairs] + [pairs]
        out = fillet(part, edges=edges, radius=radius)(points)
        assert (out - part(points)).abs().max() > 1e-3
        slopes = torch.autograd.grad(out.square().sum(), [points, angle, radius])
        return [out.detach(), *slopes]

    closed = run()
    monkeypatch.setattr(Tree, "flat_gradient", lambda self, face: None)
    for got, want in zip(closed, run()):
        torch.testing.assert_close(got, want, rtol=1e-11, atol=1e-11)


def test_concave_edge_of_two_boxes_is_filled_to_the_arc():
    part = _named(union(_plate(), _box("post", (1.0, 1.0, 2.0))), "part")
    p = _points(20000, 0.3, (0.6, 0.0, 0.1))
    p[:, 1] /= (
        3  # away from the other faces of the post, which bound the fill deep inside
    )
    sharp, out = part(p)[0], _round(part, [["plate/top", "post/right"]])(p)[0]
    x, z = p[:, 0] - 0.5, p[:, 2]
    near = (x < RADIUS) & (z < RADIUS)
    exact = torch.minimum(sharp, RADIUS - torch.hypot(x - RADIUS, z - RADIUS))
    torch.testing.assert_close(out[near], exact[near], rtol=0, atol=1e-13)
    torch.testing.assert_close(out[~near], sharp[~near], rtol=0, atol=0)
    assert ((out < 0) & (sharp > 0)).any()


def test_outside_and_inside_edges_together():
    post = _box("post", (1.0, 1.0, 2.0))
    part = _named(union(_plate(), post), "part")
    p = _points(20000, 1.2, (0.0, 0.0, 0.5))
    inside, outside = ["plate/top", "post/right"], ["post/top", "post/left"]
    sharp = part(p)[0]
    both = _round(part, [inside, outside])(p)[0]
    filled, cut = _round(part, [inside])(p)[0], _round(part, [outside])(p)[0]
    torch.testing.assert_close(both, filled + cut - sharp, rtol=0, atol=1e-13)


def test_overlapping_boxes_are_each_rounded():
    """Two boxes in a union with round edges: the union of the two round boxes, also where they overlap."""
    first, second = (
        _box("a", (1.0, 1.0, 1.0)),
        _box("b", (0.6, 0.8, 1.4), (0.5, 0.1, 0.0)),
    )
    edges = {"a": ["top", "right"], "b": ["top", "front"]}
    part = _named(union(first, second), "part")
    p = _points(20000, 1.0)
    out = _round(part, [[f"{n}/{face}" for face in e] for n, e in edges.items()])(p)
    exact = torch.minimum(
        _round(first, [edges["a"]])(p), _round(second, [edges["b"]])(p)
    )
    torch.testing.assert_close(out, exact, rtol=0, atol=1e-13)


# ---- the rest of the tree bounds a blend ----


def _arc(a: Tensor, b: Tensor) -> Tensor:
    """max(a, b) of two perpendicular faces with a round edge."""
    u, v = a + RADIUS, b + RADIUS
    ball = torch.where(
        (u > 0) & (v > 0), torch.hypot(u, v) - RADIUS, torch.maximum(a, b)
    )
    return torch.maximum(torch.maximum(a, b), ball)


def test_edge_under_a_union():
    """min(max(a, b), u) becomes min(max(a, b, ball), u)."""
    big = _named(box_sharp(size=_t(4.0, 4.0, 4.0), center=_t(-2.0, 0.0, -2.0)), "big")
    ball = _named(sphere(radius=_t(0.15), center=_t(0.0, 0.0, 0.0)), "ball")
    p = _points(20000, 0.4)
    out = _round(_named(union(big, ball), "part"), [["big/top", "big/right"]])(p)[0]
    exact = torch.minimum(_arc(p[:, 0], p[:, 2]), ball(p)[0])
    torch.testing.assert_close(out, exact, rtol=0, atol=1e-13)


def test_face_under_a_union_below_the_edge():
    """max(min(a, u), b) becomes max(min(max(a, ball), u), b)."""
    first = _named(box_sharp(size=_t(4.0, 4.0, 4.0), center=_t(-2.0, 0.0, 0.0)), "a")
    second = _named(box_sharp(size=_t(4.0, 4.0, 4.0), center=_t(0.0, 0.0, -2.0)), "b")
    ball = _named(sphere(radius=_t(0.15), center=_t(0.0, 0.0, 0.0)), "ball")
    part = _named(intersection(_named(union(first, ball), "low"), second), "part")
    p = _points(20000, 0.4)
    out = _round(part, [["a/right", "b/top"]])(p)[0]
    a, b = p[:, 0], p[:, 2]
    exact = torch.maximum(torch.minimum(_arc(a, b), ball(p)[0]), b)
    torch.testing.assert_close(out, exact, rtol=0, atol=1e-13)


def test_subtracted_box_turns_its_edges():
    """The edges of a pocket: inside edges, filled."""
    pocket = _box("pocket", (1.0, 1.0, 1.0))
    block = _box("block", (3.0, 3.0, 3.0))
    p = _points(20000, 0.7)
    out = _round(
        _named(difference(block, pocket), "part"), [["pocket/top", "pocket/left"]]
    )
    exact = -_round(pocket, [["top", "left"]])(p)[0]
    torch.testing.assert_close(out(p)[0], exact, rtol=0, atol=1e-13)


def test_fold_with_the_recorded_value_gives_the_recorded_top():
    """The rule of every op on a path, against the op itself."""
    plate = _box("plate", (1.0, 1.1, 0.5))
    bar = _named(rectangle(size=_t(0.3, 0.4), plane="xy"), "bar")
    bar = _named(extrude(bar, axis="z", min=_t(-1.0), max=_t(0.6)), "column")
    bar = _named(scale(bar, factor=_t(1.2, 0.9, 1.1)), "scaled")
    bar = _named(rotate(bar, axis="x", angle=_t(20.0)), "turned")
    bar = _named(mirror(bar, plane="yz", offset=_t(0.1)), "mirrored")
    hole = _cylinder("hole", 0.1, -1.0, 1.0)
    ring = _named(circle(radius=_t(0.1), center=_t(0.4, 0.0), plane="xz"), "ring")
    quarter = _named(
        revolve(ring, axis="z", start_angle=_t(10.0), end_angle=_t(250.0)), "quarter"
    )
    part = _named(union(plate, bar, quarter), "all")
    part = _named(difference(part, hole), "drilled")
    part = _named(inverse(part), "flipped")
    part = _named(inverse(part), "back")
    part = _named(
        add_port(part, "p", origin=_t(0.0, 0.0, 0.0), direction=_t(0.0, 0.0, 1.0)),
        "top",
    )
    part = _named(translate(part, offset=_t(0.1, 0.2, 0.3)), "moved")
    p = _points(3000, 1.0)[None]
    tree = record_tree(part, p)
    for face in tree.faces():
        if "swept" in face:
            continue
        tree.check_path(face)
        value = tree.value(face)
        torch.testing.assert_close(tree.fold(face, value), part(p), rtol=0, atol=1e-14)
        moved = tree.face_field(face)(p)
        torch.testing.assert_close(moved, value, rtol=0, atol=1e-13)
        assert tree.sign(face) == (-1.0 if "hole" in face else 1.0)


# ---- edges that do not exist ----


@pytest.mark.parametrize("top", [-0.1, -0.001])
def test_sunk_boss_changes_nothing(top):
    part = _named(union(_plate(), _cylinder("boss", 0.4, -0.5, top)), "part")
    p = _points(20000, 0.8)
    out = _round(part, [["plate/top", "boss_circle"]])(p)
    assert torch.equal(out, part(p))


@pytest.mark.parametrize("height", [0.41, 0.5, 0.7, -0.41, -0.6])
def test_sphere_that_misses_the_plate_changes_nothing(height):
    """Above the plate the ball fits between both, but they have no edge."""
    ball = _named(sphere(radius=_t(0.4), center=_t(0.0, 0.0, height)), "ball")
    part = _named(union(_plate(), ball), "part")
    p = _points(20000, 1.0)
    assert torch.equal(_round(part, [["plate/top", "ball"]])(p), part(p))


def test_parallel_faces_change_nothing():
    cube = _box("cube", (1.0, 1.0, 1.0))
    p = _points(2000, 0.8)
    assert torch.equal(_round(cube, [["top", "bottom"]])(p), cube(p))


# ---- curved faces: tori ----


def _hole_rim_error() -> float:
    """Edge of a hole and the plate's top: the largest error of the field near the exact torus."""
    part = _named(difference(_plate(), _cylinder("hole", 0.4, -1.0, 1.0)), "part")
    turn, away, down = (
        2 * math.pi * torch.rand(8000),
        torch.rand(8000),
        torch.rand(8000),
    )
    rho, z = 0.4 + RADIUS * away, -RADIUS * down
    p = torch.stack([rho * turn.cos(), rho * turn.sin(), z], dim=-1)
    exact = torch.hypot(rho - 0.4 - RADIUS, z + RADIUS) - RADIUS
    out = _round(part, [["plate/top", "hole_circle"]])(p)[0]
    return (out - exact).abs().max().item()


def _foot_error(foot: Shape, face: str, ring: float, start: float) -> float:
    """Edge of a body on the plate: the largest error of the field near the exact torus.

    Args:
        foot: The body.
        face: Its face.
        ring: Distance of the ball's center from the z axis.
        start: Angle of the contact with the body, seen from the ball's center.
    """
    part = _named(union(_plate(), foot), "part")
    turn = 2 * math.pi * torch.rand(8000)
    angle = start + (-math.pi / 2 - start) * torch.rand(8000)
    size = RADIUS + 0.05 * (torch.rand(8000) - 0.5)
    rho, z = ring + size * angle.cos(), RADIUS + size * angle.sin()
    p = torch.stack([rho * turn.cos(), rho * turn.sin(), z], dim=-1)
    out = _round(part, [["plate/top", face]])(p)[0]
    return (out - (RADIUS - size)).abs().max().item()


def _boss_error() -> float:
    boss = _cylinder("boss", 0.4, -0.2, 1.0)
    return _foot_error(boss, "boss_circle", 0.4 + RADIUS, -math.pi)


def _sphere_error() -> float:
    height = 0.3
    ball = _named(sphere(radius=_t(0.4), center=_t(0.0, 0.0, height)), "ball")
    ring = math.sqrt((0.4 + RADIUS) ** 2 - (height - RADIUS) ** 2)
    contact = math.atan2(height - RADIUS, -ring) - 2 * math.pi
    return _foot_error(ball, "ball", ring, contact)


@pytest.mark.parametrize("error", [_hole_rim_error, _boss_error, _sphere_error])
def test_curved_edges_are_tori(error):
    """The normals are exact, so the rest is what the Newton steps leave."""
    assert error() < 1e-10


def test_plane_square_to_a_cylinder_takes_no_steps(monkeypatch):
    """The step count makes no difference to it, but to a sphere."""
    _set_steps(monkeypatch, 0)
    assert _hole_rim_error() < 1e-14 and _boss_error() < 1e-14
    _set_steps(monkeypatch, 2)
    assert _hole_rim_error() < 1e-14 and _boss_error() < 1e-14


@pytest.mark.parametrize("angle", [30.0, 90.0])
def test_tilted_hole_converges(angle, monkeypatch):
    """A tilted cylinder takes its steps: the default against many. The first step alone is not enough."""
    hole = _named(
        rotate(_cylinder("hole", 0.4, -3.0, 3.0), axis="x", angle=_t(angle)), "tilted"
    )
    part = _named(difference(_plate(), hole), "part")
    out = _round(part, [["plate/top", "hole_circle"]], 0.1)
    p = _points(20000, 0.9) * torch.tensor([1.0, 1.0, 0.3])
    default = out(p)
    _set_steps(monkeypatch, 12)
    reference = out(p)
    _set_steps(monkeypatch, 0)
    first = out(p)
    near = (reference.abs() < 0.03) & (reference != part(p))
    assert near.sum() > 100
    assert (default - reference)[near].abs().max() < 5e-6
    assert (first - reference)[near].abs().max() > 1e-3


def _drilled(change, both=None, face="plate/top") -> bool:
    """Whether the first step counts as exact for a hole that `change` moves (`both`: moves the plate too)."""
    hole = _named(change(_cylinder("hole", 0.4, -1.0, 1.0)), "moved")
    part = _named(difference(_plate(), hole), "part")
    if both is not None:
        part = _named(both(part), "all")
    tree = record_tree(part, _points(5, 1.0)[None])
    (plane,), (side,) = tree.resolve(face), tree.resolve("hole_circle")
    return tree.is_square_cut(plane, side)


def test_square_cut_is_known_from_the_structure():
    def shift(s: Shape) -> Shape:
        return translate(s, offset=_t(0.1, 0.2, 0.0))

    def spin(s: Shape) -> Shape:
        return rotate(s, axis="z", angle=_t(40.0))

    def tilt(s: Shape) -> Shape:
        return rotate(s, axis="x", angle=_t(0.0))  # the angle may change

    def turn(s: Shape) -> Shape:
        return rotate(s, rotation_vector=_t(0.0, 0.0, 0.0))

    def grow(s: Shape) -> Shape:
        return scale(s, factor=_t(1.2))

    def stretch(s: Shape) -> Shape:
        return scale(s, factor=_t(1.2, 1.0, 1.0))

    assert all(_drilled(change) for change in (shift, spin, grow))
    assert not any(_drilled(change) for change in (tilt, turn, stretch))
    # an op above both moves them together
    assert _drilled(shift, tilt) and _drilled(shift, turn) and _drilled(shift, grow)
    assert not _drilled(shift, stretch)
    # a plane along the axis
    assert not _drilled(shift, face="plate/right")


@pytest.mark.parametrize("radius", [0.19, 0.21, 0.5])
def test_rim_of_a_pin_thinner_than_the_ball_stays_sharp(radius):
    pin = _cylinder("pin", 0.2, 0.0, 1.0)
    p = _points(20000, 0.4, (0.0, 0.0, 0.9))
    out = _round(pin, [["end", "pin_circle"]], radius)(p)
    assert torch.equal(out, pin(p)) == (radius > 0.2)


def test_first_step_alone_is_not_enough_for_a_sphere(monkeypatch):
    _set_steps(monkeypatch, 0)
    assert _sphere_error() > 1e-3
    _set_steps(monkeypatch, 1)
    assert _sphere_error() < 1e-4


def test_crossing_cylinders_converge(monkeypatch):
    """No closed form: the default against many steps."""
    first = _cylinder("a", 0.4, -2.0, 2.0)
    disk = _named(circle(radius=_t(0.3), center=_t(0.0, 0.4), plane="yz"), "b_circle")
    second = _named(extrude(disk, axis="x", min=_t(-2.0), max=_t(2.0)), "b")
    out = _round(_named(union(first, second), "part"), [["a_circle", "b_circle"]])
    p = _points(20000, 1.0)
    default = out(p)
    _set_steps(monkeypatch, 12)
    reference = out(p)
    near = reference.abs() < 0.03
    assert (default - reference)[near].abs().max() < 5e-3 * RADIUS


def _lens() -> Shape:
    balls = [
        _named(sphere(radius=_t(0.6), center=_t(0.0, 0.0, z)), name)
        for name, z in (("low", -0.3), ("high", 0.3))
    ]
    return _named(intersection(*balls), "lens")


@pytest.mark.parametrize("name", ["box", "bracket", "sharp wedge", "lens"])
def test_limit_changes_nothing_near_the_surface(name, monkeypatch):
    """A ball may change the field only next to its edge (_room). The surface and the field around it stay."""
    if name == "box":
        part, edges = _box("cube", (1.0, 1.2, 0.8)), BOX_EDGES
    elif name == "bracket":
        part = _named(union(_plate(), _cylinder("boss", 0.4, -0.2, 0.7)), "part")
        edges = [["plate/top", "boss_circle"], ["boss/end", "boss_circle"]]
    elif name == "sharp wedge":  # 20 degrees
        turned = rotate(
            _box("b", (6.0, 6.0, 3.0), (0.0, 0.0, -1.5)), axis="y", angle=_t(160.0)
        )
        flat = _box("a", (6.0, 6.0, 3.0), (0.0, 0.0, -1.5))
        part = _named(intersection(flat, _named(turned, "turned")), "part")
        edges = [["a/top", "b/top"]]
    else:
        part, edges = _lens(), [["low", "high"]]
    p = _points(20000, 1.2)
    limited = _round(part, edges, 0.15)(p)
    module = sys.modules["torchcad.stdlib.operations.fillet"]
    for constant in ("ROOM_SLOPE", "DEPTH", "REACH"):
        monkeypatch.setattr(module, constant, 1e3)
    free = _round(part, edges, 0.15)(p)
    near = free.abs() < 2 * 0.15
    assert near.any() and torch.equal(limited[near], free[near])
    assert torch.equal(limited > 0, free > 0)
    if name != "bracket":
        assert not torch.equal(limited, free)


# ---- bodies that touch ----


def _inside_strip(half: float) -> Tensor:
    """Points around the round inside edge at x = 0.5, z = 0, outside the wall."""
    return torch.rand(20000, 3) * torch.tensor([0.25, 2 * half, 0.3]) + torch.tensor(
        [0.5, -half, -0.1]
    )


@pytest.mark.parametrize("order", ["plate first", "wall first"])
@pytest.mark.parametrize("width", [1.0, 4.0, 5.0])
@pytest.mark.parametrize("sunk", [0.0, 1e-9, -1e-9, 1e-3, 0.05])
def test_wall_that_stands_on_a_plate(sunk, width, order):
    """The wall's bottom is hidden: the field inside is the one of a wall that reaches far into the plate."""

    def part(low: float) -> Shape:
        wall = _box("wall", (1.0, width, 2.0 - low), (0.0, 0.0, 1.0 + low / 2))
        bodies = [_plate(), wall] if order == "plate first" else [wall, _plate()]
        return _round(_named(union(*bodies), "part"), [["plate/top", "wall/right"]])

    p = _inside_strip(min(width, 4.0) / 2)
    out, exact = part(-sunk)(p), part(-0.4)(p)
    assert (exact < -0.05).any()
    torch.testing.assert_close(out, exact, rtol=0, atol=1e-8)
    # on the hidden plane, under the arc: the distance to the arc
    p = torch.tensor([[0.55, 0.0, 0.0]])
    arc = math.hypot(RADIUS - 0.05, RADIUS) - RADIUS
    assert part(-sunk)(p).item() == pytest.approx(-arc, abs=1e-8)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("move", ["mirror", "tilt"])
def test_touching_faces_that_are_not_known_to_be_parallel(move, dtype):
    """Normals known only per design, and a gap of rounding size."""
    torch.set_default_dtype(dtype)

    def turned(shape: Shape, name: str) -> Shape:
        if move == "mirror":
            return _named(mirror(shape, plane="xy", offset=_t(0.0)), name)
        return _named(rotate(shape, axis="y", angle=_t(33.0)), name)

    def part(low: float) -> Shape:
        size, middle = (1.0, 1.0, 2.0 - low), (0.0, 0.0, 1.0 + low / 2)
        bodies = turned(_plate(), "low"), turned(_box("wall", size, middle), "high")
        return _round(_named(union(*bodies), "part"), [["plate/top", "wall/right"]])

    p = _inside_strip(0.5)
    if move == "mirror":
        p = p * torch.tensor([1.0, 1.0, -1.0])
    else:
        angle = math.radians(33.0)
        c, s = math.cos(angle), math.sin(angle)
        p = p @ torch.tensor([[c, 0.0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]])
    exact = part(-0.4)(p)
    assert (exact < -0.05).any()
    torch.testing.assert_close(part(0.0)(p), exact, rtol=0, atol=1e-5)


def test_wall_just_above_a_plate_keeps_the_gap():
    """The wall's bottom is a surface there."""
    wall = _box("wall", (1.0, 1.0, 2.0), (0.0, 0.0, 1.001))
    part = _named(union(_plate(), wall), "part")
    out = _round(part, [["plate/top", "wall/right"]])
    p = torch.tensor([[0.55, 0.0, 0.0005], [0.55, 0.0, 0.002]])
    torch.testing.assert_close(
        out(p)[0], torch.tensor([0.0005, -0.001]), rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("angle", [-10.0, 10.0])
def test_leaning_wall_keeps_its_solid(angle):
    """A bottom that is not parallel to the plate: the fill still ends at it above the plate."""
    wall = _box("wall", (1.0, 1.0, 2.0), (0.0, 0.0, 1.0))
    part = _named(
        union(_plate(), _named(rotate(wall, axis="y", angle=_t(angle)), "turned")),
        "part",
    )
    edges = [["plate/top", "wall/right"]]
    out = _round(part, edges)
    p = _points(20000, 0.4, (0.5, 0.0, 0.1))
    tree = record_tree(part, p[None])
    module = sys.modules["torchcad.stdlib.operations.fillet"]
    balls = module._balls(tree, edges, _t(RADIUS))
    plain = module._round_edges(tree, [replace(ball, limits={}) for ball in balls])
    assert torch.equal(out(p) < 0, plain < 0)
    assert (out(p) <= plain + 1e-12).all()


@pytest.mark.parametrize("sunk", [0.0, 1e-3])
@pytest.mark.parametrize("order", ["plate first", "boss first"])
def test_boss_that_stands_on_a_plate(sunk, order):
    def part(low: float) -> Shape:
        bodies = [_plate(), _cylinder("boss", 0.4, low, 1.0)]
        bodies = bodies if order == "plate first" else bodies[::-1]
        return _round(_named(union(*bodies), "part"), [["plate/top", "boss_circle"]])

    p = _points(20000, 0.7)
    p = p[p[:, :2].norm(dim=-1) > 0.4]
    torch.testing.assert_close(part(-sunk)(p), part(-0.4)(p), rtol=0, atol=1e-12)


def test_ring_on_a_shaft():
    """The bore lies on the shaft: a curved hidden face."""

    def part(bore: float) -> Shape:
        disk, hole = _cylinder("disk", 0.8, -0.5, 0.5), _cylinder("bore", bore, -1, 1)
        ring = _named(difference(disk, hole), "ring")
        both = _named(union(_cylinder("shaft", 0.4, -2.0, 2.0), ring), "part")
        return _round(both, [["shaft_circle", "disk/end"]])

    p = _points(20000, 0.3, (0.55, 0.0, 0.5))
    p = p[p[:, :2].norm(dim=-1) > 0.4]
    torch.testing.assert_close(part(0.4)(p), part(0.2)(p), rtol=0, atol=1e-12)


def test_hole_that_ends_at_the_top_of_a_plate():
    """The outside edge of a hole whose end lies on the plate's top."""

    def part(top: float) -> Shape:
        hole = _cylinder("hole", 0.4, -1.0, top)
        part = _named(difference(_plate(), hole), "part")
        return _round(part, [["plate/top", "hole_circle"]])

    p = _points(20000, 0.7)
    p = p[p[:, :2].norm(dim=-1) > 0.35]
    torch.testing.assert_close(part(0.0)(p), part(1.0)(p), rtol=0, atol=1e-12)


def _flush_hole(radius: float = 0.35) -> dict:
    """A program: a hole that ends at the top of a plate, z = 0, with a round rim."""
    disk = {"type": "circle", "radius": radius, "center": [0, 0], "plane": "xy"}
    shapes = {
        "plate": {"type": "box", "size": [1.6, 1.4, 0.4], "center": [0, 0, -0.2]},
        "disk": disk,
        "hole": {
            "type": "extrude",
            "shape": "disk",
            "axis": "z",
            "min": -0.6,
            "max": 0.0,
        },
        "sharp": {"type": "difference", "shapes": ["plate", "hole"]},
        "part": {
            "type": "fillet",
            "shape": "sharp",
            "edges": [["plate/top", "disk"]],
            "radius": "$r",
        },
    }
    sides = {axis: [-1.2, 1.2] for axis in "xyz"}
    return {
        "params": {"r": 0.12},
        "bounds": {**sides, "resolution": 32, "batch_size": 1},
        "shapes": shapes,
        "output": "part",
    }


def test_field_over_a_flush_hole_does_not_jump():
    """Not at the axis, where the cylinder has no normal, and not at the seams of the ball (z = -0.12)."""
    field = _program(_flush_hole(), torch.float64).get_shape()
    z = torch.cat([torch.arange(-0.3, 0.3, 1e-3) + 1e-4, torch.zeros(1)])
    axis = torch.stack([0 * z, 0 * z, z], dim=-1)
    assert field(axis)[0, -1] > 0.2  # the hole's end is no surface
    for rho in (0.0, 0.1, 0.2, 0.3):
        for turn in torch.linspace(0, 2 * math.pi, 5):
            line = axis + rho * torch.stack([turn.cos(), turn.sin(), 0 * turn])
            here = field(line)
            for step in torch.eye(3) * 1e-3:
                assert (field(line + step) - here).abs().max() < 4e-3


def _components(faces: Tensor, count: int) -> int:
    """Number of connected parts of a mesh, without unused nodes."""
    label = torch.arange(count)
    while True:
        low = label[faces].amin(dim=1, keepdim=True).expand(-1, 3)
        new = label.scatter_reduce(0, faces.reshape(-1), low.reshape(-1), "amin")
        if torch.equal(new, label):
            return len(label[faces].unique())
        label = new


@pytest.mark.parametrize("hole", [0.35, 0.6])
@pytest.mark.parametrize("resolution", [32, 48])
def test_mesh_of_a_flush_hole_has_no_extra_parts(resolution, hole):
    """0.6: the middle of the hole is far from the round edge."""
    program = _program(_flush_hole(hole))
    mesh = program.mesh(resolution=resolution)
    points, faces = mesh.vertices[0].detach(), mesh.faces[0].long()
    cell = 2.4 / resolution
    assert program.get_shape()(points).abs().max() < 0.5 * cell
    assert _components(faces, len(points)) == 1


def _wall_on_plate(low: Tensor, radius: Tensor) -> Shape:
    """[B, 1] height of the wall's bottom, [B, 1] radius."""
    one = torch.ones_like(low)
    plate = _named(box(size=torch.cat([4 * one, 4 * one, 0.8 * one], 1)), "plate")
    size = torch.cat([one, one, 2.0 - low], 1)
    center = torch.cat([0 * one, 0 * one, 1.4 + low / 2], 1)
    wall = _named(box(size=size, center=center), "wall")
    part = _named(union(plate, wall), "part")
    return fillet(part, edges=[["plate/top", "wall/right"]], radius=radius)


def test_batch_of_walls_that_touch_overlap_and_float():
    p = _points(5000, 0.4, (0.5, 0.0, 0.4))
    low, radius = torch.tensor([[0.0], [-0.1], [0.01]]), torch.tensor([[0.1], [0.2], [0.15]])  # fmt: skip
    batch = _wall_on_plate(low, radius)(p)
    for i in range(3):
        one = _wall_on_plate(low[i : i + 1], radius[i : i + 1])(p)
        torch.testing.assert_close(batch[i], one[0], rtol=0, atol=1e-13)


def test_gradients_of_a_wall_that_touches_are_finite():
    p = _points(5000, 0.4, (0.5, 0.0, 0.4)).requires_grad_()
    values = [torch.zeros(1, 1).requires_grad_(), _t(RADIUS).requires_grad_()]
    for grad in torch.autograd.grad(_wall_on_plate(*values)(p).sum(), [p, *values]):
        assert grad.isfinite().all()


# ---- gradients, batches, traces ----


def _bracket(radius: Tensor, boss: Tensor, center: Tensor) -> Shape:
    disk = _named(circle(radius=boss, center=center, plane="xy"), "boss_circle")
    low, high = torch.zeros_like(boss), torch.ones_like(boss)
    size = _t(4.0, 4.0, 0.8).expand(len(boss), 3)
    plate = _named(box(size=size), "plate")
    column = _named(extrude(disk, axis="z", min=low, max=high), "boss")
    part = _named(union(plate, column), "part")
    edges = [["plate/top", "boss_circle"], ["boss/end", "boss_circle"]]
    return fillet(part, edges=edges, radius=radius)


def test_gradients_match_finite_differences():
    p = _points(500, 0.8, (0.0, 0.0, 0.5))
    center = _t(0.1, 0.0)
    values = [_t(RADIUS).requires_grad_(), _t(0.4).requires_grad_()]
    weights = torch.rand(500)

    def total(radius: Tensor, boss: Tensor) -> Tensor:
        return (_bracket(radius, boss, center)(p)[0] * weights).sum()

    grads = torch.autograd.grad(total(*values), values)
    h = 1e-6
    for i, grad in enumerate(grads):
        ahead, behind = (
            [v.detach().clone() for v in values],
            [v.detach().clone() for v in values],
        )
        ahead[i] += h
        behind[i] -= h
        slope = (total(*ahead) - total(*behind)) / (2 * h)
        assert abs(grad.item() - slope.item()) < 1e-3 * abs(slope.item())


def test_graph_only_where_needed():
    """No gradient graph without a tensor that needs one. Inference mode has no autograd: central differences."""
    p = _points(500, 0.8, (0.0, 0.0, 0.5))
    part = _bracket(_t(RADIUS), _t(0.4), _t(0.0, 0.0))
    out = part(p)
    assert not out.requires_grad
    assert torch.equal(part(p.clone().requires_grad_()), out)
    with torch.inference_mode():
        torch.testing.assert_close(part(p), out, rtol=0, atol=1e-5)


def test_batch_equals_single_designs():
    p = _points(3000, 0.8, (0.0, 0.0, 0.5))
    radius, boss = (
        torch.tensor([[0.1], [0.2], [0.15]]),
        torch.tensor([[0.4], [0.3], [0.5]]),
    )
    batch = _bracket(radius, boss, torch.zeros(3, 2))(p)
    for i in range(3):
        one = _bracket(radius[i : i + 1], boss[i : i + 1], torch.zeros(1, 2))(p)
        torch.testing.assert_close(batch[i], one[0], rtol=0, atol=1e-13)


CONFIG = {
    "params": {"r": 0.1, "boss": 0.25},
    "bounds": {
        "x": [-1, 1],
        "y": [-1, 1],
        "z": [-1, 1],
        "resolution": 32,
        "batch_size": 1,
    },
    "shapes": {
        "plate": {"type": "box", "size": [1.4, 1.2, 0.4], "center": [0, 0, 0]},
        "boss_circle": {
            "type": "circle",
            "radius": "$boss",
            "center": [0, 0],
            "plane": "xy",
        },
        "boss": {
            "type": "extrude",
            "shape": "boss_circle",
            "axis": "z",
            "min": 0.0,
            "max": 0.7,
        },
        "bracket": {"type": "union", "shapes": ["plate", "boss"]},
        "part": {
            "type": "fillet",
            "shape": "bracket",
            "edges": [["plate/top", "boss_circle"], ["plate/left", "plate/front"]],
            "radius": "$r",
        },
    },
    "output": "part",
}


def _program(config: dict = CONFIG, dtype=torch.float32) -> CADProgram:
    torch.set_default_dtype(dtype)
    params = {k: torch.tensor([[v]]) for k, v in config["params"].items()}
    return CADProgram(config, params)


def test_yaml_program_meshes():
    mesh = _program().mesh(resolution=32)
    assert len(mesh.vertices[0]) > 100


def test_compiled_tape_equals_eager():
    """The compiler traces the op as it is (here without a transform on a face's path)."""
    prog = _program()
    p = _points(2000, 1.0)
    incremental.clear()
    compiled = compile_program(prog, "cpu", torch.float32)
    (out,) = interp.run(compiled.lowered.tape, p, compiled.param_buffer()).values()
    (eager,) = body_outputs(prog, p, {}).values()
    torch.testing.assert_close(out, eager, rtol=0, atol=1e-6)


def test_outer_recorder_sees_every_node_once():
    prog = _program()
    p = _points(100, 1.0)
    with taps.record(prog) as recorder:
        out = prog.get_shape()(p)
    with taps.record(prog) as plain:
        prog.get_shape().inputs[0](p)  # the sharp bracket
    # then the nodes the fillet adds: its faces and margins (test_fillet_faces.py)
    names = [path for path, node in recorder.nodes.items() if node.fillet is None]
    assert names == ["part", *(f"part/{path}" for path in plain.nodes)]
    assert torch.equal(recorder.values["part"], out)
    assert torch.equal(prog.get_shape()(p), out)


def test_pruned_outer_recorder():
    """record(only=...) skips nodes the fillet needs. The target keeps its value."""
    prog = _program()
    p = _points(100, 1.0)
    target = "part/bracket/boss/boss_circle"
    with taps.record(prog) as full:
        prog.get_shape()(p)
    with taps.record(prog, only=[target]) as pruned:
        prog.get_shape()(p)
    assert torch.equal(pruned.values[target], full.values[target])


# ---- errors ----


def _refused(name: str) -> Shape:
    """A shape with an op that has no rule between the plate and the top."""
    plate, ball = (
        _plate(),
        _named(sphere(radius=_t(0.4), center=_t(0.0, 0.0, 0.0)), "ball"),
    )
    if name == "shell":
        return shell(plate, thickness=0.1)
    if name == "blend_union":
        return blend_union(plate, ball, kind="cubic", radius=0.1)
    if name == "smooth_difference":
        return smooth_difference(plate, ball, k=10.0)
    return _round(plate, [["top", "left"]])


@pytest.mark.parametrize(
    "name", ["shell", "blend_union", "smooth_difference", "fillet"]
)
def test_op_without_a_rule_is_refused(name):
    part = _named(union(_named(_refused(name), "odd"), _box("post", (1, 1, 2))), "part")
    with pytest.raises(NotImplementedError, match=r"plate/top.*odd"):
        _round(part, [["plate/top", "post/left"]])(_points(10, 1.0))
    # next to the path it is a sibling like any other
    _round(part, [["post/top", "post/left"]])(_points(10, 1.0))


def test_revolve_sides_are_refused():
    ring = _named(circle(radius=_t(0.1), center=_t(0.4, 0.0), plane="xz"), "ring")
    part = _named(
        revolve(ring, axis="z", start_angle=_t(0.0), end_angle=_t(90.0)), "bend"
    )
    with pytest.raises(NotImplementedError, match="swept"):
        _round(part, [["swept/ring", "wedge/end"]])(_points(10, 1.0))
    with pytest.raises(NotImplementedError, match="angle caps"):
        _round(part, [["wedge/start", "wedge/end"]])(_points(10, 1.0))


def test_unnamed_input_is_refused():
    inner = translate(_plate(), offset=_t(0.1, 0.0, 0.0))  # no name
    part = _named(translate(inner, offset=_t(0.1, 0.0, 0.0)), "part")
    with pytest.raises(ValueError, match="without a name"):
        _round(part, [["plate/top", "plate/left"]])(_points(10, 1.0))


def test_face_names():
    part = _named(union(_plate(), _box("post", (1.0, 1.0, 2.0))), "part")
    p = _points(10, 1.0)
    with pytest.raises(ValueError, match="ambiguous.*plate/top.*post/top"):
        _round(part, [["top", "plate/left"]])(p)
    with pytest.raises(ValueError, match="no face 'lid'.*post/top"):
        _round(part, [["lid", "plate/left"]])(p)
    with pytest.raises(ValueError, match="several faces.*plate/top"):
        _round(part, [["plate", "post/left"]])(p)
    with pytest.raises(ValueError, match="twice"):
        _round(part, [["plate/top", "part/plate/top"]])(p)


def _two_copies(lift: float) -> Shape:
    """A box "p" twice in a union, with one name. The second one is in a block: its top lies `lift` above the block's."""
    size = (1.0, 1.0, 1.0)
    second = _box("p", size, (1.0, 0.0, lift))
    block = _box("block", (1.6, 1.6, 1.0), (1.0, 0.0, 0.0))
    return _named(union(_box("p", size, (-1.0, 0.0, 0.0)), second, block), "part")


def test_face_of_a_node_called_twice():
    """A name without call numbers means every call."""
    part = _two_copies(0.4)
    p = _points(20000, 1.6)
    tree = record_tree(part, p[None])
    assert tree.resolve("p/right") == ["part/p/right", "part/p#2/right"]
    assert tree.resolve("p#2/right") == ["part/p#2/right"]
    assert tree.edges("p/right", "p/top") == [
        ("part/p/right", "part/p/top"),
        ("part/p#2/right", "part/p#2/top"),
    ]
    assert len(tree.edges("p/top", "block/right")) == 2
    sharp, both = part(p), _round(part, [["p/right", "p/top"]])(p)
    second = _round(part, [["p#2/right", "p#2/top"]])(p)
    here = p[:, 0] > 0
    assert torch.equal(both[:, here], second[:, here])
    assert torch.equal(second[:, ~here], sharp[:, ~here])
    assert (both != sharp)[:, ~here].any() and (both != sharp)[:, here].any()


def test_a_call_without_the_edge_changes_nothing():
    part = _two_copies(-0.4)  # the edge of the second box is inside the block
    p = _points(20000, 1.6)
    sharp, out = part(p), _round(part, [["p/right", "p/top"]])(p)
    surface = sharp.abs() < 0.05
    assert torch.equal(
        (out != sharp) & surface & (p[:, 0] > 0), torch.zeros_like(surface)
    )
    assert ((out != sharp) & surface & (p[:, 0] < 0)).any()


@pytest.mark.parametrize(
    "edges", [[], "top", [["top"]], [["top", "top"]], [["top", 1]]]
)
def test_bad_edges(edges):
    with pytest.raises(ValueError, match="edge"):
        _round(_plate(), edges)


@pytest.mark.parametrize("radius", [0.0, -0.1])
def test_radius_must_be_positive(radius):
    with pytest.raises(ValueError, match="radius > 0"):
        _round(_plate(), [["top", "left"]], radius)


# ---- remembered results ----


def test_remembered_results_change_no_value(monkeypatch):
    part = _named(union(_plate(), _cylinder("boss", 0.4, -0.2, 1.0)), "part")
    edges = [["plate/top", "boss_circle"], ["plate/top", "plate/right"]]
    p = _points(5000, 1.0)
    calls = []
    inner = Tree._evaluate
    monkeypatch.setattr(
        Tree, "_evaluate", lambda *args: calls.append(0) or inner(*args)
    )
    remembered = _round(part, edges)(p)
    with_memory = len(calls)

    evaluate = Tree.evaluate

    def forget(tree, *args):
        tree._evaluated.clear()
        return evaluate(tree, *args)

    monkeypatch.setattr(Tree, "evaluate", forget)
    calls.clear()
    assert torch.equal(_round(part, edges)(p), remembered)
    assert with_memory < len(calls)


# ---- another implementation ----


def _load_oracle(folder: Path):
    """The other fillet function, loaded from outside the repo. It must not replace the registered one."""
    ours = SHAPE_LOADERS["fillet"], NODE_SCHEMA["fillet"]
    module = None
    names = {
        "torchcad.stdlib.operations.edge_blend": "edge_blend.py",
        "fillet_oracle": "fillet.py",
    }
    try:
        for name, file in names.items():
            spec = importlib.util.spec_from_file_location(name, folder / file)
            assert spec is not None and spec.loader is not None
            module = sys.modules[name] = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
    finally:
        SHAPE_LOADERS["fillet"], NODE_SCHEMA["fillet"] = ours
        for name in names:
            sys.modules.pop(name, None)
    assert module is not None
    return module.fillet


@pytest.mark.skipif(
    "TORCHCAD_FILLET_ORACLE" not in os.environ, reason="no other implementation given"
)
def test_first_step_equals_the_oracle(monkeypatch):
    oracle = _load_oracle(Path(os.environ["TORCHCAD_FILLET_ORACLE"]))
    _set_steps(monkeypatch, 0)
    boss = _named(union(_plate(), _cylinder("boss", 0.4, -0.2, 1.0)), "part")
    hole = _named(difference(_plate(), _cylinder("hole", 0.4, -1.0, 1.0)), "part")
    cases = [
        ("box", _box("cube", (1.0, 1.2, 1.4)), BOX_EDGES, 1e-11),
        ("boss", boss, [["plate/top", "boss_circle"]], 1e-4),
        ("hole", hole, [["plate/top", "hole_circle"]], 1e-4),
    ]
    p = _points(10000, 1.0)
    for name, shape, edges, tolerance in cases:
        sharp = shape(p)
        theirs = oracle(shape, edges=edges, radius=_t(RADIUS))(p)
        near = sharp.abs() < 0.1
        difference_ = (_round(shape, edges)(p) - theirs)[near].abs().max().item()
        print(f"{name}: largest difference near the surface {difference_:.2e}")
        assert difference_ < tolerance
