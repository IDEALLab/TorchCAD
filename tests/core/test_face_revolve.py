"""Rectangle edges and revolve faces (eager, CPU).

1. rectangle and rectangle_sharp values bit-identical to the formula before edges; 4 straight edges named by
   the 3D axis of their normal (as the box faces).
2. extrude of a rectangle: flat sides. revolve (full) of a rectangle: cylinders (axial) and annuli (flat);
   of a circle: a torus (axial); of a turned rectangle: cones (axial).
3. The revolve declares the axis: every gradient line of an axial face meets it (oracle).
4. Ownership: the real profile owns, its mirror copy (-r) does not. Partial revolves raise.
"""

from types import SimpleNamespace

import pytest
import torch

from tests.taps_helpers import program, table_of
from torchcad.compiler import taps
from torchcad.program import CADProgram
from torchcad.stdlib.primitives import rectangle, rectangle_sharp

DTYPE = torch.float64
PROFILE = {
    "type": "rectangle",
    "size": [0.2, 0.6],
    "center": [0.4, 0.1],
    "plane": "xy",
}


def tube(end_angle: float = 360.0, profile: dict = PROFILE) -> CADProgram:
    shapes = {
        "profile": profile,
        "tube": {
            "type": "revolve",
            "shape": "profile",
            "axis": "y",
            "start_angle": 0.0,
            "end_angle": end_angle,
        },
    }
    return program(shapes, "tube")


def meets_axis(prog: CADProgram, face: str) -> float:
    """Largest distance between the face field's gradient lines (at spread points) and its declared axis."""
    point, direction = (t[0].to(DTYPE) for t in taps.face_axis(prog, face))
    torch.manual_seed(0)
    p = (torch.rand(40, 3, dtype=DTYPE) * 3 - 1.5).requires_grad_(True)
    _, recorder = taps.eager_taps(prog, p, {})
    (n,) = torch.autograd.grad(recorder.values[face].sum(), p)
    cross = torch.cross(n, direction.expand_as(n), dim=-1)
    keep = cross.norm(dim=-1) > 1e-6
    return float(
        (
            ((p.detach() - point) * cross).sum(-1).abs()[keep]
            / cross.norm(dim=-1)[keep]
        ).max()
    )


def rectangle_before_edges(p, center, size, plane, exact):
    """The rectangle formula before edges (copy)."""
    ax1, ax2 = {"xy": (0, 1), "xz": (0, 2), "yz": (1, 2)}[plane]
    q = torch.abs(p[..., [ax1, ax2]] - center.unsqueeze(1)) - (size / 2).unsqueeze(1)
    m = q.max(dim=-1).values
    return (
        torch.where(m > 0, torch.norm(torch.clamp(q, min=0), dim=-1), m) if exact else m
    )


@pytest.mark.parametrize("plane", ["xy", "xz", "yz"])
@pytest.mark.parametrize("make, exact", [(rectangle, True), (rectangle_sharp, False)])
def test_rectangle_values_unchanged(make, exact, plane):
    torch.manual_seed(0)
    center = torch.randn(3, 2, dtype=DTYPE)
    size = torch.rand(3, 2, dtype=DTYPE) + 0.1
    p = torch.randn(3, 500, 3, dtype=DTYPE) * 2
    assert torch.equal(
        make(size=size, center=center, plane=plane)(p),
        rectangle_before_edges(p, center, size, plane, exact),
    )


@pytest.mark.parametrize(
    "plane, names",
    [
        ("xy", ["right", "left", "back", "front"]),
        ("xz", ["right", "left", "top", "bottom"]),
        ("yz", ["back", "front", "top", "bottom"]),
    ],
)
def test_rectangle_edges_are_named_by_their_normal(plane, names):
    table = table_of(program({"profile": {**PROFILE, "plane": plane}}, "profile"))
    assert [table.nodes[c].name for c in table.nodes["profile"].children] == names
    assert all(
        table.nodes[c].face == "straight" for c in table.nodes["profile"].children
    )


def test_extruded_rectangle_has_flat_sides():
    shapes = {
        "profile": PROFILE,
        "bar": {
            "type": "extrude",
            "shape": "profile",
            "axis": "z",
            "min": 0.0,
            "max": 1.0,
        },
    }
    table = table_of(program(shapes, "bar"))
    for name in ["right", "left", "back", "front", "start", "end"]:
        face = f"bar/profile/{name}" if name not in ("start", "end") else f"bar/{name}"
        assert taps.face_kind(table, face) == "flat", name


def test_revolved_rectangle_is_a_tube():
    prog = tube()
    table = table_of(prog)
    kinds = {
        name: taps.face_kind(table, f"tube/swept/profile/{name}")
        for name in ["right", "left", "back", "front"]
    }
    # cylinders, annuli
    assert kinds == {
        "right": "axial",
        "left": "axial",
        "back": "flat",
        "front": "flat",
    }
    for name in ["right", "left"]:
        assert meets_axis(prog, f"tube/swept/profile/{name}") < 1e-9


def test_revolved_circle_is_a_torus():
    shapes = {
        "ring": {"type": "circle", "radius": 0.15, "center": [0.6, 0.0], "plane": "xy"},
        "torus": {
            "type": "revolve",
            "shape": "ring",
            "axis": "y",
            "start_angle": 0.0,
            "end_angle": 360.0,
        },
    }
    prog = program(shapes, "torus")
    assert taps.face_kind(table_of(prog), "torus/swept/ring") == "axial"
    assert meets_axis(prog, "torus/swept/ring") < 1e-9


def test_turned_profile_makes_cones():
    shapes = {
        "profile": PROFILE,
        "turned": {"type": "rotate", "shape": "profile", "axis": "z", "angle": 20.0},
        "cone": {
            "type": "revolve",
            "shape": "turned",
            "axis": "y",
            "start_angle": 0.0,
            "end_angle": 360.0,
        },
    }
    prog = program(shapes, "cone")
    # no longer across the axis
    assert taps.face_kind(table_of(prog), "cone/swept/turned/profile/back") == "axial"
    assert meets_axis(prog, "cone/swept/turned/profile/back") < 1e-9


def test_mirror_copy_does_not_own():
    """The revolve evaluates the profile at +r and at -r (profile#2): on the outer cylinder only +r owns."""
    prog = tube()
    p = torch.tensor([[0.0, 0.1, 0.5]], dtype=DTYPE)  # radius 0.5, height 0.1
    _, recorder = taps.eager_taps(prog, p, {})
    table, values = taps.NodeTable(recorder.nodes), recorder.values
    assert taps.margin(table, values, "tube/swept/profile/right")[0, 0] < 0
    assert taps.margin(table, values, "tube/swept/profile#2/right")[0, 0] > 0


def revolve_before_faces(p, size, center, start_deg, end_deg):
    """The revolve formula before faces (copy), about y, of a rectangle in xy: one row of angles per design."""
    r = torch.sqrt(p[..., 0] ** 2 + p[..., 2] ** 2)
    pos = torch.stack([r, p[..., 1], torch.zeros_like(r)], -1)
    neg = torch.stack([-r, p[..., 1], torch.zeros_like(r)], -1)
    d_2d = torch.minimum(
        rectangle_before_edges(pos, center, size, "xy", True),
        rectangle_before_edges(neg, center, size, "xy", True),
    )
    start, end = start_deg * torch.pi / 180, end_deg * torch.pi / 180
    d_start = p[..., 0] * -torch.sin(start) + p[..., 2] * torch.cos(start)
    d_end = p[..., 0] * torch.sin(end) + p[..., 2] * -torch.cos(end)
    small = (end - start) * (180.0 / torch.pi) <= 180.0
    d_angular = torch.where(
        small, torch.maximum(-d_start, -d_end), torch.minimum(-d_start, -d_end)
    )
    full = (end_deg - start_deg).abs() >= 360.0 - 1e-6
    return torch.where(full, d_2d, torch.maximum(d_2d, d_angular))


# full, small span, large span: one batch
ANGLES = [
    [0.0, 360.0],
    [0.0, 90.0],
    [30.0, 300.0],
]


def mixed_tube():
    """The tube with 3 designs of different spans in one batch, built directly (batched angles)."""
    from torchcad.stdlib.operations.revolve import revolve

    size, center = (
        torch.tensor([[0.2, 0.6]] * 3, dtype=DTYPE),
        torch.tensor([[0.4, 0.1]] * 3, dtype=DTYPE),
    )
    angles = torch.tensor(ANGLES, dtype=DTYPE)
    profile = rectangle(size=size, center=center, plane="xy")
    profile.name = "profile"
    return (
        revolve(profile, axis="y", start_angle=angles[:, :1], end_angle=angles[:, 1:]),
        size,
        center,
        angles,
    )


def test_partial_revolve_values_unchanged():
    tube_shape, size, center, angles = mixed_tube()
    torch.manual_seed(0)
    p = torch.randn(3, 500, 3, dtype=DTYPE)
    expected = revolve_before_faces(p, size, center, angles[:, :1], angles[:, 1:])
    assert torch.equal(tube_shape(p), expected)


def test_partial_revolve_caps_are_flat():
    table = table_of(tube(270.0))
    for name in ["start", "end"]:
        assert taps.face_kind(table, f"tube/wedge/{name}") == "flat"
    assert taps.face_kind(table, "tube/swept/profile/right") == "axial"


def test_partial_revolve_ownership_per_design():
    """On the outer cylinder at 180 deg: inside the large span (30 .. 300), outside the small one (0 .. 90)."""
    tube_shape, *_ = mixed_tube()
    # radius 0.5 at angle 180 about y
    p = torch.tensor([[[-0.5, 0.1, 0.0]]] * 3, dtype=DTYPE)
    kinds = SimpleNamespace(
        config={
            "shapes": {"tube": {"type": "revolve"}, "profile": {"type": "rectangle"}}
        }
    )
    with taps.record(kinds) as recorder:
        tube_shape.name = "tube"
        tube_shape(p)
    table, values = taps.NodeTable(recorder.nodes), recorder.values
    margin = taps.margin(table, values, "tube/swept/profile/right")[:, 0]
    assert margin[0] < 0 and margin[1] > 0 and margin[2] < 0  # full, 0 .. 90, 30 .. 300


def test_cap_owns_its_end_face():
    """The end cap of the 0 .. 90 design at 90 deg: the profile's cross-section there (r 0.3 .. 0.5, y -0.2 .. 0.4)."""
    prog = tube(90.0)
    # on the cap (90 deg is +z); past the rim
    p = torch.tensor([[0.0, 0.1, 0.4], [0.0, 0.1, 0.8]], dtype=DTYPE)
    _, recorder = taps.eager_taps(prog, p, {})
    margin = taps.margin(
        taps.NodeTable(recorder.nodes), recorder.values, "tube/wedge/end"
    )[0]
    assert margin[0] < 0 and margin[1] > 0
