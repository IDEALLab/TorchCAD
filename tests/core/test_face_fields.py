"""Face fields: a box's 6 faces as named children, read by taps (eager, CPU).

1. box and box_sharp values bit-identical to the formula before faces (copied below).
2. The 6 faces are taps (box1/top, ...), flat, and equal their plane's signed distance.
3. Ownership: margin < 0 on a face's own patch, > 0 on its plane past an edge.
4. Two boxes as two bodies: the shared-body trace does not mix up their equally named faces.
"""

from typing import Any

import pytest
import torch

from tests.taps_helpers import program, record
from torchcad.compiler import taps
from torchcad.compiler.program import body_outputs, shared_body_outputs
from torchcad.program import CADProgram
from torchcad.stdlib.primitives import box, box_sharp

DTYPE = torch.float64
FACES = {  # name -> (axis, sign)
    "right": (0, 1.0),
    "left": (0, -1.0),
    "back": (1, 1.0),
    "front": (1, -1.0),
    "top": (2, 1.0),
    "bottom": (2, -1.0),
}
SIZE = [1.0, 0.5, 0.375]  # exact in float32, the program's param dtype
CENTER = [0.125, -0.25, 0.375]


def box_before_faces(p, center, size, exact):
    """The box formula before faces (copy)."""
    q = torch.abs(p - center.unsqueeze(1)) - (size / 2).unsqueeze(1)
    if exact:
        interior = torch.clamp(q, max=0).max(dim=-1).values
        return interior + torch.norm(torch.clamp(q, min=0), dim=-1)
    return q.max(dim=-1).values


def two_boxes(separate: bool = False) -> CADProgram:
    """box1 and box2 (another size and place): one body "both", or two bodies if separate."""
    config: dict[str, Any] = {
        "name": "two_boxes",
        "bounds": {
            "x": [-2, 2],
            "y": [-2, 2],
            "z": [-2, 2],
            "resolution": 32,
            "batch_size": 1,
        },
        "shapes": {
            "box1": {"type": "box", "size": SIZE, "center": CENTER},
            "box2": {"type": "box", "size": [0.5, 0.5, 0.5], "center": [1.0, 0.5, 0.0]},
            "both": {"type": "union", "shapes": ["box1", "box2"]},
        },
        "output": "both",
    }
    if separate:
        del config["shapes"]["both"]
        config["output"] = ["box1", "box2"]
    return CADProgram(config, {})


@pytest.mark.parametrize("make, exact", [(box, True), (box_sharp, False)])
def test_values_unchanged(make, exact):
    torch.manual_seed(0)
    center = torch.randn(3, 3, dtype=DTYPE)
    size = torch.rand(3, 3, dtype=DTYPE) + 0.1
    p = torch.randn(3, 500, 3, dtype=DTYPE) * 2
    p[:, :10] = center[:, None]  # ties: the + and - face are equal at the center
    assert torch.equal(
        make(size=size, center=center)(p), box_before_faces(p, center, size, exact)
    )


def test_faces_are_flat_taps():
    p = torch.randn(200, 3, dtype=DTYPE)
    table, values = record(two_boxes(), p)
    center = torch.tensor(CENTER, dtype=DTYPE)
    half = torch.tensor(SIZE, dtype=DTYPE) / 2
    for name, (axis, sign) in FACES.items():
        node = table.nodes[f"both/box1/{name}"]
        assert node.face == "flat"
        assert node.kind is None
        expected = sign * (p[:, axis] - center[axis]) - half[axis]
        assert torch.equal(values[node.path][0], expected)


def test_ownership():
    """On each face's plane: its own patch (margin < 0) and a point past an edge (margin > 0)."""
    center = torch.tensor(CENTER, dtype=DTYPE)
    half = torch.tensor(SIZE, dtype=DTYPE) / 2
    for name, (axis, sign) in FACES.items():
        on_patch = center.clone()
        on_patch[axis] += sign * half[axis]
        past_edge = on_patch.clone()
        other = (axis + 1) % 3
        past_edge[other] += 1.5 * half[other]
        p = torch.stack([on_patch, past_edge])
        table, values = record(two_boxes(), p)
        m = taps.margin(table, values, f"both/box1/{name}")[0]
        assert m[0] < 0, name
        assert m[1] > 0, name


def test_shared_trace_keeps_faces_apart():
    """The shared-body cache reuses a named call across bodies: box2's "top" must not get box1's value."""
    prog = two_boxes(separate=True)
    p = torch.randn(300, 3, dtype=DTYPE) * 2
    shared = shared_body_outputs(prog, p, {})
    eager = body_outputs(prog, p, {})
    for name in eager:
        assert torch.equal(shared[name], eager[name])


# ---- extrude: caps start / end, the circle as the axial side ----


def pin(axis: str = "z") -> CADProgram:
    """A circle (radius 0.5 at (0.25, -0.125) in the plane across `axis`) extruded from -0.5 to 0.75."""
    plane = {"x": "yz", "y": "xz", "z": "xy"}[axis]
    shapes = {
        "disk": {
            "type": "circle",
            "radius": 0.5,
            "center": [0.25, -0.125],
            "plane": plane,
        },
        "shaft": {
            "type": "extrude",
            "shape": "disk",
            "axis": axis,
            "min": -0.5,
            "max": 0.75,
        },
    }
    return program(shapes, "shaft")


def extrude_before_faces(p, axis, min_, max_, d_2d):
    """The extrude formula before faces (copy)."""
    p_axis = p[..., axis]
    return torch.maximum(d_2d, torch.maximum(min_ - p_axis, p_axis - max_))


def test_extrude_values_unchanged():
    torch.manual_seed(0)
    p = torch.randn(1, 500, 3, dtype=DTYPE) * 2
    p[0, :10, 2] = 0.125  # ties: equal distance to both caps
    _table, values = record(pin(), p[0])
    disk = values["shaft/disk"]
    assert torch.equal(values["shaft"], extrude_before_faces(p, 2, -0.5, 0.75, disk))


@pytest.mark.parametrize("axis", ["x", "y", "z"])
def test_extrude_faces(axis):
    """Caps are flat taps (signed distance to their plane), the circle is the axial side."""
    p = torch.randn(200, 3, dtype=DTYPE)
    table, values = record(pin(axis), p)
    i = "xyz".index(axis)
    for name, expected in [("start", -0.5 - p[:, i]), ("end", p[:, i] - 0.75)]:
        assert table.nodes[f"shaft/{name}"].face == "flat"
        assert taps.face_kind(table, f"shaft/{name}") == "flat"
        assert torch.equal(values[f"shaft/{name}"][0], expected)
    assert table.nodes["shaft/disk"].face == "round"
    assert table.nodes["shaft/disk"].kind == "circle"
    assert taps.face_kind(table, "shaft/disk") == "axial"


def test_extrude_ownership():
    """Side owns its band between the caps, a cap owns its disk, each loses past the other's edge."""
    # on the side; on its surface past the end cap
    side, past_side = (
        [0.75, -0.125, 0.0],
        [0.75, -0.125, 1.0],
    )
    # on the end cap; on its plane past the rim
    end, past_end = (
        [0.25, -0.125, 0.75],
        [1.0, -0.125, 0.75],
    )
    table, values = record(
        pin(), torch.tensor([side, past_side, end, past_end], dtype=DTYPE)
    )
    m_side = taps.margin(table, values, "shaft/disk")[0]
    m_end = taps.margin(table, values, "shaft/end")[0]
    assert m_side[0] < 0 and m_side[1] > 0
    assert m_end[2] < 0 and m_end[3] > 0


def test_axial_label_fits_the_field():
    """Fit check: the side's normal lines all meet the axis (through the circle's center, along z)."""
    angle = torch.linspace(0, 6.0, 12, dtype=DTYPE)
    p = torch.stack(
        [
            0.25 + 0.5 * angle.cos(),
            -0.125 + 0.5 * angle.sin(),
            torch.linspace(-0.4, 0.7, 12, dtype=DTYPE),
        ],
        -1,
    )
    p.requires_grad_(True)
    _table, values = record(pin(), p)
    (n,) = torch.autograd.grad(values["shaft/disk"].sum(), p)
    to_axis = p.detach() - torch.tensor([0.25, -0.125, 0.0], dtype=DTYPE)
    to_axis[:, 2] = 0
    # along the radius: meets the axis
    assert torch.allclose(n, to_axis / to_axis.norm(dim=-1, keepdim=True))
