"""Axial faces: the declared axis (circle under extrude, mapped by frames) and the kind whitelist (eager, CPU).

1. face_axis matches the field (oracle): every gradient line of the face meets the declared axis.
2. Poses (rotate, translate, mirror, uniform scale) and cuts (a hole) keep it.
3. Ops that do not keep the kind raise a clear error; flat faces still pass affine maps.
4. The axis has a slope to the pose params.
"""

import pytest
import torch

from tests.taps_helpers import program, table_of
from torchcad.compiler import taps
from torchcad.program import CADProgram

DTYPE = torch.float64


def shaft(plane: str = "xy", axis: str = "z") -> dict:
    return {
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


def gradient_lines_meet(prog: CADProgram, face: str, point, direction) -> float:
    """Largest distance between the face field's gradient lines (at spread points) and the line (point, direction)."""
    torch.manual_seed(0)
    p = (torch.rand(40, 3, dtype=DTYPE) * 3 - 1.5).requires_grad_(True)
    _, recorder = taps.eager_taps(prog, p, {})
    (n,) = torch.autograd.grad(recorder.values[face].sum(), p)
    p, point, direction = p.detach(), point[0].to(DTYPE), direction[0].to(DTYPE)
    cross = torch.cross(n, direction.expand_as(n), dim=-1)
    # a gradient along the axis meets it only at infinity
    keep = cross.norm(dim=-1) > 1e-6
    distance = ((p - point) * cross).sum(-1).abs()[keep] / cross.norm(dim=-1)[keep]
    return float(distance.max())


@pytest.mark.parametrize("plane, axis", [("xy", "z"), ("xz", "y"), ("yz", "x")])
def test_axis_along_the_extrude(plane, axis):
    prog = program(shaft(plane, axis), "shaft")
    point, direction = taps.face_axis(prog, "shaft/disk")
    assert direction[0].abs().tolist() == [1.0 * (a == axis) for a in "xyz"]
    assert gradient_lines_meet(prog, "shaft/disk", point, direction) < 1e-9


POSES = {
    "turned": {
        "type": "rotate",
        "shape": "shaft",
        "rotation_vector": [20.0, -35.0, 50.0],
    },
    "moved": {"type": "translate", "shape": "turned", "offset": [0.3, -0.2, 0.1]},
    "flipped": {"type": "mirror", "shape": "moved", "plane": "xz", "offset": 0.1},
    "grown": {"type": "scale", "shape": "flipped", "factor": 1.25},
}


@pytest.mark.parametrize("top", ["turned", "moved", "flipped", "grown"])
def test_axis_follows_poses(top):
    names = list(POSES)[: list(POSES).index(top) + 1]
    prog = program({**shaft(), **{n: POSES[n] for n in names}}, top)
    face = "/".join(reversed(names)) + "/shaft/disk"
    point, direction = taps.face_axis(prog, face)
    assert taps.face_kind(table_of(prog), face) == "axial"
    assert gradient_lines_meet(prog, face, point, direction) < 1e-5


def test_axis_of_a_hole():
    shapes = {
        "plate": {"type": "box", "size": [2.0, 2.0, 0.4], "center": [0, 0, 0]},
        **shaft(),
        "holed": {"type": "difference", "shapes": ["plate", "shaft"]},
    }
    prog = program(shapes, "holed")
    point, direction = taps.face_axis(prog, "holed/shaft/disk")
    assert gradient_lines_meet(prog, "holed/shaft/disk", point, direction) < 1e-9


@pytest.mark.parametrize(
    "op",
    [
        {"type": "scale", "shape": "shaft", "factor": [1.0, 2.0, 1.0]},
        {  # three shapes: no blend node (two: a blend node, its children keep their kind)
            "type": "blend_union",
            "kind": "exp",
            "shapes": ["shaft", "other", "other"],
            "k": 0.1,
        },
    ],
    ids=["non-uniform scale", "smooth union of three"],
)
def test_ops_that_break_round_faces_raise(op):
    shapes = {**shaft(), "top": op}
    if "shapes" in op:
        shapes["other"] = {
            "type": "box",
            "size": [0.2, 0.2, 0.2],
            "center": [1.5, 0, 0],
        }
    prog = program(shapes, "top")
    table = table_of(prog)
    with pytest.raises(ValueError, match="not known to keep its kind"):
        taps.face_kind(table, "top/shaft/disk")


def test_flat_faces_pass_non_uniform_scale():
    shapes = {
        **shaft(),
        "top": {"type": "scale", "shape": "shaft", "factor": [1.0, 2.0, 1.0]},
    }
    prog = program(shapes, "top")
    table = table_of(prog)
    assert taps.face_kind(table, "top/shaft/end") == "flat"


def test_axis_has_a_slope_to_the_pose():
    x = torch.tensor([[0.3]], requires_grad=True)
    shapes = {
        **shaft(),
        "moved": {"type": "translate", "shape": "shaft", "offset": ["$x", 0.0, 0.0]},
    }
    prog = program(shapes, "moved", {"x": x})
    point, _ = taps.face_axis(prog, "moved/shaft/disk")
    (slope,) = torch.autograd.grad(point[0, 0], x)
    assert float(slope) == pytest.approx(1.0)
