"""Freeform faces: no plane and no axis (taps.face_kind "freeform"), and their 2D edges ("free").

1. A sphere or bezier_surface node is one freeform face (its whole surface), also under a non-uniform scale.
2. A bezier_halfplane or an airfoil's upper edge is "free": extruded, its side is freeform. Revolved, it is axial (the
   revolve's axis).
"""

from typing import Any

import pytest
import torch

from torchcad.compiler import taps
from torchcad.program import CADProgram

BOUNDS = {"x": [-2, 2], "y": [-2, 2], "z": [-2, 2], "resolution": 32, "batch_size": 1}
HALFPLANE = {"type": "bezier_halfplane", "curve": "arch"}
CURVES = {
    "arch": {
        "control_points": [[-0.4, 0.0], [-0.2, 0.3], [0.2, 0.3], [0.4, 0.0]],
        "workplane": "xy_wp",
    }
}
AIRFOIL = {
    "type": "cst_airfoil_2d",
    "upper_weights": [0.2] * 8,
    "lower_weights": [-0.2] * 8,
    "leading_edge_weight": 0.0,
    "te_thickness": 0.02,
    "center": [1.5, 0.0],
    "plane": "xz",
}
NET = [
    [
        [x, y, 0.1 * (0 < i < 3 and 0 < j < 3)]
        for j, y in enumerate([-0.3, -0.1, 0.1, 0.3])
    ]
    for i, x in enumerate([-0.4, -0.1, 0.1, 0.4])
]


def kinds(shapes: dict, output: str, **sections) -> dict[str, str | None]:
    """face_kind of every node that is a face. sections: more top-level sections of the config."""
    config: dict[str, Any] = {
        "name": "freeform",
        "bounds": BOUNDS,
        "shapes": shapes,
        "output": output,
        **sections,
    }
    table = taps.NodeTable(
        taps.eager_taps(CADProgram(config, {}), torch.zeros(1, 3), {})[1].nodes
    )
    return {
        path: taps.face_kind(table, path)
        for path, node in table.nodes.items()
        if node.face
    }


@pytest.mark.parametrize(
    "shape",
    [
        {"type": "sphere", "radius": 0.5, "center": [0, 0, 0]},
        {"type": "bezier_surface", "control_net": NET},
    ],
)
def test_one_node_is_one_freeform_face(shape):
    assert kinds({"s": shape}, "s") == {"s": "freeform"}


def test_a_non_uniform_scale_keeps_it_freeform():
    shapes = {
        "ball": {"type": "sphere", "radius": 0.5, "center": [0, 0, 0]},
        "s": {"type": "scale", "shape": "ball", "factor": [1.5, 1.0, 0.6]},
    }
    assert kinds(shapes, "s") == {"s/ball": "freeform"}


def test_an_extruded_free_edge_is_freeform():
    shapes = {
        "profile": HALFPLANE,
        "s": {
            "type": "extrude",
            "shape": "profile",
            "axis": "z",
            "min": -0.3,
            "max": 0.3,
        },
    }
    sections = {"workplanes": {"xy_wp": {"base": "xy"}}, "curves": CURVES}
    assert kinds(shapes, "s", **sections)["s/profile"] == "freeform"


def test_a_revolved_free_edge_is_axial():
    shapes = {
        "profile": AIRFOIL,
        "s": {
            "type": "revolve",
            "shape": "profile",
            "axis": "z",
            "start_angle": 0.0,
            "end_angle": 360.0,
        },
    }
    assert kinds(shapes, "s")["s/swept/profile/upper"] == "axial"
