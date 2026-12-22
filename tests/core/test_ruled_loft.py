"""TorchCAD ruled_loft operation tests.

ruled_loft sweeps a SINGLE 2D profile, interpolating the affine matrix of the
two end transforms (not the rotation angle), so every point of the profile
connects by a straight line -- a true ruled surface with straight edges. These
tests pin down that behavior and contrast it with the angle-interpolating
`loft`.

Run with: python -m pytest tests/core/test_ruled_loft.py -v
"""

import os
import sys
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import numpy as np
import pytest
import torch

from torchcad import CADProgram
from torchcad.stdlib import loft, rectangle, ruled_loft


def _rect(w=2.0, h=1.0):
    return rectangle(
        size=torch.tensor([[w, h]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )


def test_ruled_loft_basic_inside_outside():
    col = ruled_loft(
        _rect(),
        axis="z",
        min=torch.tensor([[0.0]]),
        max=torch.tensor([[3.0]]),
        rotation_end=torch.tensor([[90.0]]),
        scale_end=torch.tensor([[0.25]]),
    )
    pts = torch.tensor(
        [
            [
                [0.0, 0.0, 0.01],  # near min, center -> inside
                [0.0, 0.0, 1.5],  # mid, center -> inside
                [0.0, 0.0, 2.99],  # near max, center -> inside
                [0.0, 0.0, -1.0],  # below min -> capped outside
                [0.0, 0.0, 4.0],  # above max -> capped outside
                [5.0, 5.0, 1.5],  # far -> outside
            ]
        ]
    )
    sdf = col(pts)
    assert sdf.shape == (1, 6)
    assert (sdf[0, :3] < 0).all()
    assert (sdf[0, 3:] > 0).all()


def test_ruled_loft_edges_are_straight():
    """The defining property: a mid-height corner sits on the ruled (straight)
    line between the start corner and the transformed end corner, NOT on the
    angle-interpolated arc."""
    col = ruled_loft(
        _rect(),
        axis="z",
        min=torch.tensor([[0.0]]),
        max=torch.tensor([[3.0]]),
        rotation_end=torch.tensor([[90.0]]),
    )
    c = np.array([1.0, 0.5])  # a rectangle corner at the start (rot=0, scale=1)
    r90 = np.array([[0.0, -1.0], [1.0, 0.0]])
    ruled_mid = 0.5 * c + 0.5 * (r90 @ c)  # straight-line midpoint of the corner
    th = np.pi / 4
    r45 = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    angle_mid = r45 @ c  # where angle-interp would place the corner

    def sdf_at(xy):
        p = torch.tensor([[[xy[0], xy[1], 1.5]]], dtype=torch.float32)
        return float(col(p)[0, 0])

    assert abs(sdf_at(ruled_mid)) < 1e-2  # on the ruled surface
    assert sdf_at(angle_mid) > 0.1  # ruled pinches inside the arc
    assert sdf_at([0.0, 0.0]) < 0  # interior


def test_ruled_loft_differs_from_loft_when_rotated():
    """With rotation, ruled_loft (matrix interp) pinches inside loft (angle
    interp): the angle-interpolated corner lies on `loft` but outside
    `ruled_loft`."""
    kw = {
        "axis": "z",
        "min": torch.tensor([[0.0]]),
        "max": torch.tensor([[3.0]]),
        "rotation_end": torch.tensor([[90.0]]),
    }
    blend = loft(_rect(), _rect(), **kw)  # loft still takes two shapes
    ruled = ruled_loft(_rect(), **kw)  # ruled_loft sweeps one shape
    th = np.pi / 4
    r45 = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    angle_corner = r45 @ np.array([1.0, 0.5])
    p = torch.tensor([[[angle_corner[0], angle_corner[1], 1.5]]], dtype=torch.float32)
    assert float(blend(p)[0, 0]) < float(
        ruled(p)[0, 0]
    )  # ruled is more "inside-out" here


def test_ruled_loft_no_rotation_matches_loft():
    """With no rotation, ruled and angle interpolation coincide (taper only)."""
    blend = loft(
        _rect(),
        _rect(),
        axis="z",
        min=torch.tensor([[0.0]]),
        max=torch.tensor([[3.0]]),
        scale_end=torch.tensor([[0.5]]),
    )
    ruled = ruled_loft(
        _rect(),
        axis="z",
        min=torch.tensor([[0.0]]),
        max=torch.tensor([[3.0]]),
        scale_end=torch.tensor([[0.5]]),
    )
    pts = torch.rand(1, 200, 3) * torch.tensor([3.0, 3.0, 3.0]) - torch.tensor(
        [1.5, 1.5, 0.0]
    )
    # Signs must agree everywhere (same geometry when there's no rotation).
    assert (torch.sign(blend(pts)) == torch.sign(ruled(pts))).float().mean() > 0.99


def test_ruled_loft_batch_mismatch_raises():
    with pytest.raises(ValueError, match="batch size"):
        ruled_loft(
            _rect(),
            axis="z",
            min=torch.tensor([[0.0]]),
            max=torch.tensor([[3.0], [3.0]]),  # batch 2 vs 1
        )


def test_ruled_loft_wrong_axis_raises():
    with pytest.raises(ValueError, match="perpendicular"):
        ruled_loft(
            _rect(),
            axis="x",  # xy-plane needs axis z
            min=torch.tensor([[0.0]]),
            max=torch.tensor([[3.0]]),
        )


def test_ruled_loft_min_equals_max_raises():
    with pytest.raises(ValueError, match="min != max"):
        ruled_loft(
            _rect(),
            axis="z",
            min=torch.tensor([[1.0]]),
            max=torch.tensor([[1.0]]),
        )


def test_ruled_loft_from_yaml():
    yaml_path = (
        Path(__file__).parent.parent.parent
        / "tests"
        / "programs"
        / "core"
        / "yaml"
        / "ruled_loft_twist.yaml"
    )
    prog = CADProgram.load_from_yaml(yaml_path, device="cpu")
    pts = torch.tensor([[0.0, 0.0, 1.5], [5.0, 5.0, 1.5]])  # interior, far-outside
    sdf = prog(pts)
    assert sdf.shape == (1, 2)
    assert sdf[0, 0] < 0  # interior at mid-height
    assert sdf[0, 1] > 0  # far point outside
