"""Tests for the trapezoidal_cst_wing 3D primitive.

Geometry conventions (see wing.py): x = chord (LE forward at +x), y = span
(root at y=0, tip at y=span), z = thickness/dihedral. Root quarter-chord sits at
the world origin.

Airfoils here use simple symmetric CST weights so the tests need no AeroSandbox;
cst_airfoil_2d's own parity is covered in test_cst_airfoil_2d.py.

Run with: python -m pytest tests/aero/test_trapezoidal_cst_wing.py -v
"""

import os
import sys
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pytest
import torch

from torchcad.extralib.aero import cst_airfoil_2d, trapezoidal_cst_wing


def _airfoil(thickness_weight: float = 0.15, plane: str = "xz"):
    """A symmetric CST airfoil with constant Bernstein weights."""
    w = torch.full((1, 8), thickness_weight)
    return cst_airfoil_2d(
        upper_weights=w,
        lower_weights=-w,
        leading_edge_weight=torch.zeros(1, 1),
        te_thickness=torch.zeros(1, 1),
        center=torch.zeros(1, 2),
        plane=plane,
    )


def _t(x):
    return torch.tensor([[float(x)]])


def test_wing_inside_outside():
    af = _airfoil()
    wing = trapezoidal_cst_wing(
        af, af, root_chord=_t(1.0), tip_chord=_t(0.5), span=_t(4.0)
    )
    pts = torch.tensor(
        [
            [
                [0.0, 0.2, 0.0],  # near root, on chord between LE/TE -> inside
                [0.0, 2.0, 0.0],  # mid-span, on chord -> inside
                [0.0, 0.2, 0.3],  # above the thin airfoil -> outside
                [1.0, 0.2, 0.0],  # forward of LE (x=+0.25 at root) -> outside
                [0.0, 5.0, 0.0],  # beyond the tip (y>span) -> slab outside
                [0.0, -1.0, 0.0],  # before the root (y<0) -> slab outside
            ]
        ]
    )
    sdf = wing(pts)
    assert sdf.shape == (1, 6)
    assert (sdf[0, :2] < 0).all(), sdf[0].tolist()
    assert (sdf[0, 2:] > 0).all(), sdf[0].tolist()


def test_wing_le_line_is_straight():
    """With the same airfoil at root and tip, the wing is exactly ruled, so the
    leading edge is a straight line. The LE point (curve a=0, h=0) lies on the
    contour, so its SDF is ~0 at root, tip and the straight-line midpoint."""
    af = _airfoil()
    c_root, c_tip, span = 1.0, 0.5, 4.0
    wing = trapezoidal_cst_wing(
        af, af, root_chord=_t(c_root), tip_chord=_t(c_tip), span=_t(span)
    )
    # No sweep/dihedral: root LE at x=+c/4, tip LE at x=+c_tip/4; LE is straight.
    le_root = [0.25 * c_root, 0.0, 0.0]
    le_tip = [0.25 * c_tip, span, 0.0]
    le_mid = [0.5 * (le_root[0] + le_tip[0]), 0.5 * span, 0.0]
    pts = torch.tensor([[le_root, le_mid, le_tip]], dtype=torch.float32)
    sdf = wing(pts)[0]
    assert sdf.abs().max().item() < 1e-2, sdf.tolist()


def test_wing_sweep_moves_quarter_chord_aft():
    """Positive quarter-chord sweep shifts the tip section aft (-x)."""
    af = _airfoil()
    span = 4.0
    sweep = 30.0
    wing = trapezoidal_cst_wing(
        af,
        af,
        root_chord=_t(1.0),
        tip_chord=_t(1.0),
        span=_t(span),
        sweep_c4_deg=_t(sweep),
    )
    import math

    x_c4_tip = -span * math.tan(math.radians(sweep))
    # The tip LE sits a quarter chord forward of the (swept) tip c/4.
    le_tip = [x_c4_tip + 0.25, span, 0.0]
    sdf = wing(torch.tensor([[le_tip]], dtype=torch.float32))
    assert abs(sdf[0, 0].item()) < 1e-2, sdf.tolist()


def test_wing_taper_shrinks_tip_chord():
    """A point aft of the tip's TE but within the root's chord is inside near
    the root and outside near the tip."""
    af = _airfoil()
    # root chord 1 -> TE at x=-0.75; tip chord 0.4 -> TE at x=-0.30.
    wing = trapezoidal_cst_wing(
        af, af, root_chord=_t(1.0), tip_chord=_t(0.4), span=_t(4.0)
    )
    pts = torch.tensor(
        [
            [
                [-0.5, 0.2, 0.0],  # aft, near root: within root chord -> inside
                [-0.5, 3.8, 0.0],  # aft, near tip: beyond tip TE -> outside
            ]
        ]
    )
    sdf = wing(pts)[0]
    assert sdf[0].item() < 0, sdf.tolist()
    assert sdf[1].item() > 0, sdf.tolist()


def test_wing_batch_mismatch_raises():
    af = _airfoil()
    with pytest.raises(ValueError, match="batch size"):
        trapezoidal_cst_wing(
            af,
            af,
            root_chord=_t(1.0),
            tip_chord=torch.tensor([[0.5], [0.5]]),  # batch 2 vs 1
            span=_t(4.0),
        )


def test_wing_requires_cst_airfoil():
    from torchcad.stdlib import rectangle

    rect = rectangle(
        size=torch.tensor([[1.0, 1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xz"
    )
    af = _airfoil()
    with pytest.raises(ValueError, match="cst_airfoil_2d"):
        trapezoidal_cst_wing(
            rect, af, root_chord=_t(1.0), tip_chord=_t(0.5), span=_t(4.0)
        )


def test_wing_span_must_be_positive():
    af = _airfoil()
    with pytest.raises(ValueError, match="span > 0"):
        trapezoidal_cst_wing(
            af, af, root_chord=_t(1.0), tip_chord=_t(0.5), span=_t(0.0)
        )


def test_wing_from_yaml():
    from torchcad import CADProgram

    yaml_path = (
        Path(__file__).parent.parent.parent
        / "tests"
        / "programs"
        / "aero"
        / "yaml"
        / "trapezoidal_cst_wing.yaml"
    )
    prog = CADProgram.load_from_yaml(yaml_path, device="cpu")
    # Root c/4 at origin; a point on the root chord just inside is negative,
    # a far point is positive.
    pts = torch.tensor([[0.0, 0.5, 0.0], [0.0, 3.0, 5.0]])
    sdf = prog(pts)
    assert sdf.shape == (1, 2)
    assert sdf[0, 0].item() < 0, sdf.tolist()
    assert sdf[0, 1].item() > 0, sdf.tolist()
