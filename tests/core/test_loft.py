"""
TorchCAD Loft Operation Tests

Run with: python -m pytest tests/test_loft.py -v
"""

import os
import sys
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import torch

from torchcad import CADProgram

# ============================================================
# Basic loft tests
# ============================================================


def test_loft_basic():
    """Test basic loft: circle to rectangle morph along Z, no transforms."""
    from torchcad.stdlib import circle, loft, rectangle

    c = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )
    r = rectangle(
        size=torch.tensor([[2.0, 2.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )

    lofted = loft(c, r, axis="z", min=torch.tensor([[0.0]]), max=torch.tensor([[3.0]]))

    points = torch.tensor(
        [
            [0.0, 0.0, 0.01],  # Just inside min, center -> inside (circle dominates)
            [0.0, 0.0, 2.99],  # Just inside max, center -> inside (rectangle dominates)
            [0.0, 0.0, 1.5],  # Midpoint, center -> inside (blend)
            [0.0, 0.0, -1.0],  # Below min -> outside (capped)
            [0.0, 0.0, 4.0],  # Above max -> outside (capped)
            [5.0, 5.0, 1.5],  # Far outside
        ]
    )

    sdf = lofted(points)
    assert sdf.shape == (1, 6)
    assert sdf[0, 0] < 0, "Center just inside min should be inside"
    assert sdf[0, 1] < 0, "Center just inside max should be inside"
    assert sdf[0, 2] < 0, "Center at midpoint should be inside"
    assert sdf[0, 3] > 0, "Below min should be outside"
    assert sdf[0, 4] > 0, "Above max should be outside"
    assert sdf[0, 5] > 0, "Far point should be outside"


def test_loft_endpoints():
    """Test that loft gives correct SDF at exact min/max positions."""
    from torchcad.stdlib import circle, loft, rectangle

    c = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )
    r = rectangle(
        size=torch.tensor([[2.0, 2.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )

    lofted = loft(c, r, axis="z", min=torch.tensor([[0.0]]), max=torch.tensor([[4.0]]))

    # At z=0.01 (t~0): ~100% circle. Point at (0.8, 0, 0.01) is inside circle (r=1)
    p_inside_circle = torch.tensor([[0.8, 0.0, 0.01]])
    sdf_min = lofted(p_inside_circle)
    assert sdf_min[0, 0] < 0, "Inside circle near min endpoint"

    # At z=3.99 (t~1): ~100% rectangle (size 2x2, so half-size=1). Point at (0.9, 0.9, 3.99) is inside.
    p_inside_rect = torch.tensor([[0.9, 0.9, 3.99]])
    sdf_max = lofted(p_inside_rect)
    assert sdf_max[0, 0] < 0, "Inside rectangle near max endpoint"


def test_loft_same_shape():
    """Test loft with same shape for start and end (sweep)."""
    from torchcad.stdlib import circle, loft

    c = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )

    lofted = loft(c, c, axis="z", min=torch.tensor([[0.0]]), max=torch.tensor([[3.0]]))

    # Should be equivalent to an extrude - center should be inside at all heights
    for z in [0.01, 0.5, 1.5, 2.5, 2.99]:
        p = torch.tensor([[0.0, 0.0, z]])
        sdf = lofted(p)
        assert sdf[0, 0] < 0, f"Center should be inside at z={z}"


# ============================================================
# Loft with translation
# ============================================================


def test_loft_sliding():
    """Test loft with pos_start/pos_end offset (shared interpolated frame)."""
    from torchcad.stdlib import circle, loft

    c1 = circle(
        radius=torch.tensor([[0.5]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )
    c2 = circle(
        radius=torch.tensor([[0.5]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )

    lofted = loft(
        c1,
        c2,
        axis="z",
        min=torch.tensor([[0.0]]),
        max=torch.tensor([[2.0]]),
        pos_start=torch.tensor([[0.0, 0.0]]),
        pos_end=torch.tensor([[2.0, 0.0]]),
    )

    # At z=1 (t=0.5): interpolated center is at [1,0], both shapes there
    p_mid = torch.tensor([[1.0, 0.0, 1.0]])
    sdf_mid = lofted(p_mid)
    assert sdf_mid[0, 0] < 0, "Midpoint should be inside"

    # Point at origin at z=0.01 should be inside (shape_start is there)
    p_origin = torch.tensor([[0.0, 0.0, 0.01]])
    sdf_origin = lofted(p_origin)
    assert sdf_origin[0, 0] < 0, (
        "Origin near z=0 should be inside (shape_start is here)"
    )


def test_loft_sliding_midpoint_position():
    """Test that sliding loft is centered at expected midpoint."""
    from torchcad.stdlib import circle, loft

    c = circle(
        radius=torch.tensor([[0.8]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )

    lofted = loft(
        c,
        c,
        axis="z",
        min=torch.tensor([[0.0]]),
        max=torch.tensor([[4.0]]),
        pos_start=torch.tensor([[0.0, 0.0]]),
        pos_end=torch.tensor([[4.0, 0.0]]),
    )

    # At z=2 (t=0.5): interpolated center is at [2, 0]
    p_at_mid = torch.tensor([[2.0, 0.0, 2.0]])
    sdf = lofted(p_at_mid)
    assert sdf[0, 0] < 0, "Should be inside at midpoint position"

    # Far from midpoint position should be outside
    p_far = torch.tensor([[0.0, 0.0, 2.0]])
    sdf_far = lofted(p_far)
    assert sdf_far[0, 0] > 0, "Should be outside far from midpoint"


# ============================================================
# Loft with rotation
# ============================================================


def test_loft_rotation():
    """Test loft with rotation."""
    from torchcad.stdlib import loft, rectangle_sharp

    r = rectangle_sharp(
        size=torch.tensor([[2.0, 0.5]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )

    lofted = loft(
        r,
        r,
        axis="z",
        min=torch.tensor([[0.0]]),
        max=torch.tensor([[4.0]]),
        rotation_end=torch.tensor([[90.0]]),
    )

    # At z=0.01: rectangle at ~0 degrees, long axis along X
    p_base = torch.tensor([[0.5, 0.0, 0.01]])
    sdf_base = lofted(p_base)
    assert sdf_base[0, 0] < 0, "Inside rectangle at base"

    # At z=3.99: rectangle at ~90 degrees, long axis along Y
    p_top = torch.tensor([[0.0, 0.5, 3.99]])
    sdf_top = lofted(p_top)
    assert sdf_top[0, 0] < 0, "Inside rotated rectangle at top"


def test_loft_reversed():
    """Test loft with min > max (reversed direction)."""
    from torchcad.stdlib import circle, loft, rectangle

    c = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )
    r = rectangle(
        size=torch.tensor([[2.0, 2.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )

    # Reversed: shape_start at z=3, shape_end at z=0
    lofted = loft(c, r, axis="z", min=torch.tensor([[3.0]]), max=torch.tensor([[0.0]]))

    # Center should be inside slightly inside both ends
    p_min = torch.tensor([[0.0, 0.0, 2.99]])
    p_max = torch.tensor([[0.0, 0.0, 0.01]])
    sdf_min = lofted(p_min)
    sdf_max = lofted(p_max)
    assert sdf_min[0, 0] < 0, "Center near min should be inside"
    assert sdf_max[0, 0] < 0, "Center near max should be inside"


# ============================================================
# Validation tests
# ============================================================


def test_loft_validation_3d_shape():
    """Test that loft rejects 3D shapes."""
    import pytest

    from torchcad.stdlib import circle, loft, sphere

    s = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0, 0.0]]))
    c = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )

    with pytest.raises(ValueError, match="2D shape"):
        loft(s, c, axis="z", min=torch.tensor([[0.0]]), max=torch.tensor([[1.0]]))

    with pytest.raises(ValueError, match="2D shape"):
        loft(c, s, axis="z", min=torch.tensor([[0.0]]), max=torch.tensor([[1.0]]))


def test_loft_validation_different_planes():
    """Test that loft rejects shapes in different planes."""
    import pytest

    from torchcad.stdlib import circle, loft

    c_xy = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )
    c_xz = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xz"
    )

    with pytest.raises(ValueError, match="same plane"):
        loft(c_xy, c_xz, axis="z", min=torch.tensor([[0.0]]), max=torch.tensor([[1.0]]))


def test_loft_validation_axis_mismatch():
    """Test that loft rejects axis not perpendicular to plane."""
    import pytest

    from torchcad.stdlib import circle, loft

    c = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )

    with pytest.raises(ValueError, match="perpendicular"):
        loft(c, c, axis="x", min=torch.tensor([[0.0]]), max=torch.tensor([[1.0]]))


def test_loft_validation_min_equals_max():
    """Test that loft rejects min == max."""
    import pytest

    from torchcad.stdlib import circle, loft

    c = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )

    with pytest.raises(ValueError, match="min"):
        loft(c, c, axis="z", min=torch.tensor([[1.0]]), max=torch.tensor([[1.0]]))


def test_loft_validation_invalid_axis():
    """Test that loft rejects invalid axis values."""
    import pytest

    from torchcad.stdlib import circle, loft

    c = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )

    with pytest.raises(ValueError, match="invalid axis"):
        loft(c, c, axis="w", min=torch.tensor([[0.0]]), max=torch.tensor([[1.0]]))


# ============================================================
# YAML loading tests
# ============================================================


def test_loft_yaml_basic():
    """Test loft via YAML loading."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/loft_basic.yaml")

    points = torch.tensor(
        [
            [0.0, 0.0, 1.5],  # Center, midpoint -> inside
            [0.0, 0.0, -1.0],  # Below min -> outside
        ]
    )

    sdf = prog(points)
    assert sdf.shape == (1, 2)
    assert sdf[0, 0] < 0, "Center should be inside"
    assert sdf[0, 1] > 0, "Below min should be outside"


def test_loft_yaml_sliding():
    """Test sliding loft via YAML loading."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/loft_sliding.yaml")

    points = torch.tensor(
        [
            [1.0, 0.0, 1.5],  # Midpoint position at midheight
            [0.0, 0.0, 0.01],  # Origin just inside bottom
        ]
    )

    sdf = prog(points)
    assert sdf.shape == (1, 2)
    assert sdf[0, 0] < 0, "Midpoint should be inside"
    assert sdf[0, 1] < 0, "Origin near bottom should be inside"


def test_loft_yaml_rotating():
    """Test rotating loft via YAML loading."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/loft_rotating.yaml")

    points = torch.tensor(
        [
            [0.0, 0.0, 1.5],  # Center should always be inside
        ]
    )

    sdf = prog(points)
    assert sdf.shape == (1, 1)
    assert sdf[0, 0] < 0, "Center should be inside"


# ============================================================
# Different axis/plane combinations
# ============================================================


def test_loft_xz_plane():
    """Test loft with XZ plane shapes along Y axis."""
    from torchcad.stdlib import circle, loft

    c = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xz"
    )

    lofted = loft(c, c, axis="y", min=torch.tensor([[0.0]]), max=torch.tensor([[2.0]]))

    # Center should be inside at midpoint
    p = torch.tensor([[0.0, 1.0, 0.0]])
    sdf = lofted(p)
    assert sdf[0, 0] < 0, "Center should be inside"


def test_loft_yz_plane():
    """Test loft with YZ plane shapes along X axis."""
    from torchcad.stdlib import circle, loft

    c = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="yz"
    )

    lofted = loft(c, c, axis="x", min=torch.tensor([[0.0]]), max=torch.tensor([[2.0]]))

    # Center should be inside at midpoint
    p = torch.tensor([[1.0, 0.0, 0.0]])
    sdf = lofted(p)
    assert sdf[0, 0] < 0, "Center should be inside"


# ============================================================
# Scale tests
# ============================================================


def test_loft_scale_uniform():
    """Test loft with uniform scale_end=0.5 -> tapered cone."""
    from torchcad.stdlib import circle, loft

    c = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )

    lofted = loft(
        c,
        c,
        axis="z",
        min=torch.tensor([[0.0]]),
        max=torch.tensor([[5.0]]),
        scale_end=torch.tensor([[0.5]]),
    )

    # At base (z=0.01, scale~1.0): r=0.8 should be inside
    p_base_in = torch.tensor([[0.8, 0.0, 0.01]])
    sdf_base = lofted(p_base_in)
    assert sdf_base[0, 0] < 0, "Inside at base radius"

    # Near tip (z=4.99, scale~0.5): effective radius ~0.5
    # r=0.8 should be outside
    p_tip_out = torch.tensor([[0.8, 0.0, 4.99]])
    sdf_tip = lofted(p_tip_out)
    assert sdf_tip[0, 0] > 0, "Outside at tip (scaled down)"

    # Near tip (z=4.99, scale~0.5): r=0.3 should be inside
    p_tip_in = torch.tensor([[0.3, 0.0, 4.99]])
    sdf_tip_in = lofted(p_tip_in)
    assert sdf_tip_in[0, 0] < 0, "Inside at tip center"

    # Center should be inside everywhere
    for z in [0.01, 2.5, 4.99]:
        p = torch.tensor([[0.0, 0.0, z]])
        sdf = lofted(p)
        assert sdf[0, 0] < 0, f"Center should be inside at z={z}"


def test_loft_scale_per_axis():
    """Test loft with per-axis scale_end=[2, 1] -> elliptical at tip."""
    from torchcad.stdlib import circle, loft

    c = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )

    lofted = loft(
        c,
        c,
        axis="z",
        min=torch.tensor([[0.0]]),
        max=torch.tensor([[4.0]]),
        scale_end=torch.tensor([[2.0, 1.0]]),
    )

    # Near tip (z=3.99, scale~[2,1]): effective shape is ellipse
    # x-radius ~2.0, y-radius ~1.0
    # Point at (1.5, 0, 3.99) should be inside (x < 2.0)
    p_x_in = torch.tensor([[1.5, 0.0, 3.99]])
    sdf_x = lofted(p_x_in)
    assert sdf_x[0, 0] < 0, "Inside along stretched x-axis at tip"

    # Point at (0, 1.5, 3.99) should be outside (y > 1.0)
    p_y_out = torch.tensor([[0.0, 1.5, 3.99]])
    sdf_y = lofted(p_y_out)
    assert sdf_y[0, 0] > 0, "Outside along y-axis at tip (not stretched)"


def test_loft_scale_with_rotation():
    """Test that scale is applied before rotation (in shape's local frame)."""
    from torchcad.stdlib import circle, loft

    c = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )

    # Scale [2, 0.5] + 90deg rotation at tip:
    # In local frame: x scaled by 2, y scaled by 0.5
    # After 90deg rotation: world-x maps to local-y (scale 0.5), world-y maps to local-x (scale 2)
    # So near tip: effective world x-radius ~0.5, world y-radius ~2.0
    lofted = loft(
        c,
        c,
        axis="z",
        min=torch.tensor([[0.0]]),
        max=torch.tensor([[4.0]]),
        scale_end=torch.tensor([[2.0, 0.5]]),
        rotation_end=torch.tensor([[90.0]]),
    )

    # Near tip: world-y should be the stretched axis
    # Point at (0, 1.5, 3.99) should be inside (world-y -> local-x -> scale 2.0)
    p_y_in = torch.tensor([[0.0, 1.5, 3.99]])
    sdf_y = lofted(p_y_in)
    assert sdf_y[0, 0] < 0, "Inside along world-y at tip (local-x stretched)"

    # Point at (1.5, 0, 3.99) should be outside (world-x -> local-y -> scale 0.5)
    p_x_out = torch.tensor([[1.5, 0.0, 3.99]])
    sdf_x = lofted(p_x_out)
    assert sdf_x[0, 0] > 0, "Outside along world-x at tip (local-y compressed)"


def test_loft_scale_invalid_zero():
    """Test that scale_start with zero component raises ValueError."""
    import pytest

    from torchcad.stdlib import circle, loft

    c = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )

    with pytest.raises(ValueError, match="scale_start must have all components > 0"):
        loft(
            c,
            c,
            axis="z",
            min=torch.tensor([[0.0]]),
            max=torch.tensor([[1.0]]),
            scale_start=torch.tensor([[0.0, 1.0]]),
        )


def test_loft_scale_yaml():
    """Test tapered loft via YAML loading."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/loft_tapered.yaml")

    # Center inside at base
    p_base = torch.tensor([[0.0, 0.0, 0.01]])
    sdf_base = prog(p_base)
    assert sdf_base[0, 0] < 0, "Center at base should be inside"

    # Center inside at tip
    p_tip = torch.tensor([[0.0, 0.0, 4.99]])
    sdf_tip = prog(p_tip)
    assert sdf_tip[0, 0] < 0, "Center at tip should be inside"

    # r=0.8 inside at base (scale~1.0, radius=1.0)
    p_base_edge = torch.tensor([[0.8, 0.0, 0.01]])
    sdf_base_edge = prog(p_base_edge)
    assert sdf_base_edge[0, 0] < 0, "r=0.8 should be inside at base"

    # r=0.8 outside at tip (scale~0.5, effective radius~0.5)
    p_tip_edge = torch.tensor([[0.8, 0.0, 4.99]])
    sdf_tip_edge = prog(p_tip_edge)
    assert sdf_tip_edge[0, 0] > 0, "r=0.8 should be outside at tip"


# ============================================================
# Same-shape detection (skip redundant eval)
# ============================================================


def test_loft_same_shape_identity_detected():
    """Test that same-shape optimization is activated when shape_start is shape_end."""
    from torchcad.stdlib import circle, loft

    c = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )

    lofted = loft(c, c, axis="z", min=torch.tensor([[0.0]]), max=torch.tensor([[3.0]]))

    # Verify the flag is set in the closure
    closure_vars = lofted.sdf_fn.__code__.co_freevars
    closure_cells = lofted.sdf_fn.__closure__
    idx = closure_vars.index("same_shape")
    assert closure_cells[idx].cell_contents is True, (
        "same_shape should be True for identical objects"
    )


def test_loft_same_shape_sdf_matches_two_shape():
    """Test that same-shape path produces identical SDF to explicitly passing two equal shapes."""
    from torchcad.stdlib import circle, loft

    c1 = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )
    c2 = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )

    # c1 is c1 -> same_shape=True (optimized path)
    lofted_same = loft(
        c1, c1, axis="z", min=torch.tensor([[0.0]]), max=torch.tensor([[3.0]])
    )
    # c1 is not c2 -> same_shape=False (full blend path)
    lofted_diff = loft(
        c1, c2, axis="z", min=torch.tensor([[0.0]]), max=torch.tensor([[3.0]])
    )

    points = torch.tensor(
        [
            [0.0, 0.0, 0.5],
            [0.5, 0.0, 1.5],
            [0.0, 0.5, 2.5],
            [0.8, 0.0, 0.01],
            [0.0, 0.0, 2.99],
        ]
    )

    sdf_same = lofted_same(points)
    sdf_diff = lofted_diff(points)
    assert torch.allclose(sdf_same, sdf_diff, atol=1e-6), (
        f"Same-shape and two-shape paths should produce identical SDF.\n"
        f"Max diff: {(sdf_same - sdf_diff).abs().max():.2e}"
    )


def test_loft_same_shape_with_transforms():
    """Test same-shape optimization with rotation + scale + position."""
    from torchcad.stdlib import circle, loft

    c1 = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )
    c2 = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )

    kwargs = {
        "axis": "z",
        "min": torch.tensor([[0.0]]),
        "max": torch.tensor([[4.0]]),
        "pos_start": torch.tensor([[0.0, 0.0]]),
        "pos_end": torch.tensor([[2.0, 0.0]]),
        "rotation_start": torch.tensor([[0.0]]),
        "rotation_end": torch.tensor([[45.0]]),
        "scale_start": torch.tensor([[1.0]]),
        "scale_end": torch.tensor([[0.5]]),
    }

    lofted_same = loft(c1, c1, **kwargs)
    lofted_diff = loft(c1, c2, **kwargs)

    points = torch.tensor(
        [
            [0.0, 0.0, 0.5],
            [1.0, 0.0, 2.0],
            [2.0, 0.0, 3.99],
            [0.3, 0.3, 1.0],
            [1.5, 0.2, 3.0],
        ]
    )

    sdf_same = lofted_same(points)
    sdf_diff = lofted_diff(points)
    assert torch.allclose(sdf_same, sdf_diff, atol=1e-6), (
        f"Same-shape with transforms should match two-shape path.\n"
        f"Max diff: {(sdf_same - sdf_diff).abs().max():.2e}"
    )


def test_loft_same_shape_batched():
    """Test same-shape optimization with batched parameters."""
    from torchcad.stdlib import circle, loft

    B = 4
    c = circle(
        radius=torch.tensor([[1.0]]).expand(B, 1),
        center=torch.tensor([[0.0, 0.0]]).expand(B, 2),
        plane="xy",
    )

    lofted = loft(
        c,
        c,
        axis="z",
        min=torch.zeros(B, 1),
        max=torch.tensor([[3.0]]).expand(B, 1),
        scale_end=torch.tensor([[0.3], [0.5], [0.7], [1.0]]),
    )

    points = torch.tensor(
        [
            [0.0, 0.0, 1.5],
            [0.5, 0.0, 0.5],
        ]
    )

    sdf = lofted(points)
    assert sdf.shape == (B, 2), f"Expected (4, 2), got {sdf.shape}"
    # Center should be inside for all batches
    assert (sdf[:, 0] < 0).all(), "Center at midpoint should be inside for all batches"


def test_loft_different_shapes_not_detected():
    """Test that same_shape is False when shapes are different objects."""
    from torchcad.stdlib import circle, loft, rectangle

    c = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )
    r = rectangle(
        size=torch.tensor([[2.0, 2.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )

    lofted = loft(c, r, axis="z", min=torch.tensor([[0.0]]), max=torch.tensor([[3.0]]))

    closure_vars = lofted.sdf_fn.__code__.co_freevars
    closure_cells = lofted.sdf_fn.__closure__
    idx = closure_vars.index("same_shape")
    assert closure_cells[idx].cell_contents is False, (
        "same_shape should be False for different shapes"
    )


def test_loft_same_shape_yaml():
    """Test same-shape detection works through YAML loading (same name for both ends)."""
    # loft_tapered.yaml uses shape_start: profile, shape_end: profile
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/loft_tapered.yaml")

    prog._build_shapes()
    shape = prog._shape

    # Check the flag via closure
    closure_vars = shape.sdf_fn.__code__.co_freevars
    closure_cells = shape.sdf_fn.__closure__
    idx = closure_vars.index("same_shape")
    assert closure_cells[idx].cell_contents is True, (
        "YAML with shape_start == shape_end (same name) should trigger same_shape=True"
    )


def test_loft_different_name_yaml():
    """Test same_shape is False when YAML uses different names (even if definitions match)."""
    # loft_rotating.yaml uses shape_start: square_base, shape_end: square_top
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/loft_rotating.yaml")

    prog._build_shapes()
    shape = prog._shape

    closure_vars = shape.sdf_fn.__code__.co_freevars
    closure_cells = shape.sdf_fn.__closure__
    idx = closure_vars.index("same_shape")
    assert closure_cells[idx].cell_contents is False, (
        "YAML with different shape names should have same_shape=False"
    )
