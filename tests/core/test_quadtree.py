"""Tests for quadtree_sdf_eval — adaptive 2D SDF evaluation on slice planes."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import math

import torch

from torchcad import CADProgram
from torchcad.measure.quadtree import QuadtreeResult, quadtree_sdf_eval


def _make_shape(
    shapes_yaml: dict,
    output: str = "result",
    bounds_range: float = 2.0,
    batch_size: int = 1,
):
    """Build a Shape object for testing."""
    config = {
        "bounds": {
            "x": [-bounds_range, bounds_range],
            "y": [-bounds_range, bounds_range],
            "z": [-bounds_range, bounds_range],
            "resolution": 16,
            "batch_size": batch_size,
        },
        "shapes": shapes_yaml,
        "output": output,
    }
    prog = CADProgram(config, {})
    prog._build_shapes()
    return prog._shape


def _compute_area(result: QuadtreeResult, epsilon: float = 1e-3) -> torch.Tensor:
    """Compute cross-section area from quadtree result.

    Args:
        result: QuadtreeResult from quadtree_sdf_eval
        epsilon: Sigmoid sharpness for boundary cells

    Returns:
        [B] area per batch element
    """
    if result.inside_mask.numel() > 0:
        B = result.inside_mask.shape[0]
    else:
        B = result.boundary_sdf.shape[0]

    device = result.boundary_half_size.device
    area = torch.zeros(B, device=device)

    # Inside cells: hard occupancy via per-batch mask
    if result.inside_centers.shape[0] > 0:
        cell_areas = (
            2 * result.inside_half_sizes[:, 0] * 2 * result.inside_half_sizes[:, 1]
        )  # [M_in]
        area = area + (result.inside_mask.float() * cell_areas.unsqueeze(0)).sum(-1)

    # Boundary cells: sigmoid occupancy
    if result.boundary_centers.shape[0] > 0:
        occ = torch.sigmoid(-result.boundary_sdf / epsilon)  # [B, M_bnd]
        bnd_area = 2 * result.boundary_half_size[0] * 2 * result.boundary_half_size[1]
        area = area + (occ * bnd_area).sum(-1)

    return area


# ============================================================================
# Box slice — rectangle cross-section
# ============================================================================


def test_box_slice_area():
    """Box [2, 4, 1] sliced along y at y=0 → area = 2 * 1 = 2.0."""
    shape = _make_shape(
        {"result": {"type": "box", "size": [2, 4, 1], "center": [0, 0, 0]}},
        bounds_range=2.0,
    )
    result = quadtree_sdf_eval(
        shape,
        axis="y",
        station=0.0,
        bounds_min=(-2, -2, -2),
        bounds_max=(2, 2, 2),
        base_res=8,
        levels=5,
    )
    area = _compute_area(result, epsilon=1e-3)
    assert abs(area[0].item() - 2.0) < 0.05, f"Expected ~2.0, got {area[0].item()}"


def test_box_has_inside_cells():
    """Box should have coarse inside cells resolved early."""
    shape = _make_shape(
        {"result": {"type": "box", "size": [3, 3, 3], "center": [0, 0, 0]}},
        bounds_range=2.0,
    )
    result = quadtree_sdf_eval(
        shape,
        axis="y",
        station=0.0,
        bounds_min=(-2, -2, -2),
        bounds_max=(2, 2, 2),
        base_res=4,
        levels=4,
    )
    assert result.inside_centers.shape[0] > 0, "Expected inside cells for large box"
    assert result.inside_mask.all(), "All inside cells should be inside for B=1"


# ============================================================================
# Sphere slice — circular cross-section
# ============================================================================


def test_sphere_slice_area():
    """Sphere r=1 sliced at y=0 → area = π."""
    shape = _make_shape(
        {"result": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}},
        bounds_range=2.0,
    )
    result = quadtree_sdf_eval(
        shape,
        axis="y",
        station=0.0,
        bounds_min=(-2, -2, -2),
        bounds_max=(2, 2, 2),
        base_res=8,
        levels=5,
    )
    area = _compute_area(result, epsilon=1e-3)
    assert abs(area[0].item() - math.pi) < 0.1, (
        f"Expected ~{math.pi:.4f}, got {area[0].item()}"
    )


def test_sphere_off_center_slice():
    """Sphere r=1 sliced at y=0.5 → area = π * 0.75."""
    shape = _make_shape(
        {"result": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}},
        bounds_range=2.0,
    )
    result = quadtree_sdf_eval(
        shape,
        axis="y",
        station=0.5,
        bounds_min=(-2, -2, -2),
        bounds_max=(2, 2, 2),
        base_res=8,
        levels=5,
    )
    area = _compute_area(result, epsilon=1e-3)
    # Cross-section radius = sqrt(1 - 0.25) → area = π * 0.75
    expected = math.pi * 0.75
    assert abs(area[0].item() - expected) < 0.1, (
        f"Expected ~{expected:.4f}, got {area[0].item()}"
    )


# ============================================================================
# Station outside shape — empty cross-section
# ============================================================================


def test_station_outside():
    """Sphere r=1 sliced at y=2 → area = 0, no inside cells."""
    shape = _make_shape(
        {"result": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}},
        bounds_range=3.0,
    )
    result = quadtree_sdf_eval(
        shape,
        axis="y",
        station=2.0,
        bounds_min=(-3, -3, -3),
        bounds_max=(3, 3, 3),
        base_res=8,
        levels=4,
    )
    area = _compute_area(result, epsilon=1e-3)
    assert area[0].item() < 0.01, f"Expected ~0, got {area[0].item()}"
    assert result.inside_centers.shape[0] == 0, "No inside cells expected"


# ============================================================================
# Hollow box — difference of two boxes
# ============================================================================


def test_hollow_box_area():
    """difference(box[2,4,1], box[1,4,0.5]) along y → area = 2 - 0.5 = 1.5."""
    shape = _make_shape(
        {
            "outer": {"type": "box", "size": [2, 4, 1], "center": [0, 0, 0]},
            "inner": {"type": "box", "size": [1, 4, 0.5], "center": [0, 0, 0]},
            "result": {"type": "difference", "shapes": ["outer", "inner"]},
        },
        bounds_range=2.0,
    )
    result = quadtree_sdf_eval(
        shape,
        axis="y",
        station=0.0,
        bounds_min=(-2, -2, -2),
        bounds_max=(2, 2, 2),
        base_res=8,
        levels=5,
    )
    area = _compute_area(result, epsilon=1e-3)
    expected = 2.0 * 1.0 - 1.0 * 0.5
    assert abs(area[0].item() - expected) < 0.1, (
        f"Expected ~{expected}, got {area[0].item()}"
    )


# ============================================================================
# Ellipse — scaled sphere
# ============================================================================


def test_ellipse_area():
    """Sphere scaled [2, 1, 0.5] along y=0 → ellipse area = π * 2 * 0.5 = π."""
    shape = _make_shape(
        {
            "base": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "result": {"type": "scale", "shape": "base", "factor": [2, 1, 0.5]},
        },
        bounds_range=3.0,
    )
    result = quadtree_sdf_eval(
        shape,
        axis="y",
        station=0.0,
        bounds_min=(-3, -3, -3),
        bounds_max=(3, 3, 3),
        base_res=8,
        levels=5,
    )
    area = _compute_area(result, epsilon=1e-3)
    expected = math.pi * 2.0 * 0.5
    assert abs(area[0].item() - expected) < 0.15, (
        f"Expected ~{expected:.4f}, got {area[0].item()}"
    )


# ============================================================================
# Convergence — error decreases with levels
# ============================================================================


def test_convergence():
    """Sphere area error should decrease with more refinement levels."""
    shape = _make_shape(
        {"result": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}},
        bounds_range=2.0,
    )
    errors = []
    for lvl in range(2, 7):
        result = quadtree_sdf_eval(
            shape,
            axis="y",
            station=0.0,
            bounds_min=(-2, -2, -2),
            bounds_max=(2, 2, 2),
            base_res=8,
            levels=lvl,
        )
        area = _compute_area(result, epsilon=1e-3)
        errors.append(abs(area[0].item() - math.pi))

    # First error should be larger than last
    assert errors[0] > errors[-1], (
        f"No convergence: level 2 error {errors[0]:.6f}, level 6 error {errors[-1]:.6f}"
    )
    # Final error should be small
    assert errors[-1] < 0.01, f"Final error too large: {errors[-1]:.6f}"


# ============================================================================
# Cell sizes — inside cells should have varying sizes
# ============================================================================


def test_cell_sizes_vary():
    """Inside cells from early levels should be larger than boundary cells."""
    shape = _make_shape(
        {"result": {"type": "box", "size": [3, 3, 3], "center": [0, 0, 0]}},
        bounds_range=2.0,
    )
    result = quadtree_sdf_eval(
        shape,
        axis="y",
        station=0.0,
        bounds_min=(-2, -2, -2),
        bounds_max=(2, 2, 2),
        base_res=4,
        levels=4,
    )
    assert result.inside_centers.shape[0] > 0, "Expected inside cells"

    if result.boundary_centers.shape[0] > 0:
        max_inside_hs = result.inside_half_sizes.max().item()
        bnd_hs = result.boundary_half_size.max().item()
        assert max_inside_hs >= bnd_hs, (
            f"Inside half_size ({max_inside_hs}) should be >= "
            f"boundary half_size ({bnd_hs})"
        )


# ============================================================================
# Axis mapping — all three axes should work
# ============================================================================


def test_axis_x():
    """Slicing along x: grid in (y, z)."""
    shape = _make_shape(
        {"result": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}},
        bounds_range=2.0,
    )
    result = quadtree_sdf_eval(
        shape,
        axis="x",
        station=0.0,
        bounds_min=(-2, -2, -2),
        bounds_max=(2, 2, 2),
        base_res=8,
        levels=4,
    )
    assert result.axis == "x"
    assert result.axis_u == "y"
    assert result.axis_v == "z"
    area = _compute_area(result, epsilon=1e-3)
    assert abs(area[0].item() - math.pi) < 0.15


def test_axis_z():
    """Slicing along z: grid in (x, y)."""
    shape = _make_shape(
        {"result": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}},
        bounds_range=2.0,
    )
    result = quadtree_sdf_eval(
        shape,
        axis="z",
        station=0.0,
        bounds_min=(-2, -2, -2),
        bounds_max=(2, 2, 2),
        base_res=8,
        levels=4,
    )
    assert result.axis == "z"
    assert result.axis_u == "x"
    assert result.axis_v == "y"
    area = _compute_area(result, epsilon=1e-3)
    assert abs(area[0].item() - math.pi) < 0.15


# ============================================================================
# Invalid axis
# ============================================================================


def test_invalid_axis():
    """Should raise ValueError for invalid axis."""
    shape = _make_shape(
        {"result": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}},
    )
    try:
        quadtree_sdf_eval(
            shape,
            axis="w",
            station=0.0,
            bounds_min=(-2, -2, -2),
            bounds_max=(2, 2, 2),
        )
        raise AssertionError("Should have raised ValueError")
    except ValueError as e:
        assert "w" in str(e)


# ============================================================================
# Metadata fields
# ============================================================================


def test_metadata():
    """Result should carry axis, station, and axis names."""
    shape = _make_shape(
        {"result": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}},
    )
    result = quadtree_sdf_eval(
        shape,
        axis="y",
        station=0.75,
        bounds_min=(-2, -2, -2),
        bounds_max=(2, 2, 2),
        base_res=4,
        levels=3,
    )
    assert result.axis == "y"
    assert result.station == 0.75
    assert result.axis_u == "x"
    assert result.axis_v == "z"


# ============================================================================
# Boundary SDF shape
# ============================================================================


def test_boundary_sdf_shape():
    """boundary_sdf should be [B, M_bnd] matching boundary_centers."""
    shape = _make_shape(
        {"result": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}},
    )
    result = quadtree_sdf_eval(
        shape,
        axis="y",
        station=0.0,
        bounds_min=(-2, -2, -2),
        bounds_max=(2, 2, 2),
        base_res=8,
        levels=4,
    )
    M_bnd = result.boundary_centers.shape[0]
    assert result.boundary_sdf.shape == (1, M_bnd), (
        f"Expected ({1}, {M_bnd}), got {result.boundary_sdf.shape}"
    )


if __name__ == "__main__":
    test_box_slice_area()
    test_box_has_inside_cells()
    test_sphere_slice_area()
    test_sphere_off_center_slice()
    test_station_outside()
    test_hollow_box_area()
    test_ellipse_area()
    test_convergence()
    test_cell_sizes_vary()
    test_axis_x()
    test_axis_z()
    test_invalid_axis()
    test_metadata()
    test_boundary_sdf_shape()
    print("All tests passed!")
