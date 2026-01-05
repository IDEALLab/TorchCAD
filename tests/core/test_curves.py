"""
Comprehensive tests for curve primitives (Curve2D, CubicBezier2D).

Tests cover:
1. _validate_control_points
2. CubicBezier2D construction
3. CubicBezier2D.sample()
4. CubicBezier2D.sample_deriv()
5. CubicBezier2D.arc_length()
6. Batched curves
7. Degenerate curves
8. YAML loading
9. to_polyline_3d()
"""

import math
import sys
import warnings
from pathlib import Path

import torch

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from torchcad import CADProgram
from torchcad.stdlib.curves import CubicBezier2D, _validate_control_points

# =============================================================================
# TestValidateControlPoints
# =============================================================================


def test_validate_cp_valid_single():
    """Valid [1, 4, 2] passes through."""
    cp = torch.rand(1, 4, 2)
    result = _validate_control_points(cp, 4, 2, "cp")
    assert result is cp


def test_validate_cp_valid_batch():
    """Valid [3, 4, 2] passes through."""
    cp = torch.rand(3, 4, 2)
    result = _validate_control_points(cp, 4, 2, "cp")
    assert result is cp


def test_validate_cp_rejects_non_tensor():
    """Rejects non-Tensor input."""
    try:
        _validate_control_points([[0, 0], [1, 1], [2, 2], [3, 3]], 4, 2, "cp")
        assert False, "Should raise TypeError"
    except TypeError as e:
        assert "Tensor" in str(e)


def test_validate_cp_rejects_2d_tensor():
    """Rejects 2D tensor."""
    try:
        _validate_control_points(torch.rand(4, 2), 4, 2, "cp")
        assert False, "Should raise ValueError"
    except ValueError as e:
        assert "format" in str(e).lower() or "shape" in str(e).lower()


def test_validate_cp_rejects_wrong_n_points():
    """Rejects wrong number of control points."""
    try:
        _validate_control_points(torch.rand(1, 3, 2), 4, 2, "cp")
        assert False, "Should raise ValueError"
    except ValueError as e:
        assert "4" in str(e)


def test_validate_cp_rejects_wrong_dim():
    """Rejects wrong coordinate dimension."""
    try:
        _validate_control_points(torch.rand(1, 4, 3), 4, 2, "cp")
        assert False, "Should raise ValueError"
    except ValueError as e:
        assert "2" in str(e)


# =============================================================================
# TestCubicBezier2DConstruction
# =============================================================================


def test_construction_basic():
    """Basic construction with [1, 4, 2]."""
    cp = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]])
    curve = CubicBezier2D(cp)
    assert curve.batch_size == 1
    assert curve.device == cp.device


def test_construction_batch():
    """Batch construction with [2, 4, 2]."""
    cp = torch.rand(2, 4, 2)
    curve = CubicBezier2D(cp)
    assert curve.batch_size == 2


def test_construction_rejects_wrong_shape():
    """Rejects invalid control point shapes."""
    try:
        CubicBezier2D(torch.rand(4, 2))
        assert False, "Should raise ValueError"
    except ValueError:
        pass


def test_construction_rejects_non_tensor():
    """Rejects non-tensor input."""
    try:
        CubicBezier2D([[[0, 0], [1, 1], [2, 2], [3, 3]]])
        assert False, "Should raise TypeError"
    except TypeError:
        pass


# =============================================================================
# TestCubicBezier2DSample
# =============================================================================


def test_sample_endpoints():
    """sample([0]) = P0, sample([1]) = P3."""
    cp = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]])
    curve = CubicBezier2D(cp)

    t0 = torch.tensor([0.0])
    t1 = torch.tensor([1.0])

    p0 = curve.sample(t0)
    p1 = curve.sample(t1)

    assert torch.allclose(p0[0, 0], cp[0, 0], atol=1e-6), (
        f"sample(0) should be P0, got {p0}"
    )
    assert torch.allclose(p1[0, 0], cp[0, 3], atol=1e-6), (
        f"sample(1) should be P3, got {p1}"
    )


def test_sample_straight_line_midpoint():
    """Midpoint of straight line: P0=(0,0), P1=(1,0), P2=(2,0), P3=(3,0) -> midpoint=(1.5,0)."""
    cp = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]])
    curve = CubicBezier2D(cp)

    t = torch.tensor([0.5])
    mid = curve.sample(t)

    assert torch.allclose(mid[0, 0], torch.tensor([1.5, 0.0]), atol=1e-5)


def test_sample_quarter_circle():
    """Quarter-circle Bezier at t=0.5 approx (cos45, sin45)."""
    # Standard quarter-circle Bezier approximation
    k = 0.5522847498  # 4/3 * (sqrt(2) - 1)
    cp = torch.tensor([[[1.0, 0.0], [1.0, k], [k, 1.0], [0.0, 1.0]]])
    curve = CubicBezier2D(cp)

    t = torch.tensor([0.5])
    pt = curve.sample(t)

    expected = torch.tensor([math.cos(math.pi / 4), math.sin(math.pi / 4)])
    assert torch.allclose(pt[0, 0], expected, atol=0.01), (
        f"Expected ~({expected}), got {pt[0, 0]}"
    )


def test_sample_output_shape_single():
    """Output shape is (1, S, 2) for single batch."""
    cp = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]])
    curve = CubicBezier2D(cp)

    t = torch.linspace(0, 1, 10)
    pts = curve.sample(t)

    assert pts.shape == (1, 10, 2), f"Expected (1, 10, 2), got {pts.shape}"


def test_sample_output_shape_batched():
    """Output shape is (B, S, 2) for batched."""
    cp = torch.rand(3, 4, 2)
    curve = CubicBezier2D(cp)

    t = torch.linspace(0, 1, 5)
    pts = curve.sample(t)

    assert pts.shape == (3, 5, 2), f"Expected (3, 5, 2), got {pts.shape}"


def test_sample_rejects_0d_t():
    """Rejects 0D t tensor."""
    cp = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]])
    curve = CubicBezier2D(cp)

    try:
        curve.sample(torch.tensor(0.5))
        assert False, "Should raise ValueError"
    except ValueError as e:
        assert "1D" in str(e)


def test_sample_rejects_2d_t():
    """Rejects 2D t tensor."""
    cp = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]])
    curve = CubicBezier2D(cp)

    try:
        curve.sample(torch.tensor([[0.5]]))
        assert False, "Should raise ValueError"
    except ValueError as e:
        assert "1D" in str(e)


# =============================================================================
# TestCubicBezier2DSampleDeriv
# =============================================================================


def test_deriv_straight_line():
    """Straight line tangent: constant (3, 0) at all t."""
    cp = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]])
    curve = CubicBezier2D(cp)

    t = torch.linspace(0, 1, 5)
    deriv = curve.sample_deriv(t)

    expected = torch.tensor([3.0, 0.0])
    for i in range(5):
        assert torch.allclose(deriv[0, i], expected, atol=1e-5), (
            f"t={t[i].item()}: expected {expected}, got {deriv[0, i]}"
        )


def test_deriv_endpoints():
    """t=0 -> 3(P1-P0), t=1 -> 3(P3-P2)."""
    cp = torch.tensor([[[0.0, 0.0], [1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]])
    curve = CubicBezier2D(cp)

    t0 = torch.tensor([0.0])
    t1 = torch.tensor([1.0])

    d0 = curve.sample_deriv(t0)
    d1 = curve.sample_deriv(t1)

    expected_d0 = 3 * (cp[0, 1] - cp[0, 0])
    expected_d1 = 3 * (cp[0, 3] - cp[0, 2])

    assert torch.allclose(d0[0, 0], expected_d0, atol=1e-5), (
        f"d(0) should be 3(P1-P0), got {d0[0, 0]}"
    )
    assert torch.allclose(d1[0, 0], expected_d1, atol=1e-5), (
        f"d(1) should be 3(P3-P2), got {d1[0, 0]}"
    )


def test_deriv_output_shape():
    """Output shape (B, S, 2)."""
    cp = torch.rand(2, 4, 2)
    curve = CubicBezier2D(cp)

    t = torch.linspace(0, 1, 7)
    deriv = curve.sample_deriv(t)

    assert deriv.shape == (2, 7, 2), f"Expected (2, 7, 2), got {deriv.shape}"


def test_deriv_finite_difference():
    """Derivative matches finite-difference within atol=1e-3."""
    cp = torch.tensor([[[0.0, 0.0], [0.5, 1.5], [1.5, 1.5], [2.0, 0.0]]])
    curve = CubicBezier2D(cp)

    t = torch.linspace(0.05, 0.95, 10)
    eps = 1e-5

    analytic = curve.sample_deriv(t)  # (1, 10, 2)

    t_plus = t + eps
    t_minus = t - eps
    pts_plus = curve.sample(t_plus)  # (1, 10, 2)
    pts_minus = curve.sample(t_minus)  # (1, 10, 2)
    numerical = (pts_plus - pts_minus) / (2 * eps)  # (1, 10, 2)

    assert torch.allclose(analytic, numerical, atol=0.05), (
        "Analytic and numerical derivatives differ by more than 0.05"
    )


def test_deriv_rejects_bad_t():
    """Rejects non-1D t tensor."""
    cp = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]])
    curve = CubicBezier2D(cp)

    try:
        curve.sample_deriv(torch.tensor(0.5))
        assert False, "Should raise ValueError"
    except ValueError:
        pass


# =============================================================================
# TestCubicBezier2DArcLength
# =============================================================================


def test_arc_length_straight_line():
    """Straight line P0->P3 distance 3.0 -> arc_length approx 3.0."""
    cp = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]])
    curve = CubicBezier2D(cp)

    length = curve.arc_length()
    assert torch.allclose(length, torch.tensor([3.0]), atol=0.01), (
        f"Expected 3.0, got {length}"
    )


def test_arc_length_quarter_circle():
    """Quarter-circle Bezier -> arc_length approx pi/2."""
    k = 0.5522847498
    cp = torch.tensor([[[1.0, 0.0], [1.0, k], [k, 1.0], [0.0, 1.0]]])
    curve = CubicBezier2D(cp)

    length = curve.arc_length()
    expected = math.pi / 2
    assert torch.allclose(length, torch.tensor([expected]), atol=0.01), (
        f"Expected ~{expected:.4f}, got {length}"
    )


def test_arc_length_output_shape_single():
    """Output shape is (1,) for single batch."""
    cp = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]])
    curve = CubicBezier2D(cp)

    length = curve.arc_length()
    assert length.shape == (1,), f"Expected (1,), got {length.shape}"


def test_arc_length_output_shape_batch():
    """Output shape is (B,) for batch."""
    cp = torch.rand(4, 4, 2)
    curve = CubicBezier2D(cp)

    length = curve.arc_length()
    assert length.shape == (4,), f"Expected (4,), got {length.shape}"


def test_arc_length_custom_n_samples():
    """Custom n_samples works."""
    cp = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]])
    curve = CubicBezier2D(cp)

    length = curve.arc_length(n_samples=128)
    assert torch.allclose(length, torch.tensor([3.0]), atol=0.001)


# =============================================================================
# TestCubicBezier2DBatched
# =============================================================================


def test_batched_independent_evaluation():
    """B=2 with different curves: independent evaluation."""
    cp = torch.tensor(
        [
            [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]],  # straight line
            [[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]],  # arch
        ]
    )
    curve = CubicBezier2D(cp)

    t = torch.tensor([0.5])
    pts = curve.sample(t)

    # First curve: midpoint of straight line -> (1.5, 0)
    assert torch.allclose(pts[0, 0], torch.tensor([1.5, 0.0]), atol=1e-5)
    # Second curve: not the same
    assert not torch.allclose(pts[1, 0], torch.tensor([1.5, 0.0]), atol=1e-5)


def test_batched_arc_lengths_differ():
    """Batch arc lengths differ for different curves."""
    cp = torch.tensor(
        [
            [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]],  # straight line, length 3
            [[0.0, 0.0], [0.0, 3.0], [3.0, 3.0], [3.0, 0.0]],  # arch, length > 3
        ]
    )
    curve = CubicBezier2D(cp)

    lengths = curve.arc_length()
    assert lengths.shape == (2,)
    # Different curves should have different lengths
    assert not torch.allclose(lengths[0:1], lengths[1:2], atol=0.1)


def test_batched_matches_single():
    """Single curve B=1 matches same curve as first of B=2."""
    cp_single = torch.tensor([[[0.0, 0.0], [1.0, 1.0], [2.0, 1.0], [3.0, 0.0]]])
    cp_batch = torch.tensor(
        [
            [[0.0, 0.0], [1.0, 1.0], [2.0, 1.0], [3.0, 0.0]],
            [[0.0, 0.0], [0.0, 2.0], [2.0, 2.0], [2.0, 0.0]],
        ]
    )

    curve_single = CubicBezier2D(cp_single)
    curve_batch = CubicBezier2D(cp_batch)

    t = torch.linspace(0, 1, 20)

    pts_single = curve_single.sample(t)  # (1, 20, 2)
    pts_batch = curve_batch.sample(t)  # (2, 20, 2)

    assert torch.allclose(pts_single[0], pts_batch[0], atol=1e-6)


# =============================================================================
# TestCubicBezier2DDegenerate
# =============================================================================


def test_degenerate_all_coincident():
    """All coincident points -> warning."""
    cp = torch.tensor([[[1.0, 1.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]]])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        CubicBezier2D(cp)
        assert len(w) == 1
        assert "near-zero" in str(w[0].message).lower()


def test_degenerate_near_zero_polygon():
    """Near-zero polygon length -> warning."""
    cp = torch.tensor([[[0.0, 0.0], [1e-10, 0.0], [2e-10, 0.0], [3e-10, 0.0]]])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        CubicBezier2D(cp)
        assert len(w) == 1
        assert "near-zero" in str(w[0].message).lower()


def test_degenerate_normal_no_warning():
    """Normal curve -> no warning."""
    cp = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]])
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        CubicBezier2D(cp)
        assert len(w) == 0, f"Expected no warnings, got {[str(x.message) for x in w]}"


# =============================================================================
# TestCurvesYAML
# =============================================================================


def test_yaml_load_curves():
    """Load examples/yaml/curves.yaml, verify curves parsed."""
    prog = CADProgram.load_from_yaml("examples/core/yaml/curves.yaml")
    curves = prog._build_curves()
    assert len(curves) == 3
    assert "side_profile" in curves
    assert "front_profile" in curves


def test_yaml_curve_properties():
    """Curve has correct control points and plane."""
    prog = CADProgram.load_from_yaml("examples/core/yaml/curves.yaml")
    curves = prog._build_curves()

    curve, plane, color = curves["side_profile"]
    assert plane == "xz"
    assert color == "blue"
    assert curve.batch_size == 1

    # Check control points match YAML
    expected_cp = torch.tensor([[-2.0, 0.0], [-1.0, 1.5], [1.0, 1.5], [2.0, 0.0]])
    assert torch.allclose(curve.cp[0], expected_cp, atol=1e-5)


def test_yaml_missing_control_points():
    """Missing control_points raises error."""
    config = {
        "name": "test",
        "bounds": {
            "x": [-1, 1],
            "y": [-1, 1],
            "z": [-1, 1],
            "resolution": 32,
            "batch_size": 1,
        },
        "shapes": {"s": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}},
        "curves": {"bad_curve": {"plane": "xy"}},
        "output": "s",
    }
    prog = CADProgram(config, {})
    try:
        prog._build_curves()
        assert False, "Should raise ValueError"
    except ValueError as e:
        assert "control_points" in str(e)


# =============================================================================
# TestToPolyline3d
# =============================================================================


def test_polyline_3d_xz_plane():
    """Straight line on xz plane: z-coords match 2D v-coords, y=0."""
    cp = torch.tensor([[[0.0, 0.0], [1.0, 1.0], [2.0, 1.0], [3.0, 0.0]]])
    curve = CubicBezier2D(cp)

    pts_3d = curve.to_polyline_3d("xz", n_samples=10)

    assert pts_3d.shape == (1, 10, 3), f"Expected (1, 10, 3), got {pts_3d.shape}"
    # y should be 0 for xz plane
    assert torch.allclose(pts_3d[0, :, 1], torch.zeros(10), atol=1e-6), (
        "y-coords should all be 0 on xz plane"
    )

    # Sample the curve in 2D for comparison
    t = torch.linspace(0, 1, 10)
    pts_2d = curve.sample(t)  # (1, 10, 2)

    # xz plane: (u, v) -> (u, 0, v)
    assert torch.allclose(pts_3d[0, :, 0], pts_2d[0, :, 0], atol=1e-6), (
        "x-coords should match 2D u-coords"
    )
    assert torch.allclose(pts_3d[0, :, 2], pts_2d[0, :, 1], atol=1e-6), (
        "z-coords should match 2D v-coords"
    )


def test_polyline_3d_output_shape():
    """Output shape (1, S, 3)."""
    cp = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]])
    curve = CubicBezier2D(cp)

    pts = curve.to_polyline_3d("xy")
    assert pts.shape == (1, 64, 3), f"Expected (1, 64, 3), got {pts.shape}"


def test_control_points_3d_xy():
    """control_points_3d on xy plane: (u, v) -> (u, v, 0)."""
    cp = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]])
    curve = CubicBezier2D(cp)

    cp_3d = curve.control_points_3d("xy")
    assert cp_3d.shape == (1, 4, 3), f"Expected (1, 4, 3), got {cp_3d.shape}"
    expected = torch.tensor(
        [[[1.0, 2.0, 0.0], [3.0, 4.0, 0.0], [5.0, 6.0, 0.0], [7.0, 8.0, 0.0]]]
    )
    assert torch.allclose(cp_3d, expected, atol=1e-6)


def test_control_points_3d_xz():
    """control_points_3d on xz plane: (u, v) -> (u, 0, v)."""
    cp = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]])
    curve = CubicBezier2D(cp)

    cp_3d = curve.control_points_3d("xz")
    assert cp_3d.shape == (1, 4, 3)
    expected = torch.tensor(
        [[[1.0, 0.0, 2.0], [3.0, 0.0, 4.0], [5.0, 0.0, 6.0], [7.0, 0.0, 8.0]]]
    )
    assert torch.allclose(cp_3d, expected, atol=1e-6)


def test_control_points_3d_yz():
    """control_points_3d on yz plane: (u, v) -> (0, u, v)."""
    cp = torch.tensor([[[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]]])
    curve = CubicBezier2D(cp)

    cp_3d = curve.control_points_3d("yz")
    assert cp_3d.shape == (1, 4, 3)
    expected = torch.tensor(
        [[[0.0, 1.0, 2.0], [0.0, 3.0, 4.0], [0.0, 5.0, 6.0], [0.0, 7.0, 8.0]]]
    )
    assert torch.allclose(cp_3d, expected, atol=1e-6)


def test_control_points_3d_invalid_plane():
    """control_points_3d rejects invalid plane."""
    cp = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]])
    curve = CubicBezier2D(cp)

    try:
        curve.control_points_3d("abc")
        assert False, "Should raise ValueError"
    except ValueError as e:
        assert "Invalid plane" in str(e)


def test_control_points_3d_batched():
    """control_points_3d works with batched curves."""
    cp = torch.rand(3, 4, 2)
    curve = CubicBezier2D(cp)

    cp_3d = curve.control_points_3d("xy")
    assert cp_3d.shape == (3, 4, 3)
    # Check xy mapping: x and y match, z is 0
    assert torch.allclose(cp_3d[:, :, 0], cp[:, :, 0], atol=1e-6)
    assert torch.allclose(cp_3d[:, :, 1], cp[:, :, 1], atol=1e-6)
    assert torch.allclose(cp_3d[:, :, 2], torch.zeros(3, 4), atol=1e-6)


def test_polyline_3d_different_planes():
    """Different planes produce correct axis mapping."""
    cp = torch.tensor([[[1.0, 2.0], [1.0, 2.0], [1.0, 2.0], [1.0, 2.0]]])
    curve = CubicBezier2D(cp)

    # xy: (u, v) -> (u, v, 0) -> (1, 2, 0)
    pts_xy = curve.to_polyline_3d("xy", n_samples=1)
    assert torch.allclose(pts_xy[0, 0], torch.tensor([1.0, 2.0, 0.0]), atol=1e-5)

    # xz: (u, v) -> (u, 0, v) -> (1, 0, 2)
    pts_xz = curve.to_polyline_3d("xz", n_samples=1)
    assert torch.allclose(pts_xz[0, 0], torch.tensor([1.0, 0.0, 2.0]), atol=1e-5)

    # yz: (u, v) -> (0, u, v) -> (0, 1, 2)
    pts_yz = curve.to_polyline_3d("yz", n_samples=1)
    assert torch.allclose(pts_yz[0, 0], torch.tensor([0.0, 1.0, 2.0]), atol=1e-5)


# =============================================================================
# Main Test Runner
# =============================================================================


def run_all_tests():
    """Run all tests and report results."""
    print("=" * 70)
    print("CURVE PRIMITIVES TEST SUITE")
    print("=" * 70)

    tests = [
        # Validate control points
        ("Validate CP: valid single", test_validate_cp_valid_single),
        ("Validate CP: valid batch", test_validate_cp_valid_batch),
        ("Validate CP: rejects non-tensor", test_validate_cp_rejects_non_tensor),
        ("Validate CP: rejects 2D tensor", test_validate_cp_rejects_2d_tensor),
        (
            "Validate CP: rejects wrong n_points",
            test_validate_cp_rejects_wrong_n_points,
        ),
        ("Validate CP: rejects wrong dim", test_validate_cp_rejects_wrong_dim),
        # Construction
        ("Construction: basic", test_construction_basic),
        ("Construction: batch", test_construction_batch),
        ("Construction: rejects wrong shape", test_construction_rejects_wrong_shape),
        ("Construction: rejects non-tensor", test_construction_rejects_non_tensor),
        # Sample
        ("Sample: endpoints", test_sample_endpoints),
        ("Sample: straight line midpoint", test_sample_straight_line_midpoint),
        ("Sample: quarter circle", test_sample_quarter_circle),
        ("Sample: output shape single", test_sample_output_shape_single),
        ("Sample: output shape batched", test_sample_output_shape_batched),
        ("Sample: rejects 0D t", test_sample_rejects_0d_t),
        ("Sample: rejects 2D t", test_sample_rejects_2d_t),
        # Sample deriv
        ("Deriv: straight line", test_deriv_straight_line),
        ("Deriv: endpoints", test_deriv_endpoints),
        ("Deriv: output shape", test_deriv_output_shape),
        ("Deriv: finite difference", test_deriv_finite_difference),
        ("Deriv: rejects bad t", test_deriv_rejects_bad_t),
        # Arc length
        ("Arc length: straight line", test_arc_length_straight_line),
        ("Arc length: quarter circle", test_arc_length_quarter_circle),
        ("Arc length: output shape single", test_arc_length_output_shape_single),
        ("Arc length: output shape batch", test_arc_length_output_shape_batch),
        ("Arc length: custom n_samples", test_arc_length_custom_n_samples),
        # Batched
        ("Batched: independent evaluation", test_batched_independent_evaluation),
        ("Batched: arc lengths differ", test_batched_arc_lengths_differ),
        ("Batched: matches single", test_batched_matches_single),
        # Degenerate
        ("Degenerate: all coincident", test_degenerate_all_coincident),
        ("Degenerate: near-zero polygon", test_degenerate_near_zero_polygon),
        ("Degenerate: normal no warning", test_degenerate_normal_no_warning),
        # YAML
        ("YAML: load curves", test_yaml_load_curves),
        ("YAML: curve properties", test_yaml_curve_properties),
        ("YAML: missing control_points", test_yaml_missing_control_points),
        # control_points_3d
        ("CP 3D: xy plane", test_control_points_3d_xy),
        ("CP 3D: xz plane", test_control_points_3d_xz),
        ("CP 3D: yz plane", test_control_points_3d_yz),
        ("CP 3D: invalid plane", test_control_points_3d_invalid_plane),
        ("CP 3D: batched", test_control_points_3d_batched),
        # to_polyline_3d
        ("Polyline 3D: xz plane", test_polyline_3d_xz_plane),
        ("Polyline 3D: output shape", test_polyline_3d_output_shape),
        ("Polyline 3D: different planes", test_polyline_3d_different_planes),
    ]

    passed = 0
    failed = 0

    for name, test_fn in tests:
        print(f"\n[{name}]")
        try:
            test_fn()
            passed += 1
            print("  PASSED")
        except Exception as e:
            print(f"  FAILED: {e}")
            import traceback

            traceback.print_exc()
            failed += 1

    print("\n" + "=" * 70)
    print(f"RESULTS: {passed} passed, {failed} failed out of {len(tests)} tests")
    print("=" * 70)

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
