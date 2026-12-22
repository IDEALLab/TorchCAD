"""
Tests for bezier_halfplane SDF primitive and its helpers.

Covers:
- _eval_bezier_at correctness
- _eval_bezier_deriv_at correctness
- _closest_t accuracy
- Sign correctness
- Distance accuracy
- G1 tangent ray extensions at endpoints
- Shape contract (output shape, no workplane raises, plane=None, unsupported end_caps)
- YAML integration (workplane reference + plane shorthand backward compat)
- Integration with CSG operations
"""

import pytest
import torch

from torchcad.stdlib.curves import CubicBezier2D
from torchcad.stdlib.primitives import (
    _closest_t,
    _eval_bezier_at,
    _eval_bezier_deriv_at,
    bezier_halfplane,
)
from torchcad.stdlib.workplane import Workplane

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def straight_line_cp():
    """Straight line from (-2, 0) to (2, 0) as cubic Bezier."""
    return torch.tensor(
        [[[-2, 0], [-0.667, 0], [0.667, 0], [2, 0]]], dtype=torch.float32
    )


@pytest.fixture
def arch_cp():
    """Arch-shaped curve: [[-2,0], [-1,1.5], [1,1.5], [2,0]]."""
    return torch.tensor([[[-2, 0], [-1, 1.5], [1, 1.5], [2, 0]]], dtype=torch.float32)


@pytest.fixture
def xz_workplane():
    """Standard XZ workplane."""
    return Workplane.from_base("xz")


# =============================================================================
# _eval_bezier_at tests
# =============================================================================


class TestEvalBezierAt:
    def test_endpoints(self, arch_cp):
        """t=0 -> P0, t=1 -> P3."""
        t = torch.tensor([[0.0, 1.0]])  # (1, 2)
        pts = _eval_bezier_at(arch_cp, t)  # (1, 2, 2)
        assert torch.allclose(pts[0, 0], arch_cp[0, 0], atol=1e-6)
        assert torch.allclose(pts[0, 1], arch_cp[0, 3], atol=1e-6)

    def test_matches_curve_sample(self, arch_cp):
        """_eval_bezier_at should match CubicBezier2D.sample() for shared t."""
        curve = CubicBezier2D(arch_cp)
        t_shared = torch.linspace(0, 1, 20)
        ref = curve.sample(t_shared)  # (1, 20, 2)

        # Use _eval_bezier_at with (1, 20) shaped t
        t_per_point = t_shared.unsqueeze(0)  # (1, 20)
        result = _eval_bezier_at(arch_cp, t_per_point)  # (1, 20, 2)
        assert torch.allclose(ref, result, atol=1e-5)

    def test_shape_2d(self, arch_cp):
        """(B, N) t -> (B, N, 2) output."""
        t = torch.rand(1, 50)
        pts = _eval_bezier_at(arch_cp, t)
        assert pts.shape == (1, 50, 2)

    def test_shape_3d(self, arch_cp):
        """(B, N, K) t -> (B, N, K, 2) output."""
        t = torch.rand(1, 50, 8)
        pts = _eval_bezier_at(arch_cp, t)
        assert pts.shape == (1, 50, 8, 2)

    def test_batched(self):
        """B=2 with different curves."""
        cp = torch.tensor(
            [
                [[-1, 0], [0, 1], [1, 1], [2, 0]],
                [[-2, 0], [-1, 2], [1, 2], [2, 0]],
            ],
            dtype=torch.float32,
        )
        t = torch.tensor([[0.5], [0.5]])  # (2, 1)
        pts = _eval_bezier_at(cp, t)  # (2, 1, 2)
        assert pts.shape == (2, 1, 2)
        # Midpoints should differ for different curves
        assert not torch.allclose(pts[0], pts[1])


# =============================================================================
# _eval_bezier_deriv_at tests
# =============================================================================


class TestEvalBezierDerivAt:
    def test_matches_curve_sample_deriv(self, arch_cp):
        """_eval_bezier_deriv_at should match CubicBezier2D.sample_deriv()."""
        curve = CubicBezier2D(arch_cp)
        t_shared = torch.linspace(0, 1, 20)
        ref = curve.sample_deriv(t_shared)  # (1, 20, 2)

        t_per_point = t_shared.unsqueeze(0)  # (1, 20)
        result = _eval_bezier_deriv_at(arch_cp, t_per_point)  # (1, 20, 2)
        assert torch.allclose(ref, result, atol=1e-5)

    def test_finite_difference(self, arch_cp):
        """Derivative should match finite differences."""
        eps = 1e-4
        t = torch.tensor([[0.3, 0.5, 0.7]])  # (1, 3)
        deriv = _eval_bezier_deriv_at(arch_cp, t)  # (1, 3, 2)

        t_plus = t + eps
        t_minus = t - eps
        pts_plus = _eval_bezier_at(arch_cp, t_plus)  # (1, 3, 2)
        pts_minus = _eval_bezier_at(arch_cp, t_minus)  # (1, 3, 2)
        fd = (pts_plus - pts_minus) / (2 * eps)

        assert torch.allclose(deriv, fd, atol=2e-3)

    def test_shape(self, arch_cp):
        """Output shape should be (B, N, 2)."""
        t = torch.rand(1, 50)
        deriv = _eval_bezier_deriv_at(arch_cp, t)
        assert deriv.shape == (1, 50, 2)


# =============================================================================
# _closest_t tests
# =============================================================================


class TestClosestT:
    def test_straight_line_exact(self, straight_line_cp):
        """For a straight line, closest t should be projection onto the line."""
        # Points directly above the line at known positions
        query = torch.tensor([[[0.0, 1.0], [-1.0, 0.5], [1.0, -0.5]]])  # (1, 3, 2)
        t_star = _closest_t(query, straight_line_cp)  # (1, 3)

        # For straight line from (-2,0) to (2,0): t = (x + 2) / 4
        expected_t = torch.tensor([[0.5, 0.25, 0.75]])
        assert torch.allclose(t_star, expected_t, atol=0.05)

    def test_arch_curve(self, arch_cp):
        """Points on the curve should give ~0 distance at closest t."""
        curve = CubicBezier2D(arch_cp)
        t_true = torch.tensor([0.25, 0.5, 0.75])
        pts_on_curve = curve.sample(t_true)  # (1, 3, 2)

        t_star = _closest_t(pts_on_curve, arch_cp)  # (1, 3)
        # Recovered t should be close to true t
        assert torch.allclose(t_star, t_true.unsqueeze(0), atol=0.05)

    def test_batched_b2(self):
        """B=2 should work correctly."""
        cp = torch.tensor(
            [
                [[-2, 0], [-1, 1.5], [1, 1.5], [2, 0]],
                [[-2, 0], [-1, -1.5], [1, -1.5], [2, 0]],
            ],
            dtype=torch.float32,
        )
        query = torch.tensor(
            [
                [[0.0, 2.0]],
                [[0.0, -2.0]],
            ]
        )  # (2, 1, 2)
        t_star = _closest_t(query, cp)  # (2, 1)
        assert t_star.shape == (2, 1)
        # Both should find t near 0.5 (midpoint is closest to points above/below)
        assert torch.allclose(t_star, torch.tensor([[0.5], [0.5]]), atol=0.1)


# =============================================================================
# Sign correctness tests
# =============================================================================


class TestSignCorrectness:
    def test_horizontal_line_above_below(self, straight_line_cp):
        """Points above horizontal line in XZ plane (positive v / positive z) should be LEFT = inside."""
        curve = CubicBezier2D(straight_line_cp, workplane="xz")
        shape = bezier_halfplane(curve)

        # XZ plane: u=x, v=z. Line goes left-to-right along x at z=0.
        # Points above (z > 0) are LEFT of the curve direction -> inside (negative SDF)
        # Points below (z < 0) are RIGHT -> outside (positive SDF)
        pts_above = torch.tensor([[0.0, 0.0, 1.0]])  # (1, 3) - z=1 above
        pts_below = torch.tensor([[0.0, 0.0, -1.0]])  # (1, 3) - z=-1 below

        sdf_above = shape(pts_above)  # (1, 1)
        sdf_below = shape(pts_below)  # (1, 1)

        assert sdf_above[0, 0] < 0, (
            f"Point above line should be inside, got {sdf_above[0, 0]}"
        )
        assert sdf_below[0, 0] > 0, (
            f"Point below line should be outside, got {sdf_below[0, 0]}"
        )

    def test_flip_inverts_sign(self, straight_line_cp):
        """flip=True should invert inside/outside."""
        curve = CubicBezier2D(straight_line_cp, workplane="xz")
        shape_normal = bezier_halfplane(curve, flip=False)
        shape_flipped = bezier_halfplane(curve, flip=True)

        pts = torch.tensor([[0.0, 0.0, 1.0]])
        sdf_normal = shape_normal(pts)
        sdf_flipped = shape_flipped(pts)

        # Signs should be opposite (magnitudes might differ slightly due to caps)
        assert sdf_normal[0, 0] * sdf_flipped[0, 0] < 0

    def test_vertical_line_left_right(self):
        """Vertical line in XZ: points to the left (negative x) should be inside."""
        # Vertical line from (0, -2) to (0, 2) in u,v (x,z) coordinates
        # Direction is upward (0, +4), LEFT means negative x
        cp = torch.tensor(
            [[[0, -2], [0, -0.667], [0, 0.667], [0, 2]]], dtype=torch.float32
        )
        curve = CubicBezier2D(cp, workplane="xz")
        shape = bezier_halfplane(curve)

        # Point at x=-1 (LEFT of upward curve) -> inside
        pts_left = torch.tensor([[-1.0, 0.0, 0.0]])
        # Point at x=+1 (RIGHT of upward curve) -> outside
        pts_right = torch.tensor([[1.0, 0.0, 0.0]])

        sdf_left = shape(pts_left)
        sdf_right = shape(pts_right)

        assert sdf_left[0, 0] < 0, (
            f"Point left of vertical line should be inside, got {sdf_left[0, 0]}"
        )
        assert sdf_right[0, 0] > 0, (
            f"Point right of vertical line should be outside, got {sdf_right[0, 0]}"
        )


# =============================================================================
# Distance accuracy tests
# =============================================================================


class TestDistanceAccuracy:
    def test_straight_line_distance(self, straight_line_cp):
        """Distance to straight line should be |z| for points above/below."""
        curve = CubicBezier2D(straight_line_cp, workplane="xz")
        shape = bezier_halfplane(curve)

        # Point at (0, 0, 1.5) — distance to line at z=0 should be ~1.5
        pts = torch.tensor([[0.0, 0.0, 1.5]])
        sdf = shape(pts)
        assert abs(abs(sdf[0, 0].item()) - 1.5) < 0.1

    def test_brute_force_comparison(self, arch_cp):
        """Unsigned distance should approximately match brute-force min distance."""
        curve = CubicBezier2D(arch_cp, workplane="xz")
        shape = bezier_halfplane(curve)

        # Sample many points on curve for brute-force comparison
        t_dense = torch.linspace(0, 1, 1000)
        curve_pts = curve.sample(t_dense)  # (1, 1000, 2)

        # Test points in XZ plane (y=0)
        test_pts_2d = torch.tensor(
            [
                [0.0, 2.0],  # above arch
                [-1.5, 0.5],  # near start
                [1.0, -0.5],  # below
            ]
        )  # (3, 2)

        for i in range(test_pts_2d.shape[0]):
            q = test_pts_2d[i]  # (2,)
            # Brute-force min distance in 2D
            dists = (curve_pts[0] - q.unsqueeze(0)).norm(dim=-1)  # (1000,)
            bf_dist = dists.min().item()

            # SDF distance (unsigned)
            pt_3d = torch.tensor([[q[0].item(), 0.0, q[1].item()]])
            sdf_val = shape(pt_3d)[0, 0].item()
            sdf_unsigned = abs(sdf_val)

            assert abs(sdf_unsigned - bf_dist) < 0.15, (
                f"Point {i}: brute-force={bf_dist:.3f}, SDF={sdf_unsigned:.3f}"
            )


# =============================================================================
# Square end caps tests
# =============================================================================


class TestTangentRayExtensions:
    def test_behind_p0_uses_tangent_ray(self, arch_cp):
        """Point behind P0 should use tangent ray, not curve distance."""
        curve = CubicBezier2D(arch_cp, workplane="xz")
        shape = bezier_halfplane(curve)

        # P0 is at (-2, 0), tangent points right-ish.
        # Point at (-4, 0, 0.5) is above the tangent ray -> inside (negative)
        pts = torch.tensor([[-4.0, 0.0, 0.5]])
        sdf = shape(pts)
        assert sdf[0, 0] < 0, (
            f"Point above tangent ray at P0 should be inside, got {sdf[0, 0]}"
        )

    def test_past_p3_uses_tangent_ray(self, arch_cp):
        """Point past P3 should use tangent ray, not curve distance."""
        curve = CubicBezier2D(arch_cp, workplane="xz")
        shape = bezier_halfplane(curve)

        # P3 is at (2, 0), tangent points right-ish.
        # Point at (4, 0, 0.5) is above the tangent ray -> inside (negative)
        pts = torch.tensor([[4.0, 0.0, 0.5]])
        sdf = shape(pts)
        assert sdf[0, 0] < 0, (
            f"Point above tangent ray at P3 should be inside, got {sdf[0, 0]}"
        )

    def test_valid_range_unaffected(self, arch_cp):
        """Point in valid range should not be affected by caps."""
        curve = CubicBezier2D(arch_cp, workplane="xz")
        shape = bezier_halfplane(curve)

        # Arch peak is at (0, ~1.125). Point at (0, 0, 1.5) is ABOVE the arch
        # -> LEFT of rightward curve direction -> inside (negative SDF)
        pts = torch.tensor([[0.0, 0.0, 1.5]])
        sdf = shape(pts)
        # Should be inside (negative), caps shouldn't override
        assert sdf[0, 0] < 0, f"Point above arch should be inside, got {sdf[0, 0]}"


# =============================================================================
# Shape contract tests
# =============================================================================


class TestShapeContract:
    def test_output_shape(self, arch_cp):
        """Output should be [B, N]."""
        curve = CubicBezier2D(arch_cp, workplane="xz")
        shape = bezier_halfplane(curve)

        pts = torch.rand(100, 3)
        sdf = shape(pts)
        assert sdf.shape == (1, 100)

    def test_no_workplane_raises(self):
        """Curve without workplane should raise ValueError."""
        cp = torch.rand(1, 4, 2)
        curve = CubicBezier2D(cp)  # No workplane

        with pytest.raises(ValueError, match="workplane"):
            bezier_halfplane(curve)

    def test_plane_is_none(self, arch_cp):
        """bezier_halfplane is a 3D shape, plane should be None."""
        curve = CubicBezier2D(arch_cp, workplane="xz")
        shape = bezier_halfplane(curve)
        assert shape.plane is None

    def test_unsupported_end_caps_raises(self, arch_cp):
        """Unsupported end_caps should raise."""
        curve = CubicBezier2D(arch_cp, workplane="xz")
        with pytest.raises(ValueError, match="not supported"):
            bezier_halfplane(curve, end_caps="round")

    def test_batch_size_attribute(self, arch_cp):
        """batch_size should match curve batch_size."""
        curve = CubicBezier2D(arch_cp, workplane="xz")
        shape = bezier_halfplane(curve)
        assert shape.batch_size == 1

    def test_batched_b2_output(self):
        """B=2 curve with B=2 workplane should produce [2, N] output."""
        cp = torch.tensor(
            [
                [[-2, 0], [-1, 1.5], [1, 1.5], [2, 0]],
                [[-2, 0], [-1, -1.5], [1, -1.5], [2, 0]],
            ],
            dtype=torch.float32,
        )
        wp = Workplane.from_base("xz", offset=torch.zeros(2, 1))
        curve = CubicBezier2D(cp, workplane=wp)
        shape = bezier_halfplane(curve)

        pts = torch.rand(50, 3)
        sdf = shape(pts)
        assert sdf.shape == (2, 50)

    def test_workplane_string_shorthand(self, arch_cp):
        """CubicBezier2D(cp, workplane='xz') should create a Workplane."""
        curve = CubicBezier2D(arch_cp, workplane="xz")
        assert curve.workplane is not None
        assert curve.workplane.batch_size == 1

    def test_workplane_object(self, arch_cp):
        """CubicBezier2D(cp, workplane=Workplane(...)) should store it directly."""
        wp = Workplane.from_base("xz", offset=0.5)
        curve = CubicBezier2D(arch_cp, workplane=wp)
        assert curve.workplane is wp


# =============================================================================
# YAML integration tests
# =============================================================================


class TestYAMLIntegration:
    def test_load_example_yaml(self):
        """Load bezier_halfplane.yaml and evaluate SDF."""
        from torchcad.program import CADProgram

        prog = CADProgram.load_from_yaml(
            "tests/programs/core/yaml/bezier_halfplane.yaml"
        )
        shape = prog._build_single_shape("hp", prog.config["shapes"])

        # Arch peak is at (0, ~1.125). Point well above: inside
        pts_inside = torch.tensor([[0.0, 0.0, 1.5]])
        sdf_inside = shape(pts_inside)
        assert sdf_inside[0, 0] < 0

        # Point below arch: outside
        pts_outside = torch.tensor([[0.0, 0.0, -1.0]])
        sdf_outside = shape(pts_outside)
        assert sdf_outside[0, 0] > 0

    def test_yaml_sign_distance(self):
        """YAML-loaded shape should produce correct sign and reasonable distance."""
        from torchcad.program import CADProgram

        prog = CADProgram.load_from_yaml(
            "tests/programs/core/yaml/bezier_halfplane.yaml"
        )
        shape = prog._build_single_shape("hp", prog.config["shapes"])

        # On curve endpoint P0 at (-2, 0, 0)
        pts = torch.tensor([[-2.0, 0.0, 0.0]])
        sdf = shape(pts)
        # Should be near zero (on the curve boundary)
        assert abs(sdf[0, 0].item()) < 0.2

    def test_yaml_plane_shorthand_backward_compat(self):
        """curves: section with 'plane:' key should still work."""
        from torchcad.program import CADProgram

        prog = CADProgram.load_from_yaml("tests/programs/core/yaml/curves.yaml")
        curves = prog._build_curves()
        # Should have loaded curves without error
        assert len(curves) > 0
        # Each curve should have a workplane attached
        for curve, plane_str, color in curves.values():
            assert curve.workplane is not None

    def test_yaml_workplane_reference(self):
        """curves: section with 'workplane:' reference should resolve correctly."""
        from torchcad.program import CADProgram

        prog = CADProgram.load_from_yaml(
            "tests/programs/core/yaml/bezier_halfplane.yaml"
        )
        curves = prog._build_curves()
        assert "side_profile" in curves
        curve, plane_str, _color = curves["side_profile"]
        assert curve.workplane is not None
        assert plane_str == "xz"


# =============================================================================
# Integration tests
# =============================================================================


class TestIntegration:
    def test_straight_line_approximates_halfplane(self):
        """Straight horizontal line should approximate a flat half-plane."""
        cp = torch.tensor(
            [[[-2, 0], [-0.667, 0], [0.667, 0], [2, 0]]], dtype=torch.float32
        )
        curve = CubicBezier2D(cp, workplane="xz")
        shape = bezier_halfplane(curve)

        # Test a grid of points within the x-range
        x_vals = torch.linspace(-1.5, 1.5, 5)
        for x in x_vals:
            # Above (z > 0) -> inside
            pt_above = torch.tensor([[x.item(), 0.0, 0.5]])
            assert shape(pt_above)[0, 0] < 0

            # Below (z < 0) -> outside
            pt_below = torch.tensor([[x.item(), 0.0, -0.5]])
            assert shape(pt_below)[0, 0] > 0

    def test_composable_with_intersection(self, arch_cp):
        """bezier_halfplane can be intersected with a box."""
        from torchcad.stdlib import box, intersection

        curve = CubicBezier2D(arch_cp, workplane="xz")
        halfplane = bezier_halfplane(curve)

        bounding = box(
            size=torch.tensor([[4.0, 2.0, 3.0]]), center=torch.tensor([[0.0, 0.0, 0.0]])
        )
        clipped = intersection(halfplane, bounding)

        pts = torch.rand(50, 3) * 6 - 3
        sdf = clipped(pts)
        assert sdf.shape == (1, 50)
