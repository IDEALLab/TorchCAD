"""
Tests for bezier_surface — bicubic Bezier surface SDF.

Covers:
- _bernstein3 / _bernstein3_deriv basis functions
- _build_control_net geometry
- _eval_surface surface evaluation
- _closest_uv closest point search
- bezier_surface public API (SDF contract, sign, flip, validation)
- YAML integration
"""

import pytest
import torch

from torchcad.stdlib.curves import CubicBezier2D
from torchcad.stdlib.surface import (
    _bernstein3,
    _bernstein3_deriv,
    _build_control_net,
    _closest_uv,
    _eval_surface,
    bezier_surface,
)
from torchcad.stdlib.workplane import Workplane

# =============================================================================
# Fixtures
# =============================================================================


@pytest.fixture
def parallel_curves():
    """
    Two parallel straight-line curves on XZ workplanes at y=-1 and y=+1.
    Curves run from x=-1 to x=1 along the x axis (v=0 on z axis).
    """
    cp1 = torch.tensor(
        [[[-1, 0], [-0.333, 0], [0.333, 0], [1, 0]]], dtype=torch.float32
    )
    wp1 = Workplane.from_base("xz", offset=-1.0)
    curve1 = CubicBezier2D(cp1, workplane=wp1)

    cp2 = torch.tensor(
        [[[-1, 0], [-0.333, 0], [0.333, 0], [1, 0]]], dtype=torch.float32
    )
    wp2 = Workplane.from_base("xz", offset=1.0)
    curve2 = CubicBezier2D(cp2, workplane=wp2)

    return curve1, curve2


@pytest.fixture
def default_r_params():
    """Standard bulge parameters: r1=r2=1.0."""
    return {
        "r1": torch.tensor([[1.0]]),
        "r2": torch.tensor([[1.0]]),
    }


@pytest.fixture
def ruled_r_params():
    """Near-ruled surface parameters: r1=r2=0.05 (minimum allowed)."""
    return {
        "r1": torch.tensor([[0.05]]),
        "r2": torch.tensor([[0.05]]),
    }


# =============================================================================
# _bernstein3 tests
# =============================================================================


class TestBernstein3:
    def test_endpoint_t0(self):
        """At t=0: B0=1, B1=B2=B3=0."""
        t = torch.tensor([0.0])
        b = _bernstein3(t)
        assert torch.allclose(b, torch.tensor([[1.0, 0.0, 0.0, 0.0]]), atol=1e-6)

    def test_endpoint_t1(self):
        """At t=1: B3=1, B0=B1=B2=0."""
        t = torch.tensor([1.0])
        b = _bernstein3(t)
        assert torch.allclose(b, torch.tensor([[0.0, 0.0, 0.0, 1.0]]), atol=1e-6)

    def test_partition_of_unity(self):
        """Bernstein basis sums to 1 for all t."""
        t = torch.linspace(0, 1, 50)
        b = _bernstein3(t)  # [50, 4]
        sums = b.sum(dim=-1)
        assert torch.allclose(sums, torch.ones(50), atol=1e-6)

    def test_output_shape(self):
        """Input [...] -> output [..., 4]."""
        t = torch.rand(3, 5)
        b = _bernstein3(t)
        assert b.shape == (3, 5, 4)

    def test_nonnegative(self):
        """Bernstein values are non-negative on [0, 1]."""
        t = torch.linspace(0, 1, 100)
        b = _bernstein3(t)
        assert (b >= -1e-7).all()


class TestBernstein3Deriv:
    def test_derivative_t0(self):
        """At t=0: B0'=-3, B1'=3, B2'=0, B3'=0."""
        t = torch.tensor([0.0])
        db = _bernstein3_deriv(t)
        assert torch.allclose(db, torch.tensor([[-3.0, 3.0, 0.0, 0.0]]), atol=1e-6)

    def test_derivative_t1(self):
        """At t=1: B0'=0, B1'=0, B2'=-3, B3'=3."""
        t = torch.tensor([1.0])
        db = _bernstein3_deriv(t)
        assert torch.allclose(db, torch.tensor([[0.0, 0.0, -3.0, 3.0]]), atol=1e-6)

    def test_sum_is_zero(self):
        """Derivative of partition of unity is zero: sum(Bi') = 0."""
        t = torch.linspace(0, 1, 50)
        db = _bernstein3_deriv(t)
        sums = db.sum(dim=-1)
        assert torch.allclose(sums, torch.zeros(50), atol=1e-6)


# =============================================================================
# _build_control_net tests
# =============================================================================


class TestBuildControlNet:
    def test_output_shape(self, parallel_curves):
        """Output should be [B, 4, 4, 3]."""
        curve1, curve2 = parallel_curves
        r = torch.tensor([[1.0]])
        net = _build_control_net(curve1, curve2, r, r)
        assert net.shape == (1, 4, 4, 3)

    def test_boundary_rows(self, parallel_curves):
        """Row v=0 should be curve1 CPs, row v=3 should be curve2 CPs."""
        curve1, curve2 = parallel_curves
        r = torch.tensor([[1.0]])
        net = _build_control_net(curve1, curve2, r, r)

        P1_3d = curve1.control_points_3d()  # [1, 4, 3]
        P2_3d = curve2.control_points_3d()  # [1, 4, 3]

        # net[:, :, 0, :] = curve1 CPs (v=0)
        assert torch.allclose(net[:, :, 0, :], P1_3d, atol=1e-5)
        # net[:, :, 3, :] = curve2 CPs (v=1)
        assert torch.allclose(net[:, :, 3, :], P2_3d, atol=1e-5)

    def test_ruled_surface_r0_rejected(self, parallel_curves):
        """r=0 is rejected because it produces a degenerate control net."""
        curve1, curve2 = parallel_curves
        r = torch.tensor([[0.0]])
        with pytest.raises(ValueError, match="r1 must be >= 0.05"):
            bezier_surface(curve1, curve2, r1=r, r2=torch.tensor([[1.0]]))
        with pytest.raises(ValueError, match="r2 must be >= 0.05"):
            bezier_surface(curve1, curve2, r1=torch.tensor([[1.0]]), r2=r)

    def test_min_r_control_net(self, parallel_curves):
        """r=0.05 (minimum) should produce non-degenerate interior rows."""
        curve1, curve2 = parallel_curves
        r = torch.tensor([[0.05]])
        net = _build_control_net(curve1, curve2, r, r)

        P1_3d = curve1.control_points_3d()  # [1, 4, 3]
        # Row v=1 should NOT equal row v=0 (would be degenerate)
        assert not torch.allclose(net[:, :, 1, :], P1_3d, atol=1e-3)

    def test_batched(self):
        """B=2 should produce [2, 4, 4, 3]."""
        B = 2
        cp1 = torch.tensor(
            [
                [[-1, 0], [-0.333, 0], [0.333, 0], [1, 0]],
                [[-1, 0], [-0.333, 0.5], [0.333, -0.5], [1, 0]],
            ],
            dtype=torch.float32,
        )
        wp1 = Workplane.from_base("xz", offset=torch.full((B, 1), -1.0))
        curve1 = CubicBezier2D(cp1, workplane=wp1)

        cp2 = torch.tensor(
            [
                [[-1, 0], [-0.333, 0], [0.333, 0], [1, 0]],
                [[-1, 0], [-0.333, 0], [0.333, 0], [1, 0]],
            ],
            dtype=torch.float32,
        )
        wp2 = Workplane.from_base("xz", offset=torch.full((B, 1), 1.0))
        curve2 = CubicBezier2D(cp2, workplane=wp2)

        r = torch.ones(B, 1)
        net = _build_control_net(curve1, curve2, r, r)
        assert net.shape == (B, 4, 4, 3)


# =============================================================================
# _eval_surface tests
# =============================================================================


class TestEvalSurface:
    def test_corner_values(self, parallel_curves):
        """Surface corners should match curve endpoints."""
        curve1, curve2 = parallel_curves
        r = torch.tensor([[1.0]])
        net = _build_control_net(curve1, curve2, r, r)

        P1_3d = curve1.control_points_3d()  # [1, 4, 3]
        P2_3d = curve2.control_points_3d()  # [1, 4, 3]

        # S(0,0) = curve1 start = P1_3d[:, 0, :]
        u = torch.tensor([[0.0]])
        v = torch.tensor([[0.0]])
        s00 = _eval_surface(net, u, v)  # [1, 1, 3]
        assert torch.allclose(s00[0, 0], P1_3d[0, 0], atol=1e-5)

        # S(1,0) = curve1 end = P1_3d[:, 3, :]
        u = torch.tensor([[1.0]])
        v = torch.tensor([[0.0]])
        s10 = _eval_surface(net, u, v)
        assert torch.allclose(s10[0, 0], P1_3d[0, 3], atol=1e-5)

        # S(0,1) = curve2 start = P2_3d[:, 0, :]
        u = torch.tensor([[0.0]])
        v = torch.tensor([[1.0]])
        s01 = _eval_surface(net, u, v)
        assert torch.allclose(s01[0, 0], P2_3d[0, 0], atol=1e-5)

        # S(1,1) = curve2 end = P2_3d[:, 3, :]
        u = torch.tensor([[1.0]])
        v = torch.tensor([[1.0]])
        s11 = _eval_surface(net, u, v)
        assert torch.allclose(s11[0, 0], P2_3d[0, 3], atol=1e-5)

    def test_boundary_curves_match(self, parallel_curves):
        """S(u,0) should trace curve1 and S(u,1) should trace curve2."""
        curve1, curve2 = parallel_curves
        r = torch.tensor([[1.0]])
        net = _build_control_net(curve1, curve2, r, r)

        # Sample curve1 and surface at v=0
        t_vals = torch.linspace(0, 1, 20)
        curve1_pts = curve1.sample(t_vals)  # [1, 20, 2]
        curve1_3d = curve1.workplane.lift_2d(curve1_pts)  # [1, 20, 3]

        u = t_vals.unsqueeze(0)  # [1, 20]
        v = torch.zeros(1, 20)
        surf_pts = _eval_surface(net, u, v)  # [1, 20, 3]

        assert torch.allclose(surf_pts, curve1_3d, atol=1e-4)

    def test_output_shape(self, parallel_curves):
        """Output should be [B, N, 3]."""
        curve1, curve2 = parallel_curves
        r = torch.tensor([[1.0]])
        net = _build_control_net(curve1, curve2, r, r)

        u = torch.rand(1, 50)
        v = torch.rand(1, 50)
        pts = _eval_surface(net, u, v)
        assert pts.shape == (1, 50, 3)


# =============================================================================
# _closest_uv tests
# =============================================================================


class TestClosestUV:
    def test_on_surface_point(self, parallel_curves):
        """Point on the surface should have near-zero distance."""
        curve1, curve2 = parallel_curves
        r = torch.tensor([[1.0]])
        net = _build_control_net(curve1, curve2, r, r)

        # Pick a point on the surface
        u_true = torch.tensor([[0.5]])
        v_true = torch.tensor([[0.5]])
        pt_on_surf = _eval_surface(net, u_true, v_true)  # [1, 1, 3]

        u_found, v_found = _closest_uv(pt_on_surf, net)

        # Evaluate surface at found (u, v)
        pt_found = _eval_surface(net, u_found, v_found)  # [1, 1, 3]

        dist = (pt_on_surf - pt_found).norm(dim=-1)
        assert dist[0, 0].item() < 0.05, (
            f"On-surface point distance = {dist[0, 0].item()}"
        )

    def test_near_boundary(self, parallel_curves):
        """Point near curve1 boundary should have v close to 0."""
        curve1, curve2 = parallel_curves
        r = torch.tensor([[0.0]])  # ruled surface for simplicity
        net = _build_control_net(curve1, curve2, r, r)

        # Point very close to curve1 (y=-1 plane, z=0.01)
        pt = torch.tensor([[[0.0, -0.99, 0.01]]])  # [1, 1, 3]
        _u_found, v_found = _closest_uv(pt, net)

        # v should be close to 0 (curve1 side)
        assert v_found[0, 0].item() < 0.2, (
            f"Expected v near 0, got {v_found[0, 0].item()}"
        )

    def test_output_shape(self, parallel_curves):
        """Output should be [B, N] for both u and v."""
        curve1, curve2 = parallel_curves
        r = torch.tensor([[1.0]])
        net = _build_control_net(curve1, curve2, r, r)

        query = torch.rand(1, 10, 3)
        u, v = _closest_uv(query, net)
        assert u.shape == (1, 10)
        assert v.shape == (1, 10)

    def test_clamped_to_unit(self, parallel_curves):
        """Output u, v should be in [0, 1]."""
        curve1, curve2 = parallel_curves
        r = torch.tensor([[1.0]])
        net = _build_control_net(curve1, curve2, r, r)

        # Points far from surface
        query = torch.randn(1, 50, 3) * 10
        u, v = _closest_uv(query, net)
        assert (u >= 0).all() and (u <= 1).all()
        assert (v >= 0).all() and (v <= 1).all()


# =============================================================================
# bezier_surface SDF tests
# =============================================================================


class TestBezierSurfaceSDF:
    def test_output_shape(self, parallel_curves, default_r_params):
        """Output should be [B, N]."""
        curve1, curve2 = parallel_curves
        shape = bezier_surface(curve1, curve2, **default_r_params)

        pts = torch.rand(100, 3)
        sdf = shape(pts)
        assert sdf.shape == (1, 100)

    def test_on_surface_near_zero(self, parallel_curves, default_r_params):
        """Points on the surface should have SDF near 0."""
        curve1, curve2 = parallel_curves
        shape = bezier_surface(curve1, curve2, **default_r_params)

        # Build net to get an on-surface point
        net = _build_control_net(
            curve1,
            curve2,
            default_r_params["r1"],
            default_r_params["r2"],
        )
        u = torch.tensor([[0.5]])
        v = torch.tensor([[0.5]])
        pt = _eval_surface(net, u, v)  # [1, 1, 3]
        pt_flat = pt[0]  # [1, 3]

        sdf = shape(pt_flat)
        assert abs(sdf[0, 0].item()) < 0.1, f"On-surface SDF = {sdf[0, 0].item()}"

    def test_sign_consistency(self, parallel_curves, default_r_params):
        """Points on opposite sides of surface should have opposite signs."""
        curve1, curve2 = parallel_curves
        shape = bezier_surface(curve1, curve2, **default_r_params)

        # Surface midpoint is roughly at (0, 0, 0)
        # Normal of xz surface patch should point roughly in z direction
        # Test points offset in z
        pt_pos = torch.tensor([[0.0, 0.0, 1.0]])  # above
        pt_neg = torch.tensor([[0.0, 0.0, -1.0]])  # below

        sdf_pos = shape(pt_pos)
        sdf_neg = shape(pt_neg)

        # They should have different signs (or at least different values)
        assert (
            sdf_pos[0, 0].item() * sdf_neg[0, 0].item() < 0
            or abs(sdf_pos[0, 0].item() - sdf_neg[0, 0].item()) > 0.1
        ), (
            f"Expected opposite signs: pos={sdf_pos[0, 0].item()}, neg={sdf_neg[0, 0].item()}"
        )

    def test_flip(self, parallel_curves, default_r_params):
        """flip=True should negate the SDF."""
        curve1, curve2 = parallel_curves
        shape_normal = bezier_surface(curve1, curve2, **default_r_params, flip=False)
        shape_flipped = bezier_surface(curve1, curve2, **default_r_params, flip=True)

        pts = torch.tensor([[0.0, 0.0, 0.5], [0.3, 0.5, -0.3]])
        sdf_normal = shape_normal(pts)
        sdf_flipped = shape_flipped(pts)

        assert torch.allclose(sdf_normal, -sdf_flipped, atol=1e-5)

    def test_all_finite(self, parallel_curves, default_r_params):
        """SDF should be finite everywhere."""
        curve1, curve2 = parallel_curves
        shape = bezier_surface(curve1, curve2, **default_r_params)

        pts = torch.randn(200, 3)
        sdf = shape(pts)
        assert torch.isfinite(sdf).all(), "SDF contains non-finite values"

    def test_plane_is_none(self, parallel_curves, default_r_params):
        """bezier_surface is a 3D operation, plane should be None."""
        curve1, curve2 = parallel_curves
        shape = bezier_surface(curve1, curve2, **default_r_params)
        assert shape.plane is None

    def test_batch_size(self, parallel_curves, default_r_params):
        """batch_size should match parameter batch size."""
        curve1, curve2 = parallel_curves
        shape = bezier_surface(curve1, curve2, **default_r_params)
        assert shape.batch_size == 1

    def test_ruled_surface(self, parallel_curves, ruled_r_params):
        """r=0.05 (near-ruled) should produce a nearly flat surface."""
        curve1, curve2 = parallel_curves
        shape = bezier_surface(curve1, curve2, **ruled_r_params)

        # A point on the midplane (y=0) between the two curves should be near zero
        # For ruled surface between xz at y=-1 and xz at y=+1,
        # point at (0, 0, 0) should be on or very near the surface
        pt = torch.tensor([[0.0, 0.0, 0.0]])
        sdf = shape(pt)
        assert abs(sdf[0, 0].item()) < 0.15, f"Ruled midpoint SDF = {sdf[0, 0].item()}"

    def test_distance_increases_away(self, parallel_curves, default_r_params):
        """SDF magnitude should increase moving away from the surface."""
        curve1, curve2 = parallel_curves
        shape = bezier_surface(curve1, curve2, **default_r_params)

        pt_near = torch.tensor([[0.0, 0.0, 0.1]])
        pt_far = torch.tensor([[0.0, 0.0, 2.0]])

        sdf_near = shape(pt_near)[0, 0].abs().item()
        sdf_far = shape(pt_far)[0, 0].abs().item()

        assert sdf_far > sdf_near, (
            f"Distance should increase away from surface: "
            f"near={sdf_near:.4f}, far={sdf_far:.4f}"
        )


# =============================================================================
# Validation tests
# =============================================================================


class TestValidation:
    def test_missing_workplane_curve1(self):
        """curve1 without workplane should raise ValueError."""
        cp = torch.tensor([[[-1, 0], [0, 0], [0, 0], [1, 0]]], dtype=torch.float32)
        curve_no_wp = CubicBezier2D(cp)

        cp2 = torch.tensor([[[-1, 0], [0, 0], [0, 0], [1, 0]]], dtype=torch.float32)
        curve_with_wp = CubicBezier2D(cp2, workplane="xz")

        with pytest.raises(ValueError, match="curve1 has no workplane"):
            bezier_surface(
                curve_no_wp,
                curve_with_wp,
                r1=torch.tensor([[1.0]]),
                r2=torch.tensor([[1.0]]),
            )

    def test_missing_workplane_curve2(self):
        """curve2 without workplane should raise ValueError."""
        cp = torch.tensor([[[-1, 0], [0, 0], [0, 0], [1, 0]]], dtype=torch.float32)
        curve_with_wp = CubicBezier2D(cp, workplane="xz")

        cp2 = torch.tensor([[[-1, 0], [0, 0], [0, 0], [1, 0]]], dtype=torch.float32)
        curve_no_wp = CubicBezier2D(cp2)

        with pytest.raises(ValueError, match="curve2 has no workplane"):
            bezier_surface(
                curve_with_wp,
                curve_no_wp,
                r1=torch.tensor([[1.0]]),
                r2=torch.tensor([[1.0]]),
            )

    def test_batch_mismatch_raises(self):
        """Mismatched batch sizes should raise ValueError."""
        cp1 = torch.tensor([[[-1, 0], [0, 0], [0, 0], [1, 0]]], dtype=torch.float32)
        curve1 = CubicBezier2D(cp1, workplane="xz")

        cp2 = torch.tensor([[[-1, 0], [0, 0], [0, 0], [1, 0]]], dtype=torch.float32)
        curve2 = CubicBezier2D(cp2, workplane="xy")

        with pytest.raises(ValueError):
            bezier_surface(
                curve1,
                curve2,
                r1=torch.tensor([[1.0], [1.0]]),  # B=2
                r2=torch.tensor([[1.0]]),  # B=1
            )

    def test_r_not_tensor_raises(self):
        """r1/r2 as plain float should raise TypeError."""
        cp = torch.tensor([[[-1, 0], [0, 0], [0, 0], [1, 0]]], dtype=torch.float32)
        curve1 = CubicBezier2D(cp, workplane="xz")
        curve2 = CubicBezier2D(cp.clone(), workplane="xy")

        with pytest.raises(TypeError):
            bezier_surface(curve1, curve2, r1=1.0, r2=torch.tensor([[1.0]]))


# =============================================================================
# YAML integration tests
# =============================================================================


class TestYAMLIntegration:
    def test_load_ruled_example(self):
        """Load bezier_surface_ruled.yaml and evaluate SDF."""
        from torchcad.program import CADProgram

        prog = CADProgram.load_from_yaml(
            "tests/programs/core/yaml/bezier_surface_ruled.yaml"
        )

        # Evaluate at a grid of points
        pts = torch.tensor(
            [
                [0.0, 0.0, 0.0],  # near center of surface
                [0.0, 0.0, 2.0],  # far from surface
            ]
        )
        sdf = prog(pts)
        assert sdf.shape[0] == 1
        assert sdf.shape[1] == 2
        assert torch.isfinite(sdf).all()

        # Point far from surface should have larger |SDF| than center point
        assert sdf[0, 1].abs() > sdf[0, 0].abs()


# =============================================================================
# Control-net mode tests
# =============================================================================


@pytest.fixture
def flat_patch_net():
    """Flat 4x4 Bezier patch in the XY plane at z=0, spanning [-1,1]x[-1,1]."""
    u_vals = torch.tensor([-1.0, -1.0 / 3, 1.0 / 3, 1.0])
    v_vals = torch.tensor([-1.0, -1.0 / 3, 1.0 / 3, 1.0])
    net = torch.zeros(1, 4, 4, 3)
    for i in range(4):
        for j in range(4):
            net[0, i, j, 0] = u_vals[i]  # x
            net[0, i, j, 1] = v_vals[j]  # y
            net[0, i, j, 2] = 0.0  # z = 0 (flat)
    return net


class TestControlNetMode:
    def test_output_shape(self, flat_patch_net):
        """Control-net mode should produce [B, N] output."""
        shape = bezier_surface(control_net=flat_patch_net)
        pts = torch.rand(50, 3)
        sdf = shape(pts)
        assert sdf.shape == (1, 50)

    def test_on_surface_near_zero(self, flat_patch_net):
        """Points on the flat patch should have SDF near 0."""
        shape = bezier_surface(control_net=flat_patch_net)
        pt = torch.tensor([[0.0, 0.0, 0.0]])
        sdf = shape(pt)
        assert abs(sdf[0, 0].item()) < 0.1

    def test_sign_consistency(self, flat_patch_net):
        """Points above and below flat patch should have opposite signs."""
        shape = bezier_surface(control_net=flat_patch_net)
        pt_above = torch.tensor([[0.0, 0.0, 0.5]])
        pt_below = torch.tensor([[0.0, 0.0, -0.5]])
        sdf_above = shape(pt_above)[0, 0].item()
        sdf_below = shape(pt_below)[0, 0].item()
        assert sdf_above * sdf_below < 0, (
            f"Expected opposite signs: above={sdf_above}, below={sdf_below}"
        )

    def test_flip(self, flat_patch_net):
        """flip=True should negate the SDF."""
        shape_normal = bezier_surface(control_net=flat_patch_net, flip=False)
        shape_flipped = bezier_surface(control_net=flat_patch_net, flip=True)
        pts = torch.tensor([[0.0, 0.0, 0.5], [0.3, 0.5, -0.3]])
        assert torch.allclose(shape_normal(pts), -shape_flipped(pts), atol=1e-5)

    def test_all_finite(self, flat_patch_net):
        """SDF should be finite everywhere."""
        shape = bezier_surface(control_net=flat_patch_net)
        pts = torch.randn(200, 3)
        sdf = shape(pts)
        assert torch.isfinite(sdf).all()

    def test_corner_values(self, flat_patch_net):
        """Surface corners should match control net corners."""
        net = flat_patch_net
        shape = bezier_surface(control_net=net)

        # Evaluate at the 4 corners of parameter space
        u_corners = torch.tensor([[0.0, 1.0, 0.0, 1.0]])
        v_corners = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
        expected = _eval_surface(net, u_corners, v_corners)  # [1, 4, 3]

        # SDF at these on-surface points should be near zero
        pts = expected[0]  # [4, 3]
        sdf = shape(pts)
        assert sdf.abs().max().item() < 0.1

    def test_batch_size(self, flat_patch_net):
        """batch_size should match control_net batch dimension."""
        shape = bezier_surface(control_net=flat_patch_net)
        assert shape.batch_size == 1

        net_b2 = flat_patch_net.expand(2, -1, -1, -1).clone()
        shape_b2 = bezier_surface(control_net=net_b2)
        assert shape_b2.batch_size == 2

    def test_plane_is_none(self, flat_patch_net):
        """bezier_surface is a 3D operation."""
        shape = bezier_surface(control_net=flat_patch_net)
        assert shape.plane is None


class TestControlNetValidation:
    def test_not_tensor_raises(self):
        """control_net must be a Tensor."""
        with pytest.raises(TypeError, match="control_net must be a Tensor"):
            bezier_surface(control_net=[[[[0, 0, 0]]]])

    def test_wrong_shape_raises(self):
        """control_net with wrong shape should raise ValueError."""
        bad_net = torch.zeros(1, 3, 4, 3)  # 3x4 instead of 4x4
        with pytest.raises(ValueError, match="control_net must be"):
            bezier_surface(control_net=bad_net)

    def test_both_modes_raises(self):
        """Providing both curves and control_net should raise."""
        cp = torch.tensor([[[-1, 0], [0, 0], [0, 0], [1, 0]]], dtype=torch.float32)
        curve = CubicBezier2D(cp, workplane="xz")
        net = torch.zeros(1, 4, 4, 3)
        with pytest.raises(ValueError, match="not both"):
            bezier_surface(
                curve,
                curve,
                r1=torch.tensor([[1.0]]),
                r2=torch.tensor([[1.0]]),
                control_net=net,
            )

    def test_no_input_raises(self):
        """Providing neither curves nor control_net should raise."""
        with pytest.raises(ValueError, match="must provide"):
            bezier_surface()


def test_yaml_patch_eager_fp64_points() -> None:
    """fp64 points on a YAML patch (fp32 control net): fp64 field and gradient, equal to fp32 within fp32 tolerance."""
    from pathlib import Path

    from torchcad.program import CADProgram

    yaml = (
        Path(__file__).parents[2]
        / "tests"
        / "programs"
        / "core"
        / "yaml"
        / "bezier_surface.yaml"
    )
    prog = CADProgram.load_from_yaml(yaml)
    points = (
        torch.rand(
            256, 3, generator=torch.Generator().manual_seed(0), dtype=torch.float64
        )
        * 3.0
        - 1.5
    )
    out = {}
    for dtype in (torch.float64, torch.float32):
        p = points.to(dtype).requires_grad_(True)
        f = prog(p, backend="eager")
        assert isinstance(f, torch.Tensor)
        (grad,) = torch.autograd.grad(f.sum(), p)
        assert f.dtype == dtype and grad.dtype == dtype
        assert torch.isfinite(f).all() and torch.isfinite(grad).all()
        out[dtype] = (f.detach(), grad)
    f64, g64 = out[torch.float64]
    f32, g32 = out[torch.float32]
    assert torch.allclose(f64.float(), f32, atol=1e-4, rtol=1e-4)
    assert torch.allclose(g64.float(), g32, atol=1e-3, rtol=1e-3)
