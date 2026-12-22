"""
Tests for rasterize_2d — differentiable 2D occupancy from SDF.

Tests grid construction, occupancy values, plane mapping, batching,
gradient flow, and multi-body handling.

Run with: python -m pytest tests/core/test_rasterize_2d.py -v
"""

import os
import sys
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pytest
import torch

from torchcad import CADProgram, RasterResult
from torchcad.measure.rasterize import rasterize_2d

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _load_sphere():
    return CADProgram.load_from_yaml("tests/programs/core/yaml/sphere.yaml")


def _load_multi_body():
    return CADProgram.load_from_yaml("tests/programs/core/yaml/multi_body_three.yaml")


# ---------------------------------------------------------------------------
# Basic shape / dtype tests
# ---------------------------------------------------------------------------


class TestRasterize2dBasic:
    """Core output shape, dtype, and result type."""

    def test_output_shape(self):
        prog = _load_sphere()
        result = prog.rasterize_2d(plane="xy", offset=0.0, resolution=(64, 48))
        assert isinstance(result, RasterResult)
        assert result.occupancy.shape == (1, 64, 48)
        assert result.sdf.shape == (1, 64, 48)

    def test_dtype_float32(self):
        prog = _load_sphere()
        result = prog.rasterize_2d(resolution=(32, 32))
        assert result.occupancy.dtype == torch.float32
        assert result.sdf.dtype == torch.float32

    def test_metadata(self):
        prog = _load_sphere()
        result = prog.rasterize_2d(plane="xz", offset=0.5, resolution=(16, 16))
        assert result.plane == "xz"
        assert result.offset == 0.5
        assert result.extents is not None


# ---------------------------------------------------------------------------
# Occupancy value tests
# ---------------------------------------------------------------------------


class TestOccupancyValues:
    """Verify occupancy is ~1 inside, ~0 outside."""

    def test_center_of_sphere_is_occupied(self):
        """Slice through center of unit sphere — center pixel should be ~1."""
        prog = _load_sphere()
        result = prog.rasterize_2d(
            plane="xy", offset=0.0, resolution=(64, 64), epsilon=0.01
        )
        # Center pixel
        center_val = result.occupancy[0, 32, 32].item()
        assert center_val > 0.99, f"Center occupancy {center_val} should be ~1.0"

    def test_corner_is_empty(self):
        """Corner of grid (far from sphere) should be ~0."""
        prog = _load_sphere()
        result = prog.rasterize_2d(
            plane="xy", offset=0.0, resolution=(64, 64), epsilon=0.01
        )
        corner_val = result.occupancy[0, 0, 0].item()
        assert corner_val < 0.01, f"Corner occupancy {corner_val} should be ~0.0"

    def test_slice_outside_sphere_is_empty(self):
        """Slice at z=1.5 (outside unit sphere) should be all ~0."""
        prog = _load_sphere()
        result = prog.rasterize_2d(
            plane="xy", offset=1.5, resolution=(32, 32), epsilon=0.01
        )
        assert result.occupancy.max().item() < 0.01

    def test_occupancy_bounded_0_1(self):
        """Occupancy should always be in [0, 1]."""
        prog = _load_sphere()
        result = prog.rasterize_2d(resolution=(32, 32))
        assert result.occupancy.min().item() >= 0.0
        assert result.occupancy.max().item() <= 1.0

    def test_raw_sdf_negative_inside(self):
        """Raw SDF should be negative inside the sphere."""
        prog = _load_sphere()
        result = prog.rasterize_2d(plane="xy", offset=0.0, resolution=(64, 64))
        center_sdf = result.sdf[0, 32, 32].item()
        assert center_sdf < 0, f"Center SDF {center_sdf} should be negative (inside)"


# ---------------------------------------------------------------------------
# Plane support
# ---------------------------------------------------------------------------


class TestPlaneSupport:
    """Verify all three axis-aligned planes work."""

    def test_xy_plane(self):
        prog = _load_sphere()
        result = prog.rasterize_2d(plane="xy", offset=0.0, resolution=(16, 16))
        assert result.occupancy.shape == (1, 16, 16)
        assert result.occupancy[0, 8, 8].item() > 0.9

    def test_xz_plane(self):
        prog = _load_sphere()
        result = prog.rasterize_2d(plane="xz", offset=0.0, resolution=(16, 16))
        assert result.occupancy.shape == (1, 16, 16)
        assert result.occupancy[0, 8, 8].item() > 0.9

    def test_yz_plane(self):
        prog = _load_sphere()
        result = prog.rasterize_2d(plane="yz", offset=0.0, resolution=(16, 16))
        assert result.occupancy.shape == (1, 16, 16)
        assert result.occupancy[0, 8, 8].item() > 0.9

    def test_invalid_plane_raises(self):
        prog = _load_sphere()
        with pytest.raises(ValueError, match="plane must be"):
            prog.rasterize_2d(plane="ab")


# ---------------------------------------------------------------------------
# Custom extents
# ---------------------------------------------------------------------------


class TestCustomExtents:
    """Verify user-specified extents work correctly."""

    def test_custom_extents_stored(self):
        prog = _load_sphere()
        ext = ((-1.0, 1.0), (-0.5, 0.5))
        result = prog.rasterize_2d(
            plane="xy", offset=0.0, resolution=(32, 32), extents=ext
        )
        assert result.extents == ext

    def test_tight_extents_all_occupied(self):
        """Small extents fully inside the sphere → all ~1."""
        prog = _load_sphere()
        result = prog.rasterize_2d(
            plane="xy",
            offset=0.0,
            resolution=(8, 8),
            extents=((-0.3, 0.3), (-0.3, 0.3)),
            epsilon=0.01,
        )
        assert result.occupancy.min().item() > 0.9


# ---------------------------------------------------------------------------
# Batched evaluation
# ---------------------------------------------------------------------------


class TestBatched:
    """Verify batched parameters produce [B, H, W] output."""

    def test_batched_radius(self):
        prog = _load_sphere()
        prog_b = prog.with_params(radius=torch.tensor([[0.5], [1.0], [1.5]]))
        result = prog_b.rasterize_2d(plane="xy", offset=0.0, resolution=(32, 32))
        assert result.occupancy.shape == (3, 32, 32)

    def test_batched_occupancy_varies(self):
        """Larger radius → more occupied pixels."""
        prog = _load_sphere()
        prog_b = prog.with_params(radius=torch.tensor([[0.3], [1.5]]))
        result = prog_b.rasterize_2d(
            plane="xy", offset=0.0, resolution=(32, 32), epsilon=0.01
        )
        occ_small = (result.occupancy[0] > 0.5).sum().item()
        occ_large = (result.occupancy[1] > 0.5).sum().item()
        assert occ_large > occ_small


# ---------------------------------------------------------------------------
# Gradient verification
# ---------------------------------------------------------------------------


class TestGradient:
    """Verify gradients flow through rasterize_2d back to shape params."""

    def test_gradient_flows_to_radius(self):
        """Sum of occupancy should have nonzero gradient w.r.t. radius."""
        prog = _load_sphere()
        radius = torch.tensor([[1.0]], requires_grad=True)
        prog_g = prog.with_params(radius=radius)
        result = prog_g.rasterize_2d(
            plane="xy", offset=0.0, resolution=(32, 32), epsilon=0.05
        )
        loss = result.occupancy.sum()
        loss.backward()
        assert radius.grad is not None
        assert torch.isfinite(radius.grad).all()
        assert radius.grad.abs().item() > 0, "Gradient should be nonzero"

    def test_gradient_flows_to_center(self):
        """Gradient should flow to center position parameters."""
        prog = _load_sphere()
        cx = torch.tensor([[0.0]], requires_grad=True)
        prog_g = prog.with_params(center_x=cx)
        result = prog_g.rasterize_2d(
            plane="xy", offset=0.0, resolution=(32, 32), epsilon=0.05
        )
        # Asymmetric loss to get nonzero center gradient
        H, W = 32, 32
        weight = torch.linspace(0, 1, W).unsqueeze(0).expand(H, W)
        loss = (result.occupancy[0] * weight).sum()
        loss.backward()
        assert cx.grad is not None
        assert torch.isfinite(cx.grad).all()
        assert cx.grad.abs().item() > 0


# ---------------------------------------------------------------------------
# Multi-body handling
# ---------------------------------------------------------------------------


class TestMultiBody:
    """Verify multi-body programs require name, single-body does not."""

    def test_multi_body_requires_name(self):
        prog = _load_multi_body()
        with pytest.raises(ValueError, match="Multi-body output requires 'name'"):
            prog.rasterize_2d()

    def test_multi_body_with_name(self):
        prog = _load_multi_body()
        result = prog.rasterize_2d(
            plane="xy", offset=0.0, resolution=(32, 32), name="sphere_body"
        )
        assert result.occupancy.shape == (1, 32, 32)
        # Sphere at x=-1.5 — should have some occupancy
        assert result.occupancy.max().item() > 0.5

    def test_single_body_no_name_needed(self):
        prog = _load_sphere()
        result = prog.rasterize_2d(resolution=(16, 16))
        assert result.occupancy.shape == (1, 16, 16)


# ---------------------------------------------------------------------------
# Free function (direct Shape usage)
# ---------------------------------------------------------------------------


class TestFreeFunction:
    """Test rasterize_2d() as a standalone function with a Shape."""

    def test_free_function_requires_extents(self):
        prog = _load_sphere()
        prog._build_shapes()
        with pytest.raises(ValueError, match="extents is required"):
            rasterize_2d(prog._shape)

    def test_free_function_with_extents(self):
        prog = _load_sphere()
        prog._build_shapes()
        result = rasterize_2d(
            prog._shape,
            plane="xy",
            offset=0.0,
            resolution=(16, 16),
            extents=((-2.0, 2.0), (-2.0, 2.0)),
        )
        assert result.occupancy.shape == (1, 16, 16)


# ---------------------------------------------------------------------------
# Epsilon sensitivity
# ---------------------------------------------------------------------------


class TestEpsilon:
    """Verify epsilon controls boundary sharpness."""

    def test_smaller_epsilon_sharper(self):
        """Smaller epsilon → occupancy closer to binary."""
        prog = _load_sphere()
        r_sharp = prog.rasterize_2d(resolution=(64, 64), epsilon=0.001)
        r_soft = prog.rasterize_2d(resolution=(64, 64), epsilon=0.5)

        # Sharp version should have fewer pixels in the 0.1-0.9 range
        mid_sharp = ((r_sharp.occupancy > 0.1) & (r_sharp.occupancy < 0.9)).sum().item()
        mid_soft = ((r_soft.occupancy > 0.1) & (r_soft.occupancy < 0.9)).sum().item()
        assert mid_sharp < mid_soft
