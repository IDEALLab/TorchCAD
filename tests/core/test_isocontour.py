"""Tests for isocontour extraction: normal modes and gradient flow.

Run with: python -m pytest tests/core/test_isocontour.py -v
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pytest
import torch

from torchcad import CADProgram
from torchcad.measure.isocontour import isocontour_extract


def _make_sphere(radius: float = 1.0, batch_size: int = 1):
    """Build a sphere Shape and its CADProgram for testing."""
    config = {
        "bounds": {
            "x": [-2.0, 2.0],
            "y": [-2.0, 2.0],
            "z": [-2.0, 2.0],
            "resolution": 16,
            "batch_size": batch_size,
        },
        "shapes": {
            "sphere": {
                "type": "sphere",
                "radius": radius,
                "center": [0, 0, 0],
            },
        },
        "output": "sphere",
    }
    prog = CADProgram(config, {})
    prog._build_shapes()
    return prog._shape, prog


_COMMON = {
    "bounds_min": (-2, -2, -2),
    "bounds_max": (2, 2, 2),
    "base_res": 8,
}


# ── normal_mode validation ───────────────────────────────────────────


class TestNormalModeValidation:
    """normal_mode is required and must be 'in_plane' or '3d'."""

    def test_missing_normal_mode_raises(self):
        shape, _ = _make_sphere()
        with pytest.raises(TypeError):
            isocontour_extract(
                shape,
                axis="z",
                stations=[0.0],
                **_COMMON,
                levels=3,
            )

    def test_invalid_normal_mode_raises(self):
        shape, _ = _make_sphere()
        with pytest.raises(ValueError, match="normal_mode"):
            isocontour_extract(
                shape,
                axis="z",
                stations=[0.0],
                **_COMMON,
                levels=3,
                normal_mode="bad",
            )


# ── in_plane mode ────────────────────────────────────────────────────


class TestInPlaneMode:
    """normal_mode='in_plane' produces [K, 2] normals."""

    def test_in_plane_normals_shape(self):
        shape, _ = _make_sphere()
        results = isocontour_extract(
            shape,
            axis="z",
            stations=[0.0],
            **_COMMON,
            levels=3,
            normal_mode="in_plane",
        )
        assert results[0].normal_mode == "in_plane"
        for n in results[0].normals[0]:
            assert n.shape[1] == 2

    def test_in_plane_normals_unit_length(self):
        shape, _ = _make_sphere()
        results = isocontour_extract(
            shape,
            axis="z",
            stations=[0.0],
            **_COMMON,
            levels=4,
            normal_mode="in_plane",
        )
        for n in results[0].normals[0]:
            if n.shape[0] < 3:
                continue
            norms = n.norm(dim=1)
            assert (norms - 1.0).abs().max() < 1e-5


# ── 3d mode ──────────────────────────────────────────────────────────


class TestThreeDMode:
    """normal_mode='3d' produces [K, 3] normals via autograd."""

    def test_3d_normals_shape(self):
        shape, _ = _make_sphere()
        results = isocontour_extract(
            shape,
            axis="z",
            stations=[0.0],
            **_COMMON,
            levels=3,
            normal_mode="3d",
        )
        assert results[0].normal_mode == "3d"
        for n in results[0].normals[0]:
            assert n.shape[1] == 3

    def test_sphere_equator_normals_radial(self):
        """At z=0, sphere normals should be purely radial in xy."""
        shape, _ = _make_sphere()
        results = isocontour_extract(
            shape,
            axis="z",
            stations=[0.0],
            **_COMMON,
            levels=4,
            normal_mode="3d",
        )
        for n in results[0].normals[0]:
            # z-component should be ~0 at equator
            assert n[:, 2].abs().max() < 0.05, (
                f"z-component too large at equator: {n[:, 2].abs().max():.4f}"
            )

    def test_sphere_off_equator_normals_have_z(self):
        """At z=0.5 on unit sphere, normals should have z ~0.5."""
        shape, _ = _make_sphere()
        results = isocontour_extract(
            shape,
            axis="z",
            stations=[0.5],
            **_COMMON,
            levels=4,
            normal_mode="3d",
        )
        for n in results[0].normals[0]:
            z_mean = n[:, 2].mean().item()
            assert abs(z_mean - 0.5) < 0.1, (
                f"Expected z~0.5 at station=0.5, got {z_mean:.4f}"
            )

    def test_3d_normals_unit_length(self):
        shape, _ = _make_sphere()
        results = isocontour_extract(
            shape,
            axis="z",
            stations=[0.0, 0.5],
            **_COMMON,
            levels=4,
            normal_mode="3d",
        )
        for res in results:
            for b_normals in res.normals:
                for n in b_normals:
                    norms = n.norm(dim=1)
                    assert (norms - 1.0).abs().max() < 1e-5

    def test_3d_normals_have_grad_fn(self):
        """3D normals should have grad_fn (create_graph=True)."""
        shape, _ = _make_sphere()
        results = isocontour_extract(
            shape,
            axis="z",
            stations=[0.0],
            **_COMMON,
            levels=3,
            normal_mode="3d",
        )
        for n in results[0].normals[0]:
            assert n.grad_fn is not None, (
                "3D normals should be differentiable (have grad_fn)"
            )


# ── Gradient flow: _chain_segments ───────────────────────────────────


class TestGradientFlowChainSegments:
    """_chain_segments preserves gradients from input segments."""

    def test_chain_segments_preserves_grad(self):
        from torchcad.measure.isocontour import _chain_segments

        base = torch.tensor(
            [
                [[0.0, 0.0], [1.0, 0.0]],
                [[1.0, 0.0], [1.0, 1.0]],
                [[1.0, 1.0], [0.0, 1.0]],
                [[0.0, 1.0], [0.0, 0.0]],
            ],
            requires_grad=False,
        )
        offset = torch.tensor([0.1], requires_grad=True)
        segments = base + offset

        polylines = _chain_segments(segments)
        assert len(polylines) == 1
        poly = polylines[0]
        assert poly.grad_fn is not None

        loss = poly.sum()
        loss.backward()
        assert offset.grad is not None
        assert offset.grad.item() != 0.0


# ── CADProgram.isocontour pass-through ───────────────────────────────


class TestCADProgramIsocontour:
    """CADProgram.isocontour passes normal_mode through."""

    def test_program_isocontour_in_plane(self):
        _, prog = _make_sphere()
        results = prog.isocontour(
            plane="xy",
            stations=[0.0],
            normal_mode="in_plane",
            base_res=8,
            levels=3,
        )
        assert results[0].normal_mode == "in_plane"
        for n in results[0].normals[0]:
            assert n.shape[1] == 2

    def test_program_isocontour_3d(self):
        _, prog = _make_sphere()
        results = prog.isocontour(
            plane="xy",
            stations=[0.0],
            normal_mode="3d",
            base_res=8,
            levels=3,
        )
        assert results[0].normal_mode == "3d"
        for n in results[0].normals[0]:
            assert n.shape[1] == 3

    def test_program_isocontour_missing_normal_mode_raises(self):
        _, prog = _make_sphere()
        with pytest.raises(TypeError):
            prog.isocontour(
                plane="xy",
                stations=[0.0],
                base_res=8,
                levels=3,
            )
