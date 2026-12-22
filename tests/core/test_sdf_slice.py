"""
Tests for the interactive SDF slice plane feature.

Tests the non-interactive logic: argument validation, grid construction,
SDF callback behavior, axis mapping, and multi-body handling.

Run with: python -m pytest tests/core/test_sdf_slice.py -v
"""

import os
import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock, patch

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import importlib.util

import numpy as np
import pytest
import torch

from torchcad import CADProgram

_has_pyvista = importlib.util.find_spec("pyvista") is not None
_skip_no_pyvista = pytest.mark.skipif(not _has_pyvista, reason="pyvista not installed")

# ---------------------------------------------------------------------------
# Validation tests for visualize() arguments
# ---------------------------------------------------------------------------


class TestVisualizeValidation:
    """Test argument validation in CADProgram.visualize()."""

    def test_nothing_to_show_raises(self):
        """visualize() with no mesh and no sdf_slice raises ValueError."""
        prog = CADProgram.load_from_yaml("tests/programs/core/yaml/sphere.yaml")
        with pytest.raises(ValueError, match="requires a mesh for non-box shapes"):
            prog.visualize()

    def test_none_mesh_none_slice_raises(self):
        """Explicitly passing None for both raises ValueError."""
        prog = CADProgram.load_from_yaml("tests/programs/core/yaml/sphere.yaml")
        with pytest.raises(ValueError, match="requires a mesh for non-box shapes"):
            prog.visualize(mesh_or_meshes=None, sdf_slice=None)

    @_skip_no_pyvista
    def test_invalid_plane_string_raises(self):
        """Invalid sdf_slice plane string raises ValueError."""
        prog = CADProgram.load_from_yaml("tests/programs/core/yaml/sphere.yaml")
        with pytest.raises(ValueError, match="Invalid slice plane 'ab'"):
            prog.visualize(sdf_slice="ab")

    def test_tuple_mesh_raises_typeerror(self):
        """Passing raw (verts, faces) tuple raises TypeError."""
        prog = CADProgram.load_from_yaml("tests/programs/core/yaml/sphere.yaml")
        with pytest.raises(TypeError, match="expects MeshResult, not raw"):
            prog.visualize((torch.zeros(3, 3), torch.zeros(1, 3, dtype=torch.long)))

    def test_list_mesh_raises_typeerror(self):
        """Passing a list raises TypeError."""
        prog = CADProgram.load_from_yaml("tests/programs/core/yaml/sphere.yaml")
        with pytest.raises(TypeError, match="does not support batched meshes"):
            prog.visualize([])


# ---------------------------------------------------------------------------
# Tests for _add_sdf_slice_widget helper
# ---------------------------------------------------------------------------


@_skip_no_pyvista
class TestAddSdfSliceWidget:
    """Test the _add_sdf_slice_widget helper function logic."""

    def test_invalid_plane_raises(self):
        """_add_sdf_slice_widget rejects invalid plane strings."""
        from torchcad.render import _add_sdf_slice_widget

        plotter = MagicMock()

        def sdf_fn(pts):
            torch.zeros(pts.shape[0])

        with pytest.raises(ValueError, match="Invalid slice plane 'foo'"):
            _add_sdf_slice_widget(plotter, sdf_fn, (-1, -1, -1), (1, 1, 1), plane="foo")

    def test_xy_plane_grid_axes(self):
        """XY plane uses x(0), y(1) as grid axes and z(2) as normal."""
        from torchcad.render import _add_sdf_slice_widget

        captured_points = []

        def mock_sdf(points):
            captured_points.append(points.clone())
            return torch.zeros(points.shape[0])

        plotter = MagicMock()
        # Capture the callback from add_plane_widget
        callback = None

        def capture_callback(fn, **kwargs):
            nonlocal callback
            callback = fn

        plotter.add_plane_widget = capture_callback

        _add_sdf_slice_widget(
            plotter, mock_sdf, (-1, -1, -1), (1, 1, 1), plane="xy", slice_resolution=10
        )

        # Callback was triggered with initial center position
        assert len(captured_points) == 1
        pts = captured_points[0]
        assert pts.shape == (100, 3)  # 10x10 grid
        # z values should all be 0 (center of [-1, 1])
        assert torch.allclose(pts[:, 2], torch.tensor(0.0), atol=1e-6)
        # x and y should span [-1, 1]
        assert pts[:, 0].min() == pytest.approx(-1.0, abs=1e-5)
        assert pts[:, 0].max() == pytest.approx(1.0, abs=1e-5)
        assert pts[:, 1].min() == pytest.approx(-1.0, abs=1e-5)
        assert pts[:, 1].max() == pytest.approx(1.0, abs=1e-5)

    def test_xz_plane_grid_axes(self):
        """XZ plane uses x(0), z(2) as grid axes and y(1) as normal."""
        from torchcad.render import _add_sdf_slice_widget

        captured_points = []

        def mock_sdf(points):
            captured_points.append(points.clone())
            return torch.zeros(points.shape[0])

        plotter = MagicMock()
        callback = None

        def capture_callback(fn, **kwargs):
            nonlocal callback
            callback = fn

        plotter.add_plane_widget = capture_callback

        _add_sdf_slice_widget(
            plotter, mock_sdf, (-2, -3, -4), (2, 3, 4), plane="xz", slice_resolution=8
        )

        pts = captured_points[0]
        assert pts.shape == (64, 3)  # 8x8 grid
        # y values should all be 0 (center of [-3, 3])
        assert torch.allclose(pts[:, 1], torch.tensor(0.0), atol=1e-6)
        # x should span [-2, 2], z should span [-4, 4]
        assert pts[:, 0].min() == pytest.approx(-2.0, abs=1e-5)
        assert pts[:, 0].max() == pytest.approx(2.0, abs=1e-5)
        assert pts[:, 2].min() == pytest.approx(-4.0, abs=1e-5)
        assert pts[:, 2].max() == pytest.approx(4.0, abs=1e-5)

    def test_yz_plane_grid_axes(self):
        """YZ plane uses y(1), z(2) as grid axes and x(0) as normal."""
        from torchcad.render import _add_sdf_slice_widget

        captured_points = []

        def mock_sdf(points):
            captured_points.append(points.clone())
            return torch.zeros(points.shape[0])

        plotter = MagicMock()
        callback = None

        def capture_callback(fn, **kwargs):
            nonlocal callback
            callback = fn

        plotter.add_plane_widget = capture_callback

        _add_sdf_slice_widget(
            plotter, mock_sdf, (-1, -2, -3), (1, 2, 3), plane="yz", slice_resolution=5
        )

        pts = captured_points[0]
        assert pts.shape == (25, 3)  # 5x5 grid
        # x values should all be 0 (center of [-1, 1])
        assert torch.allclose(pts[:, 0], torch.tensor(0.0), atol=1e-6)

    def test_batched_sdf_uses_batch_idx(self):
        """When SDF returns [B, N], the correct batch_idx is selected."""
        from torchcad.render import _add_sdf_slice_widget

        def batched_sdf(points):
            n = points.shape[0]
            # Return [3, N] — batch of 3, each row different
            return torch.stack(
                [
                    torch.ones(n) * 0.0,
                    torch.ones(n) * 1.0,
                    torch.ones(n) * 2.0,
                ]
            )

        plotter = MagicMock()
        captured_scalars = []

        def mock_add_mesh(grid_or_contour, **kwargs):
            if kwargs.get("name") == "sdf_slice":
                captured_scalars.append(grid_or_contour.point_data["sdf"].copy())

        plotter.add_mesh = mock_add_mesh

        callback = None

        def capture_callback(fn, **kwargs):
            nonlocal callback
            callback = fn

        plotter.add_plane_widget = capture_callback

        # Use batch_idx=2 to select the third batch
        _add_sdf_slice_widget(
            plotter,
            batched_sdf,
            (-1, -1, -1),
            (1, 1, 1),
            plane="xy",
            slice_resolution=4,
            batch_idx=2,
        )

        # All values should be 2.0 (from batch index 2)
        assert len(captured_scalars) == 1
        np.testing.assert_allclose(captured_scalars[0], 2.0, atol=1e-6)

    def test_callback_clamps_offset(self):
        """Callback clamps the plane offset to bounding box limits."""
        from torchcad.render import _add_sdf_slice_widget

        captured_points = []

        def mock_sdf(points):
            captured_points.append(points.clone())
            return torch.zeros(points.shape[0])

        plotter = MagicMock()
        callback = None

        def capture_callback(fn, **kwargs):
            nonlocal callback
            callback = fn

        plotter.add_plane_widget = capture_callback

        _add_sdf_slice_widget(
            plotter, mock_sdf, (-1, -1, -1), (1, 1, 1), plane="xy", slice_resolution=4
        )

        # Clear initial call
        captured_points.clear()

        # Call callback with z offset way beyond bounds
        callback((0, 0, 1), (0, 0, 99.0))
        pts = captured_points[0]
        # z should be clamped to 1.0 (xyz_max[2])
        assert torch.allclose(pts[:, 2], torch.tensor(1.0), atol=1e-6)

        captured_points.clear()
        callback((0, 0, 1), (0, 0, -99.0))
        pts = captured_points[0]
        # z should be clamped to -1.0 (xyz_min[2])
        assert torch.allclose(pts[:, 2], torch.tensor(-1.0), atol=1e-6)

    def test_plane_widget_called_with_correct_normal(self):
        """add_plane_widget is called with the correct fixed normal vector."""
        from torchcad.render import _add_sdf_slice_widget

        def sdf_fn(pts):
            return torch.zeros(pts.shape[0])

        for plane, expected_normal in [
            ("xy", (0, 0, 1)),
            ("xz", (0, 1, 0)),
            ("yz", (1, 0, 0)),
        ]:
            plotter = MagicMock()
            widget_kwargs = {}

            plotter.add_plane_widget = capture_callback(widget_kwargs)

            _add_sdf_slice_widget(
                plotter,
                sdf_fn,
                (-1, -1, -1),
                (1, 1, 1),
                plane=plane,
                slice_resolution=4,
            )

            assert widget_kwargs["normal"] == expected_normal, (
                f"plane={plane}: expected normal {expected_normal}, got {widget_kwargs['normal']}"
            )
            assert widget_kwargs["normal_rotation"] is False


def capture_callback(widget_kwargs: dict[str, Any]) -> Any:
    def cb(fn, **kwargs):
        widget_kwargs.update(kwargs)

    return cb


# ---------------------------------------------------------------------------
# Integration tests with CADProgram
# ---------------------------------------------------------------------------


class TestSdfSliceIntegration:
    """Test sdf_slice integration through CADProgram.visualize()."""

    def test_slice_resolution_is_5x_yaml_resolution(self):
        """Slice resolution should be 5 * self.resolution from YAML bounds."""
        prog = CADProgram.load_from_yaml("tests/programs/core/yaml/sphere.yaml")

        with (
            patch("torchcad.render.pyvista._add_sdf_slice_widget") as mock_widget,
            patch("torchcad.render.pyvista._create_plotter") as mock_plotter_cls,
        ):
            mock_plotter = MagicMock()
            mock_plotter_cls.return_value = mock_plotter

            prog.visualize(sdf_slice="xy", origin=False, show_bounds=False)

            # Check slice_resolution passed to _add_sdf_slice_widget
            assert mock_widget.called
            kwargs = mock_widget.call_args
            assert kwargs[1]["slice_resolution"] == 5 * prog.resolution

    def test_multi_body_uses_first_shape_with_warning(self, capsys):
        """Multi-body programs use first output body and print warning."""
        # Find a multi-body YAML or create the scenario via mocking
        prog = CADProgram.load_from_yaml("tests/programs/core/yaml/sphere.yaml")

        # Simulate multi-body by patching _shapes
        prog._build_shapes()
        # Convert to multi-body scenario
        prog._shapes = {
            "body_a": prog._shape,
            "body_b": prog._shape,
        }
        prog._shape = None

        with (
            patch("torchcad.render.pyvista._add_sdf_slice_widget"),
            patch("torchcad.render.pyvista._create_plotter") as mock_plotter_cls,
        ):
            mock_plotter = MagicMock()
            mock_plotter_cls.return_value = mock_plotter

            prog.visualize(sdf_slice="xy", origin=False, show_bounds=False)

            captured = capsys.readouterr()
            assert "Multi-body output" in captured.out
            assert "body_a" in captured.out

    def test_single_body_no_warning(self, capsys):
        """Single-body programs should not print multi-body warning."""
        prog = CADProgram.load_from_yaml("tests/programs/core/yaml/sphere.yaml")

        with (
            patch("torchcad.render.pyvista._add_sdf_slice_widget"),
            patch("torchcad.render.pyvista._create_plotter") as mock_plotter_cls,
        ):
            mock_plotter = MagicMock()
            mock_plotter_cls.return_value = mock_plotter

            prog.visualize(sdf_slice="xy", origin=False, show_bounds=False)

            captured = capsys.readouterr()
            assert "Multi-body" not in captured.out

    def test_batch_idx_passed_through(self):
        """batch_idx parameter is forwarded to _add_sdf_slice_widget."""
        prog = CADProgram.load_from_yaml("tests/programs/core/yaml/sphere.yaml")

        with (
            patch("torchcad.render.pyvista._add_sdf_slice_widget") as mock_widget,
            patch("torchcad.render.pyvista._create_plotter") as mock_plotter_cls,
        ):
            mock_plotter = MagicMock()
            mock_plotter_cls.return_value = mock_plotter

            prog.visualize(sdf_slice="xz", batch_idx=5, origin=False, show_bounds=False)

            kwargs = mock_widget.call_args
            assert kwargs[1]["batch_idx"] == 5
            assert kwargs[1]["plane"] == "xz"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
