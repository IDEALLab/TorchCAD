"""
Tests for FieldSlice — pre-computed 2D scalar field overlay.

Run with: python -m pytest tests/core/test_field_slice.py -v
"""

import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import importlib.util

import pytest
import torch

from torchcad import FieldSlice

_has_pyvista = importlib.util.find_spec("pyvista") is not None
_skip_no_pyvista = pytest.mark.skipif(not _has_pyvista, reason="pyvista not installed")


class TestFieldSliceDataclass:
    """Basic dataclass construction and defaults."""

    def test_minimal_construction(self):
        fs = FieldSlice(
            values=torch.randn(64, 64),
            extents=((-1.0, 1.0), (-1.0, 1.0)),
            plane="xy",
        )
        assert fs.values.shape == (64, 64)
        assert fs.plane == "xy"
        assert fs.offset == 0.0
        assert fs.name == "field"
        assert fs.cmap == "viridis"
        assert fs.clim is None
        assert fs.opacity == 0.9

    def test_full_construction(self):
        fs = FieldSlice(
            values=torch.randn(2, 32, 32),
            extents=((0.0, 100.0), (0.0, 100.0)),
            plane="xz",
            offset=5.0,
            name="wind speed [m/s]",
            cmap="coolwarm",
            clim=(0.0, 15.0),
            opacity=0.7,
        )
        assert fs.values.shape == (2, 32, 32)
        assert fs.plane == "xz"
        assert fs.offset == 5.0
        assert fs.name == "wind speed [m/s]"
        assert fs.clim == (0.0, 15.0)

    def test_unbatched_values(self):
        fs = FieldSlice(
            values=torch.randn(128, 128),
            extents=((-2.0, 2.0), (-2.0, 2.0)),
            plane="yz",
        )
        assert fs.values.dim() == 2

    def test_batched_values(self):
        fs = FieldSlice(
            values=torch.randn(4, 64, 64),
            extents=((-1.0, 1.0), (-1.0, 1.0)),
            plane="xy",
        )
        assert fs.values.dim() == 3
        assert fs.values.shape[0] == 4


@_skip_no_pyvista
class TestAddFieldSlice:
    """Test _add_field_slice renders correctly (mocked PyVista)."""

    def test_renders_xy_plane(self):
        from torchcad.render.pyvista import _add_field_slice

        plotter = MagicMock()
        fs = FieldSlice(
            values=torch.randn(32, 32),
            extents=((-1.0, 1.0), (-1.0, 1.0)),
            plane="xy",
            offset=0.5,
            name="test_field",
            cmap="viridis",
        )
        _add_field_slice(plotter, fs)
        plotter.add_mesh.assert_called_once()
        call_kwargs = plotter.add_mesh.call_args[1]
        assert call_kwargs["scalars"] == "test_field"
        assert call_kwargs["cmap"] == "viridis"
        assert call_kwargs["show_scalar_bar"] is True

    def test_renders_xz_plane(self):
        from torchcad.render.pyvista import _add_field_slice

        plotter = MagicMock()
        fs = FieldSlice(
            values=torch.randn(16, 16),
            extents=((0.0, 10.0), (0.0, 10.0)),
            plane="xz",
            name="pressure",
        )
        _add_field_slice(plotter, fs)
        plotter.add_mesh.assert_called_once()

    def test_batched_selects_correct_batch(self):
        from torchcad.render.pyvista import _add_field_slice

        plotter = MagicMock()
        vals = torch.zeros(3, 16, 16)
        vals[1] = 1.0  # only batch 1 has nonzero values
        fs = FieldSlice(
            values=vals,
            extents=((-1.0, 1.0), (-1.0, 1.0)),
            plane="xy",
        )
        _add_field_slice(plotter, fs, batch_idx=1)
        plotter.add_mesh.assert_called_once()
        # The grid point data should have the values from batch 1
        grid = plotter.add_mesh.call_args[0][0]
        assert grid.point_data[fs.name].max() == 1.0

    def test_custom_clim(self):
        from torchcad.render.pyvista import _add_field_slice

        plotter = MagicMock()
        fs = FieldSlice(
            values=torch.randn(16, 16),
            extents=((-1.0, 1.0), (-1.0, 1.0)),
            plane="xy",
            clim=(-5.0, 5.0),
        )
        _add_field_slice(plotter, fs)
        call_kwargs = plotter.add_mesh.call_args[1]
        assert call_kwargs["clim"] == [-5.0, 5.0]

    def test_invalid_plane_raises(self):
        from torchcad.render.pyvista import _add_field_slice

        plotter = MagicMock()
        fs = FieldSlice(
            values=torch.randn(16, 16),
            extents=((-1.0, 1.0), (-1.0, 1.0)),
            plane="ab",
        )
        with pytest.raises(ValueError, match="Invalid field slice plane"):
            _add_field_slice(plotter, fs)


@_skip_no_pyvista
class TestVisualizeIntegration:
    """Test that visualize() accepts field_slices parameter."""

    def _load_sphere(self):
        from torchcad import CADProgram

        return CADProgram.load_from_yaml("tests/programs/core/yaml/sphere.yaml")

    @patch("torchcad.render.pyvista._create_plotter")
    def test_single_field_slice(self, mock_create):
        mock_plotter = MagicMock()
        mock_create.return_value = mock_plotter

        prog = self._load_sphere()
        fs = FieldSlice(
            values=torch.randn(32, 32),
            extents=((-2.0, 2.0), (-2.0, 2.0)),
            plane="xy",
            name="test",
        )
        prog.visualize(field_slices=fs)
        # Should have called add_mesh for the field slice
        assert mock_plotter.add_mesh.called

    @patch("torchcad.render.pyvista._create_plotter")
    def test_list_of_field_slices(self, mock_create):
        mock_plotter = MagicMock()
        mock_create.return_value = mock_plotter

        prog = self._load_sphere()
        fs1 = FieldSlice(
            values=torch.randn(16, 16),
            extents=((-2.0, 2.0), (-2.0, 2.0)),
            plane="xy",
            name="field_a",
        )
        fs2 = FieldSlice(
            values=torch.randn(16, 16),
            extents=((-2.0, 2.0), (-2.0, 2.0)),
            plane="xz",
            name="field_b",
        )
        prog.visualize(field_slices=[fs1, fs2])
        # Two field slices should produce two add_mesh calls
        assert mock_plotter.add_mesh.call_count >= 2


@_skip_no_pyvista
class TestFieldSliceBoundsValidation:
    """FieldSlice extents must be within program bounds."""

    def _load_sphere(self):
        from torchcad import CADProgram

        # sphere.yaml has bounds x=[-2, 2], y=[-2, 2], z=[-2, 2]
        return CADProgram.load_from_yaml("tests/programs/core/yaml/sphere.yaml")

    @patch("torchcad.render.pyvista._create_plotter")
    def test_extents_within_bounds_ok(self, mock_create):
        mock_create.return_value = MagicMock()
        prog = self._load_sphere()
        fs = FieldSlice(
            values=torch.randn(16, 16),
            extents=((-1.0, 1.0), (-1.0, 1.0)),
            plane="xy",
            offset=0.0,
        )
        prog.visualize(field_slices=fs)  # should not raise

    @patch("torchcad.render.pyvista._create_plotter")
    def test_extents_exactly_at_bounds_ok(self, mock_create):
        mock_create.return_value = MagicMock()
        prog = self._load_sphere()
        fs = FieldSlice(
            values=torch.randn(16, 16),
            extents=((-2.0, 2.0), (-2.0, 2.0)),
            plane="xy",
            offset=-2.0,
        )
        prog.visualize(field_slices=fs)  # should not raise

    def test_u_extent_exceeds_bounds(self):
        prog = self._load_sphere()
        fs = FieldSlice(
            values=torch.randn(16, 16),
            extents=((-3.0, 2.0), (-2.0, 2.0)),  # x_min = -3 < -2
            plane="xy",
        )
        with pytest.raises(ValueError, match="extents exceed program bounds"):
            prog.visualize(field_slices=fs)

    def test_v_extent_exceeds_bounds(self):
        prog = self._load_sphere()
        fs = FieldSlice(
            values=torch.randn(16, 16),
            extents=((-2.0, 2.0), (-2.0, 5.0)),  # y_max = 5 > 2
            plane="xy",
        )
        with pytest.raises(ValueError, match="extents exceed program bounds"):
            prog.visualize(field_slices=fs)

    def test_offset_exceeds_bounds(self):
        prog = self._load_sphere()
        fs = FieldSlice(
            values=torch.randn(16, 16),
            extents=((-2.0, 2.0), (-2.0, 2.0)),
            plane="xy",
            offset=3.0,  # z = 3 > 2
        )
        with pytest.raises(ValueError, match="extents exceed program bounds"):
            prog.visualize(field_slices=fs)

    def test_xz_plane_checks_correct_axes(self):
        prog = self._load_sphere()
        # xz plane: u=x, v=z, normal=y. Offset on y axis.
        fs = FieldSlice(
            values=torch.randn(16, 16),
            extents=((-2.0, 2.0), (-2.0, 2.0)),  # x and z within bounds
            plane="xz",
            offset=5.0,  # y = 5 > 2
        )
        with pytest.raises(ValueError, match="extents exceed program bounds"):
            prog.visualize(field_slices=fs)

    def test_error_message_names_violated_axes(self):
        prog = self._load_sphere()
        fs = FieldSlice(
            values=torch.randn(16, 16),
            extents=((-10.0, 10.0), (-10.0, 10.0)),
            plane="xy",
            offset=0.0,
            name="wind",
        )
        with pytest.raises(ValueError, match=r"x:.*field.*bounds") as exc_info:
            prog.visualize(field_slices=fs)
        assert "y:" in str(exc_info.value)
        assert "'wind'" in str(exc_info.value)
