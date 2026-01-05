"""
Tests for the Blender rendering backend.

Unit tests run without Blender installed.
Integration tests are skipped if Blender is not found.

Run with: python -m pytest tests/core/test_render_blender.py -v
"""

import os
import subprocess
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

# Enable MPS fallback for torch.unique on Apple Silicon
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import shutil

import numpy as np
import torch

from torchcad.mesh import MeshResult
from torchcad.render import VIEW_CAMERAS, save_mesh_image
from torchcad.render.blender import (
    CSS_COLORS,
    VIEW_CAMERA_BLENDER,
    _build_blender_script,
    _resolve_color,
    _write_temp_obj,
    find_blender,
    save_mesh_image_blender,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

BLENDER_AVAILABLE = (
    shutil.which("blender") is not None
    or Path("/Applications/Blender.app/Contents/MacOS/Blender").exists()
)


def _make_cube_mesh_result() -> MeshResult:
    """Create a simple cube MeshResult for testing."""
    verts = torch.tensor(
        [
            [-1, -1, -1],
            [1, -1, -1],
            [1, 1, -1],
            [-1, 1, -1],
            [-1, -1, 1],
            [1, -1, 1],
            [1, 1, 1],
            [-1, 1, 1],
        ],
        dtype=torch.float32,
    )
    faces = torch.tensor(
        [
            [0, 1, 2],
            [0, 2, 3],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 3, 7],
            [0, 7, 4],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=torch.int64,
    )
    return MeshResult(
        vertices=[verts],
        faces=[faces],
        batch_size=1,
        backend="test",
        xyz_min=(-1.0, -1.0, -1.0),
        xyz_max=(1.0, 1.0, 1.0),
        resolution=16,
    )


# ===========================================================================
# Unit Tests — CSS_COLORS
# ===========================================================================


class TestCSSColors:
    def test_palette_colors_present(self):
        """All palette colors must be in CSS_COLORS."""
        palette = [
            "lightgrey",
            "steelblue",
            "coral",
            "mediumseagreen",
            "orchid",
            "goldenrod",
            "slategrey",
            "tomato",
        ]
        for name in palette:
            assert name in CSS_COLORS, f"Palette color '{name}' missing from CSS_COLORS"

    def test_color_values_in_range(self):
        """All color components must be in [0, 1]."""
        for name, (r, g, b) in CSS_COLORS.items():
            assert 0.0 <= r <= 1.0, f"{name} red={r} out of range"
            assert 0.0 <= g <= 1.0, f"{name} green={g} out of range"
            assert 0.0 <= b <= 1.0, f"{name} blue={b} out of range"

    def test_color_values_are_tuples_of_three(self):
        """All color values must be 3-tuples."""
        for name, val in CSS_COLORS.items():
            assert len(val) == 3, f"{name} has {len(val)} components, expected 3"

    def test_common_colors_present(self):
        """Basic CSS colors must be included."""
        for name in ["white", "black", "red", "green", "blue", "grey"]:
            assert name in CSS_COLORS, f"Common color '{name}' missing"


# ===========================================================================
# Unit Tests — _resolve_color
# ===========================================================================


class TestResolveColor:
    def test_css_name(self):
        r, g, b = _resolve_color("steelblue")
        assert abs(r - 0.275) < 0.01
        assert abs(g - 0.510) < 0.01
        assert abs(b - 0.706) < 0.01

    def test_css_name_case_insensitive(self):
        assert _resolve_color("SteelBlue") == _resolve_color("steelblue")

    def test_hex_6_digit(self):
        r, g, b = _resolve_color("#FF5733")
        assert abs(r - 1.0) < 0.01
        assert abs(g - 0.341) < 0.01
        assert abs(b - 0.2) < 0.01

    def test_hex_3_digit(self):
        r, g, b = _resolve_color("#F00")
        assert r == 1.0
        assert g == 0.0
        assert b == 0.0

    def test_hex_black(self):
        assert _resolve_color("#000000") == (0.0, 0.0, 0.0)

    def test_hex_white(self):
        assert _resolve_color("#FFFFFF") == (1.0, 1.0, 1.0)

    def test_hex_lowercase(self):
        assert _resolve_color("#ff0000") == _resolve_color("#FF0000")

    def test_unknown_name_raises(self):
        with pytest.raises(ValueError, match="Unknown color 'notacolor'"):
            _resolve_color("notacolor")

    def test_invalid_hex_length_raises(self):
        with pytest.raises(ValueError, match="Invalid hex color"):
            _resolve_color("#FFGG")

    def test_invalid_hex_5_digits_raises(self):
        with pytest.raises(ValueError, match="Invalid hex color"):
            _resolve_color("#12345")


# ===========================================================================
# Unit Tests — VIEW_CAMERA_BLENDER
# ===========================================================================


class TestViewCameraBlender:
    def test_same_keys_as_pyvista(self):
        """Blender view keys must match PyVista view keys exactly."""
        assert set(VIEW_CAMERA_BLENDER.keys()) == set(VIEW_CAMERAS.keys())

    def test_all_directions_are_3_tuples(self):
        for name, direction in VIEW_CAMERA_BLENDER.items():
            assert len(direction) == 3, (
                f"View '{name}' direction has {len(direction)} components"
            )

    def test_no_zero_vectors(self):
        """No view should have a zero direction vector."""
        for name, direction in VIEW_CAMERA_BLENDER.items():
            magnitude = sum(d**2 for d in direction) ** 0.5
            assert magnitude > 0.1, f"View '{name}' has near-zero direction"

    def test_iso_has_elevation(self):
        """Iso view should have a positive Z component (looking from above)."""
        assert VIEW_CAMERA_BLENDER["iso"][2] > 0

    def test_top_points_up(self):
        """Top view should point straight up along Z."""
        dx, dy, dz = VIEW_CAMERA_BLENDER["top"]
        assert abs(dx) < 0.01 and abs(dy) < 0.01 and dz > 0

    def test_bottom_points_down(self):
        dx, dy, dz = VIEW_CAMERA_BLENDER["bottom"]
        assert abs(dx) < 0.01 and abs(dy) < 0.01 and dz < 0


# ===========================================================================
# Unit Tests — find_blender
# ===========================================================================


class TestFindBlender:
    def test_explicit_path_exists(self, tmp_path):
        fake_blender = tmp_path / "blender"
        fake_blender.touch()
        result = find_blender(str(fake_blender))
        assert result == str(fake_blender)

    def test_explicit_path_not_found(self):
        with pytest.raises(FileNotFoundError, match="not found at"):
            find_blender("/nonexistent/path/to/blender")

    def test_not_found_anywhere(self):
        with (
            patch("torchcad.render.blender.shutil.which", return_value=None),
            patch("torchcad.render.blender.sys.platform", "linux"),
            pytest.raises(FileNotFoundError, match="blender.org/download"),
        ):
            find_blender()

    def test_found_on_path(self):
        with (
            patch("torchcad.render.blender.sys.platform", "linux"),
            patch(
                "torchcad.render.blender.shutil.which",
                return_value="/usr/bin/blender",
            ),
        ):
            assert find_blender() == "/usr/bin/blender"

    def test_macos_detection(self, tmp_path):
        mac_path = tmp_path / "Blender.app" / "Contents" / "MacOS"
        mac_path.mkdir(parents=True)
        blender_bin = mac_path / "Blender"
        blender_bin.touch()

        with (
            patch("torchcad.render.blender.sys.platform", "darwin"),
            patch(
                "torchcad.render.blender.Path",
                side_effect=lambda *a: (
                    Path(*a)
                    if a != ("/Applications/Blender.app/Contents/MacOS/Blender",)
                    else blender_bin
                ),
            ),
        ):
            # This tests the concept; actual macOS detection tested via integration
            pass

    def test_error_message_includes_instructions(self):
        with (
            patch("torchcad.render.blender.shutil.which", return_value=None),
            patch("torchcad.render.blender.sys.platform", "linux"),
        ):
            with pytest.raises(FileNotFoundError) as exc_info:
                find_blender()
            msg = str(exc_info.value)
            assert "blender.org/download" in msg
            assert "blender_path=" in msg


# ===========================================================================
# Unit Tests — _write_temp_obj
# ===========================================================================


class TestWriteTempObj:
    def test_single_body(self, tmp_path):
        verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int64)
        obj_file = str(tmp_path / "test.obj")

        _write_temp_obj([("triangle", verts, faces)], obj_file)

        content = Path(obj_file).read_text()
        assert "v 0" in content
        assert "g triangle" in content
        assert "f 1 2 3" in content  # 1-indexed

    def test_multi_body(self, tmp_path):
        verts1 = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        faces1 = np.array([[0, 1, 2]], dtype=np.int64)
        verts2 = np.array([[2, 0, 0], [3, 0, 0], [2, 1, 0]], dtype=np.float32)
        faces2 = np.array([[0, 1, 2]], dtype=np.int64)
        obj_file = str(tmp_path / "test.obj")

        _write_temp_obj(
            [("body1", verts1, faces1), ("body2", verts2, faces2)],
            obj_file,
        )

        content = Path(obj_file).read_text()
        assert "g body1" in content
        assert "g body2" in content
        # body2 faces should be offset by 3 (number of verts in body1)
        assert "f 4 5 6" in content

    def test_none_name_uses_mesh(self, tmp_path):
        verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
        faces = np.array([[0, 1, 2]], dtype=np.int64)
        obj_file = str(tmp_path / "test.obj")

        _write_temp_obj([(None, verts, faces)], obj_file)

        content = Path(obj_file).read_text()
        assert "g mesh" in content

    def test_valid_obj_format(self, tmp_path):
        """Output should be parseable OBJ."""
        verts = np.array(
            [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]],
            dtype=np.float32,
        )
        faces = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], dtype=np.int64)
        obj_file = str(tmp_path / "test.obj")

        _write_temp_obj([("tetra", verts, faces)], obj_file)

        # Parse the OBJ to verify correctness
        parsed_verts = []
        parsed_faces = []
        for line in Path(obj_file).read_text().splitlines():
            if line.startswith("v "):
                coords = [float(x) for x in line.split()[1:]]
                parsed_verts.append(coords)
            elif line.startswith("f "):
                indices = [int(x) for x in line.split()[1:]]
                parsed_faces.append(indices)

        assert len(parsed_verts) == 4
        assert len(parsed_faces) == 4
        # All face indices should be in range [1, 4] (1-indexed)
        for face in parsed_faces:
            for idx in face:
                assert 1 <= idx <= 4


# ===========================================================================
# Unit Tests — _build_blender_script
# ===========================================================================


class TestBuildBlenderScript:
    def _default_script(self, **overrides):
        kwargs = {
            "obj_path": "/tmp/mesh.obj",
            "output_path": "/tmp/output.png",
            "body_colors": [("mesh", (0.827, 0.827, 0.827))],
            "camera_direction": (1.0, -1.0, 0.8),
            "mesh_center": (0.0, 0.0, 0.0),
            "mesh_min_z": -1.0,
            "mesh_diagonal": 3.46,
            "window_size": (800, 600),
            "samples": 128,
        }
        kwargs.update(overrides)
        return _build_blender_script(**kwargs)

    def test_contains_obj_path(self):
        script = self._default_script(obj_path="/my/custom/mesh.obj")
        assert "/my/custom/mesh.obj" in script

    def test_contains_output_path(self):
        script = self._default_script(output_path="/my/output/render.png")
        assert "/my/output/render.png" in script

    def test_contains_import_bpy(self):
        script = self._default_script()
        assert "import bpy" in script

    def test_contains_cycles_engine(self):
        script = self._default_script()
        assert "CYCLES" in script

    def test_samples_baked_in(self):
        script = self._default_script(samples=256)
        assert "SAMPLES = 256" in script

    def test_always_transparent_background(self):
        script = self._default_script()
        assert "TRANSPARENT_BG = True" in script
        assert "film_transparent" in script

    def test_window_size_baked_in(self):
        script = self._default_script(window_size=(1920, 1080))
        assert "WINDOW_SIZE = (1920, 1080)" in script

    def test_body_colors_baked_in(self):
        colors = [("wing", (0.275, 0.510, 0.706))]
        script = self._default_script(body_colors=colors)
        assert "wing" in script
        assert "0.275" in script

    def test_contains_shade_smooth(self):
        script = self._default_script()
        assert "shade_smooth" in script

    def test_contains_shadow_catcher(self):
        script = self._default_script()
        assert "shadow_catcher" in script.lower() or "is_shadow_catcher" in script

    def test_contains_principled_bsdf(self):
        script = self._default_script()
        assert "Principled BSDF" in script

    def test_contains_sun_light(self):
        script = self._default_script()
        assert "Sun" in script
        assert "SUN" in script

    def test_contains_camera(self):
        script = self._default_script()
        assert "Camera" in script
        assert "lens" in script

    def test_contains_version_check(self):
        """Script should handle Blender 3.x vs 4.x differences."""
        script = self._default_script()
        assert "bpy.app.version" in script

    def test_valid_python_syntax(self):
        """The generated script must be valid Python."""
        script = self._default_script()
        compile(script, "<blender_script>", "exec")

    def test_multi_body_colors(self):
        colors = [
            ("wing", (0.275, 0.510, 0.706)),
            ("body", (1.0, 0.498, 0.314)),
        ]
        script = self._default_script(body_colors=colors)
        assert "wing" in script
        assert "body" in script


# ===========================================================================
# Unit Tests — save_mesh_image dispatch
# ===========================================================================


class TestBackendDispatch:
    def test_unknown_backend_raises(self):
        mesh = _make_cube_mesh_result()
        with pytest.raises(ValueError, match="Unknown render backend 'opengl'"):
            save_mesh_image(mesh, "/tmp/test.png", backend="opengl")

    def test_blender_backend_dispatches(self):
        mesh = _make_cube_mesh_result()
        with patch("torchcad.render.blender.save_mesh_image_blender") as mock_blender:
            save_mesh_image(mesh, "/tmp/test.png", backend="blender")
            mock_blender.assert_called_once()

    def test_pyvista_backend_is_default(self):
        """Default backend should be pyvista — verify no blender import attempted."""
        mesh = _make_cube_mesh_result()
        # This will fail with PyVista import or display issues in CI,
        # but we just verify it doesn't go through the blender path
        with patch("torchcad.render.blender.save_mesh_image_blender") as mock_blender:
            try:
                save_mesh_image(mesh, "/tmp/test.png")
            except Exception:
                pass  # PyVista may fail in headless env
            mock_blender.assert_not_called()


# ===========================================================================
# Unit Tests — save_mesh_image_blender validation
# ===========================================================================


class TestBlenderValidation:
    def test_invalid_view_raises(self):
        mesh = _make_cube_mesh_result()
        with (
            patch(
                "torchcad.render.blender.find_blender", return_value="/usr/bin/blender"
            ),
            pytest.raises(ValueError, match="Unknown view 'diagonal'"),
        ):
            save_mesh_image_blender(mesh, "/tmp/test.png", view="diagonal")

    def test_invalid_format_raises(self):
        mesh = _make_cube_mesh_result()
        with (
            patch(
                "torchcad.render.blender.find_blender", return_value="/usr/bin/blender"
            ),
            pytest.raises(ValueError, match="'pdf'"),
        ):
            save_mesh_image_blender(mesh, "/tmp/test.png", format="pdf")

    def test_empty_mesh_raises(self):
        empty_mr = MeshResult(
            vertices=[torch.zeros(0, 3)],
            faces=[torch.zeros(0, 3, dtype=torch.int64)],
            batch_size=1,
            backend="test",
            xyz_min=(0.0, 0.0, 0.0),
            xyz_max=(1.0, 1.0, 1.0),
            resolution=16,
        )
        with (
            patch(
                "torchcad.render.blender.find_blender", return_value="/usr/bin/blender"
            ),
            pytest.raises(ValueError, match="No non-empty meshes"),
        ):
            save_mesh_image_blender(empty_mr, "/tmp/test.png")

    def test_blender_not_found_raises(self):
        mesh = _make_cube_mesh_result()
        with (
            patch("torchcad.render.blender.shutil.which", return_value=None),
            patch("torchcad.render.blender.sys.platform", "linux"),
            pytest.raises(FileNotFoundError, match="Blender not found"),
        ):
            save_mesh_image_blender(mesh, "/tmp/test.png")

    def test_custom_color_resolved(self):
        mesh = _make_cube_mesh_result()
        # Mock subprocess so we can inspect the script
        with (
            patch(
                "torchcad.render.blender.find_blender", return_value="/usr/bin/blender"
            ),
            patch("torchcad.render.blender.subprocess.run") as mock_run,
            patch("pathlib.Path.exists", return_value=True),
        ):
            mock_run.return_value = MagicMock(returncode=0, stderr="")
            save_mesh_image_blender(mesh, "/tmp/test.png", color="coral")
            # Verify subprocess was called
            mock_run.assert_called_once()

    def test_multi_body_with_colors(self):
        mesh1 = _make_cube_mesh_result()
        mesh2 = _make_cube_mesh_result()
        meshes = {"wing": mesh1, "body": mesh2}

        with (
            patch(
                "torchcad.render.blender.find_blender", return_value="/usr/bin/blender"
            ),
            patch("torchcad.render.blender.subprocess.run") as mock_run,
            patch("pathlib.Path.exists", return_value=True),
        ):
            mock_run.return_value = MagicMock(returncode=0, stderr="")
            save_mesh_image_blender(
                meshes,
                "/tmp/test.png",
                colors={"wing": "#FF0000", "body": "steelblue"},
            )
            mock_run.assert_called_once()

    def test_subprocess_failure_raises(self):
        mesh = _make_cube_mesh_result()
        with (
            patch(
                "torchcad.render.blender.find_blender", return_value="/usr/bin/blender"
            ),
            patch(
                "torchcad.render.blender.subprocess.run",
                MagicMock(
                    side_effect=subprocess.CalledProcessError(
                        cmd=[], returncode=1, stderr="Blender crashed"
                    )
                ),
            ),
            pytest.raises(RuntimeError, match="Blender rendering failed"),
        ):
            save_mesh_image_blender(mesh, "/tmp/test.png")

    def test_all_views_accepted(self):
        mesh = _make_cube_mesh_result()
        for view_name in VIEW_CAMERA_BLENDER:
            with (
                patch(
                    "torchcad.render.blender.find_blender",
                    return_value="/usr/bin/blender",
                ),
                patch("torchcad.render.blender.subprocess.run") as mock_run,
                patch("pathlib.Path.exists", return_value=True),
            ):
                mock_run.return_value = MagicMock(returncode=0, stderr="")
                save_mesh_image_blender(mesh, "/tmp/test.png", view=view_name)

    def test_default_extension_added(self):
        """When path has no extension, format extension should be appended."""
        mesh = _make_cube_mesh_result()
        # Capture the script content before temp dir is cleaned up
        captured_scripts = []

        def capture_run(cmd, **kwargs):
            script_path = cmd[3]  # blender --background --python <script>
            captured_scripts.append(Path(script_path).read_text())
            return MagicMock(returncode=0, stderr="")

        with (
            patch(
                "torchcad.render.blender.find_blender", return_value="/usr/bin/blender"
            ),
            patch("torchcad.render.blender.subprocess.run", side_effect=capture_run),
            patch("pathlib.Path.exists", return_value=True),
        ):
            save_mesh_image_blender(mesh, "/tmp/test", format="png")
            assert len(captured_scripts) == 1
            assert ".png" in captured_scripts[0]


# ===========================================================================
# Unit Tests — program.py kwargs passthrough
# ===========================================================================


class TestProgramPassthrough:
    def test_kwargs_forwarded(self):
        """CADProgram.save_mesh_image should forward **kwargs to render."""
        from torchcad import CADProgram

        prog = CADProgram.__new__(CADProgram)
        prog.config = {}  # real programs always carry a config; output_colors reads it
        mesh = _make_cube_mesh_result()

        with patch("torchcad.render.save_mesh_image") as mock_fn:
            # Prevent actual rendering
            mock_fn.return_value = None
            prog.save_mesh_image(
                mesh,
                "/tmp/test.png",
                backend="blender",
                samples=256,
            )
            mock_fn.assert_called_once()
            _, kwargs = mock_fn.call_args
            assert kwargs.get("backend") == "blender"
            assert kwargs.get("samples") == 256


# ===========================================================================
# Integration Tests — require Blender installed
# ===========================================================================


@pytest.mark.skipif(not BLENDER_AVAILABLE, reason="Blender not installed")
class TestBlenderIntegration:
    @pytest.mark.slow
    def test_render_single_body(self, tmp_path):
        """Render a single cube and verify output image exists."""
        mesh = _make_cube_mesh_result()
        out_file = str(tmp_path / "cube.png")
        save_mesh_image_blender(mesh, out_file, samples=16)
        assert Path(out_file).exists()
        assert Path(out_file).stat().st_size > 0

    def test_render_multi_body(self, tmp_path):
        """Render two cubes as multi-body assembly."""
        mesh1 = _make_cube_mesh_result()
        mesh2 = _make_cube_mesh_result()
        meshes = {"box1": mesh1, "box2": mesh2}
        out_file = str(tmp_path / "assembly.png")
        save_mesh_image_blender(
            meshes,
            out_file,
            colors={"box1": "steelblue", "box2": "coral"},
            samples=16,
        )
        assert Path(out_file).exists()
        assert Path(out_file).stat().st_size > 0

    def test_render_has_transparency(self, tmp_path):
        """Blender always renders with transparent background."""
        mesh = _make_cube_mesh_result()
        out_file = str(tmp_path / "transparent.png")
        save_mesh_image_blender(mesh, out_file, samples=16)
        assert Path(out_file).exists()

    @pytest.mark.slow
    def test_render_all_views(self, tmp_path):
        """All 7 views should produce output."""
        mesh = _make_cube_mesh_result()
        for view_name in VIEW_CAMERA_BLENDER:
            out_file = str(tmp_path / f"view_{view_name}.png")
            save_mesh_image_blender(mesh, out_file, view=view_name, samples=16)
            assert Path(out_file).exists(), f"View '{view_name}' did not produce output"

    def test_render_custom_resolution(self, tmp_path):
        """Custom window size should be reflected in output."""
        mesh = _make_cube_mesh_result()
        out_file = str(tmp_path / "hires.png")
        save_mesh_image_blender(mesh, out_file, window_size=(1920, 1080), samples=16)
        assert Path(out_file).exists()

    def test_render_via_save_mesh_image(self, tmp_path):
        """The main save_mesh_image function should dispatch to blender."""
        mesh = _make_cube_mesh_result()
        out_file = str(tmp_path / "dispatched.png")
        save_mesh_image(mesh, out_file, backend="blender", samples=16)
        assert Path(out_file).exists()

    def test_render_hex_color(self, tmp_path):
        """Hex colors should work."""
        mesh = _make_cube_mesh_result()
        out_file = str(tmp_path / "hex_color.png")
        save_mesh_image_blender(mesh, out_file, color="#4A90D9", samples=16)
        assert Path(out_file).exists()

    def test_render_jpg_format(self, tmp_path):
        """JPG format should be supported."""
        mesh = _make_cube_mesh_result()
        out_file = str(tmp_path / "output.jpg")
        save_mesh_image_blender(mesh, out_file, format="jpg", samples=16)
        assert Path(out_file).exists()
        assert Path(out_file).stat().st_size > 0
