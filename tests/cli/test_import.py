"""Smoke tests for `torchcad import`."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

pytest.importorskip("trimesh")
pytest.importorskip("point_cloud_utils")
import trimesh

from torchcad.cli import app


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def _box_stl(tmp_path: Path) -> Path:
    p = tmp_path / "box.stl"
    trimesh.creation.box(extents=(1, 1, 1)).export(str(p))
    return p


@pytest.mark.slow
def test_import_bakes_and_prints_yaml(runner: CliRunner, tmp_path: Path) -> None:
    src = _box_stl(tmp_path)
    out = tmp_path / "box.safetensors"
    result = runner.invoke(app, ["import", str(src), "-o", str(out), "-q", "normal"])
    assert result.exit_code == 0, result.output
    assert out.exists()
    assert "ok" in result.output
    assert "eff_res:" in result.output
    # paste-ready node uses the new primitive name
    assert "imported_sdf_lookup" in result.output


@pytest.mark.slow
def test_import_default_output_path(runner: CliRunner, tmp_path: Path) -> None:
    src = _box_stl(tmp_path)
    result = runner.invoke(app, ["import", str(src)])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "box.stl.safetensors").exists()


@pytest.mark.slow
def test_import_override_marks_advanced(runner: CliRunner, tmp_path: Path) -> None:
    src = _box_stl(tmp_path)
    result = runner.invoke(app, ["import", str(src), "--G", "16"])
    assert result.exit_code == 0, result.output
    assert "eff_res:    128" in result.output  # 16 * 8


def test_import_open_body_fails_cleanly(runner: CliRunner, tmp_path: Path) -> None:
    """A sheet body exits non-zero with an actionable message, no traceback."""
    import numpy as np

    verts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    src = tmp_path / "sheet.ply"
    trimesh.Trimesh(verts, faces, process=False).export(str(src))

    result = runner.invoke(app, ["import", str(src)])
    assert result.exit_code == 1
    assert "import failed" in result.output
    assert "Traceback" not in result.output


def test_import_missing_file(runner: CliRunner, tmp_path: Path) -> None:
    result = runner.invoke(app, ["import", str(tmp_path / "ghost.stl")])
    assert result.exit_code != 0


def test_import_unsupported_format(runner: CliRunner, tmp_path: Path) -> None:
    src = tmp_path / "part.sldprt"
    src.write_bytes(b"\x00")
    result = runner.invoke(app, ["import", str(src)])
    assert result.exit_code == 1
    assert "import failed" in result.output
