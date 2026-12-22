"""Smoke tests for `torchcad volume-mesh`."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from torchcad.cli import app

pytest.importorskip("pyvista")

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = REPO_ROOT / "tests" / "programs" / "core" / "yaml"


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def test_volume_mesh_single_body(runner: CliRunner, tmp_path: Path) -> None:
    out = tmp_path / "sphere.vtu"
    result = runner.invoke(
        app,
        ["volume-mesh", str(EXAMPLES / "sphere.yaml"), str(out), "--spacing", "0.2"],
    )
    assert result.exit_code == 0, result.output
    assert out.exists()
    assert "tets" in result.output


def test_volume_mesh_multi_body(runner: CliRunner, tmp_path: Path) -> None:
    out = tmp_path / "parts.vtu"
    result = runner.invoke(
        app,
        ["volume-mesh", str(EXAMPLES / "multi_body_three.yaml"), str(out), "-s", "0.2"],
    )
    assert result.exit_code == 0, result.output
    assert len(list(tmp_path.glob("parts_*.vtu"))) == 3


def test_volume_mesh_resolution(runner: CliRunner, tmp_path: Path) -> None:
    out = tmp_path / "sphere.vtu"
    result = runner.invoke(
        app, ["volume-mesh", str(EXAMPLES / "sphere.yaml"), str(out), "-r", "16"]
    )
    assert result.exit_code == 0, result.output
    assert "spacing 0.25" in result.output


def test_volume_mesh_rejects_both_knobs(runner: CliRunner, tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        ["volume-mesh", str(EXAMPLES / "sphere.yaml"), str(tmp_path / "x.vtu")]
        + ["-r", "16", "-s", "0.2"],
    )
    assert result.exit_code != 0
