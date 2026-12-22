"""Smoke tests for `torchcad point-cloud`."""

from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from torchcad.cli import app

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = REPO_ROOT / "tests" / "programs" / "core" / "yaml"


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def test_point_cloud_ply(runner: CliRunner, tmp_path: Path) -> None:
    out = tmp_path / "sphere.ply"
    result = runner.invoke(
        app, ["point-cloud", str(EXAMPLES / "sphere.yaml"), str(out), "-s", "0.1"]
    )
    assert result.exit_code == 0, result.output
    assert out.read_bytes().startswith(b"ply\n")
    assert "points" in result.output


def test_point_cloud_npz_multi_body(runner: CliRunner, tmp_path: Path) -> None:
    out = tmp_path / "parts.npz"
    result = runner.invoke(
        app,
        ["point-cloud", str(EXAMPLES / "multi_body_three.yaml"), str(out), "-r", "32"],
    )
    assert result.exit_code == 0, result.output
    files = sorted(tmp_path.glob("parts_*.npz"))
    assert len(files) == 3
    data = np.load(files[0])
    assert data["points"].shape == data["normals"].shape


def test_point_cloud_rejects_unknown_suffix(runner: CliRunner, tmp_path: Path) -> None:
    result = runner.invoke(
        app,
        [
            "point-cloud",
            str(EXAMPLES / "sphere.yaml"),
            str(tmp_path / "x.obj"),
            "-r",
            "16",
        ],
    )
    assert result.exit_code != 0
