"""Smoke tests for `torchcad evaluate`."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from torchcad.cli import app

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLE_YAML = REPO_ROOT / "tests" / "programs" / "core" / "yaml" / "box.yaml"


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def test_evaluate_valid_yaml(runner: CliRunner) -> None:
    result = runner.invoke(app, ["evaluate", str(EXAMPLE_YAML)])
    assert result.exit_code == 0, result.output
    assert "ok" in result.output
    assert "shapes:" in result.output
    assert "resolution:" in result.output


def test_evaluate_missing_file(runner: CliRunner, tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.yaml"
    result = runner.invoke(app, ["evaluate", str(missing)])
    assert result.exit_code != 0


def test_evaluate_malformed_yaml(runner: CliRunner, tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("name: broken\nshapes: [this is not a dict\n", encoding="utf-8")
    result = runner.invoke(app, ["evaluate", str(bad)])
    assert result.exit_code != 0
    assert "failed" in result.output.lower() or "error" in result.output.lower()


def test_evaluate_missing_output_field(runner: CliRunner, tmp_path: Path) -> None:
    bad = tmp_path / "no_output.yaml"
    bad.write_text(
        "name: no_output\n"
        "bounds:\n"
        "  x: [-1.0, 1.0]\n"
        "  y: [-1.0, 1.0]\n"
        "  z: [-1.0, 1.0]\n"
        "  resolution: 32\n"
        "  batch_size: 1\n"
        "shapes:\n"
        "  s: { type: sphere, radius: 1.0, center: [0, 0, 0] }\n",
        encoding="utf-8",
    )
    result = runner.invoke(app, ["evaluate", str(bad)])
    assert result.exit_code != 0
