"""Smoke tests for `torchcad measure mass-properties`."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from torchcad.cli import app

REPO_ROOT = Path(__file__).resolve().parents[2]
MASS_YAML = REPO_ROOT / "tests" / "programs" / "core" / "yaml" / "mass_properties.yaml"
NO_MASS_YAML = REPO_ROOT / "tests" / "programs" / "core" / "yaml" / "box.yaml"


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


def test_mass_properties_reports_parts_and_total(runner: CliRunner) -> None:
    result = runner.invoke(
        app, ["measure", "mass-properties", str(MASS_YAML), "--resolution", "48"]
    )
    assert result.exit_code == 0, result.output
    assert "ok" in result.output
    for name in ("fuselage", "motor", "payload"):
        assert name in result.output
    assert "TOTAL" in result.output
    assert "mass=" in result.output


def test_mass_properties_shape_filter(runner: CliRunner) -> None:
    result = runner.invoke(
        app,
        [
            "measure",
            "mass-properties",
            str(MASS_YAML),
            "--shape",
            "motor",
            "--resolution",
            "48",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "motor" in result.output
    assert "fuselage" not in result.output
    assert "payload" not in result.output


def test_mass_properties_no_massive_parts_fails(runner: CliRunner) -> None:
    result = runner.invoke(app, ["measure", "mass-properties", str(NO_MASS_YAML)])
    assert result.exit_code != 0
    assert "failed" in result.output.lower() or "error" in result.output.lower()


def test_mass_properties_missing_file(runner: CliRunner, tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.yaml"
    result = runner.invoke(app, ["measure", "mass-properties", str(missing)])
    assert result.exit_code != 0
