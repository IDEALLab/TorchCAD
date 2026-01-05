"""Smoke tests for `torchcad snapshot`."""

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from torchcad.cli import app

pytest.importorskip("pyvista")

EXPECTED_VIEWS = ("iso", "front", "back", "left", "right", "top", "bottom")


@pytest.fixture
def runner() -> CliRunner:
    return CliRunner()


@pytest.mark.slow
def test_snapshot_produces_all_artifacts(
    runner: CliRunner, tmp_path: Path, tiny_box_yaml: Path
) -> None:
    out = tmp_path / "snap"
    result = runner.invoke(
        app,
        ["snapshot", str(tiny_box_yaml), str(out), "--width", "200", "--height", "150"],
    )
    assert result.exit_code == 0, result.output

    assert (out / "mesh.obj").exists()
    assert (out / "summary.json").exists()
    for view in EXPECTED_VIEWS:
        png = out / f"{view}.png"
        assert png.exists(), f"missing {png.name}"
        assert png.stat().st_size > 0
    for name in ("field.png", "occupancy.png"):
        png = out / "slices" / name
        assert png.exists(), f"missing slices/{name}"
        assert png.stat().st_size > 0


@pytest.mark.slow
def test_snapshot_summary_schema(
    runner: CliRunner, tmp_path: Path, tiny_box_yaml: Path
) -> None:
    out = tmp_path / "snap"
    runner.invoke(
        app,
        ["snapshot", str(tiny_box_yaml), str(out), "--width", "200", "--height", "150"],
    )
    summary = json.loads((out / "summary.json").read_text())

    # Top-level keys
    for key in (
        "counts",
        "bbox",
        "volume",
        "surface_area",
        "topology",
        "geometry_stats",
        "anomalies",
        "program",
    ):
        assert key in summary, f"missing top-level key {key}"

    # Counts
    assert summary["counts"]["vertices"] > 0
    assert summary["counts"]["faces"] > 0
    assert summary["counts"]["edges"] > 0

    # Bbox is roughly the [-0.5, 0.5] cube
    bmin, bmax = summary["bbox"]["min"], summary["bbox"]["max"]
    for axis in range(3):
        assert bmin[axis] == pytest.approx(-0.5, abs=0.05)
        assert bmax[axis] == pytest.approx(0.5, abs=0.05)

    # Volume of unit cube ≈ 1.0
    assert summary["volume"] == pytest.approx(1.0, abs=0.05)
    assert summary["surface_area"] == pytest.approx(6.0, abs=0.3)

    # Topology
    assert summary["topology"]["watertight"] is True
    assert summary["topology"]["boundary_edges"] == 0

    # Anomalies present
    assert isinstance(summary["anomalies"]["thinnest_faces"], list)
    assert len(summary["anomalies"]["thinnest_faces"]) > 0
    sample = summary["anomalies"]["thinnest_faces"][0]
    assert "face_idx" in sample and "area" in sample
    assert "vertices" in sample and "normal" in sample


@pytest.mark.slow
def test_snapshot_resolution_override(
    runner: CliRunner, tmp_path: Path, tiny_box_yaml: Path
) -> None:
    coarse = tmp_path / "coarse"
    fine = tmp_path / "fine"
    runner.invoke(
        app,
        [
            "snapshot",
            str(tiny_box_yaml),
            str(coarse),
            "-r",
            "16",
            "--width",
            "150",
            "--height",
            "120",
        ],
    )
    runner.invoke(
        app,
        [
            "snapshot",
            str(tiny_box_yaml),
            str(fine),
            "-r",
            "48",
            "--width",
            "150",
            "--height",
            "120",
        ],
    )
    c = json.loads((coarse / "summary.json").read_text())
    f = json.loads((fine / "summary.json").read_text())
    assert f["counts"]["faces"] > c["counts"]["faces"]
    assert c["program"]["resolution"] == 16
    assert f["program"]["resolution"] == 48
