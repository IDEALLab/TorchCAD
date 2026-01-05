"""Headless tests for the GUI mesh→SDF bake worker.

These exercise the bake path the Import tab drives — the ``bake_sdf_asset``
progress callback and the kill-on-switch ``BakeWorker`` subprocess — without
importing Qt or pyvista. A tiny icosphere STL is the fixture so the bake is
fast (small G/B); the worker test still pays the ~spawn cold start, so it is
marked ``slow``.
"""

import time
from pathlib import Path

import pytest
import trimesh

from torchcad.gui.bakeworker import (
    BakeProgress,
    BakeResultMsg,
    BakeWorker,
    _node_yaml,
)
from torchcad.io.sdf_import import bake_sdf_asset


def _write_sphere(path: Path) -> Path:
    """A small watertight icosphere STL — passes the single-solid guard."""
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    mesh.export(path)
    return path


def test_progress_callback_monotonic_and_spans_unit(tmp_path) -> None:
    # The bake must report progress that starts near 0, ends at 1, and never
    # goes backwards — the GUI bar relies on monotonic fractions for its ETA.
    src = _write_sphere(tmp_path / "sphere.stl")
    ticks: list[tuple[float, str]] = []
    bake_sdf_asset(
        src,
        tmp_path / "sphere.safetensors",
        quality="normal",
        G=8,
        B=4,
        progress=lambda frac, label: ticks.append((frac, label)),
    )
    assert ticks, "expected at least one progress tick"
    fracs = [f for f, _ in ticks]
    assert fracs == sorted(fracs), "progress fractions must be monotonic"
    assert fracs[0] <= 0.2
    assert fracs[-1] == pytest.approx(1.0)
    assert all(isinstance(label, str) and label for _, label in ticks)


def test_node_yaml_relative_and_absolute(tmp_path) -> None:
    # Inside cwd -> ./relative ref; outside -> absolute. Mirrors the CLI.
    inside = Path.cwd() / "sub" / "asset.safetensors"
    node = _node_yaml(inside)
    assert "type: imported_sdf_lookup" in node
    assert "asset: ./sub/asset.safetensors" in node
    outside = tmp_path / "asset.safetensors"
    assert f"asset: {outside}" in _node_yaml(outside)


@pytest.mark.slow
def test_worker_bakes_and_streams_progress(tmp_path) -> None:
    src = _write_sphere(tmp_path / "sphere.stl")
    out = tmp_path / "sphere.safetensors"
    worker = BakeWorker()
    worker.start()
    try:
        version = worker.submit(src, out, "normal", {"G": 8, "B": 4})
        saw_progress = False
        result = None
        deadline = time.time() + 120
        while time.time() < deadline:
            msg = worker.results.get(timeout=120)
            assert msg.version == version
            if isinstance(msg, BakeProgress):
                saw_progress = True
                assert 0.0 <= msg.frac <= 1.0
            elif isinstance(msg, BakeResultMsg):
                result = msg
                break
        assert result is not None, "no terminal result"
        assert result.ok, result.error
        assert saw_progress, "expected streamed progress before the result"
        assert out.is_file()
        assert "imported_sdf_lookup" in (result.node_yaml or "")
        assert result.stats_lines
    finally:
        worker.stop()


@pytest.mark.slow
def test_worker_reports_error_for_open_mesh(tmp_path) -> None:
    # An open sheet (single triangle) has no enclosed volume — the single-solid
    # guard must reject it, and the worker must surface that as an error result
    # (not a crash), so the GUI can show a modal and keep running.
    open_mesh = trimesh.Trimesh(
        vertices=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], faces=[[0, 1, 2]]
    )
    src = tmp_path / "sheet.stl"
    open_mesh.export(src)
    worker = BakeWorker()
    worker.start()
    try:
        version = worker.submit(src, tmp_path / "sheet.safetensors", "normal", {})
        result = None
        deadline = time.time() + 120
        while time.time() < deadline:
            msg = worker.results.get(timeout=120)
            if msg.version == version and isinstance(msg, BakeResultMsg):
                result = msg
                break
        assert result is not None
        assert not result.ok
        assert result.error
    finally:
        worker.stop()
