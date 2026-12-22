"""Headless tests for the GUI measure worker's mass-properties dispatch.

These exercise the worker plumbing (dispatch, error capture) for
``METRIC_MASS`` against real YAML programs, mirroring test_aero.py's style:
direct ``_measure()`` calls for the synchronous path, and a `MeasureWorker`
instance (thread not started) for the queue/version plumbing. Does not import
PyVista or Qt.
"""

from pathlib import Path

import pytest
import torch

from torchcad.gui.measure import (
    METRIC_MASS,
    MeasureRequest,
    MeasureWorker,
    _format_mass_report,
    _measure,
)
from torchcad.measure.mass_report import MassReport
from torchcad.measure.moments import Moments

REPO_ROOT = Path(__file__).resolve().parents[2]
MASS_YAML = REPO_ROOT / "tests" / "programs" / "core" / "yaml" / "mass_properties.yaml"
# box.yaml declares no density/material/mass_properties -> "no massive parts".
NO_MASS_YAML = REPO_ROOT / "tests" / "programs" / "core" / "yaml" / "box.yaml"


def _mass_request(
    version: int = 1, yaml_path: Path = MASS_YAML, overrides: dict | None = None
) -> MeasureRequest:
    return MeasureRequest(
        version=version,
        yaml_path=yaml_path,
        overrides=overrides or {},
        text=None,
        kind=METRIC_MASS,
        body="",
        body_b="",
        plane="",
        station=0.0,
        compute_torsion=False,
        overlap_kind="depth",
        overlap_base_res=16,
        overlap_levels=6,
        overlap_band=0.002,
        overlap_epsilon=0.01,
    )


def test_measure_mass_returns_total_and_per_part_lines() -> None:
    lines = _measure(_mass_request())
    joined = "\n".join(lines)
    assert "Mass properties" in lines[0]
    assert any(line.startswith("mass = ") for line in lines)
    assert any(line.startswith("cg = ") for line in lines)
    assert any(line.startswith("I_principal = ") for line in lines)
    # Per-part lines for every massive part declared in the example YAML.
    for name in ("fuselage", "motor", "payload"):
        assert f"  {name}: m=" in joined


def test_measure_mass_cg_shifts_with_pose_param() -> None:
    lines_a = _measure(_mass_request(overrides={"motor_x": 0.2}))
    lines_b = _measure(_mass_request(overrides={"motor_x": 1.3}))
    cg_a = next(line for line in lines_a if line.startswith("cg = "))
    cg_b = next(line for line in lines_b if line.startswith("cg = "))
    assert cg_a != cg_b


def test_measure_mass_no_massive_parts_raises() -> None:
    # _measure() itself does not catch — MeasureWorker._process is the error
    # boundary (see test_measure_mass_worker_reports_error_not_crash below).
    with pytest.raises(ValueError, match="no massive parts"):
        _measure(_mass_request(yaml_path=NO_MASS_YAML))


def test_measure_mass_worker_reports_error_not_crash() -> None:
    # Drive _process() synchronously (deterministic, mirrors test_aero.py).
    # The ValueError from mass_properties() must surface as an inline error
    # message on the result, never propagate as a crash.
    worker = MeasureWorker()  # thread not started
    req = _mass_request(version=3, yaml_path=NO_MASS_YAML)
    worker._version = req.version
    worker._process(req)
    msg = worker.results.get_nowait()
    assert msg.version == 3
    assert msg.kind == METRIC_MASS
    assert msg.lines == []
    assert msg.error is not None
    assert "no massive parts" in msg.error


def test_worker_submit_bumps_version() -> None:
    worker = MeasureWorker()
    assert worker.latest_version == 0
    v1 = worker.submit(MASS_YAML, {}, None, kind=METRIC_MASS, body="")
    v2 = worker.submit(MASS_YAML, {}, None, kind=METRIC_MASS, body="")
    assert (v1, v2) == (1, 2)
    assert worker.latest_version == 2


# ─── batch element selection (audit item 8) ─────────────────────────────────


def _batched_report(batch_size: int = 3) -> MassReport:
    """A B=3 MassReport with a DISTINCT mass/cg per batch element, so the
    formatting function's chosen element is unambiguous from the output."""
    V = torch.tensor([10.0, 20.0, 30.0])[:batch_size]
    M1 = torch.stack([V, torch.zeros(batch_size), torch.zeros(batch_size)], dim=-1)
    S = torch.eye(3).unsqueeze(0).expand(batch_size, 3, 3).clone() * V.view(-1, 1, 1)
    ref = torch.zeros(batch_size, 3)
    moments = Moments(V=V, M1=M1, S=S, ref=ref, frame="world")
    return MassReport(parts={"body": moments}, total=moments, warnings=[])


def test_format_mass_report_respects_nonzero_batch_index() -> None:
    report = _batched_report(batch_size=3)
    lines_0 = _format_mass_report(report, batch_index=0)
    lines_2 = _format_mass_report(report, batch_index=2)

    mass_0 = next(line for line in lines_0 if line.startswith("mass = "))
    mass_2 = next(line for line in lines_2 if line.startswith("mass = "))
    assert mass_0 != mass_2
    assert "mass = 10" in mass_0
    assert "mass = 30" in mass_2
    # Header carries an explicit "(batch i of N)" suffix whenever N > 1.
    assert "(batch 0 of 3)" in lines_0[0]
    assert "(batch 2 of 3)" in lines_2[0]


def test_format_mass_report_clamps_out_of_range_index() -> None:
    report = _batched_report(batch_size=3)
    lines = _format_mass_report(report, batch_index=99)
    assert "(batch 2 of 3)" in lines[0]  # clamped to the last valid element


def test_format_mass_report_no_suffix_for_single_batch_element() -> None:
    report = _batched_report(batch_size=1)
    lines = _format_mass_report(report, batch_index=0)
    assert "batch" not in lines[0]


def test_measure_worker_submit_threads_batch_index() -> None:
    worker = MeasureWorker()
    worker.submit(MASS_YAML, {}, None, kind=METRIC_MASS, body="", batch_index=2)
    latest = worker._latest
    assert latest is not None
    assert latest.batch_index == 2
