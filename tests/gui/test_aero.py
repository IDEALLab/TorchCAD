"""Headless tests for the GUI aero-solve worker.

These exercise the worker plumbing (queue, latest-wins versioning, dispatch,
error capture) against a real wing YAML, but do not import PyVista or Qt: the
result object's ``add_to_plotter`` is checked for callability only.
"""

from pathlib import Path

import pytest

# The extralib.aero package pulls in NeuralFoil / aerosandbox at import time; if
# either is missing in this environment, skip the whole module.
pytest.importorskip("torchcad.extralib.aero")

from torchcad.gui.aero import (
    SOLVER_LL_LINEAR,
    SOLVER_VLM,
    AeroRequest,
    AeroWorker,
    _solve,
)

WING_YAML = (
    Path(__file__).resolve().parents[2]
    / "tests"
    / "programs"
    / "aero"
    / "yaml"
    / "trapezoidal_cst_wing.yaml"
)


def _vlm_request(
    version: int = 1,
    *,
    shape_name: str = "wing",
    stability: bool = False,
    x_cg: float | None = None,
) -> AeroRequest:
    """Build a small-panel VLM request — cheap enough for a unit test."""
    return AeroRequest(
        version=version,
        yaml_path=WING_YAML,
        overrides={},
        text=None,
        solver=SOLVER_VLM,
        shape_name=shape_name,
        velocity=50.0,
        alpha_deg=5.0,
        beta_deg=2.0,
        n_span=4,
        n_chord=4,
        stability=stability,
        x_cg=x_cg,
    )


def test_solve_vlm_returns_drawable_result() -> None:
    # Direct dispatch — no thread, no queue. Validates that the worker plumbing
    # speaks the same shape as solve_wing_vlm and the result is a drawable.
    result = _solve(_vlm_request())
    assert hasattr(result, "CL")
    assert isinstance(result.CL, float)
    assert callable(getattr(result, "add_to_plotter", None))


def test_solve_raises_on_bad_shape_name() -> None:
    with pytest.raises(ValueError):
        _solve(_vlm_request(shape_name="not_a_shape"))


def test_worker_submit_bumps_version() -> None:
    worker = AeroWorker()  # do not start the thread; we only test submit logic
    assert worker.latest_version == 0
    v1 = worker.submit(
        WING_YAML,
        {},
        None,
        solver=SOLVER_VLM,
        shape_name="wing",
        velocity=50.0,
        alpha_deg=5.0,
        beta_deg=0.0,
        n_span=4,
        n_chord=4,
        stability=False,
        x_cg=None,
    )
    v2 = worker.submit(
        WING_YAML,
        {},
        None,
        solver=SOLVER_LL_LINEAR,
        shape_name="wing",
        velocity=50.0,
        alpha_deg=5.0,
        beta_deg=0.0,
        n_span=4,
        n_chord=0,
        stability=False,
        x_cg=None,
    )
    assert (v1, v2) == (1, 2)
    assert worker.latest_version == 2


def test_worker_process_puts_result_on_queue() -> None:
    # Drive _process() synchronously so the test is deterministic. The
    # _superseded guard compares the request version to the worker's latest, so
    # align them to simulate the "this request was the most recent submit" case.
    worker = AeroWorker()
    req = _vlm_request(version=7)
    worker._version = req.version
    worker._process(req)
    msg = worker.results.get_nowait()
    assert msg.version == 7
    assert msg.error is None
    assert msg.result is not None
    assert callable(getattr(msg.result, "add_to_plotter", None))


def test_worker_process_captures_solver_error() -> None:
    worker = AeroWorker()
    req = _vlm_request(version=3, shape_name="not_a_shape")
    worker._version = req.version
    worker._process(req)
    msg = worker.results.get_nowait()
    assert msg.version == 3
    assert msg.result is None
    assert msg.error is not None  # ValueError caught and stringified


def test_vlm_result_exposes_lateral_coeffs() -> None:
    # A normal solve with beta != 0 now carries CY/Cl/Cn so the GUI readout can
    # show the lateral-directional coefficients.
    result = _solve(_vlm_request())
    for key in ("CY", "Cl", "Cn"):
        assert isinstance(getattr(result, key), float)


def test_solve_stability_returns_stability_result() -> None:
    # Stability mode runs stability_derivatives() and returns a StabilityResult:
    # base coeffs + alpha/beta derivatives, plus a drawable ``base`` the GUI uses
    # to keep the ΔCp overlay visible in stability mode.
    result = _solve(_vlm_request(stability=True, x_cg=0.1))
    assert type(result).__name__ == "StabilityResult"
    # Base coeffs always present; requested derivatives + static margin populated.
    assert result.CL is not None
    assert result.CLa is not None  # alpha_derivatives=True by default
    assert result.CYb is not None  # beta_derivatives=True by default
    assert result.static_margin is not None  # x_cg given
    # The base drawable backs the overlay even though the result itself is not.
    assert not hasattr(result, "add_to_plotter")
    assert callable(result.base.add_to_plotter)


def test_single_body_stability_geometry_matches_force_solve() -> None:
    # A single body in stability mode must solve the wing as modeled, exactly
    # like the plain force solve (no extra mirror). If the assembler mirrored a
    # one-sided wing here, the base drawable would have twice the panels.
    force = _solve(_vlm_request())
    stab = _solve(_vlm_request(stability=True, x_cg=0.1))
    assert stab.base.outputs["cp"].shape == force.outputs["cp"].shape


def test_worker_process_echoes_stability_flag() -> None:
    worker = AeroWorker()
    req = _vlm_request(version=5, stability=True, x_cg=0.1)
    worker._version = req.version
    worker._process(req)
    msg = worker.results.get_nowait()
    assert msg.version == 5
    assert msg.error is None
    assert msg.stability is True
    assert type(msg.result).__name__ == "StabilityResult"
