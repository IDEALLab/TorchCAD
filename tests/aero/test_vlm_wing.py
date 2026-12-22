"""Tests for the wing-facing VLM API: solve_wing_vlm + VLMResult + the
CADProgram.visualize(vlm=...) overlay.

The viz is built off-screen (no window).

Run with: python -m pytest tests/aero/test_vlm_wing.py -v
"""

import os
import sys
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pytest
import torch

from torchcad.extralib.aero import (
    cst_airfoil_2d,
    solve_wing_vlm,
    trapezoidal_cst_wing,
)
from torchcad.extralib.aero.vlm import VLMResult

F64 = torch.float64


def _airfoil(upper: float, lower: float):
    return cst_airfoil_2d(
        upper_weights=torch.full((1, 8), upper, dtype=F64),
        lower_weights=torch.full((1, 8), lower, dtype=F64),
        leading_edge_weight=torch.zeros(1, 1, dtype=F64),
        te_thickness=torch.full((1, 1), 0.01, dtype=F64),
        center=torch.zeros(1, 2, dtype=F64),
        plane="xz",
    )


def _t(x: float) -> torch.Tensor:
    return torch.tensor([[float(x)]], dtype=F64)


def _wing():
    return trapezoidal_cst_wing(
        _airfoil(0.15, -0.10),
        _airfoil(0.10, -0.06),
        root_chord=_t(1.5),
        tip_chord=_t(0.6),
        span=_t(6.0),
        sweep_c4_deg=_t(20.0),
        dihedral_deg=_t(5.0),
        twist_tip_deg=_t(-3.0),
    )


def test_solve_wing_vlm_returns_coefficients():
    res = solve_wing_vlm(_wing(), velocity=50.0, alpha_deg=5.0, n_span=16, n_chord=8)
    assert isinstance(res, VLMResult)
    assert isinstance(res.CL, float) and res.CL > 0  # lifting at +5 deg
    assert res.CD > 0
    assert res.grid.shape == (1, 17, 9, 3)
    assert res.cp.shape == (1, 16 * 8)


def test_solve_wing_vlm_accepts_tensor_inputs():
    res = solve_wing_vlm(
        _wing(),
        velocity=torch.tensor([50.0], dtype=F64),
        alpha_deg=torch.tensor([5.0], dtype=F64),
        n_span=12,
        n_chord=6,
    )
    assert res.CL > 0


def test_vlm_result_add_to_plotter(monkeypatch: pytest.MonkeyPatch) -> None:
    pv = pytest.importorskip("pyvista")
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    res = solve_wing_vlm(_wing(), velocity=50.0, alpha_deg=4.0, n_span=12, n_chord=6)
    plotter = pv.Plotter()
    res.add_to_plotter(plotter)
    assert len(plotter.actors) >= 2  # panels + wake
    plotter.close()


@pytest.mark.slow
def test_program_visualize_vlm_overlay(monkeypatch: pytest.MonkeyPatch) -> None:
    pv = pytest.importorskip("pyvista")
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    from torchcad import CADProgram

    yaml_path = (
        Path(__file__).parent.parent.parent
        / "tests"
        / "programs"
        / "aero"
        / "yaml"
        / "trapezoidal_cst_wing.yaml"
    )
    prog = CADProgram.load_from_yaml(yaml_path, device="cpu")
    wing = prog.get_shape("wing")
    res = solve_wing_vlm(wing, velocity=50.0, alpha_deg=4.0, n_span=12, n_chord=6)
    meshes = prog.mesh(mesher="sparse-dmc")
    # Runs the full overlay path (mesh -> transparent, vlm.add_to_plotter, show)
    # off-screen without error and returns the populated plotter.
    plotter = prog.visualize(meshes, vlm=res, origin=False, show_bounds=False)
    assert plotter is not None
