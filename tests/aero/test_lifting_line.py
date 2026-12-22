"""Tests for the wing-facing linear lifting-line API:
solve_wing_lifting_line + LiftingLineResult.

Covers:
    - Physical sanity: lifting at +alpha, ~zero lift for a symmetric airfoil at
      alpha=0, induced drag magnitude, 3D slope below 2D and rising with AR,
      washout offloading the tip.
    - Cross-check vs aerosandbox's linear LiftingLine on a matched wing.
    - Sanity vs the VLM on the same wing (same ballpark CL).

Run with: python -m pytest tests/aero/test_lifting_line.py -v
"""

import math
import os
import sys
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pytest
import torch

from torchcad.extralib.aero import (
    cst_airfoil_2d,
    solve_wing_lifting_line,
    solve_wing_vlm,
    trapezoidal_cst_wing,
)
from torchcad.extralib.aero.lifting_line import LiftingLineResult

F64 = torch.float64


def _t(x: float) -> torch.Tensor:
    return torch.tensor([[float(x)]], dtype=F64)


def _airfoil(upper: float, lower: float):
    return cst_airfoil_2d(
        upper_weights=torch.full((1, 8), upper, dtype=F64),
        lower_weights=torch.full((1, 8), lower, dtype=F64),
        leading_edge_weight=torch.zeros(1, 1, dtype=F64),
        te_thickness=torch.full((1, 1), 0.0, dtype=F64),
        center=torch.zeros(1, 2, dtype=F64),
        plane="xz",
    )


def _rect_wing(upper: float, lower: float, span: float, chord: float, twist_tip=0.0):
    af = _airfoil(upper, lower)
    return trapezoidal_cst_wing(
        af,
        af,
        root_chord=_t(chord),
        tip_chord=_t(chord),
        span=_t(span),
        sweep_c4_deg=_t(0.0),
        dihedral_deg=_t(0.0),
        twist_tip_deg=_t(twist_tip),
    )


# --------------------------------------------------------------------------- #
# Physical sanity                                                             #
# --------------------------------------------------------------------------- #
def test_solve_returns_coefficients():
    res = solve_wing_lifting_line(
        _rect_wing(0.15, -0.05, span=8.0, chord=1.0),
        velocity=50.0,
        alpha_deg=5.0,
        n_span=16,
    )
    assert isinstance(res, LiftingLineResult)
    assert res.CL > 0  # cambered + 5 deg
    assert res.CDi > 0  # induced drag when lifting
    assert res.CDp > 0  # viscous profile drag
    assert res.outputs["gamma"].shape == (1, 16)
    assert res.outputs["cl_sectional"].shape == (1, 16)


def test_zero_lift_symmetric_at_zero_alpha():
    res = solve_wing_lifting_line(
        _rect_wing(0.12, -0.12, span=8.0, chord=1.0),  # symmetric -> zero camber
        velocity=50.0,
        alpha_deg=0.0,
        n_span=16,
    )
    assert abs(res.CL) < 1e-2
    assert abs(res.CDi) < 1e-3


def test_induced_drag_scaling():
    span, chord = 8.0, 1.0
    res = solve_wing_lifting_line(
        _rect_wing(0.12, -0.12, span=span, chord=chord),
        velocity=50.0,
        alpha_deg=6.0,
        n_span=24,
    )
    ar = span / chord
    cdi_ideal = res.CL**2 / (math.pi * ar)  # elliptic, e = 1
    assert 0.5 * cdi_ideal < res.CDi < 1.5 * cdi_ideal


def test_slope_below_2d_and_rises_with_aspect_ratio():
    def slope_per_rad(span, chord):
        res = solve_wing_lifting_line(
            _rect_wing(0.12, -0.12, span=span, chord=chord),  # symmetric
            velocity=50.0,
            alpha_deg=4.0,
            n_span=20,
        )
        return res.CL / (4.0 * math.pi / 180.0)

    low_ar = slope_per_rad(4.0, 1.0)  # AR 4
    high_ar = slope_per_rad(16.0, 1.0)  # AR 16
    assert 0.0 < low_ar < high_ar < 2.0 * math.pi  # downwash keeps 3D slope < 2D


def test_washout_reduces_tip_loading():
    base = solve_wing_lifting_line(
        _rect_wing(0.15, -0.05, span=8.0, chord=1.0, twist_tip=0.0),
        velocity=50.0,
        alpha_deg=5.0,
        n_span=24,
    )
    wash = solve_wing_lifting_line(
        _rect_wing(0.15, -0.05, span=8.0, chord=1.0, twist_tip=-5.0),
        velocity=50.0,
        alpha_deg=5.0,
        n_span=24,
    )
    cl_base = base.outputs["cl_sectional"][0]
    cl_wash = wash.outputs["cl_sectional"][0]
    n = cl_base.shape[0]
    outer = slice(2 * n // 3, n)
    assert cl_wash[outer].mean() < cl_base[outer].mean()


# --------------------------------------------------------------------------- #
# Cross-checks                                                                 #
# --------------------------------------------------------------------------- #
def test_asb_parity_rectangular_wing():
    asb = pytest.importorskip("aerosandbox")
    import numpy as np

    span, chord, n_span, v, alpha = 8.0, 1.0, 12, 50.0, 4.0
    upper, lower = 0.15, -0.05

    # Matched aerosandbox wing: same Kulfan weights, rectangular, untwisted.
    af = asb.KulfanAirfoil(
        name="match",
        upper_weights=np.full(8, upper),
        lower_weights=np.full(8, lower),
        leading_edge_weight=0.0,
        TE_thickness=0.0,
    )
    wing = asb.Wing(
        symmetric=False,
        xsecs=[
            asb.WingXSec(xyz_le=[0, 0, 0], chord=chord, twist=0, airfoil=af),
            asb.WingXSec(xyz_le=[0, span, 0], chord=chord, twist=0, airfoil=af),
        ],
    )
    airplane = asb.Airplane(
        wings=[wing], s_ref=span * chord, b_ref=span, c_ref=chord, xyz_ref=[0, 0, 0]
    )
    op = asb.OperatingPoint(
        atmosphere=asb.Atmosphere(altitude=0), velocity=v, alpha=alpha, beta=0
    )
    ref = asb.LiftingLine(
        airplane=airplane,
        op_point=op,
        spanwise_resolution=n_span,
        model_size="xlarge",
    ).run()

    res = solve_wing_lifting_line(
        _rect_wing(upper, lower, span=span, chord=chord),
        velocity=v,
        alpha_deg=alpha,
        n_span=n_span,
        model_size="xlarge",
    )

    assert abs(res.CL - float(ref["CL"])) / abs(float(ref["CL"])) < 0.05
    # aerosandbox reports a single total CD (induced + profile).
    assert abs(res.CD - float(ref["CD"])) / abs(float(ref["CD"])) < 0.15


def test_cross_check_vs_vlm():
    wing = _rect_wing(0.12, -0.12, span=10.0, chord=1.0)  # symmetric, thin slender
    ll = solve_wing_lifting_line(wing, velocity=50.0, alpha_deg=4.0, n_span=20)
    vlm = solve_wing_vlm(wing, velocity=50.0, alpha_deg=4.0, n_span=20, n_chord=8)
    assert abs(ll.CL - vlm.CL) / vlm.CL < 0.2  # same ballpark inviscid lift


def test_add_to_plotter(monkeypatch: pytest.MonkeyPatch) -> None:
    pv = pytest.importorskip("pyvista")
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    res = solve_wing_lifting_line(
        _rect_wing(0.15, -0.05, span=8.0, chord=1.0),
        velocity=50.0,
        alpha_deg=5.0,
        n_span=12,
    )
    plotter = pv.Plotter()
    res.add_to_plotter(plotter)
    assert len(plotter.actors) >= 2  # bound line + whiskers
    plotter.close()


@pytest.mark.slow
def test_program_visualize_ll_overlay(monkeypatch: pytest.MonkeyPatch) -> None:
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
    res = solve_wing_lifting_line(wing, velocity=50.0, alpha_deg=4.0, n_span=12)
    meshes = prog.mesh(mesher="sparse-dmc")
    plotter = prog.visualize(meshes, ll=res, origin=False, show_bounds=False)
    assert plotter is not None


def test_accepts_tensor_inputs():
    res = solve_wing_lifting_line(
        _rect_wing(0.15, -0.05, span=8.0, chord=1.0),
        velocity=torch.tensor([50.0], dtype=F64),
        alpha_deg=torch.tensor([5.0], dtype=F64),
        n_span=12,
    )
    assert res.CL > 0


# --------------------------------------------------------------------------- #
# Batching                                                                     #
# --------------------------------------------------------------------------- #
def _rect_wing_batched(spans, chord=1.0, upper=0.12, lower=-0.12):
    b = len(spans)
    af = cst_airfoil_2d(
        upper_weights=torch.full((b, 8), upper, dtype=F64),
        lower_weights=torch.full((b, 8), lower, dtype=F64),
        leading_edge_weight=torch.zeros(b, 1, dtype=F64),
        te_thickness=torch.zeros(b, 1, dtype=F64),
        center=torch.zeros(b, 2, dtype=F64),
        plane="xz",
    )
    z = torch.zeros(b, 1, dtype=F64)
    return trapezoidal_cst_wing(
        af,
        af,
        root_chord=torch.full((b, 1), chord, dtype=F64),
        tip_chord=torch.full((b, 1), chord, dtype=F64),
        span=torch.tensor([[s] for s in spans], dtype=F64),
        sweep_c4_deg=z,
        dihedral_deg=z,
        twist_tip_deg=z,
    )


def test_batched_matches_per_case_loop():
    spans = [6.0, 8.0, 10.0]
    alphas = [3.0, 5.0, 7.0]
    res_b = solve_wing_lifting_line(
        _rect_wing_batched(spans),
        velocity=50.0,
        alpha_deg=torch.tensor(alphas, dtype=F64),
        n_span=16,
    )
    for i, (s, a) in enumerate(zip(spans, alphas)):
        res_s = solve_wing_lifting_line(
            _rect_wing(0.12, -0.12, span=s, chord=1.0),
            velocity=50.0,
            alpha_deg=a,
            n_span=16,
        )
        assert abs(float(res_b.outputs["CL"][i]) - res_s.CL) < 1e-7
        assert abs(float(res_b.outputs["CDi"][i]) - res_s.CDi) < 1e-7
        assert torch.allclose(
            res_b.outputs["gamma"][i], res_s.outputs["gamma"][0], atol=1e-7
        )


# --------------------------------------------------------------------------- #
# Autograd                                                                     #
# --------------------------------------------------------------------------- #
def test_grad_cl_wrt_alpha_matches_finite_difference():
    wing = _rect_wing(0.15, -0.05, span=8.0, chord=1.0)
    alpha = torch.tensor([5.0], dtype=F64, requires_grad=True)
    cl = solve_wing_lifting_line(
        wing, velocity=50.0, alpha_deg=alpha, n_span=12
    ).outputs["CL"][0]
    (g_auto,) = torch.autograd.grad(cl, alpha)

    eps = 1e-3
    with torch.no_grad():
        cl_p = solve_wing_lifting_line(
            wing, velocity=50.0, alpha_deg=5.0 + eps, n_span=12
        ).CL
        cl_m = solve_wing_lifting_line(
            wing, velocity=50.0, alpha_deg=5.0 - eps, n_span=12
        ).CL
    g_fd = (cl_p - cl_m) / (2 * eps)
    assert torch.isfinite(g_auto).all()
    assert abs(float(g_auto) - g_fd) < 1e-3


# --------------------------------------------------------------------------- #
# Input validation                                                             #
# --------------------------------------------------------------------------- #
def test_non_wing_shape_raises():
    not_a_wing = _airfoil(0.1, -0.1)  # a Shape with no wing_params
    with pytest.raises(ValueError, match="wing_params"):
        solve_wing_lifting_line(not_a_wing, velocity=50.0, alpha_deg=5.0)


def test_bad_spacing_raises():
    with pytest.raises(ValueError, match="cosine"):
        solve_wing_lifting_line(
            _rect_wing(0.12, -0.12, span=8.0, chord=1.0),
            velocity=50.0,
            alpha_deg=5.0,
            spacing="quadratic",
        )
