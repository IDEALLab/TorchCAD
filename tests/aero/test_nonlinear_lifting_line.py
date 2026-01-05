"""Tests for the nonlinear lifting-line API: solve_wing_nonlinear_lifting_line.

Covers:
    - Convergence of the Newton root-find + zeroed residual.
    - Agreement with the linear lifting line at low alpha (both small-angle).
    - The nonlinear signature: a CL stall peak the linear loading can't produce.
    - Parity vs aerosandbox's NonlinearLiftingLine on a matched wing.
    - Batched-matches-loop and autograd (IFT path) vs finite difference.

Run with: python -m pytest tests/aero/test_nonlinear_lifting_line.py -v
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
    solve_wing_lifting_line,
    solve_wing_nonlinear_lifting_line,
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
        te_thickness=torch.zeros(1, 1, dtype=F64),
        center=torch.zeros(1, 2, dtype=F64),
        plane="xz",
    )


def _rect_wing(upper, lower, span, chord, twist_tip=0.0):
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


def _rect_wing_batched(spans, chord=1.0, upper=0.15, lower=-0.05):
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


# --------------------------------------------------------------------------- #
# Convergence / sanity                                                         #
# --------------------------------------------------------------------------- #
def test_solve_returns_coefficients_and_converges():
    res = solve_wing_nonlinear_lifting_line(
        _rect_wing(0.15, -0.05, span=8.0, chord=1.0),
        velocity=50.0,
        alpha_deg=5.0,
        n_span=16,
    )
    assert isinstance(res, LiftingLineResult)
    assert res.CL > 0
    assert res.CDi > 0 and res.CDp > 0
    assert bool(res.outputs["converged"])
    assert float(res.outputs["residual"].abs().max()) < 1e-4
    assert res.outputs["gamma"].shape == (1, 16)


def test_matches_linear_at_low_alpha():
    wing = _rect_wing(0.15, -0.05, span=8.0, chord=1.0)
    nl = solve_wing_nonlinear_lifting_line(
        wing, velocity=50.0, alpha_deg=3.0, n_span=16
    )
    lin = solve_wing_lifting_line(wing, velocity=50.0, alpha_deg=3.0, n_span=16)
    assert abs(nl.CL - lin.CL) / lin.CL < 0.03  # small-angle: both agree


def test_captures_stall_peak():
    # The nonlinear loading produces a CL maximum then a post-stall drop, which
    # the pinned-slope linear circulation cannot.
    wing = _rect_wing(0.12, -0.12, span=8.0, chord=1.0)  # symmetric

    def cl(a):
        return solve_wing_nonlinear_lifting_line(
            wing, velocity=50.0, alpha_deg=a, n_span=20
        ).CL

    cl_10, cl_18, cl_22 = cl(10.0), cl(18.0), cl(22.0)
    assert cl_18 > cl_10  # still climbing pre-stall
    assert cl_22 < cl_18  # dropped past the stall peak


# --------------------------------------------------------------------------- #
# Parity vs aerosandbox                                                        #
# --------------------------------------------------------------------------- #
@pytest.mark.slow
def test_asb_parity_rectangular_wing():
    asb = pytest.importorskip("aerosandbox")
    import numpy as np

    span, chord, n_span, v, alpha = 8.0, 1.0, 16, 50.0, 6.0
    upper, lower = 0.15, -0.05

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
    # NonlinearLiftingLine hardcodes its NeuralFoil model ('large'); the torch
    # port only ships 'xlarge', so allow a slightly looser tolerance.
    ref = asb.NonlinearLiftingLine(
        airplane=airplane, op_point=op, spanwise_resolution=n_span
    ).run()

    res = solve_wing_nonlinear_lifting_line(
        _rect_wing(upper, lower, span=span, chord=chord),
        velocity=v,
        alpha_deg=alpha,
        n_span=n_span,
    )
    assert abs(res.CL - float(ref["CL"])) / abs(float(ref["CL"])) < 0.03
    assert abs(res.CD - float(ref["CD"])) / abs(float(ref["CD"])) < 0.05


# --------------------------------------------------------------------------- #
# Batching + autograd                                                          #
# --------------------------------------------------------------------------- #
def test_batched_matches_per_case_loop():
    spans = [6.0, 10.0]
    alphas = [4.0, 7.0]
    res_b = solve_wing_nonlinear_lifting_line(
        _rect_wing_batched(spans),
        velocity=50.0,
        alpha_deg=torch.tensor(alphas, dtype=F64),
        n_span=16,
    )
    for i, (s, a) in enumerate(zip(spans, alphas)):
        res_s = solve_wing_nonlinear_lifting_line(
            _rect_wing(0.15, -0.05, span=s, chord=1.0),
            velocity=50.0,
            alpha_deg=a,
            n_span=16,
        )
        assert abs(float(res_b.outputs["CL"][i]) - res_s.CL) < 1e-7
        assert abs(float(res_b.outputs["CDi"][i]) - res_s.CDi) < 1e-7
        assert torch.allclose(
            res_b.outputs["gamma"][i], res_s.outputs["gamma"][0], atol=1e-7
        )


def test_grad_cl_wrt_alpha_matches_finite_difference():
    wing = _rect_wing(0.15, -0.05, span=8.0, chord=1.0)
    alpha = torch.tensor([6.0], dtype=F64, requires_grad=True)
    cl = solve_wing_nonlinear_lifting_line(
        wing, velocity=50.0, alpha_deg=alpha, n_span=12
    ).outputs["CL"][0]
    (g_auto,) = torch.autograd.grad(cl, alpha)

    eps = 1e-3
    with torch.no_grad():
        cl_p = solve_wing_nonlinear_lifting_line(
            wing, velocity=50.0, alpha_deg=6.0 + eps, n_span=12
        ).CL
        cl_m = solve_wing_nonlinear_lifting_line(
            wing, velocity=50.0, alpha_deg=6.0 - eps, n_span=12
        ).CL
    g_fd = (cl_p - cl_m) / (2 * eps)
    assert torch.isfinite(g_auto).all()
    assert abs(float(g_auto) - g_fd) < 1e-3


def test_grad_flows_to_geometry():
    af = _airfoil(0.15, -0.05)
    span = torch.tensor([[8.0]], dtype=F64, requires_grad=True)
    wing = trapezoidal_cst_wing(
        af,
        af,
        root_chord=_t(1.0),
        tip_chord=_t(1.0),
        span=span,
        sweep_c4_deg=_t(0.0),
        dihedral_deg=_t(0.0),
        twist_tip_deg=_t(0.0),
    )
    cl = solve_wing_nonlinear_lifting_line(
        wing, velocity=50.0, alpha_deg=5.0, n_span=12
    ).outputs["CL"][0]
    (g_span,) = torch.autograd.grad(cl, span)
    assert torch.isfinite(g_span).all()
    assert float(g_span.abs()) > 1e-6  # IFT gradient reaches the geometry


# --------------------------------------------------------------------------- #
# Non-convergence + genuine nonlinearity                                       #
# --------------------------------------------------------------------------- #
def test_non_convergence_flag_reported():
    # max_iter=0 skips the Newton loop, so the warm-started residual is left
    # above tol: the flag must report not-converged and outputs stay finite.
    res = solve_wing_nonlinear_lifting_line(
        _rect_wing(0.15, -0.05, span=8.0, chord=1.0),
        velocity=50.0,
        alpha_deg=5.0,
        n_span=16,
        max_iter=0,
    )
    assert not bool(res.outputs["converged"])
    assert int(res.outputs["n_iter"]) == 0
    assert torch.isfinite(res.outputs["CL"]).all()
    assert torch.isfinite(res.outputs["gamma"]).all()


def test_post_stall_below_linear_extrapolation():
    # A genuinely-nonlinear result: at high alpha the CL falls well below the
    # linear (constant-slope) extrapolation of its own low-alpha lift. A solver
    # secretly running the pinned-slope linear model could not do this.
    wing = _rect_wing(0.12, -0.12, span=8.0, chord=1.0)  # symmetric: CL(0)=0

    def cl(a):
        return solve_wing_nonlinear_lifting_line(
            wing, velocity=50.0, alpha_deg=a, n_span=20
        ).CL

    cl_lo = cl(4.0)
    cl_hi = cl(22.0)
    extrap = cl_lo * (22.0 / 4.0)  # constant-slope ramp through the origin
    assert cl_hi < 0.8 * extrap


def test_non_wing_shape_raises():
    not_a_wing = _airfoil(0.1, -0.1)
    with pytest.raises(ValueError, match="wing_params"):
        solve_wing_nonlinear_lifting_line(not_a_wing, velocity=50.0, alpha_deg=5.0)


# --------------------------------------------------------------------------- #
# Kinked lifting lines (swept root, V-tail apex): Reid-Hunsaker corrections    #
# --------------------------------------------------------------------------- #
def _kinked_wing(sweep_deg=0.0, dihedral_deg=0.0):
    af = _airfoil(0.12, -0.12)
    return trapezoidal_cst_wing(
        af,
        af,
        root_chord=_t(0.25),
        tip_chord=_t(0.25),
        span=_t(0.6),
        sweep_c4_deg=_t(sweep_deg),
        dihedral_deg=_t(dihedral_deg),
        twist_tip_deg=_t(0.0),
    )


def _mirrored_cl(wing, alpha, n_span):
    from torchcad.extralib.aero import solve_assembly_nonlinear_lifting_line

    res = solve_assembly_nonlinear_lifting_line(
        [wing], velocity=20.0, alpha_deg=alpha, n_span=n_span, symmetric=True
    )
    assert bool(res.outputs["converged"])
    return float(res.outputs["CL"][0])


def test_v_tail_downforce_is_finite_and_grid_converges():
    # Without the corrections, the root strips see a streamwise velocity
    # ~gamma/(4 pi d) from the other half's bound leg, the flow reverses and
    # NeuralFoil returns NaN at n_span >= 20.
    wing = _kinked_wing(dihedral_deg=35.0)
    cl_16 = _mirrored_cl(wing, -4.0, 16)
    cl_32 = _mirrored_cl(wing, -4.0, 32)
    assert cl_16 < 0 and cl_32 < 0
    assert abs(cl_32 - cl_16) / abs(cl_32) < 0.01


def test_swept_wing_grid_converges():
    # Without the corrections, CL falls ~14% from n_span 8 to 48 on this wing.
    wing = _kinked_wing(sweep_deg=30.0)
    cl_16 = _mirrored_cl(wing, 4.0, 16)
    cl_32 = _mirrored_cl(wing, 4.0, 32)
    assert abs(cl_32 - cl_16) / cl_32 < 0.002


def test_reid_corrections_leave_straight_wing_unchanged():
    from torchcad.extralib.aero.assembly import assemble_surfaces
    from torchcad.extralib.aero.lifting_line import solve_sections_nonlinear

    asm = assemble_surfaces(
        [_kinked_wing()], mode="ll", n_span=16, spacing="cosine", symmetric=True
    )

    def cl(reid):
        return solve_sections_nonlinear(
            asm["elements"],
            velocity=torch.tensor([20.0], dtype=F64),
            alpha_deg=torch.tensor([4.0], dtype=F64),
            half_slices=asm["half_slices"],
            surface_slices=asm["slices"],
            reid_corrections=reid,
        ).outputs["CL"]

    torch.testing.assert_close(cl(True), cl(False), rtol=1e-10, atol=1e-12)
