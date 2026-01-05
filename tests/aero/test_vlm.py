"""Tests for the batched pure-torch vortex-lattice method.

Covers:
    - Machine-precision parity vs aerosandbox on an identical rectangular wing
    - Physical sanity: symmetry, zero-lift at alpha=0, induced drag, AR effect
    - Strict batching: batched solve == per-case loop; shape/validation errors
    - Autograd: gradients w.r.t. alpha (vs finite difference) and geometry
    - fp32 / fp64 both run and agree

Usage:
    python -m pytest tests/aero/test_vlm.py -v
"""

import math
import os
import sys
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pytest
import torch

from torchcad.extralib.aero.aerosandbox.aerodynamics.aero_3D.vortex_lattice_method import (
    solve_vlm,
)

F64 = torch.float64


def rectangular_wing_grid(
    span: torch.Tensor,
    chord: torch.Tensor,
    n_span: int,
    n_chord: int,
    spacing: str = "cosine",
) -> torch.Tensor:
    """Flat rectangular-wing camber grid (test fixture).

    Root LE at the origin; y in [0, span], chord along +x in [0, chord], z=0.
    Returns a [B, n_span+1, n_chord+1, 3] corner grid.
    """
    batch = span.shape[0]
    device, dtype = span.device, span.dtype

    def nodes(n: int) -> torch.Tensor:
        t = torch.linspace(0.0, 1.0, n + 1, device=device, dtype=dtype)
        if spacing == "cosine":
            return 0.5 * (1.0 - torch.cos(math.pi * t))
        return t

    sy = nodes(n_span)
    sx = nodes(n_chord)
    y = sy.view(1, -1, 1) * span.view(batch, 1, 1)
    x = sx.view(1, 1, -1) * chord.view(batch, 1, 1)
    ns1, nc1 = n_span + 1, n_chord + 1
    xg = x.expand(batch, ns1, nc1)
    yg = y.expand(batch, ns1, nc1)
    zg = torch.zeros(batch, ns1, nc1, device=device, dtype=dtype)
    return torch.stack([xg, yg, zg], dim=-1)


def _grid(span=8.0, chord=1.0, n_span=8, n_chord=6, dtype=F64, spacing="cosine"):
    return rectangular_wing_grid(
        span=torch.tensor([span], dtype=dtype),
        chord=torch.tensor([chord], dtype=dtype),
        n_span=n_span,
        n_chord=n_chord,
        spacing=spacing,
    )


def _solve(grid, alpha=5.0, velocity=10.0, **kw):
    b = grid.shape[0]
    dtype = grid.dtype
    return solve_vlm(
        grid,
        velocity=torch.full((b,), velocity, dtype=dtype),
        alpha_deg=torch.full((b,), alpha, dtype=dtype),
        **kw,
    )


# --------------------------------------------------------------------------- #
# Parity vs aerosandbox                                                        #
# --------------------------------------------------------------------------- #
def test_asb_parity_rectangular_wing():
    asb = pytest.importorskip("aerosandbox")

    span, chord, n_span, n_chord, v, alpha = 8.0, 1.0, 8, 6, 10.0, 5.0

    af = asb.Airfoil("naca0012")  # symmetric -> zero camber line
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
    vlm = asb.VortexLatticeMethod(
        airplane=airplane,
        op_point=op,
        spanwise_resolution=n_span,
        chordwise_resolution=n_chord,
    )
    ref = vlm.run()
    rho = float(op.atmosphere.density())

    out = _solve(
        _grid(span, chord, n_span, n_chord),
        alpha=alpha,
        velocity=v,
        rho=rho,
        s_ref=span * chord,
        c_ref=chord,
        b_ref=span,
    )

    assert abs(float(out["CL"][0]) - ref["CL"]) < 1e-9
    assert abs(float(out["CD"][0]) - ref["CD"]) < 1e-9
    assert abs(float(out["CM"][0]) - ref["Cm"]) < 1e-9

    import numpy as np

    g_ref = np.asarray(vlm.vortex_strengths)
    g_torch = out["gamma"][0].numpy()
    assert g_ref.shape == g_torch.shape
    assert np.abs(g_ref - g_torch).max() < 1e-10


# --------------------------------------------------------------------------- #
# Physical sanity                                                              #
# --------------------------------------------------------------------------- #
def test_zero_lift_at_zero_alpha_flat_wing():
    out = _solve(_grid(), alpha=0.0)
    assert abs(float(out["CL"][0])) < 1e-9
    assert abs(float(out["CD"][0])) < 1e-9


def test_lift_antisymmetric_in_alpha():
    cl_pos = float(_solve(_grid(), alpha=5.0)["CL"][0])
    cl_neg = float(_solve(_grid(), alpha=-5.0)["CL"][0])
    assert cl_pos > 0
    assert abs(cl_pos + cl_neg) < 1e-9  # CL(+a) == -CL(-a)


def test_induced_drag_positive_when_lifting():
    out = _solve(_grid(), alpha=6.0)
    cl, cd = float(out["CL"][0]), float(out["CD"][0])
    assert cd > 0
    # Induced drag is the right order: CD ~ CL^2 / (pi AR), AR=8.
    cdi_ideal = cl**2 / (torch.pi * 8.0)
    assert 0.5 * cdi_ideal < cd < 2.0 * cdi_ideal


def test_higher_aspect_ratio_raises_lift_slope():
    # Same area, different AR: slope should increase with AR.
    def slope(span, chord):
        grid = _grid(span, chord, n_span=10, n_chord=6)
        cl = float(
            _solve(grid, alpha=4.0, s_ref=span * chord, c_ref=chord, b_ref=span)["CL"][
                0
            ]
        )
        return cl / 4.0

    low_ar = slope(4.0, 2.0)  # AR = 2
    high_ar = slope(16.0, 0.5)  # AR = 32
    assert high_ar > low_ar


# --------------------------------------------------------------------------- #
# Strict batching                                                              #
# --------------------------------------------------------------------------- #
def test_batched_matches_per_case_loop():
    alphas = [-4.0, 0.0, 4.0, 9.0]
    span, chord, n_span, n_chord = 8.0, 1.0, 8, 6

    grid_b = rectangular_wing_grid(
        span=torch.full((len(alphas),), span, dtype=F64),
        chord=torch.full((len(alphas),), chord, dtype=F64),
        n_span=n_span,
        n_chord=n_chord,
    )
    out_b = solve_vlm(
        grid_b,
        velocity=torch.full((len(alphas),), 10.0, dtype=F64),
        alpha_deg=torch.tensor(alphas, dtype=F64),
        s_ref=span * chord,
        c_ref=chord,
        b_ref=span,
    )

    for i, a in enumerate(alphas):
        out_s = _solve(
            _grid(span, chord, n_span, n_chord),
            alpha=a,
            s_ref=span * chord,
            c_ref=chord,
            b_ref=span,
        )
        assert abs(float(out_b["CL"][i]) - float(out_s["CL"][0])) < 1e-10
        assert abs(float(out_b["CD"][i]) - float(out_s["CD"][0])) < 1e-10


def test_bad_grid_shape_raises():
    with pytest.raises(ValueError, match="grid must be"):
        solve_vlm(
            torch.zeros(1, 5, 3, dtype=F64),  # missing a dim
            velocity=torch.tensor([10.0], dtype=F64),
            alpha_deg=torch.tensor([5.0], dtype=F64),
        )


def test_batch_size_mismatch_raises():
    grid = _grid()  # batch = 1
    with pytest.raises(ValueError, match="velocity"):
        solve_vlm(
            grid,
            velocity=torch.tensor([10.0, 10.0], dtype=F64),  # batch = 2
            alpha_deg=torch.tensor([5.0], dtype=F64),
        )


# --------------------------------------------------------------------------- #
# Autograd                                                                     #
# --------------------------------------------------------------------------- #
def test_grad_cl_wrt_alpha_matches_finite_difference():
    grid = _grid(n_span=6, n_chord=4)
    alpha = torch.tensor([5.0], dtype=F64, requires_grad=True)
    out = solve_vlm(
        grid,
        velocity=torch.tensor([10.0], dtype=F64),
        alpha_deg=alpha,
        s_ref=8.0,
        c_ref=1.0,
        b_ref=8.0,
    )
    (g_auto,) = torch.autograd.grad(out["CL"][0], alpha)

    eps = 1e-4
    with torch.no_grad():
        cl_p = float(
            _solve(grid, alpha=5.0 + eps, s_ref=8.0, c_ref=1.0, b_ref=8.0)["CL"][0]
        )
        cl_m = float(
            _solve(grid, alpha=5.0 - eps, s_ref=8.0, c_ref=1.0, b_ref=8.0)["CL"][0]
        )
    g_fd = (cl_p - cl_m) / (2 * eps)

    assert abs(float(g_auto) - g_fd) < 1e-4


def test_grad_flows_to_geometry():
    span = torch.tensor([8.0], dtype=F64, requires_grad=True)
    chord = torch.tensor([1.0], dtype=F64)
    grid = rectangular_wing_grid(span, chord, n_span=6, n_chord=4)
    out = solve_vlm(
        grid,
        velocity=torch.tensor([10.0], dtype=F64),
        alpha_deg=torch.tensor([5.0], dtype=F64),
        s_ref=8.0,
        c_ref=1.0,
        b_ref=8.0,
    )
    (g_span,) = torch.autograd.grad(out["CL"][0], span)
    assert torch.isfinite(g_span).all()
    assert float(g_span) > 0  # more span (AR) -> more lift


# --------------------------------------------------------------------------- #
# Precision                                                                    #
# --------------------------------------------------------------------------- #
def test_fp32_agrees_with_fp64():
    out64 = _solve(_grid(dtype=F64), alpha=5.0, s_ref=8.0, c_ref=1.0, b_ref=8.0)
    out32 = _solve(
        _grid(dtype=torch.float32), alpha=5.0, s_ref=8.0, c_ref=1.0, b_ref=8.0
    )
    assert abs(float(out64["CL"][0]) - float(out32["CL"][0])) < 1e-4
