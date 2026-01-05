"""Tests for the camber_grid bridge from trapezoidal_cst_wing to solve_vlm.

camber_grid samples the wing's mean-camber surface at a span-by-chord corner
grid in aerosandbox/VLM axes (x downstream, j=0 leading edge), which solve_vlm
consumes directly. This is the inviscid-only step: no NeuralFoil coupling.

Run with: python -m pytest tests/aero/test_vlm_wing_bridge.py -v
"""

import math
import os
import sys
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pytest
import torch

from torchcad.extralib.aero import camber_grid, cst_airfoil_2d, trapezoidal_cst_wing
from torchcad.extralib.aero.aerosandbox.aerodynamics.aero_3D.vortex_lattice_method import (
    solve_vlm,
)

F64 = torch.float64


def _t(x: float) -> torch.Tensor:
    return torch.tensor([[float(x)]], dtype=F64)


def _sym_airfoil(thickness_weight: float = 0.15):
    """Symmetric airfoil (zero camber line)."""
    w = torch.full((1, 8), thickness_weight, dtype=F64)
    return cst_airfoil_2d(
        upper_weights=w,
        lower_weights=-w,
        leading_edge_weight=torch.zeros(1, 1, dtype=F64),
        te_thickness=torch.zeros(1, 1, dtype=F64),
        center=torch.zeros(1, 2, dtype=F64),
        plane="xz",
    )


def _cambered_airfoil():
    """Positive-camber airfoil: upper above the chord more than the lower below."""
    return cst_airfoil_2d(
        upper_weights=torch.full((1, 8), 0.2, dtype=F64),
        lower_weights=torch.full((1, 8), -0.05, dtype=F64),
        leading_edge_weight=torch.zeros(1, 1, dtype=F64),
        te_thickness=torch.zeros(1, 1, dtype=F64),
        center=torch.zeros(1, 2, dtype=F64),
        plane="xz",
    )


def _cl(grid: torch.Tensor, alpha_deg: float) -> float:
    out = solve_vlm(
        grid,
        velocity=torch.tensor([10.0], dtype=F64),
        alpha_deg=torch.tensor([alpha_deg], dtype=F64),
    )
    return out["CL"][0].item()


def test_camber_grid_shape_and_finite():
    af = _sym_airfoil()
    wing = trapezoidal_cst_wing(
        af,
        af,
        root_chord=_t(1.0),
        tip_chord=_t(0.6),
        span=_t(5.0),
        sweep_c4_deg=_t(15.0),
        dihedral_deg=_t(4.0),
        twist_tip_deg=_t(-3.0),
    )
    grid = camber_grid(wing, n_span=12, n_chord=6)
    assert grid.shape == (1, 13, 7, 3)
    assert torch.isfinite(grid).all()


def test_symmetric_wing_camber_is_flat():
    af = _sym_airfoil()
    c_root = 1.0
    wing = trapezoidal_cst_wing(
        af, af, root_chord=_t(c_root), tip_chord=_t(0.5), span=_t(4.0)
    )
    grid = camber_grid(wing, n_span=8, n_chord=6)
    # Symmetric airfoil, no twist/dihedral -> the camber line is flat in z.
    assert grid[..., 2].abs().max().item() < 1e-9
    # j=0 is the LE; in aerosandbox axes (x downstream) the root LE sits a
    # quarter-chord forward of the c/4 at the origin, i.e. x = -0.25*c_root.
    assert abs(grid[0, 0, 0, 0].item() - (-0.25 * c_root)) < 1e-9
    # The TE (j=-1) is downstream (+x) of the LE.
    assert grid[0, 0, -1, 0].item() > grid[0, 0, 0, 0].item()
    # Span runs from 0 (root) to span (tip).
    assert abs(grid[0, 0, 0, 1].item()) < 1e-9
    assert abs(grid[0, -1, 0, 1].item() - 4.0) < 1e-9


def test_camber_points_lie_inside_the_sdf():
    """The mean-camber surface is interior to the airfoil body, so an interior
    grid corner (mapped back to wing axes by negating x) reads negative."""
    af = _sym_airfoil(thickness_weight=0.2)
    wing = trapezoidal_cst_wing(
        af, af, root_chord=_t(1.0), tip_chord=_t(1.0), span=_t(4.0)
    )
    grid = camber_grid(wing, n_span=6, n_chord=6)
    gx, gy, gz = grid[0, 3, 3].tolist()  # mid-span, mid-chord
    sdf = wing(torch.tensor([[-gx, gy, gz]], dtype=F64))
    assert sdf.item() < 0.0


def test_rectangular_cst_wing_lift_slope():
    af = _sym_airfoil()
    span, chord = 8.0, 1.0
    wing = trapezoidal_cst_wing(
        af, af, root_chord=_t(chord), tip_chord=_t(chord), span=_t(span)
    )
    grid = camber_grid(wing, n_span=10, n_chord=6)
    assert abs(_cl(grid, 0.0)) < 1e-9  # symmetric flat wing -> no lift at a=0
    cl5 = _cl(grid, 5.0)
    assert cl5 > 0
    assert abs(cl5 + _cl(grid, -5.0)) < 1e-9  # antisymmetric in alpha
    # Lifting-line slope a = 2*pi*AR/(AR+2) per rad, AR = span/chord = 8.
    ar = span / chord
    cl5_ll = (2 * math.pi * ar / (ar + 2)) * math.radians(5.0)
    assert 0.7 * cl5_ll < cl5 < 1.2 * cl5_ll


def test_cambered_wing_lifts_at_zero_alpha():
    af = _cambered_airfoil()
    wing = trapezoidal_cst_wing(
        af, af, root_chord=_t(1.0), tip_chord=_t(1.0), span=_t(8.0)
    )
    grid = camber_grid(wing, n_span=10, n_chord=8)
    assert _cl(grid, 0.0) > 0  # positive camber lifts at zero incidence


def test_camber_grid_requires_wing():
    af = _sym_airfoil()  # a cst_airfoil_2d has cst_params but not wing_params
    with pytest.raises(ValueError, match="wing_params"):
        camber_grid(af, n_span=4, n_chord=4)
