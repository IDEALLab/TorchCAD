"""
Tests for cst_airfoil_2d aerospace primitive.

Run with: python -m pytest tests/aero/test_cst_airfoil_2d.py -v

Parity strategy: AeroSandbox does not expose a "distance to CST airfoil"
function, only the analytic contour via get_kulfan_coordinates. So parity
here means: for the same 18 CST parameters, our SDF must agree with
AeroSandbox's analytic contour. We verify this by querying our SDF at
AeroSandbox's contour points and asserting the result is ~0.

Tolerance is set to 5e-3, dominated by Newton residual in the high-LE-
curvature region of thick airfoils after 5 Newton iterations (the
configured budget). Loosening below this would risk hiding genuine CST
math regressions; tightening would require more Newton iters or a denser
LE-biased warm-start grid.
"""

import os
import sys
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import aerosandbox as asb
import numpy as np
import pytest
import torch
from aerosandbox.geometry.airfoil.airfoil_families import (
    get_kulfan_coordinates,
)

from torchcad.extralib.aero import cst_airfoil_2d
from torchcad.extralib.aero.cst import (
    _N_WARMUP_SAMPLES,
    _bernstein_coeffs,
    _make_search_grid,
    cst_signed_distance_varying,
)

# Tolerance for "SDF ~ 0 on AeroSandbox's contour" — see module docstring.
ZERO_LEVEL_TOL = 5e-3

# Tolerance for "batched call equals stacked individual calls".
BATCH_CONSISTENCY_TOL = 1e-6

# Tolerance for finite-difference gradient check (loose because finite-diff
# itself has discretization error and the SDF involves a Newton solve).
FD_GRAD_REL_TOL = 5e-2


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _kulfan_params_from_naca(
    naca_name: str, dtype: torch.dtype = torch.float32
) -> dict:
    """Get canonical Kulfan CST fit for a NACA airfoil from AeroSandbox."""
    af = asb.Airfoil(f"naca{naca_name}").to_kulfan_airfoil(n_weights_per_side=8)
    return {
        "upper_weights": torch.as_tensor(af.upper_weights, dtype=dtype).unsqueeze(0),
        "lower_weights": torch.as_tensor(af.lower_weights, dtype=dtype).unsqueeze(0),
        "leading_edge_weight": torch.tensor(
            [[float(af.leading_edge_weight)]], dtype=dtype
        ),
        "te_thickness": torch.tensor([[float(af.TE_thickness)]], dtype=dtype),
        # AeroSandbox raw arrays kept for downstream get_kulfan_coordinates calls.
        "_asb_upper": af.upper_weights,
        "_asb_lower": af.lower_weights,
        "_asb_le": af.leading_edge_weight,
        "_asb_te": af.TE_thickness,
    }


def _build_shape(params: dict, plane: str = "xy"):
    return cst_airfoil_2d(
        upper_weights=params["upper_weights"],
        lower_weights=params["lower_weights"],
        leading_edge_weight=params["leading_edge_weight"],
        te_thickness=params["te_thickness"],
        center=torch.zeros(
            params["upper_weights"].shape[0], 2, dtype=params["upper_weights"].dtype
        ),
        plane=plane,
    )


def _asb_contour_points(params: dict, n_per_side: int = 100) -> torch.Tensor:
    """Return [M, 3] tensor of 3D contour points (z=0), using AeroSandbox.

    AeroSandbox returns Selig coordinates with x in [0, 1] (LE at x=0, TE at
    x=+1). Our cst_airfoil_2d uses the aerospace convention where +chord is
    the direction of flight, so the contour world-x is in [-1, 0]. We negate
    the x of AeroSandbox's coordinates to align the two.
    """
    coords = np.asarray(
        get_kulfan_coordinates(
            lower_weights=params["_asb_lower"],
            upper_weights=params["_asb_upper"],
            leading_edge_weight=params["_asb_le"],
            TE_thickness=params["_asb_te"],
            n_points_per_side=n_per_side,
        ),
        dtype=np.float32,
    )
    pts = torch.zeros(len(coords), 3, dtype=torch.float32)
    pts[:, 0] = -torch.as_tensor(coords[:, 0])  # x flip for aero convention
    pts[:, 1] = torch.as_tensor(coords[:, 1])
    return pts


# ---------------------------------------------------------------------------
# Test 2: Stress cases (sharp TE, blunt TE, LEM active)
# ---------------------------------------------------------------------------


def _stress_params(case: str) -> dict:
    """Hand-tuned CST parameter sets exercising TE/LEM edge cases."""
    if case == "sharp_te":
        # NACA 0012-like with te_thickness exactly 0
        base = _kulfan_params_from_naca("0012")
        base["te_thickness"] = torch.tensor([[0.0]], dtype=torch.float32)
        base["_asb_te"] = 0.0
        return base
    if case == "blunt_te":
        # NACA 0012-like with very blunt te_thickness
        base = _kulfan_params_from_naca("0012")
        base["te_thickness"] = torch.tensor([[0.05]], dtype=torch.float32)
        base["_asb_te"] = 0.05
        return base
    if case == "lem_active":
        # Same as NACA 0012 base but with strong LEM term
        base = _kulfan_params_from_naca("0012")
        base["leading_edge_weight"] = torch.tensor([[0.1]], dtype=torch.float32)
        base["_asb_le"] = 0.1
        return base
    raise ValueError(f"unknown stress case: {case}")


@pytest.mark.parametrize("case", ["sharp_te", "blunt_te", "lem_active"])
def test_zero_level_set_parity_stress(case: str):
    """Verify SDF ~ 0 on contour for TE/LEM edge cases."""
    params = _stress_params(case)
    shape = _build_shape(params)
    pts = _asb_contour_points(params, n_per_side=100)

    sdf = shape(pts).squeeze(0)
    max_err = sdf.abs().max().item()
    assert max_err < ZERO_LEVEL_TOL, (
        f"stress case '{case}': max |sdf| on contour = {max_err:.3e}, "
        f"exceeds tolerance {ZERO_LEVEL_TOL:.0e}"
    )


# ---------------------------------------------------------------------------
# Test 3: Sign correctness (inside negative, outside positive)
# ---------------------------------------------------------------------------


def test_sign_inside_outside_naca_0012():
    """Sign convention: inside the airfoil = negative SDF, outside = positive."""
    params = _kulfan_params_from_naca("0012")
    shape = _build_shape(params)

    # Convention: LE at x=0, TE at x=-1 (chord runs in -x; +x is flight dir).
    pts = torch.tensor(
        [
            [-0.5, 0.0, 0.0],  # mid-chord centerline (between LE and TE) — inside
            [+0.5, 0.0, 0.0],  # ahead of LE (in flight direction) — outside (~0.5)
            [-1.5, 0.0, 0.0],  # behind TE — outside (~0.5)
            [-0.5, 1.0, 0.0],  # far above mid-chord — outside
            [-0.5, -1.0, 0.0],  # far below mid-chord — outside
        ],
        dtype=torch.float32,
    )
    d = shape(pts).squeeze(0)
    assert d[0].item() < 0, "mid-chord centerline should be inside"
    assert d[1].item() > 0, "ahead of LE should be outside"
    assert d[2].item() > 0, "behind TE should be outside"
    assert d[3].item() > 0, "far above should be outside"
    assert d[4].item() > 0, "far below should be outside"
    # Sanity on magnitude
    assert abs(d[1].item() - 0.5) < 1e-3
    assert abs(d[2].item() - 0.5) < 1e-3


# ---------------------------------------------------------------------------
# Test 4: Batching consistency (batched == stacked individual calls)
# ---------------------------------------------------------------------------


def test_batching_consistency():
    """A batched-2 call must give the same answer as two individual calls."""
    p1 = _kulfan_params_from_naca("0012")
    p2 = _kulfan_params_from_naca("2412")

    upper = torch.cat([p1["upper_weights"], p2["upper_weights"]], dim=0)
    lower = torch.cat([p1["lower_weights"], p2["lower_weights"]], dim=0)
    le_w = torch.cat([p1["leading_edge_weight"], p2["leading_edge_weight"]], dim=0)
    te = torch.cat([p1["te_thickness"], p2["te_thickness"]], dim=0)
    center = torch.zeros(2, 2)
    shape_batched = cst_airfoil_2d(
        upper_weights=upper,
        lower_weights=lower,
        leading_edge_weight=le_w,
        te_thickness=te,
        center=center,
        plane="xy",
    )

    pts = torch.tensor(
        [[-0.5, 0.0, 0.0], [-0.3, 0.05, 0.0], [-0.8, -0.03, 0.0]],
        dtype=torch.float32,
    )
    d_batched = shape_batched(pts)  # [2, 3]

    d_1 = _build_shape(p1)(pts).squeeze(0)
    d_2 = _build_shape(p2)(pts).squeeze(0)
    assert torch.allclose(d_batched[0], d_1, atol=BATCH_CONSISTENCY_TOL)
    assert torch.allclose(d_batched[1], d_2, atol=BATCH_CONSISTENCY_TOL)


# ---------------------------------------------------------------------------
# Test 5: Differentiability — autograd vs finite differences
# ---------------------------------------------------------------------------


def test_gradient_finite_diff():
    """Autograd grad of SDF w.r.t. upper_weights matches finite differences.

    Verifies the Danskin/envelope-theorem detour gives correct parameter
    gradients (i.e., the Newton solve is correctly outside the autograd tape).
    """
    params = _kulfan_params_from_naca("0012", dtype=torch.float64)

    upper = params["upper_weights"].clone().requires_grad_(True)
    lower = params["lower_weights"]
    le_w = params["leading_edge_weight"]
    te = params["te_thickness"]
    center = torch.zeros(1, 2, dtype=torch.float64)
    # Query a point just above the upper surface (outside, finite gradient).
    # x is negated for the aerospace flight-direction convention.
    pts = torch.tensor([[-0.5, 0.07, 0.0]], dtype=torch.float64)

    def evaluate(upper_w):
        shape = cst_airfoil_2d(
            upper_weights=upper_w,
            lower_weights=lower,
            leading_edge_weight=le_w,
            te_thickness=te,
            center=center,
            plane="xy",
        )
        return shape(pts).squeeze()

    out = evaluate(upper)
    out.backward()
    grad_auto = upper.grad.clone()

    eps = 1e-5
    grad_fd = torch.zeros_like(upper)
    for i in range(upper.shape[1]):
        up = upper.detach().clone()
        up[0, i] += eps
        um = upper.detach().clone()
        um[0, i] -= eps
        grad_fd[0, i] = (evaluate(up).item() - evaluate(um).item()) / (2 * eps)

    # Compare in relative terms (some elements may be small)
    denom = grad_fd.abs().max().clamp(min=1e-8)
    rel_err = (grad_auto - grad_fd).abs().max() / denom
    assert rel_err.item() < FD_GRAD_REL_TOL, (
        f"grad mismatch: max rel err = {rel_err.item():.3e}, "
        f"auto={grad_auto.squeeze().tolist()}, fd={grad_fd.squeeze().tolist()}"
    )


# ---------------------------------------------------------------------------
# Test 6: YAML load + dispatch smoke
# ---------------------------------------------------------------------------


def test_varying_distance_reduces_to_shared():
    """cst_signed_distance_varying with constant weights across all N queries
    must reproduce cst_airfoil_2d's SDF exactly. This validates the per-query
    driver (used by the morphing wing) against the parity-tested shared path.
    """
    params = _kulfan_params_from_naca("2412")
    shape = _build_shape(params)

    # Query points (3D); cst_airfoil_2d maps these into the curve frame.
    pts = torch.tensor(
        [
            [
                [-0.5, 0.0, 0.0],
                [-0.3, 0.05, 0.0],
                [-0.8, -0.03, 0.0],
                [+0.5, 0.0, 0.0],  # ahead of LE, outside
                [-0.25, 0.06, 0.0],
            ]
        ],
        dtype=torch.float32,
    )
    d_shared = shape(pts)  # [1, 5]

    # Replicate cst_airfoil_2d's curve-frame mapping (center=0, plane xy):
    # p_chord = -(x), p_thick = y.
    p_chord = -pts[..., 0]  # [1, 5]
    p_thick = pts[..., 1]
    n = p_chord.shape[1]
    binom = _bernstein_coeffs(torch.device("cpu"), torch.float32)
    s_grid = _make_search_grid(_N_WARMUP_SAMPLES, torch.device("cpu"), torch.float32)

    def broadcast_w(w):  # [B, K] -> [B, N, K]
        return w.unsqueeze(1).expand(-1, n, -1)

    d_varying = cst_signed_distance_varying(
        p_chord,
        p_thick,
        broadcast_w(params["upper_weights"]),
        broadcast_w(params["lower_weights"]),
        broadcast_w(params["leading_edge_weight"]),
        broadcast_w(params["te_thickness"]),
        binom,
        s_grid,
    )  # [1, 5]
    assert torch.allclose(d_varying, d_shared, atol=BATCH_CONSISTENCY_TOL), (
        f"per-query vs shared mismatch: varying={d_varying.tolist()}, "
        f"shared={d_shared.tolist()}"
    )


def test_varying_distance_blends_root_to_tip():
    """With genuinely different per-query weights, the morphed airfoil at an
    intermediate station sits between the root and tip airfoils."""
    root = _kulfan_params_from_naca("0024")  # thick
    tip = _kulfan_params_from_naca("0008")  # thin
    binom = _bernstein_coeffs(torch.device("cpu"), torch.float32)
    s_grid = _make_search_grid(_N_WARMUP_SAMPLES, torch.device("cpu"), torch.float32)

    # Three queries at the SAME point but with weights = root, 50/50 blend, tip.
    p_chord = torch.tensor([[0.5, 0.5, 0.5]])
    p_thick = torch.tensor([[0.08, 0.08, 0.08]])  # above thin, near thick surface

    def blend(a, b, w):
        return (1 - w) * a + w * b

    ws = [0.0, 0.5, 1.0]
    up = torch.stack(
        [blend(root["upper_weights"], tip["upper_weights"], w)[0] for w in ws]
    ).unsqueeze(0)
    lo = torch.stack(
        [blend(root["lower_weights"], tip["lower_weights"], w)[0] for w in ws]
    ).unsqueeze(0)
    le = torch.stack(
        [
            blend(root["leading_edge_weight"], tip["leading_edge_weight"], w)[0]
            for w in ws
        ]
    ).unsqueeze(0)
    te = torch.stack(
        [blend(root["te_thickness"], tip["te_thickness"], w)[0] for w in ws]
    ).unsqueeze(0)

    d = cst_signed_distance_varying(p_chord, p_thick, up, lo, le, te, binom, s_grid)[0]
    # Thick root contains/clears the point differently than the thin tip; the
    # blend must lie monotonically between the two endpoints' distances.
    assert (d[0] <= d[1] <= d[2]) or (d[0] >= d[1] >= d[2]), d.tolist()


def test_yaml_load_smoke():
    """YAML file loads via CADProgram and the loaded shape evaluates."""
    from torchcad import CADProgram

    yaml_path = (
        Path(__file__).parent.parent.parent
        / "tests"
        / "programs"
        / "aero"
        / "yaml"
        / "cst_airfoil_2d.yaml"
    )
    prog = CADProgram.load_from_yaml(yaml_path)
    # Convention: LE at x=0, TE at x=-1 (chord runs in -x). Note the YAML
    # uses plane='xz', so the "thickness" axis is z; we keep z=0 here and
    # rely on the airfoil's plane handling for the SDF.
    pts = torch.tensor([[-0.5, 0.0, 0.0], [+0.5, 0.0, 0.0]], dtype=torch.float32)
    d = prog(pts)
    assert d.shape == (1, 2)
    assert d[0, 0].item() < 0, "mid-chord centerline inside"
    assert d[0, 1].item() > 0, "ahead of LE outside"
