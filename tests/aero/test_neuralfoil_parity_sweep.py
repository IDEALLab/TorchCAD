"""Broad parity sweep: TorchCAD's NeuralFoil port vs upstream numpy NF.

Goes beyond the 4-point sanity check in `test_neuralfoil_api.py` by sweeping a
grid of (airfoil, alpha, Re, n_crit, xtr) combinations and asserting all 198
output fields agree to within `PARITY_ATOL`.

Usage:
    python -m pytest tests/aero/test_neuralfoil_parity_sweep.py -v
"""

import itertools
import os
import sys
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import neuralfoil as upstream_nf
import numpy as np
import pytest
import torch

from torchcad.extralib.aero import predict_aero

# fp32 vs fp64 (upstream) noise. Some BL fields (notably upper_bl_H_0 near the
# leading edge) sit in the 10–30 range and pick up ~3e-5 absolute drift while
# staying at ~1e-6 relative — that's just fp32 precision. We pass if either the
# relative diff is below `PARITY_RTOL` or the absolute diff is below `PARITY_ATOL`.
PARITY_RTOL = 1e-5
PARITY_ATOL = 1e-6


# Three representative Kulfan signatures — symmetric, mildly cambered, and
# strongly cambered with non-zero LE / TE.
AIRFOILS: list[dict] = [
    {
        "name": "naca0012_like",
        "upper": [0.180, 0.182, 0.180, 0.170, 0.155, 0.135, 0.110, 0.080],
        "lower": [-0.180, -0.182, -0.180, -0.170, -0.155, -0.135, -0.110, -0.080],
        "le_weight": 0.0,
        "te_thickness": 0.0,
    },
    {
        "name": "cambered_mild",
        "upper": [0.10, 0.15, 0.17, 0.16, 0.14, 0.12, 0.10, 0.08],
        "lower": [-0.10, -0.12, -0.10, -0.08, -0.06, -0.04, -0.02, 0.00],
        "le_weight": 0.05,
        "te_thickness": 0.001,
    },
    {
        "name": "cambered_strong",
        "upper": [0.12, 0.20, 0.22, 0.20, 0.16, 0.13, 0.10, 0.07],
        "lower": [-0.05, -0.03, -0.01, 0.01, 0.03, 0.04, 0.03, 0.02],
        "le_weight": -0.03,
        "te_thickness": 0.002,
    },
]

ALPHAS = [-4.0, 0.0, 4.0, 9.0]
REYNOLDS = [5.0e5, 3.0e6, 1.0e7]
N_CRITS = [9.0, 11.0]
XTRS = [(1.0, 1.0), (0.5, 0.7)]


def _grid_cases() -> list[tuple]:
    """Cartesian product of airfoil × α × Re × n_crit × xtr."""
    cases: list[tuple] = []
    for foil, alpha, re, n_crit, (xtr_u, xtr_l) in itertools.product(
        AIRFOILS, ALPHAS, REYNOLDS, N_CRITS, XTRS
    ):
        cases.append((foil, alpha, re, n_crit, xtr_u, xtr_l))
    return cases


def _upstream(foil, alpha, re, n_crit, xtr_u, xtr_l):
    return upstream_nf.get_aero_from_kulfan_parameters(
        kulfan_parameters={
            "upper_weights": np.asarray(foil["upper"], dtype=np.float64),
            "lower_weights": np.asarray(foil["lower"], dtype=np.float64),
            "leading_edge_weight": foil["le_weight"],
            "TE_thickness": foil["te_thickness"],
        },
        alpha=alpha,
        Re=re,
        n_crit=n_crit,
        xtr_upper=xtr_u,
        xtr_lower=xtr_l,
        model_size="xlarge",
    )


def _ours(foil, alpha, re, n_crit, xtr_u, xtr_l):
    kulfan = {
        "upper_weights": torch.tensor([foil["upper"]], dtype=torch.float32),
        "lower_weights": torch.tensor([foil["lower"]], dtype=torch.float32),
        "leading_edge_weight": torch.tensor([foil["le_weight"]], dtype=torch.float32),
        "TE_thickness": torch.tensor([foil["te_thickness"]], dtype=torch.float32),
    }
    return predict_aero(
        kulfan,
        alpha=torch.tensor([alpha], dtype=torch.float32),
        Re=torch.tensor([re], dtype=torch.float32),
        n_crit=n_crit,
        xtr_upper=xtr_u,
        xtr_lower=xtr_l,
    )


@pytest.mark.parametrize(
    "foil,alpha,re,n_crit,xtr_u,xtr_l",
    _grid_cases(),
    ids=[
        f"{f['name']}-a{alpha:+.0f}-Re{re:.0e}-nc{nc:.0f}-x{xu:.1f}{xl:.1f}"
        for f, alpha, re, nc, xu, xl in _grid_cases()
    ],
)
def test_parity_full_grid(foil, alpha, re, n_crit, xtr_u, xtr_l):
    expected = _upstream(foil, alpha, re, n_crit, xtr_u, xtr_l)
    actual = _ours(foil, alpha, re, n_crit, xtr_u, xtr_l)

    assert set(actual.keys()) == set(expected.keys())

    worst_key = ""
    worst_abs = 0.0
    worst_rel = 0.0
    for key, ref_arr in expected.items():
        ours = actual[key].detach().cpu().numpy().reshape(-1)
        ref = np.asarray(ref_arr).reshape(-1)
        abs_diff = np.abs(ours - ref).max()
        rel_diff = (np.abs(ours - ref) / (np.abs(ref) + 1e-30)).max()
        # Pass field if either abs is small or rel is small.
        if (
            not (abs_diff < PARITY_ATOL or rel_diff < PARITY_RTOL)
            and rel_diff > worst_rel
        ):
            worst_key = key
            worst_abs = abs_diff
            worst_rel = rel_diff
    assert worst_key == "", (
        f"worst field={worst_key}: abs={worst_abs:.3e} rel={worst_rel:.3e} "
        f"(thresholds rtol={PARITY_RTOL:.0e}, atol={PARITY_ATOL:.0e})"
    )


def test_batched_parity_matches_single_calls():
    """Batched predict_aero output equals stacking single-call outputs."""
    foils = AIRFOILS
    alphas = [-2.0, 2.0, 6.0]
    re_val = 2.0e6

    # Single calls
    single_results = []
    for foil, alpha in zip(foils, alphas, strict=True):
        single_results.append(_ours(foil, alpha, re_val, 9.0, 1.0, 1.0))

    # Batched call
    batch = len(foils)
    kulfan_batched = {
        "upper_weights": torch.tensor([f["upper"] for f in foils], dtype=torch.float32),
        "lower_weights": torch.tensor([f["lower"] for f in foils], dtype=torch.float32),
        "leading_edge_weight": torch.tensor(
            [f["le_weight"] for f in foils], dtype=torch.float32
        ),
        "TE_thickness": torch.tensor(
            [f["te_thickness"] for f in foils], dtype=torch.float32
        ),
    }
    batched = predict_aero(
        kulfan_batched,
        alpha=torch.tensor(alphas, dtype=torch.float32),
        Re=torch.full((batch,), re_val, dtype=torch.float32),
    )

    for key in batched:
        for i in range(batch):
            assert torch.allclose(
                batched[key][i : i + 1], single_results[i][key], atol=1e-6
            ), f"row {i}, key {key}"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
