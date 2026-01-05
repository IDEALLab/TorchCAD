"""Smoke tests for the NF forward pass.

Validates shape / finiteness / autograd flow / batching, plus the α-symmetry
property that input-flipping leaves all post-fusion globals invariant (CL/CM
have signs corrected by `_unflip_outputs`; CD, conf, Xtrs are flip-invariant).

Usage:
    python -m pytest tests/aero/test_neuralfoil_forward.py -v
"""

import os
import sys
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pytest
import torch

from torchcad.extralib.aero.neuralfoil._weights import (
    _load_distribution_stats,
    _load_weights,
)
from torchcad.extralib.aero.neuralfoil.main import (
    N_INPUTS,
    N_OUTPUTS,
    _flip_inputs,
    _forward,
    _input_features,
)


def _zero_kulfan(batch: int = 1) -> dict[str, torch.Tensor]:
    """Symmetric flat-plate Kulfan params (all-zero weights, zero LE/TE)."""
    return {
        "upper_weights": torch.zeros(batch, 8),
        "lower_weights": torch.zeros(batch, 8),
        "leading_edge_weight": torch.zeros(batch),
        "TE_thickness": torch.zeros(batch),
    }


def _default_flow(batch: int = 1) -> dict[str, torch.Tensor]:
    return {
        "alpha_deg": torch.full((batch,), 3.0),
        "re": torch.full((batch,), 1.0e6),
        "n_crit": torch.full((batch,), 9.0),
        "xtr_upper": torch.full((batch,), 1.0),
        "xtr_lower": torch.full((batch,), 1.0),
    }


def test_input_features_shape_and_ordering():
    k = _zero_kulfan(2)
    f = _default_flow(2)
    x = _input_features(
        k["upper_weights"],
        k["lower_weights"],
        k["leading_edge_weight"],
        k["TE_thickness"],
        f["alpha_deg"],
        f["re"],
        f["n_crit"],
        f["xtr_upper"],
        f["xtr_lower"],
    )
    assert x.shape == (2, N_INPUTS)
    # All Kulfan slots are zero; LE = 0; TE * 50 = 0
    assert torch.allclose(x[:, :17], torch.zeros(2, 17))
    # Channel 22 = (n_crit - 9) / 4.5 = 0 at n_crit=9
    assert torch.allclose(x[:, 22], torch.zeros(2))
    # Channel 23, 24 = xtr_upper, xtr_lower = 1.0
    assert torch.allclose(x[:, 23], torch.ones(2))
    assert torch.allclose(x[:, 24], torch.ones(2))


def test_flip_inputs_involution():
    # Flipping twice should return the original tensor exactly.
    x = torch.randn(4, N_INPUTS)
    assert torch.allclose(_flip_inputs(_flip_inputs(x)), x)


def test_forward_shape_and_finite():
    weights = _load_weights(model_size="xlarge")
    stats = _load_distribution_stats()
    k = _zero_kulfan(3)
    f = _default_flow(3)
    out = _forward(
        k["upper_weights"],
        k["lower_weights"],
        k["leading_edge_weight"],
        k["TE_thickness"],
        f["alpha_deg"],
        f["re"],
        f["n_crit"],
        f["xtr_upper"],
        f["xtr_lower"],
        weights,
        stats,
    )
    assert out.shape == (3, N_OUTPUTS)
    assert torch.isfinite(out).all()
    # Channel 0 is sigmoid → in [0, 1]
    assert (out[:, 0] >= 0.0).all() and (out[:, 0] <= 1.0).all()
    # Channels 4, 5 are clamped to [0, 1]
    assert (out[:, 4] >= 0.0).all() and (out[:, 4] <= 1.0).all()
    assert (out[:, 5] >= 0.0).all() and (out[:, 5] <= 1.0).all()


def test_forward_autograd_flows_through_kulfan():
    weights = _load_weights(model_size="xlarge")
    stats = _load_distribution_stats()
    k = _zero_kulfan(1)
    k["upper_weights"] = k["upper_weights"].clone().requires_grad_(True)
    f = _default_flow(1)
    out = _forward(
        k["upper_weights"],
        k["lower_weights"],
        k["leading_edge_weight"],
        k["TE_thickness"],
        f["alpha_deg"],
        f["re"],
        f["n_crit"],
        f["xtr_upper"],
        f["xtr_lower"],
        weights,
        stats,
    )
    # Channel 1 is CL_pre — should depend on upper Kulfan weights for non-zero α.
    out[:, 1].sum().backward()
    assert k["upper_weights"].grad is not None
    assert torch.isfinite(k["upper_weights"].grad).all()
    # Camber asymmetry should give *some* non-zero sensitivity at α=3°.
    assert k["upper_weights"].grad.abs().sum().item() > 0.0


def test_forward_alpha_symmetry_at_zero():
    # A symmetric airfoil at α=0 should produce CL_pre ≈ 0 and CM_pre ≈ 0
    # because the α-symmetry fusion explicitly enforces this invariant.
    weights = _load_weights(model_size="xlarge")
    stats = _load_distribution_stats()
    k = _zero_kulfan(1)
    f = _default_flow(1)
    f["alpha_deg"] = torch.zeros(1)
    out = _forward(
        k["upper_weights"],
        k["lower_weights"],
        k["leading_edge_weight"],
        k["TE_thickness"],
        f["alpha_deg"],
        f["re"],
        f["n_crit"],
        f["xtr_upper"],
        f["xtr_lower"],
        weights,
        stats,
    )
    # CL_pre = channel 1, CM_pre = channel 3.
    assert out[0, 1].abs().item() < 1e-6, f"CL_pre={out[0, 1].item():.3e} should be ~0"
    assert out[0, 3].abs().item() < 1e-6, f"CM_pre={out[0, 3].item():.3e} should be ~0"
    # Top_Xtr should equal Bot_Xtr by symmetry.
    assert torch.allclose(out[:, 4], out[:, 5], atol=1e-6)


def test_forward_batching_matches_loop():
    weights = _load_weights(model_size="xlarge")
    stats = _load_distribution_stats()

    torch.manual_seed(0)
    batch = 4
    kulfan = {
        "upper_weights": 0.1 * torch.randn(batch, 8),
        "lower_weights": -0.1 * torch.randn(batch, 8),
        "leading_edge_weight": 0.05 * torch.randn(batch),
        "TE_thickness": 0.001 * torch.ones(batch),
    }
    flow = {
        "alpha_deg": torch.linspace(-2.0, 8.0, batch),
        "re": torch.full((batch,), 1.0e6),
        "n_crit": torch.full((batch,), 9.0),
        "xtr_upper": torch.ones(batch),
        "xtr_lower": torch.ones(batch),
    }

    batched = _forward(
        kulfan["upper_weights"],
        kulfan["lower_weights"],
        kulfan["leading_edge_weight"],
        kulfan["TE_thickness"],
        flow["alpha_deg"],
        flow["re"],
        flow["n_crit"],
        flow["xtr_upper"],
        flow["xtr_lower"],
        weights,
        stats,
    )
    for i in range(batch):
        single = _forward(
            kulfan["upper_weights"][i : i + 1],
            kulfan["lower_weights"][i : i + 1],
            kulfan["leading_edge_weight"][i : i + 1],
            kulfan["TE_thickness"][i : i + 1],
            flow["alpha_deg"][i : i + 1],
            flow["re"][i : i + 1],
            flow["n_crit"][i : i + 1],
            flow["xtr_upper"][i : i + 1],
            flow["xtr_lower"][i : i + 1],
            weights,
            stats,
        )
        # fp32 matmul reduction order differs between a batched GEMM and the
        # per-row GEMMs, so allow a few ulps of drift (measured ~3e-6 abs).
        assert torch.allclose(batched[i : i + 1], single, atol=1e-4), (
            f"Row {i} batched vs single mismatch"
        )


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
