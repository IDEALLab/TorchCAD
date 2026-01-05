"""Tests for the NeuralFoil public API.

Covers:
    - predict_aero output-dict keys/shapes match NF 1:1
    - Numerical parity vs upstream NF on a handful of cases
    - Strict-batching error paths (non-tensor inputs, shape mismatches)
    - NeuralFoil nn.Module: buffer registration, same output as predict_aero
    - Re-exports from torchcad.extralib.aero work as advertised

Usage:
    python -m pytest tests/aero/test_neuralfoil_api.py -v
"""

import os
import sys
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import neuralfoil as upstream_nf
import numpy as np
import pytest
import torch

from torchcad.extralib.aero import NeuralFoil as ReExportedNeuralFoil
from torchcad.extralib.aero import predict_aero as re_exported_predict_aero
from torchcad.extralib.aero.neuralfoil import NeuralFoil, predict_aero
from torchcad.extralib.aero.neuralfoil.main import N_BL_STATIONS

PARITY_ATOL = 1e-5  # fp32 noise amplified by 2.6*exp(.) in BL_H bottoms out near 1e-6


def _expected_keys() -> set[str]:
    """All 198 keys NF returns from `get_aero_from_kulfan_parameters`."""
    keys = {"analysis_confidence", "CL", "CD", "CM", "Top_Xtr", "Bot_Xtr"}
    for i in range(N_BL_STATIONS):
        for surface in ("upper", "lower"):
            keys.update(
                {
                    f"{surface}_bl_theta_{i}",
                    f"{surface}_bl_H_{i}",
                    f"{surface}_bl_ue/vinf_{i}",
                }
            )
    return keys


# ----------------------------------------------------------------------
# Output structure
# ----------------------------------------------------------------------


def test_predict_aero_output_keys_match_nf():
    kulfan = {
        "upper_weights": torch.zeros(1, 8),
        "lower_weights": torch.zeros(1, 8),
        "leading_edge_weight": torch.zeros(1),
        "TE_thickness": torch.zeros(1),
    }
    out = predict_aero(kulfan, alpha=torch.zeros(1), Re=torch.full((1,), 1.0e6))
    assert set(out.keys()) == _expected_keys()
    for value in out.values():
        assert value.shape == (1,)
        assert torch.isfinite(value).all()


def test_predict_aero_batched_shapes():
    batch = 5
    kulfan = {
        "upper_weights": 0.1 * torch.ones(batch, 8),
        "lower_weights": -0.05 * torch.ones(batch, 8),
        "leading_edge_weight": torch.zeros(batch),
        "TE_thickness": torch.zeros(batch),
    }
    out = predict_aero(
        kulfan,
        alpha=torch.linspace(0.0, 8.0, batch),
        Re=torch.full((batch,), 1.0e6),
    )
    for value in out.values():
        assert value.shape == (batch,)


# ----------------------------------------------------------------------
# Numerical parity with upstream NF
# ----------------------------------------------------------------------


def _upstream_dict(upper, lower, le, te, alpha, re, n_crit=9.0, xtr_u=1.0, xtr_l=1.0):
    return upstream_nf.get_aero_from_kulfan_parameters(
        kulfan_parameters={
            "upper_weights": np.asarray(upper, dtype=np.float64),
            "lower_weights": np.asarray(lower, dtype=np.float64),
            "leading_edge_weight": float(le),
            "TE_thickness": float(te),
        },
        alpha=alpha,
        Re=re,
        n_crit=n_crit,
        xtr_upper=xtr_u,
        xtr_lower=xtr_l,
        model_size="xlarge",
    )


@pytest.mark.parametrize(
    "upper,lower,le,te,alpha,re",
    [
        # Symmetric flat-plate, alpha=0 — both CL and CM should be ~0
        ([0.0] * 8, [0.0] * 8, 0.0, 0.0, 0.0, 1.0e6),
        # NACA0012-ish, mild alpha
        (
            [0.180, 0.182, 0.180, 0.170, 0.155, 0.135, 0.110, 0.080],
            [-0.180, -0.182, -0.180, -0.170, -0.155, -0.135, -0.110, -0.080],
            0.0,
            0.0,
            5.0,
            3.0e6,
        ),
        # Cambered, negative alpha
        (
            [0.10, 0.15, 0.17, 0.16, 0.14, 0.12, 0.10, 0.08],
            [-0.10, -0.12, -0.10, -0.08, -0.06, -0.04, -0.02, 0.00],
            0.05,
            0.001,
            -2.0,
            5.0e5,
        ),
        # Higher Re, larger alpha
        (
            [0.12, 0.18, 0.20, 0.19, 0.16, 0.13, 0.10, 0.07],
            [-0.05, -0.04, -0.02, 0.00, 0.02, 0.03, 0.02, 0.01],
            -0.02,
            0.002,
            8.0,
            1.0e7,
        ),
    ],
)
def test_predict_aero_parity_vs_nf(upper, lower, le, te, alpha, re):
    expected = _upstream_dict(upper, lower, le, te, alpha, re)

    kulfan = {
        "upper_weights": torch.tensor([upper], dtype=torch.float32),
        "lower_weights": torch.tensor([lower], dtype=torch.float32),
        "leading_edge_weight": torch.tensor([le], dtype=torch.float32),
        "TE_thickness": torch.tensor([te], dtype=torch.float32),
    }
    actual = predict_aero(
        kulfan,
        alpha=torch.tensor([alpha], dtype=torch.float32),
        Re=torch.tensor([re], dtype=torch.float32),
    )
    assert set(actual.keys()) == set(expected.keys())
    for key in expected:
        ours = actual[key].detach().cpu().numpy().reshape(-1)
        ref = np.asarray(expected[key]).reshape(-1)
        diff = np.abs(ours - ref).max()
        assert diff < PARITY_ATOL, (
            f"{key}: max abs diff {diff:.3e} > {PARITY_ATOL:.0e} "
            f"(ours={ours[0]:.6g}, ref={ref[0]:.6g})"
        )


# ----------------------------------------------------------------------
# Strict-batching validation
# ----------------------------------------------------------------------


def test_non_tensor_kulfan_raises():
    kulfan = {
        "upper_weights": [[0.1] * 8],
        "lower_weights": torch.zeros(1, 8),
        "leading_edge_weight": torch.zeros(1),
        "TE_thickness": torch.zeros(1),
    }
    with pytest.raises(TypeError, match="must be a torch.Tensor"):
        predict_aero(kulfan, alpha=torch.zeros(1), Re=torch.ones(1) * 1e6)


def test_kulfan_wrong_dim_raises():
    kulfan = {
        "upper_weights": torch.zeros(8),
        "lower_weights": torch.zeros(1, 8),
        "leading_edge_weight": torch.zeros(1),
        "TE_thickness": torch.zeros(1),
    }
    with pytest.raises(ValueError, match="must have 2 dimensions"):
        predict_aero(kulfan, alpha=torch.zeros(1), Re=torch.ones(1) * 1e6)


def test_mismatched_batch_raises():
    kulfan = {
        "upper_weights": torch.zeros(3, 8),
        "lower_weights": torch.zeros(3, 8),
        "leading_edge_weight": torch.zeros(3),
        "TE_thickness": torch.zeros(3),
    }
    with pytest.raises(ValueError, match="batch size"):
        predict_aero(kulfan, alpha=torch.zeros(5), Re=torch.ones(3) * 1e6)


def test_invalid_model_size_raises():
    kulfan = {
        "upper_weights": torch.zeros(1, 8),
        "lower_weights": torch.zeros(1, 8),
        "leading_edge_weight": torch.zeros(1),
        "TE_thickness": torch.zeros(1),
    }
    with pytest.raises(ValueError, match="Invalid model_size"):
        predict_aero(
            kulfan,
            alpha=torch.zeros(1),
            Re=torch.ones(1) * 1e6,
            model_size="moonsized",
        )


# ----------------------------------------------------------------------
# nn.Module wrapper
# ----------------------------------------------------------------------


def test_neuralfoil_module_matches_predict_aero():
    nf = NeuralFoil(model_size="xlarge")
    kulfan = {
        "upper_weights": torch.tensor(
            [[0.10, 0.15, 0.17, 0.16, 0.14, 0.12, 0.10, 0.08]], dtype=torch.float32
        ),
        "lower_weights": torch.tensor(
            [[-0.10, -0.12, -0.10, -0.08, -0.06, -0.04, -0.02, 0.00]],
            dtype=torch.float32,
        ),
        "leading_edge_weight": torch.tensor([0.05], dtype=torch.float32),
        "TE_thickness": torch.tensor([0.001], dtype=torch.float32),
    }
    alpha = torch.tensor([4.0], dtype=torch.float32)
    re = torch.tensor([1.0e6], dtype=torch.float32)
    via_module = nf(kulfan, alpha=alpha, Re=re)
    via_function = predict_aero(kulfan, alpha=alpha, Re=re)
    for key in via_module:
        assert torch.allclose(via_module[key], via_function[key], atol=1e-8), key


def test_neuralfoil_module_has_buffers_only():
    nf = NeuralFoil(model_size="xlarge")
    # No trainable parameters; weights are buffers.
    assert len(list(nf.parameters())) == 0
    buffer_names = {name for name, _ in nf.named_buffers()}
    # 6 layers × {weight, bias} + 3 stats tensors
    assert len(buffer_names) == 6 * 2 + 3


# ----------------------------------------------------------------------
# Re-exports
# ----------------------------------------------------------------------


def test_top_level_aero_reexports():
    assert ReExportedNeuralFoil is NeuralFoil
    assert re_exported_predict_aero is predict_aero


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
