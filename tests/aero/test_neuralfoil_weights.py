"""Smoke tests for the NF weight loader.

Verifies keys / shapes / dtypes match the upstream `neuralfoil` package layout,
caching works, and an invalid `model_size` raises cleanly.

Usage:
    python -m pytest tests/aero/test_neuralfoil_weights.py -v
"""

import os
import sys
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pytest
import torch

from torchcad.extralib.aero.neuralfoil._weights import (
    ALLOWED_MODEL_SIZES,
    _load_distribution_stats,
    _load_weights,
)


def test_load_xlarge_keys_and_shapes() -> None:
    weights = _load_weights(model_size="xlarge")
    expected: dict[str, tuple[int, ...]] = {
        "net.0.weight": (128, 25),
        "net.0.bias": (128,),
        "net.2.weight": (128, 128),
        "net.2.bias": (128,),
        "net.4.weight": (128, 128),
        "net.4.bias": (128,),
        "net.6.weight": (128, 128),
        "net.6.bias": (128,),
        "net.8.weight": (128, 128),
        "net.8.bias": (128,),
        "net.10.weight": (198, 128),
        "net.10.bias": (198,),
    }
    assert set(weights.keys()) == set(expected.keys())
    for key, shape in expected.items():
        assert tuple(weights[key].shape) == shape, (
            f"{key}: expected {shape}, got {tuple(weights[key].shape)}"
        )
        assert weights[key].dtype == torch.float32


def test_load_distribution_stats_shapes_and_dtypes() -> None:
    stats = _load_distribution_stats()
    assert tuple(stats["mean_inputs_scaled"].shape) == (25,)
    assert tuple(stats["cov_inputs_scaled"].shape) == (25, 25)
    assert tuple(stats["inv_cov_inputs_scaled"].shape) == (25, 25)
    # cov / inv_cov stay in fp64 to match NF's numerical pathway for parity
    assert stats["cov_inputs_scaled"].dtype == torch.float64
    assert stats["inv_cov_inputs_scaled"].dtype == torch.float64


def test_invalid_model_size_raises() -> None:
    with pytest.raises(ValueError, match="Invalid model_size"):
        _load_weights(model_size="ultraxxxxxlarge")


def test_weights_cached() -> None:
    first = _load_weights(model_size="xlarge")
    second = _load_weights(model_size="xlarge")
    assert first is second


def test_all_model_sizes_loadable() -> None:
    # Sanity-check that every advertised size has a corresponding npz.
    for size in ALLOWED_MODEL_SIZES:
        weights = _load_weights(model_size=size)
        assert "net.0.weight" in weights
        assert weights["net.0.weight"].shape[1] == 25


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
