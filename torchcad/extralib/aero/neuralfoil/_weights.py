# This file is a torch port of NeuralFoil (https://github.com/peterdsharpe/NeuralFoil),
# Copyright (c) 2023 Peter Sharpe, MIT License. See THIRD_PARTY_NOTICES.md at the repository root.
"""Load NeuralFoil weights + training-distribution stats from the installed
upstream package, converting to cached torch tensors."""

from __future__ import annotations

import importlib.util as _importlib_util
from functools import lru_cache
from pathlib import Path
from typing import Final

import numpy as np
import torch

ALLOWED_MODEL_SIZES: Final = frozenset(
    {"xxsmall", "xsmall", "small", "medium", "large", "xlarge", "xxlarge", "xxxlarge"}
)

_weights_cache: dict[tuple[str, torch.dtype, str], dict[str, torch.Tensor]] = {}
_stats_cache: dict[str, dict[str, torch.Tensor]] = {}


@lru_cache(maxsize=1)
def _weights_dir() -> Path:
    """Locate the upstream neuralfoil weight directory without importing it.

    ``importlib.resources.files("neuralfoil")`` executes neuralfoil's package
    ``__init__`` (a ~1000-module import that costs ~0.8 s the first time) just
    to resolve a file path. ``find_spec`` finds the same directory without
    importing the package, so the first weight load is no longer dominated by
    that one-off import.
    """
    spec = _importlib_util.find_spec("neuralfoil")
    if spec is None:
        raise ImportError(
            "torchcad.extralib.aero requires the [aero] optional extras. "
            "Install with: pip install torchcad[aero]"
        )
    if spec.submodule_search_locations:
        pkg_dir = Path(next(iter(spec.submodule_search_locations)))
    elif spec.origin is not None:
        pkg_dir = Path(spec.origin).parent
    else:
        raise ImportError("Could not locate the installed 'neuralfoil' package.")
    return pkg_dir / "nn_weights_and_biases"


def _npz_path(filename: str) -> Path:
    return _weights_dir() / filename


def _load_weights(
    model_size: str = "xlarge",
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """Load NN weights for the given model size as torch tensors.

    Args:
        model_size: One of the names in `ALLOWED_MODEL_SIZES`.
        dtype: Torch dtype for the returned tensors.
        device: Device to place tensors on.

    Returns:
        Dict keyed by upstream NF npz layer names ('net.0.weight', 'net.0.bias',
        ... 'net.10.weight', 'net.10.bias') containing torch tensors.

    Raises:
        ValueError: if `model_size` is not in `ALLOWED_MODEL_SIZES`.
    """
    if model_size not in ALLOWED_MODEL_SIZES:
        raise ValueError(
            f"Invalid model_size={model_size!r}. "
            f"Must be one of {sorted(ALLOWED_MODEL_SIZES)}."
        )
    key = (model_size, dtype, str(device))
    if key in _weights_cache:
        return _weights_cache[key]
    npz = np.load(_npz_path(f"nn-{model_size}.npz"))
    tensors = {
        k: torch.from_numpy(npz[k]).to(dtype=dtype, device=device) for k in npz.files
    }
    _weights_cache[key] = tensors
    return tensors


def _load_distribution_stats(
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """Load the 25-dim training-data distribution stats used for Mahalanobis OOD.

    Args:
        device: Device to place tensors on.

    Returns:
        Dict with `mean_inputs_scaled` [25] (fp32), `cov_inputs_scaled` [25,25]
        (fp64), and `inv_cov_inputs_scaled` [25,25] (fp64). Covariances are kept
        in fp64 to match NF's numerical pathway for parity.
    """
    key = str(device)
    if key in _stats_cache:
        return _stats_cache[key]
    npz = np.load(_npz_path("scaled_input_distribution.npz"))
    out = {
        "mean_inputs_scaled": torch.from_numpy(npz["mean_inputs_scaled"]).to(
            device=device
        ),
        "cov_inputs_scaled": torch.from_numpy(npz["cov_inputs_scaled"]).to(
            device=device
        ),
        "inv_cov_inputs_scaled": torch.from_numpy(npz["inv_cov_inputs_scaled"]).to(
            device=device
        ),
    }
    _stats_cache[key] = out
    return out
