"""TorchCAD neural2d adapter for conditional airfoil SDF network.

Interface: METADATA, load_model(device), forward(model, points, conditioning).

AoA rotation is baked into forward(): the AoA head predicts the angle from
conditions only, then query points are counter-rotated by -AoA so the
returned shape is already pitched to the correct angle of attack.
"""

import math
import sys
from collections.abc import Callable
from pathlib import Path
from typing import cast

import torch
from torch import Tensor, nn

_this_dir = Path(__file__).parent
if str(_this_dir) not in sys.path:
    sys.path.insert(0, str(_this_dir))

from sdf_net import AirfoilSDFNet  # noqa: E402

# ── metadata ──────────────────────────────────────────────────────────────────

METADATA = {
    "name": "airfoil_sdf",
    "version": "1.0.0",
    "dim": 2,
    "bounds": {
        "x": [-0.5, 1.5],
        "y": [-0.8, 0.8],
    },
    "input": {
        "points": {
            "shape": "[B, N, 2]",
            "range": [-1.5, 1.5],
        }
    },
    "output": {"sdf": {"shape": "[B, N]"}},
    "conditioning": {
        "Ma": {
            "dim": 1,
            "required": True,
            "description": "Mach number [0.25, 0.82]",
        },
        "Re": {
            "dim": 1,
            "required": True,
            "description": "Reynolds number [1e7, 1e8]",
        },
        "Cl": {
            "dim": 1,
            "required": True,
            "description": "Lift coefficient [0.80, 1.40]",
        },
    },
    "chunk_size": 65536,
    "precision": "fp16",
    "compile": True,
}


# ── globals ───────────────────────────────────────────────────────────────────

_model: nn.Module
_data_mean: Tensor
_data_std: Tensor

CHECKPOINT = _this_dir / "airfoil_sdf_75k.pt"


# ── required interface ────────────────────────────────────────────────────────


def load_model(device: torch.device) -> tuple[nn.Module, dict]:
    """Load trained airfoil SDF net. Returns (model, METADATA)."""
    global _model, _data_mean, _data_std

    if "_model" not in globals():
        ckpt = torch.load(CHECKPOINT, map_location=device, weights_only=False)
        cfg = ckpt["config"]

        _model = AirfoilSDFNet(
            fourier_bands=cfg["fourier_bands"],
            hidden_dim=cfg["hidden_dim"],
            aoa_hidden_layers=cfg.get("aoa_hidden_layers", 2),
            aoa_hidden_dim=cfg.get("aoa_hidden_dim", 128),
        )
        _model.load_state_dict(ckpt["model_state_dict"])

        _data_mean = ckpt["data_mean"]
        _data_std = ckpt["data_std"]

    _model = _model.to(device)
    _model.eval()
    _data_mean = _data_mean.to(device)
    _data_std = _data_std.to(device)

    return _model, METADATA


def forward(
    model: nn.Module,
    points: Tensor,
    conditioning: dict[str, Tensor],
) -> Tensor:
    """Evaluate airfoil SDF with AoA rotation baked in.

    The AoA head predicts angle from conditions (no spatial dependence),
    then query points are counter-rotated by -AoA before SDF evaluation.
    Result: the neural2d shape is already pitched to correct AoA.

    Args:
        model: AirfoilSDFNet from load_model()
        points: [B, N, 2] xy coordinates
        conditioning: {"Ma": [B,1], "Re": [B,1], "Cl": [B,1]}

    Returns:
        [B, N] SDF values (negative inside, positive outside)
    """
    dev = points.device

    cond_raw = torch.cat(
        [
            conditioning["Ma"].to(dev),
            conditioning["Re"].to(dev),
            conditioning["Cl"].to(dev),
        ],
        dim=-1,
    )  # [B, 3]

    cond_norm = (cond_raw - _data_mean.to(dev)) / _data_std.to(dev)

    # get AoA from conditions only (no spatial dependence)
    aoa_head = cast(Callable[[Tensor], Tensor], model.aoa_head)
    aoa_deg = aoa_head(cond_norm)  # [B, 1]
    aoa_rad = aoa_deg * (math.pi / 180.0)  # [B, 1]

    # counter-rotate query points by -AoA to rotate shape by +AoA
    cos_a = torch.cos(-aoa_rad)  # [B, 1]
    sin_a = torch.sin(-aoa_rad)  # [B, 1]
    x = points[..., 0]  # [B, N]
    y = points[..., 1]  # [B, N]
    x_rot = cos_a * x - sin_a * y
    y_rot = sin_a * x + cos_a * y
    points_rot = torch.stack([x_rot, y_rot], dim=-1)  # [B, N, 2]

    sdf, _aoa = model(points_rot, cond_norm)
    return sdf  # [B, N]
