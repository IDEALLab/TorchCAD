"""
SIREN Neural SDF Model for TorchCAD

This is a trained SIREN (Sinusoidal Representation Network) that learned to
represent spheres of varying radii. The "latent" conditioning parameter is
actually a normalized latent code in [-1, 1] that controls sphere size.

Interface Requirements for TorchCAD:
    1. METADATA dict with model information
    2. load_model(device) -> (model, METADATA)
    3. forward(model, points, conditioning) -> sdf

IMPORTANT: forward() must NOT use torch.no_grad() - gradients must flow!
"""

import sys
from pathlib import Path

import torch
from torch import Tensor, nn

# Add the directory containing this file to path for model import
_this_dir = Path(__file__).parent
if str(_this_dir) not in sys.path:
    sys.path.insert(0, str(_this_dir))

from model import SphereSiren  # noqa: E402

# =============================================================================
# METADATA - Required model information
# =============================================================================

METADATA = {
    "name": "sphere_siren",
    "version": "1.0.0",
    "dim": 3,
    "bounds": {
        "x": [-1.5, 1.5],
        "y": [-1.5, 1.5],
        "z": [-1.5, 1.5],
    },
    "input": {
        "points": {
            "shape": "[B, N, 3]",
            "range": [-1.5, 1.5],
        }
    },
    "output": {"sdf": {"shape": "[B, N]"}},
    "conditioning": {
        "latent": {
            "dim": 1,
            "required": True,
            "description": "Normalized latent code [-1, 1] controlling sphere size (-1=small, 1=large)",
        }
    },
    "chunk_size": 65536,
}


# Global model instance (cached after first load)
_model = None


# =============================================================================
# Required Interface Functions
# =============================================================================


def load_model(device: torch.device) -> tuple[nn.Module, dict]:
    """
    Load the trained SIREN model onto the specified device.

    This function is REQUIRED by TorchCAD's neural primitive interface.

    Args:
        device: PyTorch device (cpu, cuda, or mps)

    Returns:
        (model, METADATA) tuple
    """
    global _model

    checkpoint_path = Path(__file__).parent / "sphere_siren.pt"

    if _model is None:
        checkpoint = torch.load(
            checkpoint_path, map_location=device, weights_only=False
        )
        config = checkpoint["config"]

        _model = SphereSiren(
            latent_dim=config["latent_dim"],
            hidden_dim=config["hidden_dim"],
            num_layers=config["num_layers"],
            omega_0=config["omega_0"],
        )

        _model.load_state_dict(checkpoint["model_state_dict"])

    _model = _model.to(device)
    _model.eval()

    return _model, METADATA


def forward(
    model: nn.Module,
    points: Tensor,
    conditioning: dict[str, Tensor],
) -> Tensor:
    """
    Forward pass through the neural SDF.

    This function is REQUIRED by TorchCAD's neural primitive interface.

    IMPORTANT: Do NOT use torch.no_grad() here! Gradients must flow
    for TorchCAD's differentiable optimization workflows.

    Args:
        model: The loaded SphereSiren network from load_model()
        points: [B, N, 3] xyz coordinates
        conditioning: Dict with conditioning tensors
                     Must include "latent" as [B, 1] tensor (latent code in [-1, 1])

    Returns:
        [B, N] SDF values (negative inside, positive outside)
    """
    latent = conditioning["latent"]  # [B, 1] - actually a latent code

    B, N, _ = points.shape

    # Move conditioning to same device as points
    latent = latent.to(points.device)

    # Reshape points: [B, N, 3] -> [B*N, 3]
    points_flat = points.reshape(B * N, 3)

    # Expand latent: [B, 1] -> [B*N, 1]
    # Each batch element's latent gets repeated N times
    latent_flat = latent.repeat_interleave(N, dim=0)  # [B*N, 1]

    # Forward pass - NO torch.no_grad()!
    # The SIREN model expects (B, 3) coords and (B, 1) latent
    sdf_flat = model(points_flat, latent_flat)  # [B*N, 1]

    # Reshape output: [B*N, 1] -> [B, N]
    return sdf_flat.reshape(B, N)
