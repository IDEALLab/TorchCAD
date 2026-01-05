# This file is a torch port of AeroSandbox (https://github.com/peterdsharpe/AeroSandbox),
# Copyright (c) 2019-2023 Peter Sharpe, MIT License. See THIRD_PARTY_NOTICES.md at the repository root.
"""Torch port of aerosandbox's uniform-strength horseshoe singularity.

Mirrors `aerosandbox.aerodynamics.aero_3D.singularities.
uniform_strength_horseshoe_singularities`. The induced-velocity formula is
identical; the only divergence is the interface, which takes batched
`[..., 3]` torch tensors instead of separate scalar x/y/z arrays, so it
vectorizes over an arbitrary leading shape and is autograd-differentiable.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor


def calculate_induced_velocity_horseshoe(
    field: Tensor,
    left: Tensor,
    right: Tensor,
    trailing_dir: Tensor,
    gamma: Tensor,
    core_radius: float,
) -> Tensor:
    """Induced velocity of horseshoe vortices at a set of field points.

    A bound leg from `left` to `right` plus two semi-infinite trailing legs
    along `trailing_dir`, with a Kaufmann core to desingularize the filaments.

    Args:
        field: [..., 3] points at which to evaluate induced velocity.
        left: [..., 3] left endpoint of each bound leg (broadcasts with field).
        right: [..., 3] right endpoint of each bound leg.
        trailing_dir: [3] or broadcastable direction the trailing legs extend.
        gamma: [...] circulation strength (broadcasts with the rest).
        core_radius: Kaufmann vortex-core radius (0 disables the core).

    Returns:
        [..., 3] induced velocity.
    """
    a = field - left
    b = field - right
    u = trailing_dir

    def smoothed_inv(x: Tensor) -> Tensor:
        if core_radius == 0:
            return 1.0 / x
        return x / (x * x + core_radius * core_radius)

    a_cross_b = torch.cross(a, b, dim=-1)
    a_dot_b = (a * b).sum(dim=-1)

    a_cross_u = torch.cross(a, u.expand_as(a), dim=-1)
    a_dot_u = (a * u).sum(dim=-1)

    b_cross_u = torch.cross(b, u.expand_as(b), dim=-1)
    b_dot_u = (b * u).sum(dim=-1)

    norm_a = torch.linalg.vector_norm(a, dim=-1)
    norm_b = torch.linalg.vector_norm(b, dim=-1)
    norm_a_inv = smoothed_inv(norm_a)
    norm_b_inv = smoothed_inv(norm_b)

    term1 = (norm_a_inv + norm_b_inv) * smoothed_inv(norm_a * norm_b + a_dot_b)
    term2 = norm_a_inv * smoothed_inv(norm_a - a_dot_u)
    term3 = norm_b_inv * smoothed_inv(norm_b - b_dot_u)

    constant = gamma / (4.0 * math.pi)
    vel = (
        a_cross_b * term1.unsqueeze(-1)
        + a_cross_u * term2.unsqueeze(-1)
        - b_cross_u * term3.unsqueeze(-1)
    )
    return constant.unsqueeze(-1) * vel
