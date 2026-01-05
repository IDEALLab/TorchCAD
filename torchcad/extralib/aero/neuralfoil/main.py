# This file is a torch port of NeuralFoil (https://github.com/peterdsharpe/NeuralFoil),
# Copyright (c) 2023 Peter Sharpe, MIT License. See THIRD_PARTY_NOTICES.md at the repository root.
"""Torch port of the NeuralFoil forward pass.

Implements the same input-feature construction, dual-forward α-symmetry
fusion, and pre-sigmoid Mahalanobis injection as upstream `neuralfoil.main`,
but in pure torch so autograd flows from Kulfan parameters / α / Re through
to all 198 raw outputs. Output decoding (CL, CD, CM, BL fields) and the
public-facing API land in subsequent commits.
"""

from __future__ import annotations

import math
from typing import Final

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ._weights import (
    ALLOWED_MODEL_SIZES,
    _load_distribution_stats,
    _load_weights,
)

# Number of streamwise BL stations per surface (matches Data.N upstream).
N_BL_STATIONS: Final = 32

# NF network operates on 25-dim scaled inputs.
N_INPUTS: Final = 25

# NF network produces 198 raw outputs:
#   6 globals (analysis_conf, CL, CD, CM, Top_Xtr, Bot_Xtr)
#   + 32 stations * 3 BL fields * 2 surfaces.
N_OUTPUTS: Final = 6 + N_BL_STATIONS * 3 * 2

# Linear layer indices in the NF weight file (interleaved with implicit SiLU).
_NET_LAYERS: Final = (0, 2, 4, 6, 8, 10)

_DEG2RAD: Final = math.pi / 180.0


def _input_features(
    upper_weights: Tensor,
    lower_weights: Tensor,
    leading_edge_weight: Tensor,
    te_thickness: Tensor,
    alpha_deg: Tensor,
    re: Tensor,
    n_crit: Tensor,
    xtr_upper: Tensor,
    xtr_lower: Tensor,
) -> Tensor:
    """Build NF's 25-dim scaled input vector for a batch of cases.

    Args:
        upper_weights: [B, 8] Kulfan upper CST weights (LE→TE).
        lower_weights: [B, 8] Kulfan lower CST weights (LE→TE).
        leading_edge_weight: [B] LE modification weight.
        te_thickness: [B] trailing-edge thickness (un-scaled).
        alpha_deg: [B] angle of attack in degrees.
        re: [B] Reynolds number.
        n_crit: [B] e^N critical amplification factor.
        xtr_upper: [B] forced upper-surface transition x/c (1.0 = natural).
        xtr_lower: [B] forced lower-surface transition x/c.

    Returns:
        [B, 25] tensor matching NF's `input_rows` ordering exactly.
    """
    alpha_rad = alpha_deg * _DEG2RAD
    sin_2a = torch.sin(2.0 * alpha_rad)
    cos_a = torch.cos(alpha_rad)
    one_minus_cos2 = 1.0 - cos_a * cos_a
    re_term = (torch.log(re) - 12.5) / 3.5
    ncrit_term = (n_crit - 9.0) / 4.5

    pieces = [
        upper_weights,
        lower_weights,
        leading_edge_weight.unsqueeze(-1),
        (te_thickness * 50.0).unsqueeze(-1),
        sin_2a.unsqueeze(-1),
        cos_a.unsqueeze(-1),
        one_minus_cos2.unsqueeze(-1),
        re_term.unsqueeze(-1),
        ncrit_term.unsqueeze(-1),
        xtr_upper.unsqueeze(-1),
        xtr_lower.unsqueeze(-1),
    ]
    return torch.cat(pieces, dim=-1)


def _flip_inputs(x: Tensor) -> Tensor:
    """Apply NF's α-symmetry input flip.

    Swaps upper/lower Kulfan weights with sign flip, flips the LE weight,
    flips sin(2α), swaps xtr_upper ↔ xtr_lower. Other channels are unchanged.

    Args:
        x: [B, 25] scaled inputs.

    Returns:
        [B, 25] flipped inputs.
    """
    pieces = [
        -x[..., 8:16],  # upper ← -lower
        -x[..., 0:8],  # lower ← -upper
        -x[..., 16:17],  # LE weight flips sign
        x[..., 17:18],  # TE thickness unchanged
        -x[..., 18:19],  # sin(2α) flips sign
        x[..., 19:23],  # cos(α), 1-cos²(α), Re-term, n_crit-term unchanged
        x[..., 24:25],  # xtr_upper ← xtr_lower
        x[..., 23:24],  # xtr_lower ← xtr_upper
    ]
    return torch.cat(pieces, dim=-1)


def _run_net(x: Tensor, weights: dict[str, Tensor]) -> Tensor:
    """Forward through NF's 6-layer MLP (Linear + SiLU, last layer bare).

    Args:
        x: [B, 25] scaled inputs.
        weights: dict with `net.{i}.weight` / `net.{i}.bias` for i in (0,2,4,6,8,10).

    Returns:
        [B, 198] raw network outputs.
    """
    h = x
    last = len(_NET_LAYERS) - 1
    for i, layer_idx in enumerate(_NET_LAYERS):
        h = F.linear(
            h,
            weights[f"net.{layer_idx}.weight"],
            weights[f"net.{layer_idx}.bias"],
        )
        if i < last:
            h = F.silu(h)
    return h


def _squared_mahalanobis(x: Tensor, stats: dict[str, Tensor]) -> Tensor:
    """Squared Mahalanobis distance of each row of `x` from the training mean.

    Promotes to fp64 internally (matching NF's covariance dtype) for numerical
    parity, then casts back to `x`'s dtype.

    Args:
        x: [B, 25] scaled inputs.
        stats: dict containing `mean_inputs_scaled` and `inv_cov_inputs_scaled`.

    Returns:
        [B] squared Mahalanobis distance.
    """
    mean = stats["mean_inputs_scaled"].to(x.dtype)
    inv_cov = stats["inv_cov_inputs_scaled"]
    diff = (x - mean).to(inv_cov.dtype)
    sqr = (diff @ inv_cov * diff).sum(dim=-1)
    return sqr.to(x.dtype)


def _inject_mahalanobis(y: Tensor, mahal_sqr: Tensor) -> Tensor:
    """Subtract `mahal² / (2 * N_INPUTS)` from channel 0 of `y` (autograd-safe).

    NF bakes this in pre-symmetry-fusion so the network asymptotes to zero
    analysis_confidence far from training data.

    Args:
        y: [B, 198] raw network outputs.
        mahal_sqr: [B] squared Mahalanobis distances.

    Returns:
        [B, 198] outputs with channel 0 adjusted.
    """
    delta = (mahal_sqr / (2.0 * N_INPUTS)).unsqueeze(-1)  # [B, 1]
    head = y[..., 0:1] - delta
    rest = y[..., 1:]
    return torch.cat([head, rest], dim=-1)


def _unflip_outputs(y_flipped: Tensor) -> Tensor:
    """Undo NF's α-flip on a flipped forward's outputs.

    Output channel layout (NF's convention):
        0      analysis_confidence_logit  (unchanged by flip)
        1      CL_pre        (sign-flipped)
        2      CD_pre        (unchanged)
        3      CM_pre        (sign-flipped)
        4      Top_Xtr       (swaps with Bot_Xtr)
        5      Bot_Xtr       (swaps with Top_Xtr)
        6  + 32*0 : 6 + 32*1   upper_bl_Ret_pre     swaps with lower_bl_Ret_pre
        6  + 32*1 : 6 + 32*2   upper_bl_H_pre       swaps with lower_bl_H_pre
        6  + 32*2 : 6 + 32*3   upper_bl_ue/vinf_pre swaps with lower with sign flip
        6  + 32*3 : 6 + 32*4   lower_bl_Ret_pre
        6  + 32*4 : 6 + 32*5   lower_bl_H_pre
        6  + 32*5 : 6 + 32*6   lower_bl_ue/vinf_pre

    Args:
        y_flipped: [B, 198] outputs of the flipped forward.

    Returns:
        [B, 198] outputs re-oriented to match the un-flipped semantic order.
    """
    n = N_BL_STATIONS
    pieces = [
        y_flipped[..., 0:1],  # conf (unchanged)
        -y_flipped[..., 1:2],  # CL flips sign
        y_flipped[..., 2:3],  # CD unchanged
        -y_flipped[..., 3:4],  # CM flips sign
        y_flipped[..., 5:6],  # Top ← Bot
        y_flipped[..., 4:5],  # Bot ← Top
        y_flipped[..., 6 + n * 3 : 6 + n * 5],  # upper Ret/H ← lower Ret/H (64)
        -y_flipped[..., 6 + n * 5 : 6 + n * 6],  # upper ue ← -lower ue (32)
        y_flipped[..., 6 + n * 0 : 6 + n * 2],  # lower Ret/H ← upper Ret/H (64)
        -y_flipped[..., 6 + n * 2 : 6 + n * 3],  # lower ue ← -upper ue (32)
    ]
    return torch.cat(pieces, dim=-1)


def _forward(
    upper_weights: Tensor,
    lower_weights: Tensor,
    leading_edge_weight: Tensor,
    te_thickness: Tensor,
    alpha_deg: Tensor,
    re: Tensor,
    n_crit: Tensor,
    xtr_upper: Tensor,
    xtr_lower: Tensor,
    weights: dict[str, Tensor],
    stats: dict[str, Tensor],
) -> Tensor:
    """Run the full NF forward (dual eval + α-symmetry fusion + Mahalanobis).

    Channel-0 sigmoid and Top/Bot_Xtr clamps are applied here; remaining decoding
    (CL = y₁/2, CD = exp((y₂−2)·2), etc.) happens in `_decode_outputs` (commit 3).

    Args:
        upper_weights..xtr_lower: see `_input_features`.
        weights: NN weight dict from `_load_weights`.
        stats: distribution stats dict from `_load_distribution_stats`.

    Returns:
        [B, 198] fused outputs ready for `_decode_outputs`.
    """
    x = _input_features(
        upper_weights,
        lower_weights,
        leading_edge_weight,
        te_thickness,
        alpha_deg,
        re,
        n_crit,
        xtr_upper,
        xtr_lower,
    )
    x_flipped = _flip_inputs(x)

    y = _run_net(x, weights)
    y = _inject_mahalanobis(y, _squared_mahalanobis(x, stats))

    y_flipped = _run_net(x_flipped, weights)
    y_flipped = _inject_mahalanobis(y_flipped, _squared_mahalanobis(x_flipped, stats))

    y_unflipped = _unflip_outputs(y_flipped)
    y_fused = (y + y_unflipped) / 2.0

    out = torch.cat(
        [
            torch.sigmoid(y_fused[..., 0:1]),
            y_fused[..., 1:4],
            y_fused[..., 4:5].clamp(0.0, 1.0),
            y_fused[..., 5:6].clamp(0.0, 1.0),
            y_fused[..., 6:],
        ],
        dim=-1,
    )
    return out


# ----------------------------------------------------------------------
# Output decoding
# ----------------------------------------------------------------------


def _decode_outputs(y_fused: Tensor, re: Tensor) -> dict[str, Tensor]:
    """Decode the [B, 198] fused outputs to NF's flat named dictionary.

    Globals: analysis_confidence (already sigmoid'd), CL = y1/2, CD = exp((y2-2)*2),
    CM = y3/20, Top_Xtr / Bot_Xtr (already clamped to [0, 1]).
    Boundary-layer fields per surface × station: theta = (10^y_Ret - 0.1)/(|ue|*Re),
    H = 2.6 * exp(y_H), ue/vinf = y_ue.

    Args:
        y_fused: [B, 198] post-fusion outputs from `_forward`.
        re: [B] Reynolds number used for theta normalization.

    Returns:
        Dict matching NF's `get_aero_from_kulfan_parameters` output 1:1: 6 globals
        + 32 stations × 3 BL fields × 2 surfaces. Per-station BL keys include the
        literal slash form `upper_bl_ue/vinf_{i}` to match NF.
    """
    n = N_BL_STATIONS
    re_bcast = re.unsqueeze(-1)  # [B, 1]

    upper_ue = y_fused[..., 6 + n * 2 : 6 + n * 3]
    lower_ue = y_fused[..., 6 + n * 5 : 6 + n * 6]

    upper_theta = (10.0 ** y_fused[..., 6 : 6 + n] - 0.1) / (upper_ue.abs() * re_bcast)
    upper_h = 2.6 * torch.exp(y_fused[..., 6 + n : 6 + n * 2])

    lower_theta = (10.0 ** y_fused[..., 6 + n * 3 : 6 + n * 4] - 0.1) / (
        lower_ue.abs() * re_bcast
    )
    lower_h = 2.6 * torch.exp(y_fused[..., 6 + n * 4 : 6 + n * 5])

    out: dict[str, Tensor] = {
        "analysis_confidence": y_fused[..., 0],
        "CL": y_fused[..., 1] / 2.0,
        "CD": torch.exp((y_fused[..., 2] - 2.0) * 2.0),
        "CM": y_fused[..., 3] / 20.0,
        "Top_Xtr": y_fused[..., 4],
        "Bot_Xtr": y_fused[..., 5],
    }
    for i in range(n):
        out[f"upper_bl_theta_{i}"] = upper_theta[..., i]
        out[f"upper_bl_H_{i}"] = upper_h[..., i]
        out[f"upper_bl_ue/vinf_{i}"] = upper_ue[..., i]
        out[f"lower_bl_theta_{i}"] = lower_theta[..., i]
        out[f"lower_bl_H_{i}"] = lower_h[..., i]
        out[f"lower_bl_ue/vinf_{i}"] = lower_ue[..., i]
    return out


# ----------------------------------------------------------------------
# Public API
# ----------------------------------------------------------------------

_FloatOrTensor = float | int | Tensor


def _require_tensor(
    name: str, value, expected_shape_msg: str, expected_dim: int
) -> Tensor:
    if not isinstance(value, Tensor):
        raise TypeError(
            f"{name!r} must be a torch.Tensor (got {type(value).__name__}). "
            f"Wrap with torch.as_tensor(...). Expected shape: {expected_shape_msg}."
        )
    if value.dim() != expected_dim:
        raise ValueError(
            f"{name!r} must have {expected_dim} dimensions ({expected_shape_msg}); "
            f"got shape {tuple(value.shape)}."
        )
    return value


def _coerce_kwarg(
    name: str, value: _FloatOrTensor, batch_size: int, ref: Tensor
) -> Tensor:
    """Coerce a [B] tensor or python scalar into a [B] tensor matching `ref`'s dtype/device."""
    if isinstance(value, Tensor):
        if value.dim() != 1:
            raise ValueError(
                f"{name!r} must be a 1-D tensor of shape [{batch_size}]; "
                f"got shape {tuple(value.shape)}."
            )
        if value.shape[0] != batch_size:
            raise ValueError(
                f"{name!r} batch size {value.shape[0]} does not match other inputs "
                f"({batch_size}). No broadcasting; expand explicitly."
            )
        return value.to(dtype=ref.dtype, device=ref.device)
    if isinstance(value, (int, float)):
        return torch.full(
            (batch_size,), float(value), dtype=ref.dtype, device=ref.device
        )
    raise TypeError(
        f"{name!r} must be a float or [B] torch.Tensor (got {type(value).__name__})."
    )


def predict_aero(
    kulfan: dict[str, Tensor],
    alpha: Tensor,
    Re: Tensor,
    n_crit: _FloatOrTensor = 9.0,
    xtr_upper: _FloatOrTensor = 1.0,
    xtr_lower: _FloatOrTensor = 1.0,
    model_size: str = "xlarge",
) -> dict[str, Tensor]:
    """Compute NF airfoil aerodynamic coefficients and boundary-layer fields.

    Differentiable end-to-end: autograd flows from any input tensor through CL,
    CD, CM, and all BL outputs.

    Args:
        kulfan: dict with the following required tensor keys:
            - 'upper_weights': [B, 8] Kulfan CST upper-surface weights (LE→TE).
            - 'lower_weights': [B, 8] Kulfan CST lower-surface weights (LE→TE).
            - 'leading_edge_weight': [B] LE thickness modification weight.
            - 'TE_thickness': [B] trailing-edge thickness.
        alpha: [B] angle of attack in degrees.
        Re: [B] Reynolds number based on chord.
        n_crit: float or [B] tensor. e^N critical amplification factor; NF default 9.
        xtr_upper: float or [B] tensor. Forced upper-surface transition x/c. 1.0 = natural.
        xtr_lower: float or [B] tensor. Forced lower-surface transition x/c. 1.0 = natural.
        model_size: One of ALLOWED_MODEL_SIZES. Larger = more accurate, slower.

    Returns:
        Dict with 198 keys matching NF's `get_aero_from_kulfan_parameters` 1:1:
        'analysis_confidence', 'CL', 'CD', 'CM', 'Top_Xtr', 'Bot_Xtr', and per-station
        BL fields ('upper_bl_theta_0', 'upper_bl_H_0', 'upper_bl_ue/vinf_0', ...).
        All values are [B] tensors on the same device as the inputs.

    Raises:
        TypeError: if any required input is not a torch.Tensor.
        ValueError: if shapes/batches don't match or model_size is invalid.
    """
    if model_size not in ALLOWED_MODEL_SIZES:
        raise ValueError(
            f"Invalid model_size={model_size!r}. "
            f"Must be one of {sorted(ALLOWED_MODEL_SIZES)}."
        )

    upper = _require_tensor(
        "kulfan['upper_weights']", kulfan["upper_weights"], "[B, 8]", 2
    )
    lower = _require_tensor(
        "kulfan['lower_weights']", kulfan["lower_weights"], "[B, 8]", 2
    )
    if upper.shape[-1] != 8 or lower.shape[-1] != 8:
        raise ValueError(
            f"Kulfan weight tensors must have 8 entries per surface; got "
            f"upper={tuple(upper.shape)}, lower={tuple(lower.shape)}."
        )
    batch_size = upper.shape[0]
    if lower.shape[0] != batch_size:
        raise ValueError(
            f"Kulfan upper/lower batch sizes must match: got "
            f"{upper.shape[0]} vs {lower.shape[0]}."
        )

    le = _require_tensor(
        "kulfan['leading_edge_weight']", kulfan["leading_edge_weight"], "[B]", 1
    )
    te = _require_tensor("kulfan['TE_thickness']", kulfan["TE_thickness"], "[B]", 1)
    alpha_t = _require_tensor("alpha", alpha, "[B]", 1)
    re_t = _require_tensor("Re", Re, "[B]", 1)
    for name, t in [
        ("kulfan['leading_edge_weight']", le),
        ("kulfan['TE_thickness']", te),
        ("alpha", alpha_t),
        ("Re", re_t),
    ]:
        if t.shape[0] != batch_size:
            raise ValueError(
                f"{name} batch size {t.shape[0]} does not match Kulfan batch ({batch_size})."
            )

    n_crit_t = _coerce_kwarg("n_crit", n_crit, batch_size, ref=upper)
    xtr_u_t = _coerce_kwarg("xtr_upper", xtr_upper, batch_size, ref=upper)
    xtr_l_t = _coerce_kwarg("xtr_lower", xtr_lower, batch_size, ref=upper)

    weights = _load_weights(
        model_size=model_size, dtype=upper.dtype, device=upper.device
    )
    stats = _load_distribution_stats(device=upper.device)

    y_fused = _forward(
        upper,
        lower,
        le,
        te,
        alpha_t,
        re_t,
        n_crit_t,
        xtr_u_t,
        xtr_l_t,
        weights,
        stats,
    )
    return _decode_outputs(y_fused, re_t)


class NeuralFoil(nn.Module):
    """torch.nn.Module wrapping the NF airfoil analyzer.

    Useful when you want to (a) move weights/stats to a device once and reuse
    across many calls, (b) compose with other torch modules in a pipeline, or
    (c) export to TorchScript. For one-shot calls, use `predict_aero` instead.

    Weights and distribution stats are registered as buffers (not Parameters)
    since they are frozen. They participate in `.to(device)` / `.cuda()` calls.
    """

    def __init__(
        self,
        model_size: str = "xlarge",
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        if model_size not in ALLOWED_MODEL_SIZES:
            raise ValueError(
                f"Invalid model_size={model_size!r}. "
                f"Must be one of {sorted(ALLOWED_MODEL_SIZES)}."
            )
        self.model_size = model_size

        weights = _load_weights(model_size=model_size, dtype=dtype, device=device)
        for key, tensor in weights.items():
            self.register_buffer(key.replace(".", "_"), tensor)

        stats = _load_distribution_stats(device=device)
        for key, tensor in stats.items():
            self.register_buffer(key, tensor)

    def _weights_dict(self) -> dict[str, Tensor]:
        return {
            f"net.{i}.{kind}": getattr(self, f"net_{i}_{kind}")
            for i in _NET_LAYERS
            for kind in ("weight", "bias")
        }

    def _stats_dict(self) -> dict[str, Tensor]:
        return {
            name: getattr(self, name)
            for name in (
                "mean_inputs_scaled",
                "cov_inputs_scaled",
                "inv_cov_inputs_scaled",
            )
        }

    def forward(
        self,
        kulfan: dict[str, Tensor],
        alpha: Tensor,
        Re: Tensor,
        n_crit: _FloatOrTensor = 9.0,
        xtr_upper: _FloatOrTensor = 1.0,
        xtr_lower: _FloatOrTensor = 1.0,
    ) -> dict[str, Tensor]:
        """See `predict_aero` for argument and return semantics."""
        upper = _require_tensor(
            "kulfan['upper_weights']", kulfan["upper_weights"], "[B, 8]", 2
        )
        lower = _require_tensor(
            "kulfan['lower_weights']", kulfan["lower_weights"], "[B, 8]", 2
        )
        if upper.shape[-1] != 8 or lower.shape[-1] != 8:
            raise ValueError(
                f"Kulfan weight tensors must have 8 entries per surface; got "
                f"upper={tuple(upper.shape)}, lower={tuple(lower.shape)}."
            )
        batch_size = upper.shape[0]
        if lower.shape[0] != batch_size:
            raise ValueError(
                f"Kulfan upper/lower batch sizes must match: got "
                f"{upper.shape[0]} vs {lower.shape[0]}."
            )

        le = _require_tensor(
            "kulfan['leading_edge_weight']", kulfan["leading_edge_weight"], "[B]", 1
        )
        te = _require_tensor("kulfan['TE_thickness']", kulfan["TE_thickness"], "[B]", 1)
        alpha_t = _require_tensor("alpha", alpha, "[B]", 1)
        re_t = _require_tensor("Re", Re, "[B]", 1)
        for name, t in [
            ("kulfan['leading_edge_weight']", le),
            ("kulfan['TE_thickness']", te),
            ("alpha", alpha_t),
            ("Re", re_t),
        ]:
            if t.shape[0] != batch_size:
                raise ValueError(
                    f"{name} batch size {t.shape[0]} does not match Kulfan "
                    f"batch ({batch_size})."
                )

        n_crit_t = _coerce_kwarg("n_crit", n_crit, batch_size, ref=upper)
        xtr_u_t = _coerce_kwarg("xtr_upper", xtr_upper, batch_size, ref=upper)
        xtr_l_t = _coerce_kwarg("xtr_lower", xtr_lower, batch_size, ref=upper)

        y_fused = _forward(
            upper,
            lower,
            le,
            te,
            alpha_t,
            re_t,
            n_crit_t,
            xtr_u_t,
            xtr_l_t,
            self._weights_dict(),
            self._stats_dict(),
        )
        return _decode_outputs(y_fused, re_t)
