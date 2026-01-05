"""Ruled Loft Operation.

A loft that sweeps a single 2D profile between two (possibly
rotated/scaled/shifted) end sections while keeping edges straight. Where the
standard :func:`loft` interpolates the rotation ANGLE linearly along the axis
-- which bows the edges when the ends are rotated -- this op interpolates the
affine MATRIX:

    A_start = R(rot_start) @ diag(scale_start)
    A_end   = R(rot_end)   @ diag(scale_end)
    M(t)    = (1 - t) * A_start + t * A_end          # linear in t
    b(t)    = (1 - t) * pos_start + t * pos_end

Because ``M(t) @ x`` is linear in ``t``, every point of the profile traces a
straight line between its start and end position -- a true ruled surface, with
straight leading/trailing edges. ``M(t)`` is generally a non-orthogonal map
(shear), which is exactly what straight edges require.

Only ONE profile is swept: a taper to a different-looking end section is
expressed through ``scale``/``rotation`` of the same shape, not by handing in a
second shape. Blending two *different* profile SDFs cannot produce a true ruled
surface (an SDF carries no point correspondence, so the blend bows edges and
rounds corners). Shapes that genuinely change along the span -- e.g. a wing
with different root and tip airfoils -- need a parametric correspondence and
belong in a dedicated primitive (``trapezoidal_cst_wing``), not here.
"""

from typing import cast

import torch
from torch import Tensor

from torchcad.core import Shape
from torchcad.datum import ensure_no_datums
from torchcad.loader import loadable_shape
from torchcad.stdlib.operations.coordinates import PLANE_PERPENDICULAR_AXIS
from torchcad.stdlib.operations.loft import loft_caps
from torchcad.utils import validate_tensor
from torchcad.utils.checks import check

DATUM_POLICY = "drop"
"""2D->3D construction: refuse to carry datums; declare ports on the result."""

VALID_LOFT_AXES = ("x", "y", "z")

# In-plane coordinate indices for each plane
LOFT_PLANE_AXES = {
    "xy": (0, 1),
    "xz": (0, 2),
    "yz": (1, 2),
}


def _affine_matrix(rot_deg: Tensor, scale: Tensor) -> Tensor:
    """Build A = R(rot) @ diag(scale) per batch.

    Args:
        rot_deg: [B, 1] rotation in degrees.
        scale: [B, 2] per-axis scale.

    Returns:
        [B, 2, 2] affine (linear) matrices.
    """
    th = rot_deg.squeeze(-1) * (torch.pi / 180.0)  # [B]
    c, s = torch.cos(th), torch.sin(th)  # [B]
    sx, sy = scale[:, 0], scale[:, 1]  # [B]
    row0 = torch.stack([c * sx, -s * sy], dim=-1)  # [B, 2]
    row1 = torch.stack([s * sx, c * sy], dim=-1)  # [B, 2]
    return torch.stack([row0, row1], dim=-2)  # [B, 2, 2]


@loadable_shape(input_shape_dim=2, skip_validation=True)
def ruled_loft(
    shape: Shape,
    axis: str,
    min: Tensor,
    max: Tensor,
    pos_start: Tensor | None = None,
    pos_end: Tensor | None = None,
    rotation_start: Tensor | None = None,
    rotation_end: Tensor | None = None,
    scale_start: Tensor | None = None,
    scale_end: Tensor | None = None,
) -> Shape:
    """Ruled (straight-edge) loft of a single 2D shape along an axis.

    Sweeps one profile between two end transforms by interpolating the affine
    matrix of those transforms (not the rotation angle), so every point of the
    profile connects by a straight line. Edges stay straight even when the ends
    are rotated -- unlike :func:`loft`, which interpolates the angle and bows
    the edges. A taper is expressed via ``scale_end``/``rotation_end`` of the
    same shape.

    Faces (taps): the caps "start" (at min) and "end" (at max) are named flat face fields (loft_caps); the
    shape's edges become the side faces.

    Args:
        shape: 2D shape to sweep (circle, rectangle, cst_airfoil_2d, ...).
        axis: Loft axis, perpendicular to the shape's plane
            (xy -> z, xz -> y, yz -> x).
        min: [B, 1] start coordinate along axis.
        max: [B, 1] end coordinate along axis.
        pos_start: [B, 2] in-plane position at min (default [0, 0]).
        pos_end: [B, 2] in-plane position at max (default [0, 0]).
        rotation_start: [B, 1] rotation at min in degrees (default 0).
        rotation_end: [B, 1] rotation at max in degrees (default 0).
        scale_start: [B, 1] or [B, 2] in-plane scale at min (default 1).
        scale_end: [B, 1] or [B, 2] in-plane scale at max (default 1).

    Returns:
        3D Shape representing the ruled loft.
    """
    # --- Validate axis ---
    if axis is None:
        raise ValueError(
            f"ruled_loft() missing required argument: 'axis'. "
            f"Must be one of: {VALID_LOFT_AXES}"
        )
    if axis not in VALID_LOFT_AXES:
        raise ValueError(
            f"ruled_loft() got invalid axis '{axis}'. Must be one of: {VALID_LOFT_AXES}"
        )

    # Datums cannot ride a 2D->3D construction (drop policy)
    ensure_no_datums([shape], "ruled_loft")

    # --- Validate shape is 2D ---
    if shape.plane is None:
        raise ValueError(
            "ruled_loft() requires a 2D shape (with a plane attribute). "
            "Only 2D shapes (circle, rectangle, cst_airfoil_2d, ...) can be lofted."
        )

    plane = shape.plane
    expected_axis = PLANE_PERPENDICULAR_AXIS[plane]
    if axis != expected_axis.name:
        raise ValueError(
            f"ruled_loft() cannot loft {plane}-plane shapes along '{axis}'. "
            f"The axis must be perpendicular to the shape plane. Use axis='{expected_axis.name}'."
        )

    if min is None or max is None:
        raise ValueError("ruled_loft() requires both 'min' and 'max'.")

    # --- Strict tensor validation ---
    min_t = validate_tensor(min, vec_size=1, name="min")
    max_t = validate_tensor(max, vec_size=1, name="max")
    pos_start_t = (
        validate_tensor(pos_start, vec_size=2, name="pos_start")
        if pos_start is not None
        else None
    )
    pos_end_t = (
        validate_tensor(pos_end, vec_size=2, name="pos_end")
        if pos_end is not None
        else None
    )
    rot_start_t = (
        validate_tensor(rotation_start, vec_size=1, name="rotation_start")
        if rotation_start is not None
        else None
    )
    rot_end_t = (
        validate_tensor(rotation_end, vec_size=1, name="rotation_end")
        if rotation_end is not None
        else None
    )

    def _validate_scale(s: Tensor | None, name: str) -> Tensor | None:
        if s is None:
            return None
        if not isinstance(s, Tensor):
            raise TypeError(f"{name} must be a Tensor, got {type(s).__name__}")
        if s.dim() != 2 or s.shape[1] not in (1, 2):
            raise ValueError(
                f"{name} must be [B, 1] (uniform) or [B, 2] (per-axis), got {list(s.shape)}"
            )
        check(
            ~torch.any(s <= 0),
            f"{name} must have all components > 0. Got: " + "{}",
            [s],
        )
        return s if s.shape[1] == 2 else s.expand(-1, 2)

    scale_start_t = _validate_scale(scale_start, "scale_start")
    scale_end_t = _validate_scale(scale_end, "scale_end")

    # --- Batch size (strict matching, no broadcasting) ---
    candidates = {
        "shape": shape.batch_size,
        "min": min_t.shape[0],
        "max": max_t.shape[0],
    }
    for nm, tt in (
        ("pos_start", pos_start_t),
        ("pos_end", pos_end_t),
        ("rotation_start", rot_start_t),
        ("rotation_end", rot_end_t),
        ("scale_start", scale_start_t),
        ("scale_end", scale_end_t),
    ):
        if tt is not None:
            candidates[nm] = tt.shape[0]
    if len(set(candidates.values())) > 1:
        details = ", ".join(f"{n}={b}" for n, b in candidates.items())
        raise ValueError(
            f"ruled_loft() requires all batched parameters to share a batch size. Got: {details}"
        )
    batch_size = cast(int, candidates["min"])

    check(
        ~torch.all(torch.abs(min_t - max_t) < 1e-6),
        "ruled_loft() requires min != max. Got min={}, max={}.",
        [min_t.squeeze(), max_t.squeeze()],
    )

    # --- Defaults ---
    dev = min_t.device
    if pos_start_t is None:
        pos_start_t = torch.zeros(batch_size, 2, device=dev)
    if pos_end_t is None:
        pos_end_t = torch.zeros(batch_size, 2, device=dev)
    if rot_start_t is None:
        rot_start_t = torch.zeros(batch_size, 1, device=dev)
    if rot_end_t is None:
        rot_end_t = torch.zeros(batch_size, 1, device=dev)
    if scale_start_t is None:
        scale_start_t = torch.ones(batch_size, 2, device=dev)
    if scale_end_t is None:
        scale_end_t = torch.ones(batch_size, 2, device=dev)

    A_start = _affine_matrix(rot_start_t, scale_start_t)  # [B, 2, 2]
    A_end = _affine_matrix(rot_end_t, scale_end_t)  # [B, 2, 2]

    ax1, ax2 = LOFT_PLANE_AXES[plane]
    axis_idx = expected_axis.index

    def sdf_fn(p: Tensor) -> Tensor:
        """Evaluate ruled-loft SDF: [B, N, 3] -> [B, N]."""
        n = p.shape[-2]
        p_axis = p[..., axis_idx]  # [B, N]
        p_2d = torch.stack([p[..., ax1], p[..., ax2]], dim=-1)  # [B, N, 2]

        t = ((p_axis - min_t) / (max_t - min_t)).clamp(0, 1)  # [B, N]
        t4 = t[..., None, None]  # [B, N, 1, 1]

        # Interpolated affine: M(t) = (1-t) A_start + t A_end, b(t) = lerp(pos)
        m = (1 - t4) * A_start[:, None] + t4 * A_end[:, None]  # [B, N, 2, 2]
        b = (1 - t[..., None]) * pos_start_t[:, None] + t[..., None] * pos_end_t[
            :, None
        ]

        a_, b_ = m[..., 0, 0], m[..., 0, 1]
        c_, d_ = m[..., 1, 0], m[..., 1, 1]
        det = a_ * d_ - b_ * c_  # [B, N]
        det_safe = torch.where(det.abs() < 1e-9, torch.full_like(det, 1e-9), det)

        rhs = p_2d - b  # [B, N, 2]
        rx, ry = rhs[..., 0], rhs[..., 1]
        # local = M^{-1} rhs,  M^{-1} = 1/det [[d, -b], [-c, a]]
        lx = (d_ * rx - b_ * ry) / det_safe
        ly = (-c_ * rx + a_ * ry) / det_safe
        local = torch.stack([lx, ly], dim=-1)  # [B, N, 2]

        # Smallest singular value of M(t): Lipschitz correction so the result
        # stays a conservative (1-Lipschitz) SDF after the affine map.
        fro = a_ * a_ + b_ * b_ + c_ * c_ + d_ * d_  # ||M||_F^2
        disc = (fro * fro - 4 * det * det).clamp_min(0.0)
        sigma_min = torch.sqrt(((fro - torch.sqrt(disc)) / 2).clamp_min(1e-12))

        channels = [torch.zeros(batch_size, n, 1, device=p.device) for _ in range(3)]
        channels[ax1] = local[:, :, 0:1]
        channels[ax2] = local[:, :, 1:2]
        synth = torch.cat(channels, dim=-1)

        blended = shape(synth) * sigma_min

        return torch.maximum(end(p), torch.maximum(start(p), blended))

    start, end = loft_caps(axis_idx, min_t, max_t, batch_size)
    return Shape(sdf_fn, batch_size=batch_size, device=dev)
