"""Unified keep-out / overlap metric for SDF shapes (CHOMP-style depth integral).

Provides:
- sdf_overlap_integral(): one shared sampler + two integrands (depth, volume) +
  three reductions (mean / sum / max). The ``kind="depth"`` integrand is the
  C1 CHOMP penetration-depth cost (Zucker et al., IJRR 32(9-10):1164-1193, 2013) —
  the proven collapse-resistant training metric. ``kind="volume"`` is the legacy
  product-of-sigmoids overlap-volume integrand.
- sdf_overlap_volume(): back-compat shim = sdf_overlap_integral(kind="volume",
  reduce="sum", ...).
- sdf_overlap_integral_swept(): arc-length-weighted CHOMP cost integrated over
  a translation path (swept containment / keep-out metric, body-frame semantics).
- aabb_overlap_volume(): fast AABB intersection (internal utility).
- OverlapIntegralResult: dataclass with value / witness_point / uncertainty / t_worst.

See notes/unified_overlap_chomp_plan.md for the full design.
"""

import copy
import math
import warnings
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from ..core import Shape
from ..loader import substitute_params
from ..transform.paths import CubicBezierPath, LinearPath
from ..utils import tensorify_shape_def

_VALID_KINDS = ("depth", "volume")
_VALID_REDUCE = ("mean", "sum", "max")
_VALID_RELATIONS = ("keepout", "contain")


@dataclass
class OverlapIntegralResult:
    """Result of a unified overlap / keep-out integral.

    Attributes:
        value: [B] reduced metric — mean cost (reduce="mean"), integral
            (reduce="sum"), or deepest sampled penetration (reduce="max").
        witness_point: [B, 3] argmax cell center (reduce="max" only), else None.
        uncertainty: [B] sub-grid slack. For reduce="max" this is
            ``certified_max - value`` (a rigorous per-leaf Lipschitz bound;
            certifiably clear iff ``value + uncertainty < 0``). For mean/sum it
            is the unresolved-cell volume bound.
    """

    value: Tensor
    witness_point: Tensor | None = None
    uncertainty: Tensor | None = None
    t_worst: Tensor | None = (
        None  # [B] path parameter of highest-cost frame (swept only)
    )

    @property
    def volume(self) -> Tensor:
        """Deprecated alias for ``value`` (was ``OverlapResult.volume``)."""
        warnings.warn(
            "OverlapIntegralResult.volume is deprecated; use .value instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return self.value


def aabb_overlap_volume(
    size_a: Tensor,
    center_a: Tensor,
    size_b: Tensor,
    center_b: Tensor,
) -> Tensor:
    """Axis-aligned box-box intersection volume.

    Args:
        size_a: [B, 3] dimensions of box A
        center_a: [B, 3] center of box A
        size_b: [B, 3] dimensions of box B
        center_b: [B, 3] center of box B

    Returns:
        [B] intersection volume (0 when no overlap)
    """
    lo_a = center_a - size_a / 2
    hi_a = center_a + size_a / 2
    lo_b = center_b - size_b / 2
    hi_b = center_b + size_b / 2

    overlap = torch.clamp(
        torch.min(hi_a, hi_b) - torch.max(lo_a, lo_b),
        min=0,
    )
    return overlap.prod(dim=-1)  # [B]


def _resolve_box_params(
    config: dict[str, Any],
    params: dict[str, Any],
    name: str,
    batch_size: int,
    device=None,
) -> tuple[Tensor, Tensor] | None:
    """Walk shape graph to find underlying box.

    Handles: direct box, box wrapped in translate (accumulates offset).
    Rejects: rotate, union, intersection, difference, etc.

    Args:
        config: Full YAML config dict
        params: Current parameter values
        name: Shape name to resolve
        batch_size: Batch size for tensorification
        device: PyTorch device for tensor creation (None = CPU)

    Returns:
        (size [B,3], center [B,3]) or None if not an unrotated box
    """
    shapes = config["shapes"]
    if name not in shapes:
        raise ValueError(
            f"Shape '{name}' not found. Available shapes: {sorted(shapes.keys())}"
        )

    offset = torch.zeros(batch_size, 3, device=device)

    while True:
        if name not in shapes:
            return None

        shape_def = copy.deepcopy(shapes[name])
        shape_def = substitute_params(shape_def, params)
        shape_def = tensorify_shape_def(shape_def, batch_size, device=device)

        t = shape_def["type"]

        if t in ("box", "box_sharp"):
            size = shape_def["size"]  # [B, 3]
            center = shape_def.get("center", torch.zeros(batch_size, 3, device=device))
            center = center + offset
            return size, center

        if t == "translate":
            offset = offset + shape_def["offset"]  # [B, 3]
            name = shape_def["shape"]  # follow child

        else:
            return None


def _make_grid(
    bounds_min: Tensor, bounds_max: Tensor, resolution: int
) -> tuple[Tensor, Tensor]:
    """Uniform grid cell centers (shared across the batch).

    Args:
        bounds_min: [3] lower bounds
        bounds_max: [3] upper bounds
        resolution: Cells per axis

    Returns:
        Tuple of (centers [R^3, 3], half_size [3])
    """
    size = bounds_max - bounds_min
    cell_size = size / resolution
    half_step = cell_size / 2

    coords = [
        torch.linspace(
            (bounds_min[d] + half_step[d]).item(),
            (bounds_max[d] - half_step[d]).item(),
            resolution,
            device=bounds_min.device,
            dtype=bounds_min.dtype,
        )
        for d in range(3)
    ]

    gx, gy, gz = torch.meshgrid(coords[0], coords[1], coords[2], indexing="ij")
    centers = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)
    return centers, half_step


def _make_grid_per_row(
    bounds_min: Tensor, bounds_max: Tensor, resolution: int
) -> tuple[Tensor, Tensor]:
    """Per-row uniform grid cell centers (one grid per batch element).

    Used when the integration region differs per batch row (region="auto" with
    per-row AABBs). No ``.item()`` calls — fully tensorized so the layout
    differs per row.

    Args:
        bounds_min: [B, 3] lower bounds per row
        bounds_max: [B, 3] upper bounds per row
        resolution: Cells per axis

    Returns:
        (centers [B, R^3, 3], half_size [B, 3])
    """
    device = bounds_min.device
    dtype = bounds_min.dtype
    size = bounds_max - bounds_min  # [B, 3]
    half_step = size / (2 * resolution)  # [B, 3]

    # Normalized tick centers in [0, 1] per axis: (i + 0.5) / resolution
    ticks = (torch.arange(resolution, device=device, dtype=dtype) + 0.5) / resolution
    gx, gy, gz = torch.meshgrid(ticks, ticks, ticks, indexing="ij")
    unit = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)  # [N, 3] in [0,1]

    # Scale into each row's box: min + unit * size
    centers = bounds_min[:, None, :] + unit[None, :, :] * size[:, None, :]  # [B,N,3]
    return centers, half_step


def _subdivide_cells(centers: Tensor, half_size: Tensor, step: int = 1) -> Tensor:
    """Split each cell into (2^step)^3 subcells.

    Args:
        centers: [M, 3] cell centers
        half_size: [3] half-size of current cells
        step: Number of octree levels per subdivision (default 1).
            step=1: 8 subcells (2x per axis), step=2: 64 subcells (4x per axis).

    Returns:
        [M * (2^step)^3, 3] subcell centers
    """
    n = 2**step  # children per axis
    child_half = half_size / n

    # Offsets per axis: {-(n-1), -(n-3), ..., (n-3), (n-1)} * child_half
    # For step=1: [-1, 1], step=2: [-3, -1, 1, 3]
    ticks = torch.arange(1 - n, n, 2, dtype=centers.dtype, device=centers.device)
    ox, oy, oz = torch.meshgrid(ticks, ticks, ticks, indexing="ij")
    offsets = torch.stack([ox, oy, oz], dim=-1).reshape(-1, 3) * child_half  # [n^3, 3]

    return (centers[:, None, :] + offsets[None, :, :]).reshape(-1, 3)


def _smooth_max(a: Tensor, b: Tensor, tau: float) -> Tensor:
    """Bias-corrected smooth maximum of two tensors.

    ``tau * logsumexp([a/tau, b/tau]) - tau*log(2)`` so that smoothmax(a, a) == a
    exactly (the ``-tau*log2`` term removes the constant bias). As ``tau -> 0`` this
    converges to ``max(a, b)``. Local copy (does not import the doomed
    ``measure.intersection`` module). Uses ``math.log(2.0)`` (not ``torch.log``)
    so it isn't CPU-pinned (commit 72fb3a5).

    Args:
        a: tensor
        b: tensor (broadcastable to a)
        tau: smoothing scale (must be > 0; keep tau << band, see plan D1)

    Returns:
        Smooth maximum, same shape as broadcast(a, b).
    """
    m = torch.maximum(a, b)
    z = torch.exp((a - m) / tau) + torch.exp((b - m) / tau)
    return m + tau * torch.log(z) - tau * math.log(2.0)


def _chomp_cost(z: Tensor, band: float) -> Tensor:
    """C1 CHOMP penetration cost (Zucker et al., IJRR 2013, Eq. 21 form).

    ``z`` is the effective violation (z > 0 overlapping, z < 0 separated):

        c(z) = z + band/2                  z >  0       (linear, slope 1, no saturation)
               (z + band)^2 / (2*band)    -band <= z <= 0   (quadratic ramp)
               0                           z < -band     (compact support)

    C1 at both seams: at z=0 value band/2, slope 1; at z=-band value 0, slope 0.

    Args:
        z: [.] effective violation = penetration_depth + standoff
        band: epsilon > 0 (ramp width)

    Returns:
        cost, same shape as z, >= 0.
    """
    linear = z + band / 2.0
    quad = (z + band) ** 2 / (2.0 * band)
    cost = torch.where(z > 0, linear, quad)
    cost = torch.where(z < -band, torch.zeros_like(z), cost)
    return cost


def _violation_depth(
    sdf_a: Tensor, sdf_b: Tensor, *, relation: str, tau: float
) -> Tensor:
    """Per-sample violation depth D (> 0 = violating).

    keepout (symmetric): D = min(d_a, d_b) = -smoothmax(sdf_a, sdf_b) — distance to
        the nearest of the two surfaces inside the overlap (invariant to A<->B).
    contain (asymmetric, A inside B): D = sdf_b — how far a body-A sample point is
        OUTSIDE B (> 0 = protruding). Recovers the proven clearance_chomp metric
        (integrate over A's box, depth = obstacle SDF). sdf_a is unused for depth;
        A only supplies the integration region.
    """
    if relation == "contain":
        return sdf_b
    return -_smooth_max(sdf_a, sdf_b, tau)  # keepout


def _integrand(
    sdf_a: Tensor,
    sdf_b: Tensor,
    *,
    kind: str,
    relation: str,
    band: float,
    standoff: float,
    tau: float,
) -> Tensor:
    """Per-sample integrand g(p).

    depth:  c(D + standoff), D = _violation_depth(relation)
    volume: keepout -> sigmoid(-sdf_a/band)*sigmoid(-sdf_b/band) (product of two
            sigmoids); contain -> sigmoid(sdf_b/band) (fraction of A outside B)

    Note for keepout the two kinds are genuinely different integrands (plan C1):
    volume keeps the product-of-sigmoids form because sigmoid(min(a,b)) !=
    sigmoid(a)*sigmoid(b).
    """
    if kind == "volume":
        if relation == "contain":
            return torch.sigmoid(sdf_b / band)
        return torch.sigmoid(-sdf_a / band) * torch.sigmoid(-sdf_b / band)
    # depth
    depth = _violation_depth(sdf_a, sdf_b, relation=relation, tau=tau)
    z = depth + standoff
    return _chomp_cost(z, band)


def sdf_overlap_integral(
    shape_a: Shape,
    shape_b: Shape,
    bounds_min: Tensor,
    bounds_max: Tensor,
    *,
    kind: str = "depth",
    reduce: str = "mean",
    relation: str = "keepout",
    band: float = 0.01,
    standoff: float = 0.0,
    base_res: int = 8,
    levels: int = 1,
    step: int = 1,
    lipschitz: float = 1.2,
    smooth_max_tau: float = 0.001,
    region: str = "auto",
    aabb_a: tuple[Tensor, Tensor] | None = None,
    aabb_b: tuple[Tensor, Tensor] | None = None,
) -> OverlapIntegralResult:
    """Unified keep-out / overlap / containment integral over a sampled region.

    One shared sampler, two integrands (``kind``), three reductions (``reduce``),
    two relations (``relation``):

    | kind   | mean              | sum                 | max          |
    |--------|-------------------|---------------------|--------------|
    | depth  | loss (proven)     | raw depth integral  | certificate  |
    | volume | warn (fill-frac)  | overlap volume      | raise        |

    Relations (the violation-depth D, > 0 = violating):
    - ``"keepout"`` (symmetric): D = min(d_a, d_b) = -smoothmax(sdf_a, sdf_b),
      distance to the nearest of the two surfaces — invariant to A<->B swap.
      Region Omega = AABB(A) ∩ AABB(B).
    - ``"contain"`` (asymmetric, A inside B): D = sdf_b, how far a body-A sample
      point is OUTSIDE B. Reproduces the proven ``clearance_chomp`` (integrate the
      obstacle SDF over A's box). sdf_a only supplies the region; Omega = AABB(A).

    ``kind="depth"`` applies the C1 CHOMP cost ``c(D + standoff)``; ``standoff=0``
    reproduces the proven metric.

    Scale disclaimer (depth + reduce="mean"): the returned value is a *mean*
    cost over the whole region, but the cost is nonzero only within a thin band
    (~``band`` wide) around contact, so the mean tends to live at small
    small magnitudes. When using it as a training loss or a human-readable
    readout you will usually want to multiply it by a fixed factor (e.g. 1e3)
    to bring it onto a useful scale. This is a pure rescale; it does not change
    the gradient direction.

    Region: with ``region="auto"`` and explicit ``aabb_a``/``aabb_b`` the region is
    computed per batch row (per-row grid + per-row normalization). Otherwise
    ``bounds_min``/``bounds_max`` are used (shared grid across the batch). An empty
    region returns 0 with no SDF evals.

    Args:
        shape_a: First SDF shape (the body whose box is the region for "contain").
        shape_b: Second SDF shape (the obstacle/container for "contain").
        bounds_min: [3] or [B, 3] fallback region lower bounds.
        bounds_max: [3] or [B, 3] fallback region upper bounds.
        kind: "depth" (CHOMP cost) or "volume" (product-of-sigmoids).
        reduce: "mean" (Sigma g*cell_vol / V_Omega), "sum" (unnormalized integral),
            or "max" (per-leaf certificate, depth only).
        relation: "keepout" (symmetric overlap) or "contain" (A inside B).
        band: epsilon > 0 — CHOMP ramp width / sigmoid sharpness. Must be > 0.
        standoff: s >= 0 — required separation; shifts D -> D + s. s=0 reproduces
            the proven metric; s > 0 is NEW keep-out behaviour. Cost is exactly 0
            only when separation > s + band.
        base_res: Grid cells per axis at the coarsest level.
        levels: 1 = fixed uniform grid; >1 = octree refinement.
        step: Octree levels per refinement (subdivide by 2^step per axis).
        lipschitz: Lipschitz constant for cell culling / the certificate bound.
            >1 is conservative (CSG smooth-min / neural SDFs exceed 1).
        smooth_max_tau: scale of the bias-corrected smoothmax. Must be << band
            (default 1e-3 < 1e-2) so the -tau*log2 seam warp stays small.
        region: "auto" (use aabb_a/aabb_b per-row if given, else bounds) or
            "bounds" (force bounds_min/bounds_max, shared grid).
        aabb_a: optional (min [B,3], max [B,3]) explicit AABB of shape_a.
        aabb_b: optional (min [B,3], max [B,3]) explicit AABB of shape_b.

    Returns:
        OverlapIntegralResult with value [B] (+ witness_point/uncertainty).

    Raises:
        ValueError: invalid kind/reduce, band <= 0, or volume+max.
    """
    if kind not in _VALID_KINDS:
        raise ValueError(f"kind must be one of {_VALID_KINDS}, got {kind!r}")
    if reduce not in _VALID_REDUCE:
        raise ValueError(f"reduce must be one of {_VALID_REDUCE}, got {reduce!r}")
    if relation not in _VALID_RELATIONS:
        raise ValueError(
            f"relation must be one of {_VALID_RELATIONS}, got {relation!r}"
        )
    if band <= 0:
        raise ValueError(
            f"band must be > 0 (got {band}). The band->0 ReLU hinge is a limiting "
            "case, not a supported runtime value; use a small positive band."
        )
    if kind == "volume" and reduce == "max":
        raise ValueError(
            "reduce='max' is undefined for kind='volume' (max of a sigmoid "
            "indicator is meaningless). Use kind='depth' for a certificate."
        )
    if kind == "volume" and reduce == "mean" and relation == "keepout":
        warnings.warn(
            "kind='volume' with reduce='mean' returns the fill fraction of the "
            "AABB-intersection region (~1 for axis-aligned boxes) and rarely "
            "carries useful signal. Use reduce='sum' for the overlap volume.",
            stacklevel=2,
        )

    # Resolve the integration region.
    per_row, region_min, region_max = _resolve_region(
        bounds_min,
        bounds_max,
        region=region,
        relation=relation,
        aabb_a=aabb_a,
        aabb_b=aabb_b,
    )

    if per_row:
        if levels > 1:
            raise NotImplementedError(
                "Per-row region (region='auto' with per-shape AABBs) is only "
                "supported at levels=1 (fixed grid). Octree refinement over "
                "per-row regions is deferred; use region='bounds' for octree."
            )
        return _overlap_per_row(
            shape_a,
            shape_b,
            region_min,
            region_max,
            kind=kind,
            reduce=reduce,
            relation=relation,
            band=band,
            standoff=standoff,
            base_res=base_res,
            lipschitz=lipschitz,
            tau=smooth_max_tau,
        )

    return _overlap_shared(
        shape_a,
        shape_b,
        region_min,
        region_max,
        kind=kind,
        reduce=reduce,
        relation=relation,
        band=band,
        standoff=standoff,
        base_res=base_res,
        levels=levels,
        step=step,
        lipschitz=lipschitz,
        tau=smooth_max_tau,
    )


def _resolve_region(
    bounds_min: Tensor,
    bounds_max: Tensor,
    *,
    region: str,
    relation: str,
    aabb_a: tuple[Tensor, Tensor] | None,
    aabb_b: tuple[Tensor, Tensor] | None,
) -> tuple[bool, Tensor, Tensor]:
    """Resolve the integration region.

    Returns (per_row, region_min, region_max). When per_row is False the region
    tensors are [3]; when True they are [B, 3]. For "keepout" the auto region is
    Omega = AABB(A) ∩ AABB(B); for "contain" it is AABB(A) (the body box).
    """
    if region == "auto" and relation == "contain" and aabb_a is not None:
        return True, aabb_a[0], aabb_a[1]
    if region == "auto" and aabb_a is not None and aabb_b is not None:
        a_min, a_max = aabb_a
        b_min, b_max = aabb_b
        region_min = torch.maximum(a_min, b_min)  # [B, 3]
        region_max = torch.minimum(a_max, b_max)  # [B, 3]
        return True, region_min, region_max

    # Shared region from bounds. Accept [3] or [B,3]; collapse a shared [B,3].
    if bounds_min.ndim == 2:
        if bounds_min.shape[0] == 1:
            return False, bounds_min[0], bounds_max[0]
        # genuinely per-row bounds
        return True, bounds_min, bounds_max
    return False, bounds_min, bounds_max


def _reduce_value(accum: Tensor, v_region: Tensor, reduce: str) -> Tensor:
    """Apply mean / sum normalization. mean guards 0/0 -> 0."""
    if reduce == "sum":
        return accum
    # mean: accum / V_region, guarded against degenerate (zero-volume) regions
    safe = v_region.clamp_min(torch.finfo(accum.dtype).tiny)
    out = accum / safe
    return torch.where(v_region > 0, out, torch.zeros_like(out))


def _overlap_shared(
    shape_a: Shape,
    shape_b: Shape,
    region_min: Tensor,
    region_max: Tensor,
    *,
    kind: str,
    reduce: str,
    relation: str,
    band: float,
    standoff: float,
    base_res: int,
    levels: int,
    step: int,
    lipschitz: float,
    tau: float,
) -> OverlapIntegralResult:
    """Octree integral on a grid shared across the batch (region [3])."""
    # Empty region -> 0, no SDF evals.
    size = region_max - region_min
    if bool((size <= 0).any()):
        # Determine batch size cheaply from a single SDF eval at the center.
        center = ((region_min + region_max) / 2).reshape(1, 3)
        s_a = shape_a(center)
        s_b = shape_b(center)
        B = max(s_a.shape[0], s_b.shape[0])
        zeros = torch.zeros(B, device=s_a.device, dtype=s_a.dtype)
        return OverlapIntegralResult(value=zeros, witness_point=None, uncertainty=zeros)

    n_children = (2**step) ** 3
    factor = 2**step

    centers, half_size = _make_grid(region_min, region_max, base_res)
    sdf_a = shape_a(centers)  # [B, N]
    sdf_b = shape_b(centers)
    B = max(sdf_a.shape[0], sdf_b.shape[0])
    device = sdf_a.device
    dtype = sdf_a.dtype
    v_region = size.prod()

    if kind == "volume":
        return _volume_octree(
            shape_a,
            shape_b,
            centers,
            half_size,
            sdf_a,
            sdf_b,
            B,
            v_region,
            reduce=reduce,
            relation=relation,
            band=band,
            levels=levels,
            step=step,
            lipschitz=lipschitz,
            n_children=n_children,
            factor=factor,
        )

    if reduce == "max":
        return _depth_max_octree(
            shape_a,
            shape_b,
            centers,
            half_size,
            sdf_a,
            sdf_b,
            B,
            relation=relation,
            standoff=standoff,
            levels=levels,
            step=step,
            lipschitz=lipschitz,
            tau=tau,
            n_children=n_children,
            factor=factor,
        )

    # depth, reduce in {mean, sum}: integrate the C1 cost, refining band-straddling cells.
    accum = torch.zeros(B, device=device, dtype=dtype)
    unc = torch.zeros(B, device=device, dtype=dtype)
    active = torch.ones(B, centers.shape[0], dtype=torch.bool, device=device)

    for level in range(levels):
        if level > 0:
            sdf_a = shape_a(centers)
            sdf_b = shape_b(centers)

        cell_vol = (half_size * 2).prod()
        half_diag = half_size.norm()
        r = lipschitz * half_diag

        depth = _violation_depth(sdf_a, sdf_b, relation=relation, tau=tau)  # [B, N]
        z = depth + standoff
        cost = _chomp_cost(z, band)

        if level == levels - 1:
            accum = accum + (active.float() * cost).sum(-1) * cell_vol
            unc = unc + active.float().sum(-1) * cell_vol
        else:
            # A cell is "straddling" if its Lipschitz z-interval [z-r, z+r]
            # intersects the band joints [-band, 0] (where c has a curvature kink).
            straddle = ((z - r) <= 0) & ((z + r) >= -band)
            resolved = active & ~straddle
            accum = accum + (resolved.float() * cost).sum(-1) * cell_vol
            active = active & straddle

            any_active = active.any(dim=0)
            if not bool(any_active.any()):
                break

            mixed_idx = any_active.nonzero(as_tuple=True)[0]
            centers = _subdivide_cells(centers[mixed_idx], half_size, step=step)
            active = active[:, mixed_idx].repeat_interleave(n_children, dim=1)
            half_size = half_size / factor

    value = _reduce_value(accum, v_region, reduce)
    return OverlapIntegralResult(value=value, witness_point=None, uncertainty=unc)


def _volume_octree(
    shape_a: Shape,
    shape_b: Shape,
    centers: Tensor,
    half_size: Tensor,
    sdf_a: Tensor,
    sdf_b: Tensor,
    B: int,
    v_region: Tensor,
    *,
    reduce: str,
    relation: str,
    band: float,
    levels: int,
    step: int,
    lipschitz: float,
    n_children: int,
    factor: int,
) -> OverlapIntegralResult:
    """Volume integrand with Lipschitz inside/outside fast-resolve.

    keepout: weight = sigmoid(-sdf_a/eps)*sigmoid(-sdf_b/eps) (overlap volume).
    contain: weight = sigmoid(sdf_b/eps) (volume of A outside B = protrusion).
    """
    device = sdf_a.device
    dtype = sdf_a.dtype
    volume = torch.zeros(B, device=device, dtype=dtype)
    uncertainty = torch.zeros(B, device=device, dtype=dtype)
    active = torch.ones(B, centers.shape[0], dtype=torch.bool, device=device)

    for level in range(levels):
        if level > 0:
            sdf_a = shape_a(centers)
            sdf_b = shape_b(centers)

        cell_vol = (half_size * 2).prod()
        half_diag = half_size.norm()
        r = lipschitz * half_diag

        if relation == "contain":
            full = sdf_b > r  # fully outside B -> weight 1 (protrusion)
            zero = sdf_b < -r  # fully inside B -> weight 0
        else:
            full = (sdf_a < -r) & (sdf_b < -r)  # inside both -> weight 1
            zero = (sdf_a > r) | (sdf_b > r)  # outside either -> weight 0

        resolved_full = active & full
        volume = volume + resolved_full.float().sum(-1) * cell_vol

        newly_resolved = full | zero
        active = active & ~newly_resolved

        if level == levels - 1:
            if relation == "contain":
                w = torch.sigmoid(sdf_b / band)
            else:
                w = torch.sigmoid(-sdf_a / band) * torch.sigmoid(-sdf_b / band)
            volume = volume + (active.float() * w).sum(-1) * cell_vol
            uncertainty = active.float().sum(-1) * cell_vol
        else:
            any_active = active.any(dim=0)
            if not bool(any_active.any()):
                break
            mixed_idx = any_active.nonzero(as_tuple=True)[0]
            centers = _subdivide_cells(centers[mixed_idx], half_size, step=step)
            active = active[:, mixed_idx].repeat_interleave(n_children, dim=1)
            half_size = half_size / factor

    value = _reduce_value(volume, v_region, reduce)
    return OverlapIntegralResult(
        value=value, witness_point=None, uncertainty=uncertainty
    )


def _depth_max_octree(
    shape_a: Shape,
    shape_b: Shape,
    centers: Tensor,
    half_size: Tensor,
    sdf_a: Tensor,
    sdf_b: Tensor,
    B: int,
    *,
    relation: str,
    standoff: float,
    levels: int,
    step: int,
    lipschitz: float,
    tau: float,
    n_children: int,
    factor: int,
) -> OverlapIntegralResult:
    """Per-leaf depth certificate (reduce='max', depth only).

    value = max_leaf center_depth (deepest sampled penetration; standoff-shifted).
    certified_max = max_leaf (center_depth + lipschitz*half_diag) over ALL leaves.
    uncertainty = certified_max - value. Certifiably clear iff certified_max < 0.
    """
    device = sdf_a.device
    dtype = sdf_a.dtype
    neg_inf = torch.full((B,), float("-inf"), device=device, dtype=dtype)
    best_lower = neg_inf.clone()
    certified_upper = neg_inf.clone()
    witness = torch.zeros(B, 3, device=device, dtype=dtype)
    active = torch.ones(B, centers.shape[0], dtype=torch.bool, device=device)

    for level in range(levels):
        if level > 0:
            sdf_a = shape_a(centers)
            sdf_b = shape_b(centers)

        half_diag = half_size.norm()
        r = lipschitz * half_diag

        depth = (
            _violation_depth(sdf_a, sdf_b, relation=relation, tau=tau) + standoff
        )  # [B, N]
        masked = torch.where(active, depth, neg_inf[:, None])

        # Update best lower bound + witness from this level's centers.
        lvl_max, lvl_arg = masked.max(dim=1)  # [B]
        improved = lvl_max > best_lower
        best_lower = torch.where(improved, lvl_max, best_lower)
        # Witness: center of the argmax cell (only update improved rows).
        cand_pts = centers[lvl_arg]  # [B, 3]
        witness = torch.where(improved[:, None], cand_pts, witness)

        upper = depth + r  # [B, N]
        if level == levels - 1:
            leaf_upper = torch.where(active, upper, neg_inf[:, None]).max(dim=1).values
            certified_upper = torch.maximum(certified_upper, leaf_upper)
        else:
            # Refine only cells that could still contain a deeper point.
            candidate = active & (upper >= best_lower[:, None])
            leaf = active & ~candidate  # resolved leaves this level
            leaf_upper = torch.where(leaf, upper, neg_inf[:, None]).max(dim=1).values
            certified_upper = torch.maximum(certified_upper, leaf_upper)

            active = candidate
            any_active = active.any(dim=0)
            if not bool(any_active.any()):
                break
            mixed_idx = any_active.nonzero(as_tuple=True)[0]
            centers = _subdivide_cells(centers[mixed_idx], half_size, step=step)
            active = active[:, mixed_idx].repeat_interleave(n_children, dim=1)
            half_size = half_size / factor

    uncertainty = certified_upper - best_lower
    return OverlapIntegralResult(
        value=best_lower, witness_point=witness, uncertainty=uncertainty
    )


def _overlap_per_row(
    shape_a: Shape,
    shape_b: Shape,
    region_min: Tensor,
    region_max: Tensor,
    *,
    kind: str,
    reduce: str,
    relation: str,
    band: float,
    standoff: float,
    base_res: int,
    lipschitz: float,
    tau: float,
) -> OverlapIntegralResult:
    """Fixed-grid (levels=1) integral on a per-row region (region [B, 3])."""
    B = region_min.shape[0]
    device = region_min.device
    dtype = region_min.dtype
    size = region_max - region_min  # [B, 3]
    empty = (size <= 0).any(dim=-1)  # [B]

    if bool(empty.all()):
        zeros = torch.zeros(B, device=device, dtype=dtype)
        return OverlapIntegralResult(value=zeros, witness_point=None, uncertainty=zeros)

    # Clamp empty rows to a tiny non-degenerate box so the grid builder is valid;
    # results for those rows are masked to 0 afterwards.
    safe_max = torch.where(empty[:, None], region_min + 1.0, region_max)
    centers, half_size = _make_grid_per_row(region_min, safe_max, base_res)  # [B,N,3]
    sdf_a = shape_a(centers)  # [B, N]
    sdf_b = shape_b(centers)
    v_region = size.clamp_min(0).prod(dim=-1)  # [B]

    if reduce == "max":
        depth = (
            _violation_depth(sdf_a, sdf_b, relation=relation, tau=tau) + standoff
        )  # [B, N]
        half_diag = half_size.norm(dim=-1)  # [B]
        lvl_max, lvl_arg = depth.max(dim=1)  # [B]
        witness = torch.gather(
            centers, 1, lvl_arg[:, None, None].expand(-1, 1, 3)
        ).squeeze(1)  # [B, 3]
        certified = (depth + lipschitz * half_diag[:, None]).max(dim=1).values
        neg_inf = torch.full((B,), float("-inf"), device=device, dtype=dtype)
        value = torch.where(empty, neg_inf, lvl_max)
        uncertainty = torch.where(empty, torch.zeros_like(value), certified - lvl_max)
        return OverlapIntegralResult(
            value=value, witness_point=witness, uncertainty=uncertainty
        )

    g = _integrand(
        sdf_a,
        sdf_b,
        kind=kind,
        relation=relation,
        band=band,
        standoff=standoff,
        tau=tau,
    )
    cell_vol = (half_size * 2).prod(dim=-1)  # [B]
    accum = g.sum(dim=-1) * cell_vol  # [B]
    accum = torch.where(empty, torch.zeros_like(accum), accum)
    value = _reduce_value(accum, v_region, reduce)
    unc = torch.where(empty, torch.zeros_like(value), v_region)  # crude slack
    return OverlapIntegralResult(value=value, witness_point=None, uncertainty=unc)


# ─────────────────────────────────────────────────────────────────────────────
# Swept CHOMP: sdf_overlap_integral_swept
# ─────────────────────────────────────────────────────────────────────────────

_VALID_MODES = ("grid", "hexadecatree")
_MAX_HEXADECATREE_CELLS = 16_000_000


def _path_translations_batch(path: Any, t_vals: Tensor) -> Tensor:
    """Vectorized translations for all t values without Python loop.

    Args:
        path: LinearPath or CubicBezierPath (duck-typed).
        t_vals: [C] t values in [0, 1].

    Returns:
        [B, C, 3] translation tensors.
    """
    p1 = getattr(path, "p1", None)
    if p1 is not None:
        # CubicBezierPath
        t = t_vals  # [C]
        omt = 1.0 - t
        w1 = 3.0 * omt**2 * t  # [C]
        w2 = 3.0 * omt * t**2
        w3 = t**3
        return (
            w1[None, :, None] * path.p1[:, None, :]
            + w2[None, :, None] * path.p2[:, None, :]
            + w3[None, :, None] * path.p3[:, None, :]
        )  # [B, C, 3]
    # LinearPath: trans(t) = t * translate_by
    return t_vals[None, :, None] * path.translate_by[:, None, :]  # [B, C, 3]


def _trapezoidal_weights(all_trans: Tensor) -> Tensor:
    """Trapezoidal arc-length weights from segment lengths.

    Args:
        all_trans: [B, N, 3] translations at N uniform frames.

    Returns:
        [B, N] weights (sum ≈ path arc length).
    """
    B, N, _ = all_trans.shape
    segs = (all_trans[:, 1:, :] - all_trans[:, :-1, :]).norm(dim=-1)  # [B, N-1]
    w = torch.zeros(B, N, device=all_trans.device, dtype=all_trans.dtype)
    w[:, 0] = segs[:, 0] / 2
    if N > 2:
        w[:, 1:-1] = (segs[:, :-1] + segs[:, 1:]) / 2
    w[:, -1] = segs[:, -1] / 2
    return w


def _path_v_max(path: Any) -> Tensor:
    """Conservative upper bound on max_t ||d_translation/dt|| (detached).

    LinearPath: constant velocity = ||translate_by||.
    CubicBezierPath: control-polygon bound — B'(t) is a quadratic Bezier
        with control points 3*p1, 3*(p2-p1), 3*(p3-p2). Since Bezier curves
        stay within the convex hull of their control points, the max speed is
        bounded by the max norm of the control points (A3 audit correction).

    Returns:
        Scalar tensor, detached (used for pruning bounds, not gradient).
    """
    p1 = getattr(path, "p1", None)
    if p1 is not None:
        cp0 = 3.0 * path.p1  # [B, 3]
        cp1 = 3.0 * (path.p2 - path.p1)
        cp2 = 3.0 * (path.p3 - path.p2)
        norms = torch.stack(
            [cp0.norm(dim=-1), cp1.norm(dim=-1), cp2.norm(dim=-1)], dim=1
        )  # [B, 3]
        return norms.max().detach()
    return path.translate_by.norm(dim=-1).max().detach()


def _leaf_arc_length(path: Any, t_c: Tensor, half_t: float) -> Tensor:
    """Exact arc length within each leaf temporal interval [t_c - h, t_c + h].

    Args:
        path: path object.
        t_c: [C] leaf temporal centers.
        half_t: temporal half-size of the leaf.

    Returns:
        [B, C] arc lengths (attached to path parameters for gradient).
    """
    t_lo = (t_c - half_t).clamp(0.0, 1.0)
    t_hi = (t_c + half_t).clamp(0.0, 1.0)
    trans_lo = _path_translations_batch(path, t_lo)  # [B, C, 3]
    trans_hi = _path_translations_batch(path, t_hi)  # [B, C, 3]
    return (trans_hi - trans_lo).norm(dim=-1)  # [B, C]


def _subdivide_cells_4d(
    centers_4d: Tensor,
    half_xyz: Tensor,
    half_t: float,
    step: int = 1,
) -> tuple[Tensor, Tensor, float]:
    """Split each 4D cell into (2^step)^4 sub-cells.

    Separate from ``_subdivide_cells`` — DO NOT merge; that function has 3 callers
    expecting [C,3] / [3] layout (C1 audit correction).

    Args:
        centers_4d: [M, 4] (x, y, z, t) cell centers.
        half_xyz: [3] spatial half-sizes per axis.
        half_t: temporal half-size (float).
        step: levels per subdivision (default 1 → 2^4 = 16 children).

    Returns:
        (new_centers [M*(2^step)^4, 4], new_half_xyz [3], new_half_t float)
    """
    n = 2**step
    new_half_xyz = half_xyz / n
    new_half_t = half_t / n

    ticks = torch.arange(
        1 - n, n, 2, dtype=centers_4d.dtype, device=centers_4d.device
    ).float()
    ox, oy, oz, ot = torch.meshgrid(ticks, ticks, ticks, ticks, indexing="ij")
    spatial_offs = (
        torch.stack([ox, oy, oz], dim=-1).reshape(-1, 3) * new_half_xyz[None, :]
    )  # [n^4, 3]
    temporal_offs = ot.reshape(-1, 1) * new_half_t  # [n^4, 1]
    offsets = torch.cat([spatial_offs, temporal_offs], dim=-1)  # [n^4, 4]

    new_centers = (centers_4d[:, None, :] + offsets[None, :, :]).reshape(-1, 4)
    return new_centers, new_half_xyz, new_half_t


def _swept_grid_folded(
    shape_a: Shape,
    shape_b: Shape,
    bounds_min: Tensor,
    bounds_max: Tensor,
    all_trans: Tensor,
    weights: Tensor,
    *,
    kind: str,
    relation: str,
    reduce: str,
    band: float,
    standoff: float,
    base_res: int,
    tau: float,
) -> OverlapIntegralResult:
    """Grid mode swept integral (levels=1) using folded [B, N*N_grid] evaluation.

    ``centers`` is a body-frame grid over bounds_min/max (A's AABB).  For each
    frame k, shape_b is evaluated at world positions ``centers + trans_k`` so
    that translation changes the cost — giving gradient w.r.t. path parameters.
    shape_a is evaluated in body frame (static across frames).  Single shape_a
    and shape_b kernel call regardless of N (C2 audit correction).
    """
    B, N, _ = all_trans.shape
    centers, half_size = _make_grid(bounds_min, bounds_max, base_res)  # [N_grid,3], [3]
    N_grid = centers.shape[0]
    device = centers.device
    dtype = centers.dtype

    # shape_a in body frame (static across frames): [B, N_grid]
    sdf_a_base = shape_a(centers)
    sdf_a_all = sdf_a_base[:, None, :].expand(B, N, N_grid)  # [B, N, N_grid]

    # shape_b at world positions (centers + trans_k) — varies with translation.
    # [B, N, N_grid, 3] → [B, N*N_grid, 3]
    world_pos = (
        centers[None, None, :, :] + all_trans[:, :, None, :]
    )  # [B, N, N_grid, 3]
    world_flat = world_pos.reshape(B, N * N_grid, 3)
    sdf_b_flat = shape_b(world_flat)  # [B, N*N_grid]
    sdf_b_all = sdf_b_flat.reshape(B, N, N_grid)  # [B, N, N_grid]

    # Integrand over [B, N, N_grid]
    g = _integrand(
        sdf_a_all.reshape(B * N, N_grid),
        sdf_b_all.reshape(B * N, N_grid),
        kind=kind,
        relation=relation,
        band=band,
        standoff=standoff,
        tau=tau,
    ).reshape(B, N, N_grid)

    # Per-frame spatial integral: [B, N]
    cell_vol = (half_size * 2).prod()
    v_region = (bounds_max - bounds_min).prod()
    cost_k = g.sum(dim=-1) * cell_vol  # [B, N] unnormalized integral per frame

    if reduce == "mean":
        safe_v = v_region.clamp_min(torch.finfo(dtype).tiny)
        cost_k = cost_k / safe_v

    # Temporal reduction with trapezoidal weights
    total = (cost_k * weights).sum(dim=-1)  # [B]

    if reduce == "mean":
        path_len = weights.sum(dim=-1).clamp_min(torch.finfo(dtype).tiny)
        total = total / path_len

    # t_worst: frame with highest per-frame cost (detached for non-differentiable argmax)
    t_worst_idx = cost_k.detach().argmax(dim=-1)  # [B]
    t_grid = torch.linspace(0.0, 1.0, N, device=device, dtype=dtype)
    t_worst = t_grid[t_worst_idx]  # [B]

    return OverlapIntegralResult(
        value=total, witness_point=None, uncertainty=None, t_worst=t_worst
    )


def _swept_grid_sequential(
    shape_a: Shape,
    shape_b: Shape,
    bounds_min: Tensor,
    bounds_max: Tensor,
    all_trans: Tensor,
    weights: Tensor,
    *,
    kind: str,
    relation: str,
    reduce: str,
    band: float,
    standoff: float,
    lipschitz: float,
    base_res: int,
    levels: int,
    step: int,
    tau: float,
) -> OverlapIntegralResult:
    """Grid mode swept integral (levels>1) using N sequential _overlap_shared calls."""
    from ..transform.paths import LinearPath, move_along_path

    B, N, _ = all_trans.shape
    device = bounds_min.device
    dtype = bounds_min.dtype
    cost_frames = torch.zeros(B, N, device=device, dtype=dtype)

    for k in range(N):
        trans_k = all_trans[:, k, :]  # [B, 3]
        path_k = LinearPath(translate_by=trans_k)
        t_one = torch.ones(B, 1, device=device, dtype=dtype)
        posed_a = move_along_path(shape_a, path_k, t_one)

        result_k = _overlap_shared(
            posed_a,
            shape_b,
            bounds_min,
            bounds_max,
            kind=kind,
            reduce="sum",
            relation=relation,
            band=band,
            standoff=standoff,
            base_res=base_res,
            levels=levels,
            step=step,
            lipschitz=lipschitz,
            tau=tau,
        )
        cost_frames[:, k] = result_k.value  # [B]

    v_region = (bounds_max - bounds_min).prod()
    if reduce == "mean":
        safe_v = v_region.clamp_min(torch.finfo(dtype).tiny)
        cost_frames = cost_frames / safe_v

    total = (cost_frames * weights).sum(dim=-1)
    if reduce == "mean":
        path_len = weights.sum(dim=-1).clamp_min(torch.finfo(dtype).tiny)
        total = total / path_len

    t_worst_idx = cost_frames.detach().argmax(dim=-1)
    t_grid = torch.linspace(0.0, 1.0, N, device=device, dtype=dtype)
    t_worst = t_grid[t_worst_idx]
    return OverlapIntegralResult(
        value=total, witness_point=None, uncertainty=None, t_worst=t_worst
    )


def _depth_chomp_hexadecatree(
    shape_a: Shape,
    shape_b: Shape,
    path: Any,
    bounds_min: Tensor,
    bounds_max: Tensor,
    v_max: Tensor,
    *,
    kind: str,
    relation: str,
    band: float,
    standoff: float,
    lipschitz: float,
    levels: int,
    base_res: int,
    step: int,
    n_t_init: int = 8,
    tau: float = 1e-3,
    velocity_weight: bool = True,
) -> OverlapIntegralResult:
    """4D Lipschitz-guided swept CHOMP integral (hexadecatree).

    ``bounds_min/max`` is the body-frame AABB of shape_a.  For each 4D cell,
    shape_a is evaluated in body frame (static) and shape_b is evaluated at
    world positions ``x_c + trans(t_c)`` so that translation affects the cost.

    Pruning:
      (1a) sdf_b(x_c + trans(t_c)) + L*(h_xyz + v_max*h_t) + standoff < -band
           -> certifiably deep inside B for all (x,t) in cell -> cost=0
      (2)  sdf_a(x_c) - L*h_xyz > 0
           -> A never covers body-frame cell (body-frame sdf_a is time-independent)

    At each intermediate level, cells not straddling the cost kink are resolved
    immediately and accumulated; only straddling cells are refined further.
    This "resolve-at-each-level" pattern matches _overlap_shared and fixes the
    systematic under-accumulation when most cells resolve before the final level.

    Arc-length at leaf: ||trans(t_c+h_t) - trans(t_c-h_t)|| (A4 correction).
    When velocity_weight=False, uses uniform measure 2*h_t per leaf.
    v_max is detached (E3 correction).
    """
    device = bounds_min.device
    dtype = bounds_min.dtype
    B = path.batch_size

    # Initial spatial grid
    centers_s, half_xyz = _make_grid(bounds_min, bounds_max, base_res)  # [N_s,3], [3]
    N_s = centers_s.shape[0]

    # Initial temporal grid
    half_t = 0.5 / n_t_init
    t_c_1d = torch.linspace(half_t, 1.0 - half_t, n_t_init, device=device, dtype=dtype)

    # Build initial 4D cell centers [N_s * N_t, 4]
    xs_exp = centers_s.unsqueeze(1).expand(N_s, n_t_init, 3)  # [N_s, N_t, 3]
    ts_exp = t_c_1d.unsqueeze(0).expand(N_s, n_t_init)  # [N_s, N_t]
    centers_4d = torch.cat(
        [xs_exp.reshape(-1, 3), ts_exp.reshape(-1, 1)], dim=-1
    )  # [N_s*N_t, 4]

    accum = torch.zeros(B, device=device, dtype=dtype)
    # Track the time of the largest single-leaf contribution per batch element so
    # the swept solve can report a worst-case t (the hexadecatree refines
    # adaptively, so this is the t_c of the max-contribution leaf, not a grid
    # node). best_cost stays -inf for batch elements with no overlap anywhere.
    best_cost = torch.full((B,), float("-inf"), device=device, dtype=dtype)
    best_t = torch.zeros(B, device=device, dtype=dtype)

    def _update_worst_t(contrib: Tensor, t_cells: Tensor) -> None:
        """Update (best_cost, best_t) from a [B, C] per-leaf contribution block."""
        nonlocal best_cost, best_t
        if contrib.shape[-1] == 0:
            return
        vals, idx = contrib.detach().max(dim=-1)  # [B], [B]
        cand_t = t_cells[idx]  # [B]
        take = vals > best_cost
        best_t = torch.where(take, cand_t, best_t)
        best_cost = torch.where(take, vals, best_cost)

    for level in range(levels):
        C = centers_4d.shape[0]
        if C > _MAX_HEXADECATREE_CELLS:
            raise RuntimeError(
                f"Hexadecatree cell count {C} exceeds hard cap {_MAX_HEXADECATREE_CELLS}. "
                "Reduce levels, base_res, or n_t_init."
            )

        x_c = centers_4d[:, :3]  # [C, 3]
        t_c = centers_4d[:, 3]  # [C]

        # shape_a in body frame (static across time): [B, C]
        sdf_a = shape_a(x_c)

        # shape_b at world positions (body frame + translation): [B, C]
        trans = _path_translations_batch(path, t_c)  # [B, C, 3]
        world_pos_c = x_c[None, :, :] + trans  # [B, C, 3]
        sdf_b = shape_b(world_pos_c)  # [B, C]

        # Lipschitz bounds
        half_diag_xyz = float(half_xyz.norm().item())
        r_xyz = lipschitz * half_diag_xyz
        r_t = float((lipschitz * v_max * half_t).item())

        # Prune (1a): sdf_b at world pos is bounded spatially by r_xyz and
        #   temporally by r_t (sdf_b Lipschitz in space; trans Lipschitz by v_max).
        prune_1a = ((sdf_b + r_xyz + r_t + standoff) < -band).all(dim=0)  # [C]

        # Prune (2): body-frame sdf_a is time-independent -> only spatial bound r_xyz.
        prune_2 = (sdf_a - r_xyz > 0).all(dim=0)  # [C]

        prune = prune_1a | prune_2
        active = ~prune  # [C]

        cell_vol = (half_xyz * 2).prod()

        if level == levels - 1 or not bool(active.any()):
            # Final level: accumulate all active leaves
            if bool(active.any()):
                g = _integrand(
                    sdf_a[:, active],
                    sdf_b[:, active],
                    kind=kind,
                    relation=relation,
                    band=band,
                    standoff=standoff,
                    tau=tau,
                )  # [B, C_active]
                C_active = int(active.sum())
                if velocity_weight:
                    arc_len = _leaf_arc_length(
                        path, t_c[active], half_t
                    )  # [B, C_active]
                else:
                    arc_len = torch.full(
                        (B, C_active), 2 * half_t, device=device, dtype=dtype
                    )
                contrib = g * arc_len * cell_vol  # [B, C_active]
                _update_worst_t(contrib, t_c[active])
                accum = accum + contrib.sum(dim=-1)
            break

        # ── Straddle check: which active cells need refinement? ────────────
        # Lipschitz interval for z = sdf_b + standoff over the 4D cell:
        #   z can shift by at most r = r_xyz + r_t from the cell center value.
        r = r_xyz + r_t
        z = sdf_b + standoff  # [B, C]
        z_lo = z - r
        z_hi = z + r
        # Cost kink region: [-band, 0]. A cell straddles if any batch element's
        # interval overlaps this region.
        straddle_cost = ((z_lo <= 0) & (z_hi >= -band)).any(dim=0)  # [C]
        # A's surface may pass through the cell (sdf_a in body frame, time-static)
        straddle_a = (sdf_a.abs() < r_xyz).any(dim=0)  # [C]
        straddle = straddle_cost | straddle_a  # [C]

        # "resolved" = active but certifiably non-straddling → accumulate now
        resolved = active & ~straddle
        if bool(resolved.any()):
            g_r = _integrand(
                sdf_a[:, resolved],
                sdf_b[:, resolved],
                kind=kind,
                relation=relation,
                band=band,
                standoff=standoff,
                tau=tau,
            )  # [B, C_res]
            C_res = int(resolved.sum())
            if velocity_weight:
                arc_r = _leaf_arc_length(path, t_c[resolved], half_t)
            else:
                arc_r = torch.full((B, C_res), 2 * half_t, device=device, dtype=dtype)
            contrib_r = g_r * arc_r * cell_vol  # [B, C_res]
            _update_worst_t(contrib_r, t_c[resolved])
            accum = accum + contrib_r.sum(dim=-1)

        # Subdivide only straddling active cells for next level
        active = active & straddle
        if not bool(active.any()):
            break

        centers_4d = centers_4d[active]
        centers_4d, half_xyz, half_t = _subdivide_cells_4d(
            centers_4d, half_xyz, half_t, step
        )

    # best_t defaults to 0 for batch elements with no overlap (best_cost == -inf).
    return OverlapIntegralResult(
        value=accum, witness_point=None, uncertainty=None, t_worst=best_t
    )


@dataclass
class SweptOverlapSequenceResult:
    """Swept CHOMP overlap of one moving body against several static bodies.

    Batched over the static bodies (element ``b`` is the moving body checked
    against ``bodies[b]``), left unaggregated so the caller picks the reduction.

    Attributes:
        bodies: Static body names, one per batch element.
        value: [N] swept CHOMP overlap cost against each static body.
        t_worst: [N] path parameter of the worst-cost frame against each body.
    """

    bodies: list[str]
    value: Tensor
    t_worst: Tensor

    def worst(self) -> tuple[str, float, float]:
        """Return ``(body, value, t)`` for the highest-cost static body.

        Raises:
            ValueError: if there are no bodies (nothing to compare against).
        """
        if not self.bodies:
            raise ValueError("No static bodies to reduce over.")
        idx = int(self.value.argmax().item())
        return self.bodies[idx], float(self.value[idx]), float(self.t_worst[idx])


def _stack_static_shapes(shapes: list[Shape]) -> Shape:
    """Stack N batch-1 shapes into one batch-N shape (element ``b`` → ``shapes[b]``).

    Each underlying shape is evaluated once, on its own batch slice, so the cost
    is N tree evaluations — no N² blow-up. Used to check one swept body against
    several distinct static bodies in a single batched solve.
    """
    n = len(shapes)

    def sdf_fn(p: Tensor) -> Tensor:  # [N, K, 3] -> [N, K]
        return torch.cat([shapes[b](p[b : b + 1]) for b in range(n)], dim=0)

    return Shape(sdf_fn, batch_size=n)


def _broadcast_shape(shape: Shape, n: int) -> Shape:
    """Wrap a batch-1 shape so it evaluates over a batch of ``n`` identical copies.

    The moving body is the same across all static comparisons, so its SDF is
    evaluated once over all ``N·K`` points (no per-element loop).
    """

    def sdf_fn(p: Tensor) -> Tensor:  # [N, K, 3] -> [N, K]
        b, k, _ = p.shape
        return shape(p.reshape(1, b * k, 3)).reshape(b, k)

    return Shape(sdf_fn, batch_size=n)


def _repeat_path(path: Any, n: int) -> Any:
    """Repeat a batch-1 path's control points to batch ``n`` (same curve, N copies)."""
    if isinstance(path, LinearPath):
        return LinearPath(
            translate_by=path.translate_by.repeat(n, 1),
            rotate_by_axis=path.rotate_by_axis,
            rotate_by_angle=(
                None
                if path.rotate_by_angle is None
                else path.rotate_by_angle.repeat(n, 1)
            ),
        )
    if isinstance(path, CubicBezierPath):
        return CubicBezierPath(
            p1=path.p1.repeat(n, 1),
            p2=path.p2.repeat(n, 1),
            p3=path.p3.repeat(n, 1),
            rotate_by_axis=path.rotate_by_axis,
            rotate_by_angle=(
                None
                if path.rotate_by_angle is None
                else path.rotate_by_angle.repeat(n, 1)
            ),
        )
    raise TypeError(
        f"Unsupported path type {type(path).__name__}. "
        f"Use LinearPath or CubicBezierPath."
    )


def sdf_overlap_integral_swept(
    shape_a: Shape,
    shape_b: Shape,
    path: Any,
    bounds_min: Tensor,
    bounds_max: Tensor,
    *,
    n_frames: int = 32,
    mode: str = "grid",
    kind: str = "depth",
    relation: str = "contain",
    reduce: str = "sum",
    band: float = 0.002,
    standoff: float = 0.0,
    lipschitz: float = 1.0,
    levels: int = 1,
    base_res: int = 31,
    step: int = 1,
    velocity_weight: bool = True,
    smooth_max_tau: float = 1e-3,
    n_t_init: int = 8,
) -> OverlapIntegralResult:
    """CHOMP overlap cost integrated over a translation path.

    Approximates  F = integral_0^1 cost(t) * ||v(t)|| dt  where
    cost(t) is the spatial CHOMP overlap integral of shape_a (posed at trans(t))
    against shape_b, and ||v(t)|| is the path speed (arc-length weight).

    Two modes:

    ``"grid"``: uniform temporal grid of ``n_frames`` frames.  Spatial integration
    by the same dense/octree grid as ``sdf_overlap_integral`` (``levels``,
    ``base_res``, ``step``).  At ``levels=1`` (default) all shape_a evaluations
    are folded into a single ``[B, N*N_grid, 3]`` kernel call — fast for training.
    At ``levels>1`` falls back to N sequential ``_overlap_shared`` calls (correct
    but slower; prefer hexadecatree for adaptive refinement).

    ``"hexadecatree"``: 4D Lipschitz-guided refinement over (x, y, z, t) cells.
    Prunes cells certifiably zero-cost (deep inside B) or uncovered by A.  Starts
    from ``base_res`` x ``n_t_init`` initial cells and refines to ``levels`` levels.

    Rotation guard: raises ``NotImplementedError`` if ``path.rotate_by_angle`` is not
    None — v_max computation does not account for angular velocity (E1 audit correction).

    Args:
        shape_a: Body to check (A; integration domain is its AABB from bounds).
        shape_b: Container (B; cost field is sdf_b for contain relation).
        path: LinearPath or CubicBezierPath (translation-only).
        bounds_min: [3] body-frame AABB lower bound of shape_a.  MUST be A's
            body AABB, not the world-space union of A+B extents.  Using a larger
            region causes grid mode to overcount (integrate outside A).
        bounds_max: [3] upper bounds of swept AABB.
        n_frames: Number of discrete time frames (grid mode).
        mode: ``"grid"`` or ``"hexadecatree"``.
        kind: ``"depth"`` (CHOMP C1 cost, recommended) or ``"volume"`` (sigmoid).
        relation: ``"contain"`` (A inside B, default) or ``"keepout"`` (A outside B).
        reduce: ``"sum"`` (arc-length integral, default) or ``"mean"`` (normalized).
        band: CHOMP ramp width / sigmoid sharpness. Must be > 0.
        standoff: Required separation (>= 0).
        lipschitz: Lipschitz constant of both SDFs.
        levels: Spatial octree levels (grid mode) or hexadecatree max levels.
        base_res: Grid cells per axis at coarsest level.
        step: Subdivisions per refinement level.
        velocity_weight: If False use uniform temporal weights (for diagnosis).
        smooth_max_tau: Smoothmax scale for keepout relation (unused here, reserved).
        n_t_init: Initial temporal grid size for hexadecatree mode.

    Returns:
        OverlapIntegralResult with value [B] and t_worst [B]. In grid mode
        t_worst is the worst temporal grid node; in hexadecatree mode it is the
        t_c of the max-contribution leaf (approximate, drives UI / worst-case
        inspection, not gradients).

    Raises:
        NotImplementedError: if path has rotation or mode/kind combination unsupported.
        ValueError: if mode/kind/reduce/band invalid.
        RuntimeError: if hexadecatree cell cap exceeded.
    """
    warnings.warn(
        "sdf_overlap_integral_swept is deprecated and will be removed; use a `type: interference` entry with `path:` (prog.evaluate_interferences) instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    if getattr(path, "rotate_by_angle", None) is not None:
        raise NotImplementedError(
            "sdf_overlap_integral_swept does not support paths with rotation. "
            "Set rotate_by_angle=None. Rotation support is deferred (v_max would "
            "need to include angular velocity contribution)."
        )

    if mode not in _VALID_MODES:
        raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")
    if kind not in _VALID_KINDS:
        raise ValueError(f"kind must be one of {_VALID_KINDS}, got {kind!r}")
    if reduce not in ("sum", "mean"):
        raise ValueError(f"reduce must be 'sum' or 'mean' for swept, got {reduce!r}")
    if band <= 0:
        raise ValueError(f"band must be > 0, got {band}")
    if n_frames < 2:
        raise ValueError(f"n_frames must be >= 2, got {n_frames}")

    # Normalise bounds: collapse [1,3] -> [3]
    if bounds_min.ndim == 2 and bounds_min.shape[0] == 1:
        bounds_min = bounds_min[0]
        bounds_max = bounds_max[0]

    B = path.batch_size
    device = bounds_min.device
    dtype = bounds_min.dtype

    # Pre-compute all frame translations [B, N, 3] and velocity weights [B, N]
    t_uniform = torch.linspace(0.0, 1.0, n_frames, device=device, dtype=dtype)
    all_trans = _path_translations_batch(path, t_uniform)  # [B, N, 3]

    if velocity_weight:
        weights = _trapezoidal_weights(all_trans)  # [B, N]
    else:
        weights = torch.full(
            (B, n_frames), 1.0 / (n_frames - 1), device=device, dtype=dtype
        )

    if mode == "grid":
        if levels == 1:
            return _swept_grid_folded(
                shape_a,
                shape_b,
                bounds_min,
                bounds_max,
                all_trans,
                weights,
                kind=kind,
                relation=relation,
                reduce=reduce,
                band=band,
                standoff=standoff,
                base_res=base_res,
                tau=smooth_max_tau,
            )
        return _swept_grid_sequential(
            shape_a,
            shape_b,
            bounds_min,
            bounds_max,
            all_trans,
            weights,
            kind=kind,
            relation=relation,
            reduce=reduce,
            band=band,
            standoff=standoff,
            lipschitz=lipschitz,
            base_res=base_res,
            levels=levels,
            step=step,
            tau=smooth_max_tau,
        )

    # hexadecatree
    v_max = _path_v_max(path)
    return _depth_chomp_hexadecatree(
        shape_a,
        shape_b,
        path,
        bounds_min,
        bounds_max,
        v_max,
        kind=kind,
        relation=relation,
        band=band,
        standoff=standoff,
        lipschitz=lipschitz,
        levels=levels,
        base_res=base_res,
        step=step,
        n_t_init=n_t_init,
        tau=smooth_max_tau,
        velocity_weight=velocity_weight,
    )


def sdf_overlap_integral_swept_sequence(
    active_shape: Shape,
    active_path: Any,
    static_shapes: list[Shape],
    bounds_min: Tensor,
    bounds_max: Tensor,
    *,
    n_frames: int = 32,
    mode: str = "grid",
    kind: str = "depth",
    relation: str = "contain",
    reduce: str = "sum",
    band: float = 0.002,
    standoff: float = 0.0,
    lipschitz: float = 1.0,
    levels: int = 1,
    base_res: int = 31,
    step: int = 1,
    velocity_weight: bool = True,
    smooth_max_tau: float = 1e-3,
    n_t_init: int = 8,
) -> OverlapIntegralResult:
    """Swept CHOMP overlap of one moving body vs N static bodies in one solve.

    The moving body sweeps along ``active_path`` and is checked against
    ``static_shapes[i]`` in batch element ``i`` (each an already-posed batch-1
    shape). Mirrors the batching of the deprecated
    ``sdf_intersection_min_along_sequence`` but with the CHOMP depth integrand:
    the N statics are stacked into the batch dim and the moving body + path are
    broadcast, so the cost is one batched swept solve, not N separate calls.

    Args:
        active_shape: The swept (moving) body, batch size 1.
        active_path: ``LinearPath`` / ``CubicBezierPath`` for the moving body,
            batch size 1 (translation-only).
        static_shapes: Fixed static bodies, each batch size 1, already posed.
        bounds_min: [3] body-frame AABB lower bound of ``active_shape``.
        bounds_max: [3] upper bound.
        n_frames, mode, kind, relation, reduce, band, standoff, lipschitz,
        levels, base_res, step, velocity_weight, smooth_max_tau, n_t_init:
            forwarded to :func:`sdf_overlap_integral_swept`.

    Returns:
        OverlapIntegralResult batched over the statics (``value`` [N],
        ``t_worst`` [N]); element ``i`` is the swept cost against
        ``static_shapes[i]``.

    Raises:
        ValueError: if ``static_shapes`` is empty.
    """
    warnings.warn(
        "sdf_overlap_integral_swept_sequence is deprecated and will be removed; use one `type: interference` entry with `path:` per step (prog.evaluate_interferences) instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    n = len(static_shapes)
    if n == 0:
        raise ValueError("static_shapes must be non-empty.")
    return sdf_overlap_integral_swept(
        _broadcast_shape(active_shape, n),
        _stack_static_shapes(static_shapes),
        _repeat_path(active_path, n),
        bounds_min,
        bounds_max,
        n_frames=n_frames,
        mode=mode,
        kind=kind,
        relation=relation,
        reduce=reduce,
        band=band,
        standoff=standoff,
        lipschitz=lipschitz,
        levels=levels,
        base_res=base_res,
        step=step,
        velocity_weight=velocity_weight,
        smooth_max_tau=smooth_max_tau,
        n_t_init=n_t_init,
    )


def sdf_overlap_volume(
    shape1: Shape,
    shape2: Shape,
    bounds_min: Tensor,
    bounds_max: Tensor,
    base_res: int = 8,
    levels: int = 4,
    step: int = 1,
    lipschitz: float = 1.0,
    epsilon: float = 0.01,
) -> OverlapIntegralResult:
    """Back-compat shim: overlap volume via product-of-sigmoids.

    Equivalent to ``sdf_overlap_integral(kind='volume', reduce='sum', ...)``.
    Keeps the original call signature but returns OverlapIntegralResult
    (``.value`` is the volume). Because volume retains the product-of-sigmoids
    integrand verbatim and reduce='sum' (no normalization), it is numerically
    faithful to the old implementation within float tolerance (NOT bit-identical
    — the refactor reorders accumulation). Keeps lipschitz=1.0 default.

    Args:
        shape1: First SDF shape.
        shape2: Second SDF shape.
        bounds_min: [3] lower bounds of evaluation domain.
        bounds_max: [3] upper bounds of evaluation domain.
        base_res: Grid cells per axis at coarsest level.
        levels: Refinement levels.
        step: Octree levels per refinement.
        lipschitz: Lipschitz constant of the SDFs (default 1.0 for true SDFs).
        epsilon: Sigmoid sharpness (smaller = closer to hard boundary).

    Returns:
        OverlapIntegralResult with value [B] (= volume) and uncertainty [B].
    """
    return sdf_overlap_integral(
        shape1,
        shape2,
        bounds_min,
        bounds_max,
        kind="volume",
        reduce="sum",
        band=epsilon,
        base_res=base_res,
        levels=levels,
        step=step,
        lipschitz=lipschitz,
        region="bounds",
    )
