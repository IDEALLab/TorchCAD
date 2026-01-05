"""Rays against one body's SDF, differentiable: where each ray first meets the surface.

CADProgram.ray_cast calls ray_cast here.

The march is a sphere trace without a graph: every ray of every design steps by the field value at its point,
all rays together, one field evaluation per step. One Newton step with the graph follows,

    t* = t - f(p) / (grad f(p) . direction),    p = origin + t direction,

which keeps the value (f = 0 at a hit) and gives the exact slope of t with respect to the origin, the direction
and the shape's params (implicit function theorem). So the march keeps no graph, and the memory is one field
evaluation with a graph.

A ray that leaves the bounds box and moves away from it cannot come back (the box is convex): it stops there as a
miss, so missed rays do not run every step.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from torchcad.utils.autodiff import value_and_gradient_graph

STEPS = 1000  # march steps at most; a field that is only a lower bound (e.g. a scaled sphere) needs many
TOLERANCE = (
    1e-6  # times the bounds' diagonal: a ray has converged when |f| is below this
)
ON_SURFACE = (
    1e-5  # times the bounds' diagonal: |f| after the Newton step below this is a hit
)
SLOPE_FLOOR = (
    1e-6  # |grad f . direction| below this is a grazing ray: no Newton step, no hit
)


@dataclass
class RayHit:
    """Where rays meet a body.

    Attributes:
        t: [B, N] distance along each ray to the hit, differentiable.
        point: [B, N, 3] origin + t direction, differentiable.
        normal: [B, N, 3] unit outward normal of the body at the hit, differentiable.
        mask: [B, N] bool, True where the ray hit. t, point and normal of a miss are not meaningful.
    """

    t: Tensor
    point: Tensor
    normal: Tensor
    mask: Tensor


def _escaped(points: Tensor, direction: Tensor, low: Tensor, high: Tensor) -> Tensor:
    """[B, N] True where a point is outside the box and moves away from it along every axis it is outside on."""
    below = points < low
    above = points > high
    outside = (below | above).any(-1)
    away = torch.where(
        below, direction <= 0, torch.where(above, direction >= 0, True)
    ).all(-1)
    return outside & away


def ray_cast(
    fn,
    origin: Tensor,
    direction: Tensor,
    bounds_min: Tensor,
    bounds_max: Tensor,
    max_distance: float | Tensor | None = None,
    inside: bool = False,
) -> RayHit:
    """The first hit of each ray on the zero set of fn.

    Args:
        fn: Field of points [B, N, 3] -> [B, N], a lower bound on the distance to the surface (Lipschitz <= 1),
            negative inside.
        origin: [B, N, 3] ray origins.
        direction: [B, N, 3] unit directions.
        bounds_min, bounds_max: [3] the box that holds the body. A ray that leaves it moving away is a miss.
        max_distance: Largest t of interest, a float or [B, N]; None for no limit.
        inside: False: the origins are outside the body and the rays march to where they enter it. True: the
            origins are inside and the rays march to where they leave it.

    Returns:
        RayHit.
    """
    if origin.shape != direction.shape or origin.dim() != 3 or origin.shape[-1] != 3:
        raise ValueError(
            f"origin and direction must both be [B, N, 3], got {list(origin.shape)} and {list(direction.shape)}."
        )
    scale = float((bounds_max - bounds_min).norm())
    side = -1.0 if inside else 1.0
    low, high = bounds_min.to(origin), bounds_max.to(origin)
    with torch.no_grad():
        o, d = origin.detach(), direction.detach()
        t = torch.zeros(o.shape[:-1], dtype=o.dtype, device=o.device)
        limit = (
            None
            if max_distance is None
            else torch.as_tensor(
                max_distance, dtype=o.dtype, device=o.device
            ).expand_as(t)
        )
        done = torch.zeros_like(t, dtype=torch.bool)
        for _ in range(STEPS):
            p = o + t[..., None] * d
            f = side * fn(p)
            done = done | (f.abs() < TOLERANCE * scale) | _escaped(p, d, low, high)
            if limit is not None:
                done = done | (t >= limit)
            if done.all():
                break
            t = torch.where(done, t, t + f)
            if limit is not None:
                t = torch.minimum(t, limit)
    p = origin + t[..., None] * direction
    f, gradient = value_and_gradient_graph(fn, p)
    slope = (gradient * direction).sum(-1)
    with torch.no_grad():
        near = (
            (f.abs() < 100 * ON_SURFACE * scale)
            & (slope.abs() > SLOPE_FLOOR)
            & (t >= 0)
        )
    safe = torch.where(
        near, slope, torch.ones_like(slope)
    )  # no division by a grazing slope, even where unused
    t_hit = torch.where(near, t - f / safe, t)
    point = origin + t_hit[..., None] * direction
    value, gradient = value_and_gradient_graph(fn, point)
    normal = gradient / gradient.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    with torch.no_grad():
        mask = near & (value.abs() < ON_SURFACE * scale) & (t_hit > 0)
        if limit is not None:
            mask = mask & (t_hit <= limit)
    return RayHit(t=t_hit, point=point, normal=normal, mask=mask)
