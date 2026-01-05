"""Swept interference: a `type: interference` entry with `path:`. Private to torchcad.constraints.

    paths:
      lift_out: {type: bspline, shape: pcb, degree: 2, points: [[0, 0, 0.02], [0, 0.1, 0.1], [0, 0.3, 0.2]]}
    constraints:
      pcb_clear_of_pins: {type: interference, bodies: [pcb, pins], clearance: 0.002, resolution: 64, path: lift_out}

bodies[0] moves along the path (t in [0, 1], t = 0 is the body as placed), bodies[1] stays. The row is the static
row of interference.py measured over space and path time together: value = term1 + term2, 0 when the bodies stay at
least the clearance apart at every t, > 0 otherwise. Same units as the static row (t has no unit).

Space-time points (x, tau), tau = scale * t: the static field reads x, the moving field reads b(R(t)^T (x - p(t))).
scale makes an entry time slab as wide as an entry cell's diagonal, and the slab count follows from the path's speed
bound (a body point moves at most |d tau| along tau), so cells stay balanced in space and time. The tree over (x, tau)
splits every cell into 16 children per level (8 in space x 2 in time), with the reach of the moving field over a cell
from the slab's speed bound. term1 = the integral of w over (x, tau) / scale = the integral over x and t, with the
static row's quadrature (Gauss cells, root columns at the 2 Gauss-Legendre times of each final cell).
term2 = s^3 * dbar as in the static row, the depth of a cell = the deepest point over its box in x AND t (t = 0 and
t = 1 are faces of the first and last slabs), weights = cell volume times slab length (parameter time). Its slope is
the static row's envelope slope in 4D: kink pieces from spatial samples, subsets of up to 5 pieces.
The deepest point is x* of the deepest space-time cell, with its t* (Result.time).
"""

from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import Tensor

from torchcad.constraints.interference import (
    BASE_RES,
    LIPSCHITZ,
    Interference,
    Result,
    _booked,
    _dbar,
    _deepest_point,
    _depth_cells,
    _octree,
    _quadrature_nodes,
    _term1,
    cell_scale,
    checked_clearance,
    entry_grid,
    fields_at,
    levels_of,
)
from torchcad.program import CADProgram
from torchcad.transform.paths import _Spline, turn

Field = Callable[[Tensor], Tensor]


def path_of(prog: CADProgram, name: str, spec: Interference) -> _Spline:
    """The spline of the entry's path, checked against its bodies.

    Raises:
        ValueError: The path is not declared, or it does not move bodies[0].
    """
    paths = prog._build_paths()
    if spec.path not in paths:
        raise ValueError(
            f"interference {name!r}: path {spec.path!r} is not declared under paths:. Declared paths: {sorted(paths)}."
        )
    path, shape = paths[spec.path]
    output = prog.config.get("output")
    moving = output.get(spec.bodies[0]) if isinstance(output, dict) else spec.bodies[0]
    if shape not in (spec.bodies[0], moving):
        raise ValueError(
            f"interference {name!r}: path {spec.path!r} moves {shape!r}, but the moving body is bodies[0] = "
            f"{spec.bodies[0]!r}. Put the moved body first in bodies, or point the path at it."
        )
    return path._spline()


def static_field(a: Field) -> Field:
    """The static body as a field of space-time points [B, N, 4]: a(x)."""
    return lambda points: a(points[..., :3])


def moving_field(b: Field, spline: _Spline, scale: float) -> Field:
    """The moving body as a field of space-time points [B, N, 4]: b(R(t)^T (x - p(t))), t = tau / scale."""

    def field(points: Tensor) -> Tensor:
        translation, rotation = spline.pose(points[..., 3] / scale)
        local = points[..., :3] - translation
        if rotation is not None:
            local = turn(local, -rotation)
        return b(local)

    return field


def time_scale(spline: _Spline, hs: Tensor, region) -> tuple[int, float, float]:
    """Entry time slabs n, tau per unit t (scale), and the bound R on |x - p(t)| over the region and path.

    V = speed bound of a body point over [0, 1] (translation, plus the angular speed times R). n = the fewest slabs that
    keep V * (half a slab in t) <= |hs| (the entry cell's half diagonal), scale = 2 |hs| n. Detached: cells only.
    """
    one = hs.new_ones(1)
    speed, turn_rate = spline.speed_bound(one * 0, one)
    corner = math.hypot(
        *(max(abs(float(lo)), abs(float(hi))) for lo, hi in zip(*region))
    )
    radius = corner + float(spline.points.detach().norm(dim=-1).max())
    bound = float(speed.max()) + (
        0.0 if turn_rate is None else float(turn_rate.max()) * radius
    )
    half = float(hs.norm())
    slabs = max(1, math.ceil(bound / (2 * half)))
    return slabs, 2 * half * slabs, radius


def space_time_grid(
    region, slabs: int, scale: float, dtype, device
) -> tuple[Tensor, Tensor]:
    """Entry cells: the static row's BASE_RES^3 grid times `slabs` time slabs over tau in [0, scale].
    Returns centres [BASE_RES^3 * slabs, 4] and the half size [4]."""
    centers, hs = entry_grid(region, BASE_RES, dtype, device)
    taus = (torch.arange(slabs, dtype=dtype, device=device) + 0.5) * (scale / slabs)
    grid = torch.cat(
        [
            centers[:, None, :].expand(-1, slabs, 3),
            taus[None, :, None].expand(centers.shape[0], -1, 1),
        ],
        -1,
    ).reshape(-1, 4)
    return grid, torch.cat([hs, hs.new_full((1,), scale / (2 * slabs))])


def reach_of(spline: _Spline, scale: float, radius: float) -> Callable:
    """(centres [M, 4], hs [4]) -> the reach of each field over the cells: L |hs_x| for the static field, and
    L (|hs_x| + V_cell * half the slab in t) [B, M] for the moving field, V_cell the bound of a body point's speed
    over the cell (slab speed bound of the path, plus its angular speed times the distance to p(t))."""

    def reach(centers: Tensor, hs: Tensor) -> tuple[float, Tensor]:
        space = float(hs[:3].norm())
        half_t = float(hs[3]) / scale
        t_mid = centers[:, 3] / scale
        speed, turn_rate = spline.speed_bound(t_mid - half_t, t_mid + half_t)  # [B, M]
        if turn_rate is not None:
            translation, _ = spline.pose(t_mid[None])  # [B, M, 3]
            arm = (
                (centers[None, :, :3] - translation).norm(dim=-1)
                + space
                + speed * half_t
            )
            speed = speed + turn_rate * arm.clamp(max=radius)
        return LIPSCHITZ * space, LIPSCHITZ * (space + speed * half_t)

    return reach


def swept_interference(
    a: Field,
    b: Field,
    spline: _Spline,
    region,
    clearance: float = 0.0,
    *,
    resolution: int,
    dtype=torch.float32,
    device=None,
) -> Result:
    """Interference of the static shape a and the shape b moving along spline over t in [0, 1] (fields [B, N, 3] ->
    [B, N]), in the box region = (lo, hi). resolution: final spatial cells per axis (16 * a power of 2)."""
    c = checked_clearance(clearance)
    levels = levels_of(resolution)
    s = cell_scale(region, resolution)
    spline = _Spline(
        spline.points.to(dtype=dtype, device=device),
        None
        if spline.rotations is None
        else spline.rotations.to(dtype=dtype, device=device),
        spline.degree,
    )
    _, hs = entry_grid(region, BASE_RES, dtype, device)
    slabs, scale, radius = time_scale(spline, hs, region)
    a4, b4 = static_field(a), moving_field(b, spline, scale)
    grid = space_time_grid(region, slabs, scale, dtype, device)
    reach = reach_of(spline, scale, radius)
    cells = _octree(
        a4,
        b4,
        region,
        c,
        BASE_RES,
        levels,
        LIPSCHITZ,
        dtype,
        device,
        grid=grid,
        reach=reach,
    )
    cen, hs4, booked = _booked(cells)
    at_cen = fields_at(a4, b4, c, cen)
    nodes, weights, mask = _quadrature_nodes(a4, b4, c, cells, at_cen)
    t1 = _term1(a4, b4, c, s, nodes, weights, mask) / scale
    seeds = _depth_cells(a4, b4, c, cen, hs4, booked, at_cen, LIPSCHITZ)
    dbar, d = _dbar(a4, b4, c, seeds)
    t2 = s**3 * dbar
    t1 = t1.to(t2.device)
    deepest = _deepest_point(seeds["x"], d)  # [B, 4] (x*, tau*)
    stats = {
        "levels": levels,
        "s": s,
        "slabs": slabs,
        "scale": scale,
        "booked_cells": cen.shape[0],
        "root_cells": mask["root"].shape[1] if mask["root"] is not None else 0,
        "depth_cells": int(seeds["mask"].any(0).sum()),
        "solve_steps": seeds["steps"],
        "splits": seeds["splits"],
    }
    if deepest is None:
        return Result(t1 + t2, t1, t2, dbar, None, stats)
    return Result(t1 + t2, t1, t2, dbar, deepest[:, :3], stats, deepest[:, 3] / scale)
