"""
Surface point clouds from field queries, with grad by the implicit function theorem.

Steps (all rows share one octree, each field call serves all rows):
    1. Seeds: one per octree cell whose corners change sign.
    2. Snap in cycles of one move and one field call. Cycle 1 moves from the cell center by one
       Newton step x <- x - f grad f / |grad f|^2 with the trilinear value and gradient of the 8
       corner values from the octree; each further cycle moves by one Newton step with the field
       call of the cycle before. The call of the last cycle is the probe of step 4. A point with
       a residual |f| above the half cell diagonal (sqrt 3 / 2 h) has diverged and is removed.
    3. Density (optional): a surface with unit normal n cuts about |n|_1 / h^2 cells per unit area
       (|n|_1 = |nx| + |ny| + |nz|), so each point is kept with probability 1 / |n|_1. Then the
       points per unit area are 1 / h^2 for all orientations.
    4. Grad: x = x0 + n V with the normal speed V = -(df/dtheta) / |grad f|, as in
       shape_velocity (MeshSDF, Remelli et al. 2020; IDR, Yariv et al. 2020). The value is x0.
       The field is read a little inside the solid, where exact SDFs have no kink.
    5. Creases (2 or more cycles): a point whose normal before the probe and face normal at the
       probe differ is on a crease. These points are thinned to one per cell, and their velocity
       is the least-squares fit to the normal speeds of all faces at the edge or corner, found by
       more probes inside the solid. With 1 cycle the normal before the probe is the trilinear
       estimate, so this test is not used. The trilinear first move takes most seeds near a
       sharp edge onto a face, so sharp edges are rounded (1 cycle) or covered by face points
       next to the edge (2 or more cycles).

Normals carry grad by create_graph on the probe gradient: d(grad f)/d(theta) at the probe. The
change of the normal by the point motion (Hessian times velocity) is not included. It is zero
for exact SDFs, where the Hessian times grad f is zero. A loss that does not use the normals does
not pay for their grad in backward.

Public API:
    sample_surface_points() — points on f = 0 and their unit outward normals, one set per row
"""

import functools
import operator
from collections.abc import Callable
from typing import cast

import torch
from torch import Tensor

from torchcad.utils.memory import run_chunked

from ..mesh import grid_resolution_and_spacing
from ..shape_velocity import INSIDE_OFFSET, _least_squares_velocity
from ..sparsedmc.core import octree_sdf_eval

# A snapped point is kept if |f| is at most this fraction of the cell size (the half cell
# diagonal): a larger residual means the snap diverged.
RESIDUAL_LIMIT = 3**0.5 / 2
# A point is on a crease if the normal at the point and the normal of the face found inside differ
# by more than this cosine (about 2.6 degrees).
CREASE_COSINE = 0.999


def sample_surface_points(
    sdf_fn: Callable[[Tensor], Tensor],
    xyz_min: tuple[float, float, float],
    xyz_max: tuple[float, float, float],
    resolution: int | None,
    spacing: float | None,
    snap_steps: int,
    uniform: bool,
    lipschitz: float = 1.1,
    coarse_factor: int = 8,
    device: torch.device | None = None,
    generator: torch.Generator | None = None,
) -> tuple[list[Tensor], list[Tensor]]:
    """
    Points on the surface f = 0, about one per h^2 of surface area.

    The cells are cubes of size h on a grid anchored at xyz_min. Give exactly one of resolution
    (cells across the largest extent of the box, rounded up to a power of 2) and spacing (h).

    If the field depends on tensors that require grad, d(points)/d(theta) is the velocity of the
    surface at each point (normal velocity on faces, the velocity of all faces on creases), and
    the normals carry grad. Points carry no grad along the surface.

    Args:
        sdf_fn: Field. [N, 3] -> [B, N] and [B, N, 3] -> [B, N] (row b at its own points).
        xyz_min: Bounding box min corner.
        xyz_max: Bounding box max corner.
        resolution: Cells across the largest extent, or None if spacing is given.
        spacing: Cell size h, or None if resolution is given.
        snap_steps: Cycles of one Newton move and one field call (at least 1). The first move
            uses the octree corner values; the last call is the probe for grads and normals.
        uniform: If True, keep each point with probability 1 / |n|_1 for about uniform density.
        lipschitz: Lipschitz constant of the field, for the octree culling.
        coarse_factor: Ratio of target to starting octree resolution.
        device: Torch device (default CPU).
        generator: Random generator for the uniform subsampling.

    Returns:
        (points, normals): B tensors [N_b, 3] each. Normals are unit and point out of the solid.
    """
    resolution, h = grid_resolution_and_spacing(xyz_min, xyz_max, resolution, spacing)
    cube_max = cast(
        tuple[float, float, float], tuple(lo + resolution * h for lo in xyz_min)
    )

    with torch.no_grad():
        _cells, corner_sdf, corner_positions = octree_sdf_eval(
            sdf_fn,
            xyz_min,
            cube_max,
            resolution,
            0,  # unused; B comes from the field output
            lipschitz=lipschitz,
            coarse_factor=coarse_factor,
            device=device,
        )
        batch_size = corner_sdf.shape[0]
        crossing = (corner_sdf < 0).any(dim=2) & (corner_sdf >= 0).any(dim=2)  # [B, K]
        if snap_steps < 1:
            raise ValueError(
                f"snap_steps must be at least 1, got {snap_steps}. Each step is one move and "
                "one field call; the first move uses the octree corner values."
            )
        start, start_normal = _trilinear_start(corner_sdf, corner_positions, h)
        (points, normal_before), valid = _pad_rows([start, start_normal], crossing)

        for _ in range(snap_steps - 1):
            f, g = _paired_eval(sdf_fn, points, grad=False)
            points = points - (f / (g * g).sum(dim=2).clamp_min(1e-24))[..., None] * g
            normal_before = _unit(g)

    # One probe inside the solid, along the normal of the last snap step: normal speed, normal of
    # the face found there, and the residual f at the point by a first-order expansion.
    offset = INSIDE_OFFSET * h
    value, gradient, carries_grad = _paired_eval(
        sdf_fn,
        points - offset * normal_before,
        grad=True,
    )
    face_normal = _unit(gradient)
    with torch.no_grad():
        cosine = (normal_before * face_normal).sum(dim=2)
        residual = value + offset * cosine * gradient.norm(dim=2)
        valid &= residual.abs() <= RESIDUAL_LIMIT * h
        on_crease = (cosine < CREASE_COSINE) & (snap_steps > 1)
        crease = valid & on_crease
        crease &= _first_per_cell(points, crease, xyz_min, h)
        valid &= ~on_crease | crease
        if uniform:
            keep_probability = 1 / face_normal.abs().sum(dim=2)
            draw = torch.rand(
                keep_probability.shape,
                generator=generator,
                device=generator.device if generator is not None else points.device,
            ).to(points.device)
            valid &= crease | (draw < keep_probability)

    normals = face_normal
    if carries_grad:
        speed = -(value - value.detach()) / gradient.detach().norm(dim=2).clamp_min(
            1e-12
        )
        points = points + face_normal.detach() * speed[..., None]
        if crease.any():
            points, normals = _crease_velocity(
                sdf_fn,
                points,
                normals,
                crease,
                normal_before[crease],
                value,
                gradient,
                offset,
            )
    else:
        normals = normals.detach()
        points = points.detach()
    return (
        [points[b][valid[b]] for b in range(batch_size)],
        [normals[b][valid[b]] for b in range(batch_size)],
    )


def _unit(vectors: Tensor) -> Tensor:
    """Vectors divided by their norm over the last dim."""
    return vectors / vectors.norm(dim=-1, keepdim=True).clamp_min(1e-12)


def _trilinear_start(
    corner_sdf: Tensor, corner_positions: Tensor, h: float
) -> tuple[Tensor, Tensor]:
    """
    Start points [B, K, 3] and unit normals [B, K, 3] of all cells from the 8 corner values.

    The trilinear interpolant at the cell center has the mean value of the corners and the
    gradient sum_c s_c f_c / (4 h), with s_c = +-1 the side of corner c on each axis. The start
    point is one Newton step from the center with these, clamped to one cell size.
    """
    centers = corner_positions.mean(dim=1)  # [K, 3]
    side = torch.sign(corner_positions - centers[:, None])  # [K, 8, 3]
    gradient = (corner_sdf[..., None] * side[None]).sum(dim=2) / (4 * h)  # [B, K, 3]
    value = corner_sdf.mean(dim=2)
    step = (value / (gradient * gradient).sum(dim=2).clamp_min(1e-24))[
        ..., None
    ] * gradient
    length = step.norm(dim=2, keepdim=True)
    start = centers[None] - step * (h / length.clamp_min(h))
    return start, _unit(gradient)


def _pad_rows(values: list[Tensor], mask: Tensor) -> tuple[list[Tensor], Tensor]:
    """
    Entries [B, K, C] selected per row by mask [B, K], padded to [B, M, C], and a mask of the real ones.

    Padding entries repeat the first selected entry of the row (or entry 0), so the field sees
    valid points.
    """
    batch_size = mask.shape[0]
    counts = mask.sum(dim=1)
    longest = max(int(counts.max()), 1) if mask.numel() else 1
    real = torch.arange(longest, device=mask.device)[None] < counts[:, None]
    # Stable order: selected entries first, in their original order.
    order = torch.argsort((~mask).to(torch.int8), dim=1, stable=True)[:, :longest]
    if order.shape[1] < longest:
        order = torch.zeros(batch_size, longest, dtype=torch.long, device=mask.device)
    order = torch.where(real, order, order[:, :1])
    padded = [v.gather(1, order[..., None].expand(-1, -1, v.shape[2])) for v in values]
    return padded, real


def _paired_eval(
    sdf_fn: Callable[[Tensor], Tensor],
    points: Tensor,
    grad: bool,
):
    """
    f [B, M] and grad_x f [B, M, 3] at detached points, row b at its own points.

    With grad=False both are detached. With grad=True (and grad enabled) the gradient is built
    with create_graph, and a third value tells if the field carries grad: if f depends on leaves
    other than the query points. If not, f and grad_x f are returned detached.
    """
    keep_graph = grad and torch.is_grad_enabled()

    def chunk(start: int, stop: int) -> tuple[Tensor, Tensor, bool]:
        with torch.enable_grad():
            x = points[:, start:stop].detach().requires_grad_(True)
            f = sdf_fn(x)
            if f.shape != x.shape[:2]:
                raise ValueError(
                    f"Field returned shape {tuple(f.shape)} for paired points of shape "
                    f"{tuple(x.shape)}, expected {tuple(x.shape[:2])}. The field must map "
                    "[B, N, 3] -> [B, N], row b at its own points (Shapes do). For a plain "
                    "function, use torch ops over dim=-1 and return .reshape(B, -1)."
                )
            carries = keep_graph and _depends_on_other_leaves(f, x)
            (g,) = torch.autograd.grad(
                f.sum(), x, create_graph=carries, retain_graph=carries
            )
        if carries:
            return f, g, True
        return f.detach(), g.detach(), False

    # in chunks that fit the free memory (torchcad.utils.memory)
    parts = run_chunked(chunk, points.shape[1], points.device)
    value = torch.cat([p[0] for p in parts], dim=1)
    gradient = torch.cat([p[1] for p in parts], dim=1)
    carries_grad = any(p[2] for p in parts)
    if grad:
        return value, gradient, carries_grad
    return value, gradient


def _depends_on_other_leaves(output: Tensor, leaf: Tensor) -> bool:
    """True if the autograd graph of output reaches a leaf that requires grad other than leaf."""
    stack, seen = [output.grad_fn], set()
    while stack:
        node = stack.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        variable = getattr(node, "variable", None)
        if variable is not None:
            if variable is not leaf:
                return True
            continue
        stack.extend(next_node for next_node, _ in node.next_functions)
    return False


def _first_per_cell(
    points: Tensor, mask: Tensor, xyz_min: tuple[float, float, float], h: float
) -> Tensor:
    """[B, M] mask of the first masked point in each cell of size h, per row."""
    batch_size, longest = mask.shape
    origin = torch.tensor(xyz_min, dtype=points.dtype, device=points.device)
    cell = ((points - origin) / h).floor().long()
    row = torch.arange(batch_size, device=points.device)[:, None].expand(-1, longest)
    keys = torch.cat([row[..., None], cell], dim=2)[mask]  # [C, 4]
    first = torch.zeros_like(mask)
    if keys.shape[0] == 0:
        return first
    _, group = keys.unique(dim=0, return_inverse=True)
    order = torch.arange(keys.shape[0], device=points.device)
    lowest = torch.full((int(group.max()) + 1,), keys.shape[0], device=points.device)
    lowest = lowest.scatter_reduce(0, group, order, reduce="amin")
    chosen = torch.zeros(keys.shape[0], dtype=torch.bool, device=points.device)
    chosen[lowest] = True
    first[mask] = chosen
    return first


def _crease_velocity(
    sdf_fn: Callable[[Tensor], Tensor],
    points: Tensor,
    normals: Tensor,
    crease: Tensor,
    point_normal: Tensor,
    value: Tensor,
    gradient: Tensor,
    offset: float,
) -> tuple[Tensor, Tensor]:
    """
    Crease points with the velocity of all faces there, normals as the mean of the face normals.

    n_0 is the normal at the point, n_1 the normal of the face found first. A probe at
    x - offset * (n_1 + n_0 / 2) is deeper below face 1 than below the other face of a convex
    edge, so the field there gives the other face (x - offset * n_1 alone lies on the other face
    plane at a right-angle edge). A probe at x - offset * ((n_1 + n_2) / |.| + n_0 / 2) gives the
    third face of a corner. A probe that gives a known face, or is not inside, is unused.
    """
    _batch_size, _longest = crease.shape
    base = points.detach()
    found_values = [value[crease]]
    found_gradients = [gradient[crease]]
    found_normals = [_unit(gradient[crease].detach())]
    probe_direction = found_normals[0]
    for _ in range(2):
        probes = base[crease] - offset * (probe_direction + point_normal / 2)
        probe_value, probe_gradient = _packed_eval(sdf_fn, probes, crease)
        new_normal = _unit(probe_gradient.detach())
        is_new = probe_value.detach() < 0
        for known in found_normals:
            is_new &= (new_normal * known).sum(dim=1) < CREASE_COSINE
        found_values.append(torch.where(is_new, probe_value, probe_value.detach()))
        found_gradients.append(torch.where(is_new[:, None], probe_gradient, 0.0))
        found_normals.append(torch.where(is_new[:, None], new_normal, 0.0))
        # Same left-to-right adds as sum(), typed as a Tensor.
        probe_direction = _unit(functools.reduce(operator.add, found_normals))

    count = found_values[0].shape[0]
    used = [gradient_k.detach().norm(dim=1) > 0 for gradient_k in found_gradients]
    node_of = torch.arange(count, device=points.device)
    facets = torch.cat([node_of[u] for u in used])[:, None]
    velocity = _least_squares_velocity(
        count,
        facets,
        torch.cat([v[u] for v, u in zip(found_values, used)]),
        torch.cat([g.detach()[u] for g, u in zip(found_gradients, used)]),
    )
    crease_normal = _unit(
        sum(_unit(g) * u[:, None] for g, u in zip(found_gradients, used))
    )
    points = points.clone()
    normals = normals.clone()
    points[crease] = base[crease] + velocity
    normals[crease] = crease_normal
    return points, normals


def _packed_eval(
    sdf_fn: Callable[[Tensor], Tensor],
    packed: Tensor,
    mask: Tensor,
) -> tuple[Tensor, Tensor]:
    """f [P] and grad_x f [P, 3] with graph, at packed points [P, 3] laid out by mask [B, M]."""
    batch_size = mask.shape[0]
    per_row = mask.sum(dim=1)
    longest = max(int(per_row.max()), 1)
    padded = packed.new_zeros(batch_size, longest, 3)
    slot = torch.cumsum(mask.long(), dim=1) - 1
    rows = torch.arange(batch_size, device=mask.device)[:, None].expand_as(mask)[mask]
    padded[rows, slot[mask]] = packed
    real = torch.arange(longest, device=mask.device)[None] < per_row[:, None]
    padded = torch.where(real[..., None], padded, packed[:1])
    value, gradient, _ = _paired_eval(sdf_fn, padded, grad=True)
    return value[rows, slot[mask]], gradient[rows, slot[mask]]
