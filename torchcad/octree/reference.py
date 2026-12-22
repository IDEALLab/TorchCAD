"""Pure-torch octree mesher: the reference for every stage of the CUDA pipeline (any device).

Stages (each a function below, same order and semantics as octree/cuda/pipeline.py):
1. refine:      coarse-to-fine cells, keep a cell if |f(centre)| <= L * half diagonal.
2. corners:     unique corners of the finest cells, one field value each.
3. cases:       8 sign bits per cell (bit c set if f(corner c) <= 0), ambiguity fix (C16/C19).
4. edges:       unique bipolar edges, id = corner index * 3 + axis.
5. hermite:     crossing on each edge (linear, then k Illinois steps), normal from the gradient.
6. place:       vertex per DMC patch: mean of its crossings (dmc) or QEF solution (dc).
7. quads:       one quad per bipolar edge from the 4 cells around it, two triangles.
8. pack:        drop unused vertices, per-slot offsets.

This module is written to be read first; it syncs where shapes depend on data (boolean masks), not to decide
branches the host already knows. Any device: on MPS (no float64) the float64 steps (QEF, mass points, fold guards)
run on the CPU, so the mesh is the same as on the CPU.
"""

import math
from dataclasses import dataclass
from typing import cast

import torch
from torch import Tensor

from torchcad.compiler.bounds.enclosure import ROUNDING
from torchcad.octree import layout
from torchcad.octree.fields import BoundedSlotField, SlotField
from torchcad.octree.layout import Grid
from torchcad.octree.qef import QEF_CUT, mass_point, qef_point

START_RESOLUTION = 16  # first level (per slot: 16^3 cells)
KEEP_MARGIN = 1e-5  # relative slack on the keep test against fp32 rounding
NORMAL_OFFSET = 1e-2  # normals and param speeds are taken this far (in cells) inside, along the edge
DC_STEPS = 4  # Illinois steps on each edge for surface="dc"
THIN_RATIO = 0.5  # thin-part check: corners all outside, f(centre) below this x the smallest corner value
THIN_CENTRE = 0.5  # ... and below this x the smallest cell spacing
THIN_NEIGHBOURS = 3  # ... counts where at least this many of the 26 neighbour cells are such cells too
THIN_SHARE = 0.02  # ... in a slot where such cells are at least this share of the cells with a sign change


@dataclass
class Hermite:
    """Per bipolar edge data.

    Attributes:
        slot: [E] slot of the edge.
        crossing: [E, 3] point where f = 0 on the edge.
        query: [E, 3] point a little inside along the edge, where normal and speed are taken.
        normal: [E, 3] unit gradient at query.
        grad_norm: [E] |gradient| at query.
    """

    slot: Tensor
    crossing: Tensor
    query: Tensor
    normal: Tensor
    grad_norm: Tensor


@dataclass
class Extraction:
    """Packed meshes of all slots, plus what the gradient needs.

    Attributes:
        vertices: [V, 3], slot-major.
        faces: [F, 3] global vertex indices, slot-major.
        vertex_offsets: [S + 1] vertices of slot s are vertex_offsets[s]:vertex_offsets[s + 1].
        face_offsets: [S + 1] same for faces.
        vertex_edges: [V, 12] Hermite edge indices of each vertex (-1: none).
        hermite: Edge data.
        clipped: [S, 6] bool: a corner on box face (x_min, x_max, y_min, ...) is inside.
        missing: [S] int: bipolar edges of the slot with a pruned cell around them inside the grid (holes; 0
            when the pruning kept every cell the surface passes through).
        thin: Keys of the finest cells the surface passes through without a sign change at their corners, in
            clusters (see thin_cells): parts thinner than a cell that the mesh misses. None: not computed (the
            CUDA pipeline).
    """

    vertices: Tensor
    faces: Tensor
    vertex_offsets: Tensor
    face_offsets: Tensor
    vertex_edges: Tensor
    hermite: Hermite
    clipped: Tensor
    missing: Tensor
    thin: Tensor | None = None


def unique(keys: Tensor) -> tuple[Tensor, Tensor]:
    """Sorted unique int64 keys and the inverse index (torch.unique by a sort: MPS torch.unique is wrong for
    int64 keys > 2^24)."""
    if keys.numel() == 0:
        return keys, keys.clone()
    ordered, order = torch.sort(keys)
    start = torch.ones_like(ordered, dtype=torch.bool)
    start[1:] = ordered[1:] != ordered[:-1]
    rank = torch.cumsum(start.long(), 0) - 1
    inverse = torch.empty_like(rank).scatter_(0, order, rank)
    return ordered[start], inverse


def _cube(r: int, device: torch.device) -> Tensor:
    """[r^3, 3] all cell coordinates of an r^3 grid."""
    i = torch.arange(r, device=device)
    return torch.stack(torch.meshgrid(i, i, i, indexing="ij"), -1).reshape(-1, 3)


def bound_margin(grid: Grid) -> float:
    """Absolute rounding margin of the enclosure test: ROUNDING times the box diagonal."""
    return ROUNDING * math.dist(grid.lo, grid.hi)


def refine(
    field: SlotField,
    grid: Grid,
    lipschitz: tuple[float, ...],
    device: torch.device,
    region: Tensor | None = None,
) -> tuple[Tensor, Tensor]:
    """Stage 1: sorted keys [K] of the finest cells near the surface of each slot, and f at their centres [K].

    A cell can hold a zero of f only if |f(centre)| <= L * |h| / 2. Children of kept cells are
    tested at the next level, down to the target resolution (tested too). lipschitz: L per slot; a slot
    with L <= 0 uses the field's enclosure instead (field.bound: |f - v| <= L * r on the cell) and keeps
    the cell unless |v| > L * r (+ margin). region: [S, R^3] L per region of an R^3 grid (heuristic, as the CUDA
    oct_keep kernel): at levels r >= R a cell of a slot with L > 0 uses its region's L in place of the slot's L.
    """
    region_res = 0 if region is None else round(region.shape[1] ** (1 / 3))
    lip = torch.tensor(lipschitz, dtype=torch.float32, device=device)
    any_lip, any_bound = (
        any(L > 0 for L in lipschitz),
        any(L <= 0 for L in lipschitz),
    )  # known on the host
    r = min(grid.resolution, START_RESOLUTION)
    cube = _cube(r, device)
    slot = torch.arange(grid.n_slots, device=device).repeat_interleave(cube.shape[0])
    xyz = cube.repeat(grid.n_slots, 1)
    offsets = torch.tensor(layout.CORNER_OFFSETS, device=device)
    while True:
        h = grid.cell_size(r, device)
        centre = grid.origin(device) + (xyz.float() + 0.5) * h
        half = 0.5 * torch.sqrt(
            h[0] * h[0] + h[1] * h[1] + h[2] * h[2]
        )  # same op order as the CUDA kernel
        by_bound = lip[slot] <= 0
        keep = torch.zeros_like(by_bound)
        value = torch.zeros(slot.shape[0], dtype=torch.float32, device=device)
        if any_lip and slot.shape[0]:
            i = (
                torch.nonzero(~by_bound).squeeze(1)
                if any_bound
                else torch.arange(slot.shape[0], device=device)
            )
            cell_lip = lip[slot[i]]
            if region is not None and region_res and r >= region_res:
                d = r // region_res
                q = xyz[i] // d
                cell_lip = region.view(-1)[
                    ((slot[i] * region_res + q[:, 0]) * region_res + q[:, 1])
                    * region_res
                    + q[:, 2]
                ].to(cell_lip.dtype)
            at_centre = field.value(centre[i], slot[i])
            keep[i] = at_centre.abs() <= cell_lip * half * (1 + KEEP_MARGIN)
            value[i] = at_centre.to(value.dtype)
        if any_bound and slot.shape[0]:
            i = torch.nonzero(by_bound).squeeze(1)
            # L <= 0 slots need an enclosure: only a compiled field (IndexedField) has one
            v, L = cast(BoundedSlotField, field).bound(
                centre[i], slot[i], half.expand(i.shape[0])
            )
            keep[i] = ~(v.abs() > L * half * (1 + ROUNDING) + bound_margin(grid))
            if r == grid.resolution:  # v is the middle of an interval, not f(centre)
                value[i] = field.value(centre[i], slot[i]).to(value.dtype)
        slot, xyz = slot[keep], xyz[keep]
        if r == grid.resolution:
            keys, order = torch.sort(layout.encode(slot, xyz))
            return keys, value[keep][order]
        slot = slot.repeat_interleave(8)
        xyz = (2 * xyz[:, None] + offsets[None]).reshape(-1, 3)
        r *= 2


def thin_cells(
    cell_keys: Tensor,
    centre_values: Tensor,
    corner_min: Tensor,
    case: Tensor,
    grid: Grid,
) -> Tensor:
    """Finest cells the surface passes through that the grid misses (no field call): all 8 corners outside
    and the centre inside, or outside with f(centre) below THIN_RATIO x the smallest corner value and below
    THIN_CENTRE x the smallest cell spacing (a sheet through the middle of the cell); or all 8 corners inside
    and the centre outside (a gap). Not a surface beyond the cell, nor one grazing it (a cylinder's top: the
    centre only a little nearer than the corners), nor f near 0 inside a union of touching parts.

    Kept where at least THIN_NEIGHBOURS of their 26 neighbours are such cells too (a thin sheet or plate, not a
    single grazing cell), in slots where they are at least THIN_SHARE of the cells with a sign change: a sharp
    wedge tip is thinner than a cell over a band ~ cell / angle wide, its share halves per refinement.

    Args:
        cell_keys: [K] sorted finest cell keys.
        centre_values: [K] f at their centres.
        corner_min: [K] smallest f at their corners.
        case: [K] DMC case per cell.
        grid: The grid.

    Returns:
        Sorted keys of the clustered cells.
    """
    cell = float(grid.cell_size(grid.resolution, cell_keys.device).min())
    close = (centre_values < THIN_RATIO * corner_min) & (
        centre_values < THIN_CENTRE * cell
    )
    outside = (case == 0) & ((centre_values <= 0) | close)
    keys = cell_keys[outside | ((case == 255) & (centre_values > 0))]
    if keys.numel() == 0:
        return keys
    delta = _cube(3, keys.device) - 1
    delta = delta[(delta != 0).any(1)]  # the 26 neighbours
    moved, inside = neighbour_keys(
        keys.repeat_interleave(26), delta.repeat(keys.shape[0], 1), grid.resolution
    )
    near = (inside & (lookup(keys, moved) >= 0)).view(-1, 26).sum(1)
    keys = keys[near >= THIN_NEIGHBOURS]
    slot = layout.decode(keys)[0]
    n_slots = grid.n_slots
    thin = torch.bincount(slot, minlength=n_slots)
    cell_slot = layout.decode(cell_keys)[0]
    surface = torch.bincount(cell_slot[(case != 0) & (case != 255)], minlength=n_slots)
    return keys[(thin >= THIN_SHARE * surface)[slot]]


def corners(cell_keys: Tensor, tabs: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
    """Stage 2a: sorted unique corner keys [M] and corner_of [K, 8] (index into them)."""
    slot, xyz = layout.decode(cell_keys)
    keys = layout.encode(
        slot.repeat_interleave(8),
        (xyz[:, None] + tabs["corner_offsets"][None]).reshape(-1, 3),
    )
    corner_keys, inverse = unique(keys)
    return corner_keys, inverse.reshape(-1, 8)


def corner_values(field: SlotField, grid: Grid, corner_keys: Tensor) -> Tensor:
    """Stage 2b: [M] field at each unique corner."""
    slot, xyz = layout.decode(corner_keys)
    return field.value(layout.positions(grid, xyz, grid.resolution), slot)


def lookup(sorted_keys: Tensor, keys: Tensor) -> Tensor:
    """Index of each key in sorted_keys, or -1 if absent."""
    if sorted_keys.numel() == 0:
        return torch.full_like(keys, -1)
    pos = torch.searchsorted(sorted_keys, keys).clamp(max=sorted_keys.numel() - 1)
    return torch.where(sorted_keys[pos] == keys, pos, torch.full_like(pos, -1))


def neighbour_keys(
    cell_keys: Tensor, delta: Tensor, resolution: int
) -> tuple[Tensor, Tensor]:
    """Keys of cells at cell + delta ([K, 3] or [3]) and whether they are inside the grid."""
    slot, xyz = layout.decode(cell_keys)
    moved = xyz + delta
    inside = ((moved >= 0) & (moved < resolution)).all(-1)
    return layout.encode(slot, moved.clamp(0, resolution - 1)), inside


def cases(
    values: Tensor,
    corner_of: Tensor,
    cell_keys: Tensor,
    resolution: int,
    tabs: dict[str, Tensor],
) -> Tensor:
    """Stage 3: [K] case per cell after the C16/C19 fix (same rule as sparsedmc).

    A cell with an ambiguous face looks at the neighbour across that face. If the neighbour
    exists and is ambiguous too, the cell's case is inverted (XOR 0xFF).
    """
    inside = values[corner_of] <= 0
    case = (inside.long() << torch.arange(8, device=values.device)).sum(1)
    direction = tabs["problematic"][case]
    ambiguous = direction != 255
    axis, sign = (direction.clamp(0, 5) >> 1), (direction.clamp(0, 5) & 1) * 2 - 1
    delta = torch.nn.functional.one_hot(axis, 3) * sign[:, None]
    keys, in_grid = neighbour_keys(cell_keys, delta, resolution)
    other = lookup(cell_keys, keys)
    exists = in_grid & (other >= 0)
    other_ambiguous = tabs["problematic"][case[other.clamp(min=0)]] != 255
    return torch.where(ambiguous & exists & other_ambiguous, case ^ 0xFF, case)


def edges(
    values: Tensor, corner_of: Tensor, tabs: dict[str, Tensor]
) -> tuple[Tensor, Tensor, Tensor]:
    """Stage 4: unique bipolar edges.

    Returns:
        edge_ids: [E] sorted, corner index of the lower end * 3 + axis.
        upper: [E] corner index of the upper end.
        cell_edge: [K, 12] edge index of each local edge, -1 if not bipolar.
    """
    ends = corner_of[:, tabs["edge_corners"]]  # [K, 12, 2]
    bipolar = (values[ends[..., 0]] <= 0) != (values[ends[..., 1]] <= 0)
    lower = corner_of[:, tabs["edge_lower"]]  # [K, 12]
    upper = torch.where(ends[..., 0] == lower, ends[..., 1], ends[..., 0])
    ids = lower * 3 + tabs["edge_axis"][None]
    edge_ids, inverse = unique(ids[bipolar])
    edge_upper = torch.zeros_like(edge_ids).scatter(0, inverse, upper[bipolar])
    cell_edge = torch.full_like(ids, -1)
    cell_edge[bipolar] = inverse
    return edge_ids, edge_upper, cell_edge


def hermite(
    field: SlotField,
    grid: Grid,
    corner_keys: Tensor,
    values: Tensor,
    edge_ids: Tensor,
    upper: Tensor,
    steps: int,
) -> Hermite:
    """Stage 5: crossing, query point, normal and |gradient| per bipolar edge.

    Crossing: t from linear interpolation of the end values (sparsedmc rule), then `steps`
    Illinois (modified regula falsi) steps on the field, which keep the bracket.
    """
    lower = edge_ids // 3
    axis = edge_ids % 3
    slot, xyz = layout.decode(corner_keys[lower])
    p0 = layout.positions(grid, xyz, grid.resolution)
    step = grid.cell_size(grid.resolution, p0.device)[axis][
        :, None
    ] * torch.nn.functional.one_hot(axis, 3)
    f0, f1 = values[lower], values[upper]
    a, b = torch.zeros_like(f0), torch.ones_like(f0)
    fa, fb = f0.clone(), f1.clone()  # true values at a and b
    wa, wb = (
        f0.clone(),
        f1.clone(),
    )  # Illinois weights: halved when the same end is kept twice
    side = torch.zeros_like(f0)
    for _ in range(steps):
        t = _secant(a, b, wa, wb)
        ft = field.value(p0 + t[:, None] * step, slot)
        with_b = (ft <= 0) == (fb <= 0)  # t replaces b
        wa = torch.where(with_b & (side < 0), wa * 0.5, wa)
        wb = torch.where(~with_b & (side > 0), wb * 0.5, wb)
        b, fb, wb = (
            torch.where(with_b, t, b),
            torch.where(with_b, ft, fb),
            torch.where(with_b, ft, wb),
        )
        a, fa, wa = (
            torch.where(with_b, a, t),
            torch.where(with_b, fa, ft),
            torch.where(with_b, wa, ft),
        )
        side = torch.where(with_b, -1.0, 1.0)
    t = _secant(a, b, fa, fb) if steps else _linear(f0, f1)
    crossing = p0 + t[:, None] * step
    toward_inside = torch.where(f0 <= 0, -1.0, 1.0)
    query = crossing + (NORMAL_OFFSET * toward_inside)[:, None] * step
    _, g = field.value_grad(query, slot)
    norm = g.norm(dim=1)
    fallback = (
        step / step.norm(dim=1, keepdim=True) * -toward_inside[:, None]
    )  # inside -> outside along the edge
    normal = torch.where(
        (norm > 1e-12)[:, None], g / norm.clamp(min=1e-30)[:, None], fallback
    )
    return Hermite(slot, crossing, query, normal, norm)


def _linear(f0: Tensor, f1: Tensor) -> Tensor:
    """sparsedmc crossing: t = f0 / (f0 - f1) with a sign-keeping eps, clamped to [0, 1]."""
    denom = f0 - f1
    return (f0 / (denom + torch.where(denom >= 0, 1e-8, -1e-8))).clamp(0.0, 1.0)


def _secant(a: Tensor, b: Tensor, fa: Tensor, fb: Tensor) -> Tensor:
    """Root of the line through (a, fa) and (b, fb), kept in [a, b]."""
    denom = fb - fa
    t = (a * fb - b * fa) / torch.where(denom == 0, torch.ones_like(denom), denom)
    t = torch.where(denom == 0, (a + b) * 0.5, t)
    return torch.minimum(torch.maximum(t, torch.minimum(a, b)), torch.maximum(a, b))


def place(
    case: Tensor,
    cell_keys: Tensor,
    cell_edge: Tensor,
    herm: Hermite,
    grid: Grid,
    surface: str,
    tabs: dict[str, Tensor],
    qef_cut: float = QEF_CUT,
) -> tuple[Tensor, Tensor, Tensor]:
    """Stage 6: one vertex per non-empty DMC patch of each cell.

    Returns:
        vertices: [V, 3].
        vertex_id: [K, 4] vertex of each (cell, patch), -1 if none.
        vertex_edges: [V, 12] edge index per local edge of the patch, -1 if not in it.
    """
    masks = tabs["dual_points"][case]  # [K, 4]
    masks = torch.where(
        ((case == 0) | (case == 255))[:, None], torch.zeros_like(masks), masks
    )
    present = masks != 0
    vertex_id = torch.full_like(masks, -1)
    vertex_id[present] = torch.arange(int(present.sum()), device=case.device)
    cell, patch = torch.nonzero(present, as_tuple=True)
    bits = (masks[cell, patch][:, None] >> torch.arange(12, device=case.device)) & 1
    vertex_edges = torch.where(bits == 1, cell_edge[cell], torch.full_like(bits, -1))
    used = vertex_edges >= 0
    pts = herm.crossing[vertex_edges.clamp(min=0)]
    if surface == "dmc":
        return mass_point(pts, used), vertex_id, vertex_edges
    return (
        qef_point(pts, herm.normal[vertex_edges.clamp(min=0)], used, qef_cut),
        vertex_id,
        vertex_edges,
    )


def _bend(a: Tensor, b: Tensor, c: Tensor, d: Tensor) -> Tensor:
    """Cosine between the normals of triangles (a, b, c) and (a, c, d), in double (same op order as the CUDA kernel)."""

    def cross(u: Tensor, v: Tensor) -> Tensor:
        return torch.stack(
            [
                u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1],
                u[:, 2] * v[:, 0] - u[:, 0] * v[:, 2],
                u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0],
            ],
            1,
        )

    n1, n2 = cross(b - a, c - a), cross(c - a, d - a)
    dot = n1[:, 0] * n2[:, 0] + n1[:, 1] * n2[:, 1] + n1[:, 2] * n2[:, 2]
    norms = torch.sqrt(
        n1[:, 0] * n1[:, 0] + n1[:, 1] * n1[:, 1] + n1[:, 2] * n1[:, 2]
    ) * torch.sqrt(n2[:, 0] * n2[:, 0] + n2[:, 1] * n2[:, 1] + n2[:, 2] * n2[:, 2])
    return torch.where(norms > 0, dot / norms.clamp(min=1e-300), torch.ones_like(dot))


GUARD_ROUNDS = 8
FOLD_COS = (
    -0.8660254037844386
)  # two triangles of a quad meeting at more than 150 degrees are a fold
# Cross-quad guard (surface="dc", both backends): after the in-quad guard, GUARD_ROUNDS more rounds also check the
# triangles of neighbouring quads at their shared side; CUT_REPAIR first tries the other diagonal of one of the two
# quads before moving a vertex back to its mass point.
CROSS_QUAD_GUARD = True
CUT_REPAIR = True


def _cross(u: Tensor, v: Tensor) -> Tensor:
    return torch.stack(
        [
            u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1],
            u[:, 2] * v[:, 0] - u[:, 0] * v[:, 2],
            u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0],
        ],
        1,
    )


def _dot(u: Tensor, v: Tensor) -> Tensor:
    return u[:, 0] * v[:, 0] + u[:, 1] * v[:, 1] + u[:, 2] * v[:, 2]


def folded(quad: Tensor, vertices: Tensor, mass: Tensor) -> Tensor:
    """[Q] bool: the quad, cut along its flatter diagonal, folds: its two triangles meet at more than
    150 degrees, or a triangle faces against the quad of the mass points (the DMC quad: never folded)."""
    p = [vertices[quad[:, j]].double() for j in range(4)]
    m = [mass[quad[:, j]].double() for j in range(4)]
    bend02, bend13 = _bend(p[0], p[1], p[2], p[3]), _bend(p[1], p[2], p[3], p[0])
    keep = bend02 >= bend13
    a, b, c, d = (torch.where(keep[:, None], p[j], p[(j + 1) % 4]) for j in range(4))
    up = _cross(m[2] - m[0], m[3] - m[1])  # DMC quad normal
    against = (_dot(_cross(b - a, c - a), up) < 0) | (
        _dot(_cross(c - a, d - a), up) < 0
    )
    return (torch.maximum(bend02, bend13) < FOLD_COS) | against


def guard(quad: Tensor, vertices: Tensor, mass: Tensor) -> Tensor:
    """Unfold DC quads: per folded quad, its vertex farthest from its mass point goes back to the mass
    point; GUARD_ROUNDS rounds, each reading the vertices of the round before (order independent). Stops after
    a round with no folded quad (the rounds after it would change nothing)."""
    for _ in range(GUARD_ROUNDS):
        bad = folded(quad, vertices, mass)
        if not bool(bad.any()):
            break
        d = vertices.double() - mass.double()
        dist = _dot(d, d)[quad]  # [Q, 4]
        far = quad[torch.arange(quad.shape[0], device=quad.device), dist.argmax(1)]
        reset = torch.zeros(vertices.shape[0], dtype=torch.bool, device=vertices.device)
        reset[far[bad]] = True
        vertices = torch.where(reset[:, None], mass, vertices)
    return vertices


def _flatter(quad: Tensor, vertices: Tensor) -> Tensor:
    """[Q] rotation of the flatter cut: 0 (diagonal 0-2) or 1 (diagonal 1-3); ties keep 0-2."""
    p = [vertices[quad[:, j]].double() for j in range(4)]
    return (_bend(p[0], p[1], p[2], p[3]) < _bend(p[1], p[2], p[3], p[0])).long()


def _rotations(quad: Tensor, vertices: Tensor, diag: Tensor | None) -> Tensor:
    """[Q] cut of each quad: forced by the cross-quad guard (diag >= 0) or the flatter diagonal."""
    flat = _flatter(quad, vertices)
    return flat if diag is None else torch.where(diag >= 0, diag, flat)


def _inquad_bad(
    quad: Tensor, vertices: Tensor, mass: Tensor, rot: Tensor, both_cuts: bool
) -> Tensor:
    """[Q] the quad cut at rot folds (its own cut, or both cuts, > 150 degrees) or faces against its DMC quad."""
    p = [vertices[quad[:, j]].double() for j in range(4)]
    m = [mass[quad[:, j]].double() for j in range(4)]
    bend02, bend13 = _bend(p[0], p[1], p[2], p[3]), _bend(p[1], p[2], p[3], p[0])
    keep = rot == 0
    a, b, c, d = (torch.where(keep[:, None], p[j], p[(j + 1) % 4]) for j in range(4))
    up = _cross(m[2] - m[0], m[3] - m[1])
    against = (_dot(_cross(b - a, c - a), up) < 0) | (
        _dot(_cross(c - a, d - a), up) < 0
    )
    bend = (
        torch.maximum(bend02, bend13)
        if both_cuts
        else torch.where(keep, bend02, bend13)
    )
    return (bend < FOLD_COS) | against


def _side_triangle(
    quad: Tensor, vertices: Tensor, rot: Tensor, a: Tensor, b: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Triangle of each quad (cut at rot) that holds the side (a, b): [N, 3] vertices, [N, 3] unit normal (fp32,
    as the CUDA kernel, returned as double) and [N] bool non-degenerate."""
    q = [quad.gather(1, ((rot + k) % 4)[:, None]).squeeze(1) for k in range(4)]
    t1, t2 = torch.stack([q[0], q[1], q[2]], 1), torch.stack([q[0], q[2], q[3]], 1)
    in1 = (t1 == a[:, None]).any(1) & (t1 == b[:, None]).any(1)
    tri = torch.where(in1[:, None], t1, t2)
    v = vertices.float()
    c = _cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]])
    nn = torch.sqrt(c[:, 0] * c[:, 0] + c[:, 1] * c[:, 1] + c[:, 2] * c[:, 2])
    ok = nn > 0
    return tri, (c / torch.where(ok, nn, torch.ones_like(nn))[:, None]).double(), ok


def _shared_side(q: Tensor, p: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Quads q, p [N, 4]: the first two vertices of q that p also has (a, b) and whether they share exactly 2."""
    eq = q[:, :, None] == p[:, None, :]  # [N, 4, 4]
    inq = eq.any(2)
    first = inq.long().argmax(1)
    second = (
        (inq & (torch.arange(4, device=q.device)[None] > first[:, None]))
        .long()
        .argmax(1)
    )
    a, b = (
        q.gather(1, first[:, None]).squeeze(1),
        q.gather(1, second[:, None]).squeeze(1),
    )
    return a, b, eq.sum((1, 2)) == 2


def _pair_cos(
    quad: Tensor,
    vertices: Tensor,
    rots: Tensor,
    t: Tensor,
    rot_t: Tensor,
    u: Tensor,
    a: Tensor,
    b: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Cosine between the triangles of quads t (cut rot_t) and u (cut rots[u]) at their shared side (a, b), 1 if a
    triangle is degenerate; and the two triangles [N, 3]."""
    tri_t, na, ok_a = _side_triangle(quad[t], vertices, rot_t, a, b)
    tri_u, nb, ok_b = _side_triangle(quad[u], vertices, rots[u], a, b)
    cos = _dot(na, nb)
    return torch.where(ok_a & ok_b, cos, torch.ones_like(cos)), tri_t, tri_u


def _side_cos(
    quad: Tensor, vertices: Tensor, rots: Tensor, t: Tensor, rot_t: Tensor, u: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Cosine between the triangles of quads t (cut rot_t) and u (cut rots[u]) at their shared side, 1 if they do
    not share exactly 2 vertices or a triangle is degenerate; and the two triangles [N, 3]."""
    a, b, two = _shared_side(quad[t], quad[u])
    cos, tri_t, tri_u = _pair_cos(quad, vertices, rots, t, rot_t, u, a, b)
    return torch.where(two, cos, torch.ones_like(cos)), tri_t, tri_u


def _farthest(vs: Tensor, vertices: Tensor, mass: Tensor) -> Tensor:
    """[N] vertex of each row of vs [N, K] farthest from its mass point (the first one on ties)."""
    d = vertices[vs].double() - mass[vs].double()
    return vs.gather(1, (d * d).sum(2).argmax(1, keepdim=True)).squeeze(1)


def _cut_ok(
    quad: Tensor,
    nb: Tensor,
    vertices: Tensor,
    mass: Tensor,
    rots: Tensor,
    w: Tensor,
    alt: Tensor,
) -> Tensor:
    """[N] quad w cut at alt has no in-quad fold and no fold with any neighbour (at their current cuts)."""
    ok = ~_inquad_bad(quad[w], vertices, mass, alt, both_cuts=False)
    for j in range(4):
        u = nb[w, j]
        cos, _, _ = _side_cos(quad, vertices, rots, w, alt, u.clamp(min=0))
        ok &= (u < 0) | (u == w) | (cos >= FOLD_COS)
    return ok


def guard_cross(
    quad: Tensor, nb: Tensor, vertices: Tensor, mass: Tensor, cut_repair: bool
) -> tuple[Tensor, Tensor]:
    """Cross-quad fold guard (after guard), GUARD_ROUNDS rounds, each from the state of the round before.

    A pair of neighbour quads whose triangles at the shared side meet at more than 150 degrees: with cut_repair,
    cut the lower-index quad, else the other one, along its other diagonal if that leaves no fold around it;
    otherwise the vertex of the two triangles farthest from its mass point goes back to it. Each round also runs
    the in-quad test of guard (on the current cuts).

    Args:
        quad: [Q, 4].
        nb: [Q, 4] neighbour quad across each side (-1: none).
        vertices, mass: [V, 3].
        cut_repair: Try the other diagonal first.

    Returns:
        (vertices, diag [Q]: forced cut, -1 where the flatter diagonal is used).
    """
    n_quads = quad.shape[0]
    diag = torch.full((n_quads,), -1, dtype=torch.long, device=quad.device)
    t_all = torch.arange(n_quads, device=quad.device).repeat_interleave(4)
    u_all = nb.reshape(-1)
    valid = (u_all >= 0) & (u_all != t_all)
    t_all, u_all = t_all[valid], u_all[valid]
    a_all, b_all, two = _shared_side(
        quad[t_all], quad[u_all]
    )  # fixed: the quads' vertices do not change
    t_all, u_all, a_all, b_all = (
        t_all[two],
        u_all[two],
        a_all[two],
        b_all[two],
    )  # other pairs never fold
    for _ in range(GUARD_ROUNDS):
        rots = _rotations(quad, vertices, diag)
        reset = torch.zeros(vertices.shape[0], dtype=torch.bool, device=vertices.device)
        request = torch.zeros(n_quads, dtype=torch.long, device=quad.device)
        cos, tri_t, tri_u = _pair_cos(
            quad, vertices, rots, t_all, rots[t_all], u_all, a_all, b_all
        )
        fold = cos < FOLD_COS
        bad = _inquad_bad(quad, vertices, mass, rots, both_cuts=True)
        if not bool(
            fold.any() | bad.any()
        ):  # nothing to do: the rounds after this one would change nothing
            break
        t, u = t_all[fold], u_all[fold]
        tri = torch.cat([tri_t[fold], tri_u[fold]], 1)
        undone = torch.ones_like(t, dtype=torch.bool)
        if cut_repair and t.numel():
            for w in (torch.minimum(t, u), torch.maximum(t, u)):
                alt = rots[w] ^ 1
                ok = undone & _cut_ok(quad, nb, vertices, mass, rots, w, alt)
                request[w[ok]] = 1 + alt[ok]
                undone &= ~ok
        reset[_farthest(tri[undone], vertices, mass)] = True
        reset[_farthest(quad[bad], vertices, mass)] = True
        vertices = torch.where(reset[:, None], mass, vertices)
        diag = torch.where(request > 0, request - 1, diag)
    return vertices, diag


def split_quads(quad: Tensor, vertices: Tensor, diag: Tensor | None = None) -> Tensor:
    """[Q, 4] quads -> [2Q, 3] triangles, each quad cut along the diagonal whose two triangles bend least
    (or along the cut the cross-quad guard forced: diag >= 0).

    A fixed diagonal crosses the ridge of a bent quad (DC vertices sit on sharp edges) and folds it.
    Ties keep the 0-2 diagonal.
    """
    keep = _rotations(quad, vertices, diag) == 0  # diagonal 0-2 vs 1-3
    first = torch.where(keep[:, None], quad[:, [0, 1, 2]], quad[:, [1, 2, 3]])
    second = torch.where(keep[:, None], quad[:, [0, 2, 3]], quad[:, [1, 3, 0]])
    return torch.stack([first, second], 1).reshape(-1, 3)


def quads(
    edge_ids: Tensor,
    corner_keys: Tensor,
    values: Tensor,
    cell_keys: Tensor,
    case: Tensor,
    vertex_id: Tensor,
    resolution: int,
    tabs: dict[str, Tensor],
    cell_edge: Tensor | None = None,
) -> tuple[Tensor, Tensor | None]:
    """Stage 7: [Q, 4] quads, one per bipolar edge with all 4 cells around it (sparsedmc winding).

    With cell_edge, also the [Q, 4] neighbour quads (else None): the neighbour across the side of cells j and
    j + 1 is the other bipolar edge of their shared face that is in the patch of both cells (-1: not unique, or
    that edge has no quad).
    """
    lower = edge_ids // 3
    axis = edge_ids % 3
    anchor = corner_keys[
        lower
    ]  # a corner key equals the key of the cell it is the lower corner of
    verts, cells, masks = [], [], []
    ok = torch.ones_like(lower, dtype=torch.bool)
    for j in range(4):
        keys, in_grid = neighbour_keys(
            anchor, tabs["quad_offsets"][axis, j], resolution
        )
        cell = lookup(cell_keys, keys)
        ok &= in_grid & (cell >= 0)
        cell = cell.clamp(min=0)
        local = tabs["quad_edges"][axis, j]
        patch = tabs["edge_to_slot"][case[cell], local]
        v = vertex_id[cell, patch]
        ok &= v >= 0
        verts.append(v)
        cells.append(cell)
        masks.append(tabs["dual_points"][case[cell], patch])
    quad = torch.stack(verts, 1)[ok]
    flip = values[lower[ok]] > 0
    quad = torch.where(flip[:, None], quad[:, [0, 3, 2, 1]], quad)
    if cell_edge is None:
        return quad, None
    return quad, _quad_neighbours(axis, ok, cells, masks, cell_edge, tabs)


_FACE_EDGES = [
    [
        [
            e
            for e, (c0, c1) in enumerate(layout.EDGE_CORNERS)
            if layout.CORNER_OFFSETS[c0][axis] == side
            and layout.CORNER_OFFSETS[c1][axis] == side
        ]
        for side in (0, 1)
    ]
    for axis in range(3)
]


def _quad_neighbours(
    axis: Tensor,
    ok: Tensor,
    cells: list[Tensor],
    masks: list[Tensor],
    cell_edge: Tensor,
    tabs: dict[str, Tensor],
) -> Tensor:
    """[Q, 4] quad index of the neighbour across each side j (cells j, j + 1) of each quad (the edges with ok), or
    -1. Only the 4 edges of the face the two cells share can match."""
    device = axis.device
    edge_quad = torch.where(
        ok, torch.cumsum(ok.long(), 0) - 1, torch.full_like(axis, -1)
    )
    face_edges = torch.tensor(
        _FACE_EDGES, device=device
    )  # [3 axes, 2 sides, 4]: local edges on a cell face
    axis, cells, masks = axis[ok], [c[ok] for c in cells], [m[ok] for m in masks]
    out = []
    for j in range(4):
        jn = (j + 1) % 4
        d = (
            tabs["quad_offsets"][axis, jn] - tabs["quad_offsets"][axis, j]
        )  # [Q, 3], one non-zero
        fa, side = d.abs().argmax(1), (d.sum(1) > 0).long()
        e_j, e_n = (
            face_edges[fa, side],
            face_edges[fa, 1 - side],
        )  # [Q, 4] edges of the shared face
        in_j = ((masks[j][:, None] >> e_j) & 1) == 1
        in_j &= e_j != tabs["quad_edges"][axis, j][:, None]
        in_n = ((masks[jn][:, None] >> e_n) & 1) == 1
        id_j = cell_edge[cells[j]].gather(1, e_j)  # [Q, 4] edge index per face edge
        id_n = cell_edge[cells[jn]].gather(1, e_n)
        has = (
            in_j[:, :, None] & in_n[:, None, :] & (id_j[:, :, None] == id_n[:, None, :])
        ).any(2)
        found = torch.where(has, id_j, torch.full_like(id_j, -1)).max(1).values
        edge = torch.where(has.sum(1) == 1, found, torch.full_like(found, -1))
        out.append(torch.where(edge >= 0, edge_quad[edge.clamp(min=0)], edge))
    return torch.stack(out, 1)


def missing_cells(
    edge_ids: Tensor,
    corner_keys: Tensor,
    cell_keys: Tensor,
    n_slots: int,
    resolution: int,
    tabs: dict[str, Tensor],
) -> Tensor:
    """[S] bipolar edges per slot with a cell around them that is inside the grid but was pruned (a hole)."""
    lower, axis = edge_ids // 3, edge_ids % 3
    anchor = corner_keys[lower]
    miss = torch.zeros_like(lower, dtype=torch.bool)
    for j in range(4):
        keys, in_grid = neighbour_keys(
            anchor, tabs["quad_offsets"][axis, j], resolution
        )
        miss |= in_grid & (lookup(cell_keys, keys) < 0)
    slot = layout.decode(anchor)[0]
    return torch.zeros(n_slots, dtype=torch.long, device=edge_ids.device).index_add_(
        0, slot, miss.long()
    )


def pack(
    vertices: Tensor,
    vertex_slot: Tensor,
    vertex_edges: Tensor,
    faces: Tensor,
    n_slots: int,
) -> tuple[Tensor, ...]:
    """Stage 8: drop vertices no face uses; per-slot offsets.

    Returns:
        vertices [V', 3], faces [F, 3] (renumbered), vertex_edges [V', 12], vertex_offsets [S+1], face_offsets [S+1].
    """
    used = torch.zeros(vertices.shape[0], dtype=torch.bool, device=vertices.device)
    used[faces.reshape(-1)] = True
    renumber = torch.cumsum(used.long(), 0) - 1
    faces = renumber[faces]
    vertex_slot = vertex_slot[used]
    face_slot = vertex_slot[faces[:, 0]] if faces.numel() else vertex_slot[:0]
    bounds = torch.arange(n_slots + 1, device=vertices.device)
    return (
        vertices[used],
        faces,
        vertex_edges[used],
        torch.searchsorted(vertex_slot, bounds),
        torch.searchsorted(face_slot.contiguous(), bounds),
    )


def clipped_faces(
    corner_keys: Tensor, values: Tensor, n_slots: int, resolution: int
) -> Tensor:
    """[S, 6] bool: some inside corner lies on box face x_min, x_max, y_min, y_max, z_min, z_max."""
    slot, xyz = layout.decode(corner_keys)
    out = torch.zeros(n_slots, 6, dtype=torch.bool, device=values.device)
    inside = values < 0
    for axis in range(3):
        for side, coord in enumerate((0, resolution)):
            hit = inside & (xyz[:, axis] == coord)
            out[:, 2 * axis + side] = (
                torch.zeros(n_slots, dtype=torch.long, device=values.device).index_add(
                    0, slot, hit.long()
                )
                > 0
            )
    return out


def extract(
    field: SlotField,
    grid: Grid,
    surface: str = "dmc",
    lipschitz: float | tuple[float, ...] | None = 1.1,
    device: torch.device | None = None,
    region: Tensor | None = None,
) -> Extraction:
    """All stages: packed meshes of every slot (no autograd).

    Args:
        field: Slot field.
        grid: Box, resolution, bodies and designs.
        surface: "dmc" (vertex = mean of the crossings) or "dc" (QEF with exact normals).
        lipschitz: Lipschitz constant L of the field, one for all slots or one per slot; L <= 0 or None: the
            field's enclosure for that slot (field.bound, compiled fields).
        device: Device of the work tensors.
        region: [S, R^3] region L (see refine), or None.

    Returns:
        Extraction.
    """
    if surface not in ("dmc", "dc"):
        raise ValueError(f"surface must be 'dmc' or 'dc', got {surface!r}")
    device = device or torch.device("cpu")
    steps = DC_STEPS if surface == "dc" else 0  # Illinois steps per edge
    tabs = layout.tables(device)
    with torch.no_grad():
        cell_keys, centre_values = refine(
            field,
            grid,
            layout.per_slot(0.0 if lipschitz is None else lipschitz, grid.n_slots),
            device,
            region,
        )
        corner_keys, corner_of = corners(cell_keys, tabs)
        values = corner_values(field, grid, corner_keys)
        case = cases(values, corner_of, cell_keys, grid.resolution, tabs)
        edge_ids, upper, cell_edge = edges(values, corner_of, tabs)
        herm = hermite(field, grid, corner_keys, values, edge_ids, upper, steps)
        vertices, vertex_id, vertex_edges = place(
            case, cell_keys, cell_edge, herm, grid, surface, tabs
        )
        mass = mass_point(herm.crossing[vertex_edges.clamp(min=0)], vertex_edges >= 0)
        cross = surface == "dc" and CROSS_QUAD_GUARD
        quad, nb = quads(
            edge_ids,
            corner_keys,
            values,
            cell_keys,
            case,
            vertex_id,
            grid.resolution,
            tabs,
            cell_edge if cross else None,
        )
        diag = None
        missing = missing_cells(
            edge_ids, corner_keys, cell_keys, grid.n_slots, grid.resolution, tabs
        )
        thin = thin_cells(
            cell_keys, centre_values, values[corner_of].amin(1), case, grid
        )
        on_cpu = (
            device.type == "mps"
        )  # the guards and the cut run in float64: on the CPU for MPS
        if on_cpu:
            quad, vertices, mass = quad.cpu(), vertices.cpu(), mass.cpu()
            nb = nb.cpu() if nb is not None else None
        if surface == "dc":
            vertices = guard(quad, vertices, mass)
        if cross:
            assert nb is not None, "quads gives the neighbours when cell_edge is given"
            vertices, diag = guard_cross(quad, nb, vertices, mass, CUT_REPAIR)
        faces = split_quads(quad, vertices, diag)
        if on_cpu:
            vertices, faces = vertices.to(device), faces.to(device)
        cell_slot = layout.decode(cell_keys)[0]
        vertex_slot = cell_slot[torch.nonzero(vertex_id >= 0, as_tuple=True)[0]]
        vertices, faces, vertex_edges, v_off, f_off = pack(
            vertices, vertex_slot, vertex_edges, faces, grid.n_slots
        )
    return Extraction(
        vertices,
        faces,
        v_off,
        f_off,
        vertex_edges,
        herm,
        clipped_faces(corner_keys, values, grid.n_slots, grid.resolution),
        missing,
        thin,
    )
