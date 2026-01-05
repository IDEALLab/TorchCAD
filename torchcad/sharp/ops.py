"""Shared helpers of the sharp mesher: sorting and ragged-array idioms, edge keys, signed areas, curve neighbours,
normals and projection."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from torchcad.sharp.field import Field

TINY = 1e-300  # floor of a float64 norm or weight we divide by: avoids 0 / 0, keeps zero vectors zero
LARGEST = torch.iinfo(torch.long).max  # sentinel of an empty min reduction
SMALLEST = torch.iinfo(torch.long).min  # sentinel of an empty max reduction
# floor of |grad f|^2 in a Newton step: a field whose gradient vanishes on its surface (cst_wing: |grad| 1e-16 at
# f = 1e-17) must not send a point that is already there across the scene
NEWTON_GRAD_SQ = 1e-12
ROW_CHUNK = 256  # query rows per distance block of `nearest`


def lexsort(*keys: Tensor) -> Tensor:
    """The permutation that sorts by keys[0], then keys[1], ...; equal keys keep their order.

    Args:
        keys: Equal-length 1-D tensors.

    Returns:
        (N,) indices.
    """
    idx = torch.arange(len(keys[0]), device=keys[0].device)
    for key in reversed(keys):
        idx = idx[torch.sort(key[idx], stable=True).indices]
    return idx


def starts(seg: Tensor, n_segments: int) -> tuple[Tensor, Tensor]:
    """First index and length of each segment of a sorted segment id array.

    Args:
        seg: (N,) segment ids, ascending.
        n_segments: Number of segments.

    Returns:
        (n,) first indices and (n,) lengths.
    """
    count = torch.bincount(seg, minlength=n_segments)
    return torch.cumsum(count, 0) - count, count


def expand(counts: Tensor) -> tuple[Tensor, Tensor]:
    """counts[i] entries per item i: the item and the position (0 .. counts[i] - 1) of each entry.

    Args:
        counts: (n,) non-negative counts.

    Returns:
        Item (N,) and position (N,), N = counts.sum().
    """
    item = torch.arange(len(counts), device=counts.device).repeat_interleave(counts)
    first = torch.cumsum(counts, 0) - counts
    return item, torch.arange(len(item), device=counts.device) - first[item]


def pad(values: Tensor, seg: Tensor, n_segments: int, fill: float) -> Tensor:
    """Segments of a flat array as rows of a padded table.

    Args:
        values: (N, ...) values, grouped by segment in order.
        seg: (N,) segment ids, ascending.
        n_segments: Number of segments.
        fill: Value of the padding.

    Returns:
        (n, longest, ...) table.
    """
    first, count = starts(seg, n_segments)
    width = max(int(count.max()), 1) if n_segments else 1
    out = torch.full(
        (n_segments, width, *values.shape[1:]),
        fill,
        dtype=values.dtype,
        device=values.device,
    )
    out[seg, torch.arange(len(seg), device=seg.device) - first[seg]] = values
    return out


def pair_key(which: Tensor, count: int) -> Tensor:
    """Per node with exactly two faces: low * count + high, else -1.

    Args:
        which: Faces per node (N, 3), -1 padded.
        count: Number of faces.

    Returns:
        (N,) keys.
    """
    sorted_which = which.sort(dim=1).values
    two = (which >= 0).sum(1) == 2
    return torch.where(two, sorted_which[:, 1] * count + sorted_which[:, 2], -1)


def newton_step(x: Tensor, value: Tensor, grad: Tensor) -> Tensor:
    """One Newton step x - f grad f / |grad f|^2 towards f = 0, per row.

    Args:
        x: Points (N, 3).
        value: f at x (N,).
        grad: Its gradient (N, 3).

    Returns:
        (N, 3) points.
    """
    return x - (value / grad.pow(2).sum(-1).clamp_min(NEWTON_GRAD_SQ))[:, None] * grad


def edge_keys(edges: Tensor, n_nodes: int) -> Tensor:
    """One integer key per undirected edge.

    Args:
        edges: Node pairs (E, 2).
        n_nodes: Number of nodes.

    Returns:
        Keys (E,): low * n + high.
    """
    sorted_edges = edges.sort(1).values
    return sorted_edges[:, 0] * n_nodes + sorted_edges[:, 1]


def edge_table(tri: Tensor, n_nodes: int) -> tuple[Tensor, Tensor]:
    """The unique edges of a triangle list.

    Args:
        tri: Triangles (T, 3).
        n_nodes: Number of nodes.

    Returns:
        Edges (M, 2) sorted by key, and per triangle slot k (edge tri[k], tri[k + 1]) its edge id (T, 3).
    """
    all_edges = torch.stack([tri, tri.roll(-1, 1)], -1).reshape(-1, 2)
    keys, inverse = torch.unique(edge_keys(all_edges, n_nodes), return_inverse=True)
    return torch.stack([keys // n_nodes, keys % n_nodes], 1), inverse.reshape(-1, 3)


def signed_area(points: Tensor, tri: Tensor, ref: Tensor) -> Tensor:
    """Twice the area of each triangle along its reference normal: > 0 not folded.

    Args:
        points: Nodes (V, 3).
        tri: Triangles (T, 3).
        ref: Reference normal per triangle (T, 3).

    Returns:
        (T,) signed doubled areas.
    """
    corner = points[tri]
    return (
        torch.linalg.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
        * ref
    ).sum(1)


def angles(points: Tensor, tri: Tensor) -> Tensor:
    """Angle at each triangle corner, corner k at tri[:, k].

    Args:
        points: Nodes (V, 3).
        tri: Triangles (T, 3).

    Returns:
        (T, 3) angles in radians.
    """
    corner = points[tri]
    return angle(corner.roll(-1, 1) - corner, corner.roll(1, 1) - corner)


def angle(u: Tensor, v: Tensor) -> Tensor:
    """Angle between vectors along the last dim.

    Args:
        u: (..., 3).
        v: (..., 3).

    Returns:
        (...) radians.
    """
    cos = (u * v).sum(-1) / (u.norm(dim=-1) * v.norm(dim=-1) + TINY)
    return cos.clamp(-1, 1).acos()


def unit(v: Tensor) -> Tensor:
    """Vectors along the last dim scaled to length 1 (zero vectors stay zero).

    Args:
        v: Vectors (..., 3).

    Returns:
        (..., 3) unit vectors.
    """
    return v / v.norm(dim=-1, keepdim=True).clamp_min(TINY)


def degenerate(tri: Tensor) -> Tensor:
    """Triangles with a repeated node (T,) bool."""
    return (
        (tri[:, 0] == tri[:, 1]) | (tri[:, 1] == tri[:, 2]) | (tri[:, 0] == tri[:, 2])
    )


def curve_neighbours(seg: Tensor, n: int) -> tuple[Tensor, Tensor, Tensor]:
    """Per node its two segment neighbours and its degree.

    Args:
        seg: Curve segments (S, 2).
        n: Number of nodes.

    Returns:
        lo: lowest neighbour index (n where none). hi: highest neighbour index (-1 where none). deg: number of
        segments at the node.
    """
    device = seg.device
    deg = torch.bincount(seg.reshape(-1), minlength=n)
    node, other = torch.cat([seg[:, 0], seg[:, 1]]), torch.cat([seg[:, 1], seg[:, 0]])
    lo = torch.full((n,), n, device=device).scatter_reduce(0, node, other, "amin")
    hi = torch.full((n,), -1, device=device).scatter_reduce(0, node, other, "amax")
    return lo, hi, deg


def tri_to_nodes(mask: Tensor, tri: Tensor, n: int) -> Tensor:
    """Nodes of the masked triangles.

    Args:
        mask: Bool per triangle (T,).
        tri: Triangles (T, 3).
        n: Number of nodes.

    Returns:
        Bool per node (n,).
    """
    # a count per node, not a masked index: no host sync
    count = torch.zeros(n, dtype=torch.int32, device=tri.device)
    return count.index_add_(0, tri.reshape(-1), mask.repeat_interleave(3).int()) > 0


@dataclass
class Normals:
    """Reference normals per triangle, each with the centroid and face it was taken at.

    Attributes:
        at: Centroid (T, 3) where each normal was taken, nan where none yet.
        face: Face (T,) it was taken for.
        normal: Unit normals (T, 3), zero where none yet.
    """

    at: Tensor
    face: Tensor
    normal: Tensor

    def take(self, keep: Tensor) -> "Normals":
        """The rows of the kept triangles.

        Args:
            keep: Bool or index per triangle.

        Returns:
            The cache of the kept triangles.
        """
        return Normals(self.at[keep], self.face[keep], self.normal[keep])


def cached_normals(
    field: "Field",
    points: Tensor,
    tri: Tensor,
    tri_face: Tensor,
    slot: Tensor,
    cache: Normals | None,
    need: Tensor | None = None,
) -> Normals:
    """Unit normal of each triangle's own face at its centroid, out of the body, computed only for the needed
    triangles whose centroid or face changed since the cache.

    Args:
        field: The face field.
        points: Nodes (V, 3).
        tri: Triangles (T, 3).
        tri_face: Face per triangle (T,), -1 reads the first face of its slot.
        slot: Slot per node (V,).
        cache: Normals of these triangles from before, or None. A cache of another length is dropped.
        need: Bool per triangle (T,): the triangles that need a normal; None: all.

    Returns:
        The updated cache. One field call, none when nothing is stale.
    """
    at = points[tri].mean(1)
    if cache is None or len(cache.at) != len(tri):
        cache = Normals(
            torch.full_like(at, torch.nan), tri_face.clone(), torch.zeros_like(at)
        )
    stale = (at != cache.at).any(1) | (tri_face != cache.face)
    if need is not None:
        stale = stale & need
    stale_at = stale.nonzero()[:, 0]
    if not len(stale_at):
        return cache
    out = Normals(cache.at.clone(), cache.face.clone(), cache.normal.clone())
    out.at[stale_at], out.face[stale_at] = at[stale_at], tri_face[stale_at]
    out.normal[stale_at] = unit(
        field.face_grad(at[stale_at], tri_face[stale_at], slot[tri[stale_at, 0]])
    )
    return out


def project(
    field: "Field",
    points: Tensor,
    on_face: Tensor,
    face: Tensor,
    on_curve: Tensor,
    which: Tensor,
) -> Tensor:
    """Moves nodes back onto their face or their curve, in one edge solve (a face node as which = [face, -1, -1]).

    Args:
        field: The face field.
        points: Nodes (V, 3).
        on_face: Bool (V,): nodes that go onto face[node].
        face: Face per node (V,), read where on_face.
        on_curve: Bool (V,): nodes that go onto the curve of their faces which[node].
        which: Faces per node (V, 3), -1 padded, read where on_curve.

    Returns:
        (V, 3) the projected nodes (a copy).
    """
    x = points.clone()
    rows = on_face | on_curve
    if rows.any():
        pad = torch.full_like(face, -1)
        alone = torch.stack([face, pad, pad], 1)
        which = torch.where(on_curve[:, None], which, alone)
        x[rows] = field.curve_solve(which[rows], x[rows])
    return x


def interp(query: Tensor, positions: Tensor, values: Tensor, count: Tensor) -> Tensor:
    """Piecewise linear interpolation per query, the end values outside the samples.

    Args:
        query: Query points (Q,).
        positions: Sample positions per query (Q, L), ascending in the first n[q] entries, then +inf.
        values: Sample values per query (Q, L, D).
        count: Number of samples per query (Q,), at least 1.

    Returns:
        (Q, D) values.
    """
    rows = torch.arange(len(query), device=query.device)
    last = (count - 1).clamp(min=0)
    right = torch.searchsorted(positions, query[:, None].contiguous(), right=True)[:, 0]
    right = torch.minimum(right.clamp(min=1), last)
    left = (right - 1).clamp(min=0)
    left_x, right_x = positions[rows, left], positions[rows, right]
    span = right_x - left_x
    weight = torch.where(span > 0, (query - left_x) / span, 0.0).clamp(0, 1)
    left_y, right_y = values[rows, left], values[rows, right]
    return left_y + weight[:, None] * (right_y - left_y)


def median(values: Tensor, seg: Tensor, n_segments: int) -> Tensor:
    """The median per segment (the mean of the two middle values for an even count).

    Args:
        values: (N,) values.
        seg: (N,) segment ids.
        n_segments: Number of segments.

    Returns:
        (n,) medians, nan for an empty segment.
    """
    if not len(values):
        return values.new_full((n_segments,), torch.nan)
    order = lexsort(seg, values)
    sorted_values = values[order]
    first, count = starts(seg[order], n_segments)
    hi = (first + count // 2).clamp(max=len(values) - 1)
    lo = (first + (count - 1) // 2).clamp(max=len(values) - 1)
    out = (sorted_values[lo] + sorted_values[hi]) / 2
    return torch.where(count > 0, out, torch.nan)


def slot_ranges(slot: Tensor, n_slots: int) -> list[tuple[int, int]]:
    """Per slot the range of a slot-major array, read to the host in one sync.

    Args:
        slot: Slot per entry (N,), ascending.
        n_slots: Number of slots.

    Returns:
        Per slot (first, end).
    """
    first, count = starts(slot, n_slots)
    return [(a, a + n) for a, n in zip(first.tolist(), count.tolist())]


def chunk_columns(
    n_rows: int, rows: int, pair: Tensor, first: Tensor, count: Tensor
) -> list[tuple[int, int, int, int]]:
    """Row chunks of a pair-grouped array and the column range of their pairs, read to the host in one sync.

    Args:
        n_rows: Number of rows.
        rows: Rows per chunk.
        pair: Pair per row (m,), ascending.
        first: First column per pair.
        count: Columns per pair.

    Returns:
        Per chunk (a0, a1, c0, c1): rows a0 .. a1 - 1 read columns c0 .. c1 - 1.
    """
    a0 = torch.arange(0, n_rows, rows, device=pair.device)
    a1 = (a0 + rows).clamp(max=n_rows)
    last = pair[a1 - 1]
    c0, c1 = first[pair[a0]], first[last] + count[last]
    return [tuple(v) for v in torch.stack([a0, a1, c0, c1], 1).tolist()]


def nearest(
    query: Tensor,
    query_pair: Tensor,
    target: Tensor,
    target_first: Tensor,
    target_count: Tensor,
) -> Tensor:
    """Per point the first nearest point of its pair among y (y grouped by pair), in row chunks.

    Args:
        query: (n, 3), grouped by pair.
        query_pair: (n,).
        target: (k, 3).
        target_first: First y per pair.
        target_count: y per pair.

    Returns:
        (n,) indices into y.
    """
    out = torch.zeros(len(query), dtype=torch.long, device=query.device)
    target_pair = torch.arange(
        len(target_first), device=query.device
    ).repeat_interleave(target_count)
    for a0, a1, c0, c1 in chunk_columns(
        len(query), ROW_CHUNK, query_pair, target_first, target_count
    ):
        dist = (query[a0:a1][:, None] - target[c0:c1][None]).norm(dim=-1)
        dist = torch.where(
            query_pair[a0:a1][:, None] == target_pair[None, c0:c1], dist, torch.inf
        )
        out[a0:a1] = dist.argmin(1) + c0
    return out


def arcs(points: Tensor, valid: Tensor) -> tuple[Tensor, Tensor]:
    """Arc length along padded polylines, and the same normalized to [0, 1].

    Args:
        points: (Q, L, 3).
        valid: (Q, L).

    Returns:
        Lengths (Q, L) and normalized (Q, L), +inf where not valid.
    """
    step = (points[:, 1:] - points[:, :-1]).norm(dim=-1)
    step = torch.where(valid[:, 1:], step, 0.0)
    length = torch.cat([torch.zeros_like(step[:, :1]), torch.cumsum(step, 1)], 1)
    count = valid.sum(1)
    total = length.gather(1, (count - 1).clamp(min=0)[:, None])
    unit = length / total.clamp_min(TINY)
    return torch.where(valid, length, torch.inf), torch.where(valid, unit, torch.inf)


def corners_of_pairs(corner_which: Tensor, pair_faces: Tensor) -> Tensor:
    """Which corners lie on which face pair's curve: both faces among the corner's faces.

    Args:
        corner_which: Faces per corner (H, 3).
        pair_faces: Two faces per query (n, 2).

    Returns:
        (n, H) bool.
    """
    return (
        (corner_which[None, :, :, None] == pair_faces[:, None, None, :]).any(2).all(2)
    )


def nearest_corner(
    points: Tensor, corner_points: Tensor, allowed: Tensor
) -> tuple[Tensor, Tensor]:
    """Per point the nearest of the allowed corners.

    Args:
        points: (n, 3).
        corner_points: (H, 3).
        allowed: (n, H) bool.

    Returns:
        Distance (n,), inf where no corner is allowed, and the corner's index (n,).
    """
    gap = (points[:, None] - corner_points[None]).norm(dim=-1)
    return torch.where(allowed, gap, torch.inf).min(1)
