"""Improve stages on a conforming mesh: split, relax, collapse, untangle.

Order: refine (split rounds, then Delaunay flips), relax, then finish rounds of (collapse, untangle). Every stage
keeps the connectivity conforming and the curve segments on triangle edges. Python loops run over fixed counts
only (rounds, sweeps, steps); collapse and untangle return early when there is nothing to do (untangle is the
fallback when folds remain); a finish round whose collapse leaves the mesh as the last untangle got it skips
that untangle (it would give the same result). Reference normals are cached per triangle across the stages
(ops.cached_normals) and recomputed only where a centroid moved.
"""

from dataclasses import replace

import torch
from torch import Tensor

from torchcad.sharp.config import Config
from torchcad.sharp.field import Field
from torchcad.sharp.mesh import CORNER, CURVE, SURFACE, Mesh, folded
from torchcad.sharp.ops import (
    LARGEST,
    TINY,
    Normals,
    angles,
    cached_normals,
    curve_neighbours,
    degenerate,
    edge_keys,
    edge_table,
    project,
    signed_area,
    starts,
    tri_to_nodes,
    unit,
)

ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1e-8
MIN_EXCESS = 1e-9  # radians: a flip must gain at least this much, so round-off never flips back and forth


def improve(mesh: Mesh, field: Field, config: Config) -> Mesh:
    """All improve stages, in the order of the module docstring.

    Args:
        mesh: The conforming mesh from the build stage.
        field: The face field of the body.
        config: The knobs.

    Returns:
        The improved mesh.
    """
    mesh = refine(mesh, field, config)
    mesh = relax(mesh, field, config)
    # untangle is deterministic: a round whose collapse changed nothing reuses the last result (Euler M5b timing:
    # -320 ms on cst_wing@64, -140 ms on fin_plate@64 on a 4090)
    last = None  # the input and output of the last untangle
    for _ in range(config.finish_rounds):
        mesh = collapse(mesh, field, config)
        if last is not None and same_mesh(mesh, last[0]):
            mesh = last[1]
            continue
        out = untangle(mesh, field, config)
        last, mesh = (mesh, out), out
    return mesh


def same_mesh(first: Mesh, second: Mesh) -> bool:
    """Whether two meshes have the same nodes, triangles and segments. Host syncs."""
    pairs = [
        (first.points, second.points),
        (first.tri, second.tri),
        (first.tri_face, second.tri_face),
        (first.seg, second.seg),
        (first.node_kind, second.node_kind),
        (first.node_which, second.node_which),
    ]
    return all(torch.equal(one, two) for one, two in pairs)


def _normals(
    cache: Normals | None,
    field: Field,
    points: Tensor,
    tri: Tensor,
    tri_face: Tensor,
    slot: Tensor,
) -> tuple[Tensor, Normals]:
    """Reference normals per triangle from the cache (see ops.cached_normals), and the updated cache."""
    cache = cached_normals(field, points, tri, tri_face, slot, cache)
    return cache.normal, cache


def _find(sorted_keys: Tensor, query: Tensor) -> tuple[Tensor, Tensor]:
    """Position of each query key in sorted_keys, and whether it is there."""
    at = torch.searchsorted(sorted_keys, query).clamp(max=len(sorted_keys) - 1)
    return at, sorted_keys[at] == query


def _tri(*nodes: Tensor) -> Tensor:
    return torch.stack(nodes, -1)


def split_round(mesh: Mesh, field: Field, config: Config) -> tuple[Mesh, Tensor]:
    """One round: split every long edge at its midpoint (1:2, 1:3, 1:4 templates). The midpoints stay on their
    chords: `refine` projects the midpoints of all rounds at once.

    A curve segment's midpoint goes onto the curve of the faces both its ends share, any other midpoint onto
    the face of its triangles.

    Args:
        mesh: The mesh.
        field: The face field.
        config: The knobs (seg_long, edge_long).

    Returns:
        The split mesh, and per new node the face it goes onto (-1: none; curve nodes go onto the curve of their
        node_which).
    """
    points, n, device = mesh.points, len(mesh.points), mesh.points.device
    edges, edge_of = edge_table(mesh.tri, n)
    edge_key = edge_keys(edges, n)
    length = (points[edges[:, 0]] - points[edges[:, 1]]).norm(dim=-1)
    at, found = _find(edge_key, edge_keys(mesh.seg, n))
    is_seg = torch.zeros(len(edges), dtype=torch.bool, device=device)
    is_seg[at[found]] = True  # a segment that is no mesh edge (an open spot) is skipped
    limit = torch.where(
        is_seg, length.new_tensor(config.seg_long), length.new_tensor(config.edge_long)
    )
    marked = (length > limit * field.cell).nonzero()[:, 0]
    mid_id = torch.full((len(edges),), -1, dtype=torch.long, device=device)
    mid_id[marked] = n + torch.arange(len(marked), device=device)
    a, b = edges[marked].T
    on_curve, new_which, face = midpoint_targets(mesh, edges, edge_of, marked, is_seg)
    all_points = torch.cat([points, (points[a] + points[b]) / 2])
    tri, keep = split_triangles(mesh.tri, mid_id[edge_of], all_points)
    kind = torch.cat([mesh.node_kind, torch.where(on_curve, CURVE, SURFACE)])
    return Mesh(
        all_points,
        tri[keep],
        mesh.tri_face[:, None].expand(-1, 4)[keep],
        split_segments(mesh.seg, edge_key, mid_id, n),
        kind,
        torch.cat([mesh.node_which, new_which]),
        torch.cat([mesh.node_slot, mesh.node_slot[a]]),
    ), face


def midpoint_targets(
    mesh: Mesh, edges: Tensor, edge_of: Tensor, marked: Tensor, is_seg: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Where each midpoint goes: a segment's onto the curve of the faces both its ends share, any other onto the
    face of its triangles.

    Args:
        mesh: The mesh.
        edges: Its edges (M, 2).
        edge_of: Edge per triangle slot (T, 3).
        marked: The split edges (K,).
        is_seg: Per edge whether it is a curve segment (M,).

    Returns:
        Per midpoint whether it is a curve node (K,), its faces (K, 3) and its face (K,), -1 for none.
    """
    a, b = edges[marked].T
    seg = is_seg[marked]
    which_a, which_b = mesh.node_which[a], mesh.node_which[b]
    shared = (which_a[:, :, None] == which_b[:, None, :]).any(2) & (which_a >= 0)
    pair = (
        torch.where(shared, which_a, -1).sort(1, descending=True).values
    )  # shared faces first
    pair = torch.cat([pair[:, :2], torch.full_like(pair[:, :1], -1)], 1)
    on_curve = seg & (pair[:, 1] >= 0)
    new_which = torch.full_like(pair, -1)
    new_which[on_curve] = pair[on_curve]
    face_of_edge = torch.full((len(edges),), -1, dtype=torch.long, device=edges.device)
    face_of_edge = face_of_edge.scatter_reduce(
        0, edge_of.reshape(-1), mesh.tri_face.repeat_interleave(3), "amax"
    )
    face = face_of_edge[marked]
    return on_curve, new_which, torch.where(~seg & (face >= 0), face, -1)


def split_triangles(tri: Tensor, mids: Tensor, points: Tensor) -> tuple[Tensor, Tensor]:
    """Every triangle by its template: rotated so the marked edges come first (1 marked: slot 0; 2 marked: slot 2
    unmarked); with two marked edges the shorter diagonal.

    Args:
        tri: Triangles (T, 3).
        mids: Midpoint of each triangle slot k (T, 3), -1 for none.
        points: Nodes and midpoints (V + K, 3).

    Returns:
        Children (T, 4, 3) and which of them exist (T, 4).
    """
    device = tri.device
    on = mids >= 0
    count = on.sum(1)
    first = on.long().argmax(1)
    off = (~on).long().argmax(1)
    shift = torch.where(count == 2, (off + 1) % 3, torch.where(count == 1, first, 0))
    rotate = (torch.arange(3, device=device) + shift[:, None]) % 3
    n0, n1, n2 = tri.gather(1, rotate).T
    m01, m12, m20 = mids.gather(1, rotate).T
    short = (points[n0] - points[m12.clamp(min=0)]).norm(dim=-1) <= (
        points[m01.clamp(min=0)] - points[n2]
    ).norm(dim=-1)
    pad = torch.full_like(n0, -1)
    none = _tri(pad, pad, pad)
    templates = torch.stack(
        [
            torch.stack([_tri(n0, n1, n2), none, none, none], 1),
            torch.stack([_tri(n0, m01, n2), _tri(m01, n1, n2), none, none], 1),
            torch.stack(
                [
                    _tri(m01, n1, m12),
                    torch.where(short[:, None], _tri(n0, m01, m12), _tri(n0, m01, n2)),
                    torch.where(short[:, None], _tri(n0, m12, n2), _tri(m01, m12, n2)),
                    none,
                ],
                1,
            ),
            torch.stack(
                [
                    _tri(n0, m01, m20),
                    _tri(m01, n1, m12),
                    _tri(m20, m12, n2),
                    _tri(m01, m12, m20),
                ],
                1,
            ),
        ]
    )  # (4, T, 4, 3)
    children = templates[count, torch.arange(len(tri), device=device)]  # (T, 4, 3)
    return children, children[:, :, 0] >= 0


def split_segments(seg: Tensor, edge_key: Tensor, mid_id: Tensor, n: int) -> Tensor:
    """The segments with every split one as two.

    Args:
        seg: Segments (S, 2).
        edge_key: Sorted keys of the mesh edges (M,).
        mid_id: Midpoint per edge (M,), -1 for none.
        n: Number of nodes before the split.

    Returns:
        (S', 2) segments: the unsplit ones, then the first and the second halves.
    """
    at, found = _find(edge_key, edge_keys(seg, n))
    seg_mid = torch.where(found, mid_id[at], -1)
    cut = seg_mid >= 0
    return torch.cat(
        [
            seg[~cut],
            torch.stack([seg[cut, 0], seg_mid[cut]], 1),
            torch.stack([seg_mid[cut], seg[cut, 1]], 1),
        ]
    )


def flip_round(mesh: Mesh) -> Mesh:
    """Delaunay flips of edges between two triangles of the same face, not on a curve.

    A triangle takes part in at most one flip per round: the edge with the largest excess (alpha + beta - pi) at
    both its triangles wins. No node moves.

    Args:
        mesh: The mesh.

    Returns:
        The mesh with flipped triangles.
    """
    points, tri = mesh.points, mesh.tri
    n_nodes, n_tri, device = len(points), len(tri), points.device
    edges, slot = edge_table(tri, n_nodes)
    n_edges = len(edges)
    incidence = slot.reshape(-1)
    order = incidence.argsort(stable=True)
    start, count = starts(incidence[order], n_edges)
    two = count == 2
    inc1, inc2 = (
        order[start[two]],
        order[start[two] + 1],
    )  # incidences (triangle * 3 + slot)
    edge_id = two.nonzero()[:, 0]
    tri1, slot1, tri2, slot2 = inc1 // 3, inc1 % 3, inc2 // 3, inc2 % 3
    angle_at = angles(points, tri)
    opp1, opp2 = (slot1 + 2) % 3, (slot2 + 2) % 3  # the corner opposite slot k
    excess = angle_at[tri1, opp1] + angle_at[tri2, opp2] - torch.pi
    node_a, node_b = tri[tri1, slot1], tri[tri1, (slot1 + 1) % 3]
    apex1, apex2 = tri[tri1, opp1], tri[tri2, opp2]
    face = mesh.tri_face
    flip = (
        (face[tri1] == face[tri2])
        & (face[tri1] >= 0)
        & (excess > MIN_EXCESS)
        & (apex1 != apex2)
    )
    flip &= tri[tri2, slot2] == node_b  # consistently oriented pair
    if len(mesh.seg):
        seg_key = edge_keys(mesh.seg, n_nodes).sort().values
        flip &= ~_find(seg_key, edge_keys(edges[edge_id], n_nodes))[1]
    all_keys = edge_keys(edges, n_nodes)
    flip &= ~_find(all_keys, edge_keys(torch.stack([apex1, apex2], 1), n_nodes))[
        1
    ]  # apex1-apex2 is not an edge already
    old_normal = torch.linalg.cross(
        points[node_b] - points[node_a], points[apex1] - points[node_a]
    ) + torch.linalg.cross(
        points[node_a] - points[node_b], points[apex2] - points[node_b]
    )
    new1, new2 = (
        torch.stack([node_a, apex2, apex1], 1),
        torch.stack([apex2, node_b, apex1], 1),
    )

    def normal(triangles: Tensor) -> Tensor:
        return torch.linalg.cross(
            points[triangles[:, 1]] - points[triangles[:, 0]],
            points[triangles[:, 2]] - points[triangles[:, 0]],
        )

    flip &= ((normal(new1) * old_normal).sum(-1) > 0) & (
        (normal(new2) * old_normal).sum(-1) > 0
    )
    score = torch.where(flip, excess, -1.0)
    both = torch.cat([tri1, tri2])
    best = torch.full((n_tri,), -1.0, dtype=points.dtype, device=device).scatter_reduce(
        0, both, score.repeat(2), "amax"
    )
    top = flip & (score == best[tri1]) & (score == best[tri2])
    eid = torch.where(top, edge_id, -1)
    win = torch.full((n_tri,), -1, dtype=torch.long, device=device).scatter_reduce(
        0, both, eid.repeat(2), "amax"
    )
    top &= (win[tri1] == edge_id) & (win[tri2] == edge_id)
    tri = tri.clone()
    tri[tri1[top]] = new1[top]
    tri[tri2[top]] = new2[top]
    return Mesh(
        points, tri, face, mesh.seg, mesh.node_kind, mesh.node_which, mesh.node_slot
    )


def refine(mesh: Mesh, field: Field, config: Config) -> Mesh:
    """Split rounds, then flip rounds. The midpoints of all rounds are projected together after the last round
    (later rounds measure lengths on unprojected midpoints).

    Args:
        mesh: The mesh.
        field: The face field.
        config: The knobs (split_rounds, flip_rounds and the split settings).

    Returns:
        The refined mesh.
    """
    out = Mesh(
        mesh.points.detach().clone(),
        mesh.tri,
        mesh.tri_face,
        mesh.seg,
        mesh.node_kind,
        mesh.node_which.clone(),
        mesh.node_slot,
    )
    n_old, faces = len(out.points), []
    for _ in range(config.split_rounds):
        out, face = split_round(out, field, config)
        faces.append(face)
    if config.split_rounds:
        face = torch.cat(faces)
        new = out.points[n_old:]
        out.points[n_old:] = project(
            field,
            new,
            face >= 0,
            face,
            out.node_kind[n_old:] == CURVE,
            out.node_which[n_old:],
        )
    for _ in range(config.flip_rounds):
        out = flip_round(out)
    return out


def relax(mesh: Mesh, field: Field, config: Config) -> Mesh:
    """Vertex relaxation on fixed connectivity, Jacobi sweeps.

    Per sweep: a surface node (one face) moves towards the area-weighted centroid of its 1-ring in its tangent
    plane, a curve node (two curve neighbours) along their chord towards their midpoint; corners, branches and
    ends stay. Fold guard: a triangle that folds halves the step of its nodes, relax_halvings times, then the
    step is dropped. Moved nodes go back onto their face or curve; a projection that folds a triangle is undone.

    Args:
        mesh: The mesh.
        field: The face field.
        config: The knobs (relax_sweeps, relax_halvings, relax_band).

    Returns:
        The relaxed mesh.
    """
    points, tri, slot = mesh.points.clone(), mesh.tri, mesh.node_slot
    n = len(points)
    surface, curve, face = relax_sets(mesh, config)
    move = surface | curve
    low, high, _ = curve_neighbours(mesh.seg, n)
    low, high = low.clamp(max=n - 1), high.clamp(min=0)
    labeled = mesh.tri_face >= 0
    need = move[tri].any(1)
    # the sets are fixed for every sweep: one host sync here, none per sweep
    tri_at, node_at = need.nonzero()[:, 0], move.nonzero()[:, 0]
    pad = torch.full_like(node_at, -1)
    node_which = torch.where(
        curve[node_at, None],
        mesh.node_which[node_at],
        torch.stack([face[node_at], pad, pad], 1),
    )
    cache = cached_normals(
        field, points, tri, mesh.tri_face, slot, mesh.ref, torch.zeros_like(need)
    )
    cache = Normals(cache.at.clone(), cache.face.clone(), cache.normal.clone())

    for _ in range(config.relax_sweeps):
        at = points[tri[tri_at]].mean(1)
        cache.at[tri_at] = at
        cache.face[tri_at] = mesh.tri_face[tri_at]
        cache.normal[tri_at] = unit(
            field.face_grad(at, mesh.tri_face[tri_at], slot[tri[tri_at, 0]])
        )
        ref = cache.normal

        def new_folds(x: Tensor, before: Tensor, ref: Tensor = ref) -> Tensor:
            """Nodes of triangles that fold at x and did not before."""
            folds = (signed_area(x, tri, ref) <= 0) & (before > 0) & labeled
            return tri_to_nodes(folds, tri, n)

        step = relax_step(points, tri, ref, curve, move, low, high)
        before = signed_area(points, tri, ref)
        scale = points.new_ones(n)
        for k in range(config.relax_halvings + 1):
            bad = new_folds(points + scale[:, None] * step, before)
            halved = scale * 0.5 if k < config.relax_halvings else 0.0
            scale = torch.where(bad, halved, scale)
        # neighbours of dropped steps: drop theirs too
        bad = new_folds(points + scale[:, None] * step, before)
        scale = torch.where(bad, 0.0, scale)

        x = points + scale[:, None] * step
        moved = move & (scale > 0)
        # every node of the set solved, the moved ones taken
        solved = field.curve_solve(node_which, x[node_at])
        x[node_at] = torch.where(moved[node_at, None], solved, x[node_at])
        for _ in range(2):  # a projection that folds a triangle goes back
            x = torch.where(new_folds(x, before)[:, None], points, x)
        points = x
    return Mesh(
        points,
        tri,
        mesh.tri_face,
        mesh.seg,
        mesh.node_kind,
        mesh.node_which,
        slot,
        cache,
    )


def relax_sets(mesh: Mesh, config: Config) -> tuple[Tensor, Tensor, Tensor]:
    """The nodes relax moves: surface nodes of one face, curve nodes with two curve neighbours, within relax_band
    rings of the curves.

    Args:
        mesh: The mesh.
        config: The knobs (relax_band).

    Returns:
        Surface nodes (V,), curve nodes (V,), and each node's lowest face (V,).
    """
    tri, kind, n = mesh.tri, mesh.node_kind, len(mesh.points)
    corner = tri.reshape(-1)
    face = mesh.tri_face.repeat_interleave(3)
    low = torch.full((n,), LARGEST, device=tri.device)
    low = low.scatter_reduce(0, corner, face, "amin")
    high = torch.full((n,), -1, device=tri.device)
    high = high.scatter_reduce(0, corner, face, "amax")
    _, _, degree = curve_neighbours(mesh.seg, n)
    surface = (kind == SURFACE) & (low == high) & (low >= 0)
    curve = (kind == CURVE) & (degree == 2)
    if config.relax_band is not None:
        near = kind > SURFACE
        for _ in range(config.relax_band):
            near = near | tri_to_nodes(near[tri].any(1), tri, n)
        surface, curve = surface & near, curve & near
    return surface, curve, low


def relax_step(
    points: Tensor,
    tri: Tensor,
    ref: Tensor,
    curve: Tensor,
    move: Tensor,
    low: Tensor,
    high: Tensor,
) -> Tensor:
    """The full relax step per node: towards the area-weighted 1-ring centroid in the tangent plane, a curve node
    along the chord of its curve neighbours towards their midpoint; zero where the node does not move.

    Args:
        points: Nodes (V, 3).
        tri: Triangles (T, 3).
        ref: Reference normal per triangle (T, 3).
        curve: Curve nodes that move (V,).
        move: Nodes that move (V,).
        low: Lower curve neighbour per node (V,).
        high: Higher curve neighbour per node (V,).

    Returns:
        (V, 3) steps.
    """
    n, corner = len(points), tri.reshape(-1)
    q = points[tri]
    area = torch.linalg.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]).norm(dim=1)
    weight = points.new_zeros(n).index_add_(0, corner, area.repeat_interleave(3))
    target = points.new_zeros(n, 3).index_add_(
        0, corner, (area[:, None] * q.mean(1)).repeat_interleave(3, 0)
    )
    target = target / weight.clamp_min(TINY)[:, None]
    target = torch.where(
        weight[:, None] > 0, target, points
    )  # a ring of zero area: stay
    normal = unit(
        points.new_zeros(n, 3).index_add_(0, corner, ref.repeat_interleave(3, 0))
    )
    step = target - points
    step = step - (step * normal).sum(1, keepdim=True) * normal
    tangent = unit(points[high] - points[low])
    middle = 0.5 * (points[low] + points[high]) - points
    along = (middle * tangent).sum(1, keepdim=True) * tangent
    return torch.where(curve[:, None], along, step) * move[:, None]


def switchbacks(points: Tensor, seg: Tensor, kind: Tensor) -> tuple[Tensor, Tensor]:
    """Curve nodes where the curve turns back (its two segments point against each other).

    Args:
        points: Nodes (V, 3).
        seg: Curve segments (S, 2).
        kind: Node kinds (V,).

    Returns:
        The switchback nodes and the nearer of their two neighbours.
    """
    low, high, deg = curve_neighbours(seg, len(points))
    node = ((kind == CURVE) & (deg == 2)).nonzero()[:, 0]
    back, ahead = points[node] - points[low[node]], points[high[node]] - points[node]
    node = node[(back * ahead).sum(1) < 0]
    near = torch.where(
        (points[node] - points[low[node]]).norm(dim=1)
        < (points[node] - points[high[node]]).norm(dim=1),
        low[node],
        high[node],
    )
    return node, near


def _remap(moved_to: Tensor, tri: Tensor) -> tuple[Tensor, Tensor]:
    """Triangles with their nodes mapped by `to`, and which of them keep three distinct nodes."""
    new_tri = moved_to[tri]
    return new_tri, ~degenerate(new_tri)


def collapse(mesh: Mesh, field: Field, config: Config) -> Mesh:
    """Collapse folded needles and curve switchbacks, collapse_rounds rounds.

    The shortest edge of every folded triangle goes away: the node of lower rank (corner > curve > surface)
    moves onto the other; two curve nodes only on the same curve, never two corners. A switchback node goes
    onto its nearer neighbour (first in the independent set). One collapse per node per round; a collapse that
    folds a triangle around it is undone. Nodes are not removed (they become unused).

    Args:
        mesh: The mesh.
        field: The face field.
        config: The knobs (collapse_rounds).

    Returns:
        The mesh after collapses.
    """
    points, tri, seg = mesh.points.clone(), mesh.tri, mesh.seg
    which, kind, face = mesh.node_which, mesh.node_kind, mesh.tri_face
    n_nodes, device = len(points), points.device
    cache = mesh.ref
    for _ in range(config.collapse_rounds):
        ref, cache = _normals(cache, field, points, tri, face, mesh.node_slot)
        area = signed_area(points, tri, ref)
        fold = (area < 0) & (face >= 0)
        switch_node, switch_to = switchbacks(points, seg, kind)
        if not fold.any() and not len(
            switch_node
        ):  # one sync saves the round's ragged ops and their syncs
            break
        folded_tri = tri[fold]
        edges = torch.stack(
            [folded_tri[:, [0, 1]], folded_tri[:, [1, 2]], folded_tri[:, [2, 0]]], 1
        )  # (F, 3, 2)
        length = (points[edges[..., 0]] - points[edges[..., 1]]).norm(dim=-1)
        moving, target = edges[
            torch.arange(len(folded_tri), device=device), length.argmin(1)
        ].T
        moving, target = (
            torch.cat([switch_node, moving]),
            torch.cat([switch_to, target]),
        )  # switchbacks first: they win the independent set
        swap = (
            kind[moving] > kind[target]
        )  # b = the node of higher rank; a moves onto b
        moving, target = (
            torch.where(swap, target, moving),
            torch.where(swap, moving, target),
        )
        same_curve = (
            which[moving][:, :2].sort(1).values == which[target][:, :2].sort(1).values
        ).all(1)
        kind_a, kind_b = kind[moving], kind[target]
        allowed = (
            (kind_a == SURFACE)
            | ((kind_a == CURVE) & (kind_b == CURVE) & same_curve)
            | ((kind_a == CURVE) & (kind_b == CORNER))
        )
        moving, target = moving[allowed], target[allowed]
        # independent set: a node takes part in one collapse (the first candidate that names it)
        order = torch.arange(len(moving), device=device)
        first = torch.full((n_nodes,), len(moving), device=device).scatter_reduce(
            0, torch.cat([moving, target]), torch.cat([order, order]), "amin"
        )
        win = (first[moving] == order) & (first[target] == order)
        moving, target = moving[win], target[win]
        moved_to = torch.arange(n_nodes, device=device)
        moved_to[moving] = target
        new_tri, alive = _remap(moved_to, tri)
        new_fold = (
            alive & (area >= 0) & (signed_area(points, new_tri, ref) < 0)
        )  # same reference: the triangle's own face
        bad = torch.zeros(n_nodes, dtype=torch.bool, device=device)
        bad[new_tri[new_fold].reshape(-1)] = True
        keep = ~bad[target]  # undo: a collapse onto a node of a newly folded triangle
        moved_to = torch.arange(n_nodes, device=device)
        moved_to[moving[keep]] = target[keep]
        new_tri, alive = _remap(moved_to, tri)
        tri, face = new_tri[alive], face[alive]
        cache = cache.take(alive)
        seg = moved_to[seg]
        seg = seg[seg[:, 0] != seg[:, 1]]
    return Mesh(points, tri, face, seg, kind, which, mesh.node_slot, cache)


def adam_step(
    params: Tensor, grad: Tensor, avg: Tensor, avg_sq: Tensor, step: int, lr: float
) -> tuple[Tensor, Tensor, Tensor]:
    """One Adam step, the arithmetic of torch.optim.Adam (single tensor, no weight decay) without torch.optim.

    torch.optim's step imports torch._dynamo, which TorchCAD keeps out of a fresh process.

    Args:
        params: Parameters.
        grad: Their gradient.
        avg: First moment.
        avg_sq: Second moment.
        step: Step number, from 1.
        lr: Learning rate.

    Returns:
        New parameters, first moment, second moment.
    """
    beta1, beta2 = ADAM_BETAS
    avg = avg.lerp(grad, 1 - beta1)
    avg_sq = avg_sq.mul(beta2).addcmul(grad, grad, value=1 - beta2)
    step_size = lr / (1 - beta1 ** float(step))
    denom = (avg_sq.sqrt() / (1 - beta2 ** float(step)) ** 0.5).add(ADAM_EPS)
    return params.addcdiv(avg, denom, value=-step_size), avg, avg_sq


def energy_grad(points: Tensor, tri: Tensor, ref: Tensor, delta: float) -> Tensor:
    """Gradient of the untangle energy sum |e|^2 / h(A) (see `untangle`) at x, in closed form.

    Edges e_k = q_{k+1} - q_k. dS/dq_k = 2 (e_{k-1} - e_k), dA/dq_k = R x e_{k+1} / 2.

    Args:
        points: Nodes (V, 3).
        tri: Triangles (T, 3).
        ref: Reference normal per triangle (T, 3).
        delta: The regularizer d.

    Returns:
        (V, 3) gradient.
    """
    corner = points[tri]
    edge = corner.roll(-1, 1) - corner
    edge_sq = (edge * edge).sum((1, 2))
    area = (torch.linalg.cross(edge[:, 0], -edge[:, 2]) * ref).sum(1) / 2
    root = torch.sqrt(area * area + 4 * delta * delta)
    h_area = (area + root) / 2
    d_edge_sq = 2 * (edge.roll(1, 1) - edge)
    d_area = torch.linalg.cross(ref[:, None].expand(-1, 3, -1), edge.roll(-1, 1)) / 2
    d_h = (1 + area / root) / 2  # dh(A) / dA
    grad = (
        d_edge_sq / h_area[:, None, None]
        - (edge_sq * d_h / (h_area * h_area))[:, None, None] * d_area
    )
    # accumulate as autograd's backward of x[tri] does (deterministic on CUDA, unlike index_add_)
    out = torch.zeros_like(points)
    return out.index_put_((tri.reshape(-1),), grad.reshape(-1, 3), accumulate=True)


def untangle(mesh: Mesh, field: Field, config: Config) -> Mesh:
    """Unfold the remaining folds (Escobar / Garanzha energy), never worse.

    Region = folded triangles plus untangle_rings rings. Per triangle the signed area A along its frozen
    reference normal, energy sum |e|^2 / h(A), h(A) = (A + sqrt(A^2 + 4 d^2)) / 2: finite for A < 0, so one
    descent both unfolds and evens. Surface nodes move in their tangent plane, curve nodes along their chord,
    corners stay. Adam steps, d halves every steps / 4. A curve node slides at most untangle_slide of its shorter
    segment. Then the moved nodes go back onto their face or curve. A slot whose result has more folds than its
    input keeps its input.

    Args:
        mesh: The mesh.
        field: The face field.
        config: The knobs (untangle_*).

    Returns:
        The untangled mesh, or the input mesh.
    """
    points, tri, kind, face = (
        mesh.points.clone(),
        mesh.tri,
        mesh.node_kind,
        mesh.tri_face,
    )
    n, slot = len(points), mesh.node_slot
    tri_slot = slot[tri[:, 0]]
    ref, cache = _normals(mesh.ref, field, points, tri, face, slot)
    mesh = replace(mesh, ref=cache)
    fold = folded(mesh, ref)
    if not fold.any():  # the one host sync that decides on the fallback
        return mesh

    def per_slot(tri_mask: Tensor) -> Tensor:
        """Count of the masked triangles per slot, at index slot of an (n,) array (n >= slots; no sync)."""
        return torch.zeros_like(slot).index_add_(0, tri_slot, tri_mask.long())

    count_in = per_slot(fold)
    region = tri_to_nodes(fold, tri, n)
    for _ in range(config.untangle_rings):
        region = region | tri_to_nodes(region[tri].any(1), tri, n)
    in_region = region[tri].any(1) & (face >= 0)
    low, high, degree = curve_neighbours(mesh.seg, n)
    low, high = low.clamp(max=n - 1), high.clamp(min=0)
    curve = (kind == CURVE) & (degree == 2)
    surface = kind == SURFACE
    move = region & (surface | curve)
    normal = unit(
        torch.zeros_like(points).index_add_(
            0, tri.reshape(-1), ref.repeat_interleave(3, 0)
        )
    )
    tangent = unit(torch.where(curve[:, None], points[low] - points[high], 0.0))
    plane = move_planes(normal, tangent, surface, move)
    x = untangle_descent(
        points, tri[in_region], ref[in_region], plane, config, field.cell
    )
    # a curve node does not pass its neighbours
    room = torch.minimum(
        (points - points[high]).norm(dim=1), (points - points[low]).norm(dim=1)
    )
    dx = x - points
    scale = (config.untangle_slide * room / dx.norm(dim=1).clamp_min(TINY)).clamp(max=1)
    x = torch.where(curve[:, None], points + dx * scale[:, None], x)
    face_of = torch.full((n,), -1, device=points.device).scatter_reduce(
        0, tri.reshape(-1), face.repeat_interleave(3), "amax"
    )
    x = project(
        field,
        x,
        move & surface & (face_of >= 0),
        face_of,
        move & curve,
        mesh.node_which,
    )
    out_ref, out_cache = _normals(cache, field, x, tri, face, slot)
    out = replace(mesh, points=x, ref=out_cache)
    worse = per_slot(folded(out, out_ref)) > count_in  # never worse, per slot
    node_worse, tri_worse = worse[slot][:, None], worse[tri_slot]
    out_cache = Normals(
        torch.where(tri_worse[:, None], cache.at, out_cache.at),
        torch.where(tri_worse, cache.face, out_cache.face),
        torch.where(tri_worse[:, None], cache.normal, out_cache.normal),
    )
    return replace(mesh, points=torch.where(node_worse, points, x), ref=out_cache)


def move_planes(
    normal: Tensor, tangent: Tensor, surface: Tensor, move: Tensor
) -> Tensor:
    """Per node the projection of its gradient: onto the tangent plane (surface), the chord (curve), zero
    (fixed).

    Args:
        normal: Unit normal per node (V, 3).
        tangent: Unit chord per curve node (V, 3), zero elsewhere.
        surface: Surface nodes (V,).
        move: Nodes that move (V,).

    Returns:
        (V, 3, 3) projections.
    """
    eye = torch.eye(3, dtype=normal.dtype, device=normal.device)
    nn = normal[:, :, None] * normal[:, None, :]
    tt = tangent[:, :, None] * tangent[:, None, :]
    plane = torch.where(surface[:, None, None], eye - nn, tt)
    return plane * move[:, None, None]


def untangle_descent(
    points: Tensor,
    tri: Tensor,
    ref: Tensor,
    plane: Tensor,
    config: Config,
    cell: float,
) -> Tensor:
    """Adam steps on the untangle energy of the region's triangles. The descent runs on their nodes only: every
    other node has a zero gradient and Adam leaves it where it is.

    Args:
        points: Nodes (V, 3).
        tri: The region's triangles (T', 3).
        ref: Their reference normals (T', 3).
        plane: Gradient projection per node (V, 3, 3).
        config: The knobs (untangle_steps, untangle_lr, untangle_delta).
        cell: Cell size.

    Returns:
        (V, 3) the nodes after the descent.
    """
    delta = config.untangle_delta * cell * cell
    steps = config.untangle_steps
    used, local = torch.unique(tri, return_inverse=True)
    used_plane = plane[used]
    x = points[used]
    avg, avg_sq = torch.zeros_like(x), torch.zeros_like(x)
    for k in range(steps):
        if k and k % (steps // 4) == 0:
            delta = delta / 2
        grad = (used_plane @ energy_grad(x, local, ref, delta)[:, :, None])[:, :, 0]
        x, avg, avg_sq = adam_step(
            x, grad, avg, avg_sq, k + 1, config.untangle_lr * cell
        )
    out = points.clone()
    out[used] = x
    return out
