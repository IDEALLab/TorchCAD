"""The hole of the build: far wedge flips, the strip along their curves, corner caps, the hole's boundary loops
and their runs (fronts and cap runs)."""

from dataclasses import dataclass

import torch
from torch import Tensor

from torchcad.program import CADProgram
from torchcad.sharp.extract import (
    OWNS,
    RESIDUAL,
    WEDGE,
    Extraction,
    body_field_slots,
    phantoms,
    solve_slots,
)
from torchcad.sharp.lists import rank_lists
from torchcad.sharp.ops import (
    LARGEST,
    SMALLEST,
    edge_table,
    expand,
    lexsort,
    pair_key,
    slot_ranges,
    starts,
)
from torchcad.sharp.template import Nodes, flip_slots

# lengths in cells
FAR = 1.0  # an edge point farther than this from its flip edge: a thin wedge
OFF_BODY = 1.0  # an edge or corner point farther than this off the body is frozen at its DMC edge
MAX_STRIP = 8.0  # cap on the strip width
CLUSTER = 0.5  # corners closer than this are one junction
CHUNK = 4096  # rows of a distance block (bounds the (rows, far points) distance matrix)
CORNER_CHUNK = (
    64  # hit corners per distance block of the corner caps (a (V, chunk) matrix)
)
NEAR_STRIP = 2.0  # a vertex this much nearer than D + NEAR_STRIP to a far edge point is a strip candidate


def far_wedges(ext: Extraction) -> Tensor:
    """Flips whose edge point moved more than FAR cells where its two faces form a wedge, phantoms excepted
    (extract.phantoms: a point no face owns on a pair without a real wedge, where a face thinner than a cell
    lies between the two faces).

    Args:
        ext: The extraction.

    Returns:
        (E,) bool.
    """
    points = ext.edge_points
    far = (points.moved > FAR) & (
        (points.normal[:, 0] * points.normal[:, 1]).sum(1) < WEDGE
    )
    return far & ~phantoms(ext)[0]


def frozen_points(prog: CADProgram, ext: Extraction, far: Tensor) -> Tensor:
    """Edge and corner points the mesh must not follow: phantom edge points and points more than a cell off the
    body, far wedges excepted. One field call at the points no face owns or that did not converge.

    Args:
        prog: The program.
        ext: The extraction.
        far: Far wedge flips (E,).

    Returns:
        (E + C,) bool.
    """
    edge, corner = ext.edge_points, ext.corner_points
    frozen = torch.cat(
        [phantoms(ext)[0], torch.zeros_like(corner.moved, dtype=torch.bool)]
    )
    which = torch.cat([edge.which, corner.which])
    suspect = (torch.cat([edge.margin, corner.margin]) > OWNS) | (
        torch.cat([edge.residual, corner.residual]) > RESIDUAL
    )
    at = suspect.nonzero()[:, 0]
    if len(at):
        point = torch.cat([edge.point, corner.point])[at]
        value = body_field_slots(prog, ext.slots, point, ext.slots.slot[which[at, 0]])
        frozen[at[value.abs() > OFF_BODY * ext.cell]] = True
    frozen[: len(far)] &= ~far
    return frozen


@dataclass
class Strip:
    """The hole and the strip solve.

    Attributes:
        hole: Per DMC triangle (T,) bool.
        foot: Per DMC vertex its foot on (owner, partner) (V, 3), nan where not a strip candidate.
        partner: Per DMC vertex the other face of its nearest far edge point (V,), -1 where not a candidate.
        alias: Per corner the corner that stands for its junction (C,), -1 for itself.
    """

    hole: Tensor
    foot: Tensor
    partner: Tensor
    alias: Tensor


def find_strip(prog: CADProgram, ext: Extraction, far: Tensor) -> Strip:
    """The hole: triangles with a far flip, the strip within D of the curve, corner caps, islands. 6 field calls.

    D is per slot; the nearest far edge point is searched per slot (slot-major vertices and edge points).

    Args:
        prog: The program.
        ext: The extraction.
        far: Far wedge flips (E,).

    Returns:
        The strip.
    """
    tri, own, points, cell = ext.triangles, ext.owner, ext.projected, ext.cell
    device, edge_points = points.device, ext.edge_points
    n_slots = len(ext.slots.pairs)
    slots = flip_slots(ext)
    far_or_none = torch.cat([far, far.new_zeros(1)])  # slot -1 reads the False pad
    hole = far_or_none[slots].any(1)
    far_faces = torch.zeros(ext.slots.count + 1, dtype=torch.bool, device=device)
    far_faces[edge_points.which[far][:, :2].reshape(-1)] = True
    # a triangle that touches a third face keeps its template split: the strip stops at other curves
    pair_only = far_faces[own.clamp(min=-1)][tri].all(1) & (own[tri] >= 0).all(1)
    foot = torch.full_like(points, torch.nan)
    partner = torch.full((len(points),), -1, dtype=torch.long, device=device)
    alias = torch.full((len(ext.corners),), -1, dtype=torch.long, device=device)
    if bool(far.any()):
        far_point, far_which = edge_points.point[far], edge_points.which[far][:, :2]
        far_slot = ext.slots.slot[far_which[:, 0]]
        widest = torch.full((n_slots,), -torch.inf, dtype=points.dtype, device=device)
        widest = widest.scatter_reduce(0, far_slot, edge_points.moved[far], "amax")
        width = (widest.clamp(max=MAX_STRIP) + 1) * cell  # -inf for a slot without far
        best = torch.full((len(points),), torch.inf, dtype=points.dtype, device=device)
        arg = torch.zeros(len(points), dtype=torch.long, device=device)
        for (v0, v1), (f0, f1) in zip(
            slot_ranges(ext.slot, n_slots), slot_ranges(far_slot, n_slots)
        ):
            if f0 == f1:
                continue
            for a0 in range(v0, v1, CHUNK):
                a1 = min(a0 + CHUNK, v1)
                owner_rows = own[a0:a1, None]
                mine = (far_which[None, f0:f1, 0] == owner_rows) | (
                    far_which[None, f0:f1, 1] == owner_rows
                )
                dist = torch.cdist(points[a0:a1], far_point[f0:f1])
                best[a0:a1], at = torch.where(mine, dist, torch.inf).min(1)
                arg[a0:a1] = at + f0
        width = width[ext.slot]
        candidate = (best < width + NEAR_STRIP * cell).nonzero()[:, 0]
        near_which = far_which[arg[candidate]]
        other = torch.where(
            near_which[:, 0] == own[candidate], near_which[:, 1], near_which[:, 0]
        )
        which = torch.stack(
            [
                torch.minimum(own[candidate], other),
                torch.maximum(own[candidate], other),
                torch.full_like(other, -1),
            ],
            1,
        )
        foot[candidate] = solve_slots(prog, ext.slots, which, points[candidate])
        partner[candidate] = other
        in_strip = (foot - points).norm(dim=1) < width  # nan -> False
        hole = hole | (in_strip[tri].any(1) & pair_only)
        if len(ext.corners):
            hole, alias = corner_caps(ext, hole, far_faces, width)
    on_hole = torch.zeros(len(points), dtype=torch.bool, device=device)
    on_hole[tri[hole].reshape(-1)] = True
    hole = hole | (on_hole[tri].all(1) & pair_only)  # islands
    return Strip(hole, foot, partner, alias)


def corner_caps(
    ext: Extraction, hole: Tensor, far_faces: Tensor, width: Tensor
) -> tuple[Tensor, Tensor]:
    """At a hole corner of two far faces, every triangle of the junction's faces with a vertex within D of the
    corner joins the hole. The junction's coincident corners (within CLUSTER cells, of its slot) alias to the
    first hit one.

    Args:
        ext: The extraction.
        hole: Per DMC triangle (T,) bool.
        far_faces: Faces of far flips (count + 1,) bool.
        width: Strip width of each vertex's slot (V,).

    Returns:
        The hole and the alias per corner (C,).
    """
    tri, own, points = ext.triangles, ext.owner, ext.projected
    corner_which, corner_point = ext.corner_points.which, ext.corner_points.point
    n_slots = len(ext.slots.pairs)
    far_pair = far_faces[corner_which.clamp(min=0)].sum(1) >= 2
    hits = (hole[ext.corners] & far_pair).nonzero()[:, 0]
    corner_slot = ext.slots.slot[
        corner_which[:, 0]
    ]  # slot-major: corner triangles ascending
    hit_d = width[tri[ext.corners[hits], 0]]
    # junctions per slot: hits x the slot's corners; one node per junction, first come in corner order (a small
    # host-side build over the hit corners)
    alias = [-1] * len(ext.corners)
    hit_rows, corner_rows = [hits[:0]], [hits[:0]]
    for (h0, h1), (c0, c1) in zip(
        slot_ranges(corner_slot[hits], n_slots), slot_ranges(corner_slot, n_slots)
    ):
        if h0 == h1:
            continue
        group = (
            torch.cdist(corner_point[hits[h0:h1]], corner_point[c0:c1])
            < CLUSTER * ext.cell
        )
        group_hit, group_corner = group.nonzero(as_tuple=True)
        hit_rows.append(group_hit + h0)
        corner_rows.append(group_corner + c0)
        for corner_id, row in zip(hits[h0:h1].tolist(), group.tolist()):
            if alias[corner_id] < 0:
                for k, near_c in enumerate(row, start=c0):
                    if near_c and k != corner_id and alias[k] < 0:
                        alias[k] = corner_id
    hit_row, corner_of_hit = torch.cat(hit_rows), torch.cat(corner_rows)
    faces_of = corner_which[corner_of_hit]
    faces3 = torch.zeros(
        len(hits), len(far_faces), dtype=torch.bool, device=points.device
    )
    used = faces_of >= 0
    faces3[hit_row[:, None].expand(-1, 3)[used], faces_of[used]] = True
    add = torch.zeros_like(hole)
    for a0 in range(0, len(hits), CORNER_CHUNK):
        a1 = a0 + CORNER_CHUNK
        gap = (points[:, None] - corner_point[hits[a0:a1]][None]).norm(dim=-1)
        near = gap < hit_d[a0:a1]  # (V, h)
        mine = faces3[a0:a1][:, own.clamp(min=-1)].T & (own >= 0)[:, None]
        add = add | (near[tri].any(1) & mine[tri].all(1)).any(1)
    return hole | add, torch.tensor(alias, dtype=torch.long, device=points.device)


def boundary_loops(edges: Tensor, n_nodes: int) -> tuple[Tensor, Tensor, Tensor]:
    """Chains of boundary edges, in a fixed order: open chains between nodes of degree != 2, each from the
    end that comes first in edge order (then its smaller neighbour); then closed loops, each from its first node
    towards its smaller neighbour. Both by list ranking on directed half-edges.

    Args:
        edges: (M, 2) unique edges, low < high, sorted.
        n_nodes: Number of nodes.

    Returns:
        Nodes (flat), loop id per node (ascending), closed per loop.
    """
    device, n_edges = edges.device, len(edges)
    half = torch.arange(2 * n_edges, device=device)
    src = torch.cat([edges[:, 0], edges[:, 1]])
    dst = torch.cat([edges[:, 1], edges[:, 0]])
    twin = (half + n_edges) % (2 * n_edges)
    deg = torch.bincount(src, minlength=n_nodes)
    # a node's rank: the edge it first appears in, then its id (a deterministic start for every chain)
    first = torch.full((n_nodes,), n_edges, device=device).scatter_reduce(
        0, src, half % n_edges, "amin"
    )
    used = torch.unique(src)
    rank = torch.full((n_nodes,), -1, device=device)
    rank[used[lexsort(first[used], used)]] = torch.arange(len(used), device=device)
    label = rank[src] * n_nodes + dst
    # successor: through a node of degree 2, the other edge out of it
    by_src = torch.sort(src, stable=True).indices
    out0 = torch.cumsum(deg, 0) - deg
    out_first = by_src[out0[dst].clamp(max=2 * n_edges - 1)]
    out_second = by_src[(out0[dst] + 1).clamp(max=2 * n_edges - 1)]
    succ = torch.where(
        deg[dst] == 2, torch.where(out_first == twin, out_second, out_first), -1
    )
    bits = max(1, (2 * n_edges).bit_length())

    def heads(succ: Tensor) -> tuple[Tensor, Tensor]:
        """Per half-edge the first of its chain and the distance to it."""
        pred = torch.full_like(half, -1)
        pred[succ[succ >= 0]] = half[succ >= 0]
        return rank_lists(pred)

    ptr, _ = heads(succ)
    pred = torch.full_like(half, -1)
    pred[succ[succ >= 0]] = half[succ >= 0]
    cycle = pred[ptr] >= 0
    low, jump = label.clone(), torch.where(cycle, succ, half)
    for _ in range(bits):
        low, jump = torch.minimum(low, low[jump]), jump[jump]
    cut = cycle & (
        label == low
    )  # a cycle starts at its smallest label: break the edge into it
    succ = torch.where(cut[succ.clamp(min=0)] & (succ >= 0), -1, succ)
    ptr, dist = heads(succ)
    key = label[ptr]
    keep = key < key[twin]  # of the two directions, the one from the lower start
    walked = keep.nonzero()[:, 0]
    tail = walked[succ[walked] < 0]
    tail = tail[~cycle[tail]]  # an open chain also lists its last node
    node = torch.cat([src[walked], dst[tail]])
    closed = torch.cat([cycle[walked], cycle[tail]])
    key = torch.cat([key[walked], key[tail]])
    pos = torch.cat([dist[walked], dist[tail] + 1])
    order = lexsort(closed.long(), key, pos)
    node, closed, key = node[order], closed[order], key[order]
    new = torch.ones_like(closed)
    new[1:] = (key[1:] != key[:-1]) | (closed[1:] != closed[:-1])
    loop = torch.cumsum(new.long(), 0) - 1
    return node, loop, closed[new]


@dataclass
class Runs:
    """Runs of DMC vertices of one face along the hole loops: fronts (with a partner face) or cap runs.

    Attributes:
        node: Nodes (N,), grouped by run.
        run: Run id per node (N,), ascending.
        closed: Per run (R,): a whole closed loop of one face.
        face: Per run (R,).
        partner: Per run (R,), -1 for a cap run.
        ends: Per run (R, 2) the curve node before and after it, -1 for none.
    """

    node: Tensor
    run: Tensor
    closed: Tensor
    face: Tensor
    partner: Tensor
    ends: Tensor

    def take(self, runs: Tensor) -> "Runs":
        """The given runs, in the given order, renumbered.

        Args:
            runs: (R',) run ids.

        Returns:
            The runs.
        """
        new = torch.full_like(self.face, -1)
        new[runs] = torch.arange(len(runs), device=runs.device)
        keep = (new[self.run] >= 0).nonzero()[:, 0]
        keep = keep[torch.sort(new[self.run[keep]], stable=True).indices]
        return Runs(
            self.node[keep],
            new[self.run[keep]],
            self.closed[runs],
            self.face[runs],
            self.partner[runs],
            self.ends[runs],
        )


def runs_of(
    node: Tensor, loop: Tensor, closed: Tensor, owner: Tensor, partner_of: Tensor
) -> Runs:
    """The runs of the loops (see Runs). A closed loop is first rotated to start at a cut (a curve node or a face
    change) and its first node is repeated at the end; a closed loop of DMC vertices of one face is one closed run.

    Args:
        node: Loop nodes (N,).
        loop: Loop id per node (N,), ascending.
        closed: Per loop (L,).
        owner: Face per DMC vertex (V,).
        partner_of: Strip partner per DMC vertex (V,).

    Returns:
        All runs, in loop order.
    """
    dev = node.device
    single, cut = loop_cuts(node, loop, closed, owner)
    seq, seq_loop = walked_loops(node, loop, closed, ~single, cut)
    member, run, run_first, ends = runs_along(seq, seq_loop, owner)
    n_runs = len(run_first)
    # the single-face closed loops are one run each; all runs in loop order
    single_loops = single.nonzero()[:, 0]
    in_single = single[loop]
    run_loop = torch.cat([seq_loop[run_first], single_loops])
    all_node = torch.cat([seq[member], node[in_single]])
    all_run = torch.cat(
        [run[member], n_runs + torch.searchsorted(single_loops, loop[in_single])]
    )
    all_ends = torch.cat([ends, torch.full((len(single_loops), 2), -1, device=dev)])
    all_closed = torch.cat(
        [
            torch.zeros(n_runs, dtype=torch.bool, device=dev),
            torch.ones_like(single_loops, dtype=torch.bool),
        ]
    )
    order = torch.sort(run_loop, stable=True).indices  # runs in loop order
    renum = torch.empty_like(order)
    renum[order] = torch.arange(len(order), device=dev)
    all_run = renum[all_run]
    by_run = torch.sort(all_run, stable=True).indices
    all_node, all_run = all_node[by_run], all_run[by_run]
    face = owner[all_node[starts(all_run, len(order))[0]]]
    partner = run_partners(all_node, all_run, partner_of, len(face))
    return Runs(all_node, all_run, all_closed[order], face, partner, all_ends[order])


def loop_cuts(
    node: Tensor, loop: Tensor, closed: Tensor, owner: Tensor
) -> tuple[Tensor, Tensor]:
    """Per loop whether it is a closed loop of DMC vertices of one face, and its first cut (a curve node, or a
    DMC vertex whose face differs from the one before it), 0 for none.

    Args:
        node: Loop nodes (N,).
        loop: Loop id per node (N,), ascending.
        closed: Per loop (L,).
        owner: Face per DMC vertex (V,).

    Returns:
        (L,) bool and (L,) positions.
    """
    dev, n_vertices, n_loops = node.device, len(owner), len(closed)
    first, count = starts(loop, n_loops)
    pos = torch.arange(len(node), device=dev) - first[loop]
    dmc = node < n_vertices
    own = torch.where(dmc, owner[node.clamp(max=n_vertices - 1)], -2)
    has_curve = torch.zeros(n_loops, dtype=torch.bool, device=dev)
    has_curve[loop[~dmc]] = True
    low = torch.full((n_loops,), LARGEST, device=dev)
    low = low.scatter_reduce(0, loop, own, "amin")
    high = torch.full((n_loops,), SMALLEST, device=dev)
    high = high.scatter_reduce(0, loop, own, "amax")
    single = closed & ~has_curve & (low == high)
    prev = torch.where(
        pos == 0, first[loop] + count[loop] - 1, torch.arange(len(node), device=dev) - 1
    )
    is_cut = ~dmc | (dmc[prev] & (own != own[prev]))
    cut = torch.full((n_loops,), LARGEST, device=dev)
    cut = cut.scatter_reduce(0, loop, torch.where(is_cut, pos, LARGEST), "amin")
    return single, torch.where(cut == LARGEST, 0, cut)


def walked_loops(
    node: Tensor, loop: Tensor, closed: Tensor, walked: Tensor, cut: Tensor
) -> tuple[Tensor, Tensor]:
    """The walked sequence of the given loops: closed ones rotated to their cut, their first node repeated.

    Args:
        node: Loop nodes (N,).
        loop: Loop id per node (N,), ascending.
        closed: Per loop (L,).
        walked: Per loop whether it is walked (L,).
        cut: Per loop its first cut (L,).

    Returns:
        Nodes of the sequence and their loop.
    """
    first, count = starts(loop, len(closed))
    rest = walked.nonzero()[:, 0]
    item, t = expand(count[rest] + closed[rest].long())
    seq_loop = rest[item]
    at = torch.where(closed[seq_loop], (cut[seq_loop] + t) % count[seq_loop], t)
    return node[first[seq_loop] + at], seq_loop


def runs_along(
    seq: Tensor, seq_loop: Tensor, owner: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Runs of consecutive DMC vertices of one face along walked sequences, with the curve node before and after.

    Args:
        seq: Walked nodes (M,).
        seq_loop: Their loop (M,).
        owner: Face per DMC vertex (V,).

    Returns:
        Per node whether it is a run member (M,), its run (M,), each run's first node (R,), its ends (R, 2).
    """
    dev, n_vertices = seq.device, len(owner)
    seq_dmc = seq < n_vertices
    seq_own = torch.where(seq_dmc, owner[seq.clamp(max=n_vertices - 1)], -2)
    same_seq = torch.zeros_like(seq_dmc)
    same_seq[1:] = seq_loop[1:] == seq_loop[:-1]
    prev_dmc = torch.zeros_like(seq_dmc)
    prev_dmc[1:] = seq_dmc[:-1]
    prev_own = torch.full_like(seq_own, -3)
    prev_own[1:] = seq_own[:-1]
    member = seq_dmc
    start = member & (~same_seq | ~prev_dmc | (seq_own != prev_own))
    run = torch.cumsum(start.long(), 0) - 1
    idx = torch.arange(len(seq), device=dev)
    run_first = idx[start]
    run_last = torch.full((len(run_first),), -1, device=dev)
    run_last = run_last.scatter_reduce(0, run[member], idx[member], "amax")
    before = (run_first - 1).clamp(min=0)
    has_before = (
        (run_first > 0)
        & (seq_loop[before] == seq_loop[run_first])
        & (seq[before] >= n_vertices)
    )
    after = (run_last + 1).clamp(max=max(len(seq) - 1, 0))
    has_after = (
        (run_last + 1 < len(seq))
        & (seq_loop[after] == seq_loop[run_first])
        & (seq[after] >= n_vertices)
    )
    ends = torch.stack(
        [
            torch.where(has_before, seq[before], -1),
            torch.where(has_after, seq[after], -1),
        ],
        1,
    )
    return member, run, run_first, ends


def run_partners(node: Tensor, run: Tensor, partner_of: Tensor, n_runs: int) -> Tensor:
    """Per run the most common strip partner of its nodes (ties: the smallest face), -1 for none.

    Args:
        node: Run nodes (N,).
        run: Run per node (N,).
        partner_of: Strip partner per DMC vertex (V,).
        n_runs: Number of runs.

    Returns:
        (R,) faces.
    """
    partner = partner_of[node]
    has = partner >= 0
    base = len(partner_of) + 1
    keys, count = torch.unique(run[has] * base + partner[has], return_counts=True)
    key_run, key_face = keys // base, keys % base
    best = lexsort(key_run, -count, key_face)
    key_run, key_face = key_run[best], key_face[best]
    head = torch.ones_like(key_run, dtype=torch.bool)
    head[1:] = key_run[1:] != key_run[:-1]
    out = torch.full((n_runs,), -1, dtype=torch.long, device=node.device)
    out[key_run[head]] = key_face[head]
    return out


@dataclass
class FacePairs:
    """The face pairs of the fronts.

    Attributes:
        of_front: Pair rank per front (F,).
        faces: Faces per pair (P, 2), low first.
        key: Per pair low * count + high (P,).
        node_key: Per node of the node table before the curves: its pair key (ops.pair_key), -1 where it has not
            two faces. Every key lookup of the build is at such a node.
    """

    of_front: Tensor
    faces: Tensor
    key: Tensor
    node_key: Tensor


def group_fronts(fronts: Runs, nodes: Nodes, count: int) -> tuple[Runs, FacePairs]:
    """Fronts ordered by pair (pairs by first appearance), then in front order.

    Args:
        fronts: The fronts in run order.
        nodes: The node table.
        count: Number of global faces.

    Returns:
        The reordered fronts and their pairs.
    """
    low = torch.minimum(fronts.face, fronts.partner)
    high = torch.maximum(fronts.face, fronts.partner)
    key = low * count + high
    uniq, inv = torch.unique(key, return_inverse=True)
    idx = torch.arange(len(key), device=key.device)
    seen = torch.full((len(uniq),), len(key), device=key.device).scatter_reduce(
        0, inv, idx, "amin"
    )
    rank = torch.empty_like(seen)
    rank[torch.sort(seen).indices] = torch.arange(len(seen), device=key.device)
    order = torch.sort(rank[inv], stable=True).indices
    pair = rank[inv][order]
    first, _ = starts(pair, len(uniq))
    faces = torch.stack([low, high], 1)[order][first]
    pairs = FacePairs(
        pair, faces, faces[:, 0] * count + faces[:, 1], pair_key(nodes.which, count)
    )
    return fronts.take(order), pairs


def hole_runs(
    ext: Extraction, strip: Strip, kept_tri: Tensor, n_old: int
) -> tuple[Runs, Runs, Tensor]:
    """The fronts and cap runs of the hole's boundary, and the hole corners (one per junction).

    Args:
        ext: The extraction.
        strip: The strip.
        kept_tri: The template triangles outside the hole.
        n_old: Number of nodes of the template split.

    Returns:
        Fronts, cap runs, hole corner node ids (H,).
    """
    n_vertices, n_flips = len(ext.vertices), len(ext.flips)
    hole, device = strip.hole, kept_tri.device
    # loops: boundary edges of the kept mesh between hole nodes
    on = torch.zeros(n_old, dtype=torch.bool, device=device)
    on[ext.triangles[hole].reshape(-1)] = True
    flips = flip_slots(ext)[hole]
    on[n_vertices + flips[flips >= 0]] = True
    hole_corner = hole[ext.corners]
    on[n_vertices + n_flips + hole_corner.nonzero()[:, 0]] = True
    edges, edge_of = edge_table(kept_tri, n_old)
    in_one = torch.bincount(edge_of.reshape(-1), minlength=len(edges)) == 1
    boundary = edges[in_one & on[edges].all(1)]
    loop_node, loop_id, loop_closed = boundary_loops(boundary, n_old)
    runs = runs_of(loop_node, loop_id, loop_closed, ext.owner, strip.partner)
    corners = n_vertices + n_flips + (hole_corner & (strip.alias < 0)).nonzero()[:, 0]
    fronts = runs.take((runs.partner >= 0).nonzero()[:, 0])
    caps = runs.take((runs.partner < 0).nonzero()[:, 0])
    return fronts, caps, corners
