"""The curves of the build: every front node's foot, the curve samples of each face pair as chains with arc
length s, and the s of each front."""

from dataclasses import dataclass

import torch
from torch import Tensor

from torchcad.program import CADProgram
from torchcad.sharp.extract import OWNS, Extraction, solve_points_slots, solve_slots
from torchcad.sharp.faces import face_rows
from torchcad.sharp.hole import FacePairs, Runs, Strip
from torchcad.sharp.lists import jump_to, walk_lengths
from torchcad.sharp.mesh import CURVE
from torchcad.sharp.ops import (
    chunk_columns,
    corners_of_pairs,
    expand,
    interp,
    lexsort,
    median,
    nearest,
    nearest_corner,
    pad,
    starts,
    unit,
)
from torchcad.sharp.template import Nodes

# lengths in cells
MERGE = 0.3  # grid of the curve samples
LINK = 3.0  # link radius of a sample to the next; a walk this near a chain: a branch
AHEAD = 0.05  # how far ahead along the tangent a linked sample must be
MAX_STARTS = 50  # walks per pair: from at most this many samples without a predecessor
GAP = 100.0  # gap in s between two chains of one pair
TAIL = 0.75  # at a mid-curve end: nodes nearer than this x the median distance
NEAR_CORNER = 2.0  # a hole corner this near a pair's feet or curve end nodes is a sample of that pair
SPAN_TOL = 1e-12  # s round-off allowed at a span's ends (arc lengths are sums of float64 steps)
CORNER_CHUNK = 64  # corners per distance block of the candidate search
ROW_CHUNK = 256  # samples per distance block of the link search


def feet(
    prog: CADProgram,
    ext: Extraction,
    nodes: Nodes,
    fronts: Runs,
    face_pairs: FacePairs,
    strip: Strip,
    corners: Tensor,
) -> Tensor:
    """Every front node's foot on its pair's curve: the strip solve's point where it solved the same pair, a new
    solve where not; then the check step. A foot its faces do not own (past the curve's end) goes to the nearest
    hole corner of the pair.

    Args:
        prog: The program.
        ext: The extraction.
        nodes: The node table.
        fronts: The fronts, grouped by pair.
        face_pairs: The fronts' face pairs.
        strip: The strip.
        corners: Hole corner node ids (H,).

    Returns:
        Feet (N, 3) per front node.
    """
    pair, pairs = face_pairs.of_front, face_pairs.faces
    node = fronts.node
    pair_faces = pairs[pair[fronts.run]]
    which = torch.cat([pair_faces, torch.full_like(pair_faces[:, :1], -1)], 1)
    start = ext.projected[node]
    solved_start = strip.foot[node].clone()
    fresh = strip.partner[node] != fronts.partner[fronts.run]
    if bool(fresh.any()):
        solved_start[fresh] = solve_slots(prog, ext.slots, which[fresh], start[fresh])
    checked = solve_points_slots(
        prog, ext.slots, which, start, ext.cell, solved=solved_start
    )
    foot, past = checked.point.clone(), checked.margin > OWNS
    if bool(past.any()) and len(corners):
        corner_pos = nodes.points[corners]
        allowed = corners_of_pairs(nodes.which[corners], pair_faces[past])
        best, arg = nearest_corner(foot[past], corner_pos, allowed)
        moved = past.nonzero()[:, 0][best < torch.inf]
        foot[moved] = corner_pos[arg[best < torch.inf]]
    return foot


@dataclass
class Chains:
    """The curve samples of every pair.

    Attributes:
        pos: Chain entries (Q, 3): every sample on a chain (kept or not), in pair, chain, arc order.
        s: Their s (Q,).
        chain: Their chain (Q,), global id ascending.
        span: Per chain (Ch, 4): s of its first and last entry, and the clipped span lo, hi.
        chain_pair: Per chain its pair (Ch,).
        ring: Per pair (P,): one closed chain.
        period: Per pair (P,): the last s (+ the closing segment on a ring).
        node: Kept samples (S,): node ids, in pair and chain order.
        node_s: Their s (S,).
        node_pair: Their pair (S,).
        front_s: Per front node its s (N,).
    """

    pos: Tensor
    s: Tensor
    pair: Tensor
    chain: Tensor
    span: Tensor
    chain_pair: Tensor
    ring: Tensor
    period: Tensor
    node: Tensor
    node_s: Tensor
    node_pair: Tensor
    front_s: Tensor


def find_chains(
    prog: CADProgram,
    ext: Extraction,
    nodes: Nodes,
    fronts: Runs,
    face_pairs: FacePairs,
    foot: Tensor,
    corners: Tensor,
    segs: list[Tensor],
) -> Chains:
    """Curve samples per pair (see the module docstring). One field call (the tangents).

    Args:
        prog: The program.
        ext: The extraction.
        nodes: The node table; new samples are added.
        fronts: The fronts, grouped by pair.
        face_pairs: The fronts' face pairs.
        foot: Per front node its foot (N, 3).
        corners: Hole corner node ids (H,).
        segs: Collects new segments (S, 2); the chains' segments are added.

    Returns:
        The chains.
    """
    cell, pairs, n_pairs = ext.cell, face_pairs.faces, len(face_pairs.faces)
    cand = candidates(nodes, fronts, face_pairs, foot, corners, cell)
    samples = merge_samples(cand, cell, n_pairs)
    sample_pair = samples.pair
    first, count = starts(sample_pair, n_pairs)
    # tangent n_f x n_g at each sample (unsigned faces)
    n_samples = len(samples.pos)
    face = torch.cat([pairs[sample_pair, 0], pairs[sample_pair, 1]])
    _, grad = face_rows(prog, ext.slots, torch.cat([samples.pos, samples.pos]), face)
    tangent = unit(torch.linalg.cross(grad[:n_samples], grad[n_samples:], dim=1))
    fwd, near_i, near_j = links(samples.pos, tangent, sample_pair, first, count, cell)
    walks = longest_walks(fwd, sample_pair, first, n_pairs)
    taken, n_taken = accept_walks(walks, near_i, near_j, n_samples, n_pairs)
    arcs = arc_lengths(samples.pos, walks, taken, cell)
    s_rep = sample_s(samples, arcs, n_pairs)
    ring, period = rings(samples.pos, walks, arcs, n_taken, n_pairs, cell)
    front_s = s_rep[samples.of_candidate[cand.of_foot]]
    front_pair = sample_pair[samples.of_candidate[cand.of_foot]]
    lo, hi = clip_spans(samples, arcs, front_s, front_pair, ring)
    kept = (arcs.s >= lo[arcs.chain] - SPAN_TOL) & (arcs.s <= hi[arcs.chain] + SPAN_TOL)
    node = chain_nodes(nodes, samples, arcs, kept, ring, pairs, segs)
    return Chains(
        arcs.pos,
        arcs.s,
        arcs.pair,
        arcs.chain,
        torch.stack([arcs.s[arcs.first], arcs.s[arcs.last], lo, hi], 1),
        arcs.chain_pair,
        ring,
        period,
        node,
        arcs.s[kept],
        arcs.pair[kept],
        front_s,
    )


@dataclass
class Candidates:
    """Candidate curve samples, grouped by pair: feet first, then front end nodes on the curve, then hole corners.

    Attributes:
        pair: Pair per candidate (C,).
        pos: Position (C, 3).
        node: Node id, -1 for a foot (C,).
        of_foot: Per front node its foot's candidate (N,).
    """

    pair: Tensor
    pos: Tensor
    node: Tensor
    of_foot: Tensor


def candidates(
    nodes: Nodes,
    fronts: Runs,
    face_pairs: FacePairs,
    foot: Tensor,
    corners: Tensor,
    cell: float,
) -> Candidates:
    """The feet, the fronts' end nodes on their pair's curve, and the hole corners of a pair within NEAR_CORNER
    cells of those.

    Args:
        nodes: The node table.
        fronts: The fronts, grouped by pair.
        face_pairs: The fronts' face pairs.
        foot: Per front node its foot (N, 3).
        corners: Hole corner node ids (H,).
        cell: Cell size.

    Returns:
        The candidates.
    """
    pair, dev = face_pairs.of_front, foot.device
    foot_pair = pair[fronts.run]
    end = fronts.ends.reshape(-1)
    end_pair = pair.repeat_interleave(2)
    on = (end >= 0) & (
        face_pairs.node_key[end.clamp(min=0)] == face_pairs.key[end_pair]
    )
    end, end_pair = end[on], end_pair[on]
    near_pos = torch.cat([foot, nodes.points[end]])
    near_pair = torch.cat([foot_pair, end_pair])
    corner_pos = nodes.points[corners]
    on_pair = corners_of_pairs(nodes.which[corners], face_pairs.faces)  # (P, H)
    close = torch.full(
        (len(face_pairs.faces), len(corners)), torch.inf, dtype=foot.dtype, device=dev
    )
    for a0 in range(0, len(corners), CORNER_CHUNK):
        a1 = a0 + CORNER_CHUNK
        dist = (near_pos[:, None] - corner_pos[a0:a1][None]).norm(dim=-1)
        close[:, a0:a1] = close[:, a0:a1].scatter_reduce(
            0, near_pair[:, None].expand_as(dist), dist, "amin"
        )
    corner_pair, corner = (on_pair & (close < NEAR_CORNER * cell)).nonzero(
        as_tuple=True
    )
    c_pair = torch.cat([foot_pair, end_pair, corner_pair])
    c_pos = torch.cat([foot, nodes.points[end], corner_pos[corner]])
    c_node = torch.cat([torch.full_like(foot_pair, -1), end, corners[corner]])
    block = torch.cat([foot_pair * 0, end_pair * 0 + 1, corner_pair * 0 + 2])
    order = lexsort(c_pair, block)
    of_foot = torch.empty_like(order)
    of_foot[order] = torch.arange(len(order), device=dev)
    return Candidates(c_pair[order], c_pos[order], c_node[order], of_foot[: len(foot)])


@dataclass
class Samples:
    """The curve samples, grouped by pair.

    Attributes:
        pos: (M, 3).
        pair: (M,).
        node: The curve node that stands for the sample, -1 for none (M,).
        of_candidate: Per candidate its sample (C,).
    """

    pos: Tensor
    pair: Tensor
    node: Tensor
    of_candidate: Tensor


def merge_samples(cand: Candidates, cell: float, n_pairs: int) -> Samples:
    """One sample per pair and MERGE grid key (its first candidate); a curve node in a key stands for it (the
    last one).

    Args:
        cand: The candidates.
        cell: Cell size.
        n_pairs: Number of pairs.

    Returns:
        The samples.
    """
    key = torch.round(cand.pos / (MERGE * cell)).long()
    uniq, inverse = torch.unique(
        torch.cat([cand.pair[:, None], key], 1), dim=0, return_inverse=True
    )
    n_samples, dev = len(uniq), key.device
    idx = torch.arange(len(inverse), device=dev)
    first = torch.full((n_samples,), len(inverse), device=dev)
    first = first.scatter_reduce(0, inverse, idx, "amin")
    is_node = cand.node >= 0
    last_node = torch.full((n_samples,), -1, device=dev)
    last_node = last_node.scatter_reduce(0, inverse[is_node], idx[is_node], "amax")
    node = torch.where(last_node >= 0, cand.node[last_node.clamp(min=0)], -1)
    return Samples(cand.pos[first], uniq[:, 0], node, inverse)


@dataclass
class Walks:
    """Walks along the sample links from the samples without a predecessor, per pair longest first.

    Attributes:
        start: First sample per walk (W,).
        pair: Pair per walk (W,), ascending.
        length: Samples per walk (W,).
        rank: Rank within its pair (W,).
        first: First walk per pair (P,).
        jump: Jump tables of the links (lists.walk_lengths).
        cyclic: Per sample whether its walk returns to it (M,).
        entry_walk: Walk per entry (E,): every sample of every walk, in walk order.
        entry_step: Step of the entry along its walk (E,).
        entry_node: Sample of the entry (E,).
    """

    start: Tensor
    pair: Tensor
    length: Tensor
    rank: Tensor
    first: Tensor
    jump: list[Tensor]
    cyclic: Tensor
    entry_walk: Tensor
    entry_step: Tensor
    entry_node: Tensor


def longest_walks(fwd: Tensor, pair: Tensor, first: Tensor, n_pairs: int) -> Walks:
    """Walks from the samples with no predecessor (at most MAX_STARTS per pair, in sample order; the pair's first
    sample when none has none).

    Args:
        fwd: Next sample per sample (M,), -1 for none.
        pair: Pair per sample (M,).
        first: First sample per pair (P,).
        n_pairs: Number of pairs.

    Returns:
        The walks.
    """
    dev = fwd.device
    jump, length, cyclic = walk_lengths(fwd)
    no_back = torch.ones(len(fwd), dtype=torch.bool, device=dev)
    no_back[fwd[fwd >= 0]] = False
    before = torch.cumsum(no_back.long(), 0) - no_back.long()
    before = before - before[first[pair]]
    is_start = no_back & (before < MAX_STARTS)
    none = torch.bincount(pair[is_start], minlength=n_pairs) == 0
    is_start[first[none]] = True
    start = is_start.nonzero()[:, 0]
    walk_pair, walk_len = pair[start], length[start]
    order = lexsort(walk_pair, -walk_len)
    start, walk_pair, walk_len = start[order], walk_pair[order], walk_len[order]
    walk_first, _ = starts(walk_pair, n_pairs)
    rank = torch.arange(len(start), device=dev) - walk_first[walk_pair]
    entry_walk, entry_step = expand(walk_len)
    entry_node = jump_to(jump, start[entry_walk], entry_step)
    return Walks(
        start,
        walk_pair,
        walk_len,
        rank,
        walk_first,
        jump,
        cyclic,
        entry_walk,
        entry_step,
        entry_node,
    )


def accept_walks(
    walks: Walks, near_i: Tensor, near_j: Tensor, n_samples: int, n_pairs: int
) -> tuple[Tensor, Tensor]:
    """Longest first: a walk that comes within LINK cells of an accepted chain of its pair is a branch.

    Args:
        walks: The walks.
        near_i: Sample pairs within LINK cells (first of each).
        near_j: (second of each).
        n_samples: Number of samples.
        n_pairs: Number of pairs.

    Returns:
        Per walk its chain number within its pair, -1 for a branch (W,), and chains per pair (P,).
    """
    dev = walks.start.device
    accepted = torch.zeros(n_samples, dtype=torch.bool, device=dev)
    taken = torch.full((len(walks.start),), -1, device=dev)
    n_taken = torch.zeros(n_pairs, dtype=torch.long, device=dev)
    rounds = int(walks.rank.max()) + 1 if len(walks.rank) else 0
    for k in range(rounds):
        near = torch.zeros(n_samples + 1, dtype=torch.bool, device=dev)
        near[near_i[accepted[near_j]]] = True
        blocked = torch.zeros(len(walks.start), dtype=torch.bool, device=dev)
        blocked[walks.entry_walk[near[walks.entry_node]]] = True
        take = (walks.rank == k) & ~blocked
        taken[take] = n_taken[walks.pair[take]]
        n_taken[walks.pair[take]] += 1
        accepted[walks.entry_node[take[walks.entry_walk]]] = True
    return taken, n_taken


@dataclass
class Arcs:
    """The accepted walks (chains), in pair and chain order, and their entries with arc length s.

    Attributes:
        walk: Walk per chain (Ch,).
        chain_pair: Pair per chain (Ch,).
        first: First entry per chain (Ch,).
        last: Last entry per chain (Ch,).
        sample: Sample per entry (Q,).
        chain: Chain per entry (Q,), ascending.
        pos: Position per entry (Q, 3).
        pair: Pair per entry (Q,).
        s: Arc length per entry (Q,): chains of one pair laid end to end with a gap of GAP cells.
    """

    walk: Tensor
    chain_pair: Tensor
    first: Tensor
    last: Tensor
    sample: Tensor
    chain: Tensor
    pos: Tensor
    pair: Tensor
    s: Tensor


def arc_lengths(pos: Tensor, walks: Walks, taken: Tensor, cell: float) -> Arcs:
    """Arc length along each accepted walk, the chains of a pair laid end to end with a gap.

    Args:
        pos: Sample positions (M, 3).
        walks: The walks.
        taken: Chain number per walk, -1 for a branch (W,).
        cell: Cell size.

    Returns:
        The chains.
    """
    dev = pos.device
    walk = (taken >= 0).nonzero()[:, 0]
    walk = walk[lexsort(walks.pair[walk], taken[walk])]
    length = walks.length[walk]
    chain_of_entry = torch.arange(len(walk), device=dev).repeat_interleave(length)
    pick = (taken >= 0)[walks.entry_walk].nonzero()[:, 0]
    chain_rank = torch.full_like(walks.start, -1)
    chain_rank[walk] = torch.arange(len(walk), device=dev)
    pick = pick[lexsort(chain_rank[walks.entry_walk[pick]], walks.entry_step[pick])]
    sample = walks.entry_node[pick]
    table = pad(pos[sample], chain_of_entry, len(walk), 0.0)
    step = (table[:, 1:] - table[:, :-1]).norm(dim=-1)
    # new_zeros, not zeros_like(step[:, :1]): with one sample per chain step has no column
    rel = torch.cat([step.new_zeros(len(step), 1), torch.cumsum(step, 1)], 1)
    first, _ = starts(chain_of_entry, len(walk))
    at = torch.arange(len(chain_of_entry), device=dev) - first[chain_of_entry]
    rel = rel[chain_of_entry, at]
    last = first + length - 1
    chain_len = rel[last] if len(walk) else rel
    offset = torch.zeros(len(walk), dtype=pos.dtype, device=dev)
    number = taken[walk]
    for k in range(1, int(number.max()) + 1 if len(walk) else 0):
        cur = (number == k).nonzero()[:, 0]
        offset[cur] = (offset[cur - 1] + chain_len[cur - 1]) + GAP * cell
    return Arcs(
        walk,
        walks.pair[walk],
        first,
        last,
        sample,
        chain_of_entry,
        pos[sample],
        walks.pair[walk[chain_of_entry]],
        offset[chain_of_entry] + rel,
    )


def sample_s(samples: Samples, arcs: Arcs, n_pairs: int) -> Tensor:
    """Per sample its s: on a chain its own, off every chain (a branch) the s of the nearest chained sample.

    Args:
        samples: The samples.
        arcs: The chains.
        n_pairs: Number of pairs.

    Returns:
        (M,) s.
    """
    s_of = torch.full(
        (len(samples.pos),), torch.nan, dtype=arcs.s.dtype, device=arcs.s.device
    )
    s_of[arcs.sample] = arcs.s
    miss = s_of.isnan().nonzero()[:, 0]
    if len(miss):
        first, count = starts(arcs.pair, n_pairs)
        near = nearest(samples.pos[miss], samples.pair[miss], arcs.pos, first, count)
        s_of[miss] = arcs.s[near]
    return s_of


def rings(
    pos: Tensor, walks: Walks, arcs: Arcs, n_taken: Tensor, n_pairs: int, cell: float
) -> tuple[Tensor, Tensor]:
    """Per pair whether it is a ring (one chain; the longest walk returns to its start or ends within LINK cells
    of it), and its period: the last s, plus the closing segment on a ring.

    Args:
        pos: Sample positions (M, 3).
        walks: The walks.
        arcs: The chains.
        n_taken: Chains per pair (P,).
        n_pairs: Number of pairs.
        cell: Cell size.

    Returns:
        (P,) bool and (P,) periods.
    """
    longest = walks.first[torch.arange(n_pairs, device=pos.device)]
    start = walks.start[longest]
    end = jump_to(walks.jump, start, walks.length[longest] - 1)
    gap = (pos[end] - pos[start]).norm(dim=-1)
    ring = (
        (n_taken == 1)
        & (walks.length[longest] > 2)
        & (walks.cyclic[start] | (gap < LINK * cell))
    )
    first, count = starts(arcs.pair, n_pairs)
    end_entry = first + count - 1
    closing = (arcs.pos[end_entry] - arcs.pos[first]).norm(dim=-1)
    period = torch.where(ring, arcs.s[end_entry] + closing, arcs.s[end_entry] + 0)
    return ring, period


def clip_spans(
    samples: Samples, arcs: Arcs, front_s: Tensor, front_pair: Tensor, ring: Tensor
) -> tuple[Tensor, Tensor]:
    """Per chain its clipped span: a bound sample (a curve node) on a chain cuts it on the side away from the
    median s of its feet. Rings are not clipped.

    Args:
        samples: The samples.
        arcs: The chains.
        front_s: Per front node the s of its foot (N,).
        front_pair: Per front node its pair (N,).
        ring: Per pair (P,).

    Returns:
        Per chain the span's low and high s (Ch,).
    """
    s_first, s_last = arcs.s[arcs.first], arcs.s[arcs.last]
    n_chains = len(arcs.walk)
    in_chain = (
        (front_s[:, None] >= s_first[None])
        & (front_s[:, None] <= s_last[None])
        & (front_pair[:, None] == arcs.chain_pair[None])
    )
    in_some = in_chain.any(1)  # a foot in no chain's span counts for none
    foot_chain = in_chain.long().argmax(1)[in_some]
    med = median(front_s[in_some], foot_chain, n_chains)
    has_feet = torch.bincount(foot_chain, minlength=n_chains) > 0
    chain = arcs.chain
    bound = (samples.node[arcs.sample] >= 0) & has_feet[chain] & ~ring[arcs.pair]
    low_side = bound & (med[chain] >= arcs.s)
    high_side = bound & ~low_side
    lo = s_first.scatter_reduce(0, chain[low_side], arcs.s[low_side], "amax")
    hi = s_last.scatter_reduce(0, chain[high_side], arcs.s[high_side], "amin")
    return lo, hi


def chain_nodes(
    nodes: Nodes,
    samples: Samples,
    arcs: Arcs,
    kept: Tensor,
    ring: Tensor,
    pairs: Tensor,
    segs: list[Tensor],
) -> Tensor:
    """The kept entries as curve nodes (a curve node stays itself, others are new nodes), and the segments
    between consecutive ones of a chain (and the closing one of a ring).

    Args:
        nodes: The node table; new curve nodes are added.
        samples: The samples.
        arcs: The chains.
        kept: Per entry whether it lies in its chain's span (Q,).
        ring: Per pair (P,).
        pairs: Faces per pair (P, 2).
        segs: Collects new segments (S, 2).

    Returns:
        Node id per kept entry.
    """
    node = samples.node[arcs.sample[kept]]
    pair, chain = arcs.pair[kept], arcs.chain[kept]
    new = node < 0
    no_third = torch.full_like(pair[new][:, None], -1)
    ids = nodes.add(
        arcs.pos[kept][new],
        torch.cat([pairs[pair[new]], no_third], 1),
        CURVE,
    )
    node = node.clone()
    node[new] = ids
    link = torch.nonzero(chain[1:] == chain[:-1])[:, 0]
    seg = torch.stack([node[link], node[link + 1]], 1)
    first, count = starts(pair, len(pairs))
    closed = (ring & (count > 0)).nonzero()[:, 0]
    closing = torch.stack(
        [node[first[closed] + count[closed] - 1], node[first[closed]]], 1
    )
    segs.append(torch.cat([seg, closing]))
    return node


def links(
    pos: Tensor, tan: Tensor, pair: Tensor, first: Tensor, count: Tensor, cell: float
) -> tuple[Tensor, Tensor, Tensor]:
    """Per sample the nearest sample of its pair ahead along its tangent (> AHEAD cells), if within LINK cells; and
    every pair of samples of one pair within LINK cells. Distances in row chunks over the pair's columns.

    Args:
        pos: Samples (m, 3), grouped by pair.
        tan: Unit tangents (m, 3).
        pair: Pair per sample (m,).
        first: First sample per pair.
        count: Samples per pair.
        cell: Cell size.

    Returns:
        fwd (m,) (-1 for none), and the near pairs (i, j) as two index tensors.
    """
    n_samples, rows = len(pos), ROW_CHUNK
    fwd = torch.full((n_samples,), -1, device=pos.device)
    near_i, near_j = [], []
    for a0, a1, c0, c1 in chunk_columns(n_samples, rows, pair, first, count):
        offset = pos[c0:c1][None] - pos[a0:a1][:, None]  # (i, j): j - i
        same = pair[a0:a1][:, None] == pair[c0:c1][None]
        ahead = (offset * tan[a0:a1][:, None]).sum(-1)
        dist = offset.norm(dim=-1)
        score = torch.where((ahead > AHEAD * cell) & same, dist, torch.inf)
        best, arg = score.min(1)
        fwd[a0:a1] = torch.where(best <= LINK * cell, arg + c0, -1)
        near_a, near_b = ((dist < LINK * cell) & same).nonzero(as_tuple=True)
        near_i.append(near_a + a0)
        near_j.append(near_b + c0)
    return fwd, torch.cat(near_i), torch.cat(near_j)


@dataclass
class RowFronts:
    """The fronts that get rows (a closed front only when it covers its whole ring), padded per front.

    Attributes:
        front: Index into the fronts (F',).
        pair: Pair rank (F',).
        face: Face (F',).
        node: Nodes (F', L), trimmed of the tails, -1 padded.
        n: Nodes per front (F',).
        x0: Node positions (F', L, 3).
        foot: Feet (F', L, 3).
        s: s of the feet (F', L).
        whole: (F',) the front runs around its ring.
        ends: (F', 2) curve node before and after (after the reversal), -1 for none.
        window: (F', 2) s range before the trim.
        tail: Tail nodes per side (F', 2, L), outward from the trim, -1 padded.
        tail_d: Their distances to their feet (F', 2, L).
        tail_n: Tail lengths (F', 2).
        dcol: Distance of the first and last kept node to its foot (F', 2), 0 without a trim.
    """

    front: Tensor
    pair: Tensor
    face: Tensor
    node: Tensor
    n: Tensor
    x0: Tensor
    foot: Tensor
    s: Tensor
    whole: Tensor
    ends: Tensor
    window: Tensor
    tail: Tensor
    tail_d: Tensor
    tail_n: Tensor
    dcol: Tensor


def chain_table(chains: Chains, n_pairs: int) -> tuple[Tensor, Tensor, Tensor]:
    """Interpolation tables (ops.interp) of every pair's chain polyline: s and positions; a ring's s modulo the
    period, sorted, with one wrapped entry at each end.

    Args:
        chains: The chains.
        n_pairs: Number of pairs.

    Returns:
        xp (P, L + 2) +inf padded, fp (P, L + 2, 3), entry count per pair (P,).
    """
    s_table = pad(chains.s, chains.pair, n_pairs, torch.inf)
    pos_table = pad(chains.pos, chains.pair, n_pairs, torch.nan)
    _, count = starts(chains.pair, n_pairs)
    n_rows, width = s_table.shape
    valid = torch.arange(width, device=s_table.device)[None] < count[:, None]
    period = chains.period[:, None]
    wrapped = torch.where(valid, torch.remainder(s_table, period), torch.inf)
    order = torch.sort(wrapped, dim=1, stable=True).indices
    wrapped, wfp = (
        wrapped.gather(1, order),
        pos_table.gather(1, order[..., None].expand(-1, -1, 3)),
    )
    rows = torch.arange(n_rows, device=s_table.device)
    last = (count - 1).clamp(min=0)
    ring_xp = torch.cat(
        [
            (wrapped[rows, last] - chains.period)[:, None],
            wrapped,
            torch.full_like(wrapped[:, :1], torch.inf),
        ],
        1,
    )
    ring_xp[rows, count + 1] = wrapped[:, 0] + chains.period
    ring_fp = torch.cat(
        [wfp[rows, last][:, None], wfp, torch.full_like(wfp[:, :1], torch.nan)], 1
    )
    ring_fp[rows, count + 1] = wfp[:, 0]
    plain_xp = torch.cat([s_table, torch.full_like(s_table[:, :2], torch.inf)], 1)
    plain_fp = torch.cat([pos_table, torch.full_like(pos_table[:, :2], torch.nan)], 1)
    ring = chains.ring[:, None]
    return (
        torch.where(ring, ring_xp, plain_xp),
        torch.where(ring[..., None], ring_fp, plain_fp),
        torch.where(chains.ring, count + 2, count),
    )


def front_s(
    fronts: Runs,
    face_pairs: FacePairs,
    foot: Tensor,
    chains: Chains,
    nodes: Nodes,
) -> RowFronts:
    """Per front: ring unwrap and reversal where s decreases (`walk_forward`), monotone s clipped into its chain's
    span with the feet at moved s re-interpolated (`monotone_s`); whole fronts; tails at an end on this pair's
    curve (`tail_cuts`).

    Args:
        fronts: The fronts, grouped by pair.
        face_pairs: The fronts' face pairs.
        foot: Per front node its foot (N, 3).
        chains: The chains.
        nodes: The node table.

    Returns:
        The fronts that get rows.
    """
    pair, n_fronts = face_pairs.of_front, len(fronts.face)
    _, count = starts(fronts.run, n_fronts)
    node = pad(fronts.node, fronts.run, n_fronts, -1)
    width = node.shape[1]
    col = torch.arange(width, device=foot.device)[None].expand(n_fronts, -1)
    valid = col < count[:, None]
    start = nodes.points[node.clamp(min=0)]
    foot_at = pad(foot, fronts.run, n_fronts, torch.nan)
    s_at = pad(chains.front_s, fronts.run, n_fronts, torch.nan)
    ring, period = chains.ring[pair], chains.period[pair]
    s_at, back, flip = walk_forward(s_at, valid, count, col, ring, period)
    node, s_at = node.gather(1, back), s_at.gather(1, back)
    start = start.gather(1, back[..., None].expand(-1, -1, 3))
    foot_at = foot_at.gather(1, back[..., None].expand(-1, -1, 3))
    ends = torch.where(flip[:, None], fronts.ends.flip(1), fronts.ends)
    s_at, foot_at = monotone_s(
        s_at, foot_at, valid, count, pair, chains, len(face_pairs.faces)
    )
    big = torch.where(valid, s_at, -torch.inf).amax(1)
    small = torch.where(valid, s_at, torch.inf).amin(1)
    # a closed front is whole when it covers more than half its ring
    whole = fronts.closed & ring & (big - small > 0.5 * period)
    dist = (start - foot_at).norm(dim=-1)
    mine = (ends >= 0) & (
        face_pairs.node_key[ends.clamp(min=0)] == face_pairs.key[pair][:, None]
    )
    cuts, trim = tail_cuts(dist, valid, count, col, fronts.run, mine & ~whole[:, None])
    keep_from, keep_to = cuts[:, 0], count - cuts[:, 1]
    rows = torch.arange(n_fronts, device=foot.device)
    dcol = torch.where(
        trim[:, None],
        torch.stack(
            [
                dist[rows, keep_from.clamp(max=width - 1)],
                dist[rows, (keep_to - 1).clamp(min=0)],
            ],
            1,
        ),
        0.0,
    )
    window = torch.stack([small, big], 1)
    # tail nodes outward from the trim: side 0 a-1 .. 0, side 1 b .. n-1
    at0 = (keep_from[:, None] - 1 - col).clamp(min=0)
    at1 = (keep_to[:, None] + col).clamp(max=width - 1)
    at = torch.stack([at0, at1], 1)  # (F, 2, L)
    tail_valid = col[:, None, :] < cuts[..., None]
    tail = torch.where(tail_valid, node[:, None].expand(-1, 2, -1).gather(2, at), -1)
    tail_d = torch.where(
        tail_valid, dist[:, None].expand(-1, 2, -1).gather(2, at), torch.nan
    )
    shift = (col + keep_from[:, None]).clamp(max=width - 1)
    keep_n = keep_to - keep_from
    kept = col < keep_n[:, None]
    node = torch.where(kept, node.gather(1, shift), -1)
    start = start.gather(1, shift[..., None].expand(-1, -1, 3))
    foot_at = foot_at.gather(1, shift[..., None].expand(-1, -1, 3))
    s_at = torch.where(kept, s_at.gather(1, shift), torch.nan)
    live = (~fronts.closed | whole).nonzero()[:, 0]
    return RowFronts(
        live,
        pair[live],
        fronts.face[live],
        node[live],
        keep_n[live],
        start[live],
        foot_at[live],
        s_at[live],
        whole[live],
        ends[live],
        window[live],
        tail[live],
        tail_d[live],
        cuts[live],
        dcol[live],
    )


def walk_forward(
    s_at: Tensor,
    valid: Tensor,
    count: Tensor,
    col: Tensor,
    ring: Tensor,
    period: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """s unwrapped across s = 0 on a ring, and the order that walks each front the way s grows.

    Args:
        s_at: s per front node (F, L).
        valid: (F, L).
        count: Nodes per front (F,).
        col: Column index (F, L).
        ring: Per front whether its pair is a ring (F,).
        period: Per front its pair's period (F,).

    Returns:
        The unwrapped s (F, L), the column order (F, L) and per front whether it is reversed (F,).
    """
    step = torch.where(
        valid[:, 1:], torch.round((s_at[:, 1:] - s_at[:, :-1]) / period[:, None]), 0.0
    )
    turns = torch.cat([torch.zeros_like(s_at[:, :1]), torch.cumsum(step, 1)], 1)
    s_at = torch.where(ring[:, None], s_at - turns * period[:, None], s_at)
    diff = torch.where(valid[:, 1:], s_at[:, 1:] - s_at[:, :-1], 0.0)
    flip = (count > 1) & (diff.sum(1) < 0)
    return s_at, torch.where(flip[:, None] & valid, count[:, None] - 1 - col, col), flip


def monotone_s(
    s_at: Tensor,
    foot: Tensor,
    valid: Tensor,
    count: Tensor,
    pair: Tensor,
    chains: Chains,
    n_pairs: int,
) -> tuple[Tensor, Tensor]:
    """Monotone s (the mean of the running max and the backward running min) clipped into the span of its chain;
    the feet whose s moved are re-interpolated on the chain.

    Args:
        s_at: s per front node (F, L).
        foot: Feet (F, L, 3).
        valid: (F, L).
        count: Nodes per front (F,).
        pair: Pair per front (F,).
        chains: The chains.
        n_pairs: Number of pairs.

    Returns:
        The new s and feet.
    """
    ring, period = chains.ring[pair], chains.period[pair]
    high = torch.where(valid, s_at, -torch.inf).cummax(1).values
    low = torch.where(valid, s_at, torch.inf).flip(1).cummin(1).values.flip(1)
    mono = 0.5 * (high + low)
    span = pad(chains.span, chains.chain_pair, n_pairs, torch.nan)[
        pair
    ]  # (F, chains, 4)
    inside = (mono[..., None] >= span[:, None, :, 0]) & (
        mono[..., None] <= span[:, None, :, 1]
    )
    chain = inside.long().argmax(-1)
    lo = span[:, :, 2].gather(1, chain)
    hi = span[:, :, 3].gather(1, chain)
    mono = torch.where(inside.any(-1), torch.minimum(torch.maximum(mono, lo), hi), mono)
    mono = torch.where((count > 1)[:, None] & valid, mono, s_at)
    moved = ((mono - s_at).abs() > SPAN_TOL) & valid
    if bool(moved.any()):
        s_table, pos_table, count = chain_table(chains, n_pairs)
        front, col = moved.nonzero(as_tuple=True)
        query = mono[front, col]
        query = torch.where(ring[front], torch.remainder(query, period[front]), query)
        foot = foot.clone()
        at = pair[front]
        foot[front, col] = interp(query, s_table[at], pos_table[at], count[at])
    return mono, foot


def tail_cuts(
    dist: Tensor,
    valid: Tensor,
    count: Tensor,
    col: Tensor,
    run: Tensor,
    at_curve: Tensor,
) -> tuple[Tensor, Tensor]:
    """Tails: at an end on this pair's curve (not on a whole front, more than 2 nodes), the nodes before the first
    at >= TAIL x the median distance to the feet; dropped where fewer than 2 nodes would stay.

    Args:
        dist: Distance of each front node to its foot (F, L).
        valid: (F, L).
        count: Nodes per front (F,).
        col: Column index (F, L).
        run: Front per front node, flat (N,).
        at_curve: Per front end (F, 2) whether it lies on this pair's curve and the front is not whole.

    Returns:
        Tail lengths per end (F, 2) and per front whether it is trimmed (F,).
    """
    med = median(dist[valid], run, len(count))
    far_enough = (dist >= TAIL * med[:, None]) & valid
    cut0 = far_enough.long().argmax(1)
    back_far = far_enough.gather(1, torch.where(valid, count[:, None] - 1 - col, col))
    cut1 = (back_far & valid).long().argmax(1)
    cuts = torch.stack([cut0, cut1], 1)
    cuts = torch.where(at_curve & (count[:, None] > 2), cuts, 0)
    trim = count - cuts.sum(1) >= 2
    return torch.where(trim[:, None], cuts, 0), trim
