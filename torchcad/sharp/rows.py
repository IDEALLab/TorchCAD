"""The rows of the build: rows between each front and its curve, tips onto other curves, radial chains."""

from dataclasses import dataclass
from itertools import pairwise

import torch
from torch import Tensor

from torchcad.program import CADProgram
from torchcad.sharp.curves import Chains, RowFronts
from torchcad.sharp.extract import Extraction, solve_slots
from torchcad.sharp.faces import face_rows
from torchcad.sharp.hole import FacePairs, Runs
from torchcad.sharp.mesh import CURVE, SURFACE
from torchcad.sharp.ops import (
    expand,
    median,
    nearest_corner,
    newton_step,
)
from torchcad.sharp.template import Nodes

NEWTON = 3  # Newton steps that put row points onto their face


def on_face(prog: CADProgram, ext: Extraction, points: Tensor, face: Tensor) -> Tensor:
    """NEWTON Newton steps (ops.newton_step) on each point's face. NEWTON field calls.

    Args:
        prog: The program.
        ext: The extraction.
        points: (N, 3).
        face: (N,).

    Returns:
        (N, 3) points.
    """
    for _ in range(NEWTON):
        value, grad = face_rows(prog, ext.slots, points, face)
        points = newton_step(points, value, grad)
    return points


def make_rows(
    prog: CADProgram,
    ext: Extraction,
    nodes: Nodes,
    info: RowFronts,
    spacing: Tensor,
    n_pairs: int,
) -> tuple[Tensor, Tensor]:
    """K per pair = round(median distance of the fronts' nodes to their feet / h); rows 1 .. K-1 of every front at
    j / K of the way, on the face. One batch of NEWTON field calls.

    Args:
        prog: The program.
        ext: The extraction.
        nodes: The node table; the row points are added.
        info: The fronts.
        spacing: Row spacing per pair (P,).
        n_pairs: Number of pairs.

    Returns:
        K per front (F',) and the row table (F', Kmax, L): row 0 the front's nodes, -1 padded.
    """
    n_fronts, width = len(info.front), info.node.shape[1]
    valid = torch.arange(width, device=spacing.device)[None] < info.n[:, None]
    front_of = torch.arange(n_fronts, device=spacing.device)[:, None].expand(-1, width)
    dist = (info.foot - info.x0).norm(dim=-1)[valid]
    med = median(dist, info.pair[front_of[valid]], n_pairs)
    n_rows = torch.round(med / spacing).clamp(min=1).long()[info.pair]
    rows = int(n_rows.max()) if n_fronts else 1
    table = torch.full(
        (n_fronts, rows, width), -1, dtype=torch.long, device=spacing.device
    )
    table[:, 0] = info.node
    # rows 1 .. K-1 of every front node
    front, col = valid.nonzero(as_tuple=True)
    item, row = expand(n_rows[front] - 1)
    front, col, row = front[item], col[item], row + 1
    frac = row.to(info.x0.dtype) / n_rows[front].to(info.x0.dtype)
    start = info.x0[front, col]
    point = start + frac[:, None] * (info.foot[front, col] - start)
    point = on_face(prog, ext, point, info.face[front])
    no_face = torch.full_like(front, -1)
    face = torch.stack([info.face[front], no_face, no_face], 1)
    table[front, row, col] = nodes.add(point, face, SURFACE)
    return n_rows, table


@dataclass
class Ends:
    """What each front end gets: a fan (an end on this pair's curve among its samples) or a tip (an end on another
    curve), the hole corner a tip's chain runs to, and every tip chain by its end node.

    Attributes:
        fan: (F', 2) bool.
        tip: (F', 2) bool.
        corner: (F', 2) nearest hole corner of a tip, -1 for none.
        end_chains: Tip and radial chains: end node -> nodes from the end to the corner (host lists).
    """

    fan: Tensor
    tip: Tensor
    corner: Tensor
    end_chains: dict[int, list[int]]

    @staticmethod
    def empty(device: torch.device) -> "Ends":
        """The ends of no fronts."""
        none = torch.zeros(0, 2, dtype=torch.bool, device=device)
        return Ends(none, none, torch.zeros(0, 2, dtype=torch.long, device=device), {})


def tips(
    prog: CADProgram,
    ext: Extraction,
    nodes: Nodes,
    info: RowFronts,
    n_rows: Tensor,
    table: Tensor,
    chains: Chains,
    caps: Runs,
    corners: Tensor,
    spacing: Tensor,
    face_pairs: FacePairs,
    segs: list[Tensor],
) -> Ends:
    """Row tips at an end on a third face's curve go onto that curve; a cap run's end on a curve between two cap
    faces gets a radial chain of n = round(distance / h) - 1 points to the nearest hole corner. One solve for both
    (extract.SOLVE_STEPS field calls).

    Args:
        prog: The program.
        ext: The extraction.
        nodes: The node table: tips are moved, radial points added.
        info: The fronts.
        n_rows: Rows per front.
        table: Row table (F', Kmax, L).
        chains: The chains.
        caps: The cap runs.
        corners: Hole corner node ids.
        spacing: Row spacing per slot (S,).
        face_pairs: The fronts' face pairs.
        segs: Collects new segments (S, 2).

    Returns:
        The ends.
    """
    count, n_pairs = ext.slots.count, len(face_pairs.faces)
    end_key = torch.where(
        info.ends >= 0, face_pairs.node_key[info.ends.clamp(min=0)], -1
    )
    mine = face_pairs.key[info.pair][:, None]
    in_samples = torch.isin(
        info.ends * n_pairs + info.pair[:, None],
        chains.node * n_pairs + chains.node_pair,
    )
    open_end = (info.ends >= 0) & ~info.whole[:, None]
    fan = open_end & (end_key == mine) & in_samples
    tip = open_end & ~fan & (end_key >= 0)
    col = torch.stack([torch.zeros_like(info.n), (info.n - 1).clamp(min=0)], 1)
    tip_ids, tip_which = tip_points(info, n_rows, table, col, end_key, mine, count)
    radial = radial_starts(
        nodes, caps, info.ends[tip], face_pairs.node_key, corners, spacing, count
    )
    solved = solve_slots(
        prog,
        ext.slots,
        torch.cat([tip_which, radial.which]),
        torch.cat([nodes.points[tip_ids], radial.start]),
    )
    # a point listed twice takes the last solve
    each = torch.arange(len(tip_ids), device=tip_ids.device)
    last = torch.full((len(nodes.points),), -1, device=tip_ids.device)
    last = last.scatter_reduce(0, tip_ids, each, "amax")
    once = last[tip_ids] == each
    nodes.points[tip_ids[once]] = solved[: len(tip_ids)][once]
    nodes.which[tip_ids[once]] = tip_which[once]
    nodes.kind[tip_ids[once]] = CURVE
    radial_ids = nodes.add(
        solved[len(tip_ids) :],
        radial.which,
        CURVE,
    )
    corner = torch.where(tip, tip_corners(nodes, table, col, corners), -1)
    end_chains = tip_chains(
        info, n_rows, table, col, tip, corner, radial, radial_ids, segs
    )
    return Ends(fan, tip, corner, end_chains)


def tip_points(
    info: RowFronts,
    n_rows: Tensor,
    table: Tensor,
    col: Tensor,
    end_key: Tensor,
    mine: Tensor,
    count: int,
) -> tuple[Tensor, Tensor]:
    """The row points 1 .. K-1 at a front end on another pair's curve, and that curve's faces.

    Args:
        info: The fronts.
        n_rows: Rows per front.
        table: Row table (F', Kmax, L).
        col: Column of each front end (F', 2).
        end_key: Pair key of each front end (F', 2), -1 for none.
        mine: The front's own pair key (F', 1).
        count: Number of global faces.

    Returns:
        Node ids (n,) and faces (n, 3).
    """
    fix = (info.ends >= 0) & (end_key >= 0) & (end_key != mine) & (n_rows > 1)[:, None]
    front, side = fix.nonzero(as_tuple=True)
    item, row = expand(n_rows[front] - 1)
    front, side, row = front[item], side[item], row + 1
    key = end_key[front, side]
    which = torch.stack([key // count, key % count, torch.full_like(front, -1)], 1)
    return table[front, row, col[front, side]], which


@dataclass
class Radial:
    """Radial chains from cap run ends to their nearest hole corner.

    Attributes:
        end: End node per chain (R,).
        corner: Corner node per chain (R,).
        count: Inner points per chain (R,).
        start: Start of each inner point, on the chord (n, 3), chain by chain.
        which: Faces of each inner point's curve (n, 3).
    """

    end: Tensor
    corner: Tensor
    count: Tensor
    start: Tensor
    which: Tensor


def radial_starts(
    nodes: Nodes,
    caps: Runs,
    tip_ends: Tensor,
    node_key: Tensor,
    corners: Tensor,
    spacing: Tensor,
    count: int,
) -> Radial:
    """A cap run end on a curve of the cap's face (not a tip end, a corner in its slot; first come per end node)
    gets round(distance / h) - 1 points on the chord to its slot's nearest hole corner.

    Args:
        nodes: The node table.
        caps: The cap runs.
        tip_ends: The front ends that are tips.
        node_key: Pair key per old node.
        corners: Hole corner node ids (H,).
        spacing: Row spacing per slot (S,).
        count: Number of global faces.

    Returns:
        The radial chains.
    """
    dev, points = corners.device, nodes.points
    end = caps.ends.reshape(-1)
    face = caps.face.repeat_interleave(2)
    key = torch.where(end >= 0, node_key[end.clamp(min=0)], -1)
    chosen = (
        (end >= 0)
        & (key >= 0)
        & ~torch.isin(end, tip_ends)
        & ((key // count == face) | (key % count == face))
    )
    has_corner = torch.zeros(len(spacing), dtype=torch.bool, device=dev)
    has_corner[nodes.slot[corners]] = True
    chosen = chosen & has_corner[nodes.slot[end.clamp(min=0)]]
    pos = torch.arange(len(end), device=dev)
    first = torch.full((len(points),), len(end), device=dev)
    first = first.scatter_reduce(0, end[chosen], pos[chosen], "amin")
    chosen = chosen & (first[end.clamp(min=0)] == pos)
    end, key = end[chosen], key[chosen]
    corner = end
    if len(end):  # the nearest corner of the end's slot
        same_slot = nodes.slot[end][:, None] == nodes.slot[corners][None]
        corner = corners[nearest_corner(points[end], points[corners], same_slot)[1]]
    spacing = spacing[nodes.slot[end]]
    inner = torch.round((points[corner] - points[end]).norm(dim=-1) / spacing) - 1
    inner = inner.clamp(min=0).long()
    chain, step = expand(inner)
    start_pos, corner_pos = points[end[chain]], points[corner[chain]]
    frac = (step + 1).to(start_pos.dtype) / (inner[chain] + 1).to(start_pos.dtype)
    start = start_pos + frac[:, None] * (corner_pos - start_pos)
    which = torch.stack(
        [key[chain] // count, key[chain] % count, torch.full_like(chain, -1)], 1
    )
    return Radial(end, corner, inner, start, which)


def tip_corners(nodes: Nodes, table: Tensor, col: Tensor, corners: Tensor) -> Tensor:
    """Per front end the hole corner of its slot nearest to the front's end node, -1 for none.

    Args:
        nodes: The node table.
        table: Row table (F', Kmax, L).
        col: Column of each front end (F', 2).
        corners: Hole corner node ids (H,).

    Returns:
        (F', 2) node ids.
    """
    n_fronts = len(table)
    end_node = table[torch.arange(n_fronts, device=table.device)[:, None], 0, col]
    if not len(corners):
        return torch.full_like(end_node, -1)
    end_flat = end_node.clamp(min=0).reshape(-1)
    same_slot = nodes.slot[end_flat][:, None] == nodes.slot[corners][None]
    best, at = nearest_corner(nodes.points[end_flat], nodes.points[corners], same_slot)
    return torch.where(best < torch.inf, corners[at], -1).reshape(n_fronts, 2)


def tip_chains(
    info: RowFronts,
    n_rows: Tensor,
    table: Tensor,
    col: Tensor,
    tip: Tensor,
    corner: Tensor,
    radial: Radial,
    radial_ids: Tensor,
    segs: list[Tensor],
) -> dict[int, list[int]]:
    """Tip chains (end, the side's row points 1 .. K-1, the corner) and radial chains (end, inner points, corner)
    by their end node, and their segments. A small host-side build, its data copied to the host at once.

    Args:
        info: The fronts.
        n_rows: Rows per front.
        table: Row table (F', Kmax, L).
        col: Column of each front end (F', 2).
        tip: Tip ends (F', 2).
        corner: Corner per tip end (F', 2), -1 for none.
        radial: The radial chains.
        radial_ids: Node ids of their inner points.
        segs: Collects new segments (S, 2).

    Returns:
        End node -> its chain's nodes.
    """
    chains: dict[int, list[int]] = {}
    front, side = tip.nonzero(as_tuple=True)
    per_tip = zip(
        info.ends[front, side].tolist(),
        corner[front, side].tolist(),
        n_rows[front].tolist(),
        table[front, :, col[front, side]].tolist(),
    )
    for end, cnr, rows, row in per_tip:
        chains[end] = [end] + row[1:rows] + ([cnr] if cnr >= 0 else [])
    ids, at = radial_ids.tolist(), 0
    per_radial = zip(radial.end.tolist(), radial.count.tolist(), radial.corner.tolist())
    for end, inner, cnr in per_radial:
        chains[end] = [end] + ids[at : at + inner] + [cnr]
        at += inner
    seg = [link for chain in chains.values() for link in pairwise(chain)]
    if seg:
        segs.append(torch.tensor(seg, dtype=torch.long, device=table.device))
    return chains
