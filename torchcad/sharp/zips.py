"""The zips of the build: triangles between consecutive rows, fans, tips and caps, and their orientation."""

from dataclasses import dataclass, fields, replace

import torch
from torch import Tensor

from torchcad.program import CADProgram
from torchcad.sharp.curves import MERGE, Chains, RowFronts
from torchcad.sharp.extract import OWNS, Extraction
from torchcad.sharp.faces import face_margins
from torchcad.sharp.hole import Runs
from torchcad.sharp.mesh import SURFACE
from torchcad.sharp.ops import (
    angle,
    arcs,
    expand,
    interp,
    lexsort,
    pad,
    signed_area,
    starts,
)
from torchcad.sharp.rows import Ends, on_face
from torchcad.sharp.template import Nodes

# samples per cap side when measuring the largest gap between the two sides
CAP_SAMPLES = 64
# radians: a middle node on the wedge's bounding angle counts as inside
WEDGE_ANGLE_TOL = 1e-6
# x h: interior cap points where the sides are closer than this per row are dropped
CAP_MIN_GAP = 0.5
# in s: a curve sample this close below a whole front's window counts as inside (s round-off)
WINDOW_TOL = 1e-9


def zip_rows(
    a_nodes: Tensor,
    a_s: Tensor,
    a_job: Tensor,
    b_nodes: Tensor,
    b_s: Tensor,
    b_job: Tensor,
    closed: Tensor,
    period: Tensor,
) -> tuple[Tensor, Tensor]:
    """Triangles between two node chains per job, merged by s: the next node of A goes first while its s is at
    most the next of B (an unsorted chain merges as its running maximum). A closed
    job wraps both chains once by its period.

    Args:
        a_nodes: Nodes of side A (N,), grouped by job, in chain order.
        a_s: Their s (N,).
        a_job: Job per node (N,), ascending.
        b_nodes: Nodes of side B (M,).
        b_s: Their s (M,).
        b_job: Job per node (M,), ascending.
        closed: Per job (J,) bool.
        period: Per job (J,).

    Returns:
        Triangles (T, 3) in job order then merge order, and their job (T,).
    """
    jobs = len(closed)
    has_a = torch.bincount(a_job, minlength=jobs) > 0
    has_b = torch.bincount(b_job, minlength=jobs) > 0
    live = has_a & has_b

    def side(nodes: Tensor, s: Tensor, job: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        keep = live[job]
        nodes, s, job = nodes[keep], s[keep], job[keep]
        first, _ = starts(job, jobs)
        wrap = closed[job] & (torch.arange(len(job), device=job.device) == first[job])
        nodes = torch.cat([nodes, nodes[wrap]])
        s = torch.cat([s, s[wrap] + period[job[wrap]]])
        rank = torch.cat(
            [torch.arange(len(job), device=job.device), job[wrap] * 0 + len(job)]
        )
        job = torch.cat([job, job[wrap]])
        order = lexsort(job, rank)
        return nodes[order], s[order], job[order]

    a_nodes, a_s, a_job = side(a_nodes, a_s, a_job)
    b_nodes, b_s, b_job = side(b_nodes, b_s, b_job)
    a_first, _ = starts(a_job, jobs)
    b_first, _ = starts(b_job, jobs)
    # every node but a chain's first is one merge step; its key is the running maximum of the steps' s
    step_a = torch.arange(len(a_nodes), device=a_nodes.device) != a_first[a_job]
    step_b = torch.arange(len(b_nodes), device=b_nodes.device) != b_first[b_job]
    key_a = (
        pad(torch.where(step_a, a_s, -torch.inf), a_job, jobs, -torch.inf)
        .cummax(dim=1)
        .values
    )
    key_b = (
        pad(torch.where(step_b, b_s, -torch.inf), b_job, jobs, -torch.inf)
        .cummax(dim=1)
        .values
    )
    pos_a = torch.arange(len(a_nodes), device=a_nodes.device) - a_first[a_job]
    pos_b = torch.arange(len(b_nodes), device=b_nodes.device) - b_first[b_job]
    job = torch.cat([a_job[step_a], b_job[step_b]])
    key = torch.cat([key_a[a_job, pos_a][step_a], key_b[b_job, pos_b][step_b]])
    is_b = torch.cat([torch.zeros_like(a_job[step_a]), torch.ones_like(b_job[step_b])])
    order = lexsort(job, key, is_b)
    job, is_b = job[order], is_b[order]
    # i, j: A and B steps taken before this one in its job
    first, _ = starts(job, jobs)
    taken_b = torch.cumsum(is_b, 0) - is_b
    b_taken = taken_b - taken_b[first[job]] if len(job) else taken_b
    a_taken = torch.arange(len(job), device=job.device) - first[job] - b_taken
    a_at, b_at = a_first[job] + a_taken, b_first[job] + b_taken
    a_step = torch.stack(
        [a_nodes[a_at], a_nodes[(a_at + 1).clamp(max=len(a_nodes) - 1)], b_nodes[b_at]],
        1,
    )
    b_step = torch.stack(
        [a_nodes[a_at], b_nodes[(b_at + 1).clamp(max=len(b_nodes) - 1)], b_nodes[b_at]],
        1,
    )
    return torch.where(is_b[:, None] == 1, b_step, a_step), job


@dataclass
class Jobs:
    """Zips to run: per job its two chains (flat, job ascending), closed flag, period, orientation group, parity
    and face.

    Attributes:
        a: Side A nodes.
        sa: Their s.
        a_job: Job per node.
        b: Side B nodes.
        sb: Their s.
        b_job: Job per node.
        closed: Per job.
        period: Per job.
        group: Per job orientation group.
        parity: Per job +1 or -1.
        face: Per job face.
    """

    a: Tensor
    sa: Tensor
    a_job: Tensor
    b: Tensor
    sb: Tensor
    b_job: Tensor
    closed: Tensor
    period: Tensor
    group: Tensor
    parity: Tensor
    face: Tensor


def chain_entries(
    nodes: Tensor, s_at: Tensor, valid: Tensor, job0: int
) -> tuple[Tensor, Tensor, Tensor]:
    """Flat (node, s, job) of padded chains, job = job0 + row.

    Args:
        nodes: (J, L) nodes.
        s_at: (J, L) s.
        valid: (J, L) bool.
        job0: Id of the first row's job.

    Returns:
        Nodes, s, jobs.
    """
    row, col = valid.nonzero(as_tuple=True)
    return nodes[row, col], s_at[row, col], row + job0


def front_job_list(
    info: RowFronts,
    period: Tensor,
    front: Tensor,
    closed: Tensor,
    parity: Tensor,
    side_a: tuple[Tensor, Tensor, Tensor],
    side_b: tuple[Tensor, Tensor, Tensor],
) -> Jobs:
    """Jobs of fronts: per job its front, closed flag and parity.

    Args:
        info: The fronts.
        period: Per front its pair's period.
        front: Front per job (J,).
        closed: Per job (J,) bool.
        parity: Per job +1 or -1 (J,).
        side_a: Side A (nodes, s, job).
        side_b: Side B (nodes, s, job).

    Returns:
        The jobs.
    """
    parity = parity.to(info.s.dtype)
    return Jobs(
        *side_a, *side_b, closed, period[front], front, parity, info.face[front]
    )


def row_jobs(info: RowFronts, n_rows: Tensor, table: Tensor, period: Tensor) -> Jobs:
    """Rows j against j + 1 of every front, both with the front's s (every step a tie: A first)."""
    valid = torch.arange(table.shape[2], device=table.device)[None] < info.n[:, None]
    front, row = expand(n_rows - 1)
    side_a = chain_entries(table[front, row], info.s[front], valid[front], 0)
    side_b = chain_entries(table[front, row + 1], info.s[front], valid[front], 0)
    ones = torch.ones_like(front)
    return front_job_list(info, period, front, info.whole[front], ones, side_a, side_b)


def fan_jobs(
    info: RowFronts, n_rows: Tensor, table: Tensor, ends: Ends, period: Tensor
) -> Jobs:
    """Fans: the column at a fan end against the tail and the end node, by distance to the curve."""
    dev, length = table.device, table.shape[2]
    front, side = ends.fan.nonzero(as_tuple=True)
    row = torch.arange(table.shape[1], device=dev)
    col = torch.where(side == 0, 0, (info.n[front] - 1).clamp(min=0))
    a_nodes = table[front[:, None], row[None], col[:, None]]
    rows = n_rows[front].to(info.s.dtype)
    a_s = -info.dcol[front, side][:, None] * (
        1 - row[None].to(info.s.dtype) / rows[:, None]
    )
    a_valid = row[None] < n_rows[front][:, None]
    tail = info.tail[front, side]
    tail_d, tail_n = info.tail_d[front, side], info.tail_n[front, side]
    each = torch.arange(len(front), device=dev)
    b_nodes = torch.cat([tail, torch.full_like(tail[:, :1], -1)], 1)
    b_nodes[each, tail_n] = info.ends[front, side]
    tail_valid = torch.arange(length, device=dev)[None] < tail_n[:, None]
    b_s = torch.cat(
        [
            -torch.where(tail_valid, tail_d, torch.inf).cummin(1).values,
            torch.zeros_like(tail_d[:, :1]),
        ],
        1,
    )
    b_s[each, tail_n] = 0.0
    b_valid = torch.arange(length + 1, device=dev)[None] <= tail_n[:, None]
    side_a = chain_entries(a_nodes, a_s, a_valid, 0)
    side_b = chain_entries(b_nodes, b_s, b_valid, 0)
    closed = torch.zeros_like(front, dtype=torch.bool)
    parity = torch.where(side == 1, -1, 1)
    return front_job_list(info, period, front, closed, parity, side_a, side_b)


def curve_jobs(
    info: RowFronts,
    n_rows: Tensor,
    table: Tensor,
    chains: Chains,
    ends: Ends,
    cell: float,
) -> Jobs:
    """The last row of every front against the curve samples in its window (a whole front: one period)."""
    front = torch.arange(len(info.front), device=table.device)
    valid = torch.arange(table.shape[2], device=table.device)[None] < info.n[:, None]
    side_a = chain_entries(table[front, n_rows - 1], info.s, valid, 0)
    side_b = curve_samples(info, chains, ends, cell)
    period = chains.period[info.pair]
    ones = torch.ones_like(front)
    return front_job_list(info, period, front, info.whole, ones, side_a, side_b)


def tip_patch(info: RowFronts, n_rows: Tensor, table: Tensor, ends: Ends) -> "Patch":
    """Tip triangles (end, row 0, row 1) at every tip end; degenerate where K == 1."""
    front, side = ends.tip.nonzero(as_tuple=True)
    col = torch.where(side == 0, 0, (info.n[front] - 1).clamp(min=0))
    second = torch.where(
        n_rows[front] > 1,
        table[front, (n_rows[front] > 1).long(), col],
        table[front, 0, col],
    )
    tri = torch.stack([info.ends[front, side], table[front, 0, col], second], 1)
    parity = torch.where(side == 1, -1.0, 1.0).to(info.s.dtype)
    return Patch(tri, front, parity, info.face[front])


def front_jobs(
    info: RowFronts,
    n_rows: Tensor,
    table: Tensor,
    chains: Chains,
    ends: Ends,
    cell: float,
) -> tuple[Jobs, "Patch"]:
    """The zips of every front: rows (j, j + 1), the end fans, the last row against the curve samples; and the
    tip triangles.

    Args:
        info: The fronts.
        n_rows: Rows per front.
        table: Row table.
        chains: The chains.
        ends: The front ends.
        cell: Cell size.

    Returns:
        The jobs and the tip triangles.
    """
    period = chains.period[info.pair]
    jobs = [
        row_jobs(info, n_rows, table, period),
        fan_jobs(info, n_rows, table, ends, period),
        curve_jobs(info, n_rows, table, chains, ends, cell),
    ]
    return merge_jobs(jobs), tip_patch(info, n_rows, table, ends)


def curve_samples(
    info: RowFronts, ch: Chains, ends: Ends, cell: float
) -> tuple[Tensor, Tensor, Tensor]:
    """Per front the curve samples its last row zips to: the pair's samples (shifted by -period, 0, +period on a
    ring) in the front's window +- MERGE cells (a whole front: one period from its smallest s), plus a fan's end
    node and a tip's corner (at their copy nearest the front's end s) if missing; sorted by s (stable).

    Args:
        info: The fronts.
        ch: The chains.
        ends: The front ends.
        cell: Cell size.

    Returns:
        Nodes, s and front of the entries, grouped by front.
    """
    dev, n_fronts, n_pairs = info.s.device, len(info.front), len(ch.ring)
    shifts = torch.where(ch.ring[ch.node_pair], 3, 1)
    sample, copy = expand(shifts)
    ring = ch.ring[ch.node_pair[sample]]
    period = ch.period[ch.node_pair[sample]]
    shift = torch.where(
        ring, torch.where(copy == 0, -period, torch.where(copy == 1, 0.0, period)), 0.0
    )
    c_node, c_s, c_pair = (
        ch.node[sample],
        ch.node_s[sample] + shift,
        ch.node_pair[sample],
    )
    c_first, c_count = starts(c_pair, n_pairs)
    # every candidate of the front's pair
    front, entry = expand(c_count[info.pair])
    entry = c_first[info.pair[front]] + entry
    s_at = c_s[entry]
    smin = torch.where(torch.isnan(info.s), torch.inf, info.s).amin(1)
    front_period = ch.period[info.pair]
    tol = MERGE * cell
    in_whole = (s_at >= smin[front] - WINDOW_TOL) & (
        s_at < smin[front] + front_period[front] - WINDOW_TOL
    )
    in_window = (s_at >= info.window[front, 0] - tol) & (
        s_at <= info.window[front, 1] + tol
    )
    keep = torch.where(info.whole[front], in_whole, in_window)
    front, entry = front[keep], entry[keep]
    node, s_at, seq = c_node[entry], c_s[entry], torch.zeros_like(entry)
    # a fan's end and a tip's corner, at their copy nearest the front's s there
    key_base = (
        int(torch.cat([c_node, info.node.reshape(-1), ends.corner.reshape(-1)]).max())
        + 2
    )
    for side in range(2):
        want = torch.where(ends.fan[:, side], info.ends[:, side], ends.corner[:, side])
        want = torch.where(ends.fan[:, side] | ends.tip[:, side], want, -1)
        at_end = info.s[
            torch.arange(n_fronts, device=dev), (info.n - 1).clamp(min=0) * side
        ]
        sample_key = c_pair * key_base + c_node
        order = torch.sort(sample_key, stable=True).indices
        want_key = info.pair * key_base + want
        low = torch.searchsorted(sample_key[order], want_key)
        best = torch.full((n_fronts,), torch.inf, dtype=s_at.dtype, device=dev)
        pick = torch.full((n_fronts,), -1, device=dev)
        for m in range(3):  # at most three copies of a node
            index = (low + m).clamp(max=max(len(order) - 1, 0))
            hit = (
                (want >= 0)
                & (low + m < len(order))
                & (sample_key[order][index] == want_key)
            )
            dist = (c_s[order][index] - at_end).abs()
            better = hit & (dist < best)
            best, pick = (
                torch.where(better, dist, best),
                torch.where(better, order[index], pick),
            )
        present = torch.isin(
            torch.arange(n_fronts, device=dev) * key_base + want,
            front * key_base + node,
        )
        add = (pick >= 0) & ~present
        added = add.nonzero()[:, 0]
        front = torch.cat([front, added])
        node = torch.cat([node, want[added]])
        s_at = torch.cat([s_at, c_s[pick[added]]])
        seq = torch.cat([seq, torch.full_like(added, 1 + side)])
    order = lexsort(front, s_at, seq)
    return node[order], s_at[order], front[order]


def cap_jobs(
    prog: CADProgram,
    ext: Extraction,
    nodes: Nodes,
    caps: Runs,
    ends: Ends,
    spacing: Tensor,
    group0: int,
) -> Jobs:
    """Caps: per cap run whose two ends have tip chains, a patch between side A and side B (see `cap_sides`),
    with interior rows at equal normalized arc length on the face (`cap_rows`), dropped where the face does not
    own them. NEWTON + 1 field calls (+ 1 where siblings tie).

    Args:
        prog: The program.
        ext: The extraction.
        nodes: The node table; row points are added.
        caps: The cap runs.
        ends: The front ends (the tip chains).
        spacing: Row spacing per slot (S,).
        group0: Orientation group of the first cap.

    Returns:
        The cap zips.
    """
    dev = nodes.points.device
    shut, side_a, side_b, inside = cap_sides(nodes, caps, ends)
    shut_t = torch.tensor(shut, dtype=torch.long, device=dev)
    face_of_cap = caps.face[shut_t]
    spacing = spacing[ext.slots.slot[face_of_cap]]  # per cap its slot's h
    cap_a, cap_b = CapSide.of(nodes.points, side_a), CapSide.of(nodes.points, side_b)
    rows = cap_rows(
        cap_a, cap_b, torch.tensor(inside, dtype=torch.bool, device=dev), spacing
    )
    face = face_of_cap[rows.cap]
    no_face = torch.full_like(face, -1)
    ids = nodes.add(
        rows.point,
        torch.stack([face, no_face, no_face], 1),
        SURFACE,
    )
    drop = torch.zeros(len(ids), dtype=torch.bool, device=dev)
    if len(ids):
        nodes.points[ids] = on_face(prog, ext, rows.point, face)
        drop = face_margins(prog, ext.slots, nodes.points[ids], face) > -OWNS
    first_end = [int(caps.ends[i, 0]) for i in shut]
    last_end = [int(caps.ends[i, 1]) for i in shut]
    return cap_zips(
        cap_a,
        cap_b,
        side_a,
        side_b,
        rows,
        ids,
        drop,
        first_end,
        last_end,
        face_of_cap,
        group0,
    )


def cap_sides(
    nodes: Nodes, caps: Runs, ends: Ends
) -> tuple[list[int], list[list[int]], list[list[int]], list[bool]]:
    """The two sides of every closed cap (a cap run whose two ends have tip chains). Inside the wedge of the two
    chains (the run's middle node within their angle at the corner): A = chain 1 reversed + the run's first half,
    B = chain 2 reversed + the run's second half reversed. Around it: A = chain 1 + chain 2 reversed, B = the run.
    A small host-side index build per cap.

    Args:
        nodes: The node table.
        caps: The cap runs.
        ends: The front ends (the tip chains).

    Returns:
        The closed caps (run ids), sides A and B as node lists, and whether each cap lies inside the wedge.
    """
    points = nodes.points
    first, count = starts(caps.run, len(caps.face))
    runs = [
        caps.node[a : a + n].tolist() for a, n in zip(first.tolist(), count.tolist())
    ]
    chain_of = ends.end_chains
    first_end, last_end = caps.ends[:, 0].tolist(), caps.ends[:, 1].tolist()
    shut = [
        i
        for i, (e1, e2) in enumerate(zip(first_end, last_end))
        if e1 in chain_of and e2 in chain_of
    ]
    chain1 = [chain_of[first_end[i]] for i in shut]
    chain2 = [chain_of[last_end[i]] for i in shut]
    # the run's middle node direction from the corner against the chains' last segments
    pick = torch.tensor(
        [
            [a[-1], a[-2], b[-2], runs[i][len(runs[i]) // 2]]
            for i, a, b in zip(shut, chain1, chain2)
        ],
        dtype=torch.long,
        device=points.device,
    ).reshape(-1, 4)
    corner = points[pick[:, 0]]
    leg1, leg2 = points[pick[:, 1]] - corner, points[pick[:, 2]] - corner
    middle = points[pick[:, 3]] - corner
    within = (
        angle(leg1, middle) + angle(middle, leg2) <= angle(leg1, leg2) + WEDGE_ANGLE_TOL
    )
    inside = within.tolist()
    side_a, side_b = [], []
    for i, one, two, ins in zip(shut, chain1, chain2, inside):
        mid = len(runs[i]) // 2
        if ins:
            side_a.append(one[::-1] + runs[i][: mid + 1])
            side_b.append(two[::-1] + runs[i][mid:][::-1])
        else:
            side_a.append(one + two[::-1][1:])
            side_b.append(runs[i])
    return shut, side_a, side_b, inside


@dataclass
class CapSide:
    """One side of every cap as a padded polyline.

    Attributes:
        pos: Points (Q, L, 3).
        count: Points per cap (Q,).
        length: Arc length (Q, L), +inf padded.
        u: Arc length normalized to [0, 1] (Q, L), +inf padded.
    """

    pos: Tensor
    count: Tensor
    length: Tensor
    u: Tensor

    @staticmethod
    def of(points: Tensor, sides: list[list[int]]) -> "CapSide":
        """The side of every cap from its node lists."""
        width = max([len(x) for x in sides] + [1])
        idx = torch.tensor(
            [x + [-1] * (width - len(x)) for x in sides],
            dtype=torch.long,
            device=points.device,
        ).reshape(len(sides), width)
        valid = idx >= 0
        pos = points[idx.clamp(min=0)]
        length, u = arcs(pos, valid)
        return CapSide(pos, valid.sum(1), length, u)

    def at(self, cap: Tensor, u: Tensor) -> Tensor:
        """The points at normalized arc length u on the given caps' sides (n, 3)."""
        return interp(u, self.u[cap], self.pos[cap], self.count[cap])

    def total(self) -> Tensor:
        """Arc length of every side (Q,)."""
        return self.length.gather(1, (self.count - 1).clamp(min=0)[:, None])[:, 0]


@dataclass
class CapRows:
    """The interior row points of every cap.

    Attributes:
        rows: Rows per cap K (Q,).
        row_cap: Cap per interior row (R,), rows j = 1 .. K-1 in cap order.
        point_row: Interior row per point (n,).
        cap: Cap per point (n,).
        u: Normalized arc length per point (n,).
        point: Position per point (n, 3), between the sides.
    """

    rows: Tensor
    row_cap: Tensor
    point_row: Tensor
    cap: Tensor
    u: Tensor
    point: Tensor


def cap_rows(
    side_a: CapSide, side_b: CapSide, inside: Tensor, spacing: Tensor
) -> CapRows:
    """K = 1 inside the wedge, else ceil(max gap between the sides / h); interior row j at t = j / K has
    round(length / h) points at equal normalized arc length u (at least 2), a point dropped where the two sides
    there are closer than CAP_MIN_GAP x h per row.

    Args:
        side_a: Side A.
        side_b: Side B.
        inside: Per cap whether it lies inside the wedge (Q,).
        spacing: Row spacing h per cap (Q,).

    Returns:
        The interior rows.
    """
    n_caps, dev, dtype = len(inside), inside.device, side_a.pos.dtype
    cap = torch.arange(n_caps, device=dev)
    sample_u = torch.arange(CAP_SAMPLES, device=dev).to(dtype) * (
        1.0 / (CAP_SAMPLES - 1)
    )
    sample_u[-1] = 1.0
    every = cap.repeat_interleave(CAP_SAMPLES)
    gap = (
        side_a.at(every, sample_u.repeat(n_caps))
        - side_b.at(every, sample_u.repeat(n_caps))
    ).norm(dim=1)
    gap = gap.reshape(n_caps, CAP_SAMPLES).amax(1)
    n_rows = torch.where(inside, 1, torch.ceil(gap / spacing).clamp(min=1)).long()
    row_cap, row_index = expand(n_rows - 1)
    row_t = (row_index + 1).to(dtype) / n_rows[row_cap].to(dtype)
    length = (1 - row_t) * side_a.total()[row_cap] + row_t * side_b.total()[row_cap]
    per_row = torch.round(length / spacing[row_cap]).clamp(min=2).long()
    point_row, point_index = expand(per_row - 1)
    u_point = (point_index + 1).to(dtype) * (1.0 / per_row[point_row].to(dtype))
    point_cap = row_cap[point_row]
    point_a, point_b = side_a.at(point_cap, u_point), side_b.at(point_cap, u_point)
    keep = (point_a - point_b).norm(dim=1) / n_rows[point_cap].to(
        dtype
    ) >= CAP_MIN_GAP * spacing[point_cap]
    point_row, u_point, point_a, point_b = (
        point_row[keep],
        u_point[keep],
        point_a[keep],
        point_b[keep],
    )
    t_point = row_t[point_row][:, None]
    point = (1 - t_point) * point_a + t_point * point_b
    return CapRows(n_rows, row_cap, point_row, row_cap[point_row], u_point, point)


def cap_zips(
    cap_a: CapSide,
    cap_b: CapSide,
    side_a: list[list[int]],
    side_b: list[list[int]],
    rows: CapRows,
    ids: Tensor,
    drop: Tensor,
    first_end: list[int],
    last_end: list[int],
    face_of_cap: Tensor,
    group0: int,
) -> Jobs:
    """Per cap its rows A, the interior rows (first end, kept points, last end) by u, B; consecutive rows zipped.
    A host-side build per cap row.

    Args:
        cap_a: Side A.
        cap_b: Side B.
        side_a: Side A node lists.
        side_b: Side B node lists.
        rows: The interior rows.
        ids: Node id per interior point.
        drop: Per interior point whether the face does not own it.
        first_end: Per cap its run's first end node.
        last_end: Per cap its run's last end node.
        face_of_cap: Face per cap (Q,).
        group0: Orientation group of the first cap.

    Returns:
        The cap zips.
    """
    dev, dtype, n_caps = ids.device, cap_a.u.dtype, len(side_a)
    interior: dict[int, tuple[list[int], list[float]]] = {}
    per_point = zip(
        rows.point_row.tolist(), rows.u.tolist(), ids.tolist(), drop.tolist()
    )
    for row, u, node, dropped in per_point:
        entry = interior.setdefault(row, ([], []))
        if not dropped:
            entry[0].append(node)
            entry[1].append(u)
    a_u, b_u, a_n, b_n = (
        cap_a.u.tolist(),
        cap_b.u.tolist(),
        cap_a.count.tolist(),
        cap_b.count.tolist(),
    )
    chains = [[(side_a[k], a_u[k][: a_n[k]])] for k in range(n_caps)]
    row_cap = rows.row_cap.tolist()
    for row in sorted(interior):
        k = row_cap[row]
        nodes, u = interior[row]
        chains[k].append(([first_end[k], *nodes, last_end[k]], [0.0, *u, 1.0]))
    for k in range(n_caps):
        chains[k].append((side_b[k], b_u[k][: b_n[k]]))
    a_nodes: list[int] = []
    a_s: list[float] = []
    a_job: list[int] = []
    b_nodes: list[int] = []
    b_s: list[float] = []
    b_job: list[int] = []
    job_cap: list[int] = []
    for k in range(n_caps):
        for r in range(len(chains[k]) - 1):
            job = len(job_cap)
            (one, one_s), (two, two_s) = chains[k][r], chains[k][r + 1]
            a_nodes += one
            a_s += one_s
            a_job += [job] * len(one)
            b_nodes += two
            b_s += two_s
            b_job += [job] * len(two)
            job_cap.append(k)
    n_jobs = len(job_cap)

    def long(x: list) -> Tensor:
        return torch.tensor(x, dtype=torch.long, device=dev)

    def real(x: list) -> Tensor:
        return torch.tensor(x, dtype=dtype, device=dev)

    cap = long(job_cap)
    return Jobs(
        long(a_nodes),
        real(a_s),
        long(a_job),
        long(b_nodes),
        real(b_s),
        long(b_job),
        torch.zeros(n_jobs, dtype=torch.bool, device=dev),
        torch.ones(n_jobs, dtype=dtype, device=dev),
        group0 + cap,
        torch.ones(n_jobs, dtype=dtype, device=dev),
        face_of_cap[cap],
    )


def merge_jobs(jobs: list[Jobs]) -> Jobs:
    """Several job lists as one (job ids renumbered).

    Args:
        jobs: The lists.

    Returns:
        One list.
    """
    shifted, base = [], 0
    for one in jobs:
        shifted.append(replace(one, a_job=one.a_job + base, b_job=one.b_job + base))
        base += len(one.closed)
    return Jobs(
        *(torch.cat([getattr(one, f.name) for one in shifted]) for f in fields(Jobs))
    )


@dataclass
class Patch:
    """New triangles with their orientation group, parity and face.

    Attributes:
        tri: Triangles (T, 3).
        group: Orientation group (T,).
        parity: +1 or -1 (T,).
        face: Face (T,).
    """

    tri: Tensor
    group: Tensor
    parity: Tensor
    face: Tensor

    def take(self, rows: Tensor) -> "Patch":
        """The given triangles."""
        return Patch(*(getattr(self, f.name)[rows] for f in fields(Patch)))

    @staticmethod
    def cat(patches: list["Patch"]) -> "Patch":
        """Several patches as one, in order."""
        return Patch(
            *(torch.cat([getattr(p, f.name) for p in patches]) for f in fields(Patch))
        )


def zip_jobs(jobs: Jobs) -> Patch:
    """The triangles of every job (see `zip_rows`).

    Args:
        jobs: The jobs.

    Returns:
        The triangles in job order, then merge order.
    """
    tri, job = zip_rows(
        jobs.a,
        jobs.sa,
        jobs.a_job,
        jobs.b,
        jobs.sb,
        jobs.b_job,
        jobs.closed,
        jobs.period,
    )
    return Patch(tri, jobs.group[job], jobs.parity[job], jobs.face[job])


def orient(
    field_grad: Tensor, points: Tensor, tri: Tensor, group: Tensor, parity: Tensor
) -> Tensor:
    """One vote per group: the sum of parity x (triangle normal . face normal at the centroid); a triangle turns
    where vote x parity < 0.

    Args:
        field_grad: Outward face gradient at each triangle's centroid (T, 3).
        points: Nodes (N, 3).
        tri: Triangles (T, 3).
        group: Group per triangle (T,).
        parity: +1 or -1 per triangle (T,).

    Returns:
        The triangles, oriented.
    """
    weight = signed_area(points, tri, field_grad)
    vote = torch.zeros(
        int(group.max()) + 1 if len(group) else 0,
        dtype=weight.dtype,
        device=weight.device,
    )
    vote = vote.index_add_(0, group, weight * parity)
    bad = vote[group] * parity < 0
    return torch.where(bad[:, None], tri[:, [0, 2, 1]], tri)
