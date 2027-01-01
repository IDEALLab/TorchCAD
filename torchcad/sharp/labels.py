"""Labels of a finished sharp mesh: triangles grouped by face, segments grouped into ordered curves, corners.

A curve is a maximal chain of segments that meet at nodes with two segments and one face pair. It stops at
corners, at branch and free-end nodes, and where the face pair changes. A chain without a stop is a closed loop.

Faces and curves are stored as CSR: face f is `tri[face_offsets[f]:face_offsets[f + 1]]`, curve k is
`seg[curve_offsets[k]:curve_offsets[k + 1]]`, its segments head to tail. All tensor ops, no loop over elements:
the loops below run a few rounds (union-find hooks, pointer jumps), each round on all elements at once.
"""

from dataclasses import dataclass, replace

import torch
from torch import Tensor

from torchcad.sharp.lists import components, rank_lists
from torchcad.sharp.mesh import CORNER, Mesh


@dataclass
class Labels:
    """Face, curve and corner labels of one mesh.

    Attributes:
        tri: Triangles (T, 3), sorted by face (stable). Unlabeled triangles (face -1) come first.
        tri_face: Face per triangle (T,), sorted.
        face_offsets: CSR into tri (F+1,). face_offsets[0] is the number of unlabeled triangles.
        face_names: Name per face (F,).
        face_parent: Per face (F,): the blend of a blend sub-face, the fillet of a round edge or corner, else -1. The
            parent has no triangles of its own.
        seg: Segments (S, 2), sorted by curve and head to tail along each curve.
        seg_curve: Curve per segment (S,), sorted.
        curve_offsets: CSR into seg (K+1,).
        curve_faces: The two faces of each curve (K, 2), ascending, -1 where unknown.
        curve_closed: Per curve (K,): a loop without a stop.
        corners: Corner node ids (C,).
        node_kind: Per node (V,): 0 surface, 1 curve, 2 corner.
        curve_smooth: Per curve (K,): a tangent seam (build_labels: all False; feature_meshes sets it from the
            extraction's edge points).
    """

    tri: Tensor
    tri_face: Tensor
    face_offsets: Tensor
    face_names: list[str]
    face_parent: Tensor
    seg: Tensor
    seg_curve: Tensor
    curve_offsets: Tensor
    curve_faces: Tensor
    curve_closed: Tensor
    corners: Tensor
    node_kind: Tensor
    curve_smooth: Tensor


def compact(mesh: Mesh) -> tuple[Mesh, Tensor]:
    """Drops the nodes no triangle uses and renumbers the rest in their old order.

    Segments with a dropped node are dropped too. Triangles, their faces and cached normals are kept as they are.

    Args:
        mesh: The mesh.

    Returns:
        The compacted mesh, and per old node its new id (V,), -1 where dropped.
    """
    n_nodes, device = len(mesh.points), mesh.points.device
    used = torch.zeros(n_nodes, dtype=torch.bool, device=device)
    used[mesh.tri.reshape(-1)] = True
    old_to_new = torch.where(used, used.long().cumsum(0) - 1, -1)
    seg = mesh.seg[used[mesh.seg].all(1)]
    out = replace(
        mesh,
        points=mesh.points[used],
        tri=old_to_new[mesh.tri],
        seg=old_to_new[seg],
        node_kind=mesh.node_kind[used],
        node_which=mesh.node_which[used],
        node_slot=mesh.node_slot[used],
    )
    return out, old_to_new


def segment_faces(seg: Tensor, which: Tensor) -> Tensor:
    """The face pair of each segment: the faces its two nodes share.

    Args:
        seg: Segments (S, 2).
        which: Faces per node (V, 3), -1 padded.

    Returns:
        (S, 2) the two lowest shared faces, ascending, -1 where fewer are shared.
    """
    which_a, which_b = which[seg[:, 0]], which[seg[:, 1]]
    shared = (which_a >= 0) & (which_a[:, :, None] == which_b[:, None, :]).any(2)
    big = torch.iinfo(which_a.dtype).max
    pair = torch.where(shared, which_a, big).sort(1).values[:, :2]
    return torch.where(pair == big, -1, pair)


def build_labels(
    mesh: Mesh, face_names: list[str], face_parent: Tensor | None = None
) -> Labels:
    """Sorts triangles by face and segments into ordered curves.

    Call on a compacted mesh (`compact`) so that node ids match the final numbering. Degenerate segments (one node
    twice) are dropped.

    Args:
        mesh: The mesh.
        face_names: Name per face; their number F sets the face CSR.
        face_parent: Per face (F,): the face it is a part of (Labels.face_parent), else -1. None: all -1.

    Returns:
        The labels.
    """
    device = mesh.tri.device
    n_nodes, n_faces = len(mesh.points), len(face_names)
    if face_parent is None:
        face_parent = torch.full((n_faces,), -1, dtype=torch.long, device=device)

    # faces: one stable sort, offsets from counts (unlabeled first)
    face_order = mesh.tri_face.argsort(stable=True)
    tri_face = mesh.tri_face[face_order]
    face_offsets = torch.bincount(tri_face + 1, minlength=n_faces + 1).cumsum(0)

    # stops: corners, nodes not on exactly two segments, nodes where the face pair changes
    seg = mesh.seg[mesh.seg[:, 0] != mesh.seg[:, 1]]
    n_seg = len(seg)
    pair = segment_faces(seg, mesh.node_which)
    key = (
        pair[:, 0] * (n_faces + 1) + pair[:, 1]
    )  # one key per pair (faces -1 .. F - 1)
    ends = seg.reshape(-1)  # incidence 2s + e is end e of segment s
    key2 = key.repeat_interleave(2)
    deg = torch.bincount(ends, minlength=n_nodes)
    low = torch.full((n_nodes,), torch.iinfo(key.dtype).max, device=device)
    low = low.scatter_reduce(0, ends, key2, "amin")
    high = torch.full((n_nodes,), torch.iinfo(key.dtype).min, device=device)
    high = high.scatter_reduce(0, ends, key2, "amax")
    stop = (mesh.node_kind == CORNER) | (deg != 2) | (low != high)

    # partner incidence at an inner node: the other end there (inner nodes have exactly two)
    inc = torch.arange(2 * n_seg, device=device)
    inner = ~stop[ends]
    at = inc[inner][ends[inner].argsort(stable=True)].reshape(-1, 2)
    partner = torch.full((2 * n_seg,), -1, dtype=torch.long, device=device)
    partner[at[:, 0]], partner[at[:, 1]] = at[:, 1], at[:, 0]

    # curves: segments joined at inner nodes
    _, curve = torch.unique(components(n_seg, at // 2), return_inverse=True)
    n_curves = int(curve.max()) + 1 if n_seg else 0
    closed = torch.ones(n_curves, dtype=torch.long, device=device)
    closed = closed.scatter_reduce(0, curve, (~stop[seg].any(1)).long(), "amin").bool()
    first = torch.full((n_curves,), n_seg, dtype=torch.long, device=device)
    first = first.scatter_reduce(0, curve, torch.arange(n_seg, device=device), "amin")

    # half h = 2s + d runs along s forward (d = 0) or backward (d = 1); its head is incidence h ^ 1 and the next
    # half leaves the head node through the partner incidence. Loops are cut before the first segment.
    succ = torch.where(inner[inc ^ 1], partner[inc ^ 1], -1)
    succ = torch.where(
        closed[curve[inc // 2]] & (succ // 2 == first[curve[inc // 2]]), -1, succ
    )
    end, dist = rank_lists(succ)

    # keep one direction per curve: the list that runs its first segment forward
    keep = end == end[2 * first[curve[inc // 2]]]
    half = inc[keep]  # one half per segment, in segment order
    seg_of, direction = half // 2, half % 2
    oriented = torch.where(direction[:, None] == 1, seg[seg_of].flip(1), seg[seg_of])
    position = curve[seg_of] * n_seg + (n_seg - 1 - dist[half])
    order = position.argsort(stable=True)
    seg_curve = curve[seg_of][order]
    curve_offsets = torch.cat(
        [
            torch.zeros(1, dtype=torch.long, device=device),
            torch.bincount(seg_curve, minlength=n_curves).cumsum(0),
        ]
    )
    return Labels(
        tri=mesh.tri[face_order],
        tri_face=tri_face,
        face_offsets=face_offsets,
        face_names=list(face_names),
        face_parent=face_parent.to(device),
        seg=oriented[order],
        seg_curve=seg_curve,
        curve_offsets=curve_offsets,
        curve_faces=pair[first],
        curve_closed=closed,
        corners=(mesh.node_kind == CORNER).nonzero()[:, 0],
        node_kind=mesh.node_kind,
        curve_smooth=torch.zeros(n_curves, dtype=torch.bool, device=device),
    )
