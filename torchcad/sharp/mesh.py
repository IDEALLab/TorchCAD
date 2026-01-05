"""The mesh record of the sharp mesher and its checks."""

from dataclasses import dataclass

import torch
from torch import Tensor

from torchcad.sharp.ops import Normals, degenerate, edge_keys, signed_area

SURFACE, CURVE, CORNER = 0, 1, 2  # node kinds


@dataclass
class Mesh:
    """A conforming triangle mesh with face labels and curve segments.

    Attributes:
        points: Node positions (V, 3), float64.
        tri: Triangles (T, 3), node indices.
        tri_face: Face index per triangle (T,), -1 for none.
        seg: Curve segments (S, 2), node indices. No curve id: stages create and remap segments.
        node_kind: Per node (V,): 0 surface, 1 curve, 2 corner.
        node_which: Faces per node (V, 3), -1 padded: a curve node's two faces, a corner's three.
        node_slot: Slot per node (V,): the meshes of several slots (body x design) are one disjoint mesh.
        ref: Cached reference normals of tri (ops.cached_normals), or None before the improve stages.
    """

    points: Tensor
    tri: Tensor
    tri_face: Tensor
    seg: Tensor
    node_kind: Tensor
    node_which: Tensor
    node_slot: Tensor
    ref: Normals | None = None


def folded(mesh: Mesh, ref: Tensor) -> Tensor:
    """Labeled triangles whose normal points against their reference normal.

    Args:
        mesh: The mesh.
        ref: Reference normal per triangle (T, 3), out of the body.

    Returns:
        Bool mask (T,).
    """
    return (signed_area(mesh.points, mesh.tri, ref) < 0) & (mesh.tri_face >= 0)


def check(mesh: Mesh) -> dict[str, int]:
    """Topology counts that a finished mesh should have at zero (see `check_topology`).

    Args:
        mesh: The mesh.

    Returns:
        The counts.
    """
    return check_topology(len(mesh.points), mesh.tri, mesh.seg)


def check_topology(n_nodes: int, tri: Tensor, seg: Tensor) -> dict[str, int]:
    """Topology counts that a finished mesh should have at zero.

    Args:
        n_nodes: Number of nodes.
        tri: Triangles (T, 3).
        seg: Curve segments (S, 2).

    Returns:
        open: edges in one triangle. nonmanifold: edges in more than two. winding: directed edges used twice
        (neighbours with opposite orientation). segmiss: curve segments that are no triangle edge. unused: nodes
        in no triangle. degenerate: triangles with a repeated node.
    """
    directed = torch.cat([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    _, directed_count = torch.unique(
        directed[:, 0] * n_nodes + directed[:, 1], return_counts=True
    )
    keys, count = torch.unique(edge_keys(directed, n_nodes), return_counts=True)
    seg = seg[seg[:, 0] != seg[:, 1]]
    seg_keys = edge_keys(seg, n_nodes)
    at = torch.searchsorted(keys, seg_keys).clamp(max=max(len(keys) - 1, 0))
    found = (
        keys[at] == seg_keys
        if len(keys)
        else torch.zeros_like(seg_keys, dtype=torch.bool)
    )
    used = torch.zeros(n_nodes, dtype=torch.bool, device=tri.device)
    used[tri.reshape(-1)] = True
    return {
        "open": int((count == 1).sum()),
        "nonmanifold": int((count > 2).sum()),
        "winding": int((directed_count > 1).sum()),
        "segmiss": int((~found).sum()),
        "unused": int((~used).sum()),
        "degenerate": int(degenerate(tri).sum()),
    }
