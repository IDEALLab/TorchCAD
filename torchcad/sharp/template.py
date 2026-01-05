"""The template split of the DMC mesh and the node table the build grows."""

from dataclasses import dataclass

import torch
from torch import Tensor

from torchcad.sharp.extract import Extraction
from torchcad.sharp.mesh import CORNER, CURVE, SURFACE

# template children: of (a, b, c, ab, ca) with `a` the vertex alone, of (a, b, c, ab, bc, ca, corner)
TWO_FACE_CHILDREN = ((0, 3, 4), (3, 1, 2), (3, 2, 4))
CORNER_CHILDREN = ((0, 3, 6), (3, 1, 6), (1, 4, 6), (4, 2, 6), (2, 5, 6), (5, 0, 6))
CORNER_FACES = (0, 1, 1, 2, 2, 0)  # child -> which of a, b, c it keeps


def flip_slots(ext: Extraction) -> Tensor:
    """Per triangle edge (tri[k], tri[k + 1]) its flip index, -1 for none.

    Args:
        ext: The extraction.

    Returns:
        (T, 3) flip indices.
    """
    n_vertices = len(ext.vertices)
    keys = ext.flips[:, 0] * n_vertices + ext.flips[:, 1]
    tri = ext.triangles
    out = []
    for k in range(3):
        start, end = tri[:, k], tri[:, (k + 1) % 3]
        key = torch.minimum(start, end) * n_vertices + torch.maximum(start, end)
        at = torch.searchsorted(keys, key).clamp(max=max(len(keys) - 1, 0))
        out.append(torch.where(keys[at] == key, at, -1) if len(keys) else key * 0 - 1)
    return torch.stack(out, 1)


class Nodes:
    """The node table, growing. New nodes take the slot of their first face.

    Args:
        points: Old nodes (N, 3).
        which: Their faces (N, 3).
        kind: Their kinds (N,).
        slot: Their slots (N,).
        face_slot: Slot per global face.
    """

    def __init__(
        self,
        points: Tensor,
        which: Tensor,
        kind: Tensor,
        slot: Tensor,
        face_slot: Tensor,
    ) -> None:
        self.points, self.which, self.kind, self.slot = points, which, kind, slot
        self.face_slot = face_slot

    def add(self, points: Tensor, which: Tensor, kind: int) -> Tensor:
        """Appends nodes and returns their ids.

        Args:
            points: (n, 3).
            which: (n, 3).
            kind: Node kind of all of them.

        Returns:
            (n,) ids.
        """
        ids = torch.arange(len(points), device=points.device) + len(self.points)
        self.points = torch.cat([self.points, points])
        self.which = torch.cat([self.which, which])
        self.kind = torch.cat([self.kind, torch.full_like(ids, kind)])
        self.slot = torch.cat([self.slot, self.face_slot[which[:, 0]]])
        return ids


@dataclass
class Template:
    """Every DMC triangle split at its edge points and corner.

    Attributes:
        tri: Triangles (T', 3).
        face: Face per triangle (T',), -1 for none.
        parent: Parent DMC triangle per triangle (T',).
        seg: Curve segments (S, 2).
        seg_parent: Parent DMC triangle per segment (S,).
    """

    tri: Tensor
    face: Tensor
    parent: Tensor
    seg: Tensor
    seg_parent: Tensor

    def outside(self, hole: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """The triangles, their faces and the segments whose DMC triangle is not in the hole.

        Args:
            hole: Per DMC triangle (T,) bool.

        Returns:
            Triangles, faces, segments.
        """
        keep = ~hole[self.parent]
        return self.tri[keep], self.face[keep], self.seg[~hole[self.seg_parent]]


def template_split(ext: Extraction) -> Template:
    """Every DMC triangle split at its edge points and corner (all triangles, before the hole is cut).

    Args:
        ext: The extraction.

    Returns:
        The split.
    """
    n_vertices, n_flips = len(ext.vertices), len(ext.flips)
    device = ext.owner.device
    tri, owner = ext.triangles, ext.owner
    owner_of = owner[tri]
    labeled = (owner_of >= 0).all(dim=1)
    same = (owner_of[:, 0] == owner_of[:, 1]) & (owner_of[:, 1] == owner_of[:, 2])
    corner = torch.zeros(len(tri), dtype=torch.bool, device=device)
    corner[ext.corners] = True
    two = labeled & ~same & ~corner
    keys = ext.flips[:, 0] * n_vertices + ext.flips[:, 1]

    def point(corner_a: Tensor, corner_b: Tensor) -> Tensor:
        return n_vertices + torch.searchsorted(
            keys,
            torch.minimum(corner_a, corner_b) * n_vertices
            + torch.maximum(corner_a, corner_b),
        )

    one = ~(two | corner)
    two_face = two.nonzero()[:, 0]
    shift = torch.where(
        owner_of[two_face, 0] == owner_of[two_face, 1],
        2,
        torch.where(owner_of[two_face, 0] == owner_of[two_face, 2], 1, 0),
    )
    abc = tri[two_face].gather(1, (torch.arange(3, device=device) + shift[:, None]) % 3)
    corner_a, corner_b, corner_c = abc.T
    nodes2 = torch.stack(
        [
            corner_a,
            corner_b,
            corner_c,
            point(corner_a, corner_b),
            point(corner_c, corner_a),
        ],
        dim=1,
    )
    faces2 = owner[torch.stack([corner_a, corner_b, corner_b], dim=1)]
    corner_tri = ext.corners
    corner_a, corner_b, corner_c = tri[corner_tri].T
    corner_node = n_vertices + n_flips + torch.arange(len(corner_tri), device=device)
    nodes3 = torch.stack(
        [
            corner_a,
            corner_b,
            corner_c,
            point(corner_a, corner_b),
            point(corner_b, corner_c),
            point(corner_c, corner_a),
            corner_node,
        ],
        dim=1,
    )
    triangles = torch.cat(
        [
            tri[one],
            nodes2[:, list(TWO_FACE_CHILDREN)].reshape(-1, 3),
            nodes3[:, list(CORNER_CHILDREN)].reshape(-1, 3),
        ]
    )
    face = torch.cat(
        [
            torch.where(same[one], owner_of[one, 0], -1),
            faces2.reshape(-1),
            owner_of[corner_tri][:, list(CORNER_FACES)].reshape(-1),
        ]
    )
    parent = torch.cat(
        [
            one.nonzero()[:, 0],
            two_face.repeat_interleave(3),
            corner_tri.repeat_interleave(6),
        ]
    )
    segments = torch.cat(
        [nodes2[:, [3, 4]], nodes3[:, [3, 6]], nodes3[:, [4, 6]], nodes3[:, [5, 6]]]
    )
    seg_parent = torch.cat([two_face, corner_tri.repeat(3)])
    return Template(triangles, face, parent, segments, seg_parent)


def initial_nodes(ext: Extraction) -> Nodes:
    """The node table of the template split: DMC vertices (on the surface), edge points, corners.

    Args:
        ext: The extraction.

    Returns:
        The nodes.
    """
    n_vertices, device = len(ext.vertices), ext.owner.device
    edge, corner = ext.edge_points, ext.corner_points
    no_faces = torch.full((n_vertices, 3), -1, dtype=torch.long, device=device)
    kind = [
        torch.full((n_vertices,), SURFACE, device=device),
        torch.full((len(ext.flips),), CURVE, device=device),
        torch.full((len(ext.corners),), CORNER, device=device),
    ]
    slot = [
        ext.slot,
        ext.slots.slot[edge.which[:, 0]],
        ext.slots.slot[corner.which[:, 0]],
    ]
    return Nodes(
        torch.cat([ext.projected, edge.point, corner.point]),
        torch.cat([no_faces, edge.which, corner.which]),
        torch.cat(kind),
        torch.cat(slot),
        ext.slots.slot,
    )
