"""Mesh checks shared by the octree mesher tests."""

import torch
from torch import Tensor


def edge_counts(faces: Tensor, n_vertices: int) -> Tensor:
    """Number of faces at each undirected edge."""
    f = faces.long()
    e = torch.cat([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]).sort(dim=1).values
    _, counts = torch.unique(e[:, 0] * (n_vertices + 1) + e[:, 1], return_counts=True)
    return counts


def topology(vertices: Tensor, faces: Tensor) -> dict[str, int]:
    """Boundary edges, non-manifold edges, degenerate faces and the Euler characteristic V - E + F."""
    counts = edge_counts(faces, vertices.shape[0])
    f = faces.long()
    degenerate = (
        ((f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2]))
        .sum()
        .item()
    )
    return {
        "boundary": int((counts == 1).sum()),
        "nonmanifold": int((counts > 2).sum()),
        "degenerate": int(degenerate),
        "euler": int(vertices.shape[0] - counts.numel() + faces.shape[0]),
    }


def is_closed_manifold(vertices: Tensor, faces: Tensor) -> bool:
    """Every edge has exactly two faces and no face is degenerate."""
    t = topology(vertices, faces)
    return t["boundary"] == 0 and t["nonmanifold"] == 0 and t["degenerate"] == 0


def volume(vertices: Tensor, faces: Tensor) -> Tensor:
    """Signed volume by the divergence theorem (differentiable)."""
    p = vertices[faces.long()]
    return torch.linalg.cross(p[:, 0], p[:, 1]).mul(p[:, 2]).sum() / 6


def hausdorff(a: Tensor, b: Tensor, chunk: int = 4096) -> float:
    """Symmetric Hausdorff distance between two point sets (brute force, chunked)."""

    def one_way(x: Tensor, y: Tensor) -> float:
        worst = 0.0
        for i in range(0, x.shape[0], chunk):
            worst = max(
                worst,
                torch.cdist(x[i : i + chunk].double(), y.double())
                .min(dim=1)
                .values.max()
                .item(),
            )
        return worst

    return max(one_way(a, b), one_way(b, a))
