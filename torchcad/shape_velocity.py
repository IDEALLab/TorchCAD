"""
Shape velocity of mesh nodes: connect mesher output to the parameters of the field by autograd.

A mesher returns node positions without grad. attach_shape_velocity() gives each node the
velocity of the surfaces around it, so that d(nodes)/d(theta) is the motion of the shape.

Each surface facet k gives one condition n_k . v = V_k, with n_k = grad f / |grad f| and the
normal speed V_k = -(df/dtheta) / |grad f| at a point just inside the facet. A node takes the
least-squares v over its facets. On a smooth surface this is the normal velocity. Where 2 or 3
surfaces meet (edge, corner), the node follows all of them. This is the derivative of the dual
contouring vertex position (Ju et al. 2002) with respect to theta.

Public API:
    attach_shape_velocity() — nodes with value unchanged and grad = shape velocity
    polygon_normals()       — unit normals of polygon facets (Newell's method)
    inward_normals()        — unit facet normals that point into the solid
"""

from collections.abc import Callable

import torch
from torch import Tensor

from torchcad.utils.memory import run_chunked

# Weight of |v|^2 in the least-squares solve, relative to one facet condition. It sets the
# sliding along the surface to zero and keeps nearly parallel normals stable.
MIN_NORM_WEIGHT = 1e-3
# Query points sit this far inside the facet, as a fraction of the mesh spacing. Exact SDFs often
# have a kink on f = 0 itself, where autograd gives a zero gradient.
INSIDE_OFFSET = 1e-2


def polygon_normals(nodes: Tensor, facets: Tensor) -> Tensor:
    """
    Unit normals of polygon facets by Newell's method, oriented by the vertex order.

    Args:
        nodes: [N, 3] positions.
        facets: [F, k] node indices of each facet, in order around it.

    Returns:
        [F, 3] unit normals.
    """
    p = nodes[facets]
    normal = torch.linalg.cross(p, p.roll(-1, dims=1)).sum(dim=1)
    return normal / normal.norm(dim=1, keepdim=True).clamp_min(1e-30)


def inward_normals(vertices: Tensor, faces: Tensor) -> Tensor:
    """
    [F, 3] unit face normals that point into the solid.

    The face orientation is the same for all faces of a mesh. Its sign comes from the signed
    volume (divergence theorem): positive means the normals point out.
    """
    if faces.shape[0] == 0:
        return vertices.new_zeros(0, 3)
    p = vertices[faces]
    area_normal = torch.linalg.cross(p, p.roll(-1, dims=1)).sum(dim=1) / 2
    signed_volume = (p.mean(dim=1) * area_normal).sum() / 3
    unit = polygon_normals(vertices, faces)
    return -unit if signed_volume > 0 else unit


def attach_shape_velocity(
    sdf_fn: Callable[[Tensor], Tensor],
    nodes: list[Tensor],
    facets: list[Tensor],
    inward: list[Tensor],
    spacing: float,
) -> list[Tensor]:
    """
    Nodes whose grad is the shape velocity of the facets around them. Values do not change.

    The field is called once per chunk for all rows together, as sdf_fn([B, N, 3]) -> [B, N],
    where row b uses its own points. If the field carries no grad, nodes are returned as is.

    Args:
        sdf_fn: Field. [N, 3] -> [B, N], and [B, N, 3] -> [B, N] if it carries grad.
        nodes: B tensors [N_b, 3], without grad.
        facets: B tensors [F_b, k], node indices of the surface facets.
        inward: B tensors [F_b, 3], unit facet normals that point into the solid.
        spacing: Mesh spacing, sets the inside offset of the query points.

    Returns:
        B tensors [N_b, 3].
    """
    if not torch.is_grad_enabled() or all(f.shape[0] == 0 for f in facets):
        return nodes
    first = next(n for n, f in zip(nodes, facets) if f.shape[0] > 0)
    if not sdf_fn(first[:1]).requires_grad:
        return nodes

    queries = [
        n[f].mean(dim=1) + INSIDE_OFFSET * spacing * d
        for n, f, d in zip(nodes, facets, inward)
    ]
    value, gradient = _paired_value_and_gradient(sdf_fn, queries)

    moved = []
    for b, (n, f) in enumerate(zip(nodes, facets)):
        count = f.shape[0]
        on_surface, local = f.unique(return_inverse=True)
        velocity = _least_squares_velocity(
            on_surface.shape[0], local, value[b, :count], gradient[b, :count]
        )
        moved.append(n.index_put((on_surface,), n[on_surface] + velocity))
    return moved


def _paired_value_and_gradient(
    sdf_fn: Callable[[Tensor], Tensor],
    queries: list[Tensor],
) -> tuple[Tensor, Tensor]:
    """
    f [B, M] with grad to theta and grad_x f [B, M, 3] detached, rows padded to M points.
    """
    batch_size = len(queries)
    longest = max(q.shape[0] for q in queries)
    points = queries[0].new_zeros(batch_size, longest, 3)
    for b, q in enumerate(queries):
        points[b, : q.shape[0]] = q

    def chunk(start: int, stop: int) -> tuple[Tensor, Tensor]:
        x = points[:, start:stop].clone().requires_grad_(True)
        f = sdf_fn(x).to(x.dtype)  # float64 params give a float64 field
        if f.shape != x.shape[:2]:
            raise ValueError(
                f"Field returned shape {tuple(f.shape)} for paired points of shape "
                f"{tuple(x.shape)}, expected {tuple(x.shape[:2])}. A field that carries grad "
                "must map [B, N, 3] -> [B, N], row b at its own points (Shapes do). "
                "For a plain function, use torch ops over dim=-1 and return .reshape(B, -1)."
            )
        (g,) = torch.autograd.grad(f.sum(), x, retain_graph=True)
        return f, g

    # in chunks that fit the free memory, each recomputed in backward: one chunk's graph is alive at a time
    parts = run_chunked(chunk, longest, points.device, checkpoint=True)
    return torch.cat([p[0] for p in parts], dim=1), torch.cat(
        [p[1] for p in parts], dim=1
    )


def _least_squares_velocity(
    n_nodes: int, facets: Tensor, value: Tensor, gradient: Tensor
) -> Tensor:
    """
    [N, 3] velocity per surface node: argmin sum_k (n_k . v - V_k)^2 + w |v|^2 over the facets k of the node.

    V_k = -(f_k - f_k.detach()) / |grad f_k| has value 0 and grad = normal speed, so the result
    has value 0 and grad = velocity.
    """
    norm = gradient.norm(dim=1, keepdim=True).clamp_min(1e-12)
    normal = gradient / norm
    speed = -(value - value.detach()) / norm[:, 0]
    outer = normal[:, :, None] * normal[:, None, :]
    lhs = normal.new_zeros(n_nodes, 3, 3)
    rhs = normal.new_zeros(n_nodes, 3)
    for i in range(facets.shape[1]):
        lhs = lhs.index_add(0, facets[:, i], outer)
        rhs = rhs.index_add(0, facets[:, i], normal * speed[:, None])
    eye = torch.eye(3, dtype=normal.dtype, device=normal.device)
    return torch.linalg.solve(lhs + MIN_NORM_WEIGHT * eye, rhs)
