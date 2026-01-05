"""Vertex gradients to the design params from the Hermite planes of each vertex: the Hermite-plane velocity.

Each Hermite edge i of a vertex gives one plane condition n_i . v = V_i, with n_i the unit normal
and V_i = -(df/dtheta)(q_i) / |grad f(q_i)| the normal speed of the surface at the edge. The
vertex velocity is the least-squares v = (A + w I)^-1 sum_i n_i V_i with A = sum_i n_i n_i^T.
This is the derivative of the DC vertex when the planes move without turning (exact at the sharp
edges and corners of CAD parts); on curved parts it drops tangential mesh drift. It is the math of
shape_velocity.attach_shape_velocity (the facet-plane velocity), with the Hermite planes in place of the
facet planes.

Two ways to attach it:
- attach_reference: autograd through any field with grad to its params (the eager reference).
- HermiteVelocity: a custom autograd Function; its backward makes one param-VJP call (CUDA path).
"""

from collections.abc import Callable

import torch
from torch import Tensor

from torchcad.octree.reference import Hermite
from torchcad.shape_velocity import MIN_NORM_WEIGHT


def plane_matrices(normal: Tensor, vertex_edges: Tensor) -> tuple[Tensor, Tensor]:
    """A + w I per vertex, and the normals per (vertex, local edge) (zero where unused).

    Args:
        normal: [E, 3] unit normals.
        vertex_edges: [V, 12] edge indices, -1 if unused.

    Returns:
        ([V, 3, 3] matrices, [V, 12, 3] normals).
    """
    used = (vertex_edges >= 0).to(normal.dtype)[..., None]
    n = normal[vertex_edges.clamp(min=0)] * used
    eye = torch.eye(3, dtype=normal.dtype, device=normal.device)
    return torch.einsum("vki,vkj->vij", n, n) + MIN_NORM_WEIGHT * eye, n


def plane_velocity(normal: Tensor, speed: Tensor, vertex_edges: Tensor) -> Tensor:
    """[V, 3] least-squares velocity of each vertex from the speeds [E] of its edges."""
    a, n = plane_matrices(normal, vertex_edges)
    rhs = (n * speed[vertex_edges.clamp(min=0)][..., None]).sum(1)
    return torch.linalg.solve(a, rhs)


def edge_seeds(grad_vertices: Tensor, herm: Hermite, vertex_edges: Tensor) -> Tensor:
    """Backward of plane_velocity to the edge speeds, divided by -|grad f|: d loss / d f(q_i).

    Args:
        grad_vertices: [V, 3] incoming gradient of the vertices.
        herm: Hermite data (normal, grad_norm).
        vertex_edges: [V, 12].

    Returns:
        [E] seed for the param VJP of the field at the query points.
    """
    a, n = plane_matrices(herm.normal, vertex_edges)
    u = torch.linalg.solve(a, grad_vertices)  # A is symmetric
    per_use = (n * u[:, None]).sum(-1)  # [V, 12]: d loss / d V_i from this vertex
    d_speed = segment_sum(
        vertex_edges.reshape(-1), per_use.reshape(-1), herm.grad_norm.shape[0]
    )
    return -d_speed / herm.grad_norm.clamp(min=1e-12)


def segment_sum(index: Tensor, values: Tensor, size: int) -> Tensor:
    """out[e] = sum of values[index == e] (index -1 ignored), in a fixed order (deterministic on CUDA)."""
    keep = index >= 0
    index, values = index[keep], values[keep]
    order = torch.argsort(index, stable=True)
    lengths = torch.bincount(index, minlength=size)
    return torch.segment_reduce(values[order], "sum", lengths=lengths)


def attach_reference(
    vertices: Tensor,
    herm: Hermite,
    vertex_edges: Tensor,
    value_with_grad: Callable[[Tensor, Tensor], Tensor],
) -> Tensor:
    """Vertices with value unchanged and grad = plane velocity, by autograd through the field.

    Args:
        vertices: [V, 3] without grad.
        herm: Hermite data.
        vertex_edges: [V, 12].
        value_with_grad: (points [E, 3], slot [E]) -> [E] field with grad to its params.

    Returns:
        [V, 3].
    """
    f = value_with_grad(herm.query, herm.slot)
    if not f.requires_grad:
        return vertices
    speed = -(f - f.detach()) / herm.grad_norm.clamp(min=1e-12)
    return vertices + plane_velocity(herm.normal, speed, vertex_edges)


class HermiteVelocity(torch.autograd.Function):
    """vertices = vertices (value), with backward through the plane velocity to the param buffer."""

    @staticmethod
    def forward(
        ctx,
        params: Tensor,
        vertices: Tensor,
        herm: Hermite,
        vertex_edges: Tensor,
        param_vjp: Callable[[Tensor, Tensor, Tensor], Tensor],
    ) -> Tensor:
        """
        Args:
            params: [B, P] param buffer (the autograd input).
            vertices: [V, 3] mesh vertices (no grad).
            herm: Hermite data of the mesh.
            vertex_edges: [V, 12].
            param_vjp: (points [E, 3], slot [E], seed [E]) -> [B, P] = sum_i seed_i d f_slot_i(q_i) / d params.

        Returns:
            [V, 3] equal to vertices.
        """
        ctx.herm, ctx.vertex_edges, ctx.param_vjp = herm, vertex_edges, param_vjp
        return vertices.clone()

    @staticmethod
    def backward(ctx, grad_vertices: Tensor):
        seed = edge_seeds(grad_vertices, ctx.herm, ctx.vertex_edges)
        return (
            ctx.param_vjp(ctx.herm.query, ctx.herm.slot, seed),
            None,
            None,
            None,
            None,
        )
