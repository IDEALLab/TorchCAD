"""Vertex placement from Hermite data: mass point (DMC) and QEF solution (DC), batched in torch.

The CUDA kernels (octree/cuda/kernels.cuh, oct_place) do the same per vertex in registers with a Jacobi
eigen-solver in double; this module is the reference they are tested against. It runs the same Jacobi
rotations and the same sums in the same order, batched over the vertices.

Precision: the mass points, the QEF and the fold guards (reference.py) run in float64, as the kernels.
MPS has no float64, so on MPS these steps run on the CPU (precise(): one copy each way), and the mesh is
the same as on the CPU.
"""

import torch
from torch import Tensor

QEF_CUT = 0.02  # drop eigenvalues below QEF_CUT * largest: flat -> rank 1, edge -> rank 2, corner -> rank 3
JACOBI_SWEEPS = 12  # as the CUDA kernel


def precise(t: Tensor) -> Tensor:
    """t as float64 on a device that has float64: its own device, or the CPU for MPS."""
    if t.device.type == "mps":
        t = t.cpu()
    return t.double()


def _mean(points: Tensor, w: Tensor) -> Tensor:
    """[V, 3] mean of the points with w = 1 (float64), summed in edge order as the kernel."""
    total = torch.zeros_like(points[:, 0])
    for e in range(points.shape[1]):
        total = total + points[:, e] * w[:, e, None]
    return total / w.sum(1, keepdim=True).clamp(min=1)


def mass_point(points: Tensor, used: Tensor) -> Tensor:
    """Mean of the used Hermite points of each vertex (float64, see precise()).

    Args:
        points: [V, 12, 3] crossing points (any finite value where unused).
        used: [V, 12] bool.

    Returns:
        [V, 3], dtype and device of points.
    """
    m = _mean(precise(points), precise(used))
    return m.to(device=points.device, dtype=points.dtype)


def jacobi3(a: Tensor) -> tuple[Tensor, Tensor]:
    """Eigen-decomposition of symmetric 3x3 matrices by cyclic Jacobi rotations (the kernel's jacobi3).

    Same rotations in the same order as the kernel: per sweep the pairs (0, 1), (0, 2), (1, 2); a pair with
    |a_pq| < 1e-300 is skipped; a matrix whose off-diagonal sum of squares is < 1e-30 at the start of a sweep
    stays as it is. One host sync per sweep (stops once every matrix has converged).

    Args:
        a: [V, 3, 3] symmetric, float64.

    Returns:
        (eigenvalues [V, 3] (the diagonal, unsorted), eigenvectors [V, 3, 3] in columns).
    """
    a = a.clone()
    v = torch.eye(3, dtype=a.dtype, device=a.device).expand_as(a).clone()
    for _ in range(JACOBI_SWEEPS):
        off = (
            a[:, 0, 1] * a[:, 0, 1] + a[:, 0, 2] * a[:, 0, 2] + a[:, 1, 2] * a[:, 1, 2]
        )
        active = off >= 1e-30
        if not bool(active.any()):
            break
        for p, q in ((0, 1), (0, 2), (1, 2)):
            apq = a[:, p, q]
            rotate = active & (apq.abs() >= 1e-300)
            theta = (a[:, q, q] - a[:, p, p]) / (
                2 * torch.where(rotate, apq, torch.ones_like(apq))
            )
            t = torch.where(theta >= 0, 1.0, -1.0) / (
                theta.abs() + torch.sqrt(theta * theta + 1)
            )
            c = 1 / torch.sqrt(t * t + 1)
            s = t * c
            c = torch.where(rotate, c, torch.ones_like(c))[:, None]
            s = torch.where(rotate, s, torch.zeros_like(s))[:, None]
            akp, akq = a[:, :, p], a[:, :, q]  # a = J^T a J: columns, then rows
            a[:, :, p], a[:, :, q] = c * akp - s * akq, s * akp + c * akq
            apk, aqk = a[:, p, :], a[:, q, :]
            a[:, p, :], a[:, q, :] = c * apk - s * aqk, s * apk + c * aqk
            vkp, vkq = v[:, :, p], v[:, :, q]
            v[:, :, p], v[:, :, q] = c * vkp - s * vkq, s * vkp + c * vkq
    return torch.diagonal(a, dim1=1, dim2=2), v


def qef_point(
    points: Tensor, normals: Tensor, used: Tensor, cut: float = QEF_CUT
) -> Tensor:
    """Dual contouring vertex: minimiser of sum_i (n_i . (x - p_i))^2, centred on the mass point.

    Pseudo-inverse with eigenvalues below cut * max dropped (stays at the mass point along flat
    directions). The point may leave its cell (a sharp corner of a neighbour cell); folds this causes are
    undone by the fold guard (reference.guard). Float64 (see precise()).

    Args:
        points: [V, 12, 3] crossing points (any finite value where unused).
        normals: [V, 12, 3] unit normals.
        used: [V, 12] bool.
        cut: Relative eigenvalue cut.

    Returns:
        [V, 3], dtype and device of points.
    """
    dtype, device = points.dtype, points.device
    points, normals, w = precise(points), precise(normals), precise(used)
    m = _mean(points, w)
    n = normals * w[..., None]  # unused edges add exact zeros
    a = torch.zeros(points.shape[0], 3, 3, dtype=points.dtype, device=points.device)
    rhs = torch.zeros_like(m)
    for e in range(points.shape[1]):
        ne, de = n[:, e], points[:, e] - m
        d = ne[:, 0] * de[:, 0] + ne[:, 1] * de[:, 1] + ne[:, 2] * de[:, 2]
        rhs = rhs + ne * d[:, None]
        a = a + ne[:, :, None] * ne[:, None, :]
    lam, vec = jacobi3(a)
    largest = torch.maximum(torch.maximum(lam[:, 0], lam[:, 1]), lam[:, 2]).clamp(
        min=1e-30
    )
    x = torch.zeros_like(m)
    for j in range(3):
        keep = lam[:, j] > cut * largest
        col = vec[:, :, j]
        proj = col[:, 0] * rhs[:, 0] + col[:, 1] * rhs[:, 1] + col[:, 2] * rhs[:, 2]
        step = (
            col
            * proj[:, None]
            / torch.where(keep, lam[:, j], torch.ones_like(proj))[:, None]
        )
        x = x + torch.where(keep[:, None], step, torch.zeros_like(step))
    return (m + x).to(device=device, dtype=dtype)
