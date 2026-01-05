"""
Bicubic Bezier Surface SDF — signed distance to a parametric surface patch.

Two input modes:

1. **Curve-based**: two CubicBezier2D curves on workplanes, with r1/r2 bulge
   parameters controlling interior shape (r=0 → ruled, r=1 → smooth).

2. **Control-net**: explicit [B, 4, 4, 3] control net for full control over
   the bicubic patch (e.g. for nose cones, fairings, free-form surfaces).

API:
    bezier_surface(curve1, curve2, r1=..., r2=..., flip=False) -> Shape
    bezier_surface(control_net=net, flip=False) -> Shape
"""

import torch
from torch import Tensor

from ..core import Shape
from ..utils import get_batch_size, validate_tensor
from ..utils.checks import check
from ..utils.iteration import fixed_iterations
from .closest import local_minima_1d, local_minima_2d, pick_closest
from .curves import CubicBezier2D

# =============================================================================
# Bernstein basis helpers
# =============================================================================


def _bernstein3(t: Tensor) -> Tensor:
    """
    Cubic Bernstein basis values.

    Args:
        t: [...] parameter values in [0, 1]

    Returns:
        [..., 4] basis values [B0(t), B1(t), B2(t), B3(t)]
    """
    s = 1.0 - t
    s2 = s * s
    t2 = t * t
    return torch.stack(
        [
            s2 * s,  # (1-t)^3
            3.0 * s2 * t,  # 3(1-t)^2 t
            3.0 * s * t2,  # 3(1-t) t^2
            t2 * t,  # t^3
        ],
        dim=-1,
    )


def _bernstein3_deriv(t: Tensor) -> Tensor:
    """
    Derivatives of cubic Bernstein basis.

    Args:
        t: [...] parameter values

    Returns:
        [..., 4] derivative values [B0'(t), B1'(t), B2'(t), B3'(t)]
    """
    s = 1.0 - t
    return torch.stack(
        [
            -3.0 * s * s,  # -3(1-t)^2
            3.0 * s * (1.0 - 3.0 * t),  # 3(1-t)(1-3t) = 3(1-t) - 9(1-t)t
            3.0 * t * (2.0 - 3.0 * t),  # 6t(1-t) - 3t^2 = 3t(2-3t)
            3.0 * t * t,  # 3t^2
        ],
        dim=-1,
    )


def _bernstein3_second_deriv(t: Tensor) -> Tensor:
    """
    Second derivatives of cubic Bernstein basis.

    Args:
        t: [...] parameter values

    Returns:
        [..., 4] second derivative values [B0''(t), B1''(t), B2''(t), B3''(t)]
    """
    return torch.stack(
        [6.0 * (1.0 - t), 18.0 * t - 12.0, 6.0 - 18.0 * t, 6.0 * t], dim=-1
    )


# =============================================================================
# Surface evaluation
# =============================================================================


def _eval_surface(net: Tensor, u: Tensor, v: Tensor) -> Tensor:
    """
    Evaluate bicubic Bezier surface S(u,v) via two-step bmm contraction.

    Avoids the O(B*N*4*4*3) intermediate of the 5D broadcast approach,
    using bmm to contract over u first, then a pointwise contraction over v.

    Args:
        net: [B, 4, 4, 3] control net
        u: [B, N] parameter along curve direction
        v: [B, N] parameter across curves (0=curve1, 1=curve2)

    Returns:
        [B, N, 3] surface points
    """
    Bu = _bernstein3(u)  # [B, N, 4]
    Bv = _bernstein3(v)  # [B, N, 4]

    B_sz, N_sz = u.shape
    net_flat = net.reshape(B_sz, 4, 12)  # [B, 4, 4*3]

    # Contract over u: tmp[b,n,j*3] = sum_i Bu[b,n,i] * net[b,i,j*3]
    tmp = torch.bmm(Bu, net_flat)  # [B, N, 12]
    tmp = tmp.reshape(B_sz, N_sz, 4, 3)  # [B, N, 4, 3]

    # Contract over v: S[b,n,c] = sum_j Bv[b,n,j] * tmp[b,n,j,c]
    S = (Bv.unsqueeze(-1) * tmp).sum(dim=-2)  # [B, N, 3]

    return S


def _eval_surface_derivs(net: Tensor, u: Tensor, v: Tensor):
    """
    Partial derivatives dS/du and dS/dv of bicubic Bezier surface.

    Uses the same bmm two-step contraction as _eval_surface.

    Args:
        net: [B, 4, 4, 3] control net
        u: [B, N] parameter along curve direction
        v: [B, N] parameter across curves

    Returns:
        dSdu: [B, N, 3] partial derivative w.r.t. u
        dSdv: [B, N, 3] partial derivative w.r.t. v
    """
    Bu = _bernstein3(u)  # [B, N, 4]
    Bv = _bernstein3(v)  # [B, N, 4]
    dBu = _bernstein3_deriv(u)  # [B, N, 4]
    dBv = _bernstein3_deriv(v)  # [B, N, 4]

    B_sz, N_sz = u.shape
    net_flat = net.reshape(B_sz, 4, 12)  # [B, 4, 4*3]

    # dS/du: contract dBu over u, then Bv over v
    tmp_du = torch.bmm(dBu, net_flat).reshape(B_sz, N_sz, 4, 3)
    dSdu = (Bv.unsqueeze(-1) * tmp_du).sum(dim=-2)  # [B, N, 3]

    # dS/dv: contract Bu over u, then dBv over v
    tmp_dv = torch.bmm(Bu, net_flat).reshape(B_sz, N_sz, 4, 3)
    dSdv = (dBv.unsqueeze(-1) * tmp_dv).sum(dim=-2)  # [B, N, 3]

    return dSdu, dSdv


def _eval_surface_second_derivs(
    net: Tensor, u: Tensor, v: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """
    Second partial derivatives of bicubic Bezier surface (same bmm contraction as _eval_surface).

    Args:
        net: [B, 4, 4, 3] control net
        u: [B, N] parameter along curve direction
        v: [B, N] parameter across curves

    Returns:
        Suu, Suv, Svv: [B, N, 3] each
    """
    B_sz, N_sz = u.shape
    net_flat = net.reshape(B_sz, 4, 12)  # [B, 4, 4*3]

    tmp_uu = torch.bmm(_bernstein3_second_deriv(u), net_flat).reshape(B_sz, N_sz, 4, 3)
    tmp_du = torch.bmm(_bernstein3_deriv(u), net_flat).reshape(B_sz, N_sz, 4, 3)
    tmp_u = torch.bmm(_bernstein3(u), net_flat).reshape(B_sz, N_sz, 4, 3)

    Suu = (_bernstein3(v).unsqueeze(-1) * tmp_uu).sum(dim=-2)
    Suv = (_bernstein3_deriv(v).unsqueeze(-1) * tmp_du).sum(dim=-2)
    Svv = (_bernstein3_second_deriv(v).unsqueeze(-1) * tmp_u).sum(dim=-2)
    return Suu, Suv, Svv


def _eval_curve_3d(cp: Tensor, t: Tensor) -> Tensor:
    """
    Evaluate a cubic Bezier curve in 3D at per-query-point parameter values.

    Args:
        cp: [B, 4, 3] control points
        t: [B, N] or [B, N, K] parameter values

    Returns:
        [B, N, 3] or [B, N, K, 3] curve points
    """
    B = _bernstein3(t)
    cp_exp = cp
    for _ in range(t.dim() - 1):
        cp_exp = cp_exp.unsqueeze(1)
    return (B.unsqueeze(-1) * cp_exp).sum(dim=-2)


def _eval_curve_3d_deriv(cp: Tensor, t: Tensor) -> Tensor:
    """
    Evaluate the derivative of a cubic Bezier curve in 3D.

    Args:
        cp: [B, 4, 3] control points
        t: [B, N] parameter values

    Returns:
        [B, N, 3] tangent vectors
    """
    dB = _bernstein3_deriv(t)
    cp_exp = cp
    for _ in range(t.dim() - 1):
        cp_exp = cp_exp.unsqueeze(1)
    return (dB.unsqueeze(-1) * cp_exp).sum(dim=-2)


def _eval_curve_3d_second_deriv(cp: Tensor, t: Tensor) -> Tensor:
    """
    Evaluate the second derivative of a cubic Bezier curve in 3D.

    Args:
        cp: [B, 4, 3] control points
        t: [B, N] or [B, N, K] parameter values

    Returns:
        [B, N, 3] or [B, N, K, 3] second derivative vectors
    """
    ddB = _bernstein3_second_deriv(t)
    cp_exp = cp
    for _ in range(t.dim() - 1):
        cp_exp = cp_exp.unsqueeze(1)
    return (ddB.unsqueeze(-1) * cp_exp).sum(dim=-2)


def _as_dtype(x: Tensor, like: Tensor) -> Tensor:
    """x in the dtype of like (no op, and no traced op, when it already is)."""
    return x if x.dtype == like.dtype else x.to(like.dtype)


def _closest_t_curve_3d(
    query: Tensor,
    cp: Tensor,
    n_coarse: int = 16,
    n_newton: int = 4,
    n_candidates: int = 2,
) -> Tensor:
    """
    Find closest t on a cubic 3D Bezier curve for each query point.

    This is used by _closest_uv() to explicitly test the four patch boundary
    curves. Boundary closest points are common on trimmed/open patches, and the
    2D surface search alone can snap to the wrong edge branch.

    Seeds are the n_candidates best local minima of a coarse grid. Each takes
    n_newton Newton steps on ||C(t) - q||^2 (Gauss-Newton where the second
    derivative is not positive), clamped to its bracket; the closest wins.

    Args:
        query: [B, N, 3] query points
        cp: [B, 4, 3] control points
        n_coarse: Coarse samples along t
        n_newton: Newton iterations
        n_candidates: Local minima refined per query

    Returns:
        [B, N] closest t
    """
    B, N, _ = query.shape
    device = query.device
    _T_EPS = 1e-3

    with torch.no_grad():
        t_coarse = _as_dtype(torch.linspace(0.0, 1.0, n_coarse, device=device), query)
        t_expanded = t_coarse.unsqueeze(0).unsqueeze(0).expand(B, N, n_coarse)
        pts_coarse = _eval_curve_3d(cp, t_expanded)  # [B, N, M, 3]
        diff = query.unsqueeze(2) - pts_coarse
        dist_sq = (diff * diff).sum(dim=-1)
        # k candidate seeds per query, each kept in its bracket [t_(i-1), t_(i+1)]
        t_star, t_lo, t_hi = local_minima_1d(
            dist_sq, t_coarse, n_candidates
        )  # [B, N, k]

    t_lo = t_lo.clamp(_T_EPS, 1.0 - _T_EPS)
    t_hi = t_hi.clamp(_T_EPS, 1.0 - _T_EPS)
    t_star = torch.clamp(t_star, t_lo, t_hi)
    query_k = query.unsqueeze(2)  # [B, N, 1, 3]

    def newton_step(t_star: Tensor) -> tuple[Tensor]:
        r = _eval_curve_3d(cp, t_star) - query_k  # [B, N, k, 3]
        dCdt = _eval_curve_3d_deriv(cp, t_star)
        grad = (dCdt * r).sum(dim=-1)
        gauss_newton = (dCdt * dCdt).sum(dim=-1)
        # Exact second derivative of ||C - q||^2 / 2
        hessian = gauss_newton + (r * _eval_curve_3d_second_deriv(cp, t_star)).sum(
            dim=-1
        )
        dt_gauss_newton = -grad / gauss_newton.clamp(min=1e-12)
        dt_newton = -grad / hessian.clamp(min=1e-12)
        dt = torch.where(hessian > 1e-12, dt_newton, dt_gauss_newton)
        return (torch.clamp(t_star + dt, t_lo, t_hi),)

    # no Python if / early stop in newton_step: the compiler repeats one traced step
    (t_star,) = fixed_iterations(newton_step, (t_star,), n_newton)
    dist_sq = ((_eval_curve_3d(cp, t_star) - query_k) ** 2).sum(dim=-1)
    (t_star,) = pick_closest(dist_sq, t_star)
    return t_star


# =============================================================================
# Control net construction
# =============================================================================


def _build_control_net(
    curve1: CubicBezier2D,
    curve2: CubicBezier2D,
    r1: Tensor,
    r2: Tensor,
) -> Tensor:
    """
    Build 4x4 bicubic Bezier control net from two curves.

    Row j=0: curve1 control points (3D)
    Row j=1: curve1 CPs + r1 * (span/3) * n1_oriented
    Row j=2: curve2 CPs - r2 * (span/3) * n2_oriented
    Row j=3: curve2 control points (3D)

    r=0 gives ruled surface, r=1 gives standard smooth interpolation.

    Args:
        curve1: CubicBezier2D with workplane (v=0 boundary)
        curve2: CubicBezier2D with workplane (v=1 boundary)
        r1: [B, 1] bulge parameter for curve1 side
        r2: [B, 1] bulge parameter for curve2 side

    Returns:
        [B, 4, 4, 3] control net (first index = u, second = v)
    """
    if curve1.workplane is None:
        raise ValueError("curve1 must have a workplane")
    if curve2.workplane is None:
        raise ValueError("curve2 must have a workplane")
    # Get 3D control points: [B, 4, 3]
    P1 = curve1.control_points_3d()  # [B, 4, 3]
    P2 = curve2.control_points_3d()  # [B, 4, 3]

    # Workplane normals: [B, 3]
    n1 = curve1.workplane.normal  # [B, 3]
    n2 = curve2.workplane.normal  # [B, 3]

    # Center of each set of control points: [B, 3]
    center1 = P1.mean(dim=1)  # [B, 3]
    center2 = P2.mean(dim=1)  # [B, 3]

    # Orient normals toward the other curve
    dir_12 = center2 - center1  # [B, 3]
    dir_21 = center1 - center2  # [B, 3]

    sign1 = torch.sign((dir_12 * n1).sum(dim=-1, keepdim=True))  # [B, 1]
    sign2 = torch.sign((dir_21 * n2).sum(dim=-1, keepdim=True))  # [B, 1]

    # Handle degenerate case where curves are coplanar (sign=0)
    sign1 = torch.where(sign1 == 0, torch.ones_like(sign1), sign1)
    sign2 = torch.where(sign2 == 0, torch.ones_like(sign2), sign2)

    n1_oriented = n1 * sign1  # [B, 3] — points toward curve2
    n2_oriented = n2 * sign2  # [B, 3] — points toward curve1

    # Per-control-point span: [B, 4]
    span = (P2 - P1).norm(dim=-1)  # [B, 4]

    # Build interior rows
    # r1: [B, 1], span: [B, 4], n1_oriented: [B, 3]
    # offset1: [B, 4, 3] = r1 * (span/3) * n1_oriented
    offset1 = (
        r1.unsqueeze(-1) * (span / 3.0).unsqueeze(-1) * n1_oriented.unsqueeze(1)
    )  # [B, 4, 3]
    offset2 = (
        r2.unsqueeze(-1) * (span / 3.0).unsqueeze(-1) * n2_oriented.unsqueeze(1)
    )  # [B, 4, 3]

    row0 = P1  # [B, 4, 3]
    row1 = P1 + offset1  # [B, 4, 3]
    row2 = P2 + offset2  # [B, 4, 3]  (n2_oriented points toward C1, so + is correct)
    row3 = P2  # [B, 4, 3]

    # Stack: net[i, j] where i=u (along curves), j=v (across curves)
    # Rows are v-direction, columns are u-direction
    # net[:, i, j, :] = row_j[:, i, :]
    net = torch.stack([row0, row1, row2, row3], dim=2)  # [B, 4(u), 4(v), 3]

    return net


# =============================================================================
# Closest point search on surface
# =============================================================================


def _surface_newton_step(
    net: Tensor,
    query: Tensor,
    u: Tensor,
    v: Tensor,
    u_bounds: tuple[Tensor, Tensor],
    v_bounds: tuple[Tensor, Tensor],
) -> tuple[Tensor, Tensor]:
    """
    One Newton step on ||S(u, v) - q||^2 / 2 with the exact Hessian, no line search.

    H = J^T J + r . S''. Where H is not positive definite, the Gauss-Newton
    step (J^T J) is taken instead. The new (u, v) is clamped to the box.

    Args:
        net: [B, 4, 4, 3] control net
        query: [B, N, 3] query points
        u, v: [B, N] current parameters
        u_bounds, v_bounds: ([B, N], [B, N]) lower and upper box bounds

    Returns:
        u, v: [B, N] updated parameters
    """
    r = _eval_surface(net, u, v) - query  # [B, N, 3]
    dSdu, dSdv = _eval_surface_derivs(net, u, v)
    Suu, Suv, Svv = _eval_surface_second_derivs(net, u, v)

    # Gradient J^T r and Gauss-Newton matrix J^T J = [[a, b], [b, d]]
    Jtr_u = (dSdu * r).sum(dim=-1)  # [B, N]
    Jtr_v = (dSdv * r).sum(dim=-1)
    a = (dSdu * dSdu).sum(dim=-1)
    b = (dSdu * dSdv).sum(dim=-1)
    d = (dSdv * dSdv).sum(dim=-1)
    det = (a * d - b * b).clamp(min=1e-12)
    du_gauss_newton = -(d * Jtr_u - b * Jtr_v) / det
    dv_gauss_newton = -(-b * Jtr_u + a * Jtr_v) / det

    # Exact Hessian [[ha, hb], [hb, hd]]
    ha = a + (r * Suu).sum(dim=-1)
    hb = b + (r * Suv).sum(dim=-1)
    hd = d + (r * Svv).sum(dim=-1)
    hdet = ha * hd - hb * hb
    positive_definite = (ha > 0) & (hdet > 1e-12 * (ha * hd).abs().clamp(min=1e-30))
    hdet_safe = torch.where(positive_definite, hdet, torch.ones_like(hdet))
    du_newton = -(hd * Jtr_u - hb * Jtr_v) / hdet_safe
    dv_newton = -(-hb * Jtr_u + ha * Jtr_v) / hdet_safe

    du = torch.where(positive_definite, du_newton, du_gauss_newton)
    dv = torch.where(positive_definite, dv_newton, dv_gauss_newton)
    return torch.clamp(u + du, *u_bounds), torch.clamp(v + dv, *v_bounds)


def _closest_uv(
    query: Tensor,
    net: Tensor,
    n_coarse: int = 16,
    n_newton: int = 4,
    n_candidates: int = 2,
) -> tuple:
    """
    Find closest (u, v) on bicubic Bezier surface for each query point.

    Three-pass algorithm:
    1. Coarse pass (no_grad): evaluate on n_coarse × n_coarse grid, take the
       n_candidates best local minima (torchcad/stdlib/closest.py)
    2. Newton refinement of every candidate with the exact Hessian
       H = J^T J + sum_c r_c S_c'' (Gauss-Newton J^T J where H is not positive
       definite), no line search, each step clamped to the candidate's box of
       neighbor cells; keep the closest
    3. Boundary pass: explicitly search all four patch edges as cubic curves
       and keep the closest candidate

    Newton replaces the old softmin fine grid (much faster, more precise and
    lighter on memory). See profiling/bezier_surface_optimization_results.md.

    Args:
        query: [B, N, 3] query points in 3D
        net: [B, 4, 4, 3] control net
        n_coarse: Coarse grid samples per dimension
        n_newton: Number of Newton iterations
        n_candidates: Local minima refined per query (surface and each edge)

    Returns:
        u_star: [B, N] closest u parameter
        v_star: [B, N] closest v parameter
    """
    B, _N, _ = query.shape
    device = query.device

    # Small epsilon: avoids exact 0/1 where ruled surfaces (r=0)
    # have dSdv=0, making the Jacobian singular (zero Newton step).
    _UV_EPS = 1e-3

    # === Pass 1: Coarse (no_grad) ===
    with torch.no_grad():
        uc = _as_dtype(torch.linspace(0.0, 1.0, n_coarse, device=device), query)
        vc = _as_dtype(torch.linspace(0.0, 1.0, n_coarse, device=device), query)
        ug, vg = torch.meshgrid(uc, vc, indexing="ij")
        ug_flat = ug.reshape(-1)  # (G,)
        vg_flat = vg.reshape(-1)  # (G,)
        G = n_coarse * n_coarse

        ug_exp = ug_flat.unsqueeze(0).expand(B, G)  # [B, G]
        vg_exp = vg_flat.unsqueeze(0).expand(B, G)  # [B, G]

        pts_coarse = _eval_surface(net, ug_exp, vg_exp)  # [B, G, 3]

        diff = query.unsqueeze(2) - pts_coarse.unsqueeze(1)  # [B, N, G, 3]
        dist_sq = (diff**2).sum(dim=-1)  # [B, N, G]

        # k candidate seeds per query, each kept in its box of neighbor cells
        u_star, v_star, u_lo, u_hi, v_lo, v_hi = local_minima_2d(
            dist_sq.reshape(B, _N, n_coarse, n_coarse), uc, vc, n_candidates
        )  # [B, N, k] each
    # The k candidates are stacked along the batch dim, [B, N, k] -> [k*B, N], so one Newton loop refines
    # them all (one call per op is much cheaper than k at this size). Flattening into [B, N*k] would mix
    # the point dim with the candidate dim, which the compiler frontend rejects.
    n_cand = u_star.shape[-1]

    def stack_candidates(x: Tensor) -> Tensor:
        return torch.cat([x[..., j] for j in range(n_cand)], dim=0)

    def repeat_per_candidate(x: Tensor) -> Tensor:
        return x.unsqueeze(0).expand(n_cand, *x.shape).reshape(n_cand * B, *x.shape[1:])

    # Bounds stay off exact 0/1 to avoid a singular Jacobian.
    u_bounds = (
        stack_candidates(u_lo).clamp(_UV_EPS, 1.0 - _UV_EPS),
        stack_candidates(u_hi).clamp(_UV_EPS, 1.0 - _UV_EPS),
    )
    v_bounds = (
        stack_candidates(v_lo).clamp(_UV_EPS, 1.0 - _UV_EPS),
        stack_candidates(v_hi).clamp(_UV_EPS, 1.0 - _UV_EPS),
    )
    u_seed = torch.clamp(stack_candidates(u_star), *u_bounds)
    v_seed = torch.clamp(stack_candidates(v_star), *v_bounds)
    net_k = repeat_per_candidate(net)  # [k*B, 4, 4, 3]
    query_k = repeat_per_candidate(query)  # [k*B, N, 3]

    def newton_step(u: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        return _surface_newton_step(net_k, query_k, u, v, u_bounds, v_bounds)

    # no Python if / early stop in newton_step: the compiler repeats one traced step
    u_k, v_k = fixed_iterations(newton_step, (u_seed, v_seed), n_newton)
    dist_sq_k = ((_eval_surface(net_k, u_k, v_k) - query_k) ** 2).sum(dim=-1)

    def unstack_candidates(x: Tensor) -> Tensor:
        return torch.stack(
            [x[j * B : (j + 1) * B] for j in range(n_cand)], dim=-1
        )  # [B, N, k]

    best_dist_sq, best_u, best_v = pick_closest(
        unstack_candidates(dist_sq_k),
        unstack_candidates(dist_sq_k),
        unstack_candidates(u_k),
        unstack_candidates(v_k),
    )

    # Surface Gauss-Newton handles interior closest points well, but when the
    # true closest point lives on a patch boundary it can lock onto the wrong
    # edge/corner basin. Search all four Bezier boundary curves explicitly and
    # keep the closest candidate by Euclidean distance.
    edge_specs = (
        ("u0", net[:, 0, :, :]),
        ("u1", net[:, 3, :, :]),
        ("v0", net[:, :, 0, :]),
        ("v1", net[:, :, 3, :]),
    )

    for edge_name, edge_cp in edge_specs:
        t_edge = _closest_t_curve_3d(
            query, edge_cp, n_newton=n_newton, n_candidates=n_candidates
        )
        if edge_name == "u0":
            u_edge = torch.full_like(t_edge, _UV_EPS)
            v_edge = t_edge
        elif edge_name == "u1":
            u_edge = torch.full_like(t_edge, 1.0 - _UV_EPS)
            v_edge = t_edge
        elif edge_name == "v0":
            u_edge = t_edge
            v_edge = torch.full_like(t_edge, _UV_EPS)
        else:
            u_edge = t_edge
            v_edge = torch.full_like(t_edge, 1.0 - _UV_EPS)

        S_edge = _eval_surface(net, u_edge, v_edge)
        dist_sq = ((S_edge - query) ** 2).sum(dim=-1)
        better = dist_sq < best_dist_sq

        best_dist_sq = torch.where(better, dist_sq, best_dist_sq)
        best_u = torch.where(better, u_edge, best_u)
        best_v = torch.where(better, v_edge, best_v)

    return best_u, best_v


# =============================================================================
# Public API
# =============================================================================


def bezier_surface(
    curve1: CubicBezier2D | None = None,
    curve2: CubicBezier2D | None = None,
    *,
    r1: Tensor | None = None,
    r2: Tensor | None = None,
    control_net: Tensor | None = None,
    flip: bool = False,
) -> Shape:
    """
    Signed distance to a bicubic Bezier surface patch.

    Two input modes:

    **Curve-based** (existing): builds control net from two curves.
        bezier_surface(curve1, curve2, r1=..., r2=...)

    **Control-net** (new): explicit 4x4 control net for free-form patches.
        bezier_surface(control_net=net)

    Args:
        curve1: CubicBezier2D with workplane (v=0 boundary). Curve mode only.
        curve2: CubicBezier2D with workplane (v=1 boundary). Curve mode only.
        r1: [B, 1] bulge on curve1 side (0=flat/ruled, 1=standard smooth). Curve mode only.
        r2: [B, 1] bulge on curve2 side. Curve mode only.
        control_net: [B, 4, 4, 3] explicit control net. Control-net mode only.
        flip: If True, invert sign convention (default: normal side = outside)

    Returns:
        Shape with sdf_fn: [N, 3] -> [B, N]

    Raises:
        ValueError: If inputs are invalid or both modes specified
    """
    has_curves = curve1 is not None or curve2 is not None
    has_net = control_net is not None

    if has_curves and has_net:
        raise ValueError(
            "bezier_surface: provide either (curve1, curve2, r1, r2) "
            "or control_net, not both"
        )
    if not has_curves and not has_net:
        raise ValueError(
            "bezier_surface: must provide either (curve1, curve2, r1, r2) "
            "or control_net"
        )

    if has_net:
        # --- Control-net mode ---
        if not isinstance(control_net, Tensor):
            raise TypeError(
                f"bezier_surface: control_net must be a Tensor, "
                f"got {type(control_net).__name__}"
            )
        if control_net.dim() != 4 or control_net.shape[1:] != (4, 4, 3):
            raise ValueError(
                f"bezier_surface: control_net must be [B, 4, 4, 3], "
                f"got {list(control_net.shape)}"
            )
        net = control_net
        batch_size = net.shape[0]
    else:
        # --- Curve-based mode (existing) ---
        if curve1 is None or curve2 is None:
            raise ValueError(
                "bezier_surface: curve mode requires both curve1 and curve2"
            )
        if r1 is None or r2 is None:
            raise ValueError("bezier_surface: curve mode requires both r1 and r2")

        wp1 = curve1.workplane
        wp2 = curve2.workplane
        if wp1 is None:
            raise ValueError(
                "bezier_surface: curve1 has no workplane. "
                "Create curve with: CubicBezier2D(cp, workplane='xz')"
            )
        if wp2 is None:
            raise ValueError(
                "bezier_surface: curve2 has no workplane. "
                "Create curve with: CubicBezier2D(cp, workplane='xz')"
            )

        r1_t = validate_tensor(r1, vec_size=1, name="r1")
        r2_t = validate_tensor(r2, vec_size=1, name="r2")

        # r < 0.05 produces a near-degenerate control net (adjacent rows
        # nearly identical → dSdv ≈ 0 at boundaries → ill-conditioned
        # Jacobian → SDF artifacts).  Reject early with a clear message.
        _R_MIN = 0.05
        for name, radius in (("r1", r1_t), ("r2", r2_t)):
            check(
                ~(radius < _R_MIN).any(),
                f"bezier_surface: {name} must be >= {_R_MIN}, got "
                "{:.4f}. Values near 0 produce a "
                "degenerate surface with SDF artifacts at patch boundaries.",
                [radius.min()],
            )

        batch_size = get_batch_size(r1_t, r2_t, names=["r1", "r2"])

        if curve1.batch_size != batch_size:
            raise ValueError(
                f"bezier_surface: curve1 batch_size={curve1.batch_size} "
                f"doesn't match parameter batch_size={batch_size}"
            )
        if curve2.batch_size != batch_size:
            raise ValueError(
                f"bezier_surface: curve2 batch_size={curve2.batch_size} "
                f"doesn't match parameter batch_size={batch_size}"
            )

        net = _build_control_net(curve1, curve2, r1_t, r2_t)  # [B, 4, 4, 3]

    def sdf_fn(p: Tensor) -> Tensor:
        """Evaluate bicubic Bezier surface SDF: [B, N, 3] -> [B, N]"""
        # p is already [B, N, 3] from the convenience wrapper
        query = p.expand(batch_size, -1, -1)
        # the net (params, often fp32) in the points' dtype: fp64 points give an fp64 field
        net_q = _as_dtype(net, query)

        # Find closest (u*, v*) on surface
        u_star, v_star = _closest_uv(query, net_q)  # [B, N], [B, N]

        # Evaluate surface point and derivatives at (u*, v*)
        S = _eval_surface(net_q, u_star, v_star)  # [B, N, 3]
        dSdu, dSdv = _eval_surface_derivs(net_q, u_star, v_star)  # [B, N, 3] each

        # Displacement from surface to query
        diff = query - S  # [B, N, 3]

        # Raw normal via cross product
        raw_normal = torch.linalg.cross(dSdu, dSdv)  # [B, N, 3]
        raw_len_sq = (raw_normal * raw_normal).sum(dim=-1, keepdim=True)  # [B, N, 1]

        # Detect degeneracy: |cross|^2 < threshold
        _DEGEN_SQ = 1e-8  # |cross| < 1e-4
        is_degen = raw_len_sq < _DEGEN_SQ  # [B, N, 1]

        # Branchless: always compute retraction (~10-20µs extra when no degen)
        # Avoids .any() graph break for torch.compile
        _ALPHA = 0.05
        u_r = u_star + _ALPHA * (0.5 - u_star)
        v_r = v_star + _ALPHA * (0.5 - v_star)
        dSdu_r, dSdv_r = _eval_surface_derivs(net_q, u_r, v_r)
        ret_normal = torch.linalg.cross(dSdu_r, dSdv_r)
        ret_len_sq = (ret_normal * ret_normal).sum(dim=-1, keepdim=True)

        _DEGEN_INNER_SQ = 1e-10
        double_degen = is_degen & (ret_len_sq < _DEGEN_INNER_SQ)

        chosen = torch.where(is_degen, ret_normal, raw_normal)
        chosen = torch.where(double_degen, diff, chosen)

        normal_len = chosen.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        normal = chosen / normal_len

        # Signed distance to tangent plane at closest point.
        # Same idea as bezier_halfplane's cross-product trick:
        # the tangent plane varies smoothly with (u,v), so small
        # search errors don't cause discontinuities.
        result = (diff * normal).sum(dim=-1)  # [B, N]

        if flip:
            result = -result

        return result

    return Shape(sdf_fn, batch_size=batch_size, plane=None, device=net.device)
