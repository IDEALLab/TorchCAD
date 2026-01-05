"""A batched QP solver: Mehrotra primal-dual interior point, for many small QPs at once.

    minimize  x^T Q x / 2 + q^T x    such that  A x = b,  G x <= h        (B problems at once)

Written so that TorchCAD's compiler can take it later: fixed shapes, a fixed iteration count, masks instead of
branches, and no torch.linalg (Cholesky and the triangular solves are written out).
Unused inequality rows: G = 0, h = 1 (never active).

Attribution. A PyTorch port of the algorithm in qpax, qpax/explicit/pdip.py (start point, reduced KKT system with
H = Q + G^T diag(z/s) G and the Schur matrix A H^-1 A^T, Mehrotra predictor-corrector with sigma = (mu_aff/mu)^3,
0.99 x the step to the boundary, the s, z floor at sqrt(eps) and the freeze of converged problems):
    qpax, https://github.com/kevin-tracy/qpax (commit a5721f8889d8), Copyright 2026 The qpax developers,
    Apache License 2.0. Changed here: PyTorch instead of JAX, batched with masks instead of vmap + while_loop,
    a fixed iteration count, hand-written Cholesky, padded inequality rows.
The padding of unused rows and the batched form follow qpth (OptNet), https://github.com/locuslab/qpth
(qpth/solvers/pdipm/batch.py, commit 528e9f629c7d), Apache License 2.0.
Cite (as the qpax README asks):
    J. Arrizabalaga, K. Tracy, Z. Manchester. A Differentiable Interior-Point Method in Single Precision.
        arXiv:2605.17913, 2026.
    K. Tracy, Z. Manchester. On the Differentiability of the Primal-Dual Interior-Point Method. arXiv:2406.11749, 2024.
    B. Amos, J. Z. Kolter. OptNet: Differentiable Optimization as a Layer in Neural Networks. ICML 2017.
The method itself: S. Mehrotra, On the implementation of a primal-dual interior point method, SIAM J. Optim. 2(4),
1992; the start point from CVXOPT (L. Vandenberghe, The CVXOPT linear and quadratic cone program solvers, 2010) and
CVXGEN (J. Mattingley, S. Boyd, Optimization and Engineering 13, 2012).
Listed in THIRD_PARTY_NOTICES.md. Private to torchcad.constraints.
"""

import torch
from torch import Tensor

ITERATIONS = 15  # converged after 10 on random QPs of the closest pair's size (6 variables, 2 + 12 rows)
TOL = 1e-10


def matvec(M: Tensor, v: Tensor) -> Tensor:
    """M (B, m, n) times v (B, n) -> (B, m)."""
    return (M * v[:, None, :]).sum(-1)


def cholesky(M: Tensor) -> Tensor:
    """Lower L with L L^T = M, for M (B, n, n) symmetric positive definite. Column by column."""
    n = M.shape[-1]
    L = torch.zeros_like(M)
    for j in range(n):
        d = M[:, j, j] - (L[:, j, :j] ** 2).sum(-1)
        L[:, j, j] = d.clamp(min=1e-30).sqrt()
        for i in range(j + 1, n):
            L[:, i, j] = (M[:, i, j] - (L[:, i, :j] * L[:, j, :j]).sum(-1)) / L[:, j, j]
    return L


def cholesky_solve(L: Tensor, r: Tensor) -> Tensor:
    """x with L L^T x = r; L (B, n, n), r (B, n) or (B, n, k)."""
    n = L.shape[-1]
    column = r.dim() == 2
    if column:
        r = r[..., None]
    y = torch.zeros_like(r)
    for i in range(n):  # L y = r
        y[:, i] = (r[:, i] - (L[:, i, :i, None] * y[:, :i]).sum(1)) / L[:, i, i, None]
    x = torch.zeros_like(r)
    for i in reversed(range(n)):  # L^T x = y
        x[:, i] = (y[:, i] - (L[:, i + 1 :, i, None] * x[:, i + 1 :]).sum(1)) / L[
            :, i, i, None
        ]
    return x[..., 0] if column else x


class Factored:
    """H = Q + G^T diag(w) G (Cholesky) and the Schur matrix F = A H^-1 A^T (Cholesky) for one diagonal w."""

    def __init__(self, Q: Tensor, A: Tensor, G: Tensor, w: Tensor):
        self.A, self.G, self.w = A, G, w
        self.L_H = cholesky(Q + (G.transpose(1, 2) * w[:, None, :]) @ G)
        self.L_F = cholesky(A @ cholesky_solve(self.L_H, A.transpose(1, 2)))

    def solve(self, r1: Tensor, r4: Tensor) -> tuple[Tensor, Tensor]:
        """x, y with H x + A^T y = r1, A x = r4."""
        y = cholesky_solve(self.L_F, matvec(self.A, cholesky_solve(self.L_H, r1)) - r4)
        x = cholesky_solve(self.L_H, r1 - matvec(self.A.transpose(1, 2), y))
        return x, y


def step_to_boundary(v: Tensor, dv: Tensor) -> Tensor:
    """The largest alpha <= 1 with v + alpha dv >= 0, per problem (B,)."""
    ratio = torch.where(dv < 0, -v / dv.clamp(max=-1e-30), torch.ones_like(v))
    return ratio.amin(-1).clamp(max=1.0)


def direction(
    f: Factored,
    G: Tensor,
    s: Tensor,
    z: Tensor,
    r1: Tensor,
    r2: Tensor,
    r3: Tensor,
    r4: Tensor,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """The Newton step (dx, ds, dz, dy) for the residuals r1, r2, r3, r4 (qpax solve_kkt_rhs)."""
    dx, dy = f.solve(-r1 + matvec(G.transpose(1, 2), (z / s) * (-r3 + r2 / z)), -r4)
    ds = -r3 - matvec(G, dx)
    dz = (-r2 - z * ds) / s
    return dx, ds, dz, dy


def solve_qp(
    Q: Tensor,
    q: Tensor,
    A: Tensor,
    b: Tensor,
    G: Tensor,
    h: Tensor,
    iterations: int = ITERATIONS,
):
    """x (B, n), y (B, me), z (B, mi), s (B, mi) and the final KKT residual (B,) (max norm)."""
    floor = torch.finfo(Q.dtype).eps ** 0.5
    Gt, At = G.transpose(1, 2), A.transpose(1, 2)
    # start (CVXGEN): solve with w = 1, then shift s and z to >= 1
    start = Factored(Q, A, G, torch.ones_like(h))
    x, y = start.solve(-q + matvec(Gt, h), b)
    r = matvec(G, x) - h
    s = torch.where(r.amax(-1, keepdim=True) < 0, -r, -r + 1 + r.amax(-1, keepdim=True))
    z = torch.where(r.amin(-1, keepdim=True) > 0, r, r + 1 - r.amin(-1, keepdim=True))
    residual = torch.full_like(q[:, 0], torch.inf)
    for _ in range(iterations):
        s, z = s.clamp(min=floor), z.clamp(min=floor)
        r1 = matvec(Q, x) + q + matvec(At, y) + matvec(Gt, z)
        r2 = s * z
        r3 = matvec(G, x) + s - h
        r4 = matvec(A, x) - b
        residual = torch.cat([r1, r2, r3, r4], -1).abs().amax(-1)
        moving = (residual > TOL)[:, None]

        f = Factored(Q, A, G, z / s)
        _, ds_a, dz_a, _ = direction(f, G, s, z, r1, r2, r3, r4)  # predictor (affine)
        alpha = torch.minimum(step_to_boundary(s, ds_a), step_to_boundary(z, dz_a))[
            :, None
        ]
        mu = (s * z).mean(-1, keepdim=True)
        sigma = (
            ((s + alpha * ds_a) * (z + alpha * dz_a)).mean(-1, keepdim=True) / mu
        ) ** 3
        corrected = r2 - sigma * mu + ds_a * dz_a
        dx, ds, dz, dy = direction(f, G, s, z, r1, corrected, r3, r4)  # corrector
        alpha = (
            0.99
            * torch.minimum(step_to_boundary(s, ds), step_to_boundary(z, dz))[:, None]
        )

        x = torch.where(moving, x + alpha * dx, x)
        s = torch.where(moving, s + alpha * ds, s)
        z = torch.where(moving, z + alpha * dz, z)
        y = torch.where(moving, y + alpha * dy, y)
    return x, y, z, s, residual
