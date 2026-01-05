"""torchcad.constraints.qp.solve_qp on random QPs of the closest pair's size: each answer must satisfy the QP's KKT conditions."""

import pytest
import torch

from torchcad.constraints.qp import solve_qp

N, ME, MI, B = 6, 2, 12, 200


def random_qps(dtype=torch.float64):
    """B feasible QPs: Q positive definite, 2 equalities, 0 .. 12 real inequality rows (the rest padded: G = 0, h = 1)."""
    g = torch.Generator().manual_seed(0)
    M = torch.randn(B, N, N, generator=g, dtype=torch.float64)
    Q = M @ M.transpose(1, 2) / N + 0.1 * torch.eye(N, dtype=torch.float64)
    q = torch.randn(B, N, generator=g, dtype=torch.float64)
    A = torch.randn(B, ME, N, generator=g, dtype=torch.float64)
    inside = torch.randn(
        B, N, generator=g, dtype=torch.float64
    )  # a point that satisfies every row strictly
    b = (A @ inside[..., None])[..., 0]
    G = torch.randn(B, MI, N, generator=g, dtype=torch.float64)
    h = (G @ inside[..., None])[..., 0] + torch.rand(
        B, MI, generator=g, dtype=torch.float64
    )
    used = torch.arange(MI)[None, :] < torch.randint(0, MI + 1, (B, 1), generator=g)
    G = torch.where(used[..., None], G, torch.zeros_like(G))
    h = torch.where(used, h, torch.ones_like(h))
    return tuple(t.to(dtype) for t in (Q, q, A, b, G, h))


def kkt(Q, q, A, b, G, h, x, y, z):
    """The largest violation of each KKT condition, per problem: stationarity, A x = b, G x <= h, z >= 0, z (h - G x) = 0."""
    mv = lambda M, v: (M @ v[..., None])[..., 0]
    slack = h - mv(G, x)
    return {
        "stationary": (
            mv(Q, x) + q + mv(A.transpose(1, 2), y) + mv(G.transpose(1, 2), z)
        )
        .abs()
        .amax(-1),
        "equal": (mv(A, x) - b).abs().amax(-1),
        "below": (-slack).clamp(min=0).amax(-1),
        "dual": (-z).clamp(min=0).amax(-1),
        "complementary": (z * slack).abs().amax(-1),
    }


def test_kkt_float64():
    data = random_qps()
    x, y, z, _, _ = solve_qp(*data)
    for name, value in kkt(*data, x, y, z).items():
        assert value.max() < 1e-6, name


def test_float32_close_to_float64():
    x64, *_ = solve_qp(*random_qps())
    x32, *_ = solve_qp(*random_qps(torch.float32))
    assert not torch.isnan(x32).any()
    assert (x32.double() - x64).abs().max() < 1e-4


def test_equalities_only():
    """Every inequality row padded: the answer is the equality-constrained minimum, from one linear solve."""
    Q, q, A, b, G, h = random_qps()
    G, h = torch.zeros_like(G), torch.ones_like(h)
    x, y, *_ = solve_qp(Q, q, A, b, G, h)
    K = torch.cat(
        [
            torch.cat([Q, A.transpose(1, 2)], 2),
            torch.cat([A, torch.zeros(B, ME, ME, dtype=Q.dtype)], 2),
        ],
        1,
    )
    exact = torch.linalg.solve(K, torch.cat([-q, b], -1))
    assert x == pytest.approx(exact[:, :N], abs=1e-8)
    assert y == pytest.approx(exact[:, N:], abs=1e-8)
