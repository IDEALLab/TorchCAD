"""Closest-point searches (torchcad/stdlib/closest.py) vs a dense reference, and the Lipschitz bound of the fields.

The searches refine the k best local minima of a coarse grid, each in its own bracket. Here they must match a
dense search (many samples, then a long refinement) and give fields with |dv| / |dp| <= 1 near the surface.
"""

from pathlib import Path

import pytest
import torch
import yaml
from torch import Tensor

from torchcad.extralib.aero import cst
from torchcad.program import CADProgram
from torchcad.stdlib import surface
from torchcad.stdlib.closest import local_minima_1d, local_minima_2d, smallest_k_indices

EXAMPLES = Path(__file__).parents[2] / "tests" / "programs" / "core" / "yaml"
UPPER = torch.tensor(
    [[0.17, 0.16, 0.15, 0.14, 0.13, 0.12, 0.11, 0.10]], dtype=torch.float64
)
LOWER = torch.tensor(
    [[-0.12, -0.11, -0.10, -0.09, -0.08, -0.07, -0.06, -0.05]], dtype=torch.float64
)
LE_WEIGHT = torch.tensor([[0.05]], dtype=torch.float64)
TE_THICKNESS = torch.tensor([[0.0]], dtype=torch.float64)


def test_smallest_k_indices_matches_topk() -> None:
    score = torch.rand(3, 5, 40, generator=torch.Generator().manual_seed(0))
    # fewer finite entries than k: still finite ones first
    score[0, 0, 10:] = float("inf")
    expected = torch.topk(score, 6, dim=-1, largest=False)[1]
    picked = smallest_k_indices(score, 6)
    assert torch.equal(picked, expected)


def test_local_minima_1d_finds_both_valleys() -> None:
    dist_sq = torch.tensor([[3.0, 1.0, 2.0, 4.0, 0.5, 5.0]])
    t = torch.linspace(0.0, 1.0, 6)
    seed, lo, hi = local_minima_1d(dist_sq, t, k=2)
    assert seed.tolist() == [[t[4].item(), t[1].item()]]
    assert lo.tolist() == [[t[3].item(), t[0].item()]]
    assert hi.tolist() == [[t[5].item(), t[2].item()]]


def test_local_minima_2d_finds_corner_and_interior() -> None:
    dist_sq = torch.full((1, 4, 4), 9.0)
    dist_sq[0, 0, 0] = 1.0  # corner minimum
    dist_sq[0, 2, 1] = 0.5  # interior minimum
    grid = torch.linspace(0.0, 1.0, 4)
    u, v, u_lo, u_hi, v_lo, v_hi = local_minima_2d(dist_sq, grid, grid, k=2)
    assert u.tolist() == [[grid[2].item(), 0.0]] and v.tolist() == [
        [grid[1].item(), 0.0]
    ]
    assert (
        u_lo[0, 0] == grid[1]
        and u_hi[0, 0] == grid[3]
        and v_lo[0, 0] == grid[0]
        and v_hi[0, 0] == grid[2]
    )


# ---------------------------------------------------------------------------
# CST airfoil curve
# ---------------------------------------------------------------------------


def _cst_y(s: Tensor, weights: Tensor, sign: float) -> Tensor:
    """y at t = s^2."""
    binom = cst._bernstein_coeffs("cpu", torch.float64)
    y, _ = cst._evaluate_y_s(
        s, weights.unsqueeze(-2), LE_WEIGHT, TE_THICKNESS, sign, binom, need_dy=False
    )
    return y


def _cst_reference_distance(
    p_chord: Tensor, p_thick: Tensor, weights: Tensor, sign: float
) -> Tensor:
    """Dense reference: 8193 samples uniform in s (t = s^2), then 80 golden-section steps in the argmin bracket."""
    s = torch.linspace(0.0, 1.0, 8193, dtype=torch.float64)
    y = _cst_y(s.unsqueeze(0), weights, sign)
    d2 = (p_chord.unsqueeze(-1) - s * s) ** 2 + (
        p_thick.unsqueeze(-1) - y.unsqueeze(1)
    ) ** 2
    best = d2.argmin(dim=-1)
    lo, hi = s[(best - 1).clamp(min=0)], s[(best + 1).clamp(max=s.numel() - 1)]

    def dist_sq(ss: Tensor) -> Tensor:
        return (p_chord - ss * ss) ** 2 + (p_thick - _cst_y(ss, weights, sign)) ** 2

    golden = (5**0.5 - 1) / 2
    for _ in range(80):
        a, b = hi - golden * (hi - lo), lo + golden * (hi - lo)
        left = dist_sq(a) < dist_sq(b)
        hi, lo = torch.where(left, b, hi), torch.where(left, lo, a)
    return dist_sq(0.5 * (lo + hi)).sqrt()


def _cst_search_distance(
    p_chord: Tensor, p_thick: Tensor, weights: Tensor, sign: float
) -> Tensor:
    binom = cst._bernstein_coeffs("cpu", torch.float64)
    grid = cst._make_search_grid(cst._N_WARMUP_SAMPLES, "cpu", torch.float64)
    dist, _, _ = cst._surface_distance(
        p_chord, p_thick, weights, LE_WEIGHT, TE_THICKNESS, sign, binom, grid
    )
    return dist


def _box(center: tuple[float, float], half: float, n: int) -> tuple[Tensor, Tensor]:
    gen = torch.Generator().manual_seed(0)
    offsets = (torch.rand(2, 1, n, generator=gen, dtype=torch.float64) - 0.5) * 2 * half
    return center[0] + offsets[0], center[1] + offsets[1]


@pytest.mark.parametrize("region", ["body", "te"])
@pytest.mark.parametrize("weights,sign", [(UPPER, 1.0), (LOWER, -1.0)])
def test_cst_distance_matches_reference(
    region: str, weights: Tensor, sign: float
) -> None:
    p_chord, p_thick = {
        "body": _box((0.55, 0.0), 0.45, 4000),
        "te": _box((1.0, 0.0), 0.01, 4000),
    }[region]
    err = _cst_search_distance(
        p_chord, p_thick, weights, sign
    ) - _cst_reference_distance(p_chord, p_thick, weights, sign)
    assert err.abs().max() < 1e-9


@pytest.mark.parametrize("weights,sign", [(UPPER, 1.0), (LOWER, -1.0)])
def test_cst_distance_matches_reference_at_nose(weights: Tensor, sign: float) -> None:
    p_chord, p_thick = _box((0.0, 0.0), 0.01, 4000)
    err = _cst_search_distance(
        p_chord, p_thick, weights, sign
    ) - _cst_reference_distance(p_chord, p_thick, weights, sign)
    assert err.abs().max() < 1e-9


def _extruded_airfoil() -> CADProgram:
    """The CST airfoil (LE at the origin, chord along -x, thickness along z) extruded along y."""
    cfg = {
        "params": {"up": UPPER[0].tolist(), "lo": LOWER[0].tolist()},
        "bounds": {
            "x": [-1.5, 0.5],
            "y": [-1, 1],
            "z": [-0.5, 0.5],
            "resolution": 32,
            "batch_size": 1,
        },
        "shapes": {
            "airfoil": {
                "type": "cst_airfoil_2d",
                "upper_weights": "$up",
                "lower_weights": "$lo",
                "leading_edge_weight": 0.05,
                "te_thickness": 0.0,
                "center": [0.0, 0.0],
                "plane": "xz",
            },
            "prism": {
                "type": "extrude",
                "shape": "airfoil",
                "axis": "y",
                "min": -0.5,
                "max": 0.5,
            },
        },
        "output": "prism",
    }
    return CADProgram(cfg, {"up": UPPER, "lo": LOWER})


@pytest.mark.parametrize("x", [1e-2, 1e-3, 0.0, -1e-3])
def test_cst_nose_line_sweep_is_lipschitz(x: float) -> None:
    z = torch.linspace(-0.02, 0.02, 4001, dtype=torch.float64)
    points = torch.stack([torch.full_like(z, x), torch.zeros_like(z), z], dim=-1)
    with torch.no_grad():
        values = _extruded_airfoil().get_shape("prism")(points)[0]
    slope = (values[1:] - values[:-1]).abs() / (z[1] - z[0])
    assert slope.max() < 1.0 + 1e-3


# ---------------------------------------------------------------------------
# Bezier surface (bezier_surface_twisted example)
# ---------------------------------------------------------------------------


def _twisted() -> tuple[CADProgram, dict]:
    cfg = yaml.safe_load((EXAMPLES / "bezier_surface_twisted.yaml").read_text())
    return CADProgram(cfg, {}), cfg


def _twisted_net() -> Tensor:
    prog, _ = _twisted()
    nets = []
    original = surface._closest_uv

    def spy(query: Tensor, net: Tensor, *args, **kwargs):
        nets.append(net)
        return original(query, net, *args, **kwargs)

    surface._closest_uv = spy
    try:
        prog.get_shape("twisted")(torch.zeros(1, 3, dtype=torch.float64))
    finally:
        surface._closest_uv = original
    return nets[0]


def _surface_reference_distance(
    query: Tensor, net: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Dense reference on the search domain [1e-3, 1 - 1e-3]^2: 128 x 128 samples, then 5 zooms of 33 x 33 samples
    into the box of the best sample's neighbors (parameter step 1/127/16^5 ~ 7e-9)."""
    eps = 1e-3
    lo_u = torch.full(query.shape[:2], eps, dtype=query.dtype)
    lo_v, hi_u, hi_v = (
        lo_u.clone(),
        torch.full_like(lo_u, 1 - eps),
        torch.full_like(lo_u, 1 - eps),
    )
    for n in (128, 33, 33, 33, 33, 33):
        frac = torch.linspace(0.0, 1.0, n, dtype=query.dtype)
        fu, fv = torch.meshgrid(frac, frac, indexing="ij")
        u = lo_u.unsqueeze(-1) + fu.reshape(-1) * (hi_u - lo_u).unsqueeze(
            -1
        )  # [1, N, G]
        v = lo_v.unsqueeze(-1) + fv.reshape(-1) * (hi_v - lo_v).unsqueeze(-1)
        points = surface._eval_surface(net, u.reshape(1, -1), v.reshape(1, -1)).reshape(
            *u.shape, 3
        )
        dist_sq = ((points - query.unsqueeze(2)) ** 2).sum(-1)
        best = dist_sq.argmin(-1, keepdim=True)
        step_u, step_v = (hi_u - lo_u) / (n - 1), (hi_v - lo_v) / (n - 1)
        bu, bv = u.gather(-1, best).squeeze(-1), v.gather(-1, best).squeeze(-1)
        lo_u, hi_u = (bu - step_u).clamp(min=eps), (bu + step_u).clamp(max=1 - eps)
        lo_v, hi_v = (bv - step_v).clamp(min=eps), (bv + step_v).clamp(max=1 - eps)
    return dist_sq.gather(-1, best).squeeze(-1).sqrt(), bu, bv


def test_bezier_surface_distance_matches_reference() -> None:
    """Interior closest points, with 20 Gauss-Newton steps: the default 4 steps are not converged (up to ~4e-4 off),
    and on the patch edges the u = 0 edge curve is not the u = 1e-3 domain edge (~6e-5 off, both pre-existing)."""
    net = _twisted_net()
    gen = torch.Generator().manual_seed(0)
    query = (torch.rand(1, 4000, 3, generator=gen, dtype=torch.float64) - 0.5) * 5.0
    u, v = surface._closest_uv(query, net, n_newton=20)
    found = (surface._eval_surface(net, u, v) - query).norm(dim=-1)
    # 250 queries at a time: the 128 x 128 samples of all 4000 at once run a CI machine out of memory
    chunks = [_surface_reference_distance(q, net) for q in query.split(250, dim=1)]
    reference, ref_u, ref_v = (torch.cat(parts, dim=1) for parts in zip(*chunks))
    interior = (ref_u > 0.01) & (ref_u < 0.99) & (ref_v > 0.01) & (ref_v < 0.99)
    assert interior.sum() > 1000
    assert (found - reference)[interior].abs().max() < 1e-6


def test_bezier_surface_is_lipschitz_near_surface() -> None:
    """Near the patch (closest distance < 0.05) the field changes no faster than the distance. Farther out, past
    the open edges, the tangent-plane value is not a distance and is not checked."""
    prog, cfg = _twisted()
    shape = prog.get_shape("twisted")
    net = _twisted_net()
    bounds = cfg["bounds"]
    lo = torch.tensor(
        [bounds["x"][0], bounds["y"][0], bounds["z"][0]], dtype=torch.float64
    )
    hi = torch.tensor(
        [bounds["x"][1], bounds["y"][1], bounds["z"][1]], dtype=torch.float64
    )
    gen = torch.Generator().manual_seed(0)
    p = lo + torch.rand(200_000, 3, generator=gen, dtype=torch.float64) * (hi - lo)
    direction = torch.nn.functional.normalize(
        torch.randn(200_000, 3, generator=gen, dtype=torch.float64), dim=-1
    )
    h = 1e-4
    ratios, dists = [], []
    # 50,000 points at a time: all at once take about 6 GB, close to what a CI machine has
    for p_part, dir_part in zip(p.split(50_000), direction.split(50_000)):
        with torch.no_grad():
            vp, vq = shape(p_part)[0], shape(p_part + h * dir_part)[0]
            query = p_part.unsqueeze(0)
            u, v = surface._closest_uv(query, net)
            dists.append((surface._eval_surface(net, u, v) - query).norm(dim=-1)[0])
        ratios.append((vq - vp).abs() / h)
    ratio, dist = torch.cat(ratios), torch.cat(dists)
    near = dist < 0.05
    assert near.sum() > 1000
    assert ratio[near].max() < 1.0 + 1e-3
