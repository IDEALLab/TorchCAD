"""
Kulfan CST airfoil 2D SDF primitive.

cst_airfoil_2d: 2D signed distance to a closed airfoil contour parameterized
by the Kulfan Class-Shape Transformation with the leading-edge-modification
(LEM) extension. Matches the formulation used by NeuralFoil and AeroSandbox.

In the local 2D frame the leading edge sits at the origin and the chord
runs along the negative chord-axis direction toward the trailing edge.
This matches the standard aerospace convention where +x (the chord axis)
is the direction of flight: airflow approaches the LE in -x and travels
over the body toward the TE in further -x. Internally the curve uses a
chord parameter t in [0, 1] with t=0 at LE and t=1 at TE; queries are
mapped via t = -(world_chord - center_chord). Upper and lower surfaces are:

    C(t) = t^0.5 * (1 - t)^1
    S(t; w) = sum_i  binomial(N, i) * w_i * t^i * (1 - t)^(N - i)
    LEM(t) = leading_edge_weight * t * (1 - t)^(N + 0.5)

    y_upper(t) = C(t) * S(t; upper_weights) + 0.5 * te_thickness * t + LEM(t)
    y_lower(t) = C(t) * S(t; lower_weights) - 0.5 * te_thickness * t + LEM(t)

The 18 parameters per airfoil are: 8 upper Bernstein weights, 8 lower
Bernstein weights, 1 leading_edge_weight (LEM amplitude), 1 te_thickness.

The SDF is computed exactly via closest-point search on the parametric
upper and lower curves, plus closed-form distance to the trailing-edge
segment connecting (1, +te/2) and (1, -te/2). The inside test uses
chordwise containment between the two y(x) curves.

Closest-point search runs in s = sqrt(t): each surface is the curve
Gamma(s) = (s^2, y(s^2)) for s in [0, 1], and C(s^2) = s * (1 - s^2) has no
square root, so Gamma is smooth with finite speed at the nose (s = 0). The
search seeds Newton on (Gamma(s) - p) . Gamma'(s) = 0 at the local minima of
64 samples uniform in s, 5 iterations, each candidate kept in its bracket.
Parameter gradients flow via Danskin's envelope theorem: Newton runs in
no_grad, then the final distance is re-evaluated with the params on the
autograd tape.
"""

import torch
from torch import Tensor

from torchcad.loader import loadable_shape

from ...core import Shape
from ...stdlib.closest import local_minima_1d, pick_closest
from ...utils import get_batch_size, validate_tensor
from ...utils.iteration import fixed_iterations

# Plane configurations: (chord_axis_idx, thick_axis_idx)
# Chord is always along the first listed axis, LE in +chord direction is t=0.
AIRFOIL_PLANES = {
    "xy": (0, 1),
    "xz": (0, 2),
    "yz": (1, 2),
}

# CST order is fixed at 7 (8 Bernstein weights per surface) to match
# NeuralFoil's input layer. Class function exponents are also fixed.
_BERNSTEIN_ORDER = 7
_N_WEIGHTS = _BERNSTEIN_ORDER + 1
_N1 = 0.5
_N2 = 1.0

# Numerical floor for t to avoid singular derivatives at the curve endpoints.
# Must be > fp32 precision near 1.0 (~1.19e-7) so that (1 - _T_EPS) is
# distinguishable from 1.0 when stored in fp32; otherwise (1-t)^k underflows
# and dbern propagates NaN through factor_right = (N-i) / (1-t).
_T_EPS = 1e-6

# Number of warm-start samples (uniform in s = sqrt(t)) for closest-point search.
# Higher count costs amortized FLOPs per geometry (one curve eval per sample,
# shared across all queries). For thick airfoils (e.g., NACA 0024) the LE
# region needs dense sampling because curvature is high there.
_N_WARMUP_SAMPLES = 64

# Number of Newton iterations after warm-start.
_N_NEWTON_ITERS = 5

# Default query-dimension chunk size for the varying (per-query) closest-point
# search. The lofted-wing path samples every query's own curve at
# _N_WARMUP_SAMPLES points, transiently materializing several
# [B, N, _N_WARMUP_SAMPLES, _N_WEIGHTS] fp32 tensors inside _evaluate_y. That
# scales linearly with the query count N and blows up memory at large N. The
# search is fully detached (Danskin: gradients flow only through the on-tape
# re-evaluation), and every query is independent, so processing N in chunks and
# concatenating is bit-identical while bounding peak memory (tests may monkeypatch it).
CST_CHUNK = 131072

# Below this distance a point is on the airfoil: the SDF there returns the largest face field, whose gradient is
# the unit normal (the closest-point distance sqrt(dx^2 + dy^2 + 1e-30) has a zero gradient on the surface).
_SURFACE_EPS = 1e-12


class CstShape(Shape):
    """Shape with extra field."""

    cst_params: dict[str, Tensor]


def _make_cosine_grid(n: int, device, dtype) -> Tensor:
    """Return [n] cosine-spaced grid on [_T_EPS, 1 - _T_EPS]."""
    k = torch.arange(n, device=device, dtype=dtype)
    raw = 0.5 * (1.0 - torch.cos(torch.pi * k / (n - 1)))
    return raw.clamp(_T_EPS, 1.0 - _T_EPS)


def _make_search_grid(n: int, device, dtype) -> Tensor:
    """Return [n] warm-start grid uniform in s = sqrt(t) on [0, 1] (t = s^2 is dense at the nose)."""
    return torch.linspace(0.0, 1.0, n, device=device, dtype=dtype)


def _bernstein_coeffs(device, dtype) -> Tensor:
    """Return [_N_WEIGHTS] binomial coefficients C(N, i) for i=0..N."""
    i = torch.arange(_N_WEIGHTS, device=device, dtype=dtype)
    log_n_fact = torch.lgamma(
        torch.tensor(_BERNSTEIN_ORDER + 1.0, device=device, dtype=dtype)
    )
    return torch.exp(log_n_fact - torch.lgamma(i + 1.0) - torch.lgamma(_N_WEIGHTS - i))


def _section_grids(device) -> dict[torch.dtype, tuple[Tensor, Tensor]]:
    """Per float type the Bernstein coefficients and the warm-up search grid: the closest point search runs in the
    points' float type (float64 points: a float64 search), built once at shape build, not per call."""
    dtypes = [torch.float32]
    if torch.device(device).type != "mps":  # MPS has no float64
        dtypes.append(torch.float64)
    return {
        dtype: (
            _bernstein_coeffs(device, dtype),
            _make_search_grid(_N_WARMUP_SAMPLES, device, dtype),
        )
        for dtype in dtypes
    }


def _evaluate_y(
    t: Tensor,
    weights: Tensor,
    le_w: Tensor,
    te: Tensor,
    sign_te: float,
    binom: Tensor,
    need_dy: bool = True,
) -> tuple[Tensor, Tensor | None]:
    """Evaluate y(t) and (optionally) dy/dt for one CST surface.

    Shape-generic in the query/sample axes: ``t`` may carry any leading shape
    ``*S`` (e.g. [B, M] shared-curve samples, or [B, N, M] per-query samples).
    ``weights`` must broadcast against ``t.shape + (_N_WEIGHTS,)`` and ``le_w``
    / ``te`` against ``t.shape``. Callers therefore add the trailing
    ``_N_WEIGHTS`` axis themselves (e.g. ``weights.unsqueeze(-2)`` for a curve
    shared across queries).

    Args:
        t: [*S] curve parameter values, expected to lie in (0, 1).
        weights: [*S_b, _N_WEIGHTS] Bernstein weights, broadcastable to
            t.shape + (_N_WEIGHTS,).
        le_w: leading-edge-modification amplitude, broadcastable to t.shape.
        te: trailing-edge thickness, broadcastable to t.shape.
        sign_te: +1.0 for upper surface, -1.0 for lower surface.
        binom: [_N_WEIGHTS] cached binomial coefficients C(N, i).
        need_dy: if False, skip the derivative half entirely and return
            ``dy = None``. The warm-start argmin only compares y-values, so it
            passes ``need_dy=False`` to halve the transient compute/memory of the
            [B, N, M] per-query sampling. Newton iterations still need dy and
            keep the default. Skipping an unused branch is bit-identical for y.

    Returns:
        y: [*S]
        dy_dt: [*S] if ``need_dy`` else ``None``.
    """
    t_clamped = t.clamp(_T_EPS, 1.0 - _T_EPS)
    one_minus_t = 1.0 - t_clamped

    # Bernstein basis B_{N,i}(t) = C(N,i) * t^i * (1-t)^{N-i}
    # Shapes: t.shape + (_N_WEIGHTS,)
    i = torch.arange(_N_WEIGHTS, device=t.device, dtype=t.dtype)
    t_e = t_clamped.unsqueeze(-1)
    omt_e = one_minus_t.unsqueeze(-1)
    ti = t_e.pow(i)
    omti = omt_e.pow(_BERNSTEIN_ORDER - i)
    bern = binom * ti * omti

    # weights already carries the trailing _N_WEIGHTS axis broadcastable to bern.
    s = (bern * weights).sum(-1)  # [*S]

    if not need_dy:
        # Warm-start argmin only compares y-values (under no_grad), so skip the
        # entire derivative half. y is computed with the same ops as below, so
        # the argmin selection is bit-identical. Newton keeps need_dy=True.
        lem_pow = _BERNSTEIN_ORDER + 0.5
        c = t_clamped.pow(_N1) * one_minus_t.pow(_N2)
        main = c * s
        lem = le_w * t_clamped * one_minus_t.pow(lem_pow)
        te_term = sign_te * 0.5 * te * t_clamped
        return main + lem + te_term, None

    # dB_{N,i}/dt = (i/t) * B - ((N-i)/(1-t)) * B
    factor_left = i / t_e
    factor_right = (_BERNSTEIN_ORDER - i) / omt_e
    dbern = bern * (factor_left - factor_right)
    s_prime = (dbern * weights).sum(-1)  # [*S]

    # Class function C(t) = t^{N1} * (1-t)^{N2}
    c = t_clamped.pow(_N1) * one_minus_t.pow(_N2)
    # dC/dt = N1 * t^{N1-1} * (1-t)^{N2} - N2 * t^{N1} * (1-t)^{N2-1}
    c_prime = _N1 * t_clamped.pow(_N1 - 1.0) * one_minus_t.pow(
        _N2
    ) - _N2 * t_clamped.pow(_N1) * one_minus_t.pow(_N2 - 1.0)

    main = c * s
    main_prime = c_prime * s + c * s_prime

    # LEM term: le_w * t * (1 - t)^{N + 0.5}
    lem_pow = _BERNSTEIN_ORDER + 0.5
    lem = le_w * t_clamped * one_minus_t.pow(lem_pow)
    # d/dt[t * (1-t)^p] = (1-t)^p - t * p * (1-t)^{p-1}
    lem_prime = le_w * (
        one_minus_t.pow(lem_pow) - t_clamped * lem_pow * one_minus_t.pow(lem_pow - 1.0)
    )

    # TE thickness term: sign_te * 0.5 * te * t
    te_term = sign_te * 0.5 * te * t_clamped
    te_term_prime = sign_te * 0.5 * te

    y = main + lem + te_term
    dy = main_prime + lem_prime + te_term_prime
    return y, dy


def _evaluate_y_s(
    s: Tensor,
    weights: Tensor,
    le_w: Tensor,
    te: Tensor,
    sign_te: float,
    binom: Tensor,
    need_dy: bool = True,
) -> tuple[Tensor, Tensor | None]:
    """Evaluate y and dy/ds of one CST surface at t = s^2, for s in [0, 1].

    Same y as _evaluate_y at t = s^2, written without sqrt(t) (C = s * (1 - s^2)), so it is smooth on all of
    [0, 1]: no clamp. Powers are products, so double backward is finite at s = 0 and s = 1. Broadcasting as in
    _evaluate_y.

    Returns:
        y: [*S]
        dy_ds: [*S] if ``need_dy`` else ``None``.
    """
    u = s * s  # t
    v = 1.0 - u  # 1 - t
    u_pow = [torch.ones_like(s)]
    v_pow = [torch.ones_like(s)]
    for _ in range(_BERNSTEIN_ORDER):
        u_pow.append(u_pow[-1] * u)
        v_pow.append(v_pow[-1] * v)
    bern = binom * torch.stack(
        [u_pow[i] * v_pow[_BERNSTEIN_ORDER - i] for i in range(_N_WEIGHTS)], dim=-1
    )
    shape_fn = (bern * weights).sum(-1)  # S(t)
    lem_pow = _BERNSTEIN_ORDER + 0.5
    y = s * v * shape_fn + le_w * u * v.pow(lem_pow) + sign_te * 0.5 * te * u
    if not need_dy:
        return y, None

    # dS/dt = sum_i w_i dB_i/dt, dB_i/dt = C(N, i) (i t^(i-1) (1-t)^(N-i) - (N-i) t^i (1-t)^(N-i-1)): products,
    # no division by t or 1 - t. 8 terms like S itself (the compiler lowers 8-term sums, not 7).
    zero = torch.zeros_like(s)
    dbern = binom * torch.stack(
        [
            (i * u_pow[i - 1] * v_pow[_BERNSTEIN_ORDER - i] if i > 0 else zero)
            - (
                (_BERNSTEIN_ORDER - i) * u_pow[i] * v_pow[_BERNSTEIN_ORDER - i - 1]
                if i < _BERNSTEIN_ORDER
                else zero
            )
            for i in range(_N_WEIGHTS)
        ],
        dim=-1,
    )
    shape_fn_dt = (dbern * weights).sum(-1)
    main_ds = (1.0 - 3.0 * u) * shape_fn + 2.0 * u * v * shape_fn_dt
    lem_ds = le_w * 2.0 * s * v.pow(lem_pow - 1.0) * (v - lem_pow * u)
    te_ds = sign_te * te * s
    return y, main_ds + lem_ds + te_ds


def _newton_closest_point(
    p_chord: Tensor,
    p_thick: Tensor,
    weights: Tensor,
    le_w: Tensor,
    te: Tensor,
    sign_te: float,
    binom: Tensor,
    s_grid: Tensor,
) -> Tensor:
    """Find s* in [0, 1] minimizing ||(s^2, y(s)) - (p_chord, p_thick)||.

    Seeds Newton at the k best local minima of the s-grid samples (see
    torchcad/stdlib/closest.py), keeps each candidate in its bracket, and
    returns the closest one. Returns s_star with shape [B, N], detached.
    """
    n_batch = p_chord.shape[0]
    s_grid_b = s_grid.unsqueeze(0).expand(n_batch, -1)  # [B, M]
    with torch.no_grad():
        w_d = weights.detach()
        le_d = le_w.detach()
        te_d = te.detach()
        y_samples, _ = _evaluate_y_s(
            s_grid_b, w_d.unsqueeze(-2), le_d, te_d, sign_te, binom, need_dy=False
        )
        # Distance from each query to each sample point on curve.
        # p_chord: [B, N], s_grid_b: [B, M] -> dx: [B, N, M]
        dx = p_chord.unsqueeze(-1) - (s_grid_b * s_grid_b).unsqueeze(-2)
        dy = p_thick.unsqueeze(-1) - y_samples.unsqueeze(-2)
        s, s_lo, s_hi = local_minima_1d(dx * dx + dy * dy, s_grid)  # [B, N, k]

        # Curve params and queries against the candidate axis k.
        w_k = w_d.unsqueeze(-2).unsqueeze(-2)  # [B, 1, 1, _N_WEIGHTS]
        le_k = le_d.unsqueeze(-1)  # [B, 1, 1]
        te_k = te_d.unsqueeze(-1)  # [B, 1, 1]
        p_chord_k = p_chord.unsqueeze(-1)  # [B, N, 1]
        p_thick_k = p_thick.unsqueeze(-1)  # [B, N, 1]
        s = _newton_in_brackets(
            s, s_lo, s_hi, p_chord_k, p_thick_k, w_k, le_k, te_k, sign_te, binom
        )
        y_s, _ = _evaluate_y_s(s, w_k, le_k, te_k, sign_te, binom, need_dy=False)
        (s,) = pick_closest((s * s - p_chord_k) ** 2 + (y_s - p_thick_k) ** 2, s)
    return s.detach()


def _newton_in_brackets(
    s: Tensor,
    s_lo: Tensor,
    s_hi: Tensor,
    p_chord: Tensor,
    p_thick: Tensor,
    weights: Tensor,
    le_w: Tensor,
    te: Tensor,
    sign_te: float,
    binom: Tensor,
) -> Tensor:
    """Newton on f(s) = (s^2 - p_x) * 2s + (y(s) - p_y) * y'(s) = 0, each candidate clamped to its bracket.

    Args:
        s, s_lo, s_hi: [B, N, k] seeds and brackets.
        p_chord, p_thick: [B, N, 1] queries.
        weights, le_w, te: curve params broadcastable against t (weights with a trailing _N_WEIGHTS axis).

    Returns:
        [B, N, k] refined candidates (no grad).
    """

    def newton_step(s: Tensor) -> tuple[Tensor]:
        with torch.enable_grad():
            s_g = s.detach().requires_grad_(True)
            y_s, dy_ds = _evaluate_y_s(s_g, weights, le_w, te, sign_te, binom)
            assert dy_ds is not None  # need_dy defaults True
            f = (s_g * s_g - p_chord) * 2.0 * s_g + (y_s - p_thick) * dy_ds
            (f_prime,) = torch.autograd.grad(f.sum(), s_g, create_graph=False)
        # Where the distance is not convex (f' <= 0), Newton heads for a maximum: take the Gauss-Newton step
        # (f' -> |Gamma'|^2 > 0) instead, which always goes downhill.
        speed_sq = 4.0 * s * s + dy_ds.detach() ** 2
        safe_fp = torch.where(f_prime > 1e-12, f_prime, speed_sq + 1e-12)
        return (torch.clamp(s - f.detach() / safe_fp, s_lo, s_hi),)

    # no Python if / early stop in newton_step: the compiler repeats one traced step
    (s,) = fixed_iterations(newton_step, (s,), _N_NEWTON_ITERS)
    return s


def _surface_distance(
    p_chord: Tensor,
    p_thick: Tensor,
    weights: Tensor,
    le_w: Tensor,
    te: Tensor,
    sign_te: float,
    binom: Tensor,
    s_grid: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Return (distance, y_at_p_chord, face) for one CST surface.

    distance is the closest-point Euclidean distance from p to the surface.
    y_at_p_chord is the surface y evaluated at t = clamp(p_chord, 0, 1);
    used by the caller for the chordwise inside test. face: see _surface_face.
    """
    s_star = _newton_closest_point(
        p_chord, p_thick, weights, le_w, te, sign_te, binom, s_grid
    )
    # Re-evaluate with params on the autograd tape so gradients flow.
    y_star, dy_ds = _evaluate_y_s(
        s_star, weights.unsqueeze(-2), le_w, te, sign_te, binom
    )
    dx = p_chord - s_star * s_star
    dy = p_thick - y_star
    dist = torch.sqrt(dx * dx + dy * dy + 1e-30)

    # Surface y at the query x, for the inside test only (no gradient in p: sqrt has none at 0).
    s_at_px = p_chord.detach().clamp(0.0, 1.0).sqrt()
    y_at_px, _ = _evaluate_y_s(
        s_at_px, weights.unsqueeze(-2), le_w, te, sign_te, binom, need_dy=False
    )
    assert dy_ds is not None  # need_dy defaults True
    return dist, y_at_px, _surface_face(dx, dy, 2.0 * s_star, dy_ds, sign_te)


def _te_segment_distance(p_chord: Tensor, p_thick: Tensor, te: Tensor) -> Tensor:
    """Closed-form distance to the vertical TE segment.

    Segment endpoints: (1, +te/2) and (1, -te/2).
    Collapses to a point at (1, 0) when te = 0.
    """
    half_te = 0.5 * te  # [B, 1]
    y_clamped = p_thick.clamp(min=-half_te, max=half_te)  # broadcasts over query dim
    dx = p_chord - 1.0
    dy = p_thick - y_clamped
    return torch.sqrt(dx * dx + dy * dy + 1e-30)


def _surface_face(
    dx: Tensor, dy: Tensor, dx_ds: Tensor, dy_ds: Tensor, sign_te: float
) -> Tensor:
    """Face field of one CST surface: signed distance to its tangent line at the closest point, > 0 outside.

    (p - Gamma(s*)) . n(s*), n the outward unit normal (upper: (-y', x'), lower: (y', -x'), normalized; ' = d/ds,
    x' = 2s >= 0, so at the nose s* = 0 it points forward). Where s* is inside the curve, p - Gamma(s*) is along n,
    so this is +-distance. At an end it is the distance to the end's tangent line: the surface continued straight.
    Its gradient in p is n (s* is detached), never 0.

    Args:
        dx, dy: [B, N] p - Gamma(s*) in the curve frame.
        dx_ds, dy_ds: [B, N] tangent Gamma'(s*).
        sign_te: +1.0 upper, -1.0 lower.
    """
    norm = torch.sqrt(dx_ds * dx_ds + dy_ds * dy_ds + 1e-30)
    return sign_te * (dy * dx_ds - dy_ds * dx) / norm


def _te_face(p_chord: Tensor) -> Tensor:
    """Face field of the trailing edge: signed distance to its line chord = 1, > 0 aft. With te_thickness 0 the
    segment is a point, and this face owns no point of the surface (it is 0 only on the trailing-edge line)."""
    return p_chord - 1.0


def _signed(parts: dict[str, Tensor]) -> Tensor:
    """The airfoil SDF from its parts (see cst_parts_varying): sign * closest distance, and on the surface (distance
    below _SURFACE_EPS) the largest face field, whose gradient is the outward normal."""
    dist = torch.minimum(
        torch.minimum(parts["d_upper"], parts["d_lower"]), parts["d_te"]
    )
    inside = (
        (parts["p_chord"] >= 0.0)
        & (parts["p_chord"] <= 1.0)
        & (parts["p_thick"] <= parts["y_upper"])
        & (parts["p_thick"] >= parts["y_lower"])
    )
    sign = torch.where(inside, -torch.ones_like(dist), torch.ones_like(dist))
    on_surface = torch.maximum(
        torch.maximum(parts["upper"], parts["lower"]), parts["te"]
    )
    return torch.where(dist < _SURFACE_EPS, on_surface, sign * dist)


# ---------------------------------------------------------------------------
# Per-query (varying-weight) CST distance.
#
# cst_airfoil_2d shares ONE curve across all N query points, so it samples the
# curve at [B, M] once. A morphing airfoil (e.g. a wing whose CST weights blend
# from root to tip) gives every query point its OWN curve, so the warm-start
# samples become [B, N, M]. These drivers mirror _newton_closest_point /
# _surface_distance but with a per-query weight axis; all the CST math itself
# (Bernstein, class function, LEM, TE term, derivatives) is reused from
# _evaluate_y_s, so only the search bookkeeping differs.
# ---------------------------------------------------------------------------


def _newton_closest_point_varying(
    p_chord: Tensor,
    p_thick: Tensor,
    weights: Tensor,
    le_w: Tensor,
    te: Tensor,
    sign_te: float,
    binom: Tensor,
    s_grid: Tensor,
) -> Tensor:
    """Per-query variant of :func:`_newton_closest_point`.

    Chunks the query dimension N so the transient warm-start memory stays
    bounded regardless of N (see :data:`CST_CHUNK`). Every query is
    independent, so slicing over N and concatenating is bit-identical to the
    unchunked computation. Only loops when N exceeds the chunk size, so the
    common small-N case has zero overhead.

    Args:
        p_chord, p_thick: [B, N] query coords in the curve frame.
        weights: [B, N, _N_WEIGHTS] per-query Bernstein weights.
        le_w, te: [B, N, 1] per-query LEM amplitude / TE thickness.
        binom: [_N_WEIGHTS] cached binomial coefficients.
        s_grid: [M] warm-start grid in s (see _make_search_grid).

    Returns:
        s_star [B, N], detached.
    """
    n = p_chord.shape[1]
    chunk = CST_CHUNK
    if n <= chunk:
        return _newton_closest_point_varying_single_chunk(
            p_chord, p_thick, weights, le_w, te, sign_te, binom, s_grid
        )
    parts = []
    for start in range(0, n, chunk):
        stop = start + chunk
        parts.append(
            _newton_closest_point_varying_single_chunk(
                p_chord[:, start:stop],
                p_thick[:, start:stop],
                weights[:, start:stop],
                le_w[:, start:stop],
                te[:, start:stop],
                sign_te,
                binom,
                s_grid,
            )
        )
    return torch.cat(parts, dim=1)


def _newton_closest_point_varying_single_chunk(
    p_chord: Tensor,
    p_thick: Tensor,
    weights: Tensor,
    le_w: Tensor,
    te: Tensor,
    sign_te: float,
    binom: Tensor,
    s_grid: Tensor,
) -> Tensor:
    """Single-chunk core of :func:`_newton_closest_point_varying`.

    Same arguments and return contract, but operates on one query chunk without
    further splitting. Kept separate so the outer function can bound peak memory
    by iterating over query sub-ranges.

    Returns:
        s_star [B, N], detached.
    """
    b, n = p_chord.shape
    s_samples = s_grid.reshape(1, 1, -1).expand(b, n, -1)  # [B, N, M]
    with torch.no_grad():
        w_curve = weights.detach().unsqueeze(-2)  # [B, N, 1, _N_WEIGHTS]
        le_curve = le_w.detach()  # [B, N, 1]
        te_curve = te.detach()  # [B, N, 1]
        y_samples, _ = _evaluate_y_s(
            s_samples, w_curve, le_curve, te_curve, sign_te, binom, need_dy=False
        )  # [B, N, M]
        dx = p_chord.unsqueeze(-1) - s_samples * s_samples
        dy = p_thick.unsqueeze(-1) - y_samples
        s, s_lo, s_hi = local_minima_1d(dx * dx + dy * dy, s_grid)  # [B, N, k]

        # The sample-axis curve params broadcast against the candidate axis k too.
        w_k, le_k, te_k = w_curve, le_curve, te_curve
        p_chord_k = p_chord.unsqueeze(-1)  # [B, N, 1]
        p_thick_k = p_thick.unsqueeze(-1)  # [B, N, 1]
        s = _newton_in_brackets(
            s, s_lo, s_hi, p_chord_k, p_thick_k, w_k, le_k, te_k, sign_te, binom
        )
        y_s, _ = _evaluate_y_s(s, w_k, le_k, te_k, sign_te, binom, need_dy=False)
        (s,) = pick_closest((s * s - p_chord_k) ** 2 + (y_s - p_thick_k) ** 2, s)
    return s.detach()


def _surface_distance_varying(
    p_chord: Tensor,
    p_thick: Tensor,
    weights: Tensor,
    le_w: Tensor,
    te: Tensor,
    sign_te: float,
    binom: Tensor,
    s_grid: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """Per-query variant of :func:`_surface_distance`.

    weights [B, N, _N_WEIGHTS], le_w/te [B, N, 1]. Returns (distance, y_at_px,
    face), all [B, N].
    """
    s_star = _newton_closest_point_varying(
        p_chord, p_thick, weights, le_w, te, sign_te, binom, s_grid
    )
    le_pt = le_w.squeeze(-1)
    te_pt = te.squeeze(-1)
    y_star, dy_ds = _evaluate_y_s(s_star, weights, le_pt, te_pt, sign_te, binom)
    dx = p_chord - s_star * s_star
    dy = p_thick - y_star
    dist = torch.sqrt(dx * dx + dy * dy + 1e-30)

    s_at_px = p_chord.detach().clamp(0.0, 1.0).sqrt()  # inside test only
    y_at_px, _ = _evaluate_y_s(
        s_at_px, weights, le_pt, te_pt, sign_te, binom, need_dy=False
    )
    assert dy_ds is not None  # need_dy defaults True
    return dist, y_at_px, _surface_face(dx, dy, 2.0 * s_star, dy_ds, sign_te)


def cst_signed_distance_varying(
    p_chord: Tensor,
    p_thick: Tensor,
    upper_weights: Tensor,
    lower_weights: Tensor,
    le_w: Tensor,
    te: Tensor,
    binom: Tensor,
    s_grid: Tensor,
) -> Tensor:
    """Signed distance to a CST airfoil whose 18 params vary per query point.

    Mirrors :func:`cst_airfoil_2d`'s surface/TE combine and inside test, but
    every query point carries its own blended CST parameters -- the building
    block for a wing that morphs from a root airfoil to a tip airfoil along the
    span. Inputs are already in the unit-chord curve frame (t in [0, 1] from the
    LE along the chord; thickness on the second axis).

    Args:
        p_chord, p_thick: [B, N] query coords in the curve frame.
        upper_weights, lower_weights: [B, N, _N_WEIGHTS] per-query weights.
        le_w, te: [B, N, 1] per-query LEM amplitude / TE thickness.
        binom: [_N_WEIGHTS] coefficients from :func:`_bernstein_coeffs`.
        s_grid: [M] warm-start grid from :func:`_make_search_grid`.

    Returns:
        signed distance [B, N] (negative inside the airfoil).
    """
    return _signed(
        cst_parts_varying(
            p_chord, p_thick, upper_weights, lower_weights, le_w, te, binom, s_grid
        )
    )


def cst_parts_varying(
    p_chord: Tensor,
    p_thick: Tensor,
    upper_weights: Tensor,
    lower_weights: Tensor,
    le_w: Tensor,
    te: Tensor,
    binom: Tensor,
    s_grid: Tensor,
) -> dict[str, Tensor]:
    """The parts of :func:`cst_signed_distance_varying`, each [B, N]: the closest distances d_upper, d_lower,
    d_te, the surfaces' y at the query chord (y_upper, y_lower, for the inside test), the query (p_chord, p_thick),
    and the face fields upper, lower, te (> 0 outside; see _surface_face, _te_face). Same arguments.
    """
    d_upper, y_up, f_upper = _surface_distance_varying(
        p_chord, p_thick, upper_weights, le_w, te, +1.0, binom, s_grid
    )
    d_lower, y_lo, f_lower = _surface_distance_varying(
        p_chord, p_thick, lower_weights, le_w, te, -1.0, binom, s_grid
    )
    return {
        "d_upper": d_upper,
        "d_lower": d_lower,
        "d_te": _te_segment_distance(p_chord, p_thick, te.squeeze(-1)),
        "y_upper": y_up,
        "y_lower": y_lo,
        "p_chord": p_chord,
        "p_thick": p_thick,
        "upper": f_upper,
        "lower": f_lower,
        "te": _te_face(p_chord),
    }


@loadable_shape()
def cst_airfoil_2d(
    *,
    upper_weights: Tensor,
    lower_weights: Tensor,
    leading_edge_weight: Tensor,
    te_thickness: Tensor,
    center: Tensor,
    plane: str,
) -> CstShape:
    """
    Create a 2D Kulfan CST airfoil SDF (unit chord, LE at local origin).

    The airfoil is positioned with its leading edge at the local origin and
    the chord running along the *negative* chord-axis direction (so +chord
    is the direction of flight; the TE sits at chord-axis = -1 in unit
    chord). The 18 CST parameters match NeuralFoil's input layer exactly
    (Kulfan 2007/2008, LEM variant). To position, scale, or rotate the
    airfoil, compose with the existing translate / scale / rotate
    operations.

    Args:
        upper_weights: [B, 8] Bernstein weights for the upper surface.
        lower_weights: [B, 8] Bernstein weights for the lower surface.
        leading_edge_weight: [B, 1] LEM amplitude (Kulfan's leading-edge
            modification term). Zero recovers vanilla CST.
        te_thickness: [B, 1] trailing-edge thickness (y/c units). Zero
            gives a sharp cusp TE; positive opens the TE linearly.
        center: [B, 2] in-plane offset applied to the LE position.
            For plane='xy', columns are [x_offset, y_offset].
        plane: One of 'xy', 'xz', 'yz'. Chord runs along the first axis,
            thickness along the second.

    Returns:
        Shape object (2D) with SDF: [N, 3] -> [B, N].

    YAML example::

        airfoil:
          type: cst_airfoil_2d
          upper_weights: [0.17, 0.16, 0.15, 0.16, 0.16, 0.17, 0.16, 0.17]
          lower_weights: [-0.17, -0.16, -0.15, -0.16, -0.16, -0.17, -0.16, -0.17]
          leading_edge_weight: 0.0
          te_thickness: 0.0
          center: [0.0, 0.0]
          plane: xy
    """
    if plane not in AIRFOIL_PLANES:
        raise ValueError(
            f"cst_airfoil_2d() got invalid plane '{plane}'. "
            f"Must be one of: {tuple(AIRFOIL_PLANES.keys())}"
        )

    upper_t = validate_tensor(upper_weights, vec_size=_N_WEIGHTS, name="upper_weights")
    lower_t = validate_tensor(lower_weights, vec_size=_N_WEIGHTS, name="lower_weights")
    le_t = validate_tensor(leading_edge_weight, vec_size=1, name="leading_edge_weight")
    te_t = validate_tensor(te_thickness, vec_size=1, name="te_thickness")
    center_t = validate_tensor(center, vec_size=2, name="center")

    batch_size = get_batch_size(
        upper_t,
        lower_t,
        le_t,
        te_t,
        center_t,
        names=[
            "upper_weights",
            "lower_weights",
            "leading_edge_weight",
            "te_thickness",
            "center",
        ],
    )

    chord_idx, thick_idx = AIRFOIL_PLANES[plane]
    device = upper_t.device
    # the closest point search runs in the points' float type
    grids = _section_grids(device)

    cache: dict[
        str, Tensor
    ] = {}  # the parts of the current call, shared by the airfoil and its faces

    def parts(p: Tensor) -> dict[str, Tensor]:
        """The closest points, distances and face fields at p, computed once per call."""
        if cache.get("points") is p:
            return cache
        # Map query points to the internal curve frame. World +chord_axis is
        # the direction of flight, so the chord runs in -chord_axis from the
        # LE (local origin). Internally we use t in [0, 1] with t=0 at LE
        # and t=1 at TE, so we negate the chord-axis offset here.
        p_chord = -(p[..., chord_idx] - center_t[:, 0:1])  # [B, N]
        p_thick = p[..., thick_idx] - center_t[:, 1:2]  # [B, N]

        d_upper, y_upper_at_px, f_upper = _surface_distance(
            p_chord, p_thick, upper_t, le_t, te_t, +1.0, *grids[p.dtype]
        )
        d_lower, y_lower_at_px, f_lower = _surface_distance(
            p_chord, p_thick, lower_t, le_t, te_t, -1.0, *grids[p.dtype]
        )
        cache.clear()
        cache.update(
            points=p,
            d_upper=d_upper,
            d_lower=d_lower,
            d_te=_te_segment_distance(p_chord, p_thick, te_t),
            y_upper=y_upper_at_px,
            y_lower=y_lower_at_px,
            p_chord=p_chord,
            p_thick=p_thick,
            upper=f_upper,
            lower=f_lower,
            te=_te_face(p_chord),
        )
        return cache

    def face(name: str, label: str) -> Shape:
        """One edge of the airfoil: its face field (> 0 outside), a named child for taps. The airfoil owns
        ownership as the max of its edges (as a rectangle); its value stays the exact SDF."""
        return Shape(
            lambda p: parts(p)[name],
            batch_size=batch_size,
            device=device,
            name=name,
            face=label,
        )

    edges = [face("upper", "free"), face("lower", "free"), face("te", "straight")]

    def sdf_fn(p: Tensor) -> Tensor:
        """Evaluate CST airfoil SDF: [B, N, 3] -> [B, N]."""
        try:
            found = parts(p)
            for edge in edges:  # named calls: recorded as taps (values from the cache)
                edge(p)
            return _signed(found)
        finally:
            cache.clear()  # empty between calls, also after an error: a template signature walks it

    shape = CstShape(sdf_fn, batch_size=batch_size, plane=plane, device=device)
    # Expose the 18 shape-defining CST parameters (not center/plane, which are
    # placement) so morphing consumers like trapezoidal_cst_wing can blend two
    # airfoils in CST space along a span.
    shape.cst_params = {
        "upper_weights": upper_t,
        "lower_weights": lower_t,
        "leading_edge_weight": le_t,
        "te_thickness": te_t,
    }
    return shape
