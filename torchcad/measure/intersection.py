"""Minimum intersection-SDF point between two shapes (static or path-swept).

Provides top-level functions sharing one damped-Newton (Levenberg-Marquardt)
kernel over an N-dimensional state with per-axis bounds:

- ``sdf_intersection_min(shape_a, shape_b, ...)`` — static case, N=3 over (x,y,z).
- ``sdf_intersection_min_along_path(shape_a, shape_b, path, ...)`` — path-swept
  case, N=4 over (x,y,z,t), where ``shape_b`` moves along ``path(t)`` for
  t ∈ [0, 1] and we search for the worst-case overlap configuration jointly in
  position and time.
- ``sdf_containment(body, container, ...)`` — "is ``body`` fully inside
  ``container``", expressed as ``sdf_intersection_min(body, complement(container))``.
  Same kernel, same sign convention read through the containment lens:
  ``value >= 0`` ⟹ contained (clearance to the wall), ``< 0`` ⟹ protrudes by
  ``-value``. Its search box follows the body's pose (see its docstring).

Geometry (both variants):
    f(state) = max(SDF_A(x), SDF_B_at_t(x))  is the SDF of the intersection
    set A ∩ B(t) at the moment given by t.

    - f(state*) < 0  ⟺  overlap exists somewhere along the path; magnitude is
      the deepest mutual penetration over the entire (x, t) domain
    - f(state*) ≥ 0  ⟺  no overlap at any t; value is ≈ half the closest-approach
      gap over the path

Smoothing (why everything uses log-sum-exp):
    Pure ``max`` has a non-smooth kink exactly on the {SDF_A = SDF_B} set —
    which is where x* lives. PyTorch's elementwise-max gradient at a tie is
    zero on each side, so Adam stalls AND the outer gradient w.r.t. shape
    parameters degenerates (only one of the two shapes receives any pull,
    asymmetric switching across the kink).

    Both problems vanish with a smooth-max:
        f_τ(a, b) = τ · log(exp(a/τ) + exp(b/τ))
    Gradient is a sigmoid-weighted blend of ∇a and ∇b — at the kink both
    shapes receive equal pull. We use f_τ for the inner loop AND for the
    envelope-theorem evaluation of ``value``, so the outer gradient stays
    well-behaved when optimizing component positions toward zero overlap.

    Bias: the smooth-max is bias-corrected (the ``τ·log 2`` constant from
    pure log-sum-exp is subtracted out). At a tie the smooth value equals the
    pure max exactly; when one branch dominates it under-estimates by at most
    ``τ·log 2`` (≈ 0.007 for τ=0.01). This is the conservative direction for a
    "no overlap" safety check.

Trust-region step cap:
    Each LM step δ is scaled by ``α = min(1, axis_headroom)`` so that
    ``state + α·δ`` stays inside the per-axis ``[lo, hi]`` box (bounds_min/max
    for xyz, ``[0, 1]`` for t in the path case). This preserves Newton's
    descent direction while never overshooting a boundary — important for the
    path case where worst-t commonly lies at t=0 or t=1.

Gradients:
    Outer gradient w.r.t. shape / path parameters comes from the envelope
    theorem: detach the restart states after the inner solve, then recompute
    f_τ with grad on. The inner Newton loop is not differentiated.

Reduction modes (required ``mode=`` on every entry point):
    The parallel restarts must be reduced to one differentiable value. There is
    no safe silent default, so the caller must choose:

    - ``'hard'``   — value at the hard-argmin witness. Exact depth, but the
      gradient flows through a single point (one binding feature pulled per
      step); multi-axis fits stall on the single-witness subgradient.
    - ``'soft'``   — softmax(``softmin_beta``)-weighted blend over restarts.
      Smooth multi-axis gradient, but the value is biased optimistic
      (``>=`` the true depth), so it under-reports penetration.
    - ``'hybrid'`` — straight-through estimator: the exact ``'hard'`` value
      forward, the ``'soft'`` multi-axis gradient backward. Safe value plus
      informative gradient; forward and backward differ by construction. The
      default choice for optimization.
"""

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from ..core import Shape
from ..transform.paths import CubicBezierPath, LinearPath


@dataclass
class IntersectionResult:
    """Result of static minimum intersection-SDF search.

    Attributes:
        point: [B, 3] x* in world coordinates
        value: [B] signed smooth-max value at x*. Negative ⟹ overlap (-value is
            roughly the deepest mutual penetration); positive ⟹ clear (value is
            roughly half the closest-approach gap, plus a small smoothing bias
            up to ``τ·log 2``).
        converged: [B] bool — final step magnitude fell below tolerance
    """

    point: Tensor
    value: Tensor
    converged: Tensor


@dataclass
class ContainmentResult:
    """Result of a containment search (``sdf_containment``).

    Semantically the penetration of ``body`` past the *wall* of ``container``,
    obtained by intersecting ``body`` with the container's complement. Same
    fields as ``IntersectionResult``, read through the containment lens:

    Attributes:
        point: [B, 3] witness x* — the deepest point of ``body`` outside the
            container (protrusion case) or its closest approach to the wall
            from inside (contained case).
        value: [B] signed clearance. ``>= 0`` ⟹ ``body`` is fully inside
            ``container`` (value is roughly the smallest gap to the wall);
            ``< 0`` ⟹ ``body`` pokes out, by roughly ``-value``.
        converged: [B] bool — final step magnitude fell below tolerance.
    """

    point: Tensor
    value: Tensor
    converged: Tensor


@dataclass
class IntersectionPathResult:
    """Result of path-swept minimum intersection-SDF search.

    Same semantics as ``IntersectionResult`` plus the worst-case path parameter.

    Attributes:
        point: [B, 3] x* in world coordinates at the worst-case moment
        t: [B] worst-case path parameter in [0, 1]
        value: [B] signed smooth-max value at (x*, t*)
        converged: [B] bool — final step magnitude fell below tolerance
    """

    point: Tensor
    t: Tensor
    value: Tensor
    converged: Tensor


@dataclass
class SequenceIntersectionResult:
    """Worst-case overlap of one swept body against each static in a sequence.

    Batched over the static bodies: entry ``i`` is the worst-case overlap of the
    active (swept) body against ``bodies[i]``, where each static has already been
    posed at its position in the disassembly sequence. The result is left
    unaggregated so the caller chooses the reduction (the GUI takes the deepest;
    a training loss may take a soft-min or hinge-sum).

    Attributes:
        bodies: length-N static body names, in batch order.
        point: [N, 3] x* per static at its worst-case moment.
        t: [N] worst-case path parameter per static.
        value: [N] signed smooth-max value (negative ⟹ overlap).
        converged: [N] bool — final step magnitude fell below tolerance.
    """

    bodies: list[str]
    point: Tensor
    t: Tensor
    value: Tensor
    converged: Tensor

    def worst(self) -> tuple[str, float, float, Tensor]:
        """Deepest overlap across all statics as ``(body, value, t, point)``."""
        if not self.bodies:
            raise ValueError("worst() called on an empty result (no statics).")
        i = int(self.value.argmin().item())
        return (
            self.bodies[i],
            float(self.value[i].item()),
            float(self.t[i].item()),
            self.point[i].detach(),
        )


# ---------------------------------------------------------------------------
# Shared smooth-max and N-dim Newton kernel
# ---------------------------------------------------------------------------


def _smooth_max(a: Tensor, b: Tensor, tau: float) -> Tensor:
    """Bias-corrected smooth-max via log-sum-exp.

    Returns ``τ · log((exp(a/τ) + exp(b/τ)) / 2)``. The ``/2`` subtracts the
    ``τ·log 2`` constant that pure log-sum-exp introduces at ties — so for
    equal inputs ``a = b = v`` this returns exactly ``v`` instead of
    ``v + τ·log 2``.
    """
    stacked = torch.stack([a, b], dim=-1) / tau
    return tau * (torch.logsumexp(stacked, dim=-1) - math.log(2.0))


_MODE_ERR = (
    "sdf_intersection_min* requires an explicit mode= (no default). It selects how the "
    "per-restart penetration depths are reduced to one differentiable value:\n"
    "  'hard'   : exact deepest penetration at the argmin witness. Zero bias on the "
    "value, but the outer gradient flows through that single point, so only one feature "
    "(e.g. one box face) is pulled per step -- multi-axis fits stall.\n"
    "  'soft'   : softmax(beta)-weighted blend over all restarts. Smooth, multi-axis "
    "gradient, but the value is biased optimistic (>= the true depth, so it under-reports "
    "penetration -- unsafe as a hard clearance check).\n"
    "  'hybrid' : straight-through estimator -- the exact 'hard' value in the forward "
    "pass, the 'soft' multi-axis gradient in the backward pass. Best for optimization "
    "(safe value + informative gradient); forward and backward differ by construction.\n"
    "Tune softmin_beta for soft/hybrid (higher beta -> sharper, closer to hard)."
)


def _reduce_restarts(
    value_fn: Callable[[Tensor], Tensor],
    state: Tensor,
    f_curr: Tensor,
    mode: str | None,
    softmin_beta: float,
) -> tuple[Tensor, Tensor]:
    """Reduce per-restart depths ``f_curr`` [B, K] to one value [B] per ``mode``.

    Args:
        value_fn: smooth-max objective [B, K, N] -> [B, K], differentiable w.r.t.
            shape/path params (the detached restart states are fed back in).
        state: [B, K, N] converged restart states (detached).
        f_curr: [B, K] final smooth-max value per restart (detached).
        mode: 'hard', 'soft', or 'hybrid' (see ``_MODE_ERR``).
        softmin_beta: softmax sharpness for the 'soft'/'hybrid' spatial reduction.

    Returns:
        (value [B], best_k [B]) — ``best_k`` is the hard-argmin restart index,
        used by callers to report ``point`` / ``t`` / ``converged``.

    Raises:
        ValueError: if ``mode`` is None or not one of the three names.
    """
    if mode not in ("hard", "soft", "hybrid"):
        raise ValueError(_MODE_ERR)
    B = f_curr.shape[0]
    best_k = f_curr.argmin(dim=1)
    if mode == "hard":
        batch_idx = torch.arange(B, device=f_curr.device)
        x_star = state[batch_idx, best_k].unsqueeze(1)  # [B, 1, N]
        return value_fn(x_star).squeeze(1), best_k
    vals = value_fn(state)  # [B, K], grad flows to params
    w = torch.softmax(-softmin_beta * f_curr, dim=1).detach()  # [B, K]
    v_soft = (w * vals).sum(dim=1)  # [B] multi-axis gradient
    if mode == "soft":
        return v_soft, best_k
    v_hard = vals.detach().min(dim=1).values  # [B] exact depth
    return v_hard + (v_soft - v_soft.detach()), best_k  # STE: hard value, soft grad


def _eval_fg_h_generic(
    f_fn: Callable[[Tensor], Tensor], state: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Generic autograd-based value, gradient, Hessian evaluation.

    Args:
        f_fn: callable taking ``state`` [B, K, N] and returning ``[B, K]``
            scalar per restart.
        state: [B, K, N]

    Returns:
        (value [B, K], grad [B, K, N], hess [B, K, N, N])
    """
    N = state.shape[-1]
    state_var = state.detach().requires_grad_(True)
    with torch.enable_grad():
        loss = f_fn(state_var)  # [B, K]
        grad = torch.autograd.grad(loss.sum(), state_var, create_graph=True)[0]
        hess_rows = []
        for i in range(N):
            h_i = torch.autograd.grad(
                grad[..., i].sum(), state_var, retain_graph=(i < N - 1)
            )[0]
            hess_rows.append(h_i)
        hess = torch.stack(hess_rows, dim=-2)  # [B, K, N, N]
    return loss.detach(), grad.detach(), hess.detach()


def _grid_inits(
    lo: Tensor,
    hi: Tensor,
    sizes: list[int],
    dtype: torch.dtype,
    device: torch.device,
) -> Tensor:
    """Per-axis grid spanning [lo, hi]. Returns ``[prod(sizes), N]``."""
    coords = [
        torch.linspace(float(lo[i]), float(hi[i]), sizes[i], dtype=dtype, device=device)
        for i in range(len(sizes))
    ]
    meshes = torch.meshgrid(*coords, indexing="ij")
    return torch.stack(meshes, dim=-1).reshape(-1, len(sizes))


def _trust_region_alpha(state: Tensor, delta: Tensor, lo: Tensor, hi: Tensor) -> Tensor:
    """Largest α ∈ [0, 1] such that ``state + α·delta`` stays in [lo, hi] per axis.

    Assumes ``state`` is already in bounds. ``lo``/``hi`` broadcast against
    ``state`` [B, K, N] (e.g. [N], [1, 1, N], or [B, 1, N] for per-batch boxes).
    Returns [B, K]; α=0 is allowed (no step possible; LM rejection will then grow λ).
    """
    eps = 1e-30
    headroom = torch.where(
        delta > 0,
        (hi - state) / delta.clamp(min=eps),
        torch.where(
            delta < 0,
            (lo - state) / delta.clamp(max=-eps),
            torch.full_like(delta, float("inf")),
        ),
    )
    alpha = headroom.min(dim=-1).values  # [B, K]
    return alpha.clamp(min=0.0, max=1.0)


def _lm_kernel(
    f_fn: Callable[[Tensor], Tensor],
    init_state: Tensor,
    lo: Tensor,
    hi: Tensor,
    *,
    max_iters: int,
    lam_init: float,
    tol: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Damped-Newton (Levenberg-Marquardt) on an N-dim box-bounded state.

    Convergence is step-magnitude based: each restart is marked converged on
    iters where the trust-region-capped step ``‖α·δ‖`` falls below ``tol``.
    This handles kink minima (e.g. worst-case path overlap where one branch's
    SDF has a kink in t) where the gradient norm doesn't vanish at the optimum
    but Newton naturally stops stepping.

    Args:
        f_fn: callable [B, K, N] -> [B, K] (scalar loss per restart)
        init_state: [B, K, N] starting points (clamped into [lo, hi] internally)
        lo, hi: per-axis bounds, either [N] (shared box) or [B, N] (per-batch
            box). Reshaped internally to broadcast against [B, K, N].
        max_iters: max LM iterations
        lam_init: initial damping
        tol: step-norm convergence threshold (per-restart)

    Returns:
        (state [B, K, N], value [B, K], step_norm [B, K]) — step_norm is the
        last attempted step magnitude for each restart.
    """
    B, K, N = init_state.shape
    dtype = init_state.dtype
    device = init_state.device
    eye = torch.eye(N, dtype=dtype, device=device)

    # Normalize bounds to broadcast against [B, K, N]: [N] -> [1,1,N], [B,N] -> [B,1,N].
    lo = lo.view(1, 1, N) if lo.dim() == 1 else lo.view(B, 1, N)
    hi = hi.view(1, 1, N) if hi.dim() == 1 else hi.view(B, 1, N)

    with torch.no_grad():
        state = init_state.detach().clone().clamp(min=lo, max=hi)
        lam = torch.full((B, K), lam_init, dtype=dtype, device=device)
        f, g, H = _eval_fg_h_generic(f_fn, state)
        # Initialize step_norm large so untouched restarts don't read as converged.
        step_norm = torch.full((B, K), float("inf"), dtype=dtype, device=device)

        for _ in range(max_iters):
            damped = H + lam[..., None, None] * eye
            delta = torch.linalg.solve(damped, -g.unsqueeze(-1)).squeeze(-1)
            alpha = _trust_region_alpha(state, delta, lo, hi)  # [B, K]
            step = alpha.unsqueeze(-1) * delta
            step_norm = step.norm(dim=-1)
            if (step_norm < tol).all():
                break
            state_trial = (state + step).clamp(min=lo, max=hi)  # belt-and-braces
            f_trial, g_trial, H_trial = _eval_fg_h_generic(f_fn, state_trial)

            accept = f_trial < f
            state = torch.where(accept.unsqueeze(-1), state_trial, state)
            f = torch.where(accept, f_trial, f)
            g = torch.where(accept.unsqueeze(-1), g_trial, g)
            H = torch.where(accept.unsqueeze(-1).unsqueeze(-1), H_trial, H)
            lam = torch.where(accept, lam * 0.5, lam * 8.0).clamp(1e-8, 1e8)

    return state, f, step_norm


# ---------------------------------------------------------------------------
# Static intersection-min: N=3
# ---------------------------------------------------------------------------


def _make_static_f(shape_a: Shape, shape_b: Shape, tau: float):
    def f(state: Tensor) -> Tensor:  # state: [B, K, 3]
        sdf_a = shape_a(state)  # [B, K]
        sdf_b = shape_b(state)
        return _smooth_max(sdf_a, sdf_b, tau)

    return f


def sdf_intersection_min(
    shape_a: Shape,
    shape_b: Shape,
    bounds_min: Tensor,
    bounds_max: Tensor,
    *,
    mode: str | None = None,
    softmin_beta: float = 50.0,
    x_init: Tensor | None = None,
    grid_size: int = 3,
    max_iters: int = 15,
    tau: float = 0.01,
    lam_init: float = 0.1,
    tol: float = 5e-3,
) -> IntersectionResult:
    """Find x* = argmin_x max(SDF_A(x), SDF_B(x)) via damped Newton on smooth-max.

    The objective is the SDF of the intersection A ∩ B. Its minimum tells us
    both whether the two shapes overlap (value < 0) and by how much.

    Runs ``grid_size**3`` parallel Newton solves from an equally-spaced 3-D
    grid spanning ``[bounds_min, bounds_max]``, plus the user's ``x_init`` if
    provided. ``mode`` selects how those restarts reduce to one differentiable
    ``value`` (``point`` is always the hard-argmin witness). Per-step
    trust-region cap keeps every restart inside the bounds box.

    Args:
        shape_a, shape_b: SDF shapes (batched).
        bounds_min, bounds_max: corners of the restart grid (enclose both
            shapes). Either [3] (one box shared across the batch) or [B, 3]
            (a distinct box per design — e.g. a search box that follows each
            body's pose). The per-batch form is what ``sdf_containment`` uses.
        mode: restart-reduction mode, REQUIRED (no default). One of 'hard'
            (exact depth, single-feature gradient), 'soft' (smooth multi-axis
            gradient, optimistic-biased value), or 'hybrid' (straight-through:
            exact value, soft gradient). See the raised error for trade-offs.
        softmin_beta: softmax sharpness for the soft/hybrid spatial reduction
            (default 50.0; higher -> closer to hard).
        x_init: [B, 3] optional warm-start, appended as one extra restart.
        grid_size: cells per axis in the restart grid (default 3 → 27 inits).
        max_iters: LM iteration cap (default 15).
        tau: smooth-max scale (default 0.01).
        lam_init: initial LM damping (default 0.1).
        tol: per-restart step-norm convergence threshold (default 5e-3).

    Returns:
        ``IntersectionResult`` with point [B, 3], value [B], converged [B].

    Raises:
        ValueError: if ``mode`` is missing/invalid, bounds tensors are
            malformed, ``x_init`` has the wrong shape, or ``grid_size < 1``.
    """
    warnings.warn(
        "sdf_intersection_min (deepest-overlap metric) is deprecated and will be "
        "removed; prefer sdf_overlap_integral (CHOMP depth / overlap volume).",
        DeprecationWarning,
        stacklevel=2,
    )
    if mode not in ("hard", "soft", "hybrid"):
        raise ValueError(_MODE_ERR)
    if bounds_min.shape != bounds_max.shape or bounds_min.shape[-1] != 3:
        raise ValueError(
            f"bounds_min/bounds_max must both be [3] or both [B, 3], got "
            f"{tuple(bounds_min.shape)} and {tuple(bounds_max.shape)}."
        )
    if bounds_min.dim() not in (1, 2):
        raise ValueError(
            f"bounds_min/bounds_max must be 1-D [3] or 2-D [B, 3], got "
            f"{bounds_min.dim()} dimensions."
        )
    if grid_size < 1:
        raise ValueError(f"grid_size must be >= 1, got {grid_size}.")

    device = bounds_min.device
    dtype = bounds_min.dtype

    B = (
        shape_a.batch_size
        if shape_a.batch_size is not None
        else (
            shape_b.batch_size
            if shape_b.batch_size is not None
            else (
                bounds_min.shape[0]
                if bounds_min.dim() == 2
                else (x_init.shape[0] if x_init is not None else 1)
            )
        )
    )
    if bounds_min.dim() == 2 and bounds_min.shape[0] != B:
        raise ValueError(
            f"per-batch bounds have batch {bounds_min.shape[0]} but the shapes "
            f"have batch {B}; they must match."
        )

    # Build the restart grid. A unit [0,1]^3 grid is affine-mapped onto each
    # design's box; for the shared-[3] case this is numerically identical to the
    # old per-axis linspace (linspace(lo,hi) == lo + linspace(0,1)*(hi-lo)).
    lo_b = bounds_min.view(-1, 3) if bounds_min.dim() == 2 else bounds_min.view(1, 3)
    hi_b = bounds_max.view(-1, 3) if bounds_max.dim() == 2 else bounds_max.view(1, 3)
    unit = _grid_inits(
        torch.zeros(3, dtype=dtype, device=device),
        torch.ones(3, dtype=dtype, device=device),
        [grid_size] * 3,
        dtype,
        device,
    )  # [K_grid, 3] in [0,1]^3
    grid = lo_b[:, None, :] + unit[None, :, :] * (hi_b - lo_b)[:, None, :]  # [Bb, K, 3]
    x_starts = grid.expand(B, -1, -1).contiguous()  # broadcast shared box to B
    if x_init is not None:
        if x_init.shape != (B, 3):
            raise ValueError(
                f"x_init must have shape ({B}, 3), got {tuple(x_init.shape)}."
            )
        x_starts = torch.cat(
            [x_init.unsqueeze(1).to(dtype=dtype, device=device), x_starts],
            dim=1,
        )

    f_fn = _make_static_f(shape_a, shape_b, tau)
    state, f_curr, step_norm = _lm_kernel(
        f_fn,
        x_starts,
        bounds_min,
        bounds_max,
        max_iters=max_iters,
        lam_init=lam_init,
        tol=tol,
    )

    # Reduce across restarts per the chosen mode (value differentiable in params).
    value, best_k = _reduce_restarts(f_fn, state, f_curr, mode, softmin_beta)
    batch_idx = torch.arange(B, device=device)
    x_star = state[batch_idx, best_k].detach()  # [B, 3]
    converged = step_norm[batch_idx, best_k] < tol

    return IntersectionResult(point=x_star, value=value, converged=converged)


def sdf_containment(
    body: Shape,
    container: Shape,
    local_bounds_min: Tensor,
    local_bounds_max: Tensor,
    translation: Tensor,
    *,
    mode: str | None = None,
    softmin_beta: float = 50.0,
    grid_size: int = 3,
    max_iters: int = 15,
    tau: float = 0.01,
    lam_init: float = 0.1,
    tol: float = 5e-3,
) -> ContainmentResult:
    """Measure whether ``body`` is fully inside ``container`` (and by how much).

    Containment reduces to intersection with the container's complement::

        containment(body, container) ≡ sdf_intersection_min(body, complement(container))

    where ``complement(container)`` has SDF ``-SDF_container`` (everything outside
    the container, extending to infinity). The sign convention then falls out of
    :func:`sdf_intersection_min` for free:

    - ``value >= 0`` ⟹ ``body`` is fully inside ``container`` (value ≈ smallest
      clearance from ``body`` to the container wall),
    - ``value < 0``  ⟹ ``body`` protrudes through the wall by roughly ``-value``.

    Search box (the important part). The Newton restarts are **hard-clamped**
    inside the search box, so the box must enclose ``body`` for the measure to
    see it. Because ``body`` is generally an opaque SDF whose *shape* is being
    optimized, its extent is not cheaply known, so this function does **not**
    try to discover it. Instead the caller supplies a fixed ``local_bounds`` box
    in the body's own frame and the body's current ``translation``; the box is
    moved to ``local_bounds + translation`` each call so it follows the body.

    Caller contract: size ``local_bounds`` large enough to contain ``body`` for
    *every* pose and shape it takes during optimization, not just the optimum —
    an undersized box silently misses protrusions that fall outside it (the same
    failure mode as a fixed world box that the body translates out of). Keep it
    snug, though: effective resolution is ≈ box-extent / ``grid_size``, so an
    oversized box needs a larger ``grid_size`` to resolve the wall.

    Gradient: ``translation`` only positions the search box ("where to look"),
    so callers optimizing the pose typically pass ``translation.detach()``; the
    geometric gradient w.r.t. ``body``'s parameters still flows through ``value``
    via the envelope theorem at the detached witness.

    Args:
        body: the SDF that should stay inside ``container`` (batched).
        container: the region ``body`` must stay within (batched). Its
            complement is formed internally, so it extends to infinity outside —
            no far-field escape hole.
        local_bounds_min, local_bounds_max: [3] search box in ``body``'s frame.
        translation: [B, 3] (or [3]) body pose offset added to ``local_bounds``.
        mode: restart-reduction mode, REQUIRED. 'hard' / 'soft' / 'hybrid' —
            see :func:`sdf_intersection_min`.
        softmin_beta, grid_size, max_iters, tau, lam_init, tol: forwarded to
            :func:`sdf_intersection_min`.

    Returns:
        ``ContainmentResult`` with point [B, 3], value [B], converged [B].

    Raises:
        ValueError: if ``mode`` is missing/invalid, the bounds tensors are not
            [3], or ``translation`` is not [3] / [B, 3].
    """
    warnings.warn(
        "sdf_containment is deprecated and will be removed; prefer "
        'sdf_overlap_integral(..., relation="contain").',
        DeprecationWarning,
        stacklevel=2,
    )
    if local_bounds_min.shape != (3,) or local_bounds_max.shape != (3,):
        raise ValueError(
            f"local_bounds_min/max must be 1-D tensors of length 3, got "
            f"{tuple(local_bounds_min.shape)} and {tuple(local_bounds_max.shape)}."
        )
    if translation.dim() == 1:
        if translation.shape != (3,):
            raise ValueError(
                f"translation must be [3] or [B, 3], got {tuple(translation.shape)}."
            )
        translation = translation.unsqueeze(0)  # [1, 3]
    elif translation.dim() == 2:
        if translation.shape[-1] != 3:
            raise ValueError(
                f"translation must be [3] or [B, 3], got {tuple(translation.shape)}."
            )
    else:
        raise ValueError(
            f"translation must be [3] or [B, 3], got {translation.dim()} dimensions."
        )

    comp = Shape(lambda p: -container(p), batch_size=container.batch_size)

    # World-frame search box that follows the body: [B, 3].
    world_min = local_bounds_min.unsqueeze(0) + translation
    world_max = local_bounds_max.unsqueeze(0) + translation

    result = sdf_intersection_min(
        body,
        comp,
        world_min,
        world_max,
        mode=mode,
        softmin_beta=softmin_beta,
        grid_size=grid_size,
        max_iters=max_iters,
        tau=tau,
        lam_init=lam_init,
        tol=tol,
    )
    return ContainmentResult(
        point=result.point, value=result.value, converged=result.converged
    )


# ---------------------------------------------------------------------------
# Path-swept intersection-min: N=4
# ---------------------------------------------------------------------------


def _path_translation(path, t: Tensor) -> Tensor:
    """Path translation at parameter t.

    Args:
        path: LinearPath or CubicBezierPath
        t: [B, K, 1]

    Returns:
        [B, K, 3] translation in world frame.
    """
    if isinstance(path, LinearPath):
        return t * path.translate_by.unsqueeze(1)  # [B,1,3] * [B,K,1] → [B,K,3]
    if isinstance(path, CubicBezierPath):
        omt = 1.0 - t
        w1 = 3.0 * omt * omt * t  # [B, K, 1]
        w2 = 3.0 * omt * t * t
        w3 = t * t * t
        p1 = path.p1.unsqueeze(1)
        p2 = path.p2.unsqueeze(1)
        p3 = path.p3.unsqueeze(1)
        return w1 * p1 + w2 * p2 + w3 * p3
    raise TypeError(
        f"Unsupported path type {type(path).__name__}. "
        f"Use LinearPath or CubicBezierPath."
    )


def _path_angle_deg(path, t: Tensor) -> Tensor | None:
    """Path rotation angle in degrees at parameter t, or None if no rotation.

    Args:
        path: LinearPath or CubicBezierPath
        t: [B, K, 1]

    Returns:
        [B, K, 1] angle in degrees, or None.
    """
    if path.rotate_by_angle is None:
        return None
    return t * path.rotate_by_angle.unsqueeze(1)  # [B,1,1] * [B,K,1] → [B,K,1]


def _apply_inverse_rotation(axis: str, angle_deg: Tensor, p: Tensor) -> Tensor:
    """Apply R(axis, -angle) to per-point coordinates.

    Args:
        axis: 'x', 'y', or 'z'
        angle_deg: [B, K, 1]
        p: [B, K, 3]

    Returns:
        [B, K, 3] rotated coordinates.
    """
    neg_rad = -angle_deg.squeeze(-1) * (torch.pi / 180.0)  # [B, K]
    cos_n = torch.cos(neg_rad).unsqueeze(-1)  # [B, K, 1]
    sin_n = torch.sin(neg_rad).unsqueeze(-1)
    px = p[..., 0:1]
    py = p[..., 1:2]
    pz = p[..., 2:3]
    if axis == "x":
        return torch.cat([px, cos_n * py - sin_n * pz, sin_n * py + cos_n * pz], dim=-1)
    if axis == "y":
        return torch.cat(
            [cos_n * px + sin_n * pz, py, -sin_n * px + cos_n * pz], dim=-1
        )
    if axis == "z":
        return torch.cat([cos_n * px - sin_n * py, sin_n * px + cos_n * py, pz], dim=-1)
    raise ValueError(f"axis must be 'x', 'y', or 'z'; got {axis!r}.")


def _make_path_f(shape_a: Shape, shape_b: Shape, path, tau: float):
    """Build the 4-D smooth-max objective for path-swept intersection."""
    axis = path.rotate_by_axis  # None if no rotation

    def f(state: Tensor) -> Tensor:  # state: [B, K, 4]
        xyz = state[..., :3]
        t = state[..., 3:4]
        translation = _path_translation(path, t)
        p_minus_trans = xyz - translation
        if axis is not None:
            angle = _path_angle_deg(path, t)
            assert angle is not None, (
                "rotate_by_axis is set but rotate_by_angle is None"
            )
            p_local = _apply_inverse_rotation(axis, angle, p_minus_trans)
        else:
            p_local = p_minus_trans
        sdf_a = shape_a(xyz)
        sdf_b = shape_b(p_local)
        return _smooth_max(sdf_a, sdf_b, tau)

    return f


def sdf_intersection_min_along_path(
    shape_a: Shape,
    shape_b: Shape,
    path,
    bounds_min: Tensor,
    bounds_max: Tensor,
    *,
    mode: str | None = None,
    softmin_beta: float = 50.0,
    grid_size: int = 3,
    n_t_inits: int = 5,
    t_bounds: tuple[float, float] = (0.0, 1.0),
    max_iters: int = 20,
    tau: float = 0.01,
    lam_init: float = 0.1,
    tol: float = 5e-3,
) -> IntersectionPathResult:
    """Worst-case overlap between a static shape and another shape swept along a path.

    Solves jointly for ``(x*, t*) = argmin_{x ∈ box, t ∈ [0,1]} max(SDF_A(x),
    SDF_B(path(t).x))`` via damped Newton on the 4-D state, with per-axis
    trust-region cap keeping the search inside the box × [0, 1] domain.

    Multi-restart spans the bounds box with a ``grid_size**3`` xyz-grid and
    [0, 1] with ``n_t_inits`` evenly spaced t-values, so total restart count
    is ``grid_size**3 * n_t_inits`` (default 27 × 5 = 135). Restarts are run
    in parallel via batched Newton iterations; we argmin across restarts.

    Outer gradients w.r.t. ``shape_a`` / ``shape_b`` / path parameters flow
    through the returned ``value`` via the envelope theorem at (x*, t*).

    Args:
        shape_a: Static SDF shape.
        shape_b: Moving SDF shape (placed at t=0, fully transformed at t=1).
        path: A ``LinearPath`` or ``CubicBezierPath`` (batch must match shapes).
        bounds_min, bounds_max: [3] corners of the xyz restart grid.
        mode: restart-reduction mode, REQUIRED (no default). 'hard' / 'soft' /
            'hybrid' — see ``sdf_intersection_min`` (and the raised error).
        softmin_beta: softmax sharpness for the soft/hybrid reduction (default 50.0).
        grid_size: cells per xyz axis in the restart grid (default 3 → 27 xyz inits).
        n_t_inits: number of t-values in the restart grid (default 5).
        t_bounds: ``(t_lo, t_hi)`` parameter range to search (default ``(0.0, 1.0)``).
        max_iters: LM iteration cap (default 20 — slightly more than the static
            case since the 4-D system is a bit harder to converge).
        tau: smooth-max scale (default 0.01).
        lam_init: initial LM damping (default 0.1).
        tol: per-restart step-norm convergence threshold (default 5e-3).

    Returns:
        ``IntersectionPathResult`` with point [B, 3], t [B], value [B],
        converged [B].

    Raises:
        ValueError: if ``mode`` is missing/invalid, bounds are malformed, grid
            sizes < 1, or t_bounds is outside [0, 1] / non-increasing.
    """
    warnings.warn(
        "sdf_intersection_min_along_path is deprecated and will be removed; use the deepest point and its path time of a `type: interference` entry with `path:` (Residual.points, Residual.times) instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    if mode not in ("hard", "soft", "hybrid"):
        raise ValueError(_MODE_ERR)
    if bounds_min.shape != (3,) or bounds_max.shape != (3,):
        raise ValueError(
            f"bounds_min/bounds_max must be 1-D tensors of length 3, got "
            f"{tuple(bounds_min.shape)} and {tuple(bounds_max.shape)}."
        )
    if grid_size < 1:
        raise ValueError(f"grid_size must be >= 1, got {grid_size}.")
    if n_t_inits < 1:
        raise ValueError(f"n_t_inits must be >= 1, got {n_t_inits}.")
    t_lo, t_hi = float(t_bounds[0]), float(t_bounds[1])
    if not (t_lo < t_hi):
        raise ValueError(f"t_bounds must be increasing, got {t_bounds!r}.")

    device = bounds_min.device
    dtype = bounds_min.dtype

    B = (
        shape_a.batch_size
        if shape_a.batch_size is not None
        else (shape_b.batch_size if shape_b.batch_size is not None else path.batch_size)
    )

    lo = torch.cat(
        [bounds_min, torch.tensor([t_lo], dtype=dtype, device=device)]
    )  # [4]
    hi = torch.cat([bounds_max, torch.tensor([t_hi], dtype=dtype, device=device)])

    grid = _grid_inits(
        lo, hi, [grid_size, grid_size, grid_size, n_t_inits], dtype, device
    )  # [K_grid, 4]
    state_init = grid.unsqueeze(0).expand(B, -1, -1).contiguous()  # [B, K, 4]

    f_fn = _make_path_f(shape_a, shape_b, path, tau)
    state, f_curr, step_norm = _lm_kernel(
        f_fn,
        state_init,
        lo,
        hi,
        max_iters=max_iters,
        lam_init=lam_init,
        tol=tol,
    )

    value, best_k = _reduce_restarts(f_fn, state, f_curr, mode, softmin_beta)
    batch_idx = torch.arange(B, device=device)
    state_star = state[batch_idx, best_k].detach()  # [B, 4]
    converged = step_norm[batch_idx, best_k] < tol

    x_star = state_star[..., :3]
    t_star = state_star[..., 3]

    return IntersectionPathResult(
        point=x_star, t=t_star, value=value, converged=converged
    )


def _stack_static_shapes(shapes: list[Shape]) -> Shape:
    """Stack N batch-1 shapes into one batch-N shape (element ``b`` → ``shapes[b]``).

    Each underlying shape is evaluated once, on its own batch slice, so the cost
    is N tree evaluations — no N² blow-up. Used to check one swept body against
    several distinct static bodies in a single batched solve.
    """
    n = len(shapes)

    def sdf_fn(p: Tensor) -> Tensor:  # [N, K, 3] -> [N, K]
        return torch.cat([shapes[b](p[b : b + 1]) for b in range(n)], dim=0)

    return Shape(sdf_fn, batch_size=n)


def _broadcast_shape(shape: Shape, n: int) -> Shape:
    """Wrap a batch-1 shape so it evaluates over a batch of ``n`` identical copies.

    The moving body is the same across all static comparisons, so its SDF is
    evaluated once over all ``N·K`` points (no per-element loop).
    """

    def sdf_fn(p: Tensor) -> Tensor:  # [N, K, 3] -> [N, K]
        b, k, _ = p.shape
        return shape(p.reshape(1, b * k, 3)).reshape(b, k)

    return Shape(sdf_fn, batch_size=n)


def _repeat_path(path, n: int):
    """Repeat a batch-1 path's control points to batch ``n`` (same curve, N copies)."""
    if isinstance(path, LinearPath):
        return LinearPath(
            translate_by=path.translate_by.repeat(n, 1),
            rotate_by_axis=path.rotate_by_axis,
            rotate_by_angle=(
                None
                if path.rotate_by_angle is None
                else path.rotate_by_angle.repeat(n, 1)
            ),
        )
    if isinstance(path, CubicBezierPath):
        return CubicBezierPath(
            p1=path.p1.repeat(n, 1),
            p2=path.p2.repeat(n, 1),
            p3=path.p3.repeat(n, 1),
            rotate_by_axis=path.rotate_by_axis,
            rotate_by_angle=(
                None
                if path.rotate_by_angle is None
                else path.rotate_by_angle.repeat(n, 1)
            ),
        )
    raise TypeError(
        f"Unsupported path type {type(path).__name__}. "
        f"Use LinearPath or CubicBezierPath."
    )


def sdf_intersection_min_along_sequence(
    active_shape: Shape,
    active_path,
    static_shapes: list[Shape],
    bounds_min: Tensor,
    bounds_max: Tensor,
    *,
    mode: str | None = None,
    softmin_beta: float = 50.0,
    grid_size: int = 3,
    n_t_inits: int = 5,
    t_bounds: tuple[float, float] = (0.0, 1.0),
    max_iters: int = 20,
    tau: float = 0.01,
    lam_init: float = 0.1,
    tol: float = 5e-3,
) -> IntersectionPathResult:
    """Worst-case overlap of one swept body against each of several fixed statics.

    Vectorized form of :func:`sdf_intersection_min_along_path`: the ``active_shape``
    is swept along ``active_path`` and checked against ``static_shapes[i]`` in
    batch element ``i``, all in a single batched solve. Each static is a fixed,
    already-posed batch-1 shape; the moving body and path are broadcast to the
    batch. Equivalent to looping the pairwise solver over the statics, but the N
    optimizations share one restart grid and run as one parallel Newton solve.

    Args:
        active_shape: The swept (moving) body, batch size 1.
        active_path: ``LinearPath`` / ``CubicBezierPath`` for the active body,
            batch size 1.
        static_shapes: Fixed static bodies, each batch size 1, already posed at
            their sequence position. Must be non-empty.
        bounds_min, bounds_max: [3] corners of the xyz restart grid.
        mode: restart-reduction mode, REQUIRED (no default). 'hard' / 'soft' /
            'hybrid' — see :func:`sdf_intersection_min`.
        softmin_beta, grid_size, n_t_inits, t_bounds, max_iters, tau, lam_init,
            tol: forwarded to :func:`sdf_intersection_min_along_path`.

    Returns:
        An ``IntersectionPathResult`` batched over the statics (B = len(static_shapes)).
    """
    warnings.warn(
        "sdf_intersection_min_along_sequence (deepest-overlap metric) is deprecated "
        "and will be removed; prefer sdf_overlap_integral_swept per static.",
        DeprecationWarning,
        stacklevel=2,
    )
    n = len(static_shapes)
    if n == 0:
        raise ValueError("static_shapes must be non-empty.")
    with warnings.catch_warnings():
        # Suppress the delegated _along_path deprecation (this wrapper already warned).
        warnings.simplefilter("ignore", DeprecationWarning)
        return sdf_intersection_min_along_path(
            _stack_static_shapes(static_shapes),
            _broadcast_shape(active_shape, n),
            _repeat_path(active_path, n),
            bounds_min,
            bounds_max,
            mode=mode,
            softmin_beta=softmin_beta,
            grid_size=grid_size,
            n_t_inits=n_t_inits,
            t_bounds=t_bounds,
            max_iters=max_iters,
            tau=tau,
            lam_init=lam_init,
            tol=tol,
        )
