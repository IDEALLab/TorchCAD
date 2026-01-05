"""The pair of points, one on each face where it shows, that minimizes an objective: e.g. the closest pair.

    minimize   objective(p, q)                                p on face a, q on face b, world points
    such that  a(p) = 0, b(q) = 0                             each face's own field (multipliers mu, (B, 2))
               t_i(p) <= 0, t_j(q) <= 0                       each face's terms: it shows there (lambda, (B, k))
               o_l(q) <= 0                                    an owner's terms at q, if the objective has one

Private to torchcad.constraints.

Objectives: CLOSEST |p - q|^2 / 2 (closest_pair), and depth a.plain(q) where a owns q (depth).
A flat face has no terms: its plane is unbounded (as CAD measures it). Stateless: every call starts from seeds.
All designs at once (B); a design that is done stops moving (masks).

The search, per design:
    start   the best pair of seeds on the parts of the faces that show (by the objective)
    SQP     each step solves a QP (qp.py): the objective's quadratic model with curvature estimate H, the
            constraints linearized (a + grad a . dp = 0, t + grad t . d <= 0). H starts as the objective's own
            Hessian + GAMMA I and learns the faces' curvature by damped BFGS (first derivatives only).
            A step is taken if it lowers the l1 merit  objective + c (|a| + |b| + sum max(t, 0)),  c = 2 x the
            largest multiplier, else halved. As SLSQP (D. Kraft, 1988), with an interior-point QP.
    check   at the end: the curvature of the Lagrangian along both faces and their active edges (second-order
            autograd). Negative: the pair is a saddle (e.g. on a symmetry plane), not a minimum. Move ESCAPE along
            the downward direction (to the side with the lower merit), search again, keep the lower objective.

What was tried and not kept (constraint_decisions.md): Newton on the KKT conditions with Fischer-Burmeister rows
(it converges to saddles and maxima too, and stalls off the face), LM on the same rows, rules for the active set
(the QP does that job), several starts (found nothing more), a random offset of the start (BFGS walks back to the
saddle).

The signed gap (signed_gap): the closest gap where the faces are apart, the depth (<= 0) where they touch or overlap.
    apart      |p - q|, the closest pair (closest_pair)
    touching   a.plain(q) at b's deepest point q in a's field, where a owns q (depth): 0 at the touch,
    overlap    < 0 where b goes into the material a owns (even if the faces do not cross)
Both searches run on every design and a select picks one per design: no branch on data. The depth is used where its
search found a point of b that a owns, and the closest gap is at most SWITCH h (touching: |p - q| has no direction
there and its search is slow) or b's deepest point is inside a's body. Both are first order equal at the switch.
Each value has the slope of its minimum (optimal_value).
"""

from collections.abc import Callable
from dataclasses import dataclass

import torch
from torch import Tensor

from torchcad.constraints.face import Face, seed_spacing, shown_seeds
from torchcad.constraints.qp import solve_qp
from torchcad.utils.autodiff import batched_jacobian

# Scale-free, or in units of the seed spacing h (fields.seed_spacing)
ITERATIONS = 100  # SQP steps at most per search
HALVINGS = 30  # step halvings at most per SQP step
STOP = 1e-5  # x h: KKT residual below this: converged
FEASIBLE = 1e-5  # x h: constraint violation below this: the pair is on both faces where they show
ACTIVE = 1e-5  # x h: a term above -ACTIVE (or its multiplier above ACTIVE) holds the pair on its edge
ESCAPE = 0.2  # x h: the move off a saddle
ESCAPES = 3  # moves off a saddle at most
GAMMA = 0.1  # H starts as the objective's Hessian + GAMMA I
NEGATIVE = 1e-6  # curvature below -NEGATIVE: a saddle


# ---- objectives ----


@dataclass
class Objective:
    """What the pair minimizes: its value at x = (p, q) (B, 6) -> (B,), differentiable (its derivatives come from
    autograd), and its value for every pair of seeds (B, Ma, Mb) for the start. An owner face, if any, must own q:
    its terms at q are rows of the search too (q is then off the owner's face, so its terms must hold off it)."""

    value: Callable[[Tensor], Tensor]
    seed_values: Callable[[Tensor, Tensor], Tensor]
    owner: Face | None = None


CLOSEST = Objective(  # |p - q|^2 / 2
    value=lambda x: 0.5 * (x[:, 0:3] - x[:, 3:6]).pow(2).sum(-1),
    seed_values=lambda sa, sb: 0.5 * torch.cdist(sa, sb).pow(2),
)


def depth_objective(a: Face) -> Objective:
    """Face a's field at q (< 0 inside a's material), where a owns q. p is not used."""
    return Objective(
        value=lambda x: a.plain(x[:, None, 3:6])[:, 0],
        seed_values=lambda sa, sb: a.plain(sb)[:, None, :].expand(-1, sa.shape[1], -1),
        owner=a,
    )


def hessian_rows(g: Tensor, x: Tensor) -> Tensor:
    """The Hessian (B, n, n) from a gradient g (B, n) built with create_graph at x (B, n), detached."""
    n = x.shape[-1]
    if not g.requires_grad:  # linear (flat faces, planes): no curvature
        return torch.zeros(x.shape[0], n, n, dtype=x.dtype, device=x.device)
    return batched_jacobian(g, x).detach()


def value(objective: Objective, x: Tensor) -> Tensor:
    """The objective at x (B, 6) -> (B,), detached (an objective's value may depend on params: depth)."""
    with torch.no_grad():
        return objective.value(x)


def derivatives(objective: Objective, x: Tensor, second: bool = False):
    """The objective's gradient (B, 6) at x (B, 6), and with `second` its Hessian (B, 6, 6) too."""
    with torch.enable_grad():
        x = x.detach().requires_grad_(True)
        (g,) = torch.autograd.grad(
            objective.value(x).sum(), x, create_graph=second, allow_unused=True
        )
        g = torch.zeros_like(x) if g is None else g
        return (g.detach(), hessian_rows(g, x)) if second else g.detach()


# ---- the faces at a pair ----


@dataclass
class State:
    """Both faces at x = (p, q), detached: values [field, terms...] (B, 1 + k) and gradients (B, 1 + k, 3)."""

    va: Tensor
    ga: Tensor
    vb: Tensor
    gb: Tensor


def select(mask: Tensor, s1: State, s2: State) -> State:
    """s1 where mask (B,), else s2."""
    pick = lambda u, v: torch.where(mask.view(-1, *[1] * (u.dim() - 1)), u, v)
    return State(
        pick(s1.va, s2.va), pick(s1.ga, s2.ga), pick(s1.vb, s2.vb), pick(s1.gb, s2.gb)
    )


def values_and_gradients(f: Face, face_terms: list, x: Tensor) -> tuple[Tensor, Tensor]:
    """[field, terms...] of face f at points x (B, 3), (B, 1 + k), and their gradients (B, 1 + k, 3), detached."""
    with torch.enable_grad():
        x = x.detach().requires_grad_(True)
        plain, t = f.plain_and_terms(x[:, None], face_terms)
        values = torch.cat([plain, t[:, 0]], dim=-1)
        g = batched_jacobian(values, x)
    return values.detach(), g.detach()


class Pair:
    """Two faces, their terms, and the pieces of the QP and the merit at a pair x = (p, q) (B, 6).

    q's rows are b's terms, then the owner's terms (if any): kb counts both, k_owner the owner's.
    """

    def __init__(self, a: Face, b: Face, owner: Face | None = None):
        self.a, self.b, self.owner = a, b, owner
        self.terms_a, self.terms_b = a.terms(), b.terms()
        self.terms_owner = owner.terms() if owner is not None else []
        self.ka, self.k_owner = len(self.terms_a), len(self.terms_owner)
        self.kb = len(self.terms_b) + self.k_owner
        self.rows = max(
            1, self.ka + self.kb
        )  # inequality rows of the QP (at least one, padded)
        self.h = seed_spacing(a.bounds)

    def at(self, x: Tensor) -> State:
        va, ga = values_and_gradients(self.a, self.terms_a, x[:, 0:3])
        vb, gb = values_and_gradients(self.b, self.terms_b, x[:, 3:6])
        if self.k_owner:
            assert self.owner is not None  # k_owner > 0 only with an owner
            vo, go = values_and_gradients(self.owner, self.terms_owner, x[:, 3:6])
            vb, gb = (
                torch.cat([vb, vo[:, 1:]], dim=-1),
                torch.cat([gb, go[:, 1:]], dim=1),
            )
        return State(va, ga, vb, gb)

    def terms(self, s: State) -> Tensor:
        """All terms (B, k)."""
        return torch.cat([s.va[:, 1:], s.vb[:, 1:]], dim=-1)

    def equality_rows(self, s: State) -> Tensor:
        """Gradients of a(p) and b(q) with respect to x, (B, 2, 6)."""
        zero = torch.zeros_like(s.ga[:, 0])
        return torch.stack(
            [torch.cat([s.ga[:, 0], zero], -1), torch.cat([zero, s.gb[:, 0]], -1)],
            dim=1,
        )

    def inequality_rows(self, s: State) -> Tensor:
        """Gradients of all terms with respect to x, (B, rows, 6); padded rows are 0."""
        B = s.va.shape[0]
        G = torch.zeros(B, self.rows, 6, dtype=s.va.dtype, device=s.va.device)
        G[:, : self.ka, 0:3] = s.ga[:, 1:]
        G[:, self.ka : self.ka + self.kb, 3:6] = s.gb[:, 1:]
        return G

    def violation(self, s: State) -> Tensor:
        """The largest of |a|, |b| and max(t, 0), (B,)."""
        parts = [s.va[:, :1].abs(), s.vb[:, :1].abs(), self.terms(s).clamp(min=0)]
        return torch.cat(parts, dim=-1).amax(-1)

    def merit(self, objective: Objective, x: Tensor, s: State, c: Tensor) -> Tensor:
        """objective + c (|a| + |b| + sum max(t, 0)), (B,): its minimum is the pair itself (c above the multipliers)."""
        broken = (
            s.va[:, 0].abs() + s.vb[:, 0].abs() + self.terms(s).clamp(min=0).sum(-1)
        )
        return value(objective, x) + c * broken

    def qp(self, objective: Objective, x: Tensor, s: State, H: Tensor) -> tuple:
        """The QP of one step d from x: min d^T H d / 2 + grad . d, a + grad a . d = 0, t + grad t . d <= 0."""
        b = -torch.cat([s.va[:, :1], s.vb[:, :1]], dim=-1)
        h = torch.ones(
            x.shape[0], self.rows, dtype=x.dtype, device=x.device
        )  # padded rows: 0 <= 1
        h[:, : self.ka + self.kb] = -self.terms(s)
        return (
            H,
            derivatives(objective, x),
            self.equality_rows(s),
            b,
            self.inequality_rows(s),
            h,
        )

    def lagrangian_gradient(
        self, objective: Objective, x: Tensor, s: State, mu: Tensor, lam: Tensor
    ) -> Tensor:
        """grad objective + mu . grad [a, b] + lam . grad t, (B, 6)."""
        rows = torch.cat([self.equality_rows(s), self.inequality_rows(s)], dim=1)
        weights = torch.cat([mu, lam], dim=-1)
        return derivatives(objective, x) + (weights[..., None] * rows).sum(1)

    def kkt_residual(
        self, objective: Objective, x: Tensor, s: State, mu: Tensor, lam: Tensor
    ) -> Tensor:
        """The largest of: the Lagrangian gradient, the violation and lam * t (complementarity), (B,)."""
        k = self.ka + self.kb
        complementarity = (lam[:, :k] * self.terms(s)).abs()
        stationary = self.lagrangian_gradient(objective, x, s, mu, lam).abs()
        return torch.cat(
            [stationary, self.violation(s)[:, None], complementarity], dim=-1
        ).amax(-1)


# ---- the search ----


@dataclass
class Result:
    """The pair p, q (B, 3), its multipliers mu (B, 2) for a(p), b(q) and lam (B, k) for the terms (a's, then b's),
    and per design whether the search converged and the pair is on both faces where they show (B,)."""

    p: Tensor
    q: Tensor
    mu: Tensor
    lam: Tensor
    converged: Tensor
    feasible: Tensor
    steps: Tensor  # SQP steps taken, escapes included (B,)
    escapes: Tensor  # moves off a saddle (B,)
    pair: "Pair"  # the faces and their terms


def bfgs(H: Tensor, step: Tensor, change: Tensor) -> Tensor:
    """Damped BFGS update (Powell) of H (B, 6, 6) by a step (B, 6) and its change of the Lagrangian gradient (B, 6).

    Damped: where step . change is small or negative (the curvature along the step is), the change is mixed with
    H step so that H stays positive definite.
    """
    Hs = (H @ step[..., None])[..., 0]
    sHs = (step * Hs).sum(-1, keepdim=True)
    sy = (step * change).sum(-1, keepdim=True)
    theta = torch.where(
        sy < 0.2 * sHs, 0.8 * sHs / (sHs - sy).clamp(min=1e-300), torch.ones_like(sy)
    )
    change = theta * change + (1 - theta) * Hs
    sy = (step * change).sum(-1, keepdim=True)
    update = (
        change[:, :, None] * change[:, None, :] / sy[..., None]
        - Hs[:, :, None] * Hs[:, None, :] / sHs[..., None]
    )
    return torch.where((sHs > 1e-30)[..., None], H + update, H)


def sqp(pair: Pair, objective: Objective, x: Tensor, running: Tensor):
    """SQP from x (B, 6) for the designs that are `running` (B,); the others keep x.
    Returns x, its State, mu, lam, converged (B,) and steps (B,)."""
    B = x.shape[0]
    s = pair.at(x)
    _, C = derivatives(objective, x, second=True)
    w, V = torch.linalg.eigh(
        torch.nan_to_num(C)
    )  # start with the curvature's positive part (a hole curves down)
    H = V @ torch.diag_embed(w.clamp(min=0)) @ V.transpose(1, 2) + GAMMA * torch.eye(
        6, dtype=x.dtype, device=x.device
    )
    mu = torch.zeros(B, 2, dtype=x.dtype, device=x.device)
    lam = torch.zeros(B, pair.rows, dtype=x.dtype, device=x.device)
    c = torch.full((B,), 1e-12, dtype=x.dtype, device=x.device)
    converged = torch.zeros(B, dtype=torch.bool, device=x.device)
    steps = torch.zeros(B, dtype=torch.long, device=x.device)
    running = running.clone()
    for i in range(ITERATIONS):
        if i > 0:  # mu and lam are the last QP's
            done = running & (
                pair.kkt_residual(objective, x, s, mu, lam) < STOP * pair.h
            )
            converged, running = converged | done, running & ~done
        if not running.any():
            break
        d, mu_new, lam_new, _, _ = solve_qp(*pair.qp(objective, x, s, H))
        c = torch.maximum(c, 2 * torch.cat([mu_new.abs(), lam_new], dim=-1).amax(-1))
        start = pair.merit(objective, x, s, c)
        # line search: halve the step until the merit drops
        alpha = torch.ones(B, dtype=x.dtype, device=x.device)
        accepted = torch.zeros(B, dtype=torch.bool, device=x.device)
        x_new, s_new = x, s
        for _ in range(HALVINGS):
            trial = x + alpha[:, None] * d
            s_trial = pair.at(trial)
            better = (
                running & ~accepted & (pair.merit(objective, trial, s_trial, c) < start)
            )
            x_new = torch.where(better[:, None], trial, x_new)
            s_new = select(better, s_trial, s_new)
            accepted = accepted | better
            alpha = torch.where(accepted, alpha, alpha / 2)
            tiny = (
                alpha * d.norm(dim=-1) < STOP * pair.h
            )  # a shorter step changes nothing that counts: give up
            if (accepted | ~running | tiny).all():
                break
        moved = running & accepted
        # BFGS: the change of the Lagrangian gradient along the step, both ends with the new multipliers
        change = pair.lagrangian_gradient(
            objective, x_new, s_new, mu_new, lam_new
        ) - pair.lagrangian_gradient(objective, x, s, mu_new, lam_new)
        H = torch.where(moved[:, None, None], bfgs(H, x_new - x, change), H)
        mu = torch.where(running[:, None], mu_new, mu)
        lam = torch.where(running[:, None], lam_new, lam)
        x, s = torch.where(moved[:, None], x_new, x), select(moved, s_new, s)
        steps = steps + moved
        running = moved  # no step lowers the merit: stop (converged if the residual says so, below)
    converged = converged | (
        pair.kkt_residual(objective, x, s, mu, lam) < STOP * pair.h
    )
    return x, s, mu, lam, converged, steps


def lagrangian_hessian(
    f: Face, face_terms: list, x: Tensor, mu: Tensor, lam: Tensor
) -> Tensor:
    """The Hessian (B, 3, 3) of mu * field + lam . terms of face f at points x (B, 3). Second-order autograd."""
    with torch.enable_grad():
        x = x.detach().requires_grad_(True)
        plain, t = f.plain_and_terms(x[:, None], face_terms)
        weighted = mu * plain[:, 0] + (lam * t[:, 0]).sum(-1)
        (g,) = torch.autograd.grad(weighted.sum(), x, create_graph=True)
        return hessian_rows(g, x)


def downward(
    pair: Pair, objective: Objective, x: Tensor, s: State, mu: Tensor, lam: Tensor
) -> tuple[Tensor, Tensor]:
    """Where the pair is a saddle: the direction (B, 6) along both faces and their active edges in which the
    Lagrangian curves down, and whether it does (B,).

    The Hessian of the Lagrangian, projected onto the directions that keep a = b = 0 and every active term at 0
    (P = I - J^T (J J^T)^+ J, inactive rows of J are 0). Directions across the faces get curvature 0 there.
    """
    ka, kb, ko = pair.ka, pair.kb, pair.k_owner
    _, H = derivatives(objective, x, second=True)
    H[:, 0:3, 0:3] += lagrangian_hessian(
        pair.a, pair.terms_a, x[:, 0:3], mu[:, 0], lam[:, :ka]
    )
    H[:, 3:6, 3:6] += lagrangian_hessian(
        pair.b, pair.terms_b, x[:, 3:6], mu[:, 1], lam[:, ka : ka + kb - ko]
    )
    if ko:  # the owner's terms at q (its field is not a row: weight 0)
        assert pair.owner is not None  # k_owner > 0 only with an owner
        zero = torch.zeros_like(mu[:, 1])
        H[:, 3:6, 3:6] += lagrangian_hessian(
            pair.owner,
            pair.terms_owner,
            x[:, 3:6],
            zero,
            lam[:, ka + kb - ko : ka + kb],
        )
    t = torch.cat(
        [
            pair.terms(s),
            torch.full(
                (x.shape[0], pair.rows - ka - kb), -1.0, dtype=x.dtype, device=x.device
            ),
        ],
        dim=-1,
    )
    active = (lam > ACTIVE) | (t > -ACTIVE * pair.h)
    J = torch.cat(
        [pair.equality_rows(s), pair.inequality_rows(s) * active[..., None]], dim=1
    )
    finite = (
        torch.isfinite(J).all(-1).all(-1)
    )  # rows that are not finite (a buried face): no answer, and pinv fails
    J = torch.where(finite[:, None, None], J, 0.0)
    P = (
        torch.eye(6, dtype=x.dtype, device=x.device)
        - J.transpose(1, 2) @ torch.linalg.pinv(J @ J.transpose(1, 2)) @ J
    )
    M = P @ H @ P
    bad = (
        ~torch.isfinite(M).all(-1).all(-1) | ~finite
    )  # no answer (NaN multipliers, e.g. depth where a owns no point of b)
    values, vectors = torch.linalg.eigh(
        torch.where(bad[:, None, None], torch.eye(6, dtype=x.dtype, device=x.device), M)
    )
    return vectors[:, :, 0], (values[:, 0] < -NEGATIVE) & ~bad


def search(a: Face, b: Face, objective: Objective) -> Result:
    """The pair p on a, q on b that minimizes the objective, from the best pair of shown seeds. All designs (B).

    With an owner: only seeds of b that it owns (all of b's, in a design where it owns none).
    """
    pair = Pair(a, b, objective.owner)
    sa, use_a = shown_seeds(a)
    sb, use_b = shown_seeds(b)
    if pair.k_owner:
        assert pair.owner is not None  # k_owner > 0 only with an owner
        owned = (pair.owner.plain_and_terms(sb, pair.terms_owner)[1] <= 0).all(-1)
        use_b = use_b & (owned | ~(owned & use_b).any(-1, keepdim=True))
    with torch.no_grad():
        scores = objective.seed_values(sa, sb)
    scores = scores.masked_fill(~(use_a[:, :, None] & use_b[:, None, :]), torch.inf)
    best = scores.flatten(1).argmin(-1)
    rows = torch.arange(len(best), device=best.device)
    x = torch.cat([sa[rows, best // sb.shape[1]], sb[rows, best % sb.shape[1]]], dim=-1)

    x, s, mu, lam, converged, steps = sqp(
        pair, objective, x, torch.ones(len(x), dtype=torch.bool, device=x.device)
    )
    escapes = torch.zeros(len(x), dtype=torch.long, device=x.device)
    for _ in range(ESCAPES):
        v, saddle = downward(pair, objective, x, s, mu, lam)
        if not saddle.any():
            break
        one = torch.ones(len(x), dtype=x.dtype, device=x.device)
        sides = [x + sign * ESCAPE * pair.h * v for sign in (1.0, -1.0)]
        merits = [pair.merit(objective, side, pair.at(side), one) for side in sides]
        start = torch.where((merits[0] <= merits[1])[:, None], sides[0], sides[1])
        x2, s2, mu2, lam2, converged2, steps2 = sqp(pair, objective, start, saddle)
        lower = (
            saddle
            & (pair.violation(s2) < FEASIBLE * pair.h)
            & (value(objective, x2) < value(objective, x))
        )
        x, s = torch.where(lower[:, None], x2, x), select(lower, s2, s)
        mu, lam = (
            torch.where(lower[:, None], mu2, mu),
            torch.where(lower[:, None], lam2, lam),
        )
        converged = torch.where(lower, converged2, converged)
        steps, escapes = steps + steps2 * saddle, escapes + lower
        if not lower.any():
            break
    feasible = pair.violation(s) < FEASIBLE * pair.h
    k = pair.ka + pair.kb
    return Result(
        x[:, 0:3], x[:, 3:6], mu, lam[:, :k], converged, feasible, steps, escapes, pair
    )


def optimal_value(result: Result, objective: Objective) -> Tensor:
    """The objective at the pair (B,), with the slope of its minimum with respect to every param (pose and shape).

    Envelope theorem: at the pair, the minimum changes with a param as the Lagrangian does at fixed points,
        d min / d param = mu_a d a(p) / d param + mu_b d b(q) / d param + lam . d t / d param.
    So the faces are evaluated at the pair, held fixed in the world, weighted by the multipliers. Their values are
    0 there (a, b) or their multiplier is (inactive terms): the value is the objective's. Exact also where the pair
    sits on an edge that a shape param moves (holding the points in their bodies would miss that).
    """
    pair = result.pair
    p, q = result.p.detach(), result.q.detach()
    plain_a, t_a = pair.a.plain_and_terms(p[:, None], pair.terms_a)
    plain_b, t_b = pair.b.plain_and_terms(q[:, None], pair.terms_b)
    t = [t_a[:, 0], t_b[:, 0]]
    if pair.k_owner:
        assert pair.owner is not None  # k_owner > 0 only with an owner
        t.append(pair.owner.plain_and_terms(q[:, None], pair.terms_owner)[1][:, 0])
    # a failed QP (a buried face): no NaN or infinite value or slope
    mu = torch.nan_to_num(result.mu.detach(), nan=0.0, posinf=0.0, neginf=0.0)
    lam = torch.nan_to_num(result.lam.detach(), nan=0.0, posinf=0.0, neginf=0.0)
    weighted = (
        mu[:, 0] * plain_a[:, 0]
        + mu[:, 1] * plain_b[:, 0]
        + (lam * torch.cat(t, dim=-1)).sum(-1)
    )
    weighted = torch.where(
        result.feasible, weighted, 0.0
    )  # off the faces (a buried face) the terms are not 0: huge
    return objective.value(torch.cat([p, q], dim=-1)) + weighted


def closest_pair(a: Face, b: Face) -> Result:
    """The closest pair of points of faces a and b where they show. Distance to="closest" measures |p - q|."""
    return search(a, b, CLOSEST)


def depth(a: Face, b: Face) -> Result:
    """The deepest point q of face b (where it shows) in face a's field, where a owns q: a.plain(q) < 0 is inside
    a's material. p is a point of a, not used."""
    return search(a, b, depth_objective(a))


# ---- the signed gap ----

SWITCH = 1e-3  # x h: a closest gap at most this: touching, use the depth


@dataclass
class SignedGap:
    """The signed gap (B,) with its slope, the points it measures (B, 3) each, and which designs use the depth (B,).
    Where the depth is used, p = q: b's deepest point."""

    value: Tensor
    p: Tensor
    q: Tensor
    depth: Tensor
    closest: Result
    deepest: Result


def signed_gap(a: Face, b: Face) -> SignedGap:
    """The signed gap from face a to face b (see the module)."""
    closest, deepest = closest_pair(a, b), depth(a, b)
    apart = (
        (2 * optimal_value(closest, CLOSEST)).clamp_min(1e-24).sqrt()
    )  # clamp: a finite slope where unused
    with torch.no_grad():
        inside = a.body(deepest.q[:, None])[:, 0] < 0
    touching = apart.detach() <= SWITCH * closest.pair.h
    use = deepest.feasible & (
        touching | inside
    )  # infeasible: a owns no point of b, no depth (touching: |p - q| ~ 0)
    value = torch.where(use, optimal_value(deepest, depth_objective(a)), apart)
    p = torch.where(use[:, None], deepest.q, closest.p)
    q = torch.where(use[:, None], deepest.q, closest.q)
    return SignedGap(value, p, q, use, closest, deepest)
