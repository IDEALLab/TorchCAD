"""The Assembly tab's Solve: Levenberg-Marquardt on the residual rows of the YAML's constraints.

    rows = [equalities, relu(inequalities)] of every constraint, want all 0
    cost = rows . rows / 2

An interference row is relu(value) / s^3 (s = its cell scale, see interference_units): near touch that is about half
the penetration depth, a length like the face rows. Unscaled, its value (~ s^3 depth) is so small that the face rows
and the Marquardt floor drown it.

Solve moves every scalar param of the YAML's `params:` (no free-param choice). The Jacobian comes from autograd, all
rows of all designs in one batched backward pass. The params live on the program's device (CUDA: compiled
face fields). GUI only: core never imports this module.

The rows come from `evaluate(prog) -> {name: Residual}` (default: evaluate_all, the face constraints and the
interferences), so an interference entry is one more inequality row, relu(value). So is the automatic
"within bounds" row, divided by its s^3 (then a length, the summed reach of the bodies past the bounds).
"""

from collections.abc import Callable

import torch
from torch import Tensor

from torchcad.utils.autodiff import batched_jacobian

STEPS = 30  # LM iterations at most
TOLERANCE = 1e-12  # a design stops when its cost is below this (float64)
DAMPING = 1e-3  # start value of the LM damping
MAX_DAMPING = 1e8  # a design stops when no step lowers its cost
SCALE_FLOOR = 1e-2  # Marquardt scaling at least this times the largest one (as MINPACK): free directions do not jump
SCALE_MIN = 1e-12  # and at least this: a design with no slope takes no step


class Cancelled(Exception):
    """Raised by on_step to end the solve; the last step's params stay."""


def free_params(prog) -> list[str]:
    """The params Solve moves: every scalar number of the YAML's `params:`, in YAML order."""
    declared = prog.config.get("params") or {}
    return [
        name
        for name, value in declared.items()
        if isinstance(value, (int, float))
        and not isinstance(value, bool)
        and name in prog.params
    ]


def evaluate_all(prog) -> dict:
    """Every entry of the YAML's `constraints:`: face constraints and interferences, in YAML order, then one
    automatic "within bounds" row over the bodies of both (each body once)."""
    from torchcad.constraints import bounds
    from torchcad.constraints.declare import evaluate as face_rows
    from torchcad.constraints.interference import evaluate as interference_rows

    faces, overlaps = face_rows(prog), interference_rows(prog)
    bodies = bounds.face_bodies(faces) + bounds.interference_bodies(
        prog.config, overlaps
    )
    out = {**faces, **overlaps}
    order = [name for name in prog.config.get("constraints") or {} if name in out]
    out = {name: out[name] for name in order}
    return {**out, **bounds.evaluate(prog, list(dict.fromkeys(bodies)))}


def violated(residuals: dict, tolerance: dict[str, float]) -> Tensor:
    """(B,) whether a design has an interference or within-bounds row above its touch value (tolerance: name -> value, the dock's
    ok rule, gui.constraints.tolerances). Such a design keeps stepping below TOLERANCE: an interference value is tiny
    near touch (it scales with the cell size cubed), so a small cost says nothing."""
    out = None
    for name, limit in tolerance.items():
        if name in residuals:
            bad = (residuals[name].inequalities.detach() > limit).any(dim=-1)
            out = bad if out is None else out | bad
    return out


def interference_units(prog) -> dict[str, float]:
    """Interference name -> s^3, s = S_CELLS * the smallest bounds width / its resolution (the metric's own scale:
    its depth term is s^3 times a depth). Also "within bounds" -> its s^3 (that row is s^3 times a length)."""
    from torchcad.constraints import bounds
    from torchcad.constraints.declare import interferences
    from torchcad.constraints.interference import cell_scale, region_of

    region = region_of(prog.config)
    units = {
        name: cell_scale(region, spec.resolution) ** 3
        for name, spec in interferences(prog.config).items()
    }
    units[bounds.NAME] = bounds.scale(prog.config) ** 3
    return units


def rows(residuals: dict, units: dict[str, float] | None = None) -> Tensor:
    """All rows of all constraints, (B, R): equalities, then the positive part of the inequalities (divided by
    units[name] for the names in units)."""
    units = units or {}
    parts = []
    for name, residual in residuals.items():
        parts += [
            residual.equalities,
            torch.relu(residual.inequalities) / units.get(name, 1.0),
        ]
    return torch.cat(parts, dim=-1)


def ordered_rows(residuals: dict, units: dict[str, float]) -> Tensor:
    """rows(), face constraints first, then the interferences (the names in units), (B, R)."""
    face = {n: r for n, r in residuals.items() if n not in units}
    interferences = {n: r for n, r in residuals.items() if n in units}
    parts = [rows(part, units) for part in (face, interferences) if part]
    return torch.cat(parts, dim=-1).to(torch.float64)


def ordered_jacobian(
    residuals: dict, units: dict[str, float], x: Tensor, check: Callable = lambda: None
) -> Tensor:
    """d ordered_rows / d x, (B, R, F). The face rows in one batched backward pass; each interference row in a plain
    backward pass of its own: a batched pass would replay the interference's large graph once per row (GBs).
    check() runs before each pass (it may raise Cancelled)."""
    face = {n: r for n, r in residuals.items() if n not in units}
    parts = [batched_jacobian(rows(face).to(torch.float64), x)] if face else []
    for name, residual in residuals.items():
        if name not in units:
            continue
        check()
        row = rows({name: residual}, units).to(torch.float64)  # (B, 1)
        if not row.requires_grad:  # no param moves the bodies (the within-bounds row)
            parts.append(torch.zeros_like(x)[:, None])
            continue
        (slope,) = torch.autograd.grad(
            row.sum(), x, retain_graph=True, allow_unused=True
        )  # design b's row reads design b's x only, so the sum keeps them apart
        parts.append(torch.zeros_like(x)[:, None] if slope is None else slope[:, None])
    return torch.cat(parts, dim=-2)


def cost(r: Tensor) -> Tensor:
    """rows . rows / 2 per design, (B,)."""
    return 0.5 * (r * r).sum(dim=-1)


def program(prog, free: list[str], x: Tensor):
    """prog with the free params set to x (B, F), as float64 [B, 1] tensors that keep the graph."""
    return prog.with_params(**{name: x[:, i : i + 1] for i, name in enumerate(free)})


def solve(
    prog,
    evaluate: Callable = evaluate_all,
    on_step: Callable | None = None,
    stop: Callable[[], bool] | None = None,
) -> dict[str, float]:
    """Move the free params until the rows are 0, every design (bounds.batch_size) on its own.

    Args:
        prog: The program; its YAML declares the constraints.
        evaluate: prog -> {name: Residual}.
        on_step: Called after every step with (params of design 0, worst design's cost, residuals of design 0's
            accepted pose). May raise Cancelled to stop; the solve then ends with the last step's params.
        stop: Polled before every evaluation and backward pass (Cancel, a time limit): True raises Cancelled, so a
            stop waits for one evaluation at most. The params of the last on_step stay.

    Returns:
        Free param name -> value of design 0.

    Raises:
        Cancelled: stop() returned True.
    """

    from torchcad.gui.constraints import tolerances

    def check() -> None:
        if stop is not None and stop():
            raise Cancelled

    free = free_params(prog)
    batch = prog.batch_size
    start = [float(prog.config["params"][name]) for name in free]
    device = prog.device  # CUDA: the compiled face fields
    x = (
        torch.tensor(start, dtype=torch.float64, device=device)
        .expand(batch, -1)
        .clone()
    )
    damping = torch.full((batch,), DAMPING, dtype=torch.float64, device=device)
    live = torch.ones(batch, dtype=torch.bool, device=device)  # designs still stepping
    units = interference_units(prog)
    for _ in range(STEPS):
        check()
        x = x.detach().requires_grad_(True)
        residuals = evaluate(program(prog, free, x))
        r = ordered_rows(residuals, units)
        now = cost(r.detach())
        bad = violated(residuals, tolerances(prog.config, residuals))
        live &= (now >= TOLERANCE) if bad is None else (now >= TOLERANCE) | bad
        if not live.any() or r.shape[-1] == 0:
            break
        J = ordered_jacobian(residuals, units, x, check).detach()
        A = J.transpose(-1, -2) @ J
        g = (J.transpose(-1, -2) @ r.detach()[..., None])[..., 0]
        diagonal = A.diagonal(dim1=-2, dim2=-1)
        scale = torch.maximum(
            diagonal, SCALE_FLOOR * diagonal.max(dim=-1, keepdim=True).values
        )
        scale = scale.clamp_min(SCALE_MIN)
        x = x.detach()
        accepted = residuals
        pending = live.clone()  # live designs that have not taken a step yet
        while pending.any():  # Marquardt: damp each param by its own curvature, so degrees and lengths mix
            delta = torch.linalg.solve(A + (damping[:, None] * scale).diag_embed(), -g)
            delta = torch.where(pending[:, None], delta, 0.0)
            check()
            tried = evaluate(program(prog, free, x + delta))
            trial = cost(ordered_rows(tried, units).detach())
            better = pending & (trial < now)
            x = torch.where(better[:, None], x + delta, x)
            if bool(better[0]):
                accepted = tried
            damping = torch.where(
                better, damping / 3, torch.where(pending, damping * 3, damping)
            )
            pending &= ~better
            live &= damping < MAX_DAMPING
            pending &= live
            now = torch.where(better, trial, now)
        if on_step is not None:
            on_step(design_zero(free, x), float(now.max()), accepted)
    return design_zero(free, x)


def design_zero(free: list[str], x: Tensor) -> dict[str, float]:
    """Design 0's free params as floats (what the YAML editor gets)."""
    return {name: float(x[0, i].detach()) for i, name in enumerate(free)}
