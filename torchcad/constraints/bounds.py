"""Within bounds: the bodies a constraint reads stay inside the program bounds. Private to torchcad.constraints.

No YAML key. prog.evaluate_constraints adds one row "within bounds" over the bodies whose faces the face constraints
read, prog.evaluate_interferences one over the bodies of the interferences.

reach past a bounds face (outward normal n, the face at n.x = b) = max of n.x over the body's material (f <= 0) - b.
value = s^3 * sum over the bodies of relu(max over the 6 faces of reach), s = interference.cell_scale at the YAML's
finest interference resolution (BASE_RES without one). Each body outside keeps its own slope: moving it out by t
raises the value by s^3 t, also when it is fully outside.

Search (no grad; each design and seed takes its own steps, so a design reads the same alone or in a batch):
- seeds: the centres of the interference octree's entry grid over the bounds (BASE_RES^3), pulled onto the body by
  Newton steps x - f grad f / |grad f|^2 (at most SEED_STEPS; a seed in the material stays). A distance field pulls
  them onto a body fully outside the bounds as well. A seed stuck where Newton stalls (a ridge of a CSG field) takes
  no part.
- per face, ascent from the TRACKS = 9 seeds on the body with the largest n.x: project x + mu n onto the body (PROJECT_STEPS
  Newton steps), score = n.x minus the Newton distance left; keep it when the score grows by more than the touch
  depth (64 ulps of the bounds, interference.touch_depth) and double mu (at most the bounds diagonal), else
  quarter mu. A seed stops when the score stays within the touch depth, when mu drops below it, or after
  ASCENT_STEPS. The face keeps its best seed: on a strongly non-convex body a local farthest point (value too small,
  still > 0 once the body crosses).

Reading: at x = x* + s n, a cell scale outside the farthest point x*, where the field is smooth even when x* is on an
edge or corner. reach = n.x - f(x) / |grad f| - b, with the param slope only through f (envelope): for a distance
field that is the reach at x* and d reach / d param = -(df / d param) / |grad f|.
"""

from typing import cast

import torch
from torch import Tensor

from torchcad.constraints import Residual
from torchcad.constraints.declare import interferences
from torchcad.constraints.interference import (
    BASE_RES,
    cell_scale,
    entry_grid,
    off_kink,
    region_of,
    touch_depth,
    value_and_grad,
)
from torchcad.program import CADProgram

NAME = "within bounds"  # the row name
TRACKS = 9  # ascents per face, from the seeds on the body with the largest n.x
SEED_STEPS = 32  # Newton steps at most to pull the seeds onto the body
PROJECT_STEPS = 2  # Newton steps per ascent projection
ASCENT_STEPS = 60  # ascent steps at most
FACES = ("+x", "-x", "+y", "-y", "+z", "-z")


def resolution(config: dict) -> int:
    """The resolution that sets s: the finest of the YAML's interferences, BASE_RES without one."""
    return max(
        (spec.resolution for spec in interferences(config).values()), default=BASE_RES
    )


def scale(config: dict) -> float:
    """s, the cell scale of the rows."""
    return cell_scale(region_of(config), resolution(config))


def face_bodies(residuals: dict) -> list[str]:
    """The bodies whose faces the residuals read (the first part of each face path), in order."""
    out = [path.split("/")[0] for r in residuals.values() for path in r.faces]
    return list(dict.fromkeys(out))


def interference_bodies(config: dict, names) -> list[str]:
    """The bodies of the named interferences, in order. A swept entry (path:) counts only its static body: every
    overlap with it lies where it is, inside the bounds, wherever the moving body goes."""
    every = interferences(config)
    return list(
        dict.fromkeys(
            body
            for name in names
            for body in (
                every[name].bodies[1:] if every[name].path else every[name].bodies
            )
        )
    )


def evaluate(prog: CADProgram, bodies: list[str]) -> dict[str, Residual]:
    """The one row over the bodies, in the params' float type, with the graph to them. {} for no bodies.

    Returns:
        "within bounds" -> Residual: equalities (B, 0), inequalities (B, 1) = the value, points = two per body in
        the order of bodies [the farthest point past its worst face, the farthest point along the opposite normal]
        (B, 3) each, NaN where that body reaches at most the touch depth past the bounds, faces = the bodies.

    Raises:
        ValueError: A declared constraint is named "within bounds".
    """
    from torchcad.compiler.dispatch import body_shape
    from torchcad.constraints.face import params_dtype

    if not bodies:
        return {}
    if NAME in (prog.config.get("constraints") or {}):
        raise ValueError(
            f"constraint {NAME!r}: this name is the automatic within-bounds row. Rename the constraint."
        )
    dtype = params_dtype(prog)
    region = region_of(prog.config)
    s = scale(prog.config)
    values, points = [], []
    for body in bodies:
        value, pq = within(
            body_shape(prog, body), region, s, dtype, prog._build_device()
        )
        values.append(value.to(dtype).reshape(-1))
        points += [p.to(dtype) for p in pq]
    B = max([prog.batch_size] + [v.shape[0] for v in values])
    value = cast(Tensor, sum(v.expand(B) for v in values)).reshape(B, 1)
    points = [p.expand(B, 3) for p in points]
    return {NAME: Residual(value.new_zeros(B, 0), value, points, list(bodies))}


def within(
    f, region, s: float, dtype=torch.float64, device=None
) -> tuple[Tensor, list[Tensor]]:
    """The value [B] of field f ([B, N, 3] -> [B, N]) in the box region = (lo, hi), and the points [p, q] (see
    evaluate).

    Raises:
        RuntimeError: No seed reached the body's material (an empty body, or a field with no slope toward it).
    """
    lo = torch.as_tensor(region[0], dtype=dtype, device=device)
    hi = torch.as_tensor(region[1], dtype=dtype, device=device)
    normals, offsets = _faces(lo, hi)
    touch = touch_depth(region, dtype)
    best = _farthest(
        f,
        entry_grid(region, BASE_RES, dtype, device)[0],
        normals,
        (hi - lo).norm().item(),
        touch,
    )  # [B, 6, 3]
    if bool(best.isnan().any()):
        raise RuntimeError(
            "within bounds: no search point reached the body's material from the bounds faces. Is the body empty, "
            "or far outside the bounds?"
        )
    reading = best + s * normals
    _, g = value_and_grad(f, reading)
    v = off_kink(f, reading)
    reach = (reading * normals).sum(-1) - offsets - v / g.norm(dim=-1)  # [B, 6]
    value = s**3 * torch.relu(reach.amax(-1))
    with torch.no_grad():
        worst = reach.detach().argmax(-1)  # [B]
        rows = torch.arange(best.shape[0], device=best.device)
        p, q = (
            best[rows, worst],
            best[rows, worst ^ 1],
        )  # FACES pairs: +k at 2k, -k at 2k + 1
        hold = (reach.detach().amax(-1) <= touch)[:, None]
        points = [torch.where(hold, torch.nan, p), torch.where(hold, torch.nan, q)]
    return value, points


def _faces(lo: Tensor, hi: Tensor) -> tuple[Tensor, Tensor]:
    """Outward normals [6, 3] of the bounds faces (FACES order) and their offsets b [6] (face: n.x = b)."""
    eye = torch.eye(3, dtype=lo.dtype, device=lo.device)
    normals = torch.stack([sign * eye[k] for k in range(3) for sign in (1, -1)])
    offsets = torch.stack([v for k in range(3) for v in (hi[k], -lo[k])])
    return normals, offsets


def _newton(f, x: Tensor, steps: int) -> tuple[Tensor, Tensor]:
    """Points x moved onto the body by steps Newton steps x - relu(f) grad f / |grad f|^2 (a point in the material
    stays), and their score: n.x minus the Newton distance left, relu(f) / |grad f| (add n.x)."""
    for _ in range(steps):
        v, g = value_and_grad(f, x)
        x = x - (torch.relu(v) / (g * g).sum(-1))[..., None] * g
    v, g = value_and_grad(f, x)
    return x, -torch.relu(v) / g.norm(dim=-1)


def _farthest(f, seeds: Tensor, normals: Tensor, size: float, touch: float) -> Tensor:
    """The search: per normal the farthest material point along it [B, 6, 3], detached (NaN: no seed reached the
    body)."""
    with torch.no_grad():
        # seeds onto the body; a seed in or on the material stays
        x = seeds[None]
        v, g = value_and_grad(f, x)
        x = x.expand(v.shape[0], -1, -1).clone()
        v, g = v.clone(), g.expand(v.shape[0], -1, -1).clone()  # written in place below
        for _ in range(SEED_STEPS):
            cols = (v > touch).any(0).nonzero()[:, 0]
            if cols.numel() == 0:
                break
            out = (v[:, cols] > touch)[..., None]
            step = (torch.relu(v[:, cols]) / (g[:, cols] ** 2).sum(-1))[..., None] * g[
                :, cols
            ]
            x[:, cols] = torch.where(out, x[:, cols] - step, x[:, cols])
            v[:, cols], g[:, cols] = value_and_grad(f, x[:, cols])
        on = (v <= touch) & torch.isfinite(x).all(-1)  # [B, S]
        # per normal, start from the TRACKS seeds on the body with the largest n.x: tracks [B, 6 * TRACKS]
        B, S = on.shape
        start = torch.where(
            on[:, None], torch.einsum("bsk,fk->bfs", x, normals), -torch.inf
        )
        score, i = start.topk(min(TRACKS, S), dim=-1, sorted=True)  # [B, 6, K]
        K = i.shape[-1]
        x = (
            x[:, None]
            .expand(B, 6, S, 3)
            .gather(2, i[..., None].expand(B, 6, K, 3))
            .reshape(B, 6 * K, 3)
        )
        n = normals.repeat_interleave(K, 0)  # [6 * K, 3]
        score = score.reshape(B, 6 * K)
        live = score > -torch.inf
        mu = torch.full(live.shape, size, dtype=x.dtype, device=x.device)
        for _ in range(ASCENT_STEPS):
            cols = live.any(0).nonzero()[:, 0]
            if cols.numel() == 0:
                break
            p, left = _newton(
                f, x[:, cols] + mu[:, cols, None] * n[cols], PROJECT_STEPS
            )
            trial = (p * n[cols]).sum(-1) + left
            ok = torch.isfinite(trial)
            gain = torch.where(ok, trial - score[:, cols], -torch.inf)
            was = live[:, cols]
            up = was & (gain > touch)
            same = was & (gain.abs() <= touch)
            x[:, cols] = torch.where(up[..., None], p, x[:, cols])
            score[:, cols] = torch.where(up, trial, score[:, cols])
            m = mu[:, cols]
            mu[:, cols] = torch.where(
                up, (2 * m).clamp(max=size), torch.where(was & ~same, m / 4, m)
            )
            live[:, cols] = was & ~same & (mu[:, cols] >= touch)
        # per normal the track with the largest score
        score = score.reshape(B, 6, K)
        j = score.argmax(-1)  # [B, 6]
        best = x.reshape(B, 6, K, 3).gather(2, j[..., None, None].expand(B, 6, 1, 3))[
            :, :, 0
        ]
        found = score.amax(-1) > -torch.inf
        return torch.where(found[..., None], best, torch.nan)
