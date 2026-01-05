"""The constraints of the Assembly tab, without Qt: row colors, face colors, row text, measured points.

Every entry of the YAML's `constraints:` is one row. The faces a constraint reads (Residual.faces) are painted in
its row color on the Feature mesh (FeatureLabels.tri_face / face_names), the rest of each body is see-through. An
interference row (one value, ok when it is 0) reads no faces: while it is violated its two bodies are tinted.
After them one automatic "within bounds" row over the bodies the constraints read (constraints/bounds.py): each body
that reaches past the bounds is tinted the same way.
"""

import re

import numpy as np

from torchcad.constraints.bounds import FACES, NAME, resolution
from torchcad.constraints.declare import interferences
from torchcad.constraints.interference import region_of, touch_tolerance
from torchcad.gui.mesher import FeatureLabels

# One color per constraint, cycled (Okabe-Ito without black: the measured points are black).
COLORS = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7"]
SEE_THROUGH = (
    0.25  # opacity of the faces no constraint reads, when the YAML has constraints
)
OK = 1e-4  # a row holds when |equality| and the positive part of an inequality are at most this
INTERFERENCE = "interference"  # its row holds at touch_tolerance (the value is tiny near touch, any OK would hide it)
WITHIN = (
    NAME  # the kind of the automatic row: ok at touch_tolerance, as an interference
)
TINT = "#D62728"  # the bodies of a violated interference or within-bounds row


def entry_types(config: dict) -> dict[str, str]:
    """The `constraints:` entries of a config: name -> type, in YAML order. {} if it has none."""
    entries = config.get("constraints") or {}
    if not isinstance(entries, dict):
        return {}
    return {
        name: str(spec.get("type", "?")) if isinstance(spec, dict) else "?"
        for name, spec in entries.items()
    }


def kinds(names: dict[str, str], residuals: dict) -> dict[str, str]:
    """The rows of the dock: the declared names (name -> type), then the within-bounds rows of the residuals."""
    extra = {NAME: WITHIN} if NAME in residuals and NAME not in names else {}
    return {**names, **extra}


def interference_pairs(config: dict) -> dict[str, list[str]]:
    """The `type: interference` entries of a config: name -> its two body names, in YAML order."""
    entries = config.get("constraints") or {}
    if not isinstance(entries, dict):
        return {}
    return {
        name: [str(body) for body in spec.get("bodies") or []]
        for name, spec in entries.items()
        if isinstance(spec, dict) and spec.get("type") == INTERFERENCE
    }


def tolerances(config: dict, residuals: dict) -> dict[str, float]:
    """Interference and within-bounds row name -> the largest value that reads as touch, in the float type of its
    residual (Measure float32, Solve float64): s^3 times a depth of 64 ulps of the bounds
    (interference.touch_tolerance), once per body for the within-bounds row. Solve stops on the same rule."""
    region = region_of(config)
    out = {}
    within = residuals.get(NAME)
    if within is not None and NAME not in (config.get("constraints") or {}):
        dtype = within.inequalities.dtype
        out[NAME] = touch_tolerance(region, resolution(config), dtype) * len(
            within.faces
        )
    for name, spec in interferences(config).items():
        if name in residuals:
            dtype = residuals[name].inequalities.dtype
            out[name] = touch_tolerance(region, spec.resolution, dtype)
    return out


def tinted_bodies(
    residuals: dict,
    bodies: dict[str, list[str]],
    only: str | None = None,
    tolerance: dict[str, float] | None = None,
) -> set[str]:
    """The bodies of the interference and within-bounds rows that do not hold (only the clicked row's, if any).

    Args:
        residuals: Constraint name -> Residual.
        bodies: Interference name -> its two bodies (interference_pairs).
        only: The clicked row, or None for all rows.
        tolerance: Interference name -> its touch value (tolerances); missing: 0.

    Returns:
        Body names.
    """
    tolerance = tolerance or {}
    out: set[str] = set()
    for name, pair in bodies.items():
        if only is not None and name != only:
            continue
        if name in residuals and not holds(
            residuals[name], INTERFERENCE, tolerance.get(name, 0.0)
        ):
            out.update(pair)
    within = residuals.get(NAME)
    if within is None or (only is not None and only != NAME):
        return out
    if not holds(within, WITHIN, tolerance.get(NAME, 0.0)):
        out.update(outside_bodies(within))
    return out


def outside_bodies(residual) -> list[str]:
    """The bodies of the within-bounds row that reach past the bounds, design 0 (their points are not NaN)."""
    return [
        body
        for i, body in enumerate(residual.faces)
        if bool(residual.points[2 * i][0].isfinite().all())
    ]


def row_color(index: int) -> str:
    """The color of row `index`."""
    return COLORS[index % len(COLORS)]


def same_face(path: str) -> str:
    """A tap path without its call numbers: "a/swept/p#2/right" -> "a/swept/p/right". A node called twice (e.g. a
    revolve's profile) gives one YAML face two paths; both are painted."""
    return re.sub(r"#\d+", "", path)


def face_colors(residuals: dict, only: str | None = None) -> dict[str, str]:
    """Face path (without call numbers) -> the color of the first constraint that reads it.

    Args:
        residuals: Constraint name -> Residual, in row order.
        only: Paint this constraint's faces only (a clicked row), or None for all.

    Returns:
        Path -> hex color.
    """
    out: dict[str, str] = {}
    for index, (name, residual) in enumerate(residuals.items()):
        if (only is not None and name != only) or name == NAME:
            continue  # the within-bounds row's faces are body names
        for path in residual.faces:
            out.setdefault(same_face(path), row_color(index))
    return out


def face_rgba(
    labels: FeatureLabels, colors: dict[str, str], solid, tinted: bool = False
) -> np.ndarray:
    """Per face of a body its color: the constraint color (opaque) for a face in `colors` or a blend sub-face of
    one, else the body's solid color at SEE_THROUGH (TINT for a body of a violated interference).

    Args:
        labels: The body's labels.
        colors: Face path -> hex color (face_colors).
        solid: The body's (r, g, b), 0..255.
        tinted: The body is one of a violated interference row's bodies.

    Returns:
        (F, 4) uint8 RGBA, at least one row (as the face lookup table).
    """
    names = labels.face_names
    count = max(len(names), 1)
    rest = hex_rgb(TINT) if tinted else list(solid)
    rgba = np.tile([*rest, round(255 * SEE_THROUGH)], (count, 1)).astype(np.uint8)
    for f, name in enumerate(names):
        parent = int(labels.face_parent[f]) if f < len(labels.face_parent) else -1
        key = same_face(name)
        if key not in colors and parent >= 0:
            key = same_face(
                names[parent]
            )  # a blend sub-face "blend|fa|fb" of a constrained blend
        if key in colors:
            rgba[f] = [*hex_rgb(colors[key]), 255]
    return rgba


def hex_rgb(color: str) -> list[int]:
    """ "#RRGGBB" -> [r, g, b]."""
    return [int(color[i : i + 2], 16) for i in (1, 3, 5)]


def worst(residual) -> float:
    """The largest |equality| or positive inequality of design 0, 0 for no rows."""
    values = [abs(v) for v in residual.equalities[0].tolist()]
    values += [max(v, 0.0) for v in residual.inequalities[0].tolist()]
    return max(values, default=0.0)


def holds(residual, kind: str | None = None, tolerance: float = 0.0) -> bool:
    """Whether every row of design 0 holds: within OK, an interference at value <= tolerance (its touch value,
    tolerances)."""
    if kind in (INTERFERENCE, WITHIN):
        return worst(residual) <= tolerance
    return worst(residual) <= OK


def row_text(
    name: str, kind: str, residual, tolerance: float = 0.0, config: dict | None = None
) -> str:
    """The list text of one constraint: name, type, ok or x, then its rows of design 0.

    Args:
        name: Constraint name.
        kind: Its `type:`.
        residual: Its Residual, or None while it is not measured yet.
        tolerance: An interference's or within-bounds row's touch value (tolerances).
        config: The YAML as a dict: a violated within-bounds row then says which face it crosses (within_text).

    Returns:
        Two lines (the within-bounds row: the name, then a line per body past the bounds).
    """
    if residual is None:
        return f"{name}  ({kind})\n   ..."
    mark = "ok" if holds(residual, kind, tolerance) else "x"
    if kind == INTERFERENCE or (
        kind == WITHIN and (mark == "ok" or "bounds" not in (config or {}))
    ):
        return f"{name}  ({kind})  {mark}\n   value {residual.inequalities[0, 0].item():.3g}"
    if kind == WITHIN:
        return f"{name}  ({kind})  {mark}\n   {within_text(residual, config)}"
    eq = " ".join(f"{v:.3g}" for v in residual.equalities[0].tolist())
    ineq = " ".join(f"{v:.3g}" for v in residual.inequalities[0].tolist())
    return f"{name}  ({kind})  {mark}\n   eq [{eq}]  ineq [{ineq}]"


def within_text(residual, config: dict) -> str:
    """Why the within-bounds row does not hold, design 0, one line per body past the bounds: the bounds face it
    reaches past and how far, or "bounds too small" when the body is wider than the bounds along that axis (it
    cannot fit, wherever it moves: a fixed body such as a ground plane larger than the bounds, which the row then
    reads violated for good).

    Reads each body's two points: the farthest point past its worst face and the farthest along the opposite normal.
    """
    bodies = outside_bodies(residual)
    if not bodies:
        return f"value {residual.inequalities[0, 0].item():.3g}"
    bounds = config["bounds"]
    lo = [float(bounds[k][0]) for k in "xyz"]
    hi = [float(bounds[k][1]) for k in "xyz"]
    lines = []
    for i, body in enumerate(residual.faces):
        if body not in bodies:
            continue
        p, q = (
            residual.points[2 * i][0].tolist(),
            residual.points[2 * i + 1][0].tolist(),
        )
        reach = [v for k in range(3) for v in (p[k] - hi[k], lo[k] - p[k])]
        face = max(range(6), key=lambda f: reach[f])
        axis = face // 2
        wide, width = abs(p[axis] - q[axis]), hi[axis] - lo[axis]
        if wide > width:
            lines.append(
                f"bounds too small for {body}: it is {wide:.3g} wide along {'xyz'[axis]}, the bounds "
                f"{width:.3g}. Widen the bounds."
            )
        else:
            lines.append(
                f"{body} reaches {reach[face]:.3g} past the {FACES[face]} bounds face: move it in, or if it is "
                "fixed the bounds are too small for it"
            )
    return "\n   ".join(lines)


def measured_points(residuals: dict) -> np.ndarray:
    """The points where the rows were measured, design 0, (P, 3), without NaN points (an interference of a design
    without overlap)."""
    points = [p[0].tolist() for residual in residuals.values() for p in residual.points]
    points = np.array(points, dtype=float).reshape(-1, 3)
    return points[np.isfinite(points).all(axis=1)]


CLOSEST_TIMES = 65  # path times the closest approach of a clear swept row is sampled at (t = 0, 1/64, ..., 1)
CLOSEST_GRID = 96  # grid points per axis over the bounds, for the surface points of the static body
CLOSEST_SNAPS = (
    3  # Newton steps that move the grid points near the static surface onto it
)


def closest_time(prog, name: str) -> tuple[float, float]:
    """The closest approach of the clear swept interference row name, design 0: (t, gap). Points on the surface of
    the static body (grid points near it, snapped onto it), gap = the smallest moving-body field value at those
    points over the sampled path times. For exact SDFs that is the gap, up to the spacing of the points. GUI only:
    shows where a row that reads 0 comes closest to touch."""
    import torch

    from torchcad.compiler.dispatch import body_shape
    from torchcad.constraints.face import params_dtype
    from torchcad.constraints.swept import moving_field, path_of

    spec = interferences(prog.config)[name]
    dtype, device = params_dtype(prog), prog._build_device()
    lo, hi = region_of(prog.config)
    axes = [
        torch.linspace(lo[k], hi[k], CLOSEST_GRID, dtype=dtype, device=device)
        for k in range(3)
    ]
    spacing = max((hi[k] - lo[k]) / (CLOSEST_GRID - 1) for k in range(3))
    grid = torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)
    batch = prog.batch_size
    moving_body, static_body = (body_shape(prog, body) for body in spec.bodies)
    moving = moving_field(moving_body, path_of(prog, name, spec), 1.0)
    with torch.no_grad():
        near = static_body(grid.expand(batch, -1, -1))[0].abs() <= spacing
    surface = grid[near]
    for _ in range(CLOSEST_SNAPS):
        x = surface.detach().expand(batch, -1, -1).requires_grad_(True)
        f = static_body(x)
        (g,) = torch.autograd.grad(f.sum(), x)
        f, g = f[0].detach(), g[0].detach()
        surface = surface - (f / (g * g).sum(-1).clamp_min(1e-24))[:, None] * g
    points = surface.expand(batch, -1, -1)
    best_t, best_gap = 0.0, float("inf")
    with torch.no_grad():
        for t in torch.linspace(0.0, 1.0, CLOSEST_TIMES).tolist():
            time = points.new_full((*points.shape[:2], 1), t)
            gap = float(moving(torch.cat([points, time], -1))[0].min())
            if gap < best_gap:
                best_t, best_gap = t, gap
    return best_t, best_gap
