"""Routing overlay data extraction for the GUI Routing tab.

Pure numpy/torch + program-introspection logic, with no Qt or pyvista imports,
so it is unit testable headless (the Qt/viewport wiring lives in
:mod:`torchcad.gui.app`, the pyvista draw calls in
:mod:`torchcad.render.pyvista`).

Two kinds of routing decoration are pulled out of a built ``CADProgram``:

* **Ports** -- every :class:`~torchcad.datum.Port` datum carried by any declared
  shape node, deduplicated to one frame per distinct world placement. A single
  world port is reachable under several ``<node>.<datum>`` reference strings
  (e.g. ``motor.power_out`` and ``assembly.motor.power_out`` denote the same
  frame); all are collected as aliases and the shortest is taken as canonical.
* **Cables** -- every node whose built Shape exposes a ``centerline`` attribute
  (the ``cable`` / ``cable_path`` primitives). Its sampled centerline drives the
  spline overlay; the authored ``via`` knots and the centerline endpoints drive
  the knot markers; the polyline's discrete curvature gives a min bend radius.

Nodes are rebuilt on demand via ``program._build_single_shape`` (there is no
node cache), so this reaches intermediate nodes too -- a cable buried inside the
output union is still found.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

from torchcad.datum import Port
from torchcad.loader import substitute_params

logger = logging.getLogger(__name__)


@dataclass
class PortViz:
    """One world-placed port frame, with every reference string that denotes it.

    Attributes:
        canonical: Shortest ``<node>.<datum>`` reference (by dot count, then
            length) -- the key shown as the row label.
        aliases: All ``<node>.<datum>`` strings that resolve to this frame.
        origin: ``(3,)`` world origin.
        direction: ``(3,)`` unit world direction.
        up: ``(3,)`` unit world up axis, or ``None``.
    """

    canonical: str
    aliases: list[str]
    origin: np.ndarray
    direction: np.ndarray
    up: np.ndarray | None


@dataclass
class CableViz:
    """One routed cable, with the data its overlays and diagnostics need.

    Attributes:
        name: The cable's node name.
        centerline: ``(S, 3)`` sampled centerline points.
        knots: ``(K, 3)`` authored knots = ``[start, *via, end]`` in world.
        color: The cable's ``color:`` render hint, or ``None``.
        min_bend_radius: Smallest radius of curvature along the centerline
            (``inf`` if the cable is straight or too short to bend).
    """

    name: str
    centerline: np.ndarray
    knots: np.ndarray
    color: str | None
    min_bend_radius: float = field(default=float("inf"))


def _to_np(tensor, batch_idx: int = 0) -> np.ndarray:
    """Detach a ``[B, 3]`` (or ``[B, N, 3]``) tensor's batch element to numpy."""
    return tensor[batch_idx].detach().cpu().numpy().astype(np.float64)


def _port_key(origin: np.ndarray, direction: np.ndarray) -> tuple:
    """Hashable identity for a world port (rounded origin + direction)."""
    return (
        tuple(np.round(origin, 4).tolist()),
        tuple(np.round(direction, 4).tolist()),
    )


def _output_port_identities(program, batch_idx: int = 0) -> set[tuple]:
    """World placements of ports that survive into the program's output bodies.

    These are the only ports actually present in the final scene. Used to drop
    *phantom* construction frames -- e.g. a port declared on a node before the
    ``translate`` that places it still exists as its own (superseded) build, but
    must not be drawn at its pre-transform position.
    """
    try:
        program._build_shapes()
    except (ValueError, KeyError) as exc:
        # Expected: malformed or incomplete user YAML (missing/invalid output,
        # unresolved shape refs). The program has no output bodies to check
        # ports against, so fall back to an empty identity set (collect_ports
        # then keeps every declared frame rather than filtering phantoms).
        logger.debug(
            "routing: skipping phantom-frame filter, program build failed: %s", exc
        )
        return set()
    except Exception:
        # Unexpected internal failure -- do not silently degrade to an empty
        # filter, which would mask a real bug as a benign "no output ports"
        # state. Surface it with a traceback, then fall back so the GUI stays
        # alive.
        logger.exception("routing: unexpected error building shapes for port filtering")
        return set()
    if program._shapes is not None:
        bodies = list(program._shapes.values())
    elif program._shape is not None:
        bodies = [program._shape]
    else:
        bodies = []
    identities: set[tuple] = set()
    for shape in bodies:
        for datum in (getattr(shape, "datums", None) or {}).values():
            if isinstance(datum, Port):
                identities.add(
                    _port_key(
                        _to_np(datum.origin, batch_idx),
                        _to_np(datum.direction, batch_idx),
                    )
                )
    return identities


def collect_ports(program, batch_idx: int = 0) -> list[PortViz]:
    """Extract every distinct world port frame from a built program.

    Walks all declared shape nodes (rebuilding each on demand), reads their
    ``datums``, and deduplicates Ports by world placement so a frame reachable
    under several reference strings is drawn once and listed once. Placements
    that do not survive into an output body (pre-transform construction frames)
    are dropped, but their short reference aliases are still attached to the
    surviving world port they feed.

    Args:
        program: A ``CADProgram`` (already loaded; need not be meshed).
        batch_idx: Which batch element to read (default 0).

    Returns:
        One :class:`PortViz` per distinct world port, sorted by canonical key.
    """
    shapes_config = program.config.get("shapes", {})
    output_ids = _output_port_identities(program, batch_idx)
    grouped: dict[tuple, PortViz] = {}
    for node_name in shapes_config:
        try:
            shape = program._build_single_shape(node_name, shapes_config)
        except Exception:
            continue
        datums = getattr(shape, "datums", None) or {}
        for datum_key, datum in datums.items():
            if not isinstance(datum, Port):
                continue
            origin = _to_np(datum.origin, batch_idx)
            direction = _to_np(datum.direction, batch_idx)
            up = _to_np(datum.up, batch_idx) if datum.up is not None else None
            identity = _port_key(origin, direction)
            # Keep only frames that survive into an output body (drop phantom
            # pre-transform frames). If the output carries no ports at all, keep
            # everything rather than show an empty panel.
            if output_ids and identity not in output_ids:
                continue
            ref = f"{node_name}.{datum_key}"
            existing = grouped.get(identity)
            if existing is None:
                grouped[identity] = PortViz(
                    canonical=ref,
                    aliases=[ref],
                    origin=origin,
                    direction=direction,
                    up=up,
                )
            else:
                existing.aliases.append(ref)
                if existing.up is None and up is not None:
                    existing.up = up

    for viz in grouped.values():
        viz.aliases.sort(key=lambda r: (r.count("."), len(r), r))
        viz.canonical = viz.aliases[0]
    return sorted(grouped.values(), key=lambda v: v.canonical)


def min_bend_radius_polyline(centerline: np.ndarray) -> float:
    """Smallest radius of curvature along a polyline via local circumradius.

    For each interior triple ``(p[i-1], p[i], p[i+1])`` the circumradius is
    ``a*b*c / (4*Area)``; the minimum over all triples is the tightest bend.
    Near-collinear triples (zero area) contribute ``inf`` (locally straight).

    Args:
        centerline: ``(S, 3)`` polyline points.

    Returns:
        Minimum radius of curvature, or ``inf`` if ``S < 3`` or fully straight.
    """
    pts = np.asarray(centerline, dtype=np.float64)
    if pts.shape[0] < 3:
        return float("inf")
    best = float("inf")
    for i in range(1, pts.shape[0] - 1):
        p0, p1, p2 = pts[i - 1], pts[i], pts[i + 1]
        a = np.linalg.norm(p1 - p0)
        b = np.linalg.norm(p2 - p1)
        c = np.linalg.norm(p2 - p0)
        # Triangle area via cross product (robust to collinearity).
        area = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0))
        if area < 1e-12:
            continue  # locally straight -> infinite radius
        radius = (a * b * c) / (4.0 * area)
        best = min(best, radius)
    return best


def collect_cables(program, batch_idx: int = 0) -> list[CableViz]:
    """Extract every cable (centerline-bearing node) from a built program.

    Args:
        program: A ``CADProgram`` (already loaded; need not be meshed).
        batch_idx: Which batch element to read (default 0).

    Returns:
        One :class:`CableViz` per cable node, sorted by name.
    """
    shapes_config = program.config.get("shapes", {})
    cables: list[CableViz] = []
    for node_name, sdef in shapes_config.items():
        try:
            shape = program._build_single_shape(node_name, shapes_config)
        except Exception:
            continue
        centerline_t = getattr(shape, "centerline", None)
        if centerline_t is None:
            continue
        centerline = _to_np(centerline_t, batch_idx)

        # Authored knots = [start, *via, end]. start/end come from the resolved
        # endpoints (centerline ends); via is read from the YAML node directly
        # (authored in world coordinates).
        knot_list = [centerline[0]]
        via = sdef.get("via") if isinstance(sdef, dict) else None
        if via:
            for knot in via:
                resolved = substitute_params(knot, program.params)
                knot_list.append(np.asarray(resolved, dtype=np.float64))
        knot_list.append(centerline[-1])
        knots = np.asarray(knot_list, dtype=np.float64)

        color = sdef.get("color") if isinstance(sdef, dict) else None
        cables.append(
            CableViz(
                name=node_name,
                centerline=centerline,
                knots=knots,
                color=color,
                min_bend_radius=min_bend_radius_polyline(centerline),
            )
        )
    return sorted(cables, key=lambda c: c.name)


def ports_render_data(ports: list[PortViz], color: str = "cyan") -> list[tuple]:
    """Shape :class:`PortViz` list into ``(origin, direction, up, color, key)``.

    Matches the tuple layout the pyvista overlay helper consumes.
    """
    return [(p.origin, p.direction, p.up, color, p.canonical) for p in ports]


def cables_render_data(
    cables: list[CableViz], default_color: str = "orange"
) -> list[tuple]:
    """Shape :class:`CableViz` list into ``(centerline, knots, color, name)``."""
    return [(c.centerline, c.knots, c.color or default_color, c.name) for c in cables]
