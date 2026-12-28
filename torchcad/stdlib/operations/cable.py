"""cable operation: route a cubic-Hermite cable between two resolved ports.

Unlike the transform/CSG ops, ``cable`` does not wrap a Shape argument: it
resolves two ``Port`` references itself (via the program's ``lookup_shape``
callback, exactly like CSG ops resolve their children) and builds a fresh
primitive-like Shape. It is registered with ``@loadable_shape``; its ``start`` /
``end`` port refs and ``via`` knots are turned into ``Port`` / tensor arguments
by two-argument ``deserialize_args`` that receive the load-time ``LoadContext``.

Because it carries no Shape-typed argument it is automatically exempt from the
``DATUM_POLICY`` registry invariant (the invariant only covers loaders whose
factory takes a Shape): there is nothing to propagate/merge/drop. The result is
a plain cable solid with no datums of its own.

The geometry is the SAME cubic-Hermite + capsule-chain SDF that
``primitives.cable_path`` builds. The only differences are: (1) the knots are
``[start.origin, *via, end.origin]`` taken from the two resolved ports, and
(2) the endpoint tangents are *clamped* to the port directions (preserving the
port direction exactly, scaled to the adjacent chord length) so the cable
leaves each port along its direction.

YAML::

    wire_1:
      type: cable
      start: assembly.motor.power_out   # <node>.<namespaced datum key>
      end:   assembly.esc.power_in
      via:   [[5, 2, 0], [5, 5, 3]]     # optional intermediate knots
      radius: 1.5
      # optional: segments, min_bend_radius_warn
"""

import warnings
from collections.abc import Callable, Iterable
from typing import Any

import torch
from torch import Tensor

from torchcad.core import Shape
from torchcad.datum import Port
from torchcad.loader import LoadContext, deserialize_int, loadable_shape
from torchcad.stdlib.operations.blend_union import deserialize_float
from torchcad.stdlib.primitives import _deserialize_points, cable_path

# Not a Shape-wrapping op (resolves Port refs itself), so it carries no
# DATUM_POLICY -- it is automatically exempt from the registry invariant, which
# only covers loaders whose factory takes a Shape. The cable is a fresh solid
# and exposes no datums of its own.

LookupShape = Callable[[str], Shape]
"""Resolves a node name to its built Shape (the program's lookup callback)."""


def resolve_port_ref(
    ref: str,
    lookup_shape: LookupShape,
    available_nodes: Iterable[str],
) -> Port:
    """Resolve a ``<node>.<datum>`` reference to the world-placed ``Port``.

    The reference is split on the **first** ``.``: the left part is a program
    node name (node names are plain YAML keys with no dots), and the right part
    is the datum key on that node -- which CAN itself contain dots because CSG
    ``merge_datums`` namespaces child ports (e.g. ``motor.power_out``). So
    ``assembly.motor.power_out`` resolves to node ``assembly`` / datum key
    ``motor.power_out``, and a direct ``motor.power_out`` resolves to node
    ``motor`` / datum key ``power_out`` -- both correct under a first-dot split.

    Args:
        ref: A ``<node>.<datum>`` port reference string.
        lookup_shape: Callback that builds/returns a node's Shape by name.
        available_nodes: All defined node names (for the error message and to
            distinguish "no such node" from a downstream build failure).

    Returns:
        The resolved ``Port`` (already world-placed by Phase-2 propagation).

    Raises:
        ValueError: If ``ref`` has no ``.``; if the node is not defined; if the
            datum key is absent on that node; or if the resolved datum is not a
            ``Port``.
    """
    if not isinstance(ref, str) or "." not in ref:
        raise ValueError(
            f"cable port ref must be '<node>.<datum>' (got {ref!r}). The left "
            "part is a program node, the right part is its (possibly namespaced) "
            "port key, e.g. 'assembly.motor.power_out'."
        )

    head, tail = ref.split(".", 1)
    nodes = set(available_nodes)
    if head not in nodes:
        raise ValueError(
            f"port ref '{ref}': '{head}' is not a defined shape node. "
            f"Available nodes: {sorted(nodes)}."
        )

    shape = lookup_shape(head)
    datums = getattr(shape, "datums", {}) or {}
    if tail not in datums:
        raise ValueError(
            f"port ref '{ref}': node '{head}' has no datum '{tail}'. "
            f"Available datum keys on '{head}': {sorted(datums)}. "
            "(Reference a port off the node where merge_datums has namespaced "
            "it, e.g. 'assembly.motor.power_out'.)"
        )

    datum = datums[tail]
    if not isinstance(datum, Port):
        raise TypeError(
            f"port ref '{ref}': datum '{tail}' on node '{head}' is a "
            f"{type(datum).__name__}, not a Port. Cable endpoints must be Ports."
        )
    return datum


def _check_cable_def(shape_def: dict[str, Any]) -> None:
    for key in ("start", "end"):
        val = shape_def.get(key)
        if not isinstance(val, str):
            raise TypeError(
                f"cable requires a string '{key}' port ref "
                f"'<node>.<datum>' (got {val!r}). Example:\n"
                "  type: cable\n"
                "  start: assembly.motor.power_out\n"
                "  end: assembly.esc.power_in\n"
                "  radius: 1.5"
            )
    if shape_def.get("radius") is None:
        raise ValueError(
            "cable requires a 'radius'. Example:\n"
            "  type: cable\n"
            "  start: assembly.motor.power_out\n"
            "  end: assembly.esc.power_in\n"
            "  radius: 1.5"
        )


def _deserialize_port(val: Any, ctx: LoadContext) -> Port:
    """Resolve a ``<node>.<datum>`` YAML port ref to its world-placed ``Port``."""
    return resolve_port_ref(val, ctx.lookup_shape, ctx.available_nodes)


@loadable_shape(
    check_shape_def=_check_cable_def,
    deserialize_args={
        "start": _deserialize_port,
        "end": _deserialize_port,
        "via": _deserialize_points,
        "segments": deserialize_int,
        "min_bend_radius_warn": deserialize_float,
    },
)
def cable(
    start: Port,
    end: Port,
    radius: Tensor,
    via: Tensor | None = None,
    segments: int = 64,
    min_bend_radius_warn: float | None = None,
) -> Shape:
    """Route a cubic-Hermite cable between two ports.

    Knots are ``[start.origin, *via, end.origin]``. The endpoint tangents are
    clamped to the port directions: the unit port direction is preserved exactly
    and scaled to the length of the adjacent chord (matching the Catmull-Rom
    interior tangent scale), so the cable leaves each port along its direction
    without an endpoint-curvature artifact. Interior ``via`` tangents come from
    the Catmull-Rom finite difference. The SDF is the same capsule-chain field
    as :func:`torchcad.stdlib.primitives.cable_path`; the returned Shape also
    exposes the sampled centerline (see below).

    Convention: a port's ``direction`` is the cable's **flow direction** at that
    end -- the cable leaves the start port along ``+start.direction`` and
    continues *through* the end port along ``+end.direction``. To connect
    two connectors that face each other, the end port's ``direction`` must point
    in the cable's direction of travel (into/through the end component), NOT back
    outward; otherwise the clamped tangent makes the spline overshoot or hook
    past the connector.

    Args:
        start: ``Port`` at the cable start; its ``direction`` clamps the
            start tangent.
        end: ``Port`` at the cable end; its ``direction`` clamps the end
            tangent.
        radius: ``[B, 1]`` tensor - constant cable radius.
        via: Optional ``[B, V, 3]`` tensor of intermediate knots.
        segments: Number of line segments sampled along the spline.
        min_bend_radius_warn: If set, emit a ``warnings.warn`` when the spline's
            minimum bend radius falls below this threshold. ``None`` disables the
            check.

    Returns:
        A cable Shape (``sdf_fn: [B, N, 3] -> [B, N]``) with two extra plain
        attributes that the SDF never reads (SDF-invariant, like datums):
            ``centerline``: ``[B, segments + 1, 3]`` sampled centerline points.
            ``centerline_points``: ``Callable[[int], Tensor]`` resampling ``n``
            evenly spaced centerline points as ``[B, n, 3]``.

    Raises:
        ValueError: If batch sizes disagree or ``via`` is not ``[B, V, 3]``.
    """
    start_origin = start.origin  # [B, 3]
    end_origin = end.origin  # [B, 3]
    batch_size = start_origin.shape[0]

    knot_list = [start_origin.unsqueeze(1)]  # [B, 1, 3]
    if via is not None:
        if via.dim() != 3 or via.shape[2] != 3:
            raise ValueError(
                f"cable 'via' must be a [B, V, 3] tensor of intermediate knots "
                f"(got shape {list(via.shape)})."
            )
        if via.shape[0] != batch_size:
            raise ValueError(
                f"cable 'via' batch size {via.shape[0]} must match the ports' "
                f"batch size {batch_size}."
            )
        knot_list.append(via)
    knot_list.append(end_origin.unsqueeze(1))
    knots = torch.cat(knot_list, dim=1)  # [B, M, 3]

    # Clamped endpoint tangents: preserve the unit port DIRECTION exactly, scale
    # to the adjacent chord length (Catmull-Rom interior scale).
    chord_start = (knots[:, 1] - knots[:, 0]).norm(dim=-1, keepdim=True)  # [B, 1]
    chord_end = (knots[:, -1] - knots[:, -2]).norm(dim=-1, keepdim=True)  # [B, 1]
    start_tangent = start.direction * chord_start  # [B, 3]
    end_tangent = end.direction * chord_end  # [B, 3]

    if min_bend_radius_warn is not None:
        # Deferred import: measure.curvature imports primitives, which imports
        # this module -- a top-level import would be circular.
        from torchcad.measure.curvature import min_bend_radius

        mbr = min_bend_radius(
            knots, start_tangent=start_tangent, end_tangent=end_tangent
        )  # [B]
        worst = float(mbr.min().item())
        if worst < min_bend_radius_warn:
            warnings.warn(
                f"cable min bend radius {worst:.4g} is below the warn threshold "
                f"{min_bend_radius_warn:.4g}. Add 'via' knots or relax the port "
                "directions to ease the bend.",
                stacklevel=3,  # past the @loadable_shape wrapper
            )

    return cable_path(
        points=knots,
        radius=radius,
        start_tangent=start_tangent,
        end_tangent=end_tangent,
        segments=segments,
    )
