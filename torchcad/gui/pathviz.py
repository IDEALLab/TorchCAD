"""Geometry helpers for the GUI path-scrub overlay.

Pure numpy/torch math, with no Qt or pyvista imports, so the logic is unit
testable headless. The Qt and viewport wiring lives in :mod:`torchcad.gui.app`.

A motion path (``LinearPath`` / ``CubicBezierPath`` / ``BSplinePath`` from
:mod:`torchcad.transform.paths`) exposes ``pose_at(t) -> (translation,
rotation_vector_deg)``. The moving body is meshed once at its placed (t = 0) pose
and re-posed by the path's rigid transform — rotate about the origin, then
translate — exactly as ``move_along_path`` / ``render_path`` do, so the GUI
preview matches the SDF semantics without re-meshing per frame.
"""

from __future__ import annotations

import numpy as np


def pose_matrix(path, t: float, batch_idx: int = 0) -> np.ndarray:
    """4x4 homogeneous pose applied to the moving body at parameter ``t``.

    Mirrors ``render_path``: rotate about the origin, then translate. The
    returned matrix ``M`` satisfies ``v_posed = (M @ [vx, vy, vz, 1])[:3]``, so
    it can be handed straight to a VTK/pyvista actor's ``user_matrix``.

    Args:
        path: Any object exposing ``batch_size`` and
            ``pose_at(t) -> (translation [B, 3], rotation_vector_deg [B, 3] | None)``.
        t: Path parameter, conventionally in ``[0, 1]``.
        batch_idx: Which batch element to read (default 0).

    Returns:
        A ``(4, 4)`` float64 homogeneous transform.
    """
    from torchcad.render.path_animation import _pose

    rotation, translation = _pose(path, t, batch_idx)
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = rotation
    matrix[:3, 3] = translation
    return matrix


def path_polyline(
    path, base_mean, n_points: int = 64, batch_idx: int = 0
) -> np.ndarray:
    """Trajectory of the moving body's centroid over ``t`` in ``[0, 1]``.

    Args:
        path: Path object (see :func:`pose_matrix`).
        base_mean: ``(3,)`` centroid of the moving body at its placed pose.
        n_points: Number of samples along the path (default 64).
        batch_idx: Which batch element to read (default 0).

    Returns:
        An ``(n_points, 3)`` float64 array of centroid positions.
    """
    base_mean = np.asarray(base_mean, dtype=np.float64)
    points = []
    for t in np.linspace(0.0, 1.0, n_points):
        matrix = pose_matrix(path, float(t), batch_idx)
        points.append(matrix[:3, :3] @ base_mean + matrix[:3, 3])
    return np.asarray(points, dtype=np.float64)


def sequence_fixed_poses(body_order: list[str], active_index: int) -> dict[str, float]:
    """Fixed path parameter for each non-active body in a disassembly sequence.

    Steps run in declaration order. When step ``active_index`` is being scrubbed,
    every earlier step's body is already removed (held at ``t = 1``) and every
    later step's body has not moved yet (held at ``t = 0``). The active body is
    omitted — the caller scrubs it with the slider.

    Args:
        body_order: Moving-body names in path declaration order.
        active_index: Index of the active step within ``body_order``.

    Returns:
        ``{body_name: t}`` for every body except the active one.
    """
    poses: dict[str, float] = {}
    for index, body in enumerate(body_order):
        if index == active_index:
            continue
        poses[body] = 1.0 if index < active_index else 0.0
    return poses


def infer_moving_static(shape_ref: str, body_names: list[str]) -> tuple[str, list[str]]:
    """Split the output bodies into the path-moved one and the static rest.

    The moving body is whichever shape the path is bound to
    (``paths.<name>.shape``); every other output body is treated as a static
    obstacle. A single-output program is meshed in the GUI under the actor name
    ``"body"`` (see :func:`torchcad.gui.mesher._to_bodies`), so fall back to the
    sole body when the shape ref is not itself an output-body name.

    Args:
        shape_ref: The shape the path moves (``paths.<name>.shape``).
        body_names: The GUI's current output-body / actor names.

    Returns:
        ``(moving_name, static_names)``.
    """
    if shape_ref in body_names:
        moving = shape_ref
    elif len(body_names) == 1:
        moving = body_names[0]
    else:
        moving = shape_ref  # best effort; the caller guards on actor presence
    static = [name for name in body_names if name != moving]
    return moving, static
