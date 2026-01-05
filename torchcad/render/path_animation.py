"""
Path-animation rendering: visualize a Shape moving along a LinearPath.

Visualization-only: the shape is meshed ONCE at t = 0; subsequent snapshots
are produced by transforming the base mesh's vertices with the same rigid
transform the SDF would have applied. This is much faster than re-meshing
per frame and exact for rigid motion. Not suitable for any pipeline that
needs differentiable SDF values per frame (use ``move_along_path`` directly).

The placed snapshot (t = 0) is drawn at full opacity; subsequent snapshots are
translucent. A polyline through each snapshot's mesh-vertex mean indicates the
path.
"""

import math
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from torchcad.core import Backend, Shape

if TYPE_CHECKING:
    from torchcad.transform import LinearPath

OPACITY_PLACED = 1.0
OPACITY_OTHER = 0.3
DEFAULT_N_FRAMES = 8
PATH_LINE_RESOLUTION = 64  # samples along [0, 1] for the smooth red curve
BODY_COLOR = "lightgrey"  # native render color; opacity distinguishes placed vs. moving
PATH_LINE_COLOR = "tomato"
PATH_LINE_WIDTH = 3


def _rotation_matrix(rotation_vector_deg: np.ndarray | None) -> np.ndarray:
    """Forward 3x3 rotation matrix of a rotation vector in degrees (Rodrigues), as ``rotate``."""
    if rotation_vector_deg is None:
        return np.eye(3, dtype=np.float64)
    w = np.radians(np.asarray(rotation_vector_deg, dtype=np.float64))
    theta = float(np.linalg.norm(w))
    if theta == 0.0:
        return np.eye(3, dtype=np.float64)
    k = w / theta
    cross = np.array(
        [[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]], dtype=np.float64
    )
    return (
        np.eye(3) * math.cos(theta)
        + math.sin(theta) * cross
        + (1 - math.cos(theta)) * np.outer(k, k)
    )


def _pose(path, t_value: float, batch_idx: int) -> tuple[np.ndarray, np.ndarray]:
    """(3x3 rotation, translation [3]) of one design of a path at t, from ``path.pose_at``."""
    t_tensor = torch.full((path.batch_size, 1), float(t_value))
    translation_t, rotation_t = path.pose_at(t_tensor)
    translation = translation_t[batch_idx].detach().cpu().double().numpy()
    rotation = (
        None
        if rotation_t is None
        else rotation_t[batch_idx].detach().cpu().double().numpy()
    )
    return _rotation_matrix(rotation), translation


def _transform_verts(
    base_verts: np.ndarray, rotation: np.ndarray, translation: np.ndarray
) -> np.ndarray:
    """Apply the same forward rigid transform that ``move_along_path`` applies
    to the SDF: rotate about origin, then translate."""
    return base_verts @ rotation.T + translation


def render_path(
    shape: Shape,
    path: "LinearPath",
    xyz_min: tuple[float, float, float],
    xyz_max: tuple[float, float, float],
    *,
    resolution: int = 64,
    n_frames: int = DEFAULT_N_FRAMES,
    mesher: Backend = "skimage",
    show: bool = True,
    origin: bool = True,
    color: str = BODY_COLOR,
    path_line_color: str = PATH_LINE_COLOR,
    batch_idx: int = 0,
) -> Any:
    """
    Render a shape moving along a path as N translucent snapshots.

    The shape is meshed once at t = 0; the remaining N - 1 snapshots are
    produced by transforming the mesh vertices with the path's rigid transform
    at each t. The first snapshot (t = 0, "placed") is rendered at full opacity;
    the rest at 0.5 opacity. A polyline connects the mesh-vertex mean of each
    snapshot.

    Visualization-only — re-uses the same vertices/faces; SDF gradients are not
    available per frame.

    Args:
        shape: Shape to move along the path.
        path: LinearPath describing the motion.
        xyz_min: Mesh-extraction bounds minimum (covers shape at t = 0).
        xyz_max: Mesh-extraction bounds maximum (covers shape at t = 0).
        resolution: Grid resolution for marching cubes (default: 64).
        n_frames: Number of snapshots in [0, 1] (default: 8).
        mesher: Mesher (default: 'skimage').
        show: If True, display interactive window (default: True).
        origin: If True, draw origin reference planes (default: True).
        placed_color: Color of the t = 0 (placed) snapshot.
        other_color: Color of t > 0 snapshots.
        path_line_color: Color of the polyline indicating the path.
        batch_idx: Which batch element to render (default: 0).

    Returns:
        PyVista plotter object.

    Example:
        >>> from torchcad.stdlib import sphere
        >>> from torchcad.transform import LinearPath
        >>> import torch
        >>> s = sphere(radius=torch.tensor([[0.5]]), center=torch.tensor([[0.,0.,0.]]))
        >>> p = LinearPath(translate_by=torch.tensor([[2., 0., 0.]]))
        >>> render_path(s, p, (-1, -1, -1), (1, 1, 1), n_frames=8)
    """
    if n_frames < 2:
        raise ValueError(f"n_frames must be >= 2, got {n_frames}.")

    import pyvista as pv

    from .pyvista import _add_origin_reference

    plotter: Any = pv.Plotter()

    base_result = shape.get_mesh(xyz_min, xyz_max, resolution, mesher=mesher)
    base_verts = base_result.vertices[batch_idx].detach().cpu().numpy()
    base_faces = base_result.faces[batch_idx].detach().cpu().numpy()

    if base_verts.size == 0 or base_faces.size == 0:
        raise ValueError(
            "Base shape produced an empty mesh at t = 0. "
            "Check xyz_min / xyz_max bounds and resolution."
        )

    n_faces = base_faces.shape[0]
    pv_faces = np.hstack(
        [np.full((n_faces, 1), 3, dtype=np.int64), base_faces]
    ).flatten()

    overall_min = [float("inf")] * 3
    overall_max = [float("-inf")] * 3

    base_mean = base_verts.mean(axis=0)  # [3]

    def _anchor_at(t_value: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(rotation, translation, mean of the moved vertices) at parameter t."""
        rotation, translation = _pose(path, t_value, batch_idx)
        return rotation, translation, rotation @ base_mean + translation

    # ---- Meshes (one per frame) ----
    frame_anchors: list[np.ndarray] = []
    ts_frames = np.linspace(0.0, 1.0, n_frames)
    for frame_idx, t in enumerate(ts_frames):
        rotation, translation_np, mean_at_t = _anchor_at(float(t))
        verts_t = _transform_verts(base_verts, rotation, translation_np)

        frame_anchors.append(mean_at_t)
        for ax in range(3):
            overall_min[ax] = min(overall_min[ax], float(verts_t[:, ax].min()))
            overall_max[ax] = max(overall_max[ax], float(verts_t[:, ax].max()))

        mesh = pv.PolyData(verts_t, pv_faces.copy())
        mesh.compute_normals(inplace=True)

        is_placed = frame_idx == 0
        kwargs = {
            "color": color,
            "opacity": OPACITY_PLACED if is_placed else OPACITY_OTHER,
            "smooth_shading": True,
            "specular": 0.5,
            "specular_power": 15,
        }
        if is_placed:
            kwargs["label"] = "placed"
        plotter.add_mesh(mesh, **kwargs)

    # ---- High-res path curve (independent of n_frames) ----
    ts_line = np.linspace(0.0, 1.0, PATH_LINE_RESOLUTION)
    line_points = np.array([_anchor_at(float(t))[1] for t in ts_line], dtype=np.float64)
    n_pts = line_points.shape[0]
    line_cells = np.hstack([[n_pts], np.arange(n_pts)])
    path_poly = pv.PolyData(line_points, lines=line_cells)
    plotter.add_mesh(
        path_poly, color=path_line_color, line_width=PATH_LINE_WIDTH, label="path"
    )

    # ---- Sphere markers at each frame anchor ----
    if frame_anchors:
        plotter.add_points(
            np.array(frame_anchors, dtype=np.float64),
            color=path_line_color,
            render_points_as_spheres=True,
            point_size=8,
        )

    plotter.add_axes()
    if origin and all(v != float("inf") for v in overall_min):
        bounds = (
            overall_min[0],
            overall_max[0],
            overall_min[1],
            overall_max[1],
            overall_min[2],
            overall_max[2],
        )
        _add_origin_reference(plotter, bounds)

    plotter.add_legend()

    if show:
        plotter.show()

    return plotter
