"""
Static rendering of worst-case overlap along a path.

Given a static shape, a moving shape, and a path, this renders a single still
frame that combines the static body with three snapshots of the moving body:
- t = 0 (placed, opaque)
- t = 1 (end of sweep, translucent)
- t = t* (worst-case along the path, translucent, overlap/clear-coded color)

Plus a marker dot at the worst-case point x*, a path polyline through the
moving body's mesh-vertex mean, and a text label with value and t*.

Visualization-only: the moving body is meshed ONCE at its bound-time pose
(t = 0). Subsequent snapshots reuse the same vertices, transformed by the
path's rigid motion at the requested t — same trick as ``render_path``.
"""

import numpy as np

from torchcad.core import Backend, Shape

from .path_animation import _pose, _transform_verts

OPACITY_PLACED = 1.0
OPACITY_OTHER = 0.3

STATIC_COLOR = "lightgrey"
MOVING_COLOR = "lightgrey"
OVERLAP_COLOR = "tomato"
CLEAR_COLOR = "limegreen"

PATH_LINE_RESOLUTION = 64
PATH_LINE_COLOR = "tomato"
PATH_LINE_WIDTH = 3
MARKER_POINT_SIZE = 18


def _polydata(verts: np.ndarray, faces: np.ndarray):
    """Wrap ``verts``/``faces`` arrays in a ``pv.PolyData`` with VTK face layout."""
    import pyvista as pv

    n_faces = faces.shape[0]
    pv_faces = np.hstack([np.full((n_faces, 1), 3, dtype=np.int64), faces]).flatten()
    return pv.PolyData(verts, pv_faces)


def render_intersection_along_path(
    static_shape: Shape,
    moving_shape: Shape,
    path,
    result,
    xyz_min: tuple[float, float, float],
    xyz_max: tuple[float, float, float],
    *,
    resolution: int = 64,
    mesher: Backend = "skimage",
    show: bool = True,
    origin: bool = True,
    batch_idx: int = 0,
):
    """
    Render the worst-case overlap configuration along ``path`` as a still frame.

    Args:
        static_shape: Shape that does not move.
        moving_shape: Shape that is swept along ``path``.
        path: A ``LinearPath`` or ``CubicBezierPath``.
        result: ``IntersectionPathResult`` from
            ``sdf_intersection_min_along_path``. Provides ``point``, ``t``,
            ``value`` for the rendered batch element.
        xyz_min, xyz_max: Mesh-extraction bounds — must enclose both shapes at
            every t the renderer touches (t=0, t=1, t=t*).
        resolution: Grid resolution for marching cubes (default 64).
        mesher: Mesher (default 'skimage').
        show: If True, open the interactive window (default True).
        origin: If True, draw origin reference planes (default True).
        batch_idx: Which batch element to render (default 0).

    Returns:
        PyVista plotter object.
    """
    import pyvista as pv

    from .pyvista import _add_origin_reference

    plotter = pv.Plotter()

    # Mesh both shapes once at their bound-time poses.
    static_result = static_shape.get_mesh(xyz_min, xyz_max, resolution, mesher=mesher)
    moving_result = moving_shape.get_mesh(xyz_min, xyz_max, resolution, mesher=mesher)
    static_verts = static_result.vertices[batch_idx].detach().cpu().numpy()
    static_faces = static_result.faces[batch_idx].detach().cpu().numpy()
    moving_verts = moving_result.vertices[batch_idx].detach().cpu().numpy()
    moving_faces = moving_result.faces[batch_idx].detach().cpu().numpy()

    if static_verts.size == 0 or static_faces.size == 0:
        raise ValueError(
            "Static shape produced an empty mesh — check xyz_min/xyz_max bounds."
        )
    if moving_verts.size == 0 or moving_faces.size == 0:
        raise ValueError(
            "Moving shape produced an empty mesh at t=0 — check xyz_min/xyz_max bounds."
        )

    # Result fields for this batch element.
    value = float(result.value[batch_idx].detach().cpu().item())
    t_star = float(result.t[batch_idx].detach().cpu().item())
    x_star = result.point[batch_idx].detach().cpu().numpy()
    is_overlap = value < 0
    worst_color = OVERLAP_COLOR if is_overlap else CLEAR_COLOR

    # Static body — opaque.
    plotter.add_mesh(
        _polydata(static_verts, static_faces),
        color=STATIC_COLOR,
        opacity=1.0,
        smooth_shading=True,
        specular=0.5,
        specular_power=15,
        label="static",
    )

    overall_min = [float("inf")] * 3
    overall_max = [float("-inf")] * 3

    def _update_bounds(verts: np.ndarray) -> None:
        for ax in range(3):
            overall_min[ax] = min(overall_min[ax], float(verts[:, ax].min()))
            overall_max[ax] = max(overall_max[ax], float(verts[:, ax].max()))

    _update_bounds(static_verts)

    # Snapshots of moving body at t = 0, t = 1, t = t*.
    snapshots = [
        (0.0, OPACITY_PLACED, MOVING_COLOR, "moving (t=0)"),
        (1.0, OPACITY_OTHER, MOVING_COLOR, "moving (t=1)"),
        (t_star, OPACITY_OTHER, worst_color, f"moving (t*={t_star:.3f})"),
    ]
    for t_value, opacity, color, label in snapshots:
        rotation, translation_np = _pose(path, t_value, batch_idx)
        verts_t = _transform_verts(moving_verts, rotation, translation_np)
        _update_bounds(verts_t)
        plotter.add_mesh(
            _polydata(verts_t, moving_faces),
            color=color,
            opacity=opacity,
            smooth_shading=True,
            specular=0.5,
            specular_power=15,
            label=label,
        )

    # Marker at x*.
    plotter.add_points(
        np.asarray(x_star, dtype=np.float64).reshape(1, 3),
        color=worst_color,
        point_size=MARKER_POINT_SIZE,
        render_points_as_spheres=True,
        label="x*",
    )
    _update_bounds(np.asarray(x_star, dtype=np.float64).reshape(1, 3))

    # Path polyline through moving body's mesh-vertex mean.
    base_mean = moving_verts.mean(axis=0)
    ts_line = np.linspace(0.0, 1.0, PATH_LINE_RESOLUTION)
    line_points_raw = []
    for t in ts_line:
        rotation, translation_np = _pose(path, float(t), batch_idx)
        line_points_raw.append(rotation @ base_mean + translation_np)
    line_points = np.array(line_points_raw, dtype=np.float64)
    n_pts = line_points.shape[0]
    line_cells = np.hstack([[n_pts], np.arange(n_pts)])
    plotter.add_mesh(
        pv.PolyData(line_points, lines=line_cells),
        color=PATH_LINE_COLOR,
        line_width=PATH_LINE_WIDTH,
        label="path",
    )

    if origin:
        bounds = (
            overall_min[0],
            overall_max[0],
            overall_min[1],
            overall_max[1],
            overall_min[2],
            overall_max[2],
        )
        _add_origin_reference(plotter, bounds)

    if show:
        plotter.show()
    return plotter
