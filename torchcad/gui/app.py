"""pyvista + Qt desktop app for TorchCAD: live progressive remeshing.

``run_gui`` opens a pyvistaqt window (a VTK 3D viewport, a left dock with the
program's YAML editor and a file tree, and a top toolbar with the view
and mesh controls) that re-meshes a YAML program whenever the file changes (via
the :class:`~torchcad.gui.watcher.YamlWatcher`). Each rebuild can show a cheap
preview first, then swaps in the final mesh.

Threading contract for fluidity:
  - Meshing runs on the :class:`~torchcad.gui.mesher.MeshWorker` thread; it never
    blocks the UI.
  - A Qt ``QTimer`` on the main thread drains results and updates the VTK mesh —
    all pyvista/VTK and Qt-widget calls happen here.
  - The watcher thread only flags that the file changed on disk; the main-thread
    timer reconciles it — reloading + remeshing when the editor buffer is clean,
    or ignoring the change to protect unsaved in-app edits when it is dirty.
  - Mesh swaps reuse the actor name and never reset the camera (after the first
    fit), so updates don't jump the view.

pyvista / pyvistaqt / Qt are imported lazily inside ``run_gui`` so the package
(and the headless tests) import without them.
"""

import dataclasses
import math
import queue
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import numpy as np
import yaml

from ..export import (
    save_mesh_obj,
    save_mesh_stl,
    save_meshes_obj,
    save_meshes_stl,
)
from ..program import output_colors_from_config
from . import constraints as assembly
from .aero import (
    ASSEMBLY_BODY,
    SOLVER_LL_LINEAR,
    SOLVER_LL_NONLINEAR,
    SOLVER_VLM,
    AeroWorker,
)
from .bakeworker import BakeProgress, BakeResultMsg, BakeWorker
from .features import (
    CORNER_SUFFIX,
    EDGE_SUFFIX,
    PICK_RGB,
    PICK_SUFFIX,
    FeatureBody,
    add_feature_actors,
    cull_edges,
    describe,
    highlight,
    line_scale,
    on_click,
    paint_faces,
    pick_feature,
    remove_feature_actors,
    show_feature_lines,
    yaml_node_lines,
)
from .measure import (
    _OVERLAP_BAND,
    _OVERLAP_BASE_RES,
    _OVERLAP_EPSILON,
    _OVERLAP_KIND,
    _OVERLAP_LEVELS,
    METRIC_AREA,
    METRIC_BBOX,
    METRIC_MASS,
    METRIC_OVERLAP,
    METRIC_SECTION,
    METRIC_VOLUME,
    METRIC_WATERTIGHT,
    MeasureWorker,
)
from .mesher import (
    MODE_FEATURE,
    MODE_MESH,
    MODE_POINTS,
    MeshWorker,
    _snap_pow2,
    load_program,
    load_program_from_text,
)
from .pathviz import (
    infer_moving_static,
    path_polyline,
    pose_matrix,
    sequence_fixed_poses,
)
from .seethrough import HIDDEN, LOOKS, SOLID, body_opacity, pick_body
from .state import AppState, GuiContext
from .theme import apply_app_theme, polish_ribbon, ribbon_button, ribbon_label

_MESH_COLOR = "#9fb6cf"
# Brand neutrals (zinc, as on the landing page): gradient bottom -> top.
_BG_LIGHT = ("#ececef", "#ffffff")
_BG_DARK = ("#09090b", "#27272a")
# Soft highlight so curved CAD faces read as solid, not flat-lit.
_MESH_STYLE = {"specular": 0.25, "specular_power": 30.0}
# Points display mode: screen-space sphere size (px). With Normals on, points are
# colored by their normal, RGB = 0.5 + 0.5 n.
_POINT_SIZE = 4.0
_SEQUENCE_DIM_OPACITY = 0.5  # fade non-active steps so the active one stands out
_DRAIN_INTERVAL_MS = 16  # ~60 fps result draining
# Bake fraction at which the baker switches from loading (gmsh tessellation +
# solid guard — one blocking call, no sub-progress) to brick sampling (which
# streams real fractions). Below this the GUI shows a busy bar + elapsed time;
# at/above it, a determinate bar + ETA. Mirrors bake_sdf_asset's 0.15 hand-off.
_BAKE_SAMPLING_FRAC = 0.15
_RES_CHOICES = [16, 32, 64, 128, 256, 512, 1024]


def dropped_yaml(paths: list[str]) -> str | None:
    """The first YAML file among dropped file paths, or None.

    The viewer is a pyvistaqt plotter, whose own drop handler calls pyvista.read on any file and adds it as a mesh
    (a dropped screenshot became an image plane). The GUI opens YAML only.
    """
    return next(
        (
            p
            for p in paths
            if Path(p).suffix.lower() in (".yaml", ".yml") and Path(p).is_file()
        ),
        None,
    )


def yaml_drop_filter(open_yaml):
    """A Qt event filter for the viewer: a drop opens its first YAML file (open_yaml(path)), and every drop stops
    there. Qt is imported here, as in run_gui, so importing this module needs no Qt."""
    from qtpy import QtCore

    class YamlDrop(QtCore.QObject):
        def eventFilter(self, watched, event) -> bool:
            if event.type() != QtCore.QEvent.Type.Drop:
                return False
            path = dropped_yaml([url.toLocalFile() for url in event.mimeData().urls()])
            if path is not None:
                open_yaml(path)
            event.acceptProposedAction()
            return True

    return YamlDrop()


def _load_params(state: AppState) -> None:
    """Read the YAML ``params:`` block into the state's slider overlay.

    Called at startup and on every file change (the file is the source of
    truth). Non-numeric params are ignored. Failures are silent here; a broken
    file surfaces through the mesher's error path.
    """
    if state.yaml_path is None:
        with state.lock:
            state.params = {}
            state.param_defaults = {}
        return
    try:
        with open(state.yaml_path) as handle:
            config = yaml.safe_load(handle) or {}
    except Exception:
        return
    raw = config.get("params", {}) or {}
    params = {
        name: float(value)
        for name, value in raw.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }
    with state.lock:
        state.params = params
        state.param_defaults = dict(params)


def _faces_to_pyvista(faces: np.ndarray) -> np.ndarray:
    """Convert ``[F, 3]`` triangles to pyvista's flat ``[3, i, j, k, ...]`` form."""
    faces = np.asarray(faces)
    count = faces.shape[0]
    return np.hstack([np.full((count, 1), 3, dtype=faces.dtype), faces]).ravel()


def _source_data(mapper):
    """Return the data object at the start of ``mapper``'s input pipeline.

    Args:
        mapper: a VTK mapper.

    Returns:
        The mesh that the first algorithm in the pipeline produces. Without
        filters this is the mapper input itself.
    """
    algorithm = mapper.GetInputAlgorithm()
    if algorithm is None:
        return mapper.GetInput()
    has_input = algorithm.GetNumberOfInputPorts() > 0
    while has_input and algorithm.GetNumberOfInputConnections(0) > 0:
        algorithm = algorithm.GetInputAlgorithm()
        has_input = algorithm.GetNumberOfInputPorts() > 0
    return algorithm.GetOutputDataObject(0)


def _valid_color(value) -> bool:
    """True if pyvista can parse ``value`` as a color.

    Guards the live editor: partial color names (``"lightbl"`` mid-typing) or
    typos otherwise raise inside ``add_mesh``.
    """
    import pyvista as pv

    try:
        pv.Color(value)
        return True
    except (ValueError, TypeError):
        return False


def warn_if_no_cuda(parent) -> None:
    """Tell the user once per start that the GUI runs on the CPU, unless they chose not to see it again.

    Args:
        parent: The window that owns the message box.
    """
    from qtpy import QtCore, QtWidgets

    from .mesher import _device

    settings = QtCore.QSettings("TorchCAD", "gui")
    if _device() != "cpu" or settings.value("hide_no_cuda_warning", False, type=bool):
        return
    box = QtWidgets.QMessageBox(parent)
    box.setIcon(QtWidgets.QMessageBox.Icon.Warning)
    box.setWindowTitle("Running on the CPU")
    box.setText("The TorchCAD GUI runs on the CPU, not on a CUDA GPU.")
    box.setInformativeText("Meshing and solving can be very slow.")
    hide = QtWidgets.QCheckBox("Do not show this message again")
    box.setCheckBox(hide)
    box.exec()
    if hide.isChecked():
        settings.setValue("hide_no_cuda_warning", True)


def _submit(state: AppState, worker: MeshWorker) -> None:
    """Mark a build in flight and queue it with the current state.

    No-op when no file is selected yet (empty viewer).
    """
    if state.yaml_path is None:
        return
    with state.lock:
        state.status.building = True
        overrides = dict(state.params)
        mode, preview = state.display_mode, state.preview
        resolution = state.resolutions[mode]
    worker.submit(state.yaml_path, resolution, overrides, mode=mode, preview=preview)


def _submit_buffer(state: AppState, worker: MeshWorker, text: str) -> None:
    """Queue a build sourced from the unsaved editor buffer (live edit).

    No param overlay is applied: the buffer's own ``params:`` block is
    authoritative here. Passing ``state.params`` (the file's load-time values,
    not re-read while editing) would clobber the user's edits to those params.
    """
    if state.yaml_path is None:
        return
    with state.lock:
        state.status.building = True
        mode, preview = state.display_mode, state.preview
        resolution = state.resolutions[mode]
    worker.submit(
        state.yaml_path, resolution, {}, text=text, mode=mode, preview=preview
    )


# View cube faces in the Camera tab convention: the camera sits on the side of
# the clicked face (pyvista view_vector puts the eye at focal + vector).
_CUBE_FACES = {
    (1, 0, 0): "FRONT",
    (-1, 0, 0): "BACK",
    (0, 1, 0): "LEFT",
    (0, -1, 0): "RIGHT",
    (0, 0, 1): "TOP",
    (0, 0, -1): "BOTTOM",
}
_CUBE_VIEWPORT = (0.01, 0.015, 0.095, 0.14)  # bottom-left corner of the 3D view
_CUBE_CHAMFER = 0.17  # bevel width on edges and corners (unit cube)


# Outlines (see torchcad.render.pyvista.make_outline_actors): two static
# actors per body, a GPU outline hull and baked crease lines.
_OUTLINE_SUFFIXES = ("::outline", "::crease")
_OUTLINE_WIDTH = 3.0  # device pixels: about 1.5 pt on a Retina screen


def _body_outline_actors(plotter, name: str) -> list:
    """The outline actors of one body that currently exist."""
    actors = (plotter.actors.get(name + suffix) for suffix in _OUTLINE_SUFFIXES)
    return [a for a in actors if a is not None]


def _remove_body_outline(plotter, name: str) -> None:
    for suffix in _OUTLINE_SUFFIXES:
        plotter.remove_actor(name + suffix, reset_camera=False)


def _add_body_silhouette(plotter, name: str, mesh) -> None:
    """Add the outline hull and crease lines for one body (once per mesh)."""
    from torchcad.render.pyvista import make_outline_actors

    outline, crease = make_outline_actors(plotter, mesh, _OUTLINE_WIDTH)
    for actor, suffix in zip((outline, crease), _OUTLINE_SUFFIXES):
        plotter.add_actor(actor, name=name + suffix, reset_camera=False, pickable=False)


def _cube_viewup(normal) -> tuple[float, float, float]:
    """View-up after a click on ``normal``: +Z for sides, FRONT at the bottom for
    TOP/BOTTOM (as in Onshape), so the TOP label also reads upright in iso views."""
    return (-1.0, 0.0, 0.0) if normal[2] else (0.0, 0.0, 1.0)


# View cube palette (zinc + brand blue, as on the landing page): face, chamfer, label.
_CUBE_LIGHT = ((250, 250, 250), (228, 228, 231), (113, 113, 122))
_CUBE_DARK = ((63, 63, 70), (39, 39, 42), (228, 228, 231))
_CUBE_BLUE = (37, 99, 235)


def _cube_face_image(label: str, dark: bool, hover: bool) -> np.ndarray:
    """RGBA texture for one view cube face: a light fill and a centered
    label. Hover fills it brand blue."""
    from PIL import Image, ImageDraw, ImageFont

    n = 512  # mipmapped below, so labels stay crisp at any cube angle
    face, _chamfer, ink = _CUBE_DARK if dark else _CUBE_LIGHT
    fill = (*face, 255)
    if hover:
        fill, ink = (*_CUBE_BLUE, 255), (255, 255, 255)
    img = Image.new("RGBA", (n, n), fill)
    draw = ImageDraw.Draw(img)
    font = None
    for path in (
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "DejaVuSans-Bold.ttf",  # Linux: found in the system font dirs
    ):
        try:
            font = ImageFont.truetype(path, 100)
            break
        except OSError:
            continue
    if font is None:
        font = ImageFont.load_default(size=100)
    if hasattr(font, "set_variation_by_name"):
        try:
            font.set_variation_by_name("Semibold")  # SF Pro is a variable font
        except Exception:
            pass
    draw.text((n / 2, n / 2), label, fill=(*ink, 255), font=font, anchor="mm")
    return np.asarray(img)


def _cube_regions() -> dict:
    """Chamfered unit cube split into clickable regions.

    Keys are view targets: a face normal like (0, 0, 1), an edge like (1, 0, 1)
    or a corner like (1, -1, 1). Values are the region's polygon vertices.
    """
    import itertools

    h, k = 0.5, 0.5 - _CUBE_CHAMFER
    regions = {}
    for target in itertools.product((-1, 0, 1), repeat=3):
        axes = [i for i in range(3) if target[i]]
        if not axes:
            continue
        free = [i for i in range(3) if not target[i]]
        if len(axes) == 1:  # face: inset square on the face plane
            a = axes[0]
            u, v = free
            pts = []
            for su, sv in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                p = [0.0, 0.0, 0.0]
                p[a], p[u], p[v] = h * target[a], k * su, k * sv
                pts.append(p)
        elif len(axes) == 2:  # edge: bevel strip between two faces
            a, b = axes
            f = free[0]
            pts = []
            for sf, (ha, hb) in ((-1, (h, k)), (1, (h, k)), (1, (k, h)), (-1, (k, h))):
                p = [0.0, 0.0, 0.0]
                p[a], p[b], p[f] = ha * target[a], hb * target[b], k * sf
                pts.append(p)
        else:  # corner: triangle cutting the cube corner
            pts = []
            for a in range(3):
                p = [k * target[i] for i in range(3)]
                p[a] = h * target[a]
                pts.append(p)
        regions[target] = np.asarray(pts, float)
    return regions


def _add_view_cube(plotter, set_view, theme_hooks):
    """Add a chamfered view cube: a face click snaps to that view, an edge click
    to the view between two faces, a corner click to that iso view. Returns the
    orientation widget (``SetEnabled`` shows/hides it)."""
    import pyvista as pv
    import vtk

    assembly = vtk.vtkAssembly()
    actors = {}  # target -> actor
    labels = {}  # face target -> label
    outline_pts, outline_cells = [], []
    for target, pts in _cube_regions().items():
        n = len(pts)
        normal = np.cross(pts[1] - pts[0], pts[2] - pts[0])
        if normal @ np.asarray(target, float) < 0:
            pts = pts[::-1]  # outward winding, so back faces cull
        poly = pv.PolyData(pts, [n, *range(n)])
        if sum(map(abs, target)) == 1:  # face square outline -> cube edges
            base = len(outline_pts)
            outline_pts.extend(pts)
            outline_cells += [5, base, base + 1, base + 2, base + 3, base]
        if sum(map(abs, target)) == 1:
            label = _CUBE_FACES[target]
            labels[target] = label
            # Texture axes match the view the face snaps to, so labels read upright.
            nrm = np.asarray(target, float)
            up = np.asarray(_cube_viewup(target))
            right = np.cross(-nrm, up)
            scale = 2 * (0.5 - _CUBE_CHAMFER)
            uv = np.stack([pts @ right / scale + 0.5, pts @ up / scale + 0.5], axis=1)
            poly.active_texture_coordinates = uv
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(poly)
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetAmbient(0.72)  # mostly flat, soft shading separates the bevels
        prop.SetDiffuse(0.35)
        prop.SetSpecular(0.0)
        assembly.AddPart(actor)
        actors[target] = actor

    # Thin edge lines on the face outlines: the shape reads from these. The
    # opaque faces hide the back edges.
    # Pushed 0.5 % outward so the opaque faces never z-fight the lines.
    lines = pv.PolyData(1.005 * np.asarray(outline_pts), lines=outline_cells)
    line_mapper = vtk.vtkPolyDataMapper()
    line_mapper.SetInputData(lines)
    edge_actor = vtk.vtkActor()
    edge_actor.SetMapper(line_mapper)
    edge_actor.GetProperty().SetLineWidth(1.5)
    edge_actor.GetProperty().SetLighting(False)
    assembly.AddPart(edge_actor)

    widget = plotter.add_orientation_widget(assembly, interactive=False, color=None)
    widget.SetViewport(*_CUBE_VIEWPORT)
    # The marker draws in its own overlay renderer, which the main view's SSAA
    # pass does not cover. FXAA smooths its edges in place (an SSAA pass would
    # repaint the overlay's background black).
    renderers = plotter.ren_win.GetRenderers()
    for i in range(renderers.GetNumberOfItems()):
        ren = renderers.GetItemAsObject(i)
        if ren.HasViewProp(assembly):
            ren.SetUseFXAA(True)
    look = {"dark": False, "hover": None}

    def paint() -> None:
        _face_rgb, chamfer_rgb, _ink = _CUBE_DARK if look["dark"] else _CUBE_LIGHT
        for target, actor in actors.items():
            hover = target == look["hover"]
            if target in labels:
                tex = pv.Texture(_cube_face_image(labels[target], look["dark"], hover))
                tex.interpolate = True
                tex.mipmap = True
                actor.SetTexture(tex)
                actor.GetProperty().SetColor(1.0, 1.0, 1.0)
            else:
                rgb = _CUBE_BLUE if hover else chamfer_rgb
                actor.GetProperty().SetColor(*(c / 255 for c in rgb))
        edge_rgb = (113, 113, 122) if look["dark"] else (161, 161, 170)  # zinc
        edge_actor.GetProperty().SetColor(*(c / 255 for c in edge_rgb))

    def theme(dark: bool) -> None:
        look["dark"] = dark
        paint()

    theme_hooks.append(theme)
    paint()

    iren = plotter.iren.interactor

    def target_at(x: float, y: float):
        """View target under display pixel (x, y), or None off the cube."""
        if not widget.GetEnabled():  # hidden cube: clicks go to the scene
            return None
        w, h = iren.GetSize()
        x0, y0, x1, y1 = _CUBE_VIEWPORT
        if not (x0 * w <= x <= x1 * w and y0 * h <= y <= y1 * h):
            return None
        half = 0.5 * (y1 - y0) * h  # vtk view angle is vertical
        u = (x - 0.5 * (x0 + x1) * w) / half
        v = (y - 0.5 * (y0 + y1) * h) / half
        # The marker camera matches the main camera's orientation and fits the
        # cube's bounding sphere (radius sqrt(3)/2 for a unit cube) to the view.
        cam = plotter.camera
        fwd = np.asarray(cam.direction, float)
        up = np.asarray(cam.up, float)
        up = up - fwd * (up @ fwd)
        up /= np.linalg.norm(up)
        right = np.cross(fwd, up)
        scale = 1.035 * math.sqrt(3) / 2
        origin = (u * right + v * up) * scale - 2.0 * fwd  # in front of the cube
        # Slab test against the unchamfered unit cube; the chamfers are thin, so
        # the hit point's position on the box tells face / edge / corner apart.
        t_enter, axis = -np.inf, None
        t_exit = np.inf
        for i in range(3):
            if abs(fwd[i]) < 1e-9:
                if abs(origin[i]) > 0.5:
                    return None
                continue
            t0 = (-0.5 - origin[i]) / fwd[i]
            t1 = (0.5 - origin[i]) / fwd[i]
            near = min(t0, t1)
            if near > t_enter:
                t_enter, axis = near, i
            t_exit = min(t_exit, max(t0, t1))
        if axis is None or t_enter > t_exit:
            return None
        hit = origin + t_enter * fwd
        target = [0, 0, 0]
        target[axis] = -1 if fwd[axis] > 0 else 1  # the face that looks back at us
        for i in range(3):
            if i != axis and abs(hit[i]) > 0.5 - _CUBE_CHAMFER:
                target[i] = 1 if hit[i] > 0 else -1
        return tuple(target)

    def on_press(obj, _event) -> None:
        target = target_at(*obj.GetEventPosition())
        if target is None:
            return
        is_face = sum(map(abs, target)) == 1
        viewup = _cube_viewup(target) if is_face else (0.0, 0.0, 1.0)
        set_view(tuple(float(c) for c in target), viewup)
        command.SetAbortFlag(1)  # don't start a rotate drag from the cube

    def on_move(obj, _event) -> None:
        target = target_at(*obj.GetEventPosition())
        if target != look["hover"]:
            look["hover"] = target
            paint()
            plotter.render()

    tag = iren.AddObserver("LeftButtonPressEvent", on_press, 10.0)
    command = iren.GetCommand(tag)
    iren.AddObserver("MouseMoveEvent", on_move, 10.0)
    return widget


def run_gui(
    yaml_path: "str | Path | None" = None,
    resolution: int | None = None,
    tabs: "list[str] | None" = None,
    extra_tabs: "list[Callable[[GuiContext], tuple[str, Any]]] | None" = None,
) -> None:
    """Open the interactive pyvista viewer for a TorchCAD YAML program.

    Args:
        yaml_path: Path to a TorchCAD YAML program, or ``None`` to start with an
            empty viewer and pick a file from the tree.
        resolution: Final resolution of the Mesh and Points modes (snapped to a
            power of two), or None for DEFAULT_RES. Feature mesh starts at its own.
        tabs: Titles of the built-in ribbon tabs to keep (e.g. ["View"]); None keeps all.
        extra_tabs: Factories for more ribbon tabs. Each gets a GuiContext and returns
            (title, QWidget), e.g. a tool from another repo.
    """
    import os

    os.environ["QT_API"] = "pyside6"  # prefer LGPL PySide6 over any PyQt present

    import pyvista as pv
    from pyvistaqt import BackgroundPlotter
    from qtpy import QtCore, QtGui, QtWidgets

    from torchcad.render.pyvista import (
        _add_cables_to_plotter,
        _add_curves_to_plotter,
        _add_port_labels_to_plotter,
        _add_ports_to_plotter,
        _add_workplanes_to_plotter,
        add_raster_slice,
        add_sdf_slice,
        decorate_scene,
    )

    from .routing import (
        cables_render_data,
        collect_cables,
        collect_ports,
        ports_render_data,
    )
    from .watcher import YamlWatcher
    from .yamlview import YamlPanel, set_param_values

    launch_path: Path | None = None
    if yaml_path is not None:
        launch_path = Path(yaml_path).resolve()
        if not launch_path.is_file():
            raise FileNotFoundError(
                f"YAML program not found: {launch_path}. "
                f"Pass a path to an existing TorchCAD .yaml file, or omit it "
                f"to start empty."
            )

    # Start fileless; the launch path (if any) is loaded through switch_to below
    # after the scene is wired, so file tree clicks and the CLI argument share
    # one code path.
    state = AppState(yaml_path=None)
    if resolution is not None:
        state.resolutions[MODE_MESH] = _snap_pow2(resolution)
        state.resolutions[MODE_POINTS] = _snap_pow2(resolution)
    _load_params(state)

    worker = MeshWorker()
    worker.start()
    aero_worker = AeroWorker()
    aero_worker.start()
    measure_worker = MeasureWorker()
    measure_worker.start()
    bake_worker = BakeWorker()
    bake_worker.start()

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    # No File/View/Tools/Editor menu bar and no stock camera toolbars: the
    # View and Camera ribbon tabs replace them. Built hidden and shown once
    # the ribbon and theme are in place, so no bare window flashes at start.
    plotter = BackgroundPlotter(show=False, app=app, menu_bar=False, toolbar=False)
    # Viewport runs edge to edge, like Onshape / Fusion / Figma.
    plotter.frame.layout().setContentsMargins(0, 0, 0, 0)
    plotter.app_window.setWindowTitle("TorchCAD")
    # The VTK interactor defaults to a focus policy that grabs the keyboard; on
    # macOS's native VTK NSView this pulls first-responder away from a toolbar
    # editor mid-typing, so keystrokes typed into the Measure param fields leak
    # to the 3D view and appear "dropped". Restrict it to click-only focus so it
    # never steals the keyboard from the toolbar's spin boxes / line edits.
    try:
        plotter.interactor.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)
    except Exception:
        pass
    # Order-independent transparency so the dimmed wing body (0.3 opacity while
    # an aero overlay is up) doesn't z-fight with the camber panels rendered
    # inside it. Without this, VTK draws the wing's translucent front face over
    # the opaque panels and the dCp coloring is invisible.
    try:
        plotter.enable_depth_peeling()
    except Exception:
        pass
    try:
        plotter.enable_anti_aliasing("ssaa")  # smooth edges, no jaggies
    except Exception:
        pass

    from torchcad.render.pyvista import set_outline_width

    def _sync_outline_widths(*_args) -> None:
        # Keep the hull rim at a constant pixel width across window resizes.
        for key, actor in list(plotter.actors.items()):
            if isinstance(key, str) and key.endswith("::outline"):
                set_outline_width(plotter, actor, _OUTLINE_WIDTH)

    plotter.renderer.AddObserver("StartEvent", _sync_outline_widths)
    # Feature mesh: the shown feature bodies by name; draw only the edge segments
    # with a face toward the camera.
    feature_bodies: dict[str, FeatureBody] = {}
    plotter.renderer.AddObserver(
        "StartEvent", lambda *_args: cull_edges(plotter, feature_bodies.values())
    )

    # Follow the OS light/dark appearance. Qt already themes the window chrome,
    # so we mirror its color scheme onto the VTK background and update live when
    # the system appearance flips (e.g. macOS auto dark mode at sunset).
    def _os_is_dark() -> bool:
        scheme = app.styleHints().colorScheme()
        if scheme == QtCore.Qt.ColorScheme.Dark:
            return True
        if scheme == QtCore.Qt.ColorScheme.Light:
            return False
        # Unknown (some platforms don't report): infer from the active palette.
        window = app.palette().color(QtGui.QPalette.ColorRole.Window)
        return window.lightness() < 128

    # Extra theme responders (ribbon text palette, VTK scalar-bar text color)
    # register here once the widgets they touch exist; each is called with the
    # current ``dark`` flag on every theme change.
    _theme_hooks: list = []
    # View tab toggles: Background, Outlines, Lighting
    _view_opts = {"white_bg": False, "outlines": True, "lighting": True}
    _ssao = {"radius": None}  # radius the SSAO pass was built with

    def _refresh_lighting() -> None:
        """View > Lighting: screen-space ambient occlusion (soft contact shadows
        in creases). Its radius scales with the scene, so rebuild the pass when
        the scene size changes. Thin lines stay crisp, unlike eye-dome lighting.
        """
        radius = 0.04 * max(plotter.length, 1e-6) if _view_opts["lighting"] else None
        old = _ssao["radius"]
        if radius == old or (radius and old and abs(radius / old - 1) < 0.1):
            return
        if old is not None:
            plotter.disable_ssao()
        if radius is not None:
            plotter.enable_ssao(radius=radius, bias=0.01 * radius, kernel_size=128)
        _ssao["radius"] = radius
        plotter.render()

    def _apply_theme() -> None:
        dark = _os_is_dark()
        if dark:
            plotter.set_background(_BG_DARK[0], top=_BG_DARK[1])
        elif _view_opts["white_bg"]:
            plotter.set_background("white")
        else:
            plotter.set_background(_BG_LIGHT[0], top=_BG_LIGHT[1])
        yaml_panel.set_dark(dark)  # keep the YAML syntax colors legible
        apply_app_theme(app, dark)  # brand QSS + icon colors
        for hook in _theme_hooks:
            try:
                hook(dark)
            except Exception:
                pass

    def _restore_window_pos_after() -> None:
        """Snap the window back to its current spot one event-loop tick later.

        On macOS the native VTK surface makes the whole window jump on any
        QMainWindow layout pass (pyvistaqt #144). Call this right before an
        operation that relayouts the docks (YAML refresh, tab
        switch, Files collapse): it captures the still-correct position and size
        now and restores both after the relayout settles (the jump can also
        resize the window).
        """
        win = plotter.app_window
        geometry = win.geometry()

        def restore() -> None:
            if win.geometry() != geometry:
                win.setGeometry(geometry)

        QtCore.QTimer.singleShot(0, restore)
        QtCore.QTimer.singleShot(50, restore)  # a late second layout pass

    # Bottom status bar: surfaces mesh-build and aero-solve errors (previously
    # written to state.status.error but rendered nowhere). Created once here; the
    # size grip is disabled and showMessage() never changes the bar's fixed
    # height, so it cannot trigger the macOS QMainWindow relayout / window jump
    # (#144) after this first install. Snap the position back for that install.
    status_bar = plotter.app_window.statusBar()
    status_bar.setSizeGripEnabled(False)
    _status_normal_style = status_bar.styleSheet()
    # Scene summary (file, bodies, triangles, pass). A normal status widget, so
    # an error/warning message replaces it and it returns once cleared.
    status_info = QtWidgets.QLabel("")
    status_info.setObjectName("statusInfo")
    status_bar.addWidget(status_info, 1)
    _restore_window_pos_after()

    # True while a timed warning is shown; a success then leaves it to time out.
    status_flags = {"timed_warn": False}

    def _set_status_error(message: str | None) -> None:
        """Show an error in the status bar (red), or clear it on success."""
        if message:
            status_flags["timed_warn"] = False
            status_bar.setStyleSheet("QStatusBar { color: #d33; }")
            status_bar.showMessage(f"⚠  {message}")
        elif not status_flags["timed_warn"]:
            status_bar.setStyleSheet(_status_normal_style)
            status_bar.clearMessage()

    def _set_status_warn(message: str, timeout_ms: int = 0) -> None:
        """Show a non-blocking warning (amber) — the action still succeeded.

        Args:
            message: Warning text.
            timeout_ms: Hide the warning after this many ms (0 = keep it).
        """
        status_flags["timed_warn"] = timeout_ms > 0
        status_bar.setStyleSheet("QStatusBar { color: #c80; }")
        status_bar.showMessage(f"⚠  {message}", timeout_ms)

    def _on_status_message_changed(text: str) -> None:
        """Reset the bar's color once a message is gone (e.g. timed out)."""
        if not text:
            status_flags["timed_warn"] = False
            status_bar.setStyleSheet(_status_normal_style)

    status_bar.messageChanged.connect(_on_status_message_changed)

    # Left dock: the YAML editor (top), and a collapsible
    # file tree pinned to the bottom. The tree is rooted at the current directory
    # and shows only .yaml/.yml files; clicking one switches the viewer.
    yaml_panel = YamlPanel()

    _apply_theme()  # initial background + editor palette from the OS appearance
    app.styleHints().colorSchemeChanged.connect(lambda _scheme: _apply_theme())

    root_dir = Path.cwd()
    FileSystemModel = getattr(QtWidgets, "QFileSystemModel", None) or (
        QtGui.QFileSystemModel  # Qt6 moved it from QtWidgets to QtGui
    )
    fs_model = FileSystemModel()
    fs_model.setNameFilters(["*.yaml", "*.yml"])
    fs_model.setNameFilterDisables(False)  # hide non-matching files, not grey
    fs_model.setRootPath(str(root_dir))
    tree = QtWidgets.QTreeView()
    tree.setModel(fs_model)
    tree.setRootIndex(fs_model.index(str(root_dir)))
    tree.setHeaderHidden(True)
    for col in (1, 2, 3):  # keep only the Name column
        tree.hideColumn(col)
    tree.setTextElideMode(QtCore.Qt.ElideMiddle)

    def _on_tree_clicked(index) -> None:
        path = Path(fs_model.filePath(index))
        if path.is_file() and path.suffix.lower() in (".yaml", ".yml"):
            switch_to(path)

    tree.clicked.connect(_on_tree_clicked)

    # Collapsible Files section, pinned to the bottom of the left dock: a flat
    # toggle button (always visible) shows/hides the file tree. The stretch
    # above it keeps the section at the bottom whether open or closed.
    files_toggle = QtWidgets.QToolButton()
    files_toggle.setText("Files")
    files_toggle.setCheckable(True)
    files_toggle.setChecked(True)
    files_toggle.setAutoRaise(True)
    files_toggle.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
    files_toggle.setArrowType(QtCore.Qt.DownArrow)
    _ftf = files_toggle.font()
    _ftf.setBold(True)
    files_toggle.setFont(_ftf)

    def _toggle_files(checked: bool) -> None:
        _restore_window_pos_after()
        tree.setVisible(checked)
        files_toggle.setArrowType(
            QtCore.Qt.DownArrow if checked else QtCore.Qt.RightArrow
        )

    files_toggle.toggled.connect(_toggle_files)

    # Open any YAML regardless of the tree root (which is pinned to the launch
    # directory): an OS file dialog that reaches anywhere on disk.
    open_btn = QtWidgets.QToolButton()
    open_btn.setText("Open…")
    open_btn.setAutoRaise(True)
    open_btn.setToolButtonStyle(QtCore.Qt.ToolButtonTextOnly)

    def _open_dialog() -> None:
        start = str(state.yaml_path.parent) if state.yaml_path else str(Path.cwd())
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            plotter.app_window, "Open TorchCAD YAML", start, "YAML (*.yaml *.yml)"
        )
        _restore_window_pos_after()  # closing the dialog + file switch relayout
        if path:
            switch_to(Path(path))

    open_btn.clicked.connect(_open_dialog)

    # Files header row: the collapse toggle on the left, Open… pushed to the right.
    files_header = QtWidgets.QHBoxLayout()
    files_header.setContentsMargins(0, 0, 0, 0)
    files_header.addWidget(files_toggle)
    files_header.addStretch(1)
    files_header.addWidget(open_btn)

    # The top of the left dock stacks two pages: the normal YAML
    # editor (page 0), and a read-only parameter-values panel (page 1) shown
    # while a design tensor is loaded ("Params mode"). Swapping the whole panel —
    # rather than just disabling the editor — makes "no YAML editing while a
    # design is active" structural, and gives a home for the resolved values of
    # the active design.
    params_values = QtWidgets.QPlainTextEdit()
    params_values.setReadOnly(True)
    params_values.setFrameShape(QtWidgets.QFrame.NoFrame)
    params_values.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.FixedFont))
    left_stack = QtWidgets.QStackedWidget()
    left_stack.addWidget(yaml_panel)  # page 0: YAML editor
    left_stack.addWidget(params_values)  # page 1: read-only param values

    left = QtWidgets.QWidget()
    left_layout = QtWidgets.QVBoxLayout(left)
    left_layout.setContentsMargins(8, 8, 8, 8)
    left_layout.setSpacing(6)
    left_layout.addWidget(left_stack, 10)
    left_layout.addLayout(files_header)
    left_layout.addWidget(tree, 3)

    # Single window: the YAML view + file tree live in a left dock, locked
    # (not floatable or movable) but width-resizable via its boundary with the
    # viewport. An empty title-bar widget hides the dock title. macOS window-jump
    # (pyvistaqt #144) is handled by _restore_window_pos_after, called before the
    # relayouts that can trigger it (tab switch, refresh, Files collapse).
    no_features = (
        getattr(QtWidgets.QDockWidget, "NoDockWidgetFeatures", None)
        or QtWidgets.QDockWidget.DockWidgetFeature.NoDockWidgetFeatures
    )
    dock = QtWidgets.QDockWidget("", plotter.app_window)
    dock.setWidget(left)
    dock.setAllowedAreas(QtCore.Qt.LeftDockWidgetArea)
    dock.setFeatures(no_features)
    dock.setTitleBarWidget(QtWidgets.QWidget())
    plotter.app_window.addDockWidget(QtCore.Qt.LeftDockWidgetArea, dock)

    # macOS: dragging the dock boundary streams QMainWindow relayout passes, and
    # the native VTK surface repositions the whole window on each one (pyvistaqt
    # #144) -- the same jump _restore_window_pos_after fixes for discrete events,
    # but here fired continuously. We must NOT freeze the native viewport to hide
    # it (disabling a native NSView's updates mid-layout intermittently stalls the
    # dock's own resize, so the drag "doesn't budge"). Instead pin the window's
    # top-left to where the drag began and re-assert it on each resize step. A
    # window move emits a MoveEvent, not a ResizeEvent, so the pin never re-enters
    # this filter (no recursion, no layout stall). A short quiet timer ends the
    # drag and drops the anchor.
    _resize_evt = getattr(QtCore.QEvent, "Resize", None) or (QtCore.QEvent.Type.Resize)

    class _DockResizePin(QtCore.QObject):
        """Hold the window position steady while the left dock is resized."""

        def __init__(self, watched: "QtCore.QObject", window) -> None:
            super().__init__(watched)  # parented to the dock; kept alive by it
            self._window = window
            self._anchor = None
            self._timer = QtCore.QTimer(self)
            self._timer.setSingleShot(True)
            self._timer.setInterval(150)  # ms of quiet that ends a drag
            self._timer.timeout.connect(self._release)
            watched.installEventFilter(self)

        def eventFilter(self, obj, event) -> bool:
            if event.type() == _resize_evt:
                if self._anchor is None:
                    self._anchor = self._window.pos()  # remember drag-start spot
                elif self._window.pos() != self._anchor:
                    self._window.move(self._anchor)  # undo the #144 jump, live
                self._timer.start()  # restart the quiet-period countdown
            return False  # never consume: let the resize proceed normally

        def _release(self) -> None:
            self._anchor = None

    _dock_resize_pin = _DockResizePin(dock, plotter.app_window)

    def _refresh_yaml() -> None:
        """Reload the YAML editor from the active file (main thread)."""
        _restore_window_pos_after()
        if state.yaml_path is None:
            yaml_panel.set_yaml_text("")
            return
        try:
            raw = state.yaml_path.read_text()
        except Exception:
            return  # keep the last good buffer if the file is unreadable
        yaml_panel.set_yaml_text(raw)

    def _reload_from_disk() -> None:
        """Reconcile an external disk change into a clean editor buffer.

        Called from the main thread (``drain``) when the watcher reports a change
        and the buffer has no unsaved edits. Reloads the views from disk and
        remeshes, but only if the on-disk text actually differs from the buffer —
        so a self-triggered save is a no-op and never resets the cursor.
        """
        if state.yaml_path is None:
            return
        try:
            raw = state.yaml_path.read_text()
        except Exception:
            return
        if raw == yaml_panel.yaml_text():
            return
        try:
            yaml.safe_load(raw)  # validity gate only
        except Exception:
            return  # broken mid-write on disk; keep the last good buffer
        _restore_window_pos_after()
        _load_params(state)
        yaml_panel.set_yaml_text(raw)
        _sync_dirty_ui()
        # Adapt bounds-dependent decorations if the external edit moved the box.
        new_min, new_max = _load_bounds(state.yaml_path)
        if new_min is not None and (new_min, new_max) != (
            active["xyz_min"],
            active["xyz_max"],
        ):
            active["xyz_min"], active["xyz_max"] = new_min, new_max
            _clear_decorations()
            _build_decorations()
            _refresh_slice()
        _refresh_path_combo()  # the edit may have added/removed paths
        _submit(state, worker)  # external clean edits always remesh immediately

    _refresh_yaml()  # initial empty state (or the launch file via switch_to)
    yaml_panel.set_editable(state.yaml_path is not None)  # read-only until opened

    # Per-file scene state. Bounds (for decorations + slice sampling) come from
    # the active YAML and are refreshed by switch_to; decorations are the origin
    # planes + bounding box, ON by default.
    active: dict = {
        "xyz_min": None,
        "xyz_max": None,
        "handles": {
            "origin": [],
            "bounds": [],
            "axes": None,
            "curves": [],
            "workplanes": [],
            "ports": [],
            "port_labels": [],
            "cables": [],
        },
    }

    # --- Single active slice, live-tracked on remesh ---
    _SLICE_NAX = {"xy": 2, "xz": 1, "yz": 0}
    _SLICE_ACTORS = ("sdf_slice", "sdf_isolines", "sdf_zero", "raster_slice")
    _SLICE_RES = 128  # lighter than visualize's 256 to keep live updates snappy
    _DENSITY_EPSILON = 0.002  # sharper occupancy edge than the 0.01 default
    _MESH_SLICE_OPACITY = 0.3  # dim the body while a slice or aero overlay is shown
    _ASSEMBLY_OPACITY = 0.7  # solids semi-transparent in the Assembly tab so
    # overlapping / nested bodies and clearances read through the outer skin
    # Assembly tab constraints: names (name -> type of every `constraints:` entry), bodies (interference name -> its
    # two bodies), config (the editor's YAML as a dict, for the interference touch values), residuals (name -> Residual of the last measure or solve step), selected (the clicked row), job
    # (the measure in flight), pending (measure again when it ends), solve (the solve in flight).
    assembly_view: dict = {
        "names": {},
        "bodies": {},
        "config": {},
        "residuals": {},
        "selected": None,
        "job": None,
        "pending": False,
        "solve": None,
        "posed": [],  # bodies posed along a path for the clicked swept row
    }
    _ROUTING_OPACITY = 0.6  # solids semi-transparent in the Routing tab so the
    # ports and cable centerlines read through the component bodies
    # Names of the body actors in the scene. Defined before the closures below
    # that read it, so a toggle fired during start-up sees an empty set.
    registered: set = set()
    # Bodies the user made see-through or hidden (right-click menu), by name; absent = solid.
    body_looks: dict[str, str] = {}
    slice_state = {"kind": None, "plane": None}
    # Aero overlay state — set after a successful Solve, cleared on Clear or a
    # geometry change. ``actors`` are the actor handles ``add_to_plotter`` left
    # behind, captured via ``_add_and_capture`` so Clear can remove exactly those.
    # ``bar_title`` is the active scalar bar's title (per solver), needed to
    # retarget update_scalar_bar_range when the clim fields are edited.
    # ``mesh_version`` is the mesh-worker version the overlay was solved against,
    # so a same-design remesh (the progressive coarse->fine refinement) keeps the
    # overlay while a genuine geometry/param change (a new version) drops it.
    aero_state: dict = {
        "version": 0,
        "actors": [],
        "bar_title": None,
        "mesh_version": None,
    }
    _AERO_BAR_TITLE = {
        SOLVER_VLM: "delta Cp",
        SOLVER_LL_LINEAR: "sectional Cl",
        SOLVER_LL_NONLINEAR: "sectional Cl",
    }
    _AERO_SOLVER_LABEL = {
        SOLVER_VLM: "VLM",
        SOLVER_LL_LINEAR: "Lifting line (linear)",
        SOLVER_LL_NONLINEAR: "Lifting line (nonlinear)",
    }
    _AERO_RESULT_ACTOR = "aero_results"
    # Measure overlay state — ``slice`` flags that the section-properties station
    # control currently owns the live raster slice (so Clear / leaving the metric
    # can hand it back). The readout is a top-right text actor (aero's is
    # top-left), so both can be shown at once.
    # "active" gates the post-remesh live refresh: a measurement is only redrawn
    # once the user has actually engaged the Measure tab. It stays False on
    # startup and after a YAML switch, so no readout appears by default.
    measure_state: dict = {"version": 0, "slice": False, "active": False}
    _MEASURE_RESULT_ACTOR = "measure_results"
    # Latest meshed (verts, faces) per body, keyed by actor name. Populated by
    # apply_bodies; the mesh metrics read it so they never re-mesh. Defined here
    # (not at apply_bodies) so the Measure tab's setup-time refresh can see it.
    last_bodies: dict = {}
    on_bodies: list = []  # GuiContext.on_bodies: extra tabs' callbacks after a remesh

    def _current_sdf_fn():
        if state.yaml_path is None:
            return None
        try:
            # Track the live editor buffer (like the mesh path) so the slice
            # reflects unsaved edits; fall back to the file on disk when clean.
            if yaml_panel.is_dirty():
                prog = load_program_from_text(
                    yaml_panel.yaml_text(), state.yaml_path, {}
                )
            else:
                prog = load_program(state.yaml_path, dict(state.params))
            prog._build_shapes()
        except Exception:
            return None
        fn = getattr(prog, "_shape", None)
        if fn is not None:
            return fn
        shapes = getattr(prog, "_shapes", None)
        return next(iter(shapes.values())) if shapes else None

    def _slice_offset():
        widgets = getattr(plotter, "plane_widgets", None)
        if not widgets or slice_state["plane"] is None:
            return None
        try:
            return widgets[0].GetOrigin()[_SLICE_NAX[slice_state["plane"]]]
        except Exception:
            return None

    def _clear_slice():
        try:
            plotter.clear_plane_widgets()
        except Exception:
            pass
        for name in _SLICE_ACTORS:
            try:
                plotter.remove_actor(name, render=False)
            except Exception:
                pass

    def _build_slice(offset):
        kind, plane = slice_state["kind"], slice_state["plane"]
        if kind is None or active["xyz_min"] is None:
            return
        sdf_fn = _current_sdf_fn()
        if sdf_fn is None:
            return
        if kind == "sdf":
            add_sdf_slice(
                plotter,
                sdf_fn,
                active["xyz_min"],
                active["xyz_max"],
                plane=plane,
                slice_resolution=_SLICE_RES,
                initial_offset=offset,
            )
        else:
            add_raster_slice(
                plotter,
                sdf_fn,
                active["xyz_min"],
                active["xyz_max"],
                plane=plane,
                slice_resolution=_SLICE_RES,
                epsilon=_DENSITY_EPSILON,
                initial_offset=offset,
            )

    def _assembly_tab_active() -> bool:
        """True when the Assembly ribbon tab is the one currently shown."""
        try:
            return ribbon.tabText(ribbon.currentIndex()) == "Assembly"
        except Exception:
            return False

    def _routing_tab_active() -> bool:
        """True when the Routing ribbon tab is the one currently shown."""
        try:
            return ribbon.tabText(ribbon.currentIndex()) == "Routing"
        except Exception:
            return False

    def _base_mesh_opacity() -> float:
        """Default body opacity given the active view.

        A slice / aero overlay dims hardest so the overlay reads on top; failing
        that, the Assembly and Routing tabs show solids semi-transparent so
        nested bodies, clearances, ports and cables read through the skin;
        otherwise solid.
        """
        if bool(slice_state["kind"]) or bool(aero_state["actors"]):
            return _MESH_SLICE_OPACITY
        if _assembly_tab_active():
            return assembly.SEE_THROUGH if assembly_view["names"] else _ASSEMBLY_OPACITY
        if _routing_tab_active():
            return _ROUTING_OPACITY
        return 1.0

    def _fade_silhouette(body, opacity) -> None:
        """Match a body's outline to its opacity (fainter on see-through bodies)."""
        for sil in _body_outline_actors(plotter, body):
            sil.GetProperty().SetOpacity(1.0 if opacity >= 1.0 else 0.35)

    def _constraint_paint_on() -> bool:
        """Whether the Feature mesh shows the constraint faces (Assembly tab, YAML with constraints, no overlay)."""
        overlay = bool(slice_state["kind"]) or bool(aero_state["actors"])
        return _assembly_tab_active() and bool(assembly_view["names"]) and not overlay

    def _body_opacity(body) -> float:
        """A body's actor opacity: 1 for a constraint-painted Feature mesh (its faces carry their own alpha)."""
        base = (
            1.0
            if body in feature_bodies and _constraint_paint_on()
            else _base_mesh_opacity()
        )
        return body_opacity(body_looks.get(body, SOLID), base)

    def _show_body_lines(body) -> None:
        """Outlines on unless the Outlines button is off or the body is hidden; feature lines on solid bodies only."""
        look = body_looks.get(body, SOLID)
        for sil in _body_outline_actors(plotter, body):
            sil.SetVisibility(_view_opts["outlines"] and look != HIDDEN)
        show_feature_lines(plotter, body, _view_opts["outlines"] and look == SOLID)

    def _apply_mesh_opacity() -> None:
        for body in registered:
            opacity = _body_opacity(body)
            actor = plotter.actors.get(body)
            if actor is not None:
                try:
                    actor.prop.opacity = opacity
                    actor.SetVisibility(body_looks.get(body, SOLID) != HIDDEN)
                except Exception:
                    pass
            _fade_silhouette(body, opacity)
            _show_body_lines(body)
        try:
            plotter.render()
        except Exception:
            pass

    def _set_slice(kind, plane) -> None:
        _clear_slice()
        slice_state["kind"], slice_state["plane"] = kind, plane
        _build_slice(offset=None)
        _apply_mesh_opacity()

    def _refresh_slice() -> None:
        if slice_state["kind"] is None:
            return
        offset = _slice_offset()
        _clear_slice()
        _build_slice(offset=offset)

    # --- Path mode: scrub the moving body along a YAML path, show worst case ---
    # The moving body is whatever ``paths.<name>.shape`` points at; it is meshed
    # once (the live output actor) and re-posed via the actor's ``user_matrix``
    # as t is dragged — no re-meshing. The static obstacle(s) are the remaining
    # output bodies; "Worst case" runs the sequence-aware collision optimizer and
    # jumps the active body to the deepest-overlap t*, tinted red/green.
    _PATH_ACTORS = ("path_line", "path_start", "path_end")
    path_state: dict = {
        "name": None,
        "moving": None,
        "static": [],
        "path": None,
        "t": 0.0,
        "others": {},  # non-active step body -> (path_obj, fixed t)
        "dimmed": [],  # bodies faded to highlight the active step
    }

    def _current_prog():
        if state.yaml_path is None:
            return None
        try:
            if yaml_panel.is_dirty():  # as the mesher: the editor text, its own params
                return load_program_from_text(
                    yaml_panel.yaml_text(), state.yaml_path, {}
                )
            return load_program(state.yaml_path, dict(state.params))
        except Exception:
            return None

    def _set_params(values: dict[str, float]) -> None:
        yaml_panel.edit_text(set_param_values(yaml_panel.yaml_text(), values))

    def _output_maps(prog):
        """Return ``(ref_to_key, key_to_ref)`` from the program's output block.

        For a dict ``output:`` the GUI actor names are the output keys, while a
        path's ``shape`` is the underlying ref (e.g. an imported ``bwb.lid``), so
        the maps translate between them. For list/str output the actor name
        equals the ref, so both maps are empty (identity).
        """
        output_cfg = getattr(prog, "config", {}).get("output", {})
        if isinstance(output_cfg, dict):
            return {v: k for k, v in output_cfg.items()}, dict(output_cfg)
        return {}, {}

    def _set_actor_opacity(name, value) -> None:
        actor = plotter.actors.get(name)
        if actor is not None:
            try:
                actor.prop.opacity = float(value)
            except Exception:
                pass

    def _set_actor_color(name, color) -> None:
        actor = plotter.actors.get(name)
        if actor is not None:
            try:
                actor.prop.color = color
            except Exception:
                pass

    def _set_actor_pose(name, matrix) -> None:
        actor = plotter.actors.get(name)
        if actor is None:
            return
        for sil in _body_outline_actors(plotter, name):
            sil.user_matrix = np.asarray(matrix, dtype=float)  # follow the body
        for suffix in (EDGE_SUFFIX, CORNER_SUFFIX, PICK_SUFFIX):  # Feature mesh lines
            line = plotter.actors.get(name + suffix)
            if line is not None:
                line.user_matrix = np.asarray(matrix, dtype=float)
        try:
            actor.user_matrix = np.asarray(matrix, dtype=float)
        except Exception:
            # Fallback: re-pose the points directly from the base mesh.
            base = last_bodies.get(name, (None, None))[0]
            dataset = getattr(getattr(actor, "mapper", None), "dataset", None)
            if base is not None and dataset is not None:
                matrix = np.asarray(matrix, dtype=float)
                dataset.points = (
                    np.asarray(base, float) @ matrix[:3, :3].T + matrix[:3, 3]
                )

    def _add_ghost(name, t, color, opacity) -> None:
        """Add a translucent copy of the moving body posed at parameter ``t``."""
        verts, faces = last_bodies.get(path_state["moving"], (None, None))
        if verts is None or faces is None or len(faces) == 0:
            return  # nothing meshed (or Points mode: no faces to ghost)
        ghost = pv.PolyData(np.asarray(verts, dtype=float), _faces_to_pyvista(faces))
        plotter.add_mesh(
            ghost,
            name=name,
            color=color,
            opacity=opacity,
            smooth_shading=True,
            reset_camera=False,
        )
        _set_actor_pose(name, pose_matrix(path_state["path"], t))

    def _apply_sequence_others() -> None:
        """Pose + fade the non-active sequence steps (re-applied after remesh)."""
        for body, (path_obj, t) in path_state["others"].items():
            _set_actor_pose(body, pose_matrix(path_obj, t))
            _set_actor_opacity(body, _SEQUENCE_DIM_OPACITY)

    def _clear_path() -> None:
        path_slider.blockSignals(True)
        path_slider.setValue(0)
        path_slider.blockSignals(False)
        path_slider.setEnabled(False)
        for name in _PATH_ACTORS:
            try:
                plotter.remove_actor(name, render=False)
            except Exception:
                pass
        # Reset every posed body (active + the fixed sequence steps) to identity.
        if path_state["moving"]:
            _set_actor_pose(path_state["moving"], np.eye(4))
            _set_actor_color(path_state["moving"], _MESH_COLOR)  # drop worst-case tint
        for body in path_state["others"]:
            _set_actor_pose(body, np.eye(4))
        path_state.update(
            {
                "name": None,
                "moving": None,
                "static": [],
                "path": None,
                "t": 0.0,
                "others": {},
                "dimmed": [],
            }
        )
        _apply_mesh_opacity()  # restore full (slice-aware) opacity on faded bodies
        worst_btn.setEnabled(False)
        compute_btn.setEnabled(False)
        constraint_btn.setEnabled(False)
        try:
            plotter.render()
        except Exception:
            pass

    def _on_path_t(value) -> None:
        if path_state["path"] is None:
            return
        path_state["t"] = float(value)
        _set_actor_pose(path_state["moving"], pose_matrix(path_state["path"], value))
        _set_actor_color(path_state["moving"], _MESH_COLOR)  # clear worst-case tint
        try:
            plotter.render()
        except Exception:
            pass

    def _enter_path(path_name) -> None:
        _clear_path()
        prog = _current_prog()
        if prog is None:
            return
        try:
            paths = prog._build_paths()
        except Exception:
            paths = {}
        if path_name not in paths:
            return
        ref_to_key, _key_to_ref = _output_maps(prog)
        body_names = sorted(registered)

        def _moving_for(shape_ref):
            # A path's shape may be an imported ref (e.g. bwb.lid); the GUI actor
            # is named by the output key it is exposed under.
            actor_ref = ref_to_key.get(shape_ref, shape_ref)
            return infer_moving_static(actor_ref, body_names)

        path_obj, shape_ref = paths[path_name]
        moving, static = _moving_for(shape_ref)
        if moving not in registered:
            return  # the mesh hasn't arrived yet; selection is a no-op

        # Disassembly sequence (declaration order): earlier steps' bodies are
        # held at t = 1 (removed), later steps at t = 0 (still placed).
        order = list(paths.keys())
        body_order, path_by_body = [], {}
        for step_name in order:
            step_obj, step_ref = paths[step_name]
            step_moving, _ = _moving_for(step_ref)
            body_order.append(step_moving)
            path_by_body[step_moving] = step_obj
        fixed = sequence_fixed_poses(body_order, order.index(path_name))
        others = {
            body: (path_by_body[body], t)
            for body, t in fixed.items()
            if body in registered and body != moving
        }
        path_state.update(
            {
                "name": path_name,
                "moving": moving,
                "static": static,
                "path": path_obj,
                "t": 0.0,
                "others": others,
                "dimmed": list(others.keys()),
            }
        )
        # Path polyline through the moving body's centroid.
        verts = last_bodies.get(moving, (None, None))[0]
        if verts is not None and len(verts):
            base_mean = np.asarray(verts, dtype=float).mean(axis=0)
            pts = path_polyline(path_obj, base_mean)
            n_pts = len(pts)
            line = pv.PolyData(pts, lines=np.hstack([[n_pts], np.arange(n_pts)]))
            plotter.add_mesh(
                line,
                name="path_line",
                color="tomato",
                line_width=3,
                reset_camera=False,
            )
        _set_actor_pose(moving, np.eye(4))
        _apply_sequence_others()  # fix + fade the other steps
        # Persistent translucent ghosts at the path ends (t = 0 placed, t = 1),
        # like the snapshots in render_path.
        _add_ghost("path_start", 0.0, _MESH_COLOR, 0.3)
        _add_ghost("path_end", 1.0, _MESH_COLOR, 0.3)
        path_slider.blockSignals(True)
        path_slider.setValue(0)
        path_slider.blockSignals(False)
        path_slider.setEnabled(True)
        worst_btn.setEnabled(bool(static))
        compute_btn.setEnabled(bool(static))
        constraint_btn.setEnabled(bool(static))
        try:
            plotter.render()
        except Exception:
            pass

    def _compute_worst() -> None:
        if path_state["path"] is None or not path_state["static"]:
            return
        prog = _current_prog()
        if prog is None:
            return
        # Sequence-aware swept CHOMP: the active body is swept along its path and
        # checked against every other body posed by its place in the disassembly
        # order (earlier steps held at their t=1, later steps at t=0). We jump to
        # the worst-overlap pose. Hexadecatree can take a moment, so flag the
        # button busy and let it repaint before the (blocking) solve.
        worst_btn.setText("…")
        worst_btn.setEnabled(False)
        QtWidgets.QApplication.processEvents()
        try:
            result = prog.overlap_integral_swept_sequence(
                path_state["name"],
                mode=swept_mode_combo.currentData(),
                relation=swept_relation_combo.currentData(),
                kind=swept_kind_combo.currentData(),
                reduce=swept_reduce_combo.currentData(),
                band=swept_band_spin.value(),
                standoff=swept_standoff_spin.value(),
                lipschitz=swept_lipschitz_spin.value(),
                levels=swept_levels_spin.value(),
                base_res=swept_base_res_spin.value(),
                n_t_init=swept_nt_init_spin.value(),
                n_frames=swept_nframes_spin.value(),
                velocity_weight=swept_velweight_chk.isChecked(),
            )
        except Exception as exc:
            # Solver failed (degenerate geometry, rotation path, cell cap, …):
            # leave the scene as-is and surface the reason.
            _set_measure_text([f"Swept overlap failed: {type(exc).__name__}: {exc}"])
            try:
                plotter.render()
            except Exception:
                pass
            return
        finally:
            worst_btn.setText("Worst case")
            worst_btn.setEnabled(bool(path_state["static"]))
        if not result.bodies:
            _set_measure_text(["Swept overlap — no other bodies to check"])
            try:
                plotter.render()
            except Exception:
                pass
            return
        body, value, t_star = result.worst()
        # Jump the active body to the worst-case pose; tint by overlap (CHOMP cost
        # is >= 0, so any positive cost = overlap → tomato, else clear → green).
        path_slider.setValue(round(t_star * 100))  # fires _on_path_t (re-pose)
        path_state["t"] = t_star
        _set_actor_pose(path_state["moving"], pose_matrix(path_state["path"], t_star))
        color = "tomato" if value > 1e-9 else "limegreen"
        _set_actor_color(path_state["moving"], color)
        _set_measure_text(
            [
                f"Swept overlap — {path_state['moving']} vs {body}",
                f"cost = {value:.5g}  at t = {t_star:.2f}",
            ]
        )
        try:
            plotter.render()
        except Exception:
            pass

    def _compute_at_t() -> None:
        # Instantaneous overlap at the current slider pose: the active body
        # frozen at path_state["t"] vs every sequence-posed body (no sweep).
        # Tints the moving body by total cost and reports the sum + worst body.
        if path_state["path"] is None or not path_state["static"]:
            return
        prog = _current_prog()
        if prog is None:
            return
        t_now = float(path_state["t"])
        compute_btn.setText("…")
        compute_btn.setEnabled(False)
        QtWidgets.QApplication.processEvents()
        try:
            result = prog.overlap_sequence_at_t(
                path_state["name"],
                t_now,
                kind=swept_kind_combo.currentData(),
                relation=swept_relation_combo.currentData(),
                reduce=swept_reduce_combo.currentData(),
                band=swept_band_spin.value(),
                standoff=swept_standoff_spin.value(),
                lipschitz=swept_lipschitz_spin.value(),
                levels=swept_levels_spin.value(),
                base_res=swept_base_res_spin.value(),
            )
        except Exception as exc:
            _set_measure_text([f"Overlap @t failed: {type(exc).__name__}: {exc}"])
            try:
                plotter.render()
            except Exception:
                pass
            return
        finally:
            compute_btn.setText("Compute")
            compute_btn.setEnabled(bool(path_state["static"]))
        if not result.bodies:
            _set_measure_text(["Overlap @t — no other bodies to check"])
            try:
                plotter.render()
            except Exception:
                pass
            return
        total = float(result.value.sum())
        body, value, _ = result.worst()
        color = "tomato" if total > 1e-9 else "limegreen"
        _set_actor_color(path_state["moving"], color)
        _set_measure_text(
            [
                f"Overlap @ t = {t_now:.2f}  (sum over {len(result.bodies)} bodies)",
                f"total cost = {total:.5g}   worst: {body} = {value:.5g}",
            ]
        )
        try:
            plotter.render()
        except Exception:
            pass

    def _compute_constraint() -> None:
        # Across-t assembly constraint: the full swept CHOMP integral summed over
        # every static body (the scalar an optimizer would constrain). Unlike
        # "Worst case" the slider is left where it is — this reports a number.
        if path_state["path"] is None or not path_state["static"]:
            return
        prog = _current_prog()
        if prog is None:
            return
        constraint_btn.setText("…")
        constraint_btn.setEnabled(False)
        QtWidgets.QApplication.processEvents()
        try:
            result = prog.overlap_integral_swept_sequence(
                path_state["name"],
                mode=swept_mode_combo.currentData(),
                relation=swept_relation_combo.currentData(),
                kind=swept_kind_combo.currentData(),
                reduce=swept_reduce_combo.currentData(),
                band=swept_band_spin.value(),
                standoff=swept_standoff_spin.value(),
                lipschitz=swept_lipschitz_spin.value(),
                levels=swept_levels_spin.value(),
                base_res=swept_base_res_spin.value(),
                n_t_init=swept_nt_init_spin.value(),
                n_frames=swept_nframes_spin.value(),
                velocity_weight=swept_velweight_chk.isChecked(),
            )
        except Exception as exc:
            _set_measure_text([f"Swept constraint failed: {type(exc).__name__}: {exc}"])
            try:
                plotter.render()
            except Exception:
                pass
            return
        finally:
            constraint_btn.setText("Constraint")
            constraint_btn.setEnabled(bool(path_state["static"]))
        if not result.bodies:
            _set_measure_text(["Swept constraint — no other bodies to check"])
            try:
                plotter.render()
            except Exception:
                pass
            return
        total = float(result.value.sum())
        lines = [
            f"Assembly swept constraint (sum over {len(result.bodies)} bodies)",
            f"total = {total:.5g}",
        ]
        for body_b, val_b in zip(result.bodies, result.value.tolist()):
            lines.append(f"  {body_b}: {val_b:.5g}")
        _set_measure_text(lines)
        try:
            plotter.render()
        except Exception:
            pass

    def _refresh_path_combo() -> None:
        """Repopulate the path picker; keep the active path if it still exists."""
        prog = _current_prog()
        names: list[str] = []
        if prog is not None:
            try:
                names = list(prog._build_paths().keys())
            except Exception:
                names = []
        current = path_state["name"]
        path_combo.blockSignals(True)
        path_combo.clear()
        path_combo.addItem("Off")
        for name in names:
            path_combo.addItem(name)
        if current in names:
            path_combo.setCurrentIndex(names.index(current) + 1)
        else:
            path_combo.setCurrentIndex(0)
        path_combo.blockSignals(False)
        path_combo.setEnabled(bool(names))
        if current is not None and current not in names:
            _clear_path()  # the active path was removed from the YAML

    def _on_path_combo(idx) -> None:
        if idx <= 0:
            _clear_path()
        else:
            _enter_path(path_combo.itemText(idx))

    # --- Aero mode: VLM / lifting-line overlays via prog.visualize(vlm=/ll=) ---
    # The wing shape is meshed once (the live output actor); the solver runs on
    # the AeroWorker thread; the result's add_to_plotter(plotter) draws the
    # overlay actors on the main thread. The mesh dims to _MESH_SLICE_OPACITY
    # while an overlay is up, matching prog.visualize's vlm=/ll= convention.
    def _clear_aero(*, render: bool = True) -> None:
        for actor in aero_state["actors"]:
            try:
                plotter.remove_actor(actor, reset_camera=False)
            except Exception:
                pass
        aero_state["actors"] = []
        # Scalar bars live in plotter.scalar_bars, not plotter.actors; remove
        # them explicitly so a re-solve rebinds a fresh bar to the live mapper.
        for _title in set(_AERO_BAR_TITLE.values()):
            try:
                plotter.remove_scalar_bar(_title, render=False)
            except Exception:
                pass
        try:
            plotter.remove_actor(_AERO_RESULT_ACTOR)
        except Exception:
            pass
        aero_clim_min.setEnabled(False)
        aero_clim_max.setEnabled(False)
        aero_clear_btn.setEnabled(False)
        aero_solve_btn.setText("Solve")
        _apply_mesh_opacity()  # restore full opacity now that overlay is gone
        if render:
            try:
                plotter.render()
            except Exception:
                pass

    def _submit_aero() -> None:
        if state.yaml_path is None or aero_body_combo.count() == 0:
            return
        # When the buffer is dirty its own params: block is authoritative; an
        # overlay of state.params (the file's load-time values) would clobber the
        # user's in-buffer edits (mirrors _submit_buffer). Only overlay on disk.
        dirty = yaml_panel.is_dirty()
        text = yaml_panel.yaml_text() if dirty else None
        with state.lock:
            overrides = {} if dirty else dict(state.params)
        aero_worker.submit(
            state.yaml_path,
            overrides,
            text,
            solver=aero_solver_combo.currentData(),
            shape_name=aero_body_combo.currentText(),
            velocity=float(aero_v_spin.value()),
            alpha_deg=float(aero_alpha_spin.value()),
            beta_deg=float(aero_beta_spin.value()),
            n_span=int(aero_nspan_spin.value()),
            n_chord=int(aero_nchord_spin.value()),
            stability=aero_stability_check.isChecked(),
            x_cg=float(aero_xcg_spin.value())
            if aero_stability_check.isChecked()
            else None,
        )
        aero_solve_btn.setText("Solving…")

    def _aero_body_names() -> list[str]:
        """Names accepted by ``prog.get_shape``, read from the YAML's ``output:``.

        Single-output programs are meshed under the actor name ``"body"`` by
        ``mesher._to_bodies``, but ``get_shape`` only accepts the underlying
        YAML name (or no name at all), so the picker must reflect the YAML, not
        the GUI's actor-name set.
        """
        if state.yaml_path is None:
            return []
        try:
            text = (
                yaml_panel.yaml_text()
                if yaml_panel.is_dirty()
                else state.yaml_path.read_text()
            )
            config = yaml.safe_load(text) or {}
        except Exception:
            return []
        output: dict[str, Any] = config.get("output", {})
        if isinstance(output, dict):
            return list(output.keys())
        if isinstance(output, list):
            return [str(item) for item in output]
        if isinstance(output, str):
            return [output]
        return []

    def _refresh_aero_body_combo() -> None:
        names = _aero_body_names()
        aero_body_combo.blockSignals(True)
        aero_body_combo.clear()
        # Coupled assembly solve first (index 0): the worker collects every
        # wing-bearing export and solves them as one system. Stays the default
        # for multi-section / aircraft files (no body named "*wing*"); a
        # single-wing file falls through to its named wing below.
        aero_body_combo.addItem(ASSEMBLY_BODY)
        for name in names:
            aero_body_combo.addItem(name)
        # Heuristic: prefer the first body whose name contains "wing" (a single
        # named wing); otherwise keep the coupled assembly at index 0.
        for index in range(aero_body_combo.count()):
            if "wing" in aero_body_combo.itemText(index).lower():
                aero_body_combo.setCurrentIndex(index)
                break
        aero_body_combo.blockSignals(False)
        aero_body_combo.setEnabled(bool(names))
        aero_solve_btn.setEnabled(bool(names))

    # --- View toolbar: bounds/origin toggles + slice selector ---
    def _set_visible(actors, on) -> None:
        for actor in actors:
            try:
                actor.visibility = bool(on)
            except Exception:
                pass
        try:
            plotter.render()
        except Exception:
            pass

    # Ribbon-style top tabs: a View page hosts scene/slice/path/mesh/save
    # controls; an Aero page hosts the VLM/lifting-line toolbar. Both pages are
    # plain QToolBars mounted inside a QTabWidget, so each tab's content keeps
    # the existing addWidget/addAction/addSeparator API. The QTabWidget docks
    # inside a single host QToolBar to keep QMainWindow geometry stable across
    # tab switches (no relayout = no macOS window-jump).
    ribbon = QtWidgets.QTabWidget()
    # documentMode off -> rounded native macOS tabs (documentMode gives the
    # flat, chrome-less "document tab" look that reads as non-native here).
    ribbon.setDocumentMode(False)
    home_tb = QtWidgets.QToolBar()
    home_tb.setMovable(False)
    home_tb.setFloatable(False)
    assembly_tb = QtWidgets.QToolBar()
    assembly_tb.setMovable(False)
    assembly_tb.setFloatable(False)
    aero_tb = QtWidgets.QToolBar()
    aero_tb.setMovable(False)
    aero_tb.setFloatable(False)
    measure_tb = QtWidgets.QToolBar()
    measure_tb.setMovable(False)
    measure_tb.setFloatable(False)
    camera_tb = QtWidgets.QToolBar()
    camera_tb.setMovable(False)
    camera_tb.setFloatable(False)
    export_tb = QtWidgets.QToolBar()
    export_tb.setMovable(False)
    export_tb.setFloatable(False)
    import_tb = QtWidgets.QToolBar()
    import_tb.setMovable(False)
    import_tb.setFloatable(False)
    params_tb = QtWidgets.QToolBar()
    params_tb.setMovable(False)
    params_tb.setFloatable(False)
    ribbon.addTab(home_tb, "View")
    ribbon.addTab(assembly_tb, "Assembly")
    ribbon.addTab(aero_tb, "Aero")
    ribbon.addTab(measure_tb, "Measure")
    ribbon.addTab(camera_tb, "Camera")
    ribbon.addTab(export_tb, "Export")
    ribbon.addTab(import_tb, "Import")
    ribbon.addTab(params_tb, "Params")
    # Entering/leaving the Assembly tab toggles the semi-transparent solids; the
    # tab switch itself doesn't re-mesh, so re-apply opacity on the live actors.
    ribbon.currentChanged.connect(lambda _i: _apply_mesh_opacity())

    # Camera tab: orthographic views in this project's convention (Front looks
    # from +x into the part, Back from -x, Top from +z, Bottom from -z, Right
    # from +y, Left from -y), plus Isometric and a bounds-refit Reset. The
    # view_vector arg is the viewing direction (camera -> focal point), so it is
    # the negative of the eye position; the second arg is the view-up.
    _CAMERA_VIEWS = [
        ("Front", (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ("Back", (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ("Top", (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
        ("Bottom", (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
        ("Right", (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
        ("Left", (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        ("Isometric", (1.0, 1.0, 1.0), (0.0, 0.0, 1.0)),
    ]

    def _set_view(vector, viewup) -> None:
        try:
            plotter.view_vector(vector, viewup)
            plotter.reset_camera()  # refit bounds after re-orienting
            plotter.render()
        except Exception:
            pass

    for _label, _vec, _up in _CAMERA_VIEWS:
        _btn = ribbon_button(_label)
        _btn.clicked.connect(lambda _checked=False, v=_vec, u=_up: _set_view(v, u))
        camera_tb.addWidget(_btn)
    camera_tb.addSeparator()
    _reset_btn = ribbon_button("Reset")
    _reset_btn.clicked.connect(lambda: (plotter.reset_camera(), plotter.render()))
    camera_tb.addWidget(_reset_btn)

    _view_cube = _add_view_cube(plotter, _set_view, _theme_hooks)

    # Export tab: write the currently-displayed mesh (the cached `last_bodies`,
    # which is exactly what is on screen) to STL or OBJ via the core
    # torchcad.export funcs. Multiple bodies are written to a single combined
    # file (save_meshes_*). Buttons stay disabled until a mesh exists.
    def _export_mesh(suffix, fmt_label, save_single, save_multi) -> None:
        bodies = {
            name: (verts, faces)
            for name, (verts, faces) in last_bodies.items()
            if len(verts) and len(faces)
        }
        if not bodies:
            QtWidgets.QMessageBox.information(
                plotter.app_window,
                "Export",
                "Nothing to export yet — mesh a model first.",
            )
            return
        default = (
            str(state.yaml_path.with_suffix(suffix))
            if state.yaml_path is not None
            else ""
        )
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            plotter.app_window,
            f"Export {fmt_label}",
            default,
            f"{fmt_label} (*{suffix})",
        )
        if not path:
            return
        if not path.lower().endswith(suffix):
            path += suffix
        try:
            if len(bodies) == 1:
                verts, faces = next(iter(bodies.values()))
                save_single(verts, faces, path)
            else:
                save_multi(bodies, path)
        except Exception as exc:  # surface the failure instead of silent no-op
            QtWidgets.QMessageBox.critical(
                plotter.app_window, "Export failed", str(exc)
            )

    export_stl_btn = ribbon_button("Export STL")
    export_stl_btn.setEnabled(False)
    export_stl_btn.clicked.connect(
        lambda: _export_mesh(".stl", "STL", save_mesh_stl, save_meshes_stl)
    )
    export_tb.addWidget(export_stl_btn)
    export_obj_btn = ribbon_button("Export OBJ")
    export_obj_btn.setEnabled(False)
    export_obj_btn.clicked.connect(
        lambda: _export_mesh(".obj", "OBJ", save_mesh_obj, save_meshes_obj)
    )
    export_tb.addWidget(export_obj_btn)

    # Import tab: bake a STEP/STL/OBJ file into a sparse-brick SDF asset
    # (.safetensors) via the kill-on-switch BakeWorker subprocess — the same
    # bake_sdf_asset path as `torchcad import`. The user explicitly picks both
    # the source file and the output path (no implicit destination); on success
    # a summary box shows the stats and the paste-ready imported_sdf_lookup node.
    # Baking is CPU-only (point-cloud-utils + gmsh have no GPU path); only the
    # reader/query side uses cuda>mps>cpu, so there is no device control here.
    _MESH_FILTER = (
        "Meshes & B-rep (*.stl *.obj *.ply *.off *.glb *.gltf *.3mf *.dae "
        "*.stp *.step *.igs *.iges *.brep);;All files (*)"
    )
    # Advanced overrides: None = use the quality preset. Edited via the dialog.
    bake_advanced: dict[str, float | int | None] = {
        "G": None,
        "B": None,
        "band": None,
        "pad": None,
        "msf": None,
    }
    # In-flight bake bookkeeping for the progress bar + ETA.
    bake_ui: dict[str, object] = {"version": 0, "t0": None}

    import_btn = ribbon_button("Import Mesh…")
    import_tb.addWidget(import_btn)
    import_tb.addWidget(ribbon_label(" Quality "))
    import_quality = QtWidgets.QComboBox()
    import_quality.addItems(["Normal", "Fine"])
    import_quality.setToolTip(
        "Normal ≈ 90% of parts (eff 384³, ~MB, seconds). "
        "Fine ≈ 99.8% (eff 1024³, ~300 MB, ~30 s)."
    )
    import_tb.addWidget(import_quality)
    advanced_btn = ribbon_button("Advanced…")
    import_tb.addWidget(advanced_btn)
    import_tb.addSeparator()
    bake_progress = QtWidgets.QProgressBar()
    bake_progress.setRange(0, 100)
    bake_progress.setValue(0)
    bake_progress.setFixedWidth(200)
    bake_progress.setTextVisible(True)
    bake_progress.setFormat("idle")
    import_tb.addWidget(bake_progress)
    bake_eta = QtWidgets.QLabel("")
    bake_eta.setMinimumWidth(150)
    import_tb.addWidget(bake_eta)
    cancel_btn = ribbon_button("Cancel")
    cancel_btn.setEnabled(False)
    import_tb.addWidget(cancel_btn)

    # --- Params tab: browse a [B, N] batch of design vectors -----------------
    # Load a saved [B, N] tensor (one design per row) and scrub the batch with a
    # slider. The selected row becomes the active parameter overlay (written into
    # `state.params`), so every tool — mesh, Measure, path-extract, Aero — acts on
    # it, not just this tab. While a tensor is loaded ("Params mode") the left
    # dock swaps the YAML editor for a read-only list of the active design's
    # values; Exit restores the editor and the file's own params. The YAML file
    # is never written. Column k maps positionally to the k-th name in the open
    # YAML's `params:` block.
    params_load_btn = ribbon_button("Load params…")
    params_tb.addWidget(params_load_btn)
    params_exit_btn = ribbon_button("Exit params mode")
    params_exit_btn.setEnabled(False)
    params_tb.addWidget(params_exit_btn)
    params_tb.addSeparator()
    params_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
    params_slider.setEnabled(False)
    params_slider.setFixedWidth(240)
    params_slider.setMinimum(0)
    params_slider.setMaximum(0)
    params_tb.addWidget(params_slider)
    params_label = QtWidgets.QLabel(" no params loaded ")
    params_label.setMinimumWidth(140)
    params_tb.addWidget(params_label)

    def _params_row_overrides(index: int) -> dict[str, float]:
        """Map row ``index`` of the loaded tensor to a ``{name: value}`` overlay."""
        row = state.batch_params[index]
        return {name: float(row[k]) for k, name in enumerate(state.batch_names)}

    def _params_render_values(index: int, overlay: dict[str, float]) -> None:
        """Print the active design's resolved params into the read-only panel."""
        total = int(state.batch_params.shape[0])
        width = max((len(name) for name in overlay), default=4)
        tensor_names = set(state.batch_names)
        lines = [f"# design {index + 1} / {total}   (read-only)", ""]
        for name, value in overlay.items():
            mark = "" if name in tensor_names else "   (file default)"
            lines.append(f"{name:<{width}}  {value:>9.4f}{mark}")
        params_values.setPlainText("\n".join(lines))

    def _params_show(index: int) -> None:
        """Make batch design ``index`` the active overlay and re-mesh."""
        if state.batch_params is None:
            return
        total = int(state.batch_params.shape[0])
        index = max(0, min(index, total - 1))
        state.batch_index = index
        # Full overlay: file params with the tensor row's columns overridden.
        overlay = {**state.param_defaults, **_params_row_overrides(index)}
        with state.lock:
            state.params = dict(overlay)
        params_label.setText(f" design {index + 1} / {total} ")
        _params_render_values(index, overlay)
        _submit(state, worker)  # every tool reads state.params -> all see this

    def _params_set_loaded(loaded: bool) -> None:
        """Toggle controls and swap the left dock editor <-> values panel."""
        params_slider.setEnabled(loaded)
        params_exit_btn.setEnabled(loaded)
        left_stack.setCurrentIndex(1 if loaded else 0)
        if not loaded:
            yaml_panel.set_editable(state.yaml_path is not None)

    def _params_unload() -> None:
        """Exit Params mode: drop the tensor, restore the file's own params."""
        had = state.batch_params is not None
        state.batch_params = None
        state.batch_names = []
        state.batch_index = 0
        params_slider.setMaximum(0)
        params_label.setText(" no params loaded ")
        _params_set_loaded(False)
        if had:
            with state.lock:
                state.params = dict(state.param_defaults)
            _submit(state, worker)

    def _params_load() -> None:
        """Pick a [B, N] tensor file, validate against the open YAML, show row 0."""
        if state.yaml_path is None:
            _set_status_error("Open a YAML before loading a params tensor.")
            return
        if yaml_panel.is_dirty():
            _set_status_error(
                "Save or discard YAML edits before loading a params tensor."
            )
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            plotter.app_window,
            "Load params tensor",
            "",
            "Tensors (*.pt *.pth *.safetensors)",
        )
        if not path:
            return
        import torch

        from torchcad import params_io

        try:
            tensor, meta = params_io.load_param_batch(path)
        except Exception as exc:
            _set_status_error(f"Could not load params tensor: {exc}")
            return
        if not isinstance(tensor, torch.Tensor) or tensor.dim() != 2:
            _set_status_error("Params tensor must be a 2-D [B, N] tensor.")
            return
        # Compatibility: the tensor's columns map *positionally* onto the YAML's
        # params, so the only thing that must still hold is the param name/order.
        # A full-YAML fingerprint match is the fast "fully verified" path; if the
        # YAML changed since save we do NOT refuse — cosmetic edits (a solid
        # `color:`, the render-selection block under `output:`) and even geometry
        # tweaks leave the column->param mapping intact. Block only when the param
        # names themselves no longer line up (the one change that misaligns data).
        names = list(state.param_defaults.keys())
        n_cols = int(tensor.shape[1])
        if n_cols > len(names):
            _set_status_error(
                f"Tensor has {n_cols} columns but the YAML declares only "
                f"{len(names)} params; cannot map positionally."
            )
            return
        stamped = meta.get("yaml_fingerprint") if meta else None
        saved_names = meta.get("param_names") if meta else None
        if stamped is None:
            _set_status_error(
                "Loaded params tensor is unverified (no YAML fingerprint)."
            )
        elif stamped == params_io.yaml_fingerprint(state.yaml_path):
            pass  # fully verified — YAML unchanged since save
        elif isinstance(saved_names, list) and saved_names[:n_cols] != names[:n_cols]:
            _set_status_error(
                "This params file's parameter names/order no longer match the "
                "YAML, so its columns would misalign; not loading."
            )
            return
        else:
            _set_status_warn(
                "YAML changed since this params file was saved, but the "
                "parameters still match — loaded (cosmetic/geometry edits "
                "are ignored)."
            )
        state.batch_params = tensor.detach().float()
        state.batch_names = names[:n_cols]
        params_slider.setMaximum(int(tensor.shape[0]) - 1)
        params_slider.setValue(0)
        _params_set_loaded(True)
        _params_show(0)

    params_load_btn.clicked.connect(_params_load)
    params_exit_btn.clicked.connect(_params_unload)
    params_slider.valueChanged.connect(_params_show)

    def _edit_advanced() -> None:
        """Modal to override the preset's G/B/band/pad/msf (blank = preset)."""
        dlg = QtWidgets.QDialog(plotter.app_window)
        dlg.setWindowTitle("Advanced bake parameters")
        form = QtWidgets.QFormLayout(dlg)
        info = QtWidgets.QLabel("Leave a field blank to use the quality preset.")
        info.setWordWrap(True)
        form.addRow(info)
        fields: dict[str, QtWidgets.QLineEdit] = {}
        specs = [
            ("G", "Coarse cells/axis (int)"),
            ("B", "Fine cells/brick (int)"),
            ("band", "Shell thickness, brick-diagonals (float)"),
            ("pad", "Bbox→cube padding factor (float)"),
            ("msf", "gmsh mesh-size factor, B-rep only (float)"),
        ]
        for key, label in specs:
            edit = QtWidgets.QLineEdit()
            cur = bake_advanced[key]
            if cur is not None:
                edit.setText(str(cur))
            edit.setPlaceholderText("preset")
            fields[key] = edit
            form.addRow(label, edit)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel
        )
        form.addRow(buttons)
        buttons.accepted.connect(dlg.accept)
        buttons.rejected.connect(dlg.reject)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        for key, edit in fields.items():
            text = edit.text().strip()
            if not text:
                bake_advanced[key] = None
                continue
            try:
                bake_advanced[key] = int(text) if key in ("G", "B") else float(text)
            except ValueError:
                QtWidgets.QMessageBox.warning(
                    plotter.app_window,
                    "Advanced bake parameters",
                    f"'{text}' is not a valid value for {key}; using the preset.",
                )
                bake_advanced[key] = None
        # Reflect that overrides are active so the user is not surprised later.
        any_set = any(v is not None for v in bake_advanced.values())
        advanced_btn.setText("Advanced* …" if any_set else "Advanced…")

    advanced_btn.clicked.connect(_edit_advanced)

    def _start_import() -> None:
        """Pick a source file, then an output path, then kick off the bake."""
        start_dir = str(state.yaml_path.parent) if state.yaml_path is not None else ""
        source, _ = QtWidgets.QFileDialog.getOpenFileName(
            plotter.app_window, "Import mesh / B-rep", start_dir, _MESH_FILTER
        )
        if not source:
            return
        src_path = Path(source)
        default_out = str(src_path.with_suffix(".safetensors"))
        out, _ = QtWidgets.QFileDialog.getSaveFileName(
            plotter.app_window,
            "Save SDF asset as",
            default_out,
            "SDF asset (*.safetensors)",
        )
        if not out:
            return
        if not out.lower().endswith(".safetensors"):
            out += ".safetensors"
        quality = "fine" if import_quality.currentText() == "Fine" else "normal"
        version = bake_worker.submit(src_path, Path(out), quality, bake_advanced)
        bake_ui["version"] = version
        bake_ui["t0"] = time.perf_counter()
        bake_ui["loading"] = True
        bake_ui["samp_t0"] = None
        bake_ui["samp_f0"] = 0.0
        # Tessellation (gmsh) is one blocking call that streams no sub-progress and
        # is the long pole for fine/curved B-reps, so a determinate bar would sit
        # frozen at 0% with an "estimating…" ETA. Show an indeterminate busy bar +
        # a live elapsed counter (ticked by drain()) until real sampling fractions
        # arrive, so it never looks hung.
        bake_progress.setRange(0, 0)  # indeterminate / busy animation
        bake_progress.setFormat("loading geometry…")
        bake_eta.setText("0s elapsed")
        import_btn.setEnabled(False)
        cancel_btn.setEnabled(True)

    import_btn.clicked.connect(_start_import)

    def _cancel_import() -> None:
        bake_worker.cancel()
        bake_ui["version"] = 0
        bake_ui["loading"] = False
        bake_progress.setRange(0, 100)  # leave busy mode
        bake_progress.setValue(0)
        bake_progress.setFormat("cancelled")
        bake_eta.setText("")
        import_btn.setEnabled(True)
        cancel_btn.setEnabled(False)

    cancel_btn.clicked.connect(_cancel_import)

    def _show_bake_done(msg: BakeResultMsg) -> None:
        """Summary dialog with bake stats and a copy-able YAML node.

        A QMessageBox renders the informative text as rich text and collapses the
        node's leading whitespace, so the YAML loses its indentation and pastes
        broken. A small dialog with a read-only monospace field (exact text, exact
        indentation) plus a one-click "Copy YAML" button makes copying reliable.
        """
        dlg = QtWidgets.QDialog(plotter.app_window)
        dlg.setWindowTitle("Import complete")
        layout = QtWidgets.QVBoxLayout(dlg)

        summary = QtWidgets.QLabel("Baked SDF asset:\n\n" + "\n".join(msg.stats_lines))
        summary.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        layout.addWidget(summary)

        layout.addWidget(QtWidgets.QLabel("Paste into your YAML under shapes:"))
        node_yaml = msg.node_yaml or ""
        node = QtWidgets.QPlainTextEdit(node_yaml)
        node.setReadOnly(True)
        node.setFont(QtGui.QFont("Menlo"))  # monospace; preserves indentation
        # Size to the snippet (+2 lines slack for the wrapped asset path) so it
        # doesn't open as a tall empty editor.
        node.setFixedHeight((node_yaml.count("\n") + 3) * 20 + 16)
        layout.addWidget(node)

        buttons = QtWidgets.QHBoxLayout()
        copy_btn = QtWidgets.QPushButton("Copy YAML")

        def _copy() -> None:
            QtWidgets.QApplication.clipboard().setText(node_yaml)
            copy_btn.setText("Copied ✓")  # feedback without closing the dialog

        copy_btn.clicked.connect(_copy)
        ok_btn = QtWidgets.QPushButton("OK")
        ok_btn.setDefault(True)
        ok_btn.clicked.connect(dlg.accept)
        buttons.addWidget(copy_btn)
        buttons.addStretch(1)
        buttons.addWidget(ok_btn)
        layout.addLayout(buttons)

        dlg.exec()

    ribbon_holder = plotter.app_window.addToolBar("Ribbon")
    ribbon_holder.setMovable(False)
    ribbon_holder.setFloatable(False)
    # Kill the host toolbar's frame/handle so only the native tab chrome shows.
    ribbon_holder.setObjectName("ribbonHolder")  # scope: not the tab toolbars
    ribbon_holder.setStyleSheet("QToolBar#ribbonHolder { border: 0px; padding: 0px; }")
    ribbon_holder.addWidget(ribbon)
    bounds_act = ribbon_button("Bounds")
    bounds_act.setCheckable(True)
    bounds_act.setChecked(True)
    bounds_act.toggled.connect(
        lambda on: _set_visible(active["handles"].get("bounds", []), on)
    )
    home_tb.addWidget(bounds_act)
    origin_act = ribbon_button("Origin")
    origin_act.setCheckable(True)
    origin_act.setChecked(True)
    origin_act.toggled.connect(
        lambda on: _set_visible(active["handles"].get("origin", []), on)
    )
    home_tb.addWidget(origin_act)
    curves_act = ribbon_button("Curves")
    curves_act.setCheckable(True)
    curves_act.setChecked(False)  # off by default: most files define none
    curves_act.toggled.connect(
        lambda on: _set_visible(active["handles"].get("curves", []), on)
    )
    home_tb.addWidget(curves_act)
    workplanes_act = ribbon_button("Workplanes")
    workplanes_act.setCheckable(True)
    workplanes_act.setChecked(False)
    workplanes_act.toggled.connect(
        lambda on: _set_visible(active["handles"].get("workplanes", []), on)
    )
    home_tb.addWidget(workplanes_act)

    bg_act = ribbon_button("Background")
    bg_act.setToolTip("Soft grey gradient background (off: plain white)")
    bg_act.setCheckable(True)
    bg_act.setChecked(not _view_opts["white_bg"])

    def _toggle_background(on: bool) -> None:
        _view_opts["white_bg"] = not on
        _apply_theme()

    bg_act.toggled.connect(_toggle_background)
    home_tb.addWidget(bg_act)

    cube_act = ribbon_button("View cube")
    cube_act.setCheckable(True)
    cube_act.setChecked(True)

    def _toggle_cube(on: bool) -> None:
        _view_cube.SetEnabled(on)
        plotter.render()

    cube_act.toggled.connect(_toggle_cube)
    home_tb.addWidget(cube_act)

    # Display mode: mesh the surface, or sample a surface point cloud instead.
    # Only the selected one is computed, so switching re-submits the program.
    display_combo = QtWidgets.QComboBox()
    display_combo.addItem("Mesh", MODE_MESH)
    display_combo.addItem("Points", MODE_POINTS)
    display_combo.addItem("Feature mesh", MODE_FEATURE)
    display_combo.setCurrentIndex(display_combo.findData(state.display_mode))
    display_combo.setItemData(
        display_combo.findData(MODE_FEATURE),
        "Sharp mesher on the last pass: faces colored, edges and corners drawn; "
        "click a face, edge or corner for its node",
        QtCore.Qt.ItemDataRole.ToolTipRole,
    )
    # The final resolution of the shown mode, under the Display combo; Preview runs
    # a cheap pass first (Feature mesh: the DMC mesh of its own extraction).
    res_combo = QtWidgets.QComboBox()
    for choice in _RES_CHOICES:
        res_combo.addItem(str(choice))
    res_combo.setCurrentText(str(state.resolutions[state.display_mode]))
    res_combo.setToolTip("Final grid resolution of this display mode")
    preview_check = QtWidgets.QCheckBox("Preview")
    preview_check.setChecked(state.preview)
    preview_check.setToolTip(
        "Show a cheap preview first (Mesh, Points: resolution / 8, at least 32; "
        "Feature mesh: its DMC mesh)"
    )

    def _res_changed(text: str) -> None:
        state.resolutions[state.display_mode] = int(text)
        _remesh_now()

    def _preview_changed(on: bool) -> None:
        state.preview = on
        _remesh_now()

    res_combo.currentTextChanged.connect(_res_changed)
    preview_check.toggled.connect(_preview_changed)
    display_box = QtWidgets.QWidget()
    display_grid = QtWidgets.QGridLayout(display_box)
    display_grid.setContentsMargins(0, 0, 0, 0)
    display_grid.setHorizontalSpacing(6)
    display_grid.setVerticalSpacing(2)
    display_grid.addWidget(ribbon_label("Display"), 0, 0)
    display_grid.addWidget(display_combo, 0, 1, 1, 2)
    display_grid.addWidget(ribbon_label("Resolution"), 1, 0)
    res_combo.setObjectName("compactCombo")
    display_grid.addWidget(res_combo, 1, 1)
    display_grid.addWidget(preview_check, 1, 2)
    home_tb.addWidget(display_box)
    normals_act = ribbon_button("Normals")
    normals_act.setCheckable(True)
    normals_act.setChecked(False)
    normals_act.setToolTip("Color the surface by its normal, RGB = 0.5 + 0.5 n")
    home_tb.addWidget(normals_act)

    # Silhouette + crease lines; in Feature mesh mode the sharp edges and corners.
    # Hidden outline actors are not rendered, so their per-frame silhouette pass
    # costs nothing while this is off.
    outlines_act = ribbon_button("Outlines")
    outlines_act.setCheckable(True)
    outlines_act.setChecked(_view_opts["outlines"])

    def _toggle_outlines(on: bool) -> None:
        _view_opts["outlines"] = on
        for body in registered:
            _show_body_lines(body)
        plotter.render()

    outlines_act.toggled.connect(_toggle_outlines)
    home_tb.addWidget(outlines_act)

    # Triangle lines on the displayed meshes; face colors stay.
    mesh_lines_act = ribbon_button("Mesh")
    mesh_lines_act.setToolTip("Show the triangles as thin dark lines")
    mesh_lines_act.setCheckable(True)
    mesh_lines_act.setChecked(False)

    def _toggle_mesh_lines(_on: bool) -> None:
        for body in registered:
            _show_mesh_lines(body)
        plotter.render()

    mesh_lines_act.toggled.connect(_toggle_mesh_lines)
    home_tb.addWidget(mesh_lines_act)

    # Feature mesh: a muted color per face instead of the body's own color.
    face_colors_act = ribbon_button("Shade faces")
    face_colors_act.setToolTip("Feature mesh: color each face on its own")
    face_colors_act.setCheckable(True)
    face_colors_act.setChecked(False)

    def _toggle_face_colors(on: bool) -> None:
        for body in feature_bodies.values():
            paint_faces(plotter, body, on)
        _paint_assembly()
        plotter.render()

    face_colors_act.toggled.connect(_toggle_face_colors)
    home_tb.addWidget(face_colors_act)

    # The few View-menu toggles worth keeping (the menu bar is gone).
    light_act = ribbon_button("Lighting")
    light_act.setToolTip("Ambient occlusion: soft shadows in creases")
    light_act.setCheckable(True)
    light_act.setChecked(_view_opts["lighting"])

    def _toggle_lighting(on: bool) -> None:
        _view_opts["lighting"] = on
        _refresh_lighting()

    light_act.toggled.connect(_toggle_lighting)
    home_tb.addWidget(light_act)

    def _set_display_mode(_idx) -> None:
        mode = display_combo.currentData()
        with state.lock:
            state.display_mode = mode
        res_combo.blockSignals(True)  # show this mode's resolution, no extra remesh
        res_combo.setCurrentText(str(state.resolutions[mode]))
        res_combo.blockSignals(False)
        # outlines exist on meshes only; Feature mesh uses the toggle for its edges
        outlines_act.setEnabled(mode in (MODE_MESH, MODE_FEATURE))
        mesh_lines_act.setEnabled(mode in (MODE_MESH, MODE_FEATURE))
        face_colors_act.setEnabled(mode == MODE_FEATURE)
        _remesh_now()  # mesh the unsaved buffer when dirty, else the file

    display_combo.currentIndexChanged.connect(_set_display_mode)
    normals_act.toggled.connect(lambda _on: _recolor_by_normals())

    # ----- Routing tab: port/cable overlays + a referenceable-port panel -----
    routing_tb = QtWidgets.QToolBar()
    routing_tb.setMovable(False)
    routing_tb.setFloatable(False)

    def _set_ports_visible(on) -> None:
        # One toggle drives both the port arrows/dots and their text labels.
        _set_visible(active["handles"].get("ports", []), on)
        _set_visible(active["handles"].get("port_labels", []), on)

    ports_act = ribbon_button("Ports")
    ports_act.setCheckable(True)
    ports_act.setChecked(True)
    ports_act.toggled.connect(_set_ports_visible)
    routing_tb.addWidget(ports_act)
    cables_act = ribbon_button("Cables")
    cables_act.setCheckable(True)
    cables_act.setChecked(True)
    cables_act.toggled.connect(
        lambda on: _set_visible(active["handles"].get("cables", []), on)
    )
    routing_tb.addWidget(cables_act)

    def _apply_routing_overlays() -> None:
        # Port/cable overlays belong to the Routing tab; hide them on other tabs
        # (e.g. Assembly) so they don't leak in. On the Routing tab, honor the
        # individual Ports/Cables toggles.
        on = _routing_tab_active()
        handles = active["handles"]
        _set_visible(handles.get("ports", []), on and ports_act.isChecked())
        _set_visible(handles.get("port_labels", []), on and ports_act.isChecked())
        _set_visible(handles.get("cables", []), on and cables_act.isChecked())

    ribbon.currentChanged.connect(lambda _i: _apply_routing_overlays())
    # Slot the Routing tab between Assembly and Aero.
    ribbon.insertTab(ribbon.indexOf(aero_tb), routing_tb, "Routing")

    def _theme_scalar_bars(dark: bool) -> None:
        # The aero ΔCp colorbar is a VTK actor; its label/title text default to
        # black and vanish on a dark background. Recolor whatever scalar bars
        # are live to match the theme.
        rgb = (1.0, 1.0, 1.0) if dark else (0.0, 0.0, 0.0)
        try:
            bars = plotter.scalar_bars
        except Exception:
            return
        for bar in list(getattr(bars, "values", list)()):
            for prop_getter in ("GetLabelTextProperty", "GetTitleTextProperty"):
                getter = getattr(bar, prop_getter, None)
                if getter is not None:
                    getter().SetColor(*rgb)

    _theme_hooks.append(_theme_scalar_bars)

    def _theme_bounds(dark: bool) -> None:
        # The bounding-box wireframe defaults to black (set in render/pyvista);
        # recolor the live edge actors to light grey on a dark background.
        color = (0.32, 0.32, 0.36) if dark else (0.63, 0.63, 0.67)  # zinc
        for actor in active["handles"].get("bounds", []):
            try:
                actor.prop.color = color
            except Exception:
                pass

    _theme_hooks.append(_theme_bounds)
    _apply_theme()  # fire the just-registered hooks now that their widgets exist

    home_tb.addSeparator()
    home_tb.addWidget(ribbon_label(" Slice: "))
    _SLICE_ITEMS = [
        ("Off", (None, None)),
        ("SDF xy", ("sdf", "xy")),
        ("SDF xz", ("sdf", "xz")),
        ("SDF yz", ("sdf", "yz")),
        ("Density xy", ("raster", "xy")),
        ("Density xz", ("raster", "xz")),
        ("Density yz", ("raster", "yz")),
    ]
    slice_combo = QtWidgets.QComboBox()
    for label, _ in _SLICE_ITEMS:
        slice_combo.addItem(label)
    slice_combo.currentIndexChanged.connect(
        lambda idx: _set_slice(*_SLICE_ITEMS[idx][1])
    )
    home_tb.addWidget(slice_combo)

    # ----- Assembly tab: the YAML's constraints -----
    # One row per `constraints:` entry (right dock), its faces painted in its row color on the Feature mesh, the rest
    # of each body see-through, the measured points black. An interference row shows its value (ok at 0), its
    # deepest point, and tints its two bodies while violated. Solve moves every YAML param (gui/solve.py) in a worker
    # thread and writes each step into the editor; Cancel stops after the current evaluation.
    from .solve import Cancelled, evaluate_all, solve

    class _Job(QtCore.QObject):
        """fn(report) in its own QThread: report(x) emits progress(x), the return value (or the error) emits done."""

        progress = QtCore.Signal(object)
        done = QtCore.Signal(object)

        def __init__(self, fn) -> None:
            super().__init__()
            self.fn = fn
            self.worker_thread = QtCore.QThread()
            self.moveToThread(self.worker_thread)
            self.worker_thread.started.connect(self.run)

        def run(self) -> None:
            try:
                out = self.fn(self.progress.emit)
            except Exception as error:
                out = error  # shown in the dock: the GUI must not die with the thread
            self.done.emit(out)

    class _Relay(QtCore.QObject):
        """Lives in the GUI thread, so a job's signals run on_progress / on_done there (Qt widgets live there)."""

        def __init__(self, on_progress, on_done) -> None:
            super().__init__()
            self.on_progress, self.on_done = on_progress, on_done

        @QtCore.Slot(object)
        def progress(self, value) -> None:
            self.on_progress(value)

        @QtCore.Slot(object)
        def done(self, value) -> None:
            self.on_done(value)

    def _start_job(fn, on_progress, on_done) -> dict:
        """Run fn(report) in a worker thread; on_progress and on_done run in the GUI thread."""
        job = _Job(fn)
        handle: dict = {"job": job, "cancel": False}

        def finish(value) -> None:
            job.worker_thread.quit()
            job.worker_thread.wait()
            on_done(value)

        relay = _Relay(on_progress, finish)
        handle["relay"] = relay  # keep both alive until the job ends
        queued = QtCore.Qt.ConnectionType.QueuedConnection
        job.progress.connect(relay.progress, queued)
        job.done.connect(relay.done, queued)
        job.worker_thread.start()
        return handle

    def _detached(residuals: dict) -> dict:
        """The residuals without their graph (they cross into the GUI thread for display only)."""
        return {
            name: dataclasses.replace(
                r,
                equalities=r.equalities.detach(),
                inequalities=r.inequalities.detach(),
            )
            for name, r in residuals.items()
        }

    def _declared_now() -> dict:
        """name -> type of the editor's constraints (face constraints and interferences); also notes the
        interference bodies in assembly_view["bodies"]."""
        try:
            config = yaml.safe_load(yaml_panel.yaml_text()) or {}
        except yaml.YAMLError:
            return assembly_view["names"]
        if not isinstance(config, dict):
            assembly_view["bodies"], assembly_view["config"] = {}, {}
            return {}
        assembly_view["bodies"] = assembly.interference_pairs(config)
        assembly_view["config"] = config
        return assembly.entry_types(config)

    def _paint_assembly() -> None:
        """Feature mesh faces: constraint colors on the Assembly tab (only the clicked row's, if any), else the plain
        face colors."""
        on = _constraint_paint_on()
        colors = assembly.face_colors(
            assembly_view["residuals"], assembly_view["selected"]
        )
        tinted = assembly.tinted_bodies(
            assembly_view["residuals"],
            assembly_view["bodies"],
            assembly_view["selected"],
            _tolerances(),
        )
        for body in feature_bodies.values():
            actor = plotter.actors.get(body.name)
            if actor is None:
                continue
            if not on:
                paint_faces(plotter, body, face_colors_act.isChecked())
                continue
            rgba = assembly.face_rgba(
                body.labels, colors, body.solid, body.name in tinted
            )
            if body.picked is not None and body.picked[0] == "face":
                rgba[body.picked[1]] = [*PICK_RGB, 255]
            actor.mapper.lookup_table.values = rgba
        _show_measured_points()
        _pose_swept()
        _apply_mesh_opacity()

    def _pose_swept() -> None:
        """The clicked swept interference row (an entry with path:): its moving body at the row's t*, the time of its
        deepest point, with t* in the status line. A row that reads 0 has no t*: the body at its closest approach
        instead (constraints.closest_time). Any other selection: the bodies back at their placed pose."""
        for name in assembly_view["posed"]:
            _set_actor_pose(name, np.eye(4))
        assembly_view["posed"] = []
        name = assembly_view["selected"]
        if name is None or not _assembly_tab_active():
            return
        residual = assembly_view["residuals"].get(name)
        spec = (assembly_view["config"].get("constraints") or {}).get(name)
        if residual is None or not isinstance(spec, dict) or "path" not in spec:
            return
        prog = _current_prog()
        if prog is None:
            return
        t_star = float(residual.times[0][0]) if residual.times else math.nan
        moving = spec["bodies"][0]
        if math.isnan(
            t_star
        ):  # no depth (design 0 clear): the closest approach instead
            try:
                t_star, gap = assembly.closest_time(prog, name)
            except (KeyError, ValueError, RuntimeError):
                return
            text = (
                f"{name}: clear, closest at t = {t_star:.3f} of path {spec['path']} "
                f"(gap about {max(gap, 0.0):.3g}), {moving} shown there"
            )
        else:
            text = f"{name}: deepest point at t* = {t_star:.3f} of path {spec['path']}, {moving} shown there"
        try:
            path = prog._build_paths()[spec["path"]][0]
        except (KeyError, ValueError):
            return
        _set_actor_pose(moving, pose_matrix(path, t_star))
        assembly_view["posed"] = [moving]
        assembly_status.setText(text)

    def _show_measured_points() -> None:
        """The black points where the rows were measured (Points toggle, Assembly tab)."""
        points = assembly.measured_points(assembly_view["residuals"])
        if not (_assembly_tab_active() and points_btn.isChecked() and len(points)):
            plotter.remove_actor("assembly::points", reset_camera=False)
            return
        plotter.add_points(
            points,
            name="assembly::points",
            color="black",
            point_size=7 * line_scale(plotter),
            render_points_as_spheres=True,
            reset_camera=False,
        )

    def _tolerances() -> dict:
        """Interference name -> its touch value for the shown residuals (ok at or below it)."""
        try:
            return assembly.tolerances(
                assembly_view["config"], assembly_view["residuals"]
            )
        except (KeyError, TypeError, ValueError):  # a half-typed YAML: exact 0
            return {}

    def _refresh_rows() -> None:
        """The dock list: one row per constraint, swatch, name, type, ok or x, its rows."""
        assembly_list.clear()
        tolerance = _tolerances()
        rows = assembly.kinds(assembly_view["names"], assembly_view["residuals"])
        for index, (name, kind) in enumerate(rows.items()):
            text = assembly.row_text(
                name,
                kind,
                assembly_view["residuals"].get(name),
                tolerance.get(name, 0.0),
                assembly_view["config"],
            )
            item = QtWidgets.QListWidgetItem(text)
            swatch = QtGui.QPixmap(14, 14)
            swatch.fill(QtGui.QColor(assembly.row_color(index)))
            item.setIcon(QtGui.QIcon(swatch))
            item.setData(QtCore.Qt.ItemDataRole.UserRole, name)
            assembly_list.addItem(item)
            if name == assembly_view["selected"]:
                item.setSelected(True)

    def _measure_constraints() -> None:
        """Measure the constraints of the editor text in a worker thread (one at a time, the latest text wins)."""
        if assembly_view["solve"] is not None or not _assembly_tab_active():
            return
        assembly_view["names"] = _declared_now()
        if not assembly_view["names"]:
            assembly_view["residuals"] = {}
            _refresh_rows()
            assembly_status.setText("no constraints: in this YAML")
            return
        if assembly_view["job"] is not None:
            assembly_view["pending"] = True
            return
        prog = _current_prog()
        if prog is None:
            assembly_status.setText("the YAML does not load")
            return
        started = time.perf_counter()

        def done(value) -> None:
            assembly_view["job"] = None
            if isinstance(value, Exception):
                assembly_view["residuals"] = {}
                assembly_status.setText(f"{type(value).__name__}: {value}")
            else:
                assembly_view["residuals"] = value
                kinds = assembly.kinds(assembly_view["names"], value)
                tolerance = _tolerances()
                ok = sum(
                    assembly.holds(r, kinds.get(n), tolerance.get(n, 0.0))
                    for n, r in value.items()
                )
                seconds = time.perf_counter() - started
                assembly_status.setText(
                    f"{ok}/{len(value)} hold, measured in {seconds:.1f} s"
                )
            _refresh_rows()
            _paint_assembly()
            plotter.render()
            if assembly_view["pending"]:
                assembly_view["pending"] = False
                _measure_constraints()

        assembly_view["job"] = _start_job(
            lambda _report: _detached(evaluate_all(prog)),
            lambda _value: None,
            done,
        )

    def _run_solve() -> None:
        """Solve in a worker thread; each step's params go into the YAML editor."""
        if assembly_view["solve"] is not None or not assembly_view["names"]:
            return
        prog = _current_prog()
        if prog is None:
            solve_status.setText("the YAML does not load")
            return
        started = time.perf_counter()
        written = {
            name: float(v)
            for name, v in (prog.config.get("params") or {}).items()
            if isinstance(v, (int, float))
        }
        count = {"steps": 0, "cost": None}

        def work(report):
            def on_step(values, cost, residuals) -> None:
                report((values, cost, _detached(residuals)))
                if assembly_view["solve"]["cancel"]:
                    raise Cancelled

            try:
                solve(
                    prog,
                    on_step=on_step,
                    stop=lambda: assembly_view["solve"]["cancel"],
                )
            except Cancelled:
                return "cancelled"
            return "solved"

        def step(value) -> None:
            values, cost, residuals = value
            count["steps"] += 1
            count["cost"] = cost
            changed = {
                n: v for n, v in values.items() if v != written.get(n)
            }  # exact: a touch can hinge on the last digits
            try:
                _set_params(changed)
                written.update(changed)
            except (
                ValueError
            ) as error:  # e.g. inline params ({...}): the editor writes one per line
                assembly_view["solve"]["cancel"] = True
                solve_status.setText(f"cannot write the params into the YAML: {error}")
                return
            assembly_view["residuals"] = residuals
            _refresh_rows()
            _paint_assembly()
            solve_status.setText(f"step {count['steps']}  cost {cost:.2e}")

        def done(value) -> None:
            assembly_view["solve"] = None
            solve_btn.setEnabled(True)
            cancel_btn.setEnabled(False)
            seconds = time.perf_counter() - started
            if isinstance(value, Exception):
                solve_status.setText(f"solve failed: {type(value).__name__}: {value}")
            else:
                cost = "" if count["cost"] is None else f", cost {count['cost']:.2e}"
                kept = (
                    " (the last step's params are kept)" if value == "cancelled" else ""
                )
                solve_status.setText(
                    f"{value}: {count['steps']} steps{cost}, {seconds:.1f} s{kept}"
                )
            _measure_constraints()

        solve_btn.setEnabled(False)
        cancel_btn.setEnabled(True)
        solve_status.setText("solving ...")
        assembly_view["solve"] = _start_job(work, step, done)

    def _cancel_solve() -> None:
        if assembly_view["solve"] is not None:
            assembly_view["solve"]["cancel"] = True
            solve_status.setText("cancelling after this evaluation ...")

    def _on_row_clicked(item) -> None:
        """Click a row: paint only its faces and select its YAML lines; click it again for all rows."""
        name = item.data(QtCore.Qt.ItemDataRole.UserRole)
        if assembly_view["selected"] == name:
            assembly_view["selected"] = None
            assembly_list.clearSelection()
        else:
            assembly_view["selected"] = name
            span = yaml_node_lines(yaml_panel.yaml_text(), name, section="constraints")
            if span is not None:
                yaml_panel.select_lines(*span)
        _paint_assembly()
        plotter.render()

    def _on_assembly_tab(_index) -> None:
        """Entering the tab: the dock, Feature mesh when the YAML has constraints, a fresh measure."""
        on = _assembly_tab_active()
        if on != assembly_dock.isVisible():
            _restore_window_pos_after()
            assembly_dock.setVisible(on)
        if on:
            assembly_view["names"] = _declared_now()
            if assembly_view["names"] and display_combo.currentData() != MODE_FEATURE:
                display_combo.setCurrentIndex(display_combo.findData(MODE_FEATURE))
            _refresh_rows()
            _measure_constraints()
        _paint_assembly()
        plotter.render()

    def _on_assembly_bodies(_bodies) -> None:
        """After a remesh: paint the new Feature meshes, measure the new text (not while solving)."""
        if _assembly_tab_active():
            _measure_constraints()
        _paint_assembly()

    solve_btn = ribbon_button("Solve")
    solve_btn.setToolTip(
        "Move every YAML param until the constraints hold (Levenberg-Marquardt)"
    )
    solve_btn.clicked.connect(lambda: _run_solve())
    assembly_tb.addWidget(solve_btn)
    cancel_btn = ribbon_button("Cancel")
    cancel_btn.setToolTip(
        "Stop the solve after its current evaluation, keep the last step's params"
    )
    cancel_btn.setEnabled(False)
    cancel_btn.clicked.connect(lambda: _cancel_solve())
    assembly_tb.addWidget(cancel_btn)
    points_btn = ribbon_button("Points")
    points_btn.setToolTip("Show the points where the constraints were measured")
    points_btn.setCheckable(True)
    points_btn.setChecked(True)
    points_btn.toggled.connect(lambda _on: (_show_measured_points(), plotter.render()))
    assembly_tb.addWidget(points_btn)
    assembly_tb.addSeparator()

    assembly_list = QtWidgets.QListWidget()
    assembly_list.itemClicked.connect(_on_row_clicked)
    assembly_status = QtWidgets.QLabel("")
    assembly_status.setWordWrap(True)
    assembly_box = QtWidgets.QWidget()
    assembly_layout = QtWidgets.QVBoxLayout(assembly_box)
    assembly_layout.setContentsMargins(6, 6, 6, 6)
    assembly_layout.addWidget(ribbon_label("Constraints"))
    assembly_layout.addWidget(assembly_list, 1)
    assembly_layout.addWidget(assembly_status)
    solve_status = QtWidgets.QLabel("")  # the last solve: steps, cost, time
    solve_status.setWordWrap(True)
    assembly_layout.addWidget(solve_status)
    assembly_dock = QtWidgets.QDockWidget("", plotter.app_window)
    assembly_dock.setWidget(assembly_box)
    assembly_dock.setAllowedAreas(QtCore.Qt.RightDockWidgetArea)
    assembly_dock.setFeatures(no_features)
    assembly_dock.setTitleBarWidget(QtWidgets.QWidget())
    plotter.app_window.addDockWidget(QtCore.Qt.RightDockWidgetArea, assembly_dock)
    assembly_dock.setVisible(False)
    ribbon.currentChanged.connect(_on_assembly_tab)
    on_bodies.append(_on_assembly_bodies)

    # Assembly tab: pick a YAML path to drag its bound body along (+ worst case).
    assembly_tb.addWidget(ribbon_label(" Path: "))
    path_combo = QtWidgets.QComboBox()
    path_combo.addItem("Off")
    path_combo.setEnabled(False)
    path_combo.currentIndexChanged.connect(_on_path_combo)
    assembly_tb.addWidget(path_combo)
    worst_btn = ribbon_button("Worst case")
    worst_btn.setEnabled(False)
    worst_btn.clicked.connect(lambda: _compute_worst())
    assembly_tb.addWidget(worst_btn)
    # Compute: instantaneous overlap at the current slider t (single pose).
    compute_btn = ribbon_button("Compute")
    compute_btn.setEnabled(False)
    compute_btn.clicked.connect(lambda: _compute_at_t())
    assembly_tb.addWidget(compute_btn)
    # Constraint: across-t aggregate (sum over all bodies); slider stays put.
    constraint_btn = ribbon_button("Constraint")
    constraint_btn.setEnabled(False)
    constraint_btn.clicked.connect(lambda: _compute_constraint())
    assembly_tb.addWidget(constraint_btn)
    assembly_tb.addWidget(ribbon_label(" t "))
    path_slider = QtWidgets.QSlider(QtCore.Qt.Horizontal)
    path_slider.setMinimum(0)
    path_slider.setMaximum(100)
    path_slider.setValue(0)
    path_slider.setFixedWidth(120)  # fixed width: never relayouts (window-jump)
    # Native macOS QSlider draws the sub-page fill across the full groove while
    # the handle center travels inset by a handle-radius on each end, so the blue
    # fill outruns the white knob. Styling the slider routes it through
    # QStyleSheetStyle, which derives the sub-page rect and the handle rect from
    # the same groove geometry -> fill stays locked to the knob at every value.
    path_slider.setStyleSheet(
        "QSlider::groove:horizontal { height: 4px; background: #d0d0d0;"
        " border-radius: 2px; }"
        "QSlider::sub-page:horizontal { background: #0a84ff; border-radius: 2px; }"
        "QSlider::handle:horizontal { width: 14px; margin: -6px 0;"
        " border-radius: 7px; background: white; border: 1px solid #b0b0b0; }"
    )
    path_slider.setEnabled(False)
    path_slider.valueChanged.connect(lambda v: _on_path_t(v / 100.0))
    assembly_tb.addWidget(path_slider)

    # Swept-overlap (CHOMP) controls for the "Worst case" button. These map 1:1
    # to CADProgram.overlap_integral_swept_sequence(...) — the sequence-aware
    # swept CHOMP depth/overlap metric that replaced the deprecated min-clearance
    # along-sequence solver. The active body is swept along the selected path and
    # checked against every other body posed by its place in the disassembly
    # sequence; the worst static body / time is reported.
    def _labeled(
        bar: QtWidgets.QToolBar, widget: QtWidgets.QWidget, label: str
    ) -> list:
        """Add a ``label`` + ``widget`` pair to ``bar``; return the wrapping
        QActions so the caller can show/hide the pair together (toggle actions,
        not widgets — the same macOS caveat as the measure toolbar)."""
        label_act = bar.addWidget(ribbon_label(label))
        widget_act = bar.addWidget(widget)
        return [label_act, widget_act]

    swept_mode_combo = QtWidgets.QComboBox()
    for _m in ("hexadecatree", "grid"):  # default hexadecatree (dense adaptive)
        swept_mode_combo.addItem(_m, _m)
    swept_relation_combo = QtWidgets.QComboBox()
    for _r in ("keepout", "contain"):  # disassembly: body must stay clear → keepout
        swept_relation_combo.addItem(_r, _r)
    swept_kind_combo = QtWidgets.QComboBox()
    for _k in ("depth", "volume"):
        swept_kind_combo.addItem(_k.capitalize(), _k)
    swept_reduce_combo = QtWidgets.QComboBox()
    for _rd in ("sum", "mean"):
        swept_reduce_combo.addItem(_rd, _rd)
    swept_band_spin = QtWidgets.QDoubleSpinBox()
    swept_band_spin.setDecimals(3)
    swept_band_spin.setRange(0.001, 1000.0)
    swept_band_spin.setSingleStep(0.001)
    swept_band_spin.setValue(_OVERLAP_BAND)
    swept_standoff_spin = QtWidgets.QDoubleSpinBox()
    swept_standoff_spin.setDecimals(3)
    swept_standoff_spin.setRange(0.0, 1000.0)
    swept_standoff_spin.setSingleStep(0.01)
    swept_standoff_spin.setValue(0.0)
    swept_lipschitz_spin = QtWidgets.QDoubleSpinBox()
    swept_lipschitz_spin.setDecimals(2)
    swept_lipschitz_spin.setRange(0.1, 100.0)
    swept_lipschitz_spin.setSingleStep(0.1)
    swept_lipschitz_spin.setValue(1.0)
    swept_levels_spin = QtWidgets.QSpinBox()
    swept_levels_spin.setRange(1, 8)
    swept_levels_spin.setValue(3)
    swept_base_res_spin = QtWidgets.QSpinBox()
    swept_base_res_spin.setRange(4, 64)
    swept_base_res_spin.setValue(15)
    swept_nt_init_spin = QtWidgets.QSpinBox()  # hexadecatree temporal seed
    swept_nt_init_spin.setRange(2, 64)
    swept_nt_init_spin.setValue(8)
    swept_nframes_spin = QtWidgets.QSpinBox()  # grid temporal frames
    swept_nframes_spin.setRange(2, 256)
    swept_nframes_spin.setValue(32)
    swept_velweight_chk = QtWidgets.QCheckBox("vel-weight")
    swept_velweight_chk.setChecked(True)

    # Row 1 (main assembly toolbar): the two behavioural switches stay with the
    # path / worst-case / slider controls.
    assembly_tb.addSeparator()
    _labeled(assembly_tb, swept_mode_combo, " mode ")
    _labeled(assembly_tb, swept_relation_combo, " relation ")

    # The remaining swept-overlap tuning params live in a "Settings" popup, so the
    # ribbon stays one row on every tab. n_frames (grid only) and n_t_init
    # (hexadecatree only) are mode-gated so a param the current mode ignores is
    # hidden.
    sweep_panel = QtWidgets.QFrame(None, QtCore.Qt.WindowType.Popup)
    sweep_panel.setObjectName("sweepPanel")
    sweep_form = QtWidgets.QFormLayout(sweep_panel)
    sweep_form.setContentsMargins(14, 12, 14, 12)
    sweep_form.setVerticalSpacing(6)
    for _label, _widget in (
        ("kind", swept_kind_combo),
        ("levels", swept_levels_spin),
        ("base_res", swept_base_res_spin),
        ("reduce", swept_reduce_combo),
        ("band", swept_band_spin),
        ("standoff", swept_standoff_spin),
        ("lipschitz", swept_lipschitz_spin),
        ("n_frames", swept_nframes_spin),
        ("n_t_init", swept_nt_init_spin),
    ):
        sweep_form.addRow(ribbon_label(_label), _widget)
    sweep_form.addRow("", swept_velweight_chk)

    sweep_btn = ribbon_button("Settings")
    sweep_btn.setToolTip("Swept-overlap tuning parameters")

    def _show_sweep_panel() -> None:
        sweep_panel.adjustSize()
        sweep_panel.move(sweep_btn.mapToGlobal(sweep_btn.rect().bottomLeft()))
        sweep_panel.show()

    sweep_btn.clicked.connect(_show_sweep_panel)
    assembly_tb.addWidget(sweep_btn)

    def _apply_swept_visibility() -> None:
        """Mode-gate the temporal params: n_frames for grid, n_t_init for hexa."""
        mode = swept_mode_combo.currentData()
        sweep_form.setRowVisible(swept_nframes_spin, mode == "grid")
        sweep_form.setRowVisible(swept_nt_init_spin, mode == "hexadecatree")

    swept_mode_combo.currentIndexChanged.connect(lambda _i: _apply_swept_visibility())
    _apply_swept_visibility()

    # Keep only the requested built-in tabs, then add the extra ones (run_gui args).
    if tabs is not None:
        for i in reversed(range(ribbon.count())):
            if ribbon.tabText(i) not in tabs:
                ribbon.removeTab(i)
    context = GuiContext(
        plotter, state, _current_prog, last_bodies, _set_params, on_bodies
    )
    for make_tab in extra_tabs or []:
        title, widget = make_tab(context)
        ribbon.addTab(widget, title)

    # Pin one ribbon height for every tab so switching tabs never shrinks/grows
    # the toolbar (the macOS window-jump the ribbon is built to avoid).
    # minimumHeight (not fixedHeight) so a low pre-show sizeHint can still grow.
    _ribbon_h = (
        ribbon.tabBar().sizeHint().height()
        + max(home_tb.sizeHint().height(), assembly_tb.sizeHint().height())
        + 4
    )
    ribbon.setMinimumHeight(_ribbon_h)

    # Aero tab content: VLM / linear LL / nonlinear LL solver + inputs.
    aero_solver_combo = QtWidgets.QComboBox()
    aero_solver_combo.addItem("VLM", SOLVER_VLM)
    aero_solver_combo.addItem("Linear LL", SOLVER_LL_LINEAR)
    aero_solver_combo.addItem("Nonlinear LL", SOLVER_LL_NONLINEAR)
    aero_tb.addWidget(aero_solver_combo)
    aero_body_combo = QtWidgets.QComboBox()
    aero_body_combo.setMinimumContentsLength(10)
    aero_body_combo.setEnabled(False)
    aero_tb.addWidget(aero_body_combo)
    # Fixed-width spinboxes — toolbar must not relayout on focus (window-jump).
    aero_tb.addWidget(ribbon_label(" V "))
    aero_v_spin = QtWidgets.QDoubleSpinBox()
    aero_v_spin.setRange(0.1, 1000.0)
    aero_v_spin.setDecimals(1)
    aero_v_spin.setSingleStep(1.0)
    aero_v_spin.setValue(50.0)
    aero_v_spin.setFixedWidth(76)
    aero_tb.addWidget(aero_v_spin)
    aero_tb.addWidget(ribbon_label(" α "))
    aero_alpha_spin = QtWidgets.QDoubleSpinBox()
    aero_alpha_spin.setRange(-30.0, 30.0)
    aero_alpha_spin.setDecimals(1)
    aero_alpha_spin.setSingleStep(0.5)
    aero_alpha_spin.setValue(5.0)
    aero_alpha_spin.setFixedWidth(64)
    aero_tb.addWidget(aero_alpha_spin)
    # Sideslip beta: drives the lateral coefficients (CY/Cl/Cn) of a normal
    # solve and the beta stability derivatives. Always visible.
    aero_tb.addWidget(ribbon_label(" β "))
    aero_beta_spin = QtWidgets.QDoubleSpinBox()
    aero_beta_spin.setRange(-30.0, 30.0)
    aero_beta_spin.setDecimals(1)
    aero_beta_spin.setSingleStep(0.5)
    aero_beta_spin.setValue(0.0)
    aero_beta_spin.setFixedWidth(64)
    aero_tb.addWidget(aero_beta_spin)
    aero_tb.addWidget(ribbon_label(" n_span "))
    aero_nspan_spin = QtWidgets.QSpinBox()
    aero_nspan_spin.setRange(2, 256)
    aero_nspan_spin.setValue(20)
    aero_nspan_spin.setFixedWidth(56)
    aero_tb.addWidget(aero_nspan_spin)
    aero_nchord_label = ribbon_label(" n_chord ")
    aero_tb.addWidget(aero_nchord_label)
    aero_nchord_spin = QtWidgets.QSpinBox()
    aero_nchord_spin.setRange(2, 64)
    aero_nchord_spin.setValue(20)
    aero_nchord_spin.setFixedWidth(56)
    aero_tb.addWidget(aero_nchord_spin)
    # Stability mode: run stability_derivatives() instead of a single force
    # solve. Orthogonal to the solver combo (which still picks the underlying
    # VLM/LL/NLL method). x_cg feeds the static margin and is only meaningful
    # here, so it is enabled only while Stability is checked.
    aero_stability_check = QtWidgets.QCheckBox("Stability")
    aero_tb.addWidget(aero_stability_check)
    aero_xcg_label = ribbon_label(" x_cg ")
    aero_tb.addWidget(aero_xcg_label)
    aero_xcg_spin = QtWidgets.QDoubleSpinBox()
    aero_xcg_spin.setRange(-1.0e3, 1.0e3)
    aero_xcg_spin.setDecimals(3)
    aero_xcg_spin.setSingleStep(0.05)
    aero_xcg_spin.setValue(0.0)
    aero_xcg_spin.setFixedWidth(72)
    aero_xcg_spin.setEnabled(False)
    aero_tb.addWidget(aero_xcg_spin)

    def _on_aero_stability_toggled(checked: bool) -> None:
        aero_xcg_spin.setEnabled(checked)
        aero_xcg_label.setEnabled(checked)

    aero_stability_check.toggled.connect(_on_aero_stability_toggled)
    aero_solve_btn = ribbon_button("Solve")
    aero_solve_btn.setEnabled(False)
    aero_solve_btn.clicked.connect(_submit_aero)
    aero_tb.addWidget(aero_solve_btn)
    aero_clear_btn = ribbon_button("Clear")
    aero_clear_btn.setEnabled(False)
    aero_clear_btn.clicked.connect(_clear_aero)
    aero_tb.addWidget(aero_clear_btn)

    # Colorbar range fields: editable min/max for the active scalar bar. Wide
    # range and signed, since dCp / Cl span negatives. Disabled until a solve.
    aero_tb.addWidget(ribbon_label(" clim "))
    _clim_guard = {"on": False}

    def _make_clim_spin() -> QtWidgets.QDoubleSpinBox:
        spin = QtWidgets.QDoubleSpinBox()
        spin.setRange(-1.0e6, 1.0e6)
        spin.setDecimals(3)
        spin.setSingleStep(0.05)
        spin.setFixedWidth(72)
        spin.setEnabled(False)
        return spin

    aero_clim_min = _make_clim_spin()
    aero_clim_max = _make_clim_spin()

    def _apply_clim() -> None:
        # Push the edited (min, max) onto the active scalar bar's mapper. Guard
        # against the valueChanged that fires while we populate the fields.
        if _clim_guard["on"] or not aero_state["actors"]:
            return
        lo, hi = aero_clim_min.value(), aero_clim_max.value()
        if hi <= lo:
            return  # ignore inverted/degenerate ranges; keep the last good clim
        try:
            plotter.update_scalar_bar_range((lo, hi), name=aero_state["bar_title"])
            plotter.render()
        except Exception:
            pass

    aero_clim_min.valueChanged.connect(lambda _v: _apply_clim())
    aero_clim_max.valueChanged.connect(lambda _v: _apply_clim())
    aero_tb.addWidget(aero_clim_min)
    aero_tb.addWidget(aero_clim_max)

    def _aero_scalar(value):
        """First batch element of a coefficient as a float, or None.

        Force-solve results expose float properties; ``StabilityResult`` fields
        are ``[B]`` tensors (or ``None`` when not requested). Reduce both to a
        printable scalar; ``None`` and NaN propagate as None so the caller skips
        the line.
        """
        if value is None:
            return None
        try:
            scalar = float(value.reshape(-1)[0])  # [B] tensor
        except AttributeError:
            scalar = float(value)  # already a Python number
        if math.isnan(scalar):  # NaN (e.g. neutral point of a degenerate shape)
            return None
        return scalar

    def _aero_results_text(msg) -> str:
        """One-line-per-coefficient readout for the in-view overlay box.

        For a force solve this is CL/CD/CM/lateral coeffs and the dimensional
        L/D. For a stability solve (``StabilityResult``) it is the base
        coefficients followed by the requested alpha/beta derivatives, the
        neutral point, and the static margin. Fields that are ``None`` (a
        derivative that was not requested) or NaN (degenerate geometry) are
        skipped.
        """
        result = msg.result
        lines = [_AERO_SOLVER_LABEL.get(msg.solver, msg.solver)]
        if msg.stability:
            lines[0] += " — stability"
            rows = (
                ("CL", "{:.4f}"),
                ("CD", "{:.5f}"),
                ("CY", "{:.4f}"),
                ("Cl", "{:.4f}"),
                ("Cm", "{:.4f}"),
                ("Cn", "{:.4f}"),
                ("CLa", "{:.4f} /rad"),
                ("Cma", "{:.4f} /rad"),
                ("CYb", "{:.4f} /rad"),
                ("Clb", "{:.4f} /rad"),
                ("Cnb", "{:.4f} /rad"),
                ("x_np", "{:.4f}"),
                ("x_np_lateral", "{:.4f}"),
                ("static_margin", "{:.4f}"),
            )
        else:
            rows = (
                ("CL", "{:.4f}"),
                ("CD", "{:.5f}"),
                ("CM", "{:.4f}"),
                ("CY", "{:.4f}"),
                ("Cl", "{:.4f}"),
                ("Cn", "{:.4f}"),
                ("L", "{:.3g} N"),
                ("D", "{:.3g} N"),
            )
        for key, fmt in rows:
            value = _aero_scalar(getattr(result, key, None))
            if value is not None:
                lines.append(f"{key} = {fmt.format(value)}")
        lines.append(f"{msg.build_ms:.0f} ms")
        return "\n".join(lines)

    def _show_aero_overlay(msg) -> None:
        """Draw the results text box and seed the clim fields from the bar."""
        title = _AERO_BAR_TITLE.get(msg.solver)
        aero_state["bar_title"] = title
        # Results text box, top-left, theme-colored, replacing any prior one.
        rgb = (0.94, 0.94, 0.94) if _os_is_dark() else (0.1, 0.1, 0.1)
        try:
            plotter.add_text(
                _aero_results_text(msg),
                position="upper_left",
                font_size=10,
                color=rgb,
                name=_AERO_RESULT_ACTOR,
            )
        except Exception:
            pass
        # Seed clim fields from the scalar bar's lookup-table range.
        clim = None
        try:
            lut = plotter.scalar_bars[title].GetLookupTable()
            lo, hi = lut.GetRange()
            clim = (float(lo), float(hi))
        except Exception:
            clim = None
        _clim_guard["on"] = True
        try:
            if clim is not None:
                aero_clim_min.setValue(clim[0])
                aero_clim_max.setValue(clim[1])
            aero_clim_min.setEnabled(clim is not None)
            aero_clim_max.setEnabled(clim is not None)
        finally:
            _clim_guard["on"] = False

    def _on_aero_solver_changed(index: int) -> None:
        is_vlm = aero_solver_combo.itemData(index) == SOLVER_VLM
        aero_nchord_label.setVisible(is_vlm)
        aero_nchord_spin.setVisible(is_vlm)

    aero_solver_combo.currentIndexChanged.connect(_on_aero_solver_changed)

    # --- Measure tab: kernel measurement queries shown as an in-view readout ---
    # The metric selector drives three interaction styles. The cheap mesh metrics
    # (volume / area / watertight / bbox) are derived on the spot from the mesh
    # the renderer already built (last_bodies) — never a fresh mesh — and shown
    # the instant they are picked, tracking edits live. The three "Structural
    # Properties" entries bake in a cut plane: each drops a draggable raster slice
    # and recomputes the section on the MeasureWorker when the plane widget comes
    # to rest. The pair metrics (overlap) take two component shapes
    # and an explicit Compute (the SDF solves are not free). Mass properties
    # is whole-program (every massive part, not a body pick) and goes through
    # the MeasureWorker like section/overlap (it re-meshes each massive
    # part's own local frame, so it can't reuse the cached output-body mesh);
    # it auto-refreshes like the plain metrics since CADProgram caches part
    # moments internally. The readout draws top-right, clear of the aero
    # coefficients box top-left.
    _PLAIN_KINDS = (METRIC_VOLUME, METRIC_AREA, METRIC_WATERTIGHT, METRIC_BBOX)
    _PAIR_KINDS = (METRIC_OVERLAP,)
    _WHOLE_KINDS = (METRIC_MASS,)

    def _measure_body_refs() -> list[tuple[str, str]]:
        """Selectable bodies for section/pair metrics as (label, ref) pairs.

        Labels are the ``output:`` body names (the rendered actors). Refs are
        the buildable shape names handed to the solver. For a dict ``output:``
        the label is the actor key and the ref is its value (e.g. ``chassis``
        -> ``bwb.chassis``), so imported assembly bodies become measurable.
        List / scalar outputs have label == ref.
        """
        if state.yaml_path is None:
            return []
        try:
            text = (
                yaml_panel.yaml_text()
                if yaml_panel.is_dirty()
                else state.yaml_path.read_text()
            )
            config = yaml.safe_load(text) or {}
        except Exception:
            return []
        output = config.get("output")
        if isinstance(output, dict):
            return [(str(key), str(ref)) for key, ref in output.items()]
        if isinstance(output, list):
            return [(str(entry), str(entry)) for entry in output]
        if isinstance(output, str):
            return [(output, output)]
        return []

    def _measure_name_source(kind: str) -> list[tuple[str, str]]:
        # Mesh metrics read whatever the renderer meshed (keyed by actor name —
        # "body" for a single output), so the value always matches the mesh on
        # screen. Section + pair metrics build individual bodies by name, so
        # they list the output bodies (label == on-screen actor, ref ==
        # buildable shape, including imported "ns.shape" refs from a dict
        # output:). Mass properties has no body pick (whole program) — an
        # empty source disables/hides the body combo (see _refresh_measure_combos).
        if kind in _PLAIN_KINDS:
            return [(name, name) for name in last_bodies]
        if kind in _WHOLE_KINDS:
            return []
        return _measure_body_refs()

    measure_metric_combo = QtWidgets.QComboBox()
    for _label, _data in (
        ("Volume", (METRIC_VOLUME, None)),
        ("Surface area", (METRIC_AREA, None)),
        ("Watertight", (METRIC_WATERTIGHT, None)),
        ("Bounding box", (METRIC_BBOX, None)),
        ("Structural Properties xy", (METRIC_SECTION, "xy")),
        ("Structural Properties xz", (METRIC_SECTION, "xz")),
        ("Structural Properties yz", (METRIC_SECTION, "yz")),
        ("Overlap", (METRIC_OVERLAP, None)),
        ("Mass properties", (METRIC_MASS, None)),
    ):
        measure_metric_combo.addItem(_label, _data)
    measure_tb.addWidget(measure_metric_combo)

    measure_body_combo = QtWidgets.QComboBox()
    measure_body_combo.setMinimumContentsLength(10)
    measure_body_combo.setEnabled(False)
    measure_tb.addWidget(measure_body_combo)
    measure_vs_label = ribbon_label(" vs ")
    # Widgets added to a QToolBar are wrapped in a QWidgetAction; on macOS,
    # widget.setVisible(False) is unreliable (the toolbar re-shows the widget on
    # relayout because the action stays visible). Toggle the action instead. We
    # keep the action handles for every conditionally-shown measure widget.
    measure_vs_act = measure_tb.addWidget(measure_vs_label)
    measure_b_combo = QtWidgets.QComboBox()
    measure_b_combo.setMinimumContentsLength(10)
    measure_b_combo.setEnabled(False)
    measure_b_act = measure_tb.addWidget(measure_b_combo)
    measure_torsion_chk = QtWidgets.QCheckBox("Torsion J")
    measure_torsion_act = measure_tb.addWidget(measure_torsion_chk)

    def _add_labeled(widget: QtWidgets.QWidget, label: str) -> list:
        """Add a ``label`` + ``widget`` pair to the measure toolbar.

        Returns both wrapping QActions so the caller can show/hide the label
        and its widget together (toggling actions, not widgets — see above).
        """
        label_act = measure_tb.addWidget(ribbon_label(label))
        widget_act = measure_tb.addWidget(widget)
        return [label_act, widget_act]

    # Overlap hyperparameters (shown only for the Overlap metric). Labels use the
    # raw API parameter names. kind="depth" -> CADProgram.overlap_integral(band=);
    # kind="volume" -> CADProgram.overlap_volume(epsilon=). base_res/levels feed
    # both. band and epsilon both stay visible; each path ignores the other's.
    overlap_kind_combo = QtWidgets.QComboBox()
    for _k in ("depth", "volume"):
        # Display capitalized ("Depth"/"Volume"); item data stays the lowercase
        # API value passed to overlap_integral(kind=)/overlap_volume().
        overlap_kind_combo.addItem(_k.capitalize(), _k)
    overlap_kind_combo.setCurrentIndex(overlap_kind_combo.findData(_OVERLAP_KIND))
    overlap_base_res_spin = QtWidgets.QSpinBox()
    overlap_base_res_spin.setRange(4, 64)
    overlap_base_res_spin.setValue(_OVERLAP_BASE_RES)
    overlap_levels_spin = QtWidgets.QSpinBox()
    overlap_levels_spin.setRange(1, 10)
    overlap_levels_spin.setValue(_OVERLAP_LEVELS)
    overlap_epsilon_spin = QtWidgets.QDoubleSpinBox()
    overlap_epsilon_spin.setDecimals(3)
    # No real upper bound on epsilon (sigmoid sharpness scales with feature
    # size, so large-scale geometry wants it > 1). A tight max makes the spin
    # box live-reject any leading digit that can't stay in range (e.g. typing
    # "2" when max is 1.0), which reads as "can't type that number".
    overlap_epsilon_spin.setRange(0.001, 1000.0)
    overlap_epsilon_spin.setSingleStep(0.005)
    overlap_epsilon_spin.setValue(_OVERLAP_EPSILON)
    # CHOMP ramp width for the depth path (a length, not a sigmoid sharpness).
    overlap_band_spin = QtWidgets.QDoubleSpinBox()
    overlap_band_spin.setDecimals(3)
    overlap_band_spin.setRange(0.001, 1000.0)
    overlap_band_spin.setSingleStep(0.001)
    overlap_band_spin.setValue(_OVERLAP_BAND)
    # band feeds only the depth path, epsilon only the volume path. They are
    # kept in separate act groups so each shows only when its mode is selected;
    # the common controls (kind/base_res/levels) show for any overlap mode.
    # _add_labeled is called in toolbar order: kind, base_res, levels, band,
    # epsilon.
    # Raw and normalized values are shown together in the result readout (no
    # toggle to discover); the normalized line reads "(not wired yet)" until the
    # normalization moves from the optimizer trial into the kernel
    # (OverlapIntegralResult.value_normalized).
    _overlap_common_acts = (
        _add_labeled(overlap_kind_combo, " kind ")
        + _add_labeled(overlap_base_res_spin, " base_res ")
        + _add_labeled(overlap_levels_spin, " levels ")
    )
    _overlap_band_acts = _add_labeled(overlap_band_spin, " band ")
    _overlap_epsilon_acts = _add_labeled(overlap_epsilon_spin, " epsilon ")

    def _apply_overlap_param_visibility() -> None:
        """Show overlap controls only for the overlap metric, and show band/
        epsilon only for the path that consumes each (band->depth, epsilon->
        volume)."""
        metric_kind, _plane = measure_metric_combo.currentData()
        is_overlap = metric_kind == METRIC_OVERLAP
        mode = overlap_kind_combo.currentData()
        for act in _overlap_common_acts:
            act.setVisible(is_overlap)
        for act in _overlap_band_acts:
            act.setVisible(is_overlap and mode == "depth")
        for act in _overlap_epsilon_acts:
            act.setVisible(is_overlap and mode == "volume")

    overlap_kind_combo.currentIndexChanged.connect(
        lambda _i: _apply_overlap_param_visibility()
    )

    measure_btn = ribbon_button("Compute")
    measure_btn.setEnabled(False)
    measure_btn_act = measure_tb.addWidget(measure_btn)
    measure_clear_btn = ribbon_button("Clear")
    measure_clear_btn.setEnabled(False)
    measure_tb.addWidget(measure_clear_btn)

    def _set_measure_text(lines: list[str]) -> None:
        """Draw the readout top-right (clear of the aero box top-left)."""
        rgb = (0.94, 0.94, 0.94) if _os_is_dark() else (0.1, 0.1, 0.1)
        try:
            plotter.add_text(
                "\n".join(lines),
                position="upper_right",
                font_size=10,
                color=rgb,
                name=_MEASURE_RESULT_ACTOR,
            )
            plotter.render()
        except Exception:
            pass
        measure_clear_btn.setEnabled(True)

    def _refresh_measure_combos() -> None:
        kind, _plane = measure_metric_combo.currentData()
        pairs = _measure_name_source(kind)
        labels = [label for label, _ref in pairs]
        # Preserve the user's pick across remeshes; only fall back to a default
        # when the previous name is gone (or nothing was selected yet). The
        # buildable ref rides along as item data (read at submit time).
        for combo, default_idx in ((measure_body_combo, 0), (measure_b_combo, 1)):
            prev = combo.currentText()
            combo.blockSignals(True)
            combo.clear()
            for label, ref in pairs:
                combo.addItem(label, ref)
            if prev in labels:
                combo.setCurrentText(prev)
            elif labels:
                combo.setCurrentIndex(min(default_idx, len(labels) - 1))
            combo.blockSignals(False)
        is_pair = kind in _PAIR_KINDS
        enough = len(pairs) >= (2 if is_pair else 1)
        measure_body_combo.setEnabled(bool(pairs))
        measure_b_combo.setEnabled(bool(pairs))
        measure_btn.setEnabled(enough)

    def _compute_plain() -> None:
        """Derive a mesh metric from the renderer's mesh on the main thread."""
        kind, _plane = measure_metric_combo.currentData()
        if kind not in _PLAIN_KINDS:
            return
        body = measure_body_combo.currentText()
        entry = last_bodies.get(body)
        if entry is None or len(entry[0]) == 0 or len(entry[1]) == 0:
            return  # nothing meshed yet for this body
        import torch

        from torchcad.measure import (
            _compute_surface_area_from_mesh,
            _compute_volume_from_mesh,
            _is_watertight,
        )

        verts_np, faces_np = entry
        verts = torch.as_tensor(verts_np, dtype=torch.float32)
        faces = torch.as_tensor(faces_np, dtype=torch.long)
        if kind == METRIC_VOLUME:
            value = float(_compute_volume_from_mesh(verts, faces))
            lines = [f"Volume — {body}", f"V = {value:.5g}"]
        elif kind == METRIC_AREA:
            value = float(_compute_surface_area_from_mesh(verts, faces))
            lines = [f"Surface area — {body}", f"A = {value:.5g}"]
        elif kind == METRIC_WATERTIGHT:
            lines = [
                f"Watertight — {body}",
                "yes" if bool(_is_watertight(faces)) else "no",
            ]
        else:  # METRIC_BBOX
            lo = verts.min(dim=0).values
            hi = verts.max(dim=0).values
            size = hi - lo
            lines = [
                f"Bounding box — {body}",
                f"x [{float(lo[0]):.4g}, {float(hi[0]):.4g}]",
                f"y [{float(lo[1]):.4g}, {float(hi[1]):.4g}]",
                f"z [{float(lo[2]):.4g}, {float(hi[2]):.4g}]",
                (
                    f"size [{float(size[0]):.4g}, {float(size[1]):.4g}, "
                    f"{float(size[2]):.4g}]"
                ),
            ]
        _set_measure_text(lines)

    def _measure_drop_slice() -> None:
        # Hand the live slice back when section properties no longer owns it.
        if not measure_state["slice"]:
            return
        measure_state["slice"] = False
        slice_state["kind"] = slice_state["plane"] = None
        _clear_slice()
        _apply_mesh_opacity()

    def _compute_mass() -> None:
        """Submit a whole-program mass-properties solve (MeasureWorker)."""
        if state.yaml_path is None:
            return
        kind, _plane = measure_metric_combo.currentData()
        if kind != METRIC_MASS:
            return
        # When the buffer is dirty its own params: block is authoritative; an
        # overlay of state.params (the file's load-time values) would clobber the
        # user's in-buffer edits (mirrors _submit_buffer). Only overlay on disk.
        dirty = yaml_panel.is_dirty()
        text = yaml_panel.yaml_text() if dirty else None
        with state.lock:
            overrides = {} if dirty else dict(state.params)
        measure_worker.submit(
            state.yaml_path,
            overrides,
            text,
            kind=METRIC_MASS,
            body="",
            batch_index=state.batch_index,
        )

    def _section_compute() -> None:
        """Submit a section-properties solve at the plane widget's offset."""
        if state.yaml_path is None or not measure_state["slice"]:
            return
        kind, plane = measure_metric_combo.currentData()
        if kind != METRIC_SECTION:
            return
        body = measure_body_combo.currentData() or measure_body_combo.currentText()
        offset = _slice_offset()
        if not body or offset is None:
            return
        # When the buffer is dirty its own params: block is authoritative; an
        # overlay of state.params (the file's load-time values) would clobber the
        # user's in-buffer edits (mirrors _submit_buffer). Only overlay on disk.
        dirty = yaml_panel.is_dirty()
        text = yaml_panel.yaml_text() if dirty else None
        with state.lock:
            overrides = {} if dirty else dict(state.params)
        measure_worker.submit(
            state.yaml_path,
            overrides,
            text,
            kind=METRIC_SECTION,
            body=body,
            plane=plane,
            station=offset,
            compute_torsion=measure_torsion_chk.isChecked(),
        )

    def _section_attach() -> None:
        # Recompute when the plane widget comes to rest (one shot per drag).
        widgets = getattr(plotter, "plane_widgets", None)
        if not widgets:
            return
        try:
            widgets[0].AddObserver(
                "EndInteractionEvent", lambda *_a: _section_compute()
            )
        except Exception:
            pass

    def _enter_section(plane: str) -> None:
        slice_combo.setCurrentIndex(0)  # surrender the View-tab plane-widget slice
        measure_state["slice"] = True
        slice_state["kind"], slice_state["plane"] = "raster", plane
        _clear_slice()
        _build_slice(offset=None)  # drop the draggable slice at the box center
        _apply_mesh_opacity()
        _section_attach()
        _section_compute()

    def _submit_measure() -> None:
        """Compute button — pair metrics only (overlap)."""
        if state.yaml_path is None:
            return
        kind, _plane = measure_metric_combo.currentData()
        if kind not in _PAIR_KINDS:
            return
        # Item data carries the buildable ref (e.g. "bwb.chassis"); the visible
        # text is the friendly actor label. Fall back to text for plain combos.
        body = measure_body_combo.currentData() or measure_body_combo.currentText()
        body_b = measure_b_combo.currentData() or measure_b_combo.currentText()
        if not body or not body_b:
            return
        # When the buffer is dirty its own params: block is authoritative; an
        # overlay of state.params (the file's load-time values) would clobber the
        # user's in-buffer edits (mirrors _submit_buffer). Only overlay on disk.
        dirty = yaml_panel.is_dirty()
        text = yaml_panel.yaml_text() if dirty else None
        with state.lock:
            overrides = {} if dirty else dict(state.params)
        measure_state["active"] = True
        measure_worker.submit(
            state.yaml_path,
            overrides,
            text,
            kind=kind,
            body=body,
            body_b=body_b,
            overlap_kind=overlap_kind_combo.currentData(),
            overlap_base_res=overlap_base_res_spin.value(),
            overlap_levels=overlap_levels_spin.value(),
            overlap_band=overlap_band_spin.value(),
            overlap_epsilon=overlap_epsilon_spin.value(),
        )
        measure_btn.setText("…")

    measure_btn.clicked.connect(_submit_measure)

    def _clear_measure(*, render: bool = True) -> None:
        measure_state["active"] = False
        try:
            plotter.remove_actor(_MEASURE_RESULT_ACTOR)
        except Exception:
            pass
        _measure_drop_slice()
        measure_clear_btn.setEnabled(False)
        if render:
            try:
                plotter.render()
            except Exception:
                pass

    measure_clear_btn.clicked.connect(lambda: _clear_measure())

    def _on_measure_metric_changed(_index: int, compute: bool = True) -> None:
        kind, plane = measure_metric_combo.currentData()
        is_pair = kind in _PAIR_KINDS
        is_section = kind == METRIC_SECTION
        # Toggle the wrapping QActions, not the widgets: hiding toolbar widgets
        # directly is unreliable on macOS (see widget-creation comment).
        measure_vs_act.setVisible(is_pair)
        measure_b_act.setVisible(is_pair)
        measure_torsion_act.setVisible(is_section)
        measure_btn_act.setVisible(is_pair)  # plain auto-runs; section drag-driven
        # band shows only for depth, epsilon only for volume (per current mode).
        _apply_overlap_param_visibility()
        _refresh_measure_combos()
        # The startup init call sets widget visibility only; it must not draw a
        # readout (no measurement is shown until the user picks a metric).
        if not compute:
            return
        measure_state["active"] = True  # user engaged a metric → live-refresh it
        if not is_section:
            _measure_drop_slice()
        if is_section:
            _enter_section(plane)
        elif kind in _PLAIN_KINDS:
            _compute_plain()
        elif kind in _WHOLE_KINDS:
            _compute_mass()
        # pair: wait for the Compute button

    def _on_measure_body_changed(_index: int) -> None:
        kind, _plane = measure_metric_combo.currentData()
        if kind in _PLAIN_KINDS:
            _compute_plain()
        elif kind == METRIC_SECTION:
            _section_compute()
        # pair: recompute is explicit via the Compute button

    def _measure_refresh_live() -> None:
        """After a remesh: re-run the live metric so its number tracks the edit.

        Plain metrics recompute here from the fresh mesh; section properties
        recompute in the drain's slice branch, once the slice (and its plane
        widget) have been rebuilt. Mass properties resubmits to the worker —
        CADProgram's local-part-moments cache makes a pose-only re-solve
        cheap (see MeasureWorker docstring).
        """
        if not measure_state["active"]:
            return  # nothing engaged yet (startup / fresh YAML) → draw nothing
        kind, _plane = measure_metric_combo.currentData()
        if kind in _PLAIN_KINDS:
            _compute_plain()
        elif kind in _WHOLE_KINDS:
            _compute_mass()
        elif kind in _PAIR_KINDS:
            try:
                plotter.remove_actor(_MEASURE_RESULT_ACTOR)  # now stale
            except Exception:
                pass
            measure_clear_btn.setEnabled(measure_state["slice"])

    measure_metric_combo.currentIndexChanged.connect(_on_measure_metric_changed)
    measure_body_combo.currentIndexChanged.connect(_on_measure_body_changed)
    measure_torsion_chk.toggled.connect(lambda _b: _section_compute())
    _on_measure_metric_changed(measure_metric_combo.currentIndex(), compute=False)

    # Mesh controls: auto-remesh toggle, manual remesh.
    home_tb.addSeparator()
    auto_check = QtWidgets.QCheckBox("auto-remesh")
    auto_check.setChecked(state.auto_remesh)
    auto_check.toggled.connect(lambda checked: setattr(state, "auto_remesh", checked))
    home_tb.addWidget(auto_check)
    remesh_btn = ribbon_button("Remesh")
    remesh_btn.clicked.connect(lambda: _remesh_now())
    home_tb.addWidget(remesh_btn)

    home_tb.addSeparator()
    save_btn = ribbon_button("Save")
    save_btn.setEnabled(False)  # enabled only while the buffer is dirty
    home_tb.addWidget(save_btn)

    # Re-fire the theme now that every ribbon widget exists; the combo-text
    # recolor walks ribbon.findChildren(QComboBox), and several combos are
    # created after the earlier _apply_theme() call above.
    polish_ribbon(ribbon)
    _apply_theme()

    # --- Editable YAML buffer: live remesh, save, and dirty tracking ---
    def _update_title() -> None:
        if state.yaml_path is None:
            plotter.app_window.setWindowTitle("TorchCAD")
            return
        mark = " *" if yaml_panel.is_dirty() else ""
        plotter.app_window.setWindowTitle(f"TorchCAD - {state.yaml_path.name}{mark}")

    def _sync_dirty_ui() -> None:
        yaml_panel.update_dirty_marker()
        save_btn.setEnabled(yaml_panel.is_dirty())
        _update_title()

    def _remesh_now() -> None:
        """Manual remesh: mesh the unsaved buffer when dirty, else the file."""
        if yaml_panel.is_dirty():
            _submit_buffer(state, worker, yaml_panel.yaml_text())
        else:
            _submit(state, worker)

    def _resolve_save_conflict() -> str:
        """Ask how to handle a save when the file changed on disk underneath us.

        Returns ``"overwrite"``, ``"reload"``, or ``"cancel"``.
        """
        box = QtWidgets.QMessageBox(plotter.app_window)
        box.setWindowTitle("File changed on disk")
        name = state.yaml_path.name if state.yaml_path else "This file"
        box.setText(f"{name} was modified on disk since you opened it.")
        box.setInformativeText(
            "Overwrite it with your edits, reload from disk (discarding your "
            "edits), or cancel?"
        )
        role = QtWidgets.QMessageBox.ButtonRole
        overwrite = box.addButton("Overwrite", role.AcceptRole)
        reload_btn = box.addButton("Reload", role.DestructiveRole)
        cancel = box.addButton("Cancel", role.RejectRole)
        box.setDefaultButton(cancel)
        box.exec()
        clicked = box.clickedButton()
        if clicked == overwrite:
            return "overwrite"
        if clicked == reload_btn:
            return "reload"
        return "cancel"

    def _save() -> None:
        if state.yaml_path is None or not yaml_panel.is_dirty():
            return
        # Conflict guard: the buffer is anchored to the disk text we loaded. If
        # disk has since diverged (an external edit while we held unsaved edits),
        # confirm before clobbering the newer file.
        try:
            on_disk = state.yaml_path.read_text()
            conflict = on_disk != yaml_panel.baseline_text()
        except FileNotFoundError:
            conflict = False  # file is gone; the write below recreates it
        except (OSError, UnicodeDecodeError):
            # File exists but can't be read (permissions, encoding, transient
            # IO). We can't rule out an external edit, so treat it as a conflict
            # rather than silently clobbering the on-disk file.
            conflict = True
        if conflict:
            choice = _resolve_save_conflict()
            if choice == "cancel":
                return
            if choice == "reload":
                _reload_from_disk()  # discard buffer edits, load + remesh disk
                return
            # "overwrite": fall through and write the buffer over disk
        try:
            state.yaml_path.write_text(yaml_panel.yaml_text())
        except Exception:
            return  # leave the buffer dirty; the user can retry
        yaml_panel.mark_clean()
        _sync_dirty_ui()
        _refresh_path_combo()  # the saved buffer may have added/removed paths

    def _confirm_discard() -> bool:
        """Prompt to save/discard unsaved edits. True = ok to proceed."""
        SB = QtWidgets.QMessageBox.StandardButton
        box = QtWidgets.QMessageBox(plotter.app_window)
        box.setWindowTitle("Unsaved changes")
        name = state.yaml_path.name if state.yaml_path else "This file"
        box.setText(f"{name} has unsaved changes.")
        box.setStandardButtons(SB.Save | SB.Discard | SB.Cancel)
        box.setDefaultButton(SB.Save)
        choice = box.exec()
        if choice == SB.Save:
            _save()
            return not yaml_panel.is_dirty()  # proceed only if the save stuck
        return choice == SB.Discard

    # Debounced live remesh: each edit restarts the timer; it fires once the
    # user pauses, and only remeshes if the buffer currently parses as YAML.
    edit_timer = QtCore.QTimer()
    edit_timer.setSingleShot(True)
    edit_timer.setInterval(250)

    def _on_yaml_edited() -> None:
        _sync_dirty_ui()
        edit_timer.start()

    def _apply_buffer_bounds(text) -> None:
        """Adapt the bounds box + slice extent when the buffer's bounds change.

        The geometry already remeshes from the buffer; this keeps the
        bounds-dependent decorations in sync without waiting for a file switch.
        """
        if state.yaml_path is None:
            return
        try:
            prog = load_program_from_text(text, state.yaml_path, {})
            new_min, new_max = tuple(prog.xyz_min), tuple(prog.xyz_max)
        except Exception:
            return  # mid-edit / missing bounds — leave the current box
        if (new_min, new_max) == (active["xyz_min"], active["xyz_max"]):
            return  # bounds unchanged (e.g. a geometry-only edit)
        active["xyz_min"], active["xyz_max"] = new_min, new_max
        _clear_decorations()
        _build_decorations(prog)
        _refresh_slice()

    def _live_remesh() -> None:
        text = yaml_panel.yaml_text()
        try:
            yaml.safe_load(text)  # validity gate only
        except yaml.YAMLError:
            return  # mid-edit / invalid — keep the last good mesh
        _submit_buffer(state, worker, text)
        _apply_buffer_bounds(text)

    edit_timer.timeout.connect(_live_remesh)
    yaml_panel.connect_text_changed(_on_yaml_edited)
    save_btn.clicked.connect(_save)
    save_key = getattr(QtGui.QKeySequence, "Save", None) or (
        QtGui.QKeySequence.StandardKey.Save
    )
    save_shortcut = QtGui.QShortcut(QtGui.QKeySequence(save_key), plotter.app_window)
    save_shortcut.activated.connect(_save)

    # Guard the window close: a dirty buffer prompts Save / Discard / Cancel.
    _close_event = getattr(QtCore.QEvent, "Close", None) or QtCore.QEvent.Type.Close

    class _CloseGuard(QtCore.QObject):
        def eventFilter(self, _obj, event) -> bool:
            if (
                event.type() == _close_event
                and yaml_panel.is_dirty()
                and not _confirm_discard()
            ):
                event.ignore()
                return True
            return False

    close_guard = _CloseGuard()
    plotter.app_window.installEventFilter(close_guard)

    first_fit = {"done": False}

    # Feature mesh picking: a click (no drag) selects the corner, edge or face under
    # the cursor; a popup names it, with a link that selects its node in the YAML.
    feature_pick: dict = {"body": None, "path": ""}  # the picked body, its tap path

    feature_popup = QtWidgets.QLabel(plotter.app_window, QtCore.Qt.WindowType.ToolTip)
    feature_popup.setTextFormat(QtCore.Qt.TextFormat.RichText)
    feature_popup.setTextInteractionFlags(
        QtCore.Qt.TextInteractionFlag.LinksAccessibleByMouse
    )
    feature_popup.setStyleSheet(
        "QLabel { background: palette(base); border: 1px solid palette(mid); padding: 6px; }"
    )
    feature_popup.hide()

    def _show_pick_in_yaml(_link: str) -> None:
        span = yaml_node_lines(yaml_panel.yaml_text(), feature_pick["path"])
        if span is not None:
            yaml_panel.select_lines(*span)
        feature_popup.hide()

    feature_popup.linkActivated.connect(_show_pick_in_yaml)

    def _clear_feature_pick() -> None:
        body = feature_bodies.get(feature_pick["body"])
        if body is not None:
            highlight(plotter, body, face_colors_act.isChecked(), None)
        feature_pick.update(body=None, path="")
        feature_popup.hide()

    def _feature_click(x: float, y: float) -> None:
        hit = pick_feature(plotter, feature_bodies, x, y)
        _clear_feature_pick()
        if hit is not None:
            name, kind, index = hit
            body = feature_bodies[name]
            highlight(plotter, body, face_colors_act.isChecked(), (kind, index))
            text, path = describe(body.labels, kind, index)
            feature_pick.update(body=name, path=path)
            link = '<br><a href="yaml">Show in YAML</a>' if path else ""
            feature_popup.setText(text + link)
            feature_popup.adjustSize()
            feature_popup.move(QtGui.QCursor.pos() + QtCore.QPoint(14, 14))
            feature_popup.show()
        _paint_assembly()
        plotter.render()

    on_click(plotter.iren.interactor, _feature_click, lambda: bool(feature_bodies))

    def _set_look(body, look) -> None:
        if look == SOLID:
            body_looks.pop(body, None)
        else:
            body_looks[body] = look
        _apply_mesh_opacity()

    def _look_menu(x, y) -> None:
        """Right-click menu: set the look of the body under the cursor, or make any changed body solid again."""
        name = pick_body(plotter, registered, body_looks, x, y)
        changed = sorted(body for body in body_looks if body in registered)
        if name is None and not changed:
            return
        menu = QtWidgets.QMenu(plotter.app_window)
        if name is not None:
            header = menu.addAction(name)  # which body the choices below act on
            header.setEnabled(False)
            for look, label in LOOKS.items():
                action = menu.addAction(label)
                action.setCheckable(True)
                action.setChecked(body_looks.get(name, SOLID) == look)
                action.triggered.connect(
                    lambda _on=False, look=look: _set_look(name, look)
                )
        if changed:
            menu.addSeparator()
            solid_menu = menu.addMenu("Make solid again")
            for body in changed:
                action = solid_menu.addAction(f"{body} ({body_looks[body]})")
                action.triggered.connect(
                    lambda _on=False, body=body: _set_look(body, SOLID)
                )
            menu.addAction("All solid").triggered.connect(
                lambda _on=False: _all_solid()
            )
        menu.exec(QtGui.QCursor.pos())

    def _all_solid() -> None:
        body_looks.clear()
        _apply_mesh_opacity()

    on_click(
        plotter.iren.interactor, _look_menu, lambda: bool(registered), button="Right"
    )

    # Points mode: last points, normals and body color per actor name, so the
    # Normals button can recolor the clouds without a new sampling pass.
    point_clouds: dict = {}

    def _draw_points(name) -> None:
        """Add the cloud of ``name``: body color, or normal RGB (0.5 + 0.5 n) if Normals is on."""
        verts, normals, color = point_clouds[name]
        style = {
            "name": name,
            "reset_camera": not first_fit["done"],
            "render_points_as_spheres": True,
            "point_size": _POINT_SIZE,
            "opacity": _base_mesh_opacity(),
        }
        if normals_act.isChecked() and normals is not None:
            rgb = np.clip((0.5 + 0.5 * np.asarray(normals)) * 255, 0, 255).astype(
                np.uint8
            )
            plotter.add_points(verts, scalars=rgb, rgb=True, **style)
        else:
            plotter.add_points(verts, color=color, **style)

    def _redraw_points() -> None:
        for name in point_clouds:
            _draw_points(name)

    def _color_mesh_by_normals(name) -> None:
        """Normals on: color mesh ``name`` by its vertex normals (same RGB as the
        point clouds). Edits the live mapper, so pose and opacity stay put."""
        actor = plotter.actors.get(name)
        if actor is None or name in point_clouds or name in feature_bodies:
            return  # feature meshes keep their face colors
        mapper = actor.GetMapper()
        if not normals_act.isChecked():
            mapper.ScalarVisibilityOff()
            return
        # pyvista >= 0.49 puts a smooth-shading filter between the mesh and the
        # mapper, and the filter rebuilds the mapper input on each render. So
        # the colors go on the source mesh, and the filter passes them through.
        surface = pv.wrap(_source_data(mapper))
        if "normal_rgb" not in surface.point_data:
            normals = surface.point_data.get("Normals")
            if normals is None:
                normals = surface.point_normals
            rgb = np.clip((0.5 + 0.5 * np.asarray(normals)) * 255, 0, 255)
            # set_array, not [...] =: do not make it the active scalars, so
            # copies of this mesh (outline hull, slices) stay uncolored.
            surface.point_data.set_array(rgb.astype(np.uint8), "normal_rgb")
            surface.Modified()
        mapper.SetScalarModeToUsePointFieldData()
        mapper.SelectColorArray("normal_rgb")
        mapper.SetColorModeToDirectScalars()
        mapper.ScalarVisibilityOn()

    def _show_mesh_lines(name) -> None:
        """Mesh button: thin dark triangle lines on mesh ``name`` (not on point clouds)."""
        actor = plotter.actors.get(name)
        if actor is None or name in point_clouds:
            return
        prop = actor.GetProperty()
        prop.SetEdgeVisibility(mesh_lines_act.isChecked())
        prop.SetEdgeColor(0.0, 0.0, 0.0)
        prop.SetLineWidth(line_scale(plotter))

    def _recolor_by_normals() -> None:
        _redraw_points()
        for name in registered:
            _color_mesh_by_normals(name)
        plotter.render()

    def _update_status_info(bodies, points: bool, final: bool) -> None:
        """Status bar summary: file · bodies · triangles (or points) · pass."""
        parts = [state.yaml_path.name] if state.yaml_path else []
        n_bodies = sum(1 for verts, _faces in bodies.values() if len(verts))
        parts.append(f"{n_bodies} {'body' if n_bodies == 1 else 'bodies'}")
        if points:
            count = sum(len(verts) for verts, _faces in bodies.values())
            parts.append(f"{count:,} points")
        else:
            count = sum(len(faces) for _verts, faces in bodies.values())
            parts.append(f"{count:,} triangles")
        parts.append("final" if final else "preview")
        status_summary[:] = parts
        _refresh_status_info()

    status_summary: list[str] = []  # the last applied mesh's summary parts

    def _refresh_status_info() -> None:
        """Show the summary, plus "meshing at N…" while a build is in flight."""
        parts = list(status_summary)
        with state.lock:
            building = state.status.building
            resolution = state.resolutions[state.display_mode]
        if building:
            parts.append(f"meshing at {resolution}…")
        status_info.setText("  ·  ".join(parts))

    def apply_bodies(
        bodies, version, normals=None, spacing=None, final=True, labels=None
    ) -> None:
        _clear_feature_pick()
        feature_bodies.clear()
        last_bodies.clear()
        last_bodies.update(bodies)
        # Resolve per-body `color:` render hints from the live buffer. Multi-body
        # actor names match YAML body names; a single-body program is meshed
        # under the actor name "body", so fall back to the sole color there.
        try:
            config = yaml.safe_load(yaml_panel.yaml_text()) or {}
            body_colors = output_colors_from_config(config)
        except yaml.YAMLError:
            body_colors = {}
        # Live edits surface partial/invalid color strings (e.g. "lightbl" while
        # typing "lightblue"); pyvista raises on those. Drop anything it can't
        # parse so the body just stays grey until the name is complete.
        body_colors = {n: c for n, c in body_colors.items() if _valid_color(c)}
        single_color = (
            next(iter(body_colors.values()))
            if len(body_colors) == 1 and len(bodies) == 1
            else None
        )
        current = set()
        point_clouds.clear()
        for name, (verts, faces) in bodies.items():
            color = body_colors.get(name, single_color or _MESH_COLOR)
            if normals is not None:
                # Points mode: same actor name/color as the mesh would get, so
                # visibility / pose / opacity code keeps working on the cloud.
                if len(verts) == 0:
                    continue
                point_clouds[name] = (
                    np.asarray(verts, dtype=float),
                    normals.get(name),
                    color,
                )
                _draw_points(name)
                _remove_body_outline(plotter, name)
                remove_feature_actors(plotter, name)
                current.add(name)
                continue
            if len(verts) == 0 or len(faces) == 0:
                continue
            if labels is not None and name in labels:
                # Feature mesh: faces colored by label, edges and corners drawn, no outlines.
                body = FeatureBody(
                    name, verts, faces, labels[name], pv.Color(color).int_rgb
                )
                add_feature_actors(
                    plotter,
                    body,
                    face_colors_act.isChecked(),
                    reset_camera=not first_fit["done"],
                    smooth_shading=True,
                    opacity=1.0 if _constraint_paint_on() else _base_mesh_opacity(),
                    **_MESH_STYLE,
                )
                feature_bodies[name] = body
                show_feature_lines(plotter, name, _view_opts["outlines"])
                _show_mesh_lines(name)
                _remove_body_outline(plotter, name)
                current.add(name)
                continue
            remove_feature_actors(plotter, name)
            mesh = pv.PolyData(np.asarray(verts, dtype=float), _faces_to_pyvista(faces))
            plotter.add_mesh(
                mesh,
                name=name,
                reset_camera=not first_fit["done"],
                color=color,
                smooth_shading=True,
                show_edges=False,
                opacity=_base_mesh_opacity(),
                **_MESH_STYLE,
            )
            _color_mesh_by_normals(name)
            _show_mesh_lines(name)
            if not final:
                _remove_body_outline(plotter, name)  # outlines on the sharp pass only
            else:
                _add_body_silhouette(plotter, name, mesh)
                _fade_silhouette(name, _base_mesh_opacity())
                for sil in _body_outline_actors(plotter, name):
                    sil.SetVisibility(_view_opts["outlines"])
            current.add(name)
        for stale in registered - current:
            plotter.remove_actor(stale, reset_camera=False)
            _remove_body_outline(plotter, stale)
            remove_feature_actors(plotter, stale)
        registered.clear()
        registered.update(current)
        if body_looks:
            _apply_mesh_opacity()  # new actors keep the user's see-through / hidden bodies
        if current and not first_fit["done"]:
            first_fit["done"] = True
        if final:
            _refresh_lighting()  # SSAO radius follows the new scene size
        _update_status_info(bodies, points=normals is not None, final=final)
        # Drop a standing aero overlay only on a genuine geometry/param change (a
        # new mesh version), not on the progressive coarse->fine refinement of the
        # design it was solved against (same version) — that just remeshes the
        # body under the overlay and shouldn't wipe the results.
        if aero_state["actors"] and version != aero_state["mesh_version"]:
            _clear_aero(render=False)
        _refresh_aero_body_combo()
        _refresh_measure_combos()
        _measure_refresh_live()  # keep the live metric in step with the new mesh
        for callback in on_bodies:
            callback(last_bodies)

    def drain() -> None:
        latest = worker.latest_version
        slice_dirty = False
        while True:
            try:
                msg = worker.results.get_nowait()
            except queue.Empty:
                break
            if msg.version != latest:
                continue  # superseded by a newer edit
            if msg.error is not None:
                with state.lock:
                    state.status.error = msg.error
                    state.status.building = False
                _set_status_error(msg.error)
                continue
            n_vertices = sum(len(v) for v, _ in msg.bodies.values())
            n_faces = sum(len(f) for _, f in msg.bodies.values())
            is_final = msg.pass_name == "final"
            apply_bodies(
                msg.bodies,
                msg.version,
                msg.normals,
                msg.spacing,
                final=is_final,
                labels=msg.labels,
            )
            _set_status_error(None)
            if msg.warnings:
                more = len(msg.warnings) - 1
                text = msg.warnings[0] + (f" (+{more} more)" if more else "")
                _set_status_warn(text, timeout_ms=6000)
            with state.lock:
                state.status.error = None
                state.status.last_pass = msg.pass_name
                state.status.last_build_ms = msg.build_ms
                state.status.n_vertices = n_vertices
                state.status.n_faces = n_faces
                if is_final:
                    state.status.building = False
            # Export only the finished sharp mesh: enable on the final pass when
            # it has geometry, keep greyed during the preview so a click before
            # the final mesh lands can't write a preview-quality (or empty) file.
            _has_mesh = n_faces > 0
            export_stl_btn.setEnabled(is_final and _has_mesh)
            export_obj_btn.setEnabled(is_final and _has_mesh)
            # Refresh on every applied pass (not just the final one) so the slice
            # tracks the preview instead of lagging until the final mesh.
            slice_dirty = True
        # Aero solve results — separate latest-wins queue. Apply only the most
        # recent in-flight version; any earlier (now-stale) result is dropped.
        latest_aero = aero_worker.latest_version
        while True:
            try:
                aero_msg = aero_worker.results.get_nowait()
            except queue.Empty:
                break
            if aero_msg.version != latest_aero:
                continue
            aero_solve_btn.setText("Solve")
            if aero_msg.error is not None:
                with state.lock:
                    state.status.error = aero_msg.error
                _set_status_error(aero_msg.error)
                continue
            _set_status_error(None)
            _clear_aero(render=False)  # drop any previous overlay before adding
            # In stability mode the result is a StabilityResult; its ``base``
            # field is the unperturbed solve as a drawable, so the ΔCp / span-
            # loading overlay and clim still work, with the derivatives appended
            # to the text box by _show_aero_overlay (it keys off msg.stability).
            drawable = aero_msg.result.base if aero_msg.stability else aero_msg.result
            new_actors = _add_and_capture(
                lambda drawable=drawable: drawable.add_to_plotter(plotter)
            )
            aero_state["actors"] = new_actors
            aero_state["version"] = aero_msg.version
            # Bind the overlay to the design it was solved against (the current
            # mesh version). Later passes of that same submit share the version
            # and keep the overlay; the next geometry/param change bumps it.
            aero_state["mesh_version"] = worker.latest_version
            _apply_mesh_opacity()
            _theme_scalar_bars(_os_is_dark())  # color the fresh ΔCp colorbar
            if new_actors:
                _show_aero_overlay(aero_msg)  # results box + clim fields
            aero_clear_btn.setEnabled(bool(new_actors))
        # Measurement results — separate latest-wins queue, drawn top-right.
        latest_measure = measure_worker.latest_version
        while True:
            try:
                measure_msg = measure_worker.results.get_nowait()
            except queue.Empty:
                break
            if measure_msg.version != latest_measure:
                continue
            measure_btn.setText("Compute")
            if measure_msg.error is not None:
                _set_measure_text(["Measure error", measure_msg.error])
            else:
                _set_measure_text(
                    list(measure_msg.lines) + [f"{measure_msg.build_ms:.0f} ms"]
                )
        # Bake results — the Import tab's mesh→SDF worker. Progress ticks drive
        # the bar + ETA; the terminal result re-enables the controls and shows a
        # summary box (success) or a modal error. Version 0 = cancelled/idle.
        latest_bake = bake_worker.latest_version
        while True:
            try:
                bake_msg = bake_worker.results.get_nowait()
            except queue.Empty:
                break
            if bake_msg.version == 0 or bake_msg.version != latest_bake:
                continue  # superseded or cancelled
            if isinstance(bake_msg, BakeProgress):
                t0 = cast(float, bake_ui.get("t0"))
                if bake_msg.frac < _BAKE_SAMPLING_FRAC:
                    # Still loading (tessellation + solid guard): no real fraction
                    # to show, so keep the busy bar and report elapsed time.
                    bake_ui["loading"] = True
                    if bake_progress.maximum() != 0:
                        bake_progress.setRange(0, 0)
                    bake_progress.setFormat(f"{bake_msg.label}…")
                    if t0 is not None:
                        bake_eta.setText(f"{time.perf_counter() - t0:.0f}s elapsed")
                    continue
                # Sampling: switch to a determinate bar and an ETA computed over
                # the sampling window (so tessellation time doesn't skew it).
                if bake_ui.get("loading", False):
                    bake_ui["loading"] = False
                    bake_ui["samp_t0"] = time.perf_counter()
                    bake_ui["samp_f0"] = bake_msg.frac
                    bake_progress.setRange(0, 100)
                bake_progress.setValue(round(bake_msg.frac * 100))
                bake_progress.setFormat(f"{bake_msg.label}… %p%")
                samp_t0 = cast(float, bake_ui.get("samp_t0"))
                samp_f0 = cast(float, bake_ui.get("samp_f0", 0.0))
                if samp_t0 is not None and bake_msg.frac > samp_f0 + 1e-3:
                    elapsed = time.perf_counter() - samp_t0
                    remaining = (
                        elapsed / (bake_msg.frac - samp_f0) * (1.0 - bake_msg.frac)
                    )
                    bake_eta.setText(f"{remaining:.0f}s left")
                continue
            # Terminal BakeResultMsg.
            import_btn.setEnabled(True)
            cancel_btn.setEnabled(False)
            bake_ui["version"] = 0
            bake_ui["loading"] = False
            bake_progress.setRange(0, 100)  # leave busy mode if still in it
            if bake_msg.ok:
                # Clear the bar back to idle once done (the summary box carries
                # the timing); leaving it pinned at 100% reads as still-running.
                bake_progress.setValue(0)
                bake_progress.setFormat("idle")
                bake_eta.setText("")
                _show_bake_done(bake_msg)
            else:
                bake_progress.setValue(0)
                bake_progress.setFormat("failed")
                bake_eta.setText("")
                QtWidgets.QMessageBox.critical(
                    plotter.app_window, "Import failed", bake_msg.error
                )
        # During the tessellation/guard phase the baker streams no ticks (one
        # blocking gmsh call), so drive the elapsed counter from the timer itself;
        # otherwise the busy bar's "Ns elapsed" would freeze until sampling starts.
        if bake_ui.get("version", 0) and bake_ui.get("loading", False):
            t0 = bake_ui.get("t0")
            if t0 is not None:
                bake_eta.setText(f"{time.perf_counter() - t0:.0f}s elapsed")
        with state.lock:
            changed = state.disk_changed
            state.disk_changed = False
        if changed and not yaml_panel.is_dirty():
            _reload_from_disk()  # protect unsaved edits; reload only when clean
        _refresh_status_info()  # "meshing at N…" from submit until the final pass
        if slice_dirty:
            _refresh_slice()
            # The section slice (and its plane widget) were just rebuilt — re-bind
            # the recompute observer and refresh the props against the new mesh.
            if measure_state["slice"]:
                _section_attach()
                _section_compute()
            # A fresh actor resets its pose; restore the current scrub position
            # and re-apply the faded, fixed sequence steps.
            if path_state["path"] is not None and path_state["moving"]:
                _set_actor_pose(
                    path_state["moving"],
                    pose_matrix(path_state["path"], path_state["t"]),
                )
                _apply_sequence_others()
                # The end ghosts were built from the previous (coarse) mesh;
                # rebuild from the refreshed geometry so they track the fine pass.
                _add_ghost("path_start", 0.0, _MESH_COLOR, 0.3)
                _add_ghost("path_end", 1.0, _MESH_COLOR, 0.3)

    timer = QtCore.QTimer()
    timer.timeout.connect(drain)
    timer.start(_DRAIN_INTERVAL_MS)

    def on_file_change() -> None:
        # Watcher thread: only flag it. The main thread (drain) decides whether
        # to reconcile (clean buffer) or protect unsaved edits (dirty buffer).
        with state.lock:
            state.disk_changed = True

    def _load_bounds(path):
        try:
            base = load_program(path, {})
            return tuple(base.xyz_min), tuple(base.xyz_max)
        except Exception:
            return None, None

    def _add_and_capture(add_fn) -> list:
        """Run a render helper that adds (auto-named) actors and return them.

        The ``_add_*_to_plotter`` helpers don't return their actors, so capture
        them by diffing the plotter's actor table around the call. The captured
        actors are kept so the View toggles can flip their visibility.

        ``plotter.actors`` is a property that returns a fresh ``dict`` snapshot
        per call, so we must re-read it after ``add_fn`` — caching one snapshot
        before would always diff against itself and return ``[]``.
        """
        before = set(getattr(plotter, "actors", {}).keys())
        try:
            add_fn()
        except Exception:
            return []
        after = getattr(plotter, "actors", {})
        return [after[name] for name in set(after.keys()) - before]

    def _clear_decorations() -> None:
        handles = active["handles"]
        for actor in (
            list(handles.get("bounds", []))
            + list(handles.get("origin", []))
            + list(handles.get("curves", []))
            + list(handles.get("workplanes", []))
            + list(handles.get("ports", []))
            + list(handles.get("port_labels", []))
            + list(handles.get("cables", []))
        ):
            try:
                plotter.remove_actor(actor, reset_camera=False)
            except Exception:
                pass
        active["handles"] = {
            "origin": [],
            "bounds": [],
            "axes": None,
            "curves": [],
            "workplanes": [],
            "ports": [],
            "port_labels": [],
            "cables": [],
        }

    def _build_decorations(prog=None) -> None:
        if active["xyz_min"] is None:
            return
        active["handles"] = decorate_scene(
            plotter,
            active["xyz_min"],
            active["xyz_max"],
            origin=True,
            show_bounds=True,
            axes=False,
        )
        active["handles"].setdefault("curves", [])
        active["handles"].setdefault("workplanes", [])
        active["handles"].setdefault("ports", [])
        active["handles"].setdefault("port_labels", [])
        active["handles"].setdefault("cables", [])
        # Config-derived overlays (YAML curves: / workplanes:): capture their
        # actors for visibility toggling. Callers may pass an already-built
        # program (e.g. the live edit buffer); otherwise load from disk.
        if prog is None and state.yaml_path is not None:
            try:
                prog = load_program(state.yaml_path, dict(state.params))
            except Exception:
                prog = None
        if prog is not None:
            bounds = (
                active["xyz_min"][0],
                active["xyz_max"][0],
                active["xyz_min"][1],
                active["xyz_max"][1],
                active["xyz_min"][2],
                active["xyz_max"][2],
            )
            try:
                curves_data = prog._prepare_curves_data()
            except Exception:
                curves_data = []
            if curves_data:
                active["handles"]["curves"] = _add_and_capture(
                    lambda: _add_curves_to_plotter(plotter, curves_data)
                )
            try:
                workplanes_data = prog._prepare_workplanes_data()
            except Exception:
                workplanes_data = []
            if workplanes_data:
                active["handles"]["workplanes"] = _add_and_capture(
                    lambda: _add_workplanes_to_plotter(plotter, workplanes_data, bounds)
                )
            # Routing overlays: ports (arrows + labels) and cable centerlines.
            # Independent try/excepts -- a cable-collection failure (e.g. a
            # $param formula in a `via` knot) must not clobber ports that
            # were collected successfully, and vice versa.
            try:
                ports = collect_ports(prog)
            except Exception:
                ports = []
            try:
                cables = collect_cables(prog)
            except Exception:
                cables = []
            if ports:
                ports_data = ports_render_data(ports)
                active["handles"]["ports"] = _add_ports_to_plotter(
                    plotter, ports_data, bounds
                )
                active["handles"]["port_labels"] = _add_port_labels_to_plotter(
                    plotter, ports_data
                )
            if cables:
                cables_data = cables_render_data(cables)
                active["handles"]["cables"] = _add_cables_to_plotter(
                    plotter, cables_data, bounds
                )
        _theme_bounds(_os_is_dark())  # recolor the fresh box for the theme
        # decorate_scene shows everything; honor the current toggle states.
        _set_visible(active["handles"].get("bounds", []), bounds_act.isChecked())
        _set_visible(active["handles"].get("origin", []), origin_act.isChecked())
        _set_visible(active["handles"].get("curves", []), curves_act.isChecked())
        _set_visible(
            active["handles"].get("workplanes", []), workplanes_act.isChecked()
        )
        _apply_routing_overlays()  # ports/cables: Routing tab only, per toggles

    watcher: YamlWatcher | None = None

    def _use_yaml_resolution(path: Path) -> None:
        """Set the resolution of every display mode to `bounds.resolution` of the opened YAML, if it has one."""
        try:
            value = (yaml.safe_load(path.read_text()) or {})["bounds"]["resolution"]
            resolution = _snap_pow2(int(value))
        except (OSError, yaml.YAMLError, KeyError, TypeError, ValueError):
            return  # no usable value in the file: keep the current resolutions
        for mode in state.resolutions:
            state.resolutions[mode] = resolution
        res_combo.blockSignals(True)  # the open itself meshes once, no extra remesh
        res_combo.setCurrentText(str(resolution))
        res_combo.blockSignals(False)

    def switch_to(new_path) -> None:
        """Point the viewer at a different YAML.

        Repoints the watcher, reloads the params + bounds, resets any active
        slice, drops the previous body, and refits the camera. Shared by the
        file-tree clicks and the CLI launch argument.
        """
        nonlocal watcher
        new_path = Path(new_path).resolve()
        if new_path == state.yaml_path:
            return
        if yaml_panel.is_dirty() and not _confirm_discard():
            return  # keep the current file + unsaved edits

        body_looks.clear()
        with state.lock:
            state.yaml_path = new_path
            state.status.error = None
            state.status.last_pass = ""
            state.status.n_vertices = 0
            state.status.n_faces = 0
        _load_params(state)
        _use_yaml_resolution(new_path)
        # A loaded design tensor is only valid for the previous YAML; drop it so
        # the new file opens editable with its own params (its trailing re-mesh
        # is superseded by this switch's _submit below).
        _params_unload()
        _refresh_yaml()
        yaml_panel.set_editable(True)
        _sync_dirty_ui()

        if watcher is None:
            watcher = YamlWatcher(new_path, on_file_change)
            watcher.start()
        else:
            watcher.repoint(new_path)

        # Reset any active slice; bounds (and so the slice extent) differ per file.
        if slice_combo.currentIndex() != 0:
            slice_combo.setCurrentIndex(0)  # fires _set_slice(None, None)
        else:
            _clear_slice()
            slice_state["kind"] = slice_state["plane"] = None

        # Drop any measurement from the previous file: a switched-to YAML starts
        # with no readout, just like a fresh launch.
        _clear_measure(render=False)

        # Reset path mode and repopulate the path picker for the new file.
        _clear_path()
        _refresh_path_combo()

        # Drop the previous file's body actors so nothing lingers while the new
        # build runs (or if it fails).
        _clear_feature_pick()
        for body in list(registered):
            try:
                plotter.remove_actor(body, reset_camera=False)
                _remove_body_outline(plotter, body)
                remove_feature_actors(plotter, body)
            except Exception:
                pass
        registered.clear()
        point_clouds.clear()
        feature_bodies.clear()

        # Rebuild bounds-dependent decorations and refit the camera.
        _clear_decorations()
        active["xyz_min"], active["xyz_max"] = _load_bounds(new_path)
        _build_decorations()
        first_fit["done"] = False

        _submit(state, worker)

    drop_filter = yaml_drop_filter(
        switch_to
    )  # a dropped YAML opens; nothing reaches pyvistaqt's pyvista.read
    plotter.interactor.installEventFilter(drop_filter)

    if launch_path is not None:
        switch_to(launch_path)

    plotter.app_window.show()  # first paint: fully built and themed
    if os.environ.get("QT_QPA_PLATFORM") != "offscreen":
        QtCore.QTimer.singleShot(0, lambda: warn_if_no_cuda(plotter.app_window))
    try:
        exec_fn = getattr(app, "exec", None) or app.exec_
        exec_fn()
    finally:
        timer.stop()
        if watcher is not None:
            watcher.stop()
        worker.stop()
        aero_worker.stop()
        measure_worker.stop()
        bake_worker.stop()
