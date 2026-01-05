"""Feature mesh display in the GUI: triangles colored by face, sharp edges as lines, corners as points, and the
text of a picked face, edge or corner with the YAML lines of its node.

The actors of body `name` are `name` (the faces, cell scalars "face" through one categorical lookup table),
`name::edges` (cell scalars "curve") and `name::corners`. `name::pick` is the highlight of a picked edge or corner;
a picked face is highlighted by its lookup table entry. The state behind them is one FeatureBody per body.
"""

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from torchcad.gui.mesher import FeatureLabels

EDGE_SUFFIX, CORNER_SUFFIX, PICK_SUFFIX = "::edges", "::corners", "::pick"
SUFFIXES = (EDGE_SUFFIX, CORNER_SUFFIX, PICK_SUFFIX)
EDGE_RGB = (0, 0, 0)  # sharp edges, tangent seams and corners, unlit so they stay black
PICK_RGB = (222, 140, 60)  # calm orange
# The meshedge prototype's palette, a bit less saturated and lighter; cycled for more faces.
PALETTE = [
    "#CAC7B8",
    "#D7CBC1",
    "#A9B4B7",
    "#D5DEE6",
    "#B8C2B2",
    "#C4AA9C",
    "#C1BBC9",
    "#ADAC94",
]
# Logical pixels; VTK draws in device pixels, so these are scaled by line_scale.
EDGE_WIDTH, PICK_WIDTH, CORNER_SIZE, PICK_SIZE = 2.0, 4.0, 2.0, 7.0
# vtkCellPicker tolerances (fractions of the window diagonal): a click a few pixels off a corner or edge still hits.
CORNER_PICK_TOLERANCE, EDGE_PICK_TOLERANCE = 0.008, 0.005
# A corner or edge hit counts when it is at most this fraction of the scene size behind the nearest face hit:
# an edge lies on its faces, so its pick depth is about that of the face.
FRONT_SLACK = 0.01


@dataclass
class FeatureBody:
    """A feature-meshed body on screen: its mesh, labels and what its actors show.

    Attributes:
        name: Actor name of the faces (the edge, corner and pick actors add a suffix).
        verts: (V, 3) vertices.
        faces: (T, 3) triangles, in the order of labels.tri_face.
        labels: The labels.
        solid: The body's RGB, shown while the faces are not colored one by one.
        picked: The highlighted (kind, index), kind "face", "curve" or "corner"; None for none.
        side_normals: Per segment the normals of its two triangles (S, 2, 3), see side_normals.
        edges: The segments draw_edges drew (cell data curve, n0, n1, mid), None for none.
        facing: The segments of edges that cull_edges shows, None before the first cull.
    """

    name: str
    verts: np.ndarray
    faces: np.ndarray
    labels: FeatureLabels
    solid: tuple[int, int, int]
    picked: tuple[str, int] | None = None
    side_normals: np.ndarray = field(init=False)
    edges: Any = None
    facing: np.ndarray | None = None

    def __post_init__(self) -> None:
        self.verts = np.asarray(self.verts, dtype=float)
        self.faces = np.asarray(self.faces, dtype=np.int64)
        self.side_normals = side_normals(self.verts, self.faces, self.labels.seg)


def n_faces(labels: FeatureLabels) -> int:
    """The number of faces, at least 1 (a lookup table needs one entry)."""
    return max(len(labels.face_names), 1)


def face_colors(n: int) -> np.ndarray:
    """n muted face colors, PALETTE cycled.

    Args:
        n: Number of faces.

    Returns:
        (n, 3) uint8 RGB.
    """
    palette = [[int(c[i : i + 2], 16) for i in (1, 3, 5)] for c in PALETTE]
    rgb = [palette[i % len(palette)] for i in range(n)]
    return np.array(rgb, dtype=np.uint8).reshape(-1, 3)


def line_scale(plotter) -> float:
    """Device pixels per logical pixel for line widths and point sizes.

    The screen's pixel ratio (2 on Retina, 1 without Qt), times sqrt(5) when the SSAA pass is on: it renders at
    sqrt(5) times the resolution and scales down, which thins lines by that much.
    """
    widget = getattr(plotter, "interactor", None)
    ratio = getattr(widget, "devicePixelRatioF", None)
    scale = float(ratio()) if callable(ratio) else 1.0
    passes = getattr(plotter.renderer, "_render_passes", None)
    if getattr(passes, "_ssaa_pass", None) is not None:
        scale *= 5**0.5
    return scale


def paint_faces(plotter, body: FeatureBody, per_face: bool) -> None:
    """Set the face colors of a body: the muted palette or its solid color, a picked face in PICK_RGB.

    Args:
        plotter: The pyvista plotter.
        body: The body.
        per_face: Color each face on its own (else body.solid).
    """
    actor = plotter.actors.get(body.name)
    if actor is None:
        return
    count = n_faces(body.labels)
    if per_face:
        colors = face_colors(count)
    else:
        colors = np.tile(np.asarray(body.solid, dtype=np.uint8), (count, 1))
    if body.picked is not None and body.picked[0] == "face":
        colors[body.picked[1]] = PICK_RGB
    actor.mapper.lookup_table.values = np.c_[
        colors, np.full(count, 255, dtype=np.uint8)
    ]


def face_lut(n: int):
    """A categorical lookup table: face f maps to face_colors(n)[f] (scalar range -0.5 .. n - 0.5)."""
    import pyvista as pv

    lut = pv.LookupTable()
    lut.values = np.c_[face_colors(n), np.full(n, 255, dtype=np.uint8)]
    lut.scalar_range = (-0.5, n - 0.5)
    return lut


def shading_groups(labels: FeatureLabels) -> np.ndarray:
    """Per face its shading group: faces joined by a tangent seam share one, a sharp curve splits them.

    Args:
        labels: The body's labels.

    Returns:
        (F,) group id per face.
    """
    group = np.arange(n_faces(labels))

    def root(f: int) -> int:
        while group[f] != f:
            f = group[f]
        return f

    for (a, b), smooth in zip(labels.curve_faces, labels.curve_smooth):
        if smooth and a >= 0 and b >= 0:
            group[root(int(a))] = root(int(b))
    return np.array([root(f) for f in range(len(group))])


def split_shading_mesh(verts, faces, labels: FeatureLabels):
    """The face mesh with its vertices split along sharp curves, for crisp edges and smooth faces.

    A vertex off the sharp curves gets the SDF gradient (labels.normals), a vertex on one gets the normal averaged
    over its triangles on each side. Triangles keep their order (picking).

    Args:
        verts: (V, 3) vertices.
        faces: (T, 3) triangles, in the order of labels.tri_face.
        labels: The body's labels.

    Returns:
        pyvista PolyData with cell data "face" and point normals "Normals".
    """
    import pyvista as pv

    verts = np.asarray(verts, dtype=float)
    tri = np.asarray(faces, dtype=np.int64)
    group = shading_groups(labels)[np.asarray(labels.tri_face)]
    pairs = np.stack(
        [tri.ravel(), np.repeat(group, 3)], 1
    )  # (vertex, group) per corner
    unique, new_index = np.unique(pairs, axis=0, return_inverse=True)
    new_tri = new_index.reshape(-1, 3)
    points = verts[unique[:, 0]]
    a, b, c = (points[new_tri[:, k]] for k in range(3))
    area_normal = np.cross(b - a, c - a)  # length = 2 * area: area weighted
    normals = np.zeros_like(points)
    for k in range(3):
        np.add.at(normals, new_tri[:, k], area_normal)
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-30)
    on_sharp = np.zeros(len(verts), dtype=bool)
    sharp_seg = ~np.asarray(labels.curve_smooth, dtype=bool)[labels.seg_curve]
    on_sharp[np.asarray(labels.seg)[sharp_seg].ravel()] = True
    field = np.asarray(labels.normals)[unique[:, 0]]
    field *= np.sign((field * normals).sum(1, keepdims=True) + 1e-30)  # the mesh's side
    use_field = ~on_sharp[unique[:, 0]]
    normals[use_field] = field[use_field]
    mesh = pv.PolyData(points, np.c_[np.full(len(new_tri), 3), new_tri].ravel())
    mesh.cell_data["face"] = labels.tri_face
    mesh.point_data["Normals"] = normals
    mesh.point_data.active_normals_name = "Normals"
    return mesh


def add_feature_actors(
    plotter, body: FeatureBody, per_face: bool, **mesh_style
) -> None:
    """Add the face, edge and corner actors of one body (replacing any of the same name).

    Args:
        plotter: The pyvista plotter.
        body: The body.
        per_face: Color each face on its own (else body.solid).
        **mesh_style: Extra add_mesh arguments for the faces (opacity, lighting, ...).
    """
    name, count = body.name, n_faces(body.labels)
    mesh_style = {**mesh_style, "smooth_shading": False}  # our own split normals
    face_actor = plotter.add_mesh(
        split_shading_mesh(body.verts, body.faces, body.labels),
        name=name,
        scalars="face",
        cmap=face_lut(count),
        clim=(-0.5, count - 0.5),
        show_scalar_bar=False,
        **mesh_style,
    )
    face_actor.prop.interpolation = "phong"  # use the point normals
    paint_faces(plotter, body, per_face)
    # faces 2 depth units back, lines 4 toward the camera (VTK's default line offset), so the edges on the faces
    # are never buried; no slope factor, which lets hidden edges through at grazing angles
    face_actor.mapper.SetResolveCoincidentTopologyToPolygonOffset()  # a VTK-wide switch
    face_actor.mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(0.0, 2.0)
    draw_edges(plotter, body)
    if len(body.labels.corners):
        plotter.add_points(
            body.verts[body.labels.corners],
            name=name + CORNER_SUFFIX,
            color=EDGE_RGB,
            point_size=CORNER_SIZE * line_scale(plotter),
            render_points_as_spheres=True,
            lighting=False,
            reset_camera=False,
        )
    else:
        plotter.remove_actor(name + CORNER_SUFFIX, reset_camera=False)
    plotter.remove_actor(name + PICK_SUFFIX, reset_camera=False)


def side_normals(verts, faces, seg) -> np.ndarray:
    """The normals of the two triangles on each side of each segment (an open boundary: the one and its negative).

    Args:
        verts: (V, 3) vertices.
        faces: (T, 3) triangles.
        seg: (S, 2) segments, edges of the triangles.

    Returns:
        (S, 2, 3) unnormalized normals.
    """
    verts = np.asarray(verts, dtype=float)
    tri = np.asarray(faces, dtype=np.int64)
    seg = np.asarray(seg, dtype=np.int64).reshape(-1, 2)
    normal = np.cross(
        verts[tri[:, 1]] - verts[tri[:, 0]], verts[tri[:, 2]] - verts[tri[:, 0]]
    )
    n = len(verts)
    edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    keys = edges.min(1) * n + edges.max(1)
    owner = np.tile(np.arange(len(tri)), 3)
    order = np.argsort(keys, kind="stable")
    keys, owner = keys[order], owner[order]
    seg_keys = seg.min(1) * n + seg.max(1)
    first = np.searchsorted(keys, seg_keys).clip(max=len(keys) - 1)
    second = (first + 1).clip(max=len(keys) - 1)
    has_second = keys[second] == seg_keys
    out = np.empty((len(seg), 2, 3))
    out[:, 0] = normal[owner[first]]
    out[:, 1] = np.where(has_second[:, None], normal[owner[second]], -out[:, 0])
    return out


def draw_edges(plotter, body: FeatureBody) -> None:
    """(Re)draw the black edge lines of one body, leaving out a picked edge.

    Keeps the actor's visibility (the Outlines toggle). body.edges keeps every drawn segment with its side normals
    for cull_edges, which shows only the segments with a face toward the camera.

    Args:
        plotter: The pyvista plotter.
        body: The body.
    """
    import pyvista as pv

    name, labels = body.name + EDGE_SUFFIX, body.labels
    old = plotter.actors.get(name)
    visible = True if old is None else bool(old.GetVisibility())
    hidden = picked_curves(body)
    keep = ~np.isin(labels.seg_curve, hidden)
    seg = np.asarray(labels.seg, dtype=np.int64)[keep]
    body.facing = None
    if not len(seg):
        body.edges = None
        plotter.remove_actor(name, reset_camera=False)
        return
    edges = pv.PolyData(body.verts, lines=np.c_[np.full(len(seg), 2), seg].ravel())
    edges.cell_data["curve"] = np.asarray(labels.seg_curve)[keep]
    edges.cell_data["n0"] = body.side_normals[keep, 0]
    edges.cell_data["n1"] = body.side_normals[keep, 1]
    edges.cell_data["mid"] = body.verts[seg].mean(1)
    body.edges = edges
    actor = plotter.add_mesh(
        edges.copy(),
        name=name,
        color=EDGE_RGB,
        line_width=EDGE_WIDTH * line_scale(plotter),
        lighting=False,
        reset_camera=False,
    )
    actor.SetVisibility(visible)
    cull_edges(plotter, [body])


def cull_edges(plotter, bodies) -> None:
    """Show only the edge segments with at least one of their two faces toward the camera.

    A constant depth offset lets the near end of a hidden edge poke through next to a visible one; this does not.
    Cheap (NumPy over the segments); the GUI calls it before every render.

    Args:
        plotter: The pyvista plotter.
        bodies: The FeatureBodies.
    """
    camera = plotter.renderer.GetActiveCamera()
    for body in bodies:
        actor = plotter.actors.get(body.name + EDGE_SUFFIX)
        edges = body.edges
        if actor is None or edges is None:
            continue
        mid = np.asarray(edges.cell_data["mid"])
        if camera.GetParallelProjection():
            view = np.broadcast_to(
                -np.asarray(camera.GetDirectionOfProjection()), mid.shape
            )
        else:
            view = np.asarray(camera.GetPosition()) - mid
        facing = ((np.asarray(edges.cell_data["n0"]) * view).sum(1) > 0) | (
            (np.asarray(edges.cell_data["n1"]) * view).sum(1) > 0
        )
        if body.facing is not None and np.array_equal(body.facing, facing):
            continue  # same segments as last time
        body.facing = facing
        shown = actor.mapper.dataset
        lines = np.asarray(edges.lines).reshape(-1, 3)[facing]
        shown.lines = lines.ravel() if len(lines) else np.zeros(0, dtype=np.int64)
        for array in ("curve", "n0", "n1", "mid"):
            shown.cell_data[array] = np.asarray(edges.cell_data[array])[facing]


def edge_curves(labels: FeatureLabels, index: int) -> np.ndarray:
    """The curves of the whole edge through curve index: same two faces, chained through shared end nodes.

    Args:
        labels: The body's labels.
        index: A curve.

    Returns:
        Curve ids, index among them.
    """
    pair = np.sort(np.asarray(labels.curve_faces), axis=1)
    same = np.flatnonzero((pair == pair[index]).all(1))
    seg, seg_curve = np.asarray(labels.seg), np.asarray(labels.seg_curve)
    nodes = {int(c): set(seg[seg_curve == c].ravel().tolist()) for c in same}
    edge, reached = {int(index)}, set(nodes[int(index)])
    grown = True
    while grown:
        grown = False
        for c in same:
            if int(c) not in edge and nodes[int(c)] & reached:
                edge.add(int(c))
                reached |= nodes[int(c)]
                grown = True
    return np.array(sorted(edge), dtype=np.int64)


def picked_curves(body: FeatureBody) -> np.ndarray:
    """The curves of the picked edge of a body (see edge_curves), empty when no edge is picked."""
    if body.picked is None or body.picked[0] != "curve":
        return np.zeros(0, dtype=np.int64)
    return edge_curves(body.labels, body.picked[1])


def show_feature_lines(plotter, name: str, on: bool) -> None:
    """Show or hide the sharp edges and corners of one body (hidden ones are not picked)."""
    for suffix in (EDGE_SUFFIX, CORNER_SUFFIX):
        actor = plotter.actors.get(name + suffix)
        if actor is not None:
            actor.SetVisibility(on)


def remove_feature_actors(plotter, name: str) -> None:
    """Remove the edge, corner and pick actors of one body (the face actor is the body's own)."""
    for suffix in SUFFIXES:
        plotter.remove_actor(name + suffix, reset_camera=False)


def highlight(
    plotter, body: FeatureBody, per_face: bool, picked: tuple[str, int] | None
) -> None:
    """Show one picked face, curve or corner of a body, or none.

    A face gets PICK_RGB in the lookup table, a curve its whole edge (edge_curves) as a thick line in place of the
    black one, a corner a big point.

    Args:
        plotter: The pyvista plotter.
        body: The body; body.picked becomes picked.
        per_face: Color each face on its own (else body.solid).
        picked: (kind, index) with kind "face", "curve" or "corner", or None.
    """
    import pyvista as pv

    body.picked = picked
    name = body.name + PICK_SUFFIX
    plotter.remove_actor(name, reset_camera=False)
    paint_faces(plotter, body, per_face)
    draw_edges(plotter, body)  # no black under the pick
    if picked is None or picked[0] == "face":
        return
    if picked[0] == "curve":
        seg = body.labels.seg[np.isin(body.labels.seg_curve, picked_curves(body))]
        lines = pv.PolyData(body.verts, lines=np.c_[np.full(len(seg), 2), seg].ravel())
        plotter.add_mesh(
            lines,
            name=name,
            color=PICK_RGB,
            line_width=PICK_WIDTH * line_scale(plotter),
            lighting=False,
            reset_camera=False,
        )
    else:
        corner = body.labels.corners[picked[1]]
        plotter.add_points(
            body.verts[corner : corner + 1],
            name=name,
            color=PICK_RGB,
            point_size=PICK_SIZE * line_scale(plotter),
            render_points_as_spheres=True,
            lighting=False,
            reset_camera=False,
        )


def describe(labels: FeatureLabels, kind: str, index: int) -> tuple[str, str]:
    """The popup text of a picked face, curve or corner, and the tap path whose node it shows in the YAML.

    Args:
        labels: The body's labels.
        kind: "face", "curve" or "corner".
        index: Face, curve or corner index.

    Returns:
        (html text, tap path).
    """
    names = labels.face_names

    def face_line(f: int) -> str:
        return f"{names[f]} <i>({labels.face_kinds[f]})</i>" if f >= 0 else "?"

    if kind == "face":
        text = f"<b>Face {index}</b><br>{face_line(index)}"
        parent = int(labels.face_parent[index])
        if parent >= 0:
            text += f"<br>sub-face of blend {names[parent]}"
        return text, names[index]
    if kind == "curve":
        a, b = (int(f) for f in labels.curve_faces[index])
        seam = "tangent seam" if labels.curve_smooth[index] else "sharp edge"
        text = f"<b>Edge {index}</b> ({seam})<br>{face_line(a)}<br>{face_line(b)}"
        return text, names[a] if a >= 0 else ""
    node = int(labels.corners[index])
    ends = labels.seg[(labels.seg == node).any(1)]
    curves = sorted({int(c) for c in labels.seg_curve[(labels.seg == node).any(1)]})
    faces = sorted({int(f) for k in curves for f in labels.curve_faces[k] if f >= 0})
    lines = "<br>".join(face_line(f) for f in faces)
    text = f"<b>Corner {index}</b> (node {node}, {len(ends)} edges)<br>{lines}"
    return text, names[faces[0]] if faces else ""


def yaml_node_lines(
    text: str, path: str, section: str = "shapes"
) -> tuple[int, int] | None:
    """The lines of the deepest shape on a tap path in a YAML buffer: its key line and the more indented lines below.

    A tap path is shape names joined by "/", maybe a face field at the end ("body/u/a/top"); a blend sub-face
    "blend|fa|fb" shows its blend.

    Args:
        text: The YAML buffer.
        path: The tap path (or an entry name of another section).
        section: The top-level key whose entries are searched, e.g. "constraints".

    Returns:
        (first, last) line numbers, 0-based and inclusive, or None when no shape of the path is in the buffer.
    """
    lines = text.splitlines()
    starts: dict[str, tuple[int, int]] = {}
    in_shapes, shape_indent = False, None
    for i, line in enumerate(lines):
        if line.strip() and not line[0].isspace():
            in_shapes = line.startswith(section + ":")
            continue
        match = re.match(r"(\s+)([\w.-]+)\s*:", line)
        if not (in_shapes and match):
            continue
        shape_indent = shape_indent or len(
            match.group(1)
        )  # the shape names: the first key's indent
        if len(match.group(1)) == shape_indent:
            starts.setdefault(match.group(2), (i, shape_indent))
    names = [n for n in path.split("|")[0].split("/") if n in starts]
    if not names:
        return None
    first, indent = starts[names[-1]]
    last = first
    for i in range(first + 1, len(lines)):
        stripped = lines[i].strip()
        if stripped and len(lines[i]) - len(lines[i].lstrip()) <= indent:
            break
        if stripped:
            last = i
    return first, last


def on_click(interactor, callback, active, button: str = "Left") -> None:
    """Call callback(x, y) on a click (press and release within 3 px) of one mouse button in a VTK interactor.

    The release observer is passive: the trackball style grabs the interactor focus on press (to rotate), and then
    a plain observer never sees the release. A press another observer aborts (the view cube) starts no click.

    Args:
        interactor: The vtkRenderWindowInteractor.
        callback: Called with the display position (device pixels, as the pickers take it).
        active: Called on release; the click is dropped when it returns False.
        button: "Left", "Right" or "Middle".
    """
    press: dict = {"at": None}

    def on_press(obj, _event) -> None:
        press["at"] = obj.GetEventPosition()

    def on_release(obj, _event) -> None:
        start, press["at"] = press["at"], None
        if start is None or not active():
            return
        x, y = obj.GetEventPosition()
        if abs(x - start[0]) + abs(y - start[1]) <= 3:  # a click, not a rotate drag
            callback(x, y)

    interactor.AddObserver(f"{button}ButtonPressEvent", on_press)
    tag = interactor.AddObserver(f"{button}ButtonReleaseEvent", on_release)
    interactor.GetCommand(tag).SetPassiveObserver(1)


def _pick(
    plotter, actor, x: float, y: float, tolerance: float
) -> tuple[int, float] | None:
    """The cell of a visible actor under display position (x, y) and its distance to the camera, or None.

    Args:
        plotter: The pyvista plotter.
        actor: The actor, or None.
        x, y: Display position (VTK event position).
        tolerance: vtkCellPicker tolerance.

    Returns:
        (cell id, depth), or None for a hidden or missing actor or a miss.
    """
    import vtk

    if actor is None or not actor.GetVisibility():
        return None
    picker = vtk.vtkCellPicker()
    picker.SetTolerance(tolerance)
    picker.PickFromListOn()
    picker.AddPickList(actor)
    if not picker.Pick(x, y, 0, plotter.renderer) or picker.GetCellId() < 0:
        return None
    camera = np.array(plotter.renderer.GetActiveCamera().GetPosition())
    depth = float(np.linalg.norm(np.array(picker.GetPickPosition()) - camera))
    return picker.GetCellId(), depth


def pick_feature(
    plotter, bodies: dict[str, FeatureBody], x: float, y: float
) -> tuple[str, str, int] | None:
    """The corner, edge or face under display pixel (x, y), in that order of preference.

    A corner or edge counts when it is within a few pixels of (x, y) and not behind the nearest face hit.

    Args:
        plotter: The pyvista plotter.
        bodies: Body name -> its FeatureBody.
        x, y: Display position (VTK event position).

    Returns:
        (body, kind, index) with kind "corner", "curve" or "face", or None off the bodies.
    """
    faces, curves, corners = [], [], []  # (depth, body, index) per hit
    for name, body in bodies.items():
        hit = _pick(plotter, plotter.actors.get(name), x, y, 0.0)
        if hit is not None:
            faces.append((hit[1], name, int(body.labels.tri_face[hit[0]])))
        edge_actor = plotter.actors.get(name + EDGE_SUFFIX)
        hit = _pick(plotter, edge_actor, x, y, EDGE_PICK_TOLERANCE)
        if hit is not None:
            curve = edge_actor.mapper.dataset.cell_data["curve"][hit[0]]
            curves.append((hit[1], name, int(curve)))
        corner_actor = plotter.actors.get(name + CORNER_SUFFIX)
        hit = _pick(plotter, corner_actor, x, y, CORNER_PICK_TOLERANCE)
        if hit is not None:
            corners.append((hit[1], name, hit[0]))
    front = min(faces)[0] + FRONT_SLACK * plotter.length if faces else np.inf
    for kind, hits in (("corner", corners), ("curve", curves), ("face", faces)):
        in_front = [hit for hit in hits if hit[0] <= front]
        if in_front:
            _, name, index = min(in_front)
            return name, kind, index
    return None
