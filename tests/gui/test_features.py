"""Tests for the GUI feature mesh: the mesher child's feature pass, popup text, YAML lines, actors and picking.

Headless: the child runs in-process, pyvista renders off screen.
"""

import queue

import numpy as np
import pytest

from torchcad.gui import features
from torchcad.gui.features import FeatureBody
from torchcad.gui.mesher import (
    MODE_FEATURE,
    FeatureLabels,
    MeshRequest,
    MeshResultMsg,
    _process_request_in_child,
    face_kinds,
)
from torchcad.program import CADProgram

BOX_YAML = """\
bounds:
  x: [-1, 1]
  y: [-1, 1]
  z: [-1, 1]
  resolution: 32
  batch_size: 1
shapes:
  block: {type: box, size: [1.0, 0.8, 0.6], center: [0, 0, 0]}
  cut:
    type: box
    size: [0.4, 0.4, 0.4]
    center: [0.5, 0, 0.3]
  body:
    type: difference
    shapes: [block, cut]
output: body
"""


@pytest.fixture(scope="module")
def box_msgs(tmp_path_factory) -> list[MeshResultMsg]:
    """The DMC preview and the feature mesh of BOX_YAML from the mesher child."""
    path = tmp_path_factory.mktemp("feature") / "box.yaml"
    path.write_text(BOX_YAML)
    request = MeshRequest(
        version=1,
        yaml_path=path,
        resolution=32,
        overrides={},
        mode=MODE_FEATURE,
        preview=True,
    )
    res_q: queue.Queue = queue.Queue()
    _process_request_in_child(request, res_q)
    msgs = []
    while not res_q.empty():
        msgs.append(res_q.get())
    return [m for m in msgs if isinstance(m, MeshResultMsg)]


@pytest.fixture(scope="module")
def box_result(box_msgs: list[MeshResultMsg]) -> MeshResultMsg:
    return box_msgs[-1]


def _body(result: MeshResultMsg, solid=(159, 182, 207)) -> FeatureBody:
    assert result.labels is not None and result.bodies is not None
    verts, faces = result.bodies["body"]
    return FeatureBody("body", verts, faces, result.labels["body"], solid)


def test_feature_preview_is_the_dmc_mesh(box_msgs: list[MeshResultMsg]) -> None:
    assert [m.pass_name for m in box_msgs] == ["preview", "final"]
    assert all(m.error is None for m in box_msgs)
    preview, final = box_msgs
    assert preview.labels is None and final.labels is not None
    assert preview.bodies is not None
    assert len(preview.bodies["body"][1]) > 0


def test_child_feature_pass_sends_labels(box_result: MeshResultMsg) -> None:
    assert box_result.labels is not None and box_result.bodies is not None
    verts, faces = box_result.bodies["body"]
    labels = box_result.labels["body"]
    assert isinstance(labels, FeatureLabels)
    assert len(labels.tri_face) == len(faces) and labels.tri_face.min() >= 0
    assert np.all(np.diff(labels.tri_face) >= 0)  # sorted by face
    assert len(labels.face_names) == len(labels.face_kinds) == len(labels.face_parent)
    assert set(labels.face_kinds) == {"flat"}
    assert (
        len(labels.corners) == 16
    )  # 8 of the block + 8 of the notch the cut makes in its edge
    assert np.unique(np.asarray(faces)).size == len(verts)  # no unused nodes


def test_kind_of_a_round_edge_is_fillet() -> None:
    config = {
        "bounds": {**{axis: [-1, 1] for axis in "xyz"}, "batch_size": 1},
        "shapes": {
            "block": {"type": "box", "size": [1, 1, 1], "center": [0, 0, 0]},
            "part": {
                "type": "fillet",
                "shape": "block",
                "edges": [["top", "right"]],
                "radius": 0.1,
            },
        },
        "output": "part",
    }
    config["bounds"]["resolution"] = 32
    names = ["block/top", "part[top,right]", "part[right,top]", "ball|a|b"]
    kinds = face_kinds(CADProgram(config, {}), None, names, "cpu")
    assert kinds[0] == "flat" and "fillet" in kinds[1:3]
    assert kinds[3] == "blend sub-face"


def test_describe_and_yaml_lines(box_result: MeshResultMsg) -> None:
    assert box_result.labels is not None
    labels = box_result.labels["body"]
    text, path = features.describe(labels, "face", 0)
    assert "Face 0" in text and path == labels.face_names[0]
    text, path = features.describe(labels, "curve", 0)
    a, b = labels.curve_faces[0]
    assert labels.face_names[a] in text and labels.face_names[b] in text
    text, _ = features.describe(labels, "corner", 0)
    assert "Corner 0" in text and "3 edges" in text
    # body/cut/top -> the cut's lines; body/block/top -> the one-line block
    assert features.yaml_node_lines(BOX_YAML, "body/cut/top") == (8, 11)
    assert features.yaml_node_lines(BOX_YAML, "body/block/top") == (7, 7)
    assert features.yaml_node_lines(BOX_YAML, "body|top|front") == (12, 14)
    assert features.yaml_node_lines(BOX_YAML, "body[top,front]") == (12, 14)
    assert features.yaml_node_lines(BOX_YAML, "nothing/here") is None


def test_face_colors_cycle_the_palette() -> None:
    colors = features.face_colors(20)
    assert colors.shape == (20, 3) and colors.dtype == np.uint8
    n = len(features.PALETTE)
    assert len({tuple(c) for c in colors[:n]}) == n
    assert (colors[n : 2 * n] == colors[:n]).all()


def _display(plotter, point) -> tuple[float, float]:
    renderer = plotter.renderer
    renderer.SetWorldPoint(*point, 1.0)
    renderer.WorldToDisplay()
    x, y, _ = renderer.GetDisplayPoint()
    return x, y


@pytest.fixture
def box_view(box_result: MeshResultMsg):
    """The box's actors in an off-screen plotter, seen from one side."""
    pv = pytest.importorskip("pyvista")
    plotter = pv.Plotter(off_screen=True, window_size=(400, 400))
    body = _body(box_result)
    features.add_feature_actors(plotter, body, True)
    plotter.view_vector((1.0, -1.3, 0.9))
    plotter.render()
    yield plotter, body
    plotter.close()


def _pick(plotter, body: FeatureBody, point) -> tuple[str, str, int] | None:
    return features.pick_feature(plotter, {"body": body}, *_display(plotter, point))


def test_actors_are_added(box_view) -> None:
    plotter, _body = box_view
    assert {"body", "body::edges", "body::corners"} <= set(plotter.actors)


def test_pick_face(box_view) -> None:
    """The centroid of a middle triangle of each of the largest faces picks that face, unless another is in front."""
    plotter, body = box_view
    tri_face = body.labels.tri_face
    sizes = np.bincount(tri_face, minlength=len(body.labels.face_names))
    found = []
    for f in np.argsort(-sizes)[:6]:
        tri = body.faces[tri_face == f][int(sizes[f]) // 2]
        found.append(
            _pick(plotter, body, body.verts[tri].mean(0)) == ("body", "face", f)
        )
    assert sum(found) >= 3
    assert features.pick_feature(plotter, {"body": body}, 2, 2) is None  # background


def test_pick_corner(box_view) -> None:
    """The corner closest to the camera."""
    plotter, body = box_view
    camera = np.array(plotter.camera.position)
    corners = body.verts[body.labels.corners]
    corner = int(np.argmin(np.linalg.norm(corners - camera, axis=1)))
    assert _pick(plotter, body, corners[corner]) == ("body", "corner", corner)


def test_pick_edge_and_hidden_edge(box_view) -> None:
    """The middle segments of the curves nearest the camera pick their curve; with the edges hidden, the face."""
    plotter, body = box_view
    seg, curve = body.labels.seg, body.labels.seg_curve
    middle = np.array(
        [
            run[len(run) // 2]
            for run in (np.flatnonzero(curve == c) for c in np.unique(curve))
        ]
    )
    camera = np.array(plotter.camera.position)
    mid = body.verts[seg[middle]].mean(1)
    near = middle[np.argsort(np.linalg.norm(mid - camera, axis=1))[:4]]
    hits = [
        _pick(plotter, body, body.verts[seg[s]].mean(0)) == ("body", "curve", curve[s])
        for s in near
    ]
    assert sum(hits) >= 3
    features.show_feature_lines(plotter, "body", False)
    hidden = _pick(plotter, body, body.verts[seg[near[0]]].mean(0))
    assert hidden is not None and hidden[1] == "face"


def test_highlight(box_view) -> None:
    plotter, body = box_view
    lut = plotter.actors["body"].mapper.lookup_table
    features.highlight(plotter, body, True, ("face", 1))
    assert tuple(lut.values[1][:3]) == features.PICK_RGB
    features.highlight(plotter, body, True, ("curve", 0))
    assert "body::pick" in plotter.actors
    features.highlight(plotter, body, True, None)
    assert "body::pick" not in plotter.actors
    assert tuple(lut.values[1][:3]) != features.PICK_RGB


def test_yaml_panel_select_lines() -> None:
    pytest.importorskip("qtpy")
    from qtpy import QtWidgets

    from torchcad.gui.yamlview import YamlPanel

    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    panel = YamlPanel()
    panel.set_yaml_text(BOX_YAML)
    first, last = features.yaml_node_lines(BOX_YAML, "body/cut/top") or (0, 0)
    panel.select_lines(first, last)
    selected = panel._text_view.textCursor().selectedText().replace(" ", "\n")
    assert selected == "\n".join(BOX_YAML.splitlines()[first : last + 1])
    assert not panel.is_dirty()


def test_click_reaches_callback_through_qt() -> None:
    """A synthesized Qt click on the pyvistaqt widget calls on_click's callback (the release used to be eaten)."""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["QT_API"] = "pyside6"
    pv = pytest.importorskip("pyvista")
    pytest.importorskip("pyvistaqt")
    from pyvistaqt import BackgroundPlotter
    from qtpy import QtCore, QtGui, QtWidgets

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    assert isinstance(app, QtWidgets.QApplication)
    plotter = BackgroundPlotter(show=False, app=app, menu_bar=False, toolbar=False)
    plotter.add_mesh(pv.Sphere())
    clicks: list = []
    features.on_click(
        plotter.iren.interactor, lambda x, y: clicks.append((x, y)), lambda: True
    )
    widget = plotter.interactor
    Event, Button = QtCore.QEvent.Type, QtCore.Qt.MouseButton

    def send(kind, x: float, held) -> None:
        pos = QtCore.QPointF(x, 60)
        event = QtGui.QMouseEvent(
            kind,
            pos,
            widget.mapToGlobal(pos),
            Button.LeftButton,
            held,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
        app.sendEvent(widget, event)

    send(Event.MouseButtonPress, 50, Button.LeftButton)
    send(Event.MouseButtonRelease, 50, Button.NoButton)
    assert len(clicks) == 1
    send(Event.MouseButtonPress, 50, Button.LeftButton)  # a drag is no click
    send(Event.MouseButtonRelease, 90, Button.NoButton)
    assert len(clicks) == 1
    plotter.close()


def test_split_shading_keeps_sharp_edges_crisp(box_result: MeshResultMsg) -> None:
    """Vertices split along the box's sharp curves: every point normal is its planar face's normal."""
    pytest.importorskip("pyvista")
    assert box_result.labels is not None and box_result.bodies is not None
    verts, faces = box_result.bodies["body"]
    labels = box_result.labels["body"]
    mesh = features.split_shading_mesh(verts, faces, labels)
    assert mesh.n_cells == len(faces) and mesh.n_points > len(verts)
    assert (mesh.cell_data["face"] == labels.tri_face).all()
    tri = mesh.faces.reshape(-1, 4)[:, 1:]
    points, normals = np.asarray(mesh.points), np.asarray(mesh.point_data["Normals"])
    tri_normal = np.cross(
        points[tri[:, 1]] - points[tri[:, 0]], points[tri[:, 2]] - points[tri[:, 0]]
    )
    tri_normal /= np.linalg.norm(tri_normal, axis=1, keepdims=True)
    agree = (normals[tri] * tri_normal[:, None, :]).sum(2)
    assert np.median(agree) > 0.999 and agree.min() > 0.9


def test_solid_color_and_face_colors(box_result: MeshResultMsg) -> None:
    """Without face colors every face gets the body color; Face colors on keeps the pick."""
    pv = pytest.importorskip("pyvista")
    plotter = pv.Plotter(off_screen=True)
    body = _body(box_result)
    features.add_feature_actors(plotter, body, False)
    lut = plotter.actors["body"].mapper.lookup_table
    assert (np.asarray(lut.values)[:, :3] == body.solid).all()
    features.highlight(plotter, body, False, ("face", 2))
    features.paint_faces(plotter, body, True)
    values = np.asarray(lut.values)[:, :3]
    assert tuple(values[2]) == features.PICK_RGB and len({tuple(c) for c in values}) > 2
    plotter.close()


def test_edge_curves_share_the_face_pair(box_result: MeshResultMsg) -> None:
    assert box_result.labels is not None
    labels = box_result.labels["body"]
    pair = np.sort(labels.curve_faces, axis=1)
    for index in range(len(pair)):
        curves = features.edge_curves(labels, index)
        assert index in curves
        assert (pair[curves] == pair[index]).all()


def test_cull_edges_hides_back_segments(box_result: MeshResultMsg) -> None:
    """Only segments with a face toward the camera are drawn; the picked curve ids stay on the shown cells."""
    pv = pytest.importorskip("pyvista")
    plotter = pv.Plotter(off_screen=True)
    body = _body(box_result)
    features.add_feature_actors(plotter, body, True)
    plotter.view_vector((1.0, -1.3, 0.9))
    features.cull_edges(plotter, [body])
    shown = plotter.actors["body::edges"].mapper.dataset
    n_all = len(body.labels.seg)
    assert 0 < shown.n_cells < n_all
    view = np.asarray(plotter.camera.position) - np.asarray(shown.cell_data["mid"])
    front = (np.asarray(shown.cell_data["n0"]) * view).sum(1) > 0
    front |= (np.asarray(shown.cell_data["n1"]) * view).sum(1) > 0
    assert front.all()
    plotter.view_vector((-1.0, 1.3, -0.9))  # the other side
    features.cull_edges(plotter, [body])
    assert 0 < plotter.actors["body::edges"].mapper.dataset.n_cells < n_all
    plotter.close()
