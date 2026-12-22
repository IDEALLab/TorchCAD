"""Tests for the pyvista+Qt app logic.

Pure helpers run without Qt. The Qt/pyvista path is exercised headlessly under
the ``offscreen`` Qt platform (no display); those tests skip gracefully if Qt or
an offscreen plotter can't be created.
"""

import os

os.environ["QT_API"] = "pyside6"  # prefer PySide6 even if PyQt is also installed
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from torchcad.gui.app import _faces_to_pyvista, _load_params, _submit
from torchcad.gui.mesher import MeshWorker, build_and_mesh
from torchcad.gui.state import AppState

YAML = (
    Path(__file__).resolve().parents[2]
    / "tests"
    / "programs"
    / "core"
    / "yaml"
    / "blend_union.yaml"
)


def test_faces_to_pyvista_format() -> None:
    faces = np.array([[0, 1, 2], [2, 3, 0]], dtype=np.int64)
    flat = _faces_to_pyvista(faces)
    assert flat.tolist() == [3, 0, 1, 2, 3, 2, 3, 0]


def test_submit_bumps_version_and_sets_building() -> None:
    state = AppState(yaml_path=YAML)
    worker = MeshWorker()  # not started; submit only updates the request slot
    _submit(state, worker)
    assert worker.latest_version == 1
    assert state.status.building is True


def test_load_params_reads_block() -> None:
    state = AppState(yaml_path=YAML)
    _load_params(state)
    assert set(state.params) == {"radius", "offset", "k"}
    assert state.param_defaults["radius"] == 1.0


def test_load_params_empty_when_no_block(tmp_path) -> None:
    path = tmp_path / "noparams.yaml"
    path.write_text(
        "name: x\n"
        "bounds:\n  x: [-1, 1]\n  y: [-1, 1]\n  z: [-1, 1]\n"
        "  resolution: 16\n  batch_size: 1\n"
        "shapes:\n  s: {type: sphere, radius: 0.5, center: [0, 0, 0]}\n"
        "output: s\n"
    )
    state = AppState(yaml_path=path)
    _load_params(state)
    assert state.params == {}


@pytest.fixture(scope="module")
def qapp() -> Any:
    qtpy = pytest.importorskip("qtpy")
    try:
        from qtpy import QtWidgets
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"Qt unavailable: {exc}")
    assert qtpy.API_NAME.lower().startswith("pyside"), qtpy.API_NAME
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_yaml_view_dirty_lifecycle(qapp) -> None:
    from torchcad.gui.yamlview import YamlPanel

    panel = YamlPanel()
    panel.set_yaml_text("a: 1\n")  # programmatic load → clean baseline
    assert not panel.is_dirty()
    panel._text_view.setPlainText("a: 2\n")  # simulate a user edit
    assert panel.is_dirty()
    panel.mark_clean()  # adopt the buffer (mimics a save)
    assert not panel.is_dirty()


def test_yaml_view_dirty_header_marker(qapp) -> None:
    from torchcad.gui.yamlview import YamlPanel

    panel = YamlPanel()
    panel.set_yaml_text("a: 1\n")
    assert panel._header.text() == "YAML"
    panel._text_view.setPlainText("a: 2\n")
    panel.update_dirty_marker()
    assert panel._header.text() == "YAML *"
    panel.mark_clean()
    assert panel._header.text() == "YAML"


def test_yaml_view_baseline_tracks_disk(qapp) -> None:
    # The save-time conflict guard compares disk against this baseline, so it
    # must follow loads/saves but stay put across in-buffer edits.
    from torchcad.gui.yamlview import YamlPanel

    panel = YamlPanel()
    panel.set_yaml_text("a: 1\n")  # load → baseline adopts disk text
    assert panel.baseline_text() == "a: 1\n"
    panel._text_view.setPlainText("a: 2\n")  # user edit
    assert panel.baseline_text() == "a: 1\n"  # edits do not move the baseline
    panel.mark_clean()  # save adopts the buffer as the new baseline
    assert panel.baseline_text() == "a: 2\n"


def test_yaml_view_syntax_highlight_toggles(qapp) -> None:
    from torchcad.gui.yamlview import YamlHighlighter, YamlPanel

    panel = YamlPanel()
    panel.set_yaml_text('radius: 1.0  # comment\nname: "x"\n')
    assert isinstance(panel._text_view._highlighter, YamlHighlighter)
    panel.set_dark(True)  # palette swap + rehighlight must not raise
    panel.set_dark(False)


def test_yaml_view_editable_toggle(qapp) -> None:
    from torchcad.gui.yamlview import YamlPanel

    panel = YamlPanel()
    panel.set_editable(False)
    assert panel._text_view.isReadOnly()
    panel.set_editable(True)
    assert not panel._text_view.isReadOnly()


@pytest.mark.skipif(
    not os.environ.get("TORCHCAD_GUI_GL_TEST"),
    reason="VTK offscreen needs a real GL context (segfaults headless); "
    "set TORCHCAD_GUI_GL_TEST=1 on a machine with a display to run",
)
def test_offscreen_plotter_add_mesh(qapp) -> None:
    pv = pytest.importorskip("pyvista")
    pvqt = pytest.importorskip("pyvistaqt")

    bodies = build_and_mesh(YAML, 16, {})
    name, (verts, faces) = next(iter(bodies.items()))
    try:
        plotter = pvqt.BackgroundPlotter(show=False, off_screen=True)
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"cannot create offscreen plotter: {exc}")
    try:
        mesh = pv.PolyData(np.asarray(verts, dtype=float), _faces_to_pyvista(faces))
        plotter.add_mesh(mesh, name=name, reset_camera=True)
        assert name in plotter.renderer.actors
    finally:
        plotter.close()
