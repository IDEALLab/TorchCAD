"""Drops on the viewer: only a YAML file opens; images and meshes are ignored (no pyvista.read)."""

import pytest

from torchcad.gui.app import dropped_yaml


def test_yaml_is_picked(tmp_path):
    shot, design = tmp_path / "shot.png", tmp_path / "design.yaml"
    shot.write_bytes(b"")
    design.write_text("name: x\n")
    assert dropped_yaml([str(shot), str(design)]) == str(design)


def test_yml_and_upper_case(tmp_path):
    design = tmp_path / "design.YML"
    design.write_text("name: x\n")
    assert dropped_yaml([str(design)]) == str(design)


def test_other_files_are_ignored(tmp_path):
    shot, mesh = tmp_path / "shot.png", tmp_path / "part.stl"
    shot.write_bytes(b"")
    mesh.write_bytes(b"")
    assert dropped_yaml([str(shot), str(mesh)]) is None


def test_missing_yaml_is_ignored(tmp_path):
    assert dropped_yaml([str(tmp_path / "gone.yaml")]) is None


def test_filter_opens_yaml_and_stops_every_drop(tmp_path):
    """The filter's own logic (offscreen Qt). Qt sends drop events to filters only during a real drag, so the test
    calls eventFilter directly: a YAML opens, a PNG does not, and both drops stop (return True)."""
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("qtpy")
    from qtpy import QtCore, QtGui, QtWidgets

    from torchcad.gui.app import yaml_drop_filter

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])  # noqa: F841 (kept alive for the events)
    opened: list[str] = []
    drop_filter = yaml_drop_filter(opened.append)
    design, shot = tmp_path / "design.yaml", tmp_path / "shot.png"
    design.write_text("name: x\n")
    shot.write_bytes(b"")
    stopped = []
    for file in (shot, design):
        mime = QtCore.QMimeData()
        mime.setUrls([QtCore.QUrl.fromLocalFile(str(file))])
        drop = QtGui.QDropEvent(
            QtCore.QPointF(1, 1),
            QtCore.Qt.DropAction.CopyAction,
            mime,
            QtCore.Qt.MouseButton.NoButton,
            QtCore.Qt.KeyboardModifier.NoModifier,
        )
        stopped.append(drop_filter.eventFilter(None, drop))
    assert stopped == [True, True]
    assert [os.path.realpath(p) for p in opened] == [os.path.realpath(design)]
