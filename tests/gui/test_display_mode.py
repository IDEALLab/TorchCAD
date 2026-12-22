"""Tests for the GUI Mesh / Points display mode plumbing.

Headless: the request carries the mode, the mesher child calls
``prog.point_cloud`` (never ``prog.mesh``) in points mode, and a
``PointCloudResult`` converts to the Bodies payload. ``prog`` is a stub so the
tests do not depend on the point-cloud sampler itself.
"""

import queue
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch

from torchcad.gui import mesher
from torchcad.gui.app import _submit, _submit_buffer
from torchcad.gui.mesher import (
    MODE_MESH,
    MODE_POINTS,
    MeshRequest,
    MeshResultMsg,
    MeshWorker,
    _Done,
    _point_cloud_to_bodies,
    _process_request_in_child,
)
from torchcad.gui.state import AppState

YAML = (
    Path(__file__).resolve().parents[2]
    / "tests"
    / "programs"
    / "core"
    / "yaml"
    / "blend_union.yaml"
)


@dataclass
class _FakeCloud:
    """Minimal stand-in for ``torchcad.mesh.PointCloudResult`` (batch row 0)."""

    points: list
    normals: list
    spacing: float


def _fake_cloud(n_points: int, spacing: float = 0.1) -> _FakeCloud:
    # requires_grad mirrors the real API (points may carry grad).
    points = torch.rand(n_points, 3, requires_grad=True)
    normals = torch.nn.functional.normalize(torch.rand(n_points, 3), dim=-1)
    return _FakeCloud(points=[points], normals=[normals], spacing=spacing)


class _FakeProg:
    """Records which of ``mesh`` / ``point_cloud`` the child called."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, int | None]] = []
        self.resolution = None

    def point_cloud(self, resolution=None, **_kwargs):
        self.calls.append(("point_cloud", resolution))
        return _fake_cloud(5)

    def mesh(self, mesher=None):
        self.calls.append(("mesh", self.resolution))
        verts = torch.rand(3, 3)
        faces = torch.tensor([[0, 1, 2]])

        @dataclass
        class _Mesh:
            vertices: list
            faces: list

        return _Mesh(vertices=[verts], faces=[faces])


def _drain(res_q: "queue.Queue") -> list:
    items = []
    while not res_q.empty():
        items.append(res_q.get_nowait())
    return items


class _RecordingWorker:
    """Captures ``submit`` kwargs instead of meshing."""

    def __init__(self) -> None:
        self.calls: list[dict] = []

    def submit(self, *args, **kwargs) -> int:
        self.calls.append(kwargs)
        return len(self.calls)


def test_submit_carries_display_mode() -> None:
    state = AppState(yaml_path=YAML, display_mode=MODE_MESH)
    recorder = _RecordingWorker()
    worker = cast(MeshWorker, recorder)  # duck-typed stand-in
    _submit(state, worker)
    state.display_mode = MODE_POINTS  # what the Display combo handler sets
    _submit(state, worker)
    _submit_buffer(state, worker, "bounds: {}\n")
    assert [c["mode"] for c in recorder.calls] == [MODE_MESH, MODE_POINTS, MODE_POINTS]


def test_worker_request_stores_mode() -> None:
    worker = MeshWorker()  # not started; submit only updates the request slot
    worker.submit(YAML, 32, {})
    request = worker._take()
    assert request is not None and request.mode == MODE_MESH
    worker.submit(YAML, 32, {}, mode=MODE_POINTS)
    request = worker._take()
    assert request is not None and request.mode == MODE_POINTS
    with pytest.raises(ValueError, match="display mode"):
        worker.submit(YAML, 32, {}, mode="both")


@pytest.mark.parametrize("mode", [MODE_POINTS, MODE_MESH])
def test_child_calls_only_selected_representation(monkeypatch, mode) -> None:
    prog = _FakeProg()
    monkeypatch.setattr(mesher, "load_program", lambda *_a, **_k: prog)
    request = MeshRequest(1, YAML, 256, {}, None, mode, preview=True)
    res_q: queue.Queue = queue.Queue()
    _process_request_in_child(request, res_q)

    msgs = _drain(res_q)
    assert isinstance(msgs[-1], _Done)
    results = [m for m in msgs if isinstance(m, MeshResultMsg)]
    assert [m.pass_name for m in results] == ["preview", "final"]
    assert all(m.error is None for m in results)
    expected = "point_cloud" if mode == MODE_POINTS else "mesh"
    assert [c[0] for c in prog.calls] == [expected] * 2
    # Same snapped preview -> final resolutions as the mesh path.
    assert [c[1] for c in prog.calls] == [32, 256]
    if mode == MODE_POINTS:
        assert all(m.normals is not None and m.spacing == 0.1 for m in results)
        bodies = results[0].bodies
        assert bodies is not None
        points, faces = bodies["body"]
        assert points.shape == (5, 3) and faces.shape == (0, 3)
    else:
        assert all(m.normals is None and m.spacing is None for m in results)


def test_point_cloud_to_bodies_single_and_multi() -> None:
    bodies, normals, spacing = _point_cloud_to_bodies(_fake_cloud(7, 0.05))
    assert set(bodies) == {"body"} and set(normals) == {"body"}
    points, faces = bodies["body"]
    assert isinstance(points, np.ndarray) and points.shape == (7, 3)
    assert faces.shape == (0, 3) and faces.dtype == np.int64
    assert normals["body"].shape == (7, 3)
    assert spacing == pytest.approx(0.05)

    multi = {"a": _fake_cloud(3), "b": _fake_cloud(4)}
    bodies, normals, _spacing = _point_cloud_to_bodies(multi)
    assert {k: v[0].shape[0] for k, v in bodies.items()} == {"a": 3, "b": 4}
    assert set(normals) == {"a", "b"}


def test_point_cloud_program_real_api() -> None:
    """End-to-end against the real ``CADProgram.point_cloud`` (no stub)."""
    if not hasattr(mesher.load_program(YAML, {}), "point_cloud"):
        pytest.skip("CADProgram.point_cloud not available")
    bodies, normals, spacing = mesher.point_cloud_program(
        mesher.load_program(YAML, {}), 32
    )
    points, faces = next(iter(bodies.values()))
    assert points.shape[0] > 0 and points.shape[1] == 3 and faces.shape == (0, 3)
    body_normals = next(iter(normals.values()))
    assert np.allclose(np.linalg.norm(body_normals, axis=1), 1.0, atol=1e-3)
    assert spacing is not None and spacing > 0


def test_worker_points_mode_end_to_end() -> None:
    """The spawned mesher child streams point-cloud passes in points mode."""
    if not hasattr(mesher.load_program(YAML, {}), "point_cloud"):
        pytest.skip("CADProgram.point_cloud not available")
    worker = MeshWorker()
    worker.start()
    try:
        version = worker.submit(YAML, 128, {}, mode=MODE_POINTS, preview=True)
        msgs: list[MeshResultMsg] = []
        while not msgs or msgs[-1].pass_name != "final":
            msgs.append(worker.results.get(timeout=120))
        assert all(m.version == version and m.error is None for m in msgs)
        assert all(m.normals is not None for m in msgs)
        assert all(m.bodies is not None for m in msgs)
        assert all(
            len(f) == 0
            for m in msgs
            if m.bodies is not None
            for _, f in m.bodies.values()
        )
    finally:
        worker.stop()


def test_preview_resolution_and_submit() -> None:
    from torchcad.gui.mesher import MODE_FEATURE, preview_resolution

    assert preview_resolution(MODE_MESH, 512, True) == 64
    assert preview_resolution(MODE_MESH, 256, True) == 32
    assert preview_resolution(MODE_MESH, 64, True) is None  # no preview at 64
    assert preview_resolution(MODE_MESH, 512, False) is None
    assert preview_resolution(MODE_FEATURE, 512, True) is None  # DMC preview
    state = AppState(yaml_path=YAML)
    assert state.display_mode == MODE_FEATURE  # the default view
    recorder = _RecordingWorker()
    _submit(state, cast(MeshWorker, recorder))
    assert recorder.calls[0]["preview"]
