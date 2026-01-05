"""Headless tests for the GUI reactive-meshing pipeline.

These exercise everything except the Polyscope rendering: building a program
from YAML, the preview/final passes, param overrides, and the latest-wins worker.
They do not import polyscope or watchdog.
"""

import queue
import time
from pathlib import Path
from typing import Any

import pytest

from torchcad.gui.mesher import (
    MeshRequest,
    MeshWorker,
    _Done,
    _process_request_in_child,
    _snap_pow2,
    build_and_mesh,
    load_program_from_text,
    mesh_program,
)

YAML = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "core"
    / "yaml"
    / "blend_union.yaml"
)
NEURAL_YAML = (
    Path(__file__).resolve().parents[2]
    / "examples"
    / "core"
    / "neural3d_sphere"
    / "neural_sphere.yaml"
)


def _bodies_nonempty(bodies) -> bool:
    return bool(bodies) and all(
        len(verts) > 0 and len(faces) > 0 for verts, faces in bodies.values()
    )


def test_snap_pow2_clamps_and_rounds() -> None:
    assert _snap_pow2(20) == 16
    assert _snap_pow2(48) == 64
    assert _snap_pow2(1) == 16  # min clamp
    assert _snap_pow2(1024) == 1024
    assert _snap_pow2(9999) == 1024  # max clamp
    assert _snap_pow2(128) == 128


def test_build_and_mesh_produces_geometry() -> None:
    bodies = build_and_mesh(YAML, resolution=16, overrides={})
    assert _bodies_nonempty(bodies)


def test_neural_shape_meshes_with_autograd() -> None:
    # Regression: meshing must run with autograd enabled. A neural shape's build
    # probe needs gradients to flow, so wrapping prog.mesh() in torch.no_grad()
    # makes it fail ("Model blocks gradient computation"). sparse-dmc needs grad
    # too. tests/interactive.py meshes these the same way (no no_grad).
    bodies = build_and_mesh(NEURAL_YAML, resolution=32, overrides={})
    assert _bodies_nonempty(bodies)


def test_load_program_from_text_meshes_like_file() -> None:
    # The live-edit path meshes the unsaved buffer instead of the file on disk.
    # Parsing the file's own text must yield the same (non-empty) geometry.
    text = YAML.read_text()
    bodies = mesh_program(load_program_from_text(text, YAML, overrides={}), 16)
    assert _bodies_nonempty(bodies)


def test_child_forwards_orphan_warning_once() -> None:
    # A shape not reachable from output only warns; the child records the
    # warning and sends it with the first pass, not again with later passes.
    text = YAML.read_text().replace(
        "output: blended",
        "  lonely:\n    type: sphere\n    radius: 0.5\n    center: [0, 0, 0]\n"
        "output: blended",
    )
    request = MeshRequest(1, YAML, 96, {}, text=text, preview=True)
    results: queue.Queue = queue.Queue()
    _process_request_in_child(request, results)
    msgs = []
    while not isinstance(msg := results.get_nowait(), _Done):
        msgs.append(msg)
    assert [m.pass_name for m in msgs] == ["preview", "final"]
    assert all(m.error is None for m in msgs)
    assert len(msgs[0].warnings) == 1
    assert "lonely" in msgs[0].warnings[0]
    assert msgs[1].warnings == []


@pytest.mark.slow
def test_worker_meshes_from_buffer_text() -> None:
    worker = MeshWorker()
    worker.start()
    try:
        text = YAML.read_text()
        version = worker.submit(YAML, resolution=16, overrides={}, text=text)
        msg = worker.results.get(timeout=60)
        assert msg.version == version
        assert msg.error is None
        assert _bodies_nonempty(msg.bodies)
    finally:
        worker.stop()


def test_buffer_param_edit_changes_geometry() -> None:
    # Live edit: a change to the buffer's params block must flow through to the
    # geometry. Regression for a bug where the stale file-load param overlay was
    # reapplied on top of the buffer and pinned params to their original values.
    base = YAML.read_text()
    edited = base.replace("radius: 1.0", "radius: 1.8")
    assert edited != base, "expected a radius to edit in the fixture"
    base_v = next(
        iter(mesh_program(load_program_from_text(base, YAML, {}), 32).values())
    )[0]
    edit_v = next(
        iter(mesh_program(load_program_from_text(edited, YAML, {}), 32).values())
    )[0]
    assert edit_v.max() > base_v.max()


def test_param_override_changes_geometry() -> None:
    base = build_and_mesh(YAML, resolution=32, overrides={})
    bigger = build_and_mesh(YAML, resolution=32, overrides={"radius": 1.8})
    base_verts = next(iter(base.values()))[0]
    big_verts = next(iter(bigger.values()))[0]
    # A larger sphere radius must grow the geometry's extent.
    assert big_verts.max() > base_verts.max()


@pytest.mark.slow
def test_worker_preview_then_final() -> None:
    worker = MeshWorker()
    worker.start()
    try:
        version = worker.submit(YAML, resolution=128, overrides={}, preview=True)
        passes: dict[str, Any] = {}
        deadline = time.time() + 180
        while time.time() < deadline and len(passes) < 2:
            try:
                msg = worker.results.get(timeout=10)
            except queue.Empty:
                break
            if msg.version == version and msg.error is None:
                passes[msg.pass_name] = msg
        assert list(passes) == ["preview", "final"]
        assert all(_bodies_nonempty(msg.bodies) for msg in passes.values())
        # Vertex count must not decrease as the resolution climbs.
        counts = [
            sum(len(v) for v, _ in msg.bodies.values()) for msg in passes.values()
        ]
        assert counts[0] <= counts[1]
    finally:
        worker.stop()
