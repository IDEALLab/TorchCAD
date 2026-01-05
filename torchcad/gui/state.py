"""Shared application state for the TorchCAD interactive GUI.

Holds the user-facing configuration (resolutions, parameter overlay) and the
latest build status. Fields touched by both the mesher worker thread and the
Polyscope main thread are guarded by ``lock``.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .mesher import DEFAULT_RES, MODE_FEATURE

if TYPE_CHECKING:
    from torch import Tensor

    from torchcad.program import CADProgram


@dataclass
class GuiContext:
    """What an extra ribbon tab (run_gui(extra_tabs=...)) gets from the GUI.

    Attributes:
        plotter: The pyvista BackgroundPlotter of the 3D view.
        state: The live AppState (yaml_path, params, ...).
        current_prog: Loads the program the view shows (the editor text if edited); None if there is none.
        bodies: Latest mesh per body actor name, (vertices, faces) numpy arrays. Read only.
        set_params: Writes param values into the YAML editor text, as an edit (remeshes).
        on_bodies: Callbacks run after every remesh with `bodies`. Append to it.
    """

    plotter: Any
    state: AppState
    current_prog: Callable[[], CADProgram | None]
    bodies: dict
    set_params: Callable[[dict[str, float]], None]
    on_bodies: list[Callable[[dict], None]] = field(default_factory=list)


@dataclass
class BuildStatus:
    """Most recent meshing result.

    Tracked for the build/error state (the status readout that displayed it was
    removed); kept as the seam for a future, unobtrusive error indicator.

    Attributes:
        last_pass: ``"preview"``, ``"final"`` or ``""`` (nothing built
            yet).
        last_build_ms: Wall-clock duration of the last completed pass.
        n_vertices: Total vertices across all bodies in the last result.
        n_faces: Total faces across all bodies in the last result.
        error: Last build error message, or ``None`` if the last build was ok.
        building: True while a build is in flight (set on submit, cleared on
            the fine pass or on error).
    """

    last_pass: str = ""
    last_build_ms: float = 0.0
    n_vertices: int = 0
    n_faces: int = 0
    error: str | None = None
    building: bool = False


@dataclass
class AppState:
    """Live state for a single GUI session.

    Attributes:
        yaml_path: Absolute path to the watched TorchCAD YAML program, or
            ``None`` when the viewer is open with no file selected yet (the
            user picks one from the file tree).
        resolutions: Final power-of-two grid resolution per display mode.
        preview: Whether a cheap preview pass comes before the final one.
        auto_remesh: Whether edits trigger a rebuild automatically.
        display_mode: ``"mesh"`` (triangle surface), ``"feature"`` (sharp mesh with labels) or ``"points"`` (surface
            point cloud). Only the selected representation is computed.
        params: Current value of each numeric entry in the YAML ``params:``
            block. Slider edits mutate this overlay; it is reset from the file
            on a file change.
        param_defaults: Param values as last read from the file. Dormant in v1
            (the slider UI was removed); kept as the data path for when the
            parameter controls are re-integrated.
        disk_changed: Set by the watcher thread when the file changed on disk;
            the main thread reconciles it (reload + remesh when the editor buffer
            is clean, ignore to protect unsaved edits when it is dirty) and clears
            it.
        status: Latest :class:`BuildStatus`.
        batch_params: A loaded ``[B, N]`` design tensor whose rows are alternative
            parameter vectors (one design each), browsed read-only via the Params
            tab. ``None`` when no tensor is loaded. Column ``k`` maps positionally
            to ``batch_names[k]``.
        batch_names: The ordered param names columns map to, read from the open
            YAML ``params:`` block at load time. Empty when no tensor is loaded.
        batch_index: Index of the batch row currently shown (``0..B-1``).
        lock: Guards ``status``, ``params`` and ``disk_changed`` across threads.
    """

    yaml_path: Path | None = None
    resolutions: dict[str, int] = field(default_factory=lambda: dict(DEFAULT_RES))
    preview: bool = True
    auto_remesh: bool = True
    display_mode: str = MODE_FEATURE
    params: dict[str, float] = field(default_factory=dict)
    param_defaults: dict[str, float] = field(default_factory=dict)
    disk_changed: bool = False
    status: BuildStatus = field(default_factory=BuildStatus)
    batch_params: Tensor | None = None
    batch_names: list[str] = field(default_factory=list)
    batch_index: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)
