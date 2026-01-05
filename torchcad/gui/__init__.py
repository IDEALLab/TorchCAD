"""Interactive desktop GUI for TorchCAD.

A pyvista (VTK) 3D viewport that live-remeshes a YAML CAD program as its file is
edited (via a file watcher), using a progressive coarse-then-fine pass for
instant feedback. A left dock shows the YAML editor plus a
file tree; the top toolbar holds the view and mesh controls.

Launch with ``python -m torchcad.gui <yaml>`` or call :func:`run_gui`.
Requires the ``gui`` optional dependencies (``pyvista``, ``pyvistaqt``,
``PySide6``, ``watchdog``).
"""

__all__ = ["run_gui"]


def __getattr__(name: str):
    # Lazy so importing a submodule (e.g. ``torchcad.gui.mesher`` in the meshing
    # subprocess) does not pull in ``app`` -> PySide6/pyvista. ``from
    # torchcad.gui import run_gui`` still works via this hook.
    if name == "run_gui":
        from .app import run_gui

        return run_gui
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
