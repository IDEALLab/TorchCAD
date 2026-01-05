"""File watcher for the TorchCAD interactive GUI.

Watches a single YAML program and fires a debounced callback on change. The
parent directory is watched (not the file itself) so atomic editor saves —
which write a temp file and rename it over the target — are detected reliably.

``watchdog`` is imported lazily inside :meth:`YamlWatcher.start` so the rest of
the GUI package imports without it installed.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path


class YamlWatcher:
    """Debounced single-file watcher built on ``watchdog``."""

    def __init__(
        self,
        yaml_path: Path,
        on_change: Callable[[], None],
        debounce_s: float = 0.15,
    ) -> None:
        """Create a watcher.

        Args:
            yaml_path: File to watch.
            on_change: Called (on a timer thread) after the file settles.
            debounce_s: Quiet period before firing ``on_change``.
        """
        self.yaml_path = Path(yaml_path).resolve()
        self._on_change = on_change
        self._debounce_s = debounce_s
        self._observer = None
        self._timer: threading.Timer | None = None
        self._timer_lock = threading.Lock()

    def start(self) -> None:
        """Begin watching. Requires ``watchdog`` to be installed."""
        from watchdog.events import FileSystemEventHandler
        from watchdog.observers import Observer

        watcher = self

        class _Handler(FileSystemEventHandler):
            def _hits_target(self, path: str | bytes | None) -> bool:
                if not path:
                    return False
                if isinstance(path, bytes):
                    path = path.decode()
                return Path(path).resolve() == watcher.yaml_path

            def on_modified(self, event) -> None:
                if not event.is_directory and self._hits_target(event.src_path):
                    watcher._schedule()

            def on_created(self, event) -> None:
                if not event.is_directory and self._hits_target(event.src_path):
                    watcher._schedule()

            def on_moved(self, event) -> None:
                if self._hits_target(getattr(event, "dest_path", None)):
                    watcher._schedule()

        self._observer = Observer()
        self._observer.schedule(_Handler(), str(self.yaml_path.parent), recursive=False)
        self._observer.start()

    def repoint(self, yaml_path: Path) -> None:
        """Switch to watching a different file, keeping the same callback.

        Stops the current observer (and any pending debounce), then restarts on
        the new file's parent directory. Used when the user picks a different
        YAML from the file tree.
        """
        self.stop()
        self.yaml_path = Path(yaml_path).resolve()
        self.start()

    def _schedule(self) -> None:
        with self._timer_lock:
            if self._timer is not None:
                self._timer.cancel()
            self._timer = threading.Timer(self._debounce_s, self._fire)
            self._timer.daemon = True
            self._timer.start()

    def _fire(self) -> None:
        try:
            self._on_change()
        except Exception:
            # A bad edit surfaces through the mesher's error path; never let a
            # watcher callback crash the timer thread.
            pass

    def stop(self) -> None:
        """Stop watching and cancel any pending debounce timer."""
        with self._timer_lock:
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
        if self._observer is not None:
            self._observer.stop()
            self._observer.join(timeout=2.0)
            self._observer = None
