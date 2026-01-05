"""Background mesh→SDF bake worker for the TorchCAD interactive GUI.

The GUI "Import" tab bakes a STEP/STL/OBJ file into a sparse-brick SDF asset
(``.safetensors``). Baking is a single, atomic, uninterruptible call into
:func:`torchcad.io.sdf_import.bake_sdf_asset` (gmsh/trimesh tessellation +
point-cloud-utils fast-winding-number signed distance — all CPU, no CUDA/MPS
path), so the only way to truly cancel an in-flight bake (e.g. the user picked
the wrong file, or switches away) is to ``terminate()`` the process running it.

This mirrors :mod:`torchcad.gui.mesher`'s kill-on-switch design: a persistent
``spawn`` child does the work, a manager thread forwards its messages, and the
instant a newer request (or a cancel) arrives the manager kills and respawns the
child. Unlike the mesher there is one result per request, but the bake streams
:class:`BakeProgress` messages from inside the sampling loop so the GUI can draw
a real progress bar with an ETA instead of an indeterminate spinner.

All Qt lives on the main thread; this module and its child import no Qt — only
the numpy/torch bake path — so importing it stays headless.
"""

from __future__ import annotations

import atexit
import multiprocessing as mp
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

# How often the manager polls the child queue; also the worst-case latency to
# notice a supersede/cancel and kill an in-flight bake. Small = feels instant.
_POLL_S = 0.05


@dataclass
class BakeRequest:
    """A single bake request.

    Attributes:
        version: Monotonic id; messages inherit it for staleness checks.
        source: Mesh/B-rep file to bake.
        out: Output ``.safetensors`` path (user-chosen; never implicit).
        quality: ``"normal"`` or ``"fine"``.
        overrides: Optional advanced params (G/B/band/pad/msf); ``None`` values
            fall back to the quality preset.
    """

    version: int
    source: Path
    out: Path
    quality: str
    overrides: dict[str, float | int | None] = field(default_factory=dict)


@dataclass
class BakeProgress:
    """A progress tick for an in-flight bake.

    Attributes:
        version: Source request version.
        frac: Completion in ``[0, 1]`` over the whole bake.
        label: Short phase label (e.g. ``"sampling bricks"``).
    """

    version: int
    frac: float
    label: str


@dataclass
class BakeResultMsg:
    """Terminal message for one bake request (success or failure).

    Attributes:
        version: Source request version.
        ok: Whether the bake succeeded.
        out_path: Path to the written asset (on success), else ``None``.
        node_yaml: Paste-ready ``imported_sdf_lookup`` YAML node (on success).
        stats_lines: Human-readable stats lines for a summary box (on success).
        error: Error message (on failure), else ``None``.
        elapsed_ms: Wall-clock duration of the bake.
    """

    version: int
    ok: bool
    out_path: str | None
    node_yaml: str | None
    stats_lines: list[str]
    error: str | None
    elapsed_ms: float


def _node_yaml(out_path: Path) -> str:
    """Paste-ready YAML node, with the asset path relative to cwd when possible."""
    try:
        rel = out_path.relative_to(Path.cwd())
        ref = f"./{rel}"
    except ValueError:
        ref = str(out_path)
    return f"imported_part:\n  type: imported_sdf_lookup\n  asset: {ref}"


def _stats_lines(out_path: Path, header, stats: dict) -> list[str]:
    """Format bake stats into the same fields the CLI prints, for a summary box."""
    mem_mb = stats["mem_bytes"] / 1e6
    lines = [
        f"asset:    {out_path.name}",
        (
            f"eff_res:  {stats['eff_res']}³  "
            f"({stats['bricks']} bricks, {stats['occupancy_pct']:.0f}% occupancy)"
        ),
        f"mesh:     {stats['verts']} verts, {stats['faces']} faces",
        f"memory:   {mem_mb:.1f} MB (fp16)",
        f"time:     {stats['load_s']:.1f}s load + {stats['bake_s']:.1f}s bake",
    ]
    if getattr(header, "quality", None) == "custom":
        lines.append(f"bake:     {header.bake_params}")
    return lines


def _bake_in_child(request: BakeRequest, res_q) -> None:
    """Run one bake, streaming progress then a terminal result. Runs in the child.

    A :class:`~torchcad.io.asset.MeshImportError` (open/sheet body, multi-body
    soup, unreadable source) and any other exception both come back as an error
    result — the GUI shows it in a modal and keeps running.
    """
    from torchcad.io.asset import MeshImportError
    from torchcad.io.sdf_import import bake_sdf_asset

    def _progress(frac: float, label: str) -> None:
        res_q.put(BakeProgress(request.version, float(frac), label))

    start = time.perf_counter()
    try:
        out_path, header, stats = bake_sdf_asset(
            request.source,
            request.out,
            quality=request.quality,
            G=request.overrides.get("G"),
            B=request.overrides.get("B"),
            band=request.overrides.get("band"),
            pad=request.overrides.get("pad"),
            msf=request.overrides.get("msf"),
            progress=_progress,
        )
    except MeshImportError as exc:  # expected, actionable failure
        res_q.put(
            BakeResultMsg(
                request.version,
                False,
                None,
                None,
                [],
                str(exc),
                (time.perf_counter() - start) * 1e3,
            )
        )
        return
    except Exception as exc:  # unexpected — still surface it cleanly
        res_q.put(
            BakeResultMsg(
                request.version,
                False,
                None,
                None,
                [],
                f"{type(exc).__name__}: {exc}",
                (time.perf_counter() - start) * 1e3,
            )
        )
        return

    res_q.put(
        BakeResultMsg(
            request.version,
            True,
            str(out_path),
            _node_yaml(out_path),
            _stats_lines(out_path, header, stats),
            None,
            (time.perf_counter() - start) * 1e3,
        )
    )


def _bake_child_main(req_q, res_q) -> None:
    """Child entry point: bake requests until told to stop.

    Blocks on ``req_q`` for a :class:`BakeRequest`, bakes it (streaming messages
    to ``res_q``), and loops. ``None`` is the shutdown sentinel. The parent
    cancels an in-flight bake by ``terminate()``-ing this process, so no
    supersede check is needed here. Imports only the numpy/torch bake path.
    """
    while True:
        try:
            request = req_q.get()
        except (EOFError, OSError):
            return  # parent went away
        if request is None:
            return
        _bake_in_child(request, res_q)


class BakeWorker:
    """Latest-wins bake worker that bakes in a kill-on-switch subprocess.

    Surface mirrors :class:`~torchcad.gui.mesher.MeshWorker`
    (``start`` / ``stop`` / ``submit`` -> version / ``cancel`` / ``results``
    queue / ``latest_version``). A manager thread drives a persistent ``spawn``
    child, forwards its progress/result messages, and ``terminate()``s it the
    moment a newer request or a cancel arrives — truly cancelling the otherwise
    uninterruptible bake. ``results`` carries :class:`BakeProgress` and
    :class:`BakeResultMsg`; the consumer filters by ``latest_version``.
    """

    def __init__(self) -> None:
        self._latest: BakeRequest | None = None
        self._version = 0
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self.results: queue.Queue = queue.Queue()
        # spawn (not fork): a clean interpreter — fork would inherit the parent's
        # Qt/Metal/thread state and crash on macOS.
        self._ctx = mp.get_context("spawn")
        self._child = None
        self._req_q = None
        self._res_q = None
        self._thread = threading.Thread(
            target=self._run, name="torchcad-baker", daemon=True
        )

    def start(self) -> None:
        """Start the manager thread (the child is spawned on first request)."""
        atexit.register(self._kill_child)
        self._thread.start()

    def stop(self) -> None:
        """Signal the worker to exit and tear down the child (does not block)."""
        self._stop.set()
        self._wake.set()

    @property
    def latest_version(self) -> int:
        """Version of the most recently submitted request (or cancel)."""
        with self._lock:
            return self._version

    def submit(
        self,
        source: Path,
        out: Path,
        quality: str,
        overrides: dict[str, float | int | None] | None = None,
    ) -> int:
        """Queue a bake, superseding (and killing) any in-flight one.

        Returns:
            The version assigned to this request; messages carry it so the GUI
            can drop ticks from a superseded bake.
        """
        with self._lock:
            self._version += 1
            version = self._version
            self._latest = BakeRequest(
                version,
                Path(source),
                Path(out),
                quality,
                dict(overrides or {}),
            )
        self._wake.set()
        return version

    def cancel(self) -> None:
        """Cancel any in-flight bake without queuing a new one.

        Bumps the version so the running request is superseded; the manager sees
        the mismatch, ``terminate()``s the child, and idles. Stale messages from
        the killed bake are dropped by the consumer's ``latest_version`` filter.
        """
        with self._lock:
            self._version += 1
            self._latest = None
        self._wake.set()

    def _take(self) -> BakeRequest | None:
        with self._lock:
            request = self._latest
            self._latest = None
            return request

    def _superseded(self, request: BakeRequest) -> bool:
        with self._lock:
            return self._version != request.version

    def _run(self) -> None:
        """Manager loop: take the latest request and drive the child for it."""
        try:
            while not self._stop.is_set():
                self._wake.wait()
                if self._stop.is_set():
                    break
                self._wake.clear()
                request = self._take()
                if request is None:
                    # A bare wake (cancel, or a superseded request): make sure no
                    # child is left running the now-cancelled bake.
                    self._kill_child()
                    continue
                try:
                    self._dispatch(request)
                except Exception as exc:
                    self._kill_child()
                    self.results.put(
                        BakeResultMsg(
                            request.version,
                            False,
                            None,
                            None,
                            [],
                            f"baker error: {type(exc).__name__}: {exc}",
                            0.0,
                        )
                    )
        finally:
            self._kill_child()

    def _dispatch(self, request: BakeRequest) -> None:
        """Send one request to the child and forward its messages to ``results``.

        Returns when the child finishes (terminal result), the request is
        superseded/cancelled (child killed), the worker is stopping, or the child
        dies. A surviving child is left idle and warm for the next request.
        """
        if self._child is None or not self._child.is_alive():
            self._spawn_child()
        self._req_q.put(request)
        while True:
            if self._stop.is_set():
                return
            if self._superseded(request):
                self._kill_child()  # cancel the in-flight bake; respawn next time
                return
            try:
                msg = self._res_q.get(timeout=_POLL_S)
            except queue.Empty:
                if not self._child.is_alive():
                    self._child = None
                    self.results.put(
                        BakeResultMsg(
                            request.version,
                            False,
                            None,
                            None,
                            [],
                            "bake subprocess exited unexpectedly",
                            0.0,
                        )
                    )
                    return
                continue
            self.results.put(msg)
            if isinstance(msg, BakeResultMsg):
                return  # request complete; keep the child warm

    def _spawn_child(self) -> None:
        """Spawn a fresh child with fresh queues (no stale-message leakage)."""
        self._req_q = self._ctx.Queue()
        self._res_q = self._ctx.Queue()
        self._child = self._ctx.Process(
            target=_bake_child_main,
            args=(self._req_q, self._res_q),
            name="torchcad-baker-child",
            daemon=True,
        )
        self._child.start()

    def _kill_child(self) -> None:
        """Terminate the child (if any) and discard its queues. Idempotent."""
        child = self._child
        if child is not None:
            try:
                child.terminate()
                child.join(timeout=2.0)
                if child.is_alive():
                    child.kill()
                    child.join(timeout=1.0)
            except Exception:
                pass
        self._child = None
        self._close_queue(self._req_q)
        self._close_queue(self._res_q)
        self._req_q = None
        self._res_q = None

    @staticmethod
    def _close_queue(q) -> None:
        """Close a multiprocessing queue without blocking on its feeder thread."""
        if q is None:
            return
        try:
            q.cancel_join_thread()
            q.close()
        except Exception:
            pass
