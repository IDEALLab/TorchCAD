"""Background measurement worker for the TorchCAD interactive GUI.

A single daemon thread runs one measurement at a time and posts a formatted
result on a queue, mirroring :class:`~torchcad.gui.aero.AeroWorker`. Requests
carry a monotonic ``version``; the main thread applies only the latest, so a
slow measurement from a superseded selection or plane-widget drag can never
clobber a newer one. The worker rebuilds the program inside the thread (parsing
the saved file or the unsaved editor buffer), runs the matching
``torchcad.measure`` query via the public ``CADProgram`` API, and hands back
plain text lines for the GUI to draw as an in-view overlay (the same convention
as the aero readout).

This worker only handles the metrics that need SDF / shape evaluation: section
properties (quadtree slice), the pairwise overlap solves, and whole-program
mass properties. The cheap mesh metrics (volume, surface area, watertight,
bounding box) are derived on the main thread straight from the mesh the
renderer already built, so they never re-mesh — see ``app.py``. Mass
properties can't reuse that cached mesh (it meshes each massive part in its
OWN local frame via ``CADProgram.mass_properties()``, not the boolean-combined
output-body mesh the renderer draws), so it goes through this worker like
section/overlap; the ``MassReport`` it returns is cached per part inside
``CADProgram``, so repeated submits after a pose-only edit are cheap.

All PyVista / VTK / Qt calls happen on the main thread; this module only runs
PyTorch math and string formatting.
"""

from __future__ import annotations

import math
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from .mesher import load_program, load_program_from_text

# Metric kind strings — used by the GUI dropdown and the worker dispatch.
METRIC_VOLUME = "volume"
METRIC_AREA = "area"
METRIC_WATERTIGHT = "watertight"
METRIC_BBOX = "bbox"
METRIC_SECTION = "section"
METRIC_OVERLAP = "overlap"
METRIC_MASS = "mass"
METRICS = (
    METRIC_VOLUME,
    METRIC_AREA,
    METRIC_WATERTIGHT,
    METRIC_BBOX,
    METRIC_SECTION,
    METRIC_OVERLAP,
    METRIC_MASS,
)

# Plane (cut plane) -> slicing axis (its normal) for section properties.
PLANE_AXIS = {"xy": "z", "xz": "y", "yz": "x"}

# Overlap-volume octree resolution for the GUI. The kernel default (base_res=8,
# levels=4 ~= 128 eff) leaves a Lipschitz uncertainty bound larger than the
# volume itself; 16/6 (~1024 eff) tightens it to ~10-15% at a few ms, since the
# octree only refines boundary cells. These are the GUI widget defaults too.
_OVERLAP_BASE_RES = 16
_OVERLAP_LEVELS = 6
_OVERLAP_EPSILON = 0.01
# CHOMP depth path (kind="depth"). ``band`` is the C1 ramp width (a length, not a
# sigmoid sharpness); 0.002 matches the proven keep-out config. Default kind is
# the CHOMP depth cost; "volume" selects the legacy product-of-sigmoids path.
_OVERLAP_KIND = "depth"
_OVERLAP_BAND = 0.002

# Placeholder shown on the normalized readout line until the dimensionless
# normalization moves from the optimizer trial into the kernel
# (OverlapIntegralResult.value_normalized). Both raw and normalized are always
# reported together, so there is no toggle to select.
_NORMALIZED_PENDING = "(not wired yet)"


@dataclass
class MeasureRequest:
    """A single measurement request.

    Attributes:
        version: Monotonic id; the result inherits it for staleness checks.
        yaml_path: Program to load.
        overrides: Param overlay applied via ``CADProgram.with_params``.
        text: Unsaved buffer to measure against, or ``None`` to load
            ``yaml_path`` from disk (same convention as
            :class:`~torchcad.gui.aero.AeroRequest`).
        kind: One of :data:`METRICS`.
        body: Primary name — an output body for the mesh metrics, a component
            shape name for the section and pair metrics.
        body_b: Second component shape name (pair metrics only; else ``""``).
        plane: Cut plane ``"xy"``/``"xz"``/``"yz"`` (section only; else ``""``).
        station: Coordinate along the cut-plane normal (section only).
        compute_torsion: Solve the (slow, non-differentiable) torsion constant
            J for the section metric.
        overlap_kind: "depth" (CHOMP penetration cost) or "volume" (legacy
            product-of-sigmoids) integrand for the overlap metric.
        overlap_base_res: Octree cells per axis at the coarsest level (overlap).
        overlap_levels: Octree refinement levels (overlap).
        overlap_band: C1 CHOMP ramp width — the depth-path band (overlap).
        overlap_epsilon: Sigmoid boundary sharpness, volume path only (overlap).
        batch_index: Selected batch element for the mass metric (else
            unused) — mirrors the Params browser's ``AppState.batch_index``.
    """

    version: int
    yaml_path: Path
    overrides: dict[str, float]
    text: str | None
    kind: str
    body: str
    body_b: str
    plane: str
    station: float
    compute_torsion: bool
    overlap_kind: str
    overlap_base_res: int
    overlap_levels: int
    overlap_band: float
    overlap_epsilon: float
    batch_index: int = 0


@dataclass
class MeasureResultMsg:
    """A measurement result for one request.

    Attributes:
        version: Source request version.
        kind: Source request kind (echo, lets the caller route the result).
        lines: Pre-formatted readout lines (header + values) on success, empty
            on error. The main thread appends a timing line and draws them.
        error: Error message, or ``None`` on success.
        build_ms: Wall-clock duration of the measurement in milliseconds.
    """

    version: int
    kind: str
    lines: list[str]
    error: str | None
    build_ms: float


def _scalar(value) -> float:
    """First scalar of a tensor / number, as a float (GUI is single-config)."""
    import torch

    return float(torch.as_tensor(value).reshape(-1)[0])


def _format_mass_report(report, batch_index: int = 0) -> list[str]:
    """Format a ``MassReport`` (total + per-part lines) for one batch element.

    ``batch_index`` follows the same selector as the Params browser
    (``AppState.batch_index`` -- see ``gui/app.py``'s ``_params_show``): the
    GUI's mass-properties display shows whichever design/batch-row is
    currently selected there, instead of always hard-coding element 0.
    Other measure displays (section/overlap, and this function before this
    fix) hard-code element 0 too -- see ``_scalar`` above and ``_aero_scalar``
    in ``app.py``; in practice the GUI's own ``CADProgram`` is always
    ``batch_size == 1`` UNLESS the user loaded a params tensor (which
    changes what program gets built, not a literal batch dimension) or
    hand-authored a YAML with ``bounds.batch_size > 1`` directly. Either
    way, ``batch_index`` is clamped into range and the header gets an
    explicit ``"(batch i of N)"`` suffix whenever ``N > 1``, so the
    displayed element is never ambiguous.

    Args:
        report: Result of ``CADProgram.mass_properties()``.
        batch_index: Desired batch element; clamped to ``[0, B-1]``.

    Returns:
        Pre-formatted readout lines (mirrors the rest of ``_measure()``).
    """
    import torch

    n = int(report.total_mass.shape[0])
    idx = max(0, min(batch_index, n - 1))
    suffix = f"  (batch {idx} of {n})" if n > 1 else ""

    mass = _scalar(report.total_mass[idx])
    cg = report.total_cg[idx]
    lines = [
        f"Mass properties — assembly{suffix}",
        f"mass = {mass:.5g}",
        f"cg = ({_scalar(cg[0]):.4g}, {_scalar(cg[1]):.4g}, {_scalar(cg[2]):.4g})",
    ]
    principal = torch.linalg.eigvalsh(report.total_inertia_cg[idx])
    lines.append(
        "I_principal = ("
        f"{_scalar(principal[0]):.4g}, {_scalar(principal[1]):.4g}, "
        f"{_scalar(principal[2]):.4g})"
    )
    for name in sorted(report.parts):
        part = report.parts[name]
        part_cg = part.cg[idx]
        lines.append(
            f"  {name}: m={_scalar(part.volume[idx]):.4g}  cg=("
            f"{_scalar(part_cg[0]):.3g}, {_scalar(part_cg[1]):.3g}, "
            f"{_scalar(part_cg[2]):.3g})"
        )
    for warning in report.warnings:
        lines.append(f"! {warning}")
    return lines


def _measure(request: MeasureRequest) -> list[str]:
    """Build the program and dispatch to the matching SDF-based measurement."""
    if request.text is not None:
        prog = load_program_from_text(
            request.text, request.yaml_path, request.overrides
        )
    else:
        prog = load_program(request.yaml_path, request.overrides)
    body = request.body

    if request.kind == METRIC_SECTION:
        axis = PLANE_AXIS[request.plane]
        props = prog.structural_properties(
            axis,
            [float(request.station)],
            name=body,
            compute_torsion=request.compute_torsion,
        )
        theta_deg = math.degrees(_scalar(props.theta_p))
        lines = [
            f"Section — {body}  {request.plane} @ {request.station:.4g}",
            f"A = {_scalar(props.A):.5g}",
            f"cg = ({_scalar(props.u_cg):.4g}, {_scalar(props.v_cg):.4g})",
            f"I_uu = {_scalar(props.I_uu):.4g}   I_vv = {_scalar(props.I_vv):.4g}",
            f"I_uv = {_scalar(props.I_uv):.4g}",
            f"I_1 = {_scalar(props.I_1):.4g}   I_2 = {_scalar(props.I_2):.4g}",
            f"theta_p = {theta_deg:.2f} deg",
            f"r_u = {_scalar(props.r_u):.4g}   r_v = {_scalar(props.r_v):.4g}",
        ]
        if props.J is not None:
            lines.append(f"J = {_scalar(props.J):.4g}")
        return lines

    if request.kind == METRIC_OVERLAP:
        if request.overlap_kind == "depth":
            # CHOMP penetration-depth cost (symmetric keep-out). region="bounds"
            # keeps the octree active (region="auto" rejects levels>1 per-row).
            result = prog.overlap_integral(
                body,
                request.body_b,
                kind="depth",
                reduce="mean",
                relation="keepout",
                band=request.overlap_band,
                base_res=request.overlap_base_res,
                levels=request.overlap_levels,
                region="bounds",
            )
            cost = _scalar(result.value)
            unc = _scalar(result.uncertainty)
            lines = [
                f"Overlap depth — {body} ∩ {request.body_b}",
                f"raw (mean cost) = {cost:.5g}",
                f"normalized      = {_NORMALIZED_PENDING}",
            ]
            # value is a mean cost (length); uncertainty is the unresolved-cell
            # volume bound — different units, so it gets its own line, not a ±.
            if unc:
                lines.append(f"unresolved vol  = {unc:.2g}")
            return lines

        result = prog.overlap_volume(
            body,
            request.body_b,
            base_res=request.overlap_base_res,
            levels=request.overlap_levels,
            epsilon=request.overlap_epsilon,
        )
        vol = _scalar(result.value)
        unc = _scalar(result.uncertainty)
        return [
            f"Overlap volume — {body} ∩ {request.body_b}",
            f"raw (V)    = {vol:.5g}" + (f"  ± {unc:.2g}" if unc else ""),
            f"normalized = {_NORMALIZED_PENDING}",
        ]

    if request.kind == METRIC_MASS:
        # Whole-program: every shape node declaring density/material/
        # mass_properties, not just the selected body. A ValueError here
        # (no massive parts, instanced part, unreachable part) propagates to
        # the caller, which turns it into an inline error line — never a
        # crash or a modal dialog (see MeasureWorker._process).
        report = prog.mass_properties()
        return _format_mass_report(report, request.batch_index)

    raise ValueError(f"Unknown metric {request.kind!r}; expected one of {METRICS!r}.")


class MeasureWorker:
    """Single-threaded, latest-wins measurement worker."""

    def __init__(self) -> None:
        self._latest: MeasureRequest | None = None
        self._version = 0
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self.results: queue.Queue[MeasureResultMsg] = queue.Queue()
        self._thread = threading.Thread(
            target=self._run, name="torchcad-measure", daemon=True
        )

    def start(self) -> None:
        """Start the worker thread."""
        self._thread.start()

    def stop(self) -> None:
        """Signal the worker to exit (does not block)."""
        self._stop.set()
        self._wake.set()

    @property
    def latest_version(self) -> int:
        """Version of the most recently submitted request."""
        with self._lock:
            return self._version

    def submit(
        self,
        yaml_path: Path,
        overrides: dict[str, float],
        text: str | None,
        *,
        kind: str,
        body: str,
        body_b: str = "",
        plane: str = "",
        station: float = 0.0,
        compute_torsion: bool = False,
        overlap_kind: str = _OVERLAP_KIND,
        overlap_base_res: int = _OVERLAP_BASE_RES,
        overlap_levels: int = _OVERLAP_LEVELS,
        overlap_band: float = _OVERLAP_BAND,
        overlap_epsilon: float = _OVERLAP_EPSILON,
        batch_index: int = 0,
    ) -> int:
        """Queue a measurement, superseding any pending request.

        Args:
            yaml_path: Program to measure.
            overrides: Param overlay.
            text: Unsaved buffer to measure against, or ``None`` to load
                ``yaml_path`` from disk.
            kind: One of :data:`METRICS`.
            body: Primary body / component name.
            body_b: Second component name (pair metrics).
            plane, station, compute_torsion: Section-metric inputs.
            overlap_kind, overlap_base_res, overlap_levels, overlap_band,
                overlap_epsilon: Overlap hyperparameters (band for the depth
                path, epsilon for the volume path).
            batch_index: Selected batch element for the mass metric (see
                ``AppState.batch_index``).

        Returns:
            The version assigned to this request.
        """
        with self._lock:
            self._version += 1
            version = self._version
            self._latest = MeasureRequest(
                version=version,
                yaml_path=Path(yaml_path),
                overrides=dict(overrides),
                text=text,
                kind=kind,
                body=body,
                body_b=body_b,
                plane=plane,
                station=float(station),
                compute_torsion=bool(compute_torsion),
                overlap_kind=str(overlap_kind),
                overlap_base_res=int(overlap_base_res),
                overlap_levels=int(overlap_levels),
                overlap_band=float(overlap_band),
                overlap_epsilon=float(overlap_epsilon),
                batch_index=int(batch_index),
            )
        self._wake.set()
        return version

    def _take(self) -> MeasureRequest | None:
        with self._lock:
            request = self._latest
            self._latest = None
            return request

    def _superseded(self, request: MeasureRequest) -> bool:
        with self._lock:
            return self._version != request.version

    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.wait()
            if self._stop.is_set():
                return
            self._wake.clear()
            request = self._take()
            if request is not None:
                self._process(request)

    def _process(self, request: MeasureRequest) -> None:
        if self._superseded(request):
            return
        start = time.perf_counter()
        try:
            lines = _measure(request)
        except Exception as exc:
            elapsed = (time.perf_counter() - start) * 1e3
            self.results.put(
                MeasureResultMsg(
                    version=request.version,
                    kind=request.kind,
                    lines=[],
                    error=f"{type(exc).__name__}: {exc}",
                    build_ms=elapsed,
                )
            )
            return
        elapsed = (time.perf_counter() - start) * 1e3
        self.results.put(
            MeasureResultMsg(
                version=request.version,
                kind=request.kind,
                lines=lines,
                error=None,
                build_ms=elapsed,
            )
        )
