"""Background aero-solve worker for the TorchCAD interactive GUI.

A single daemon thread runs one VLM or lifting-line solve at a time and posts
the result on a queue. Requests carry a monotonic ``version``; the main thread
applies only the latest one, so a slow solve from a superseded click can never
clobber the result of a newer one. The worker rebuilds the program inside the
thread (parsing the saved file or the unsaved editor buffer), then calls
``prog.get_shape(name)`` and the matching ``solve_wing_*`` function from
``torchcad.extralib.aero``. The returned result object owns its visualization
via ``add_to_plotter(plotter)`` — the main thread invokes that to draw.

All PyVista / VTK / Qt calls happen on the main thread; this module only runs
PyTorch math and hands back the analysis-result objects.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .mesher import load_program, load_program_from_text

# Solver kind strings — used by the GUI dropdown and the worker dispatch.
SOLVER_VLM = "vlm"
SOLVER_LL_LINEAR = "ll_linear"
SOLVER_LL_NONLINEAR = "ll_nonlinear"
SOLVERS = (SOLVER_VLM, SOLVER_LL_LINEAR, SOLVER_LL_NONLINEAR)

# Sentinel body name: solve every wing-bearing export as one coupled assembly
# (tail-in-downwash interference, multi-section BWB) instead of a single surface.
# The body picker lists this above the individual shape names; the worker routes
# it to the solve_assembly_* functions.
ASSEMBLY_BODY = "Coupled (all surfaces)"

# Exported mirror copies should agree to floating-point transform precision.
# Keep this much tighter than assembly stitching (~1e-2 model units) so nearby
# but distinct lifting surfaces are never mistaken for a pre-mirrored pair.
_MIRROR_MATCH_TOL = 1e-5


@dataclass
class AeroRequest:
    """A single aero-solve request.

    Attributes:
        version: Monotonic id; the result inherits it for staleness checks.
        yaml_path: Program to load.
        overrides: Param overlay applied via ``CADProgram.with_params``.
        text: Unsaved buffer to solve against instead of the file on disk, or
            ``None`` to load ``yaml_path`` from disk (same convention as
            :class:`~torchcad.gui.mesher.MeshRequest`).
        solver: One of :data:`SOLVERS`.
        shape_name: Output-shape name (passed to ``prog.get_shape``).
        velocity: Freestream speed [m/s].
        alpha_deg: Angle of attack [deg].
        beta_deg: Sideslip angle [deg]. Drives the lateral coefficients
            (CY/Cl/Cn) of a normal solve and the beta stability derivatives.
        n_span: Spanwise panel count.
        n_chord: Chordwise panel count — required for VLM, ignored for LL.
        stability: When True, run ``stability_derivatives`` (returning a
            ``StabilityResult``) instead of a single force solve.
        x_cg: Center-of-gravity x-location for the static margin, or ``None``
            to skip it. Only consulted when ``stability`` is True.
    """

    version: int
    yaml_path: Path
    overrides: dict[str, float]
    text: str | None
    solver: str
    shape_name: str
    velocity: float
    alpha_deg: float
    beta_deg: float
    n_span: int
    n_chord: int
    stability: bool
    x_cg: float | None


@dataclass
class AeroResultMsg:
    """An aero-solve result for one request.

    Attributes:
        version: Source request version.
        solver: Source request solver (echo, lets the caller route the result).
        shape_name: Source request shape name (echo, for status display).
        stability: Echo of the request's ``stability`` flag. A stability result
            (``StabilityResult``) is numbers-only — it has no
            ``add_to_plotter`` and no pressure overlay, so the caller renders a
            text readout instead of a geometry overlay.
        result: The result object (``VLMResult`` / ``LiftingLineResult`` for a
            force solve, ``StabilityResult`` when ``stability``) on success, or
            ``None`` on error.
        error: Error message, or ``None`` on success.
        build_ms: Wall-clock duration of the solve in milliseconds.
    """

    version: int
    solver: str
    shape_name: str
    stability: bool
    result: Any | None
    error: str | None
    build_ms: float


def _infer_assembly_symmetry(wings: dict[str, Any]) -> list[bool]:
    """Choose which exported wing surfaces still need an XZ-plane mirror.

    A one-sided export is mirrored as before, unless its sampled world-space
    aerodynamic geometry is already present in another export reflected across
    global y=0. A surface that lies on y=0 is likewise already its own mirror.
    Wings built with ``symmetric=True`` are full-span by construction and never
    receive an additional solver mirror.
    """
    import torch

    from torchcad.extralib.aero import camber_grid

    wing_list = list(wings.values())
    symmetric = [not wing.wing_symmetric for wing in wing_list]

    # camber_grid combines _sample_sections with wing_root_frame, giving sparse
    # world-space points in the same coordinates the assembly solver panelizes.
    grids = [
        camber_grid(wing, n_span=4, n_chord=2, spacing="linear")
        if needs_mirror
        else None
        for wing, needs_mirror in zip(wing_list, symmetric)
    ]

    def is_y_mirror(grid_a, grid_b) -> bool:
        if grid_a.shape != grid_b.shape:
            return False
        reflected = grid_a.clone()
        reflected[..., 1] = -reflected[..., 1]

        # Compare point clouds rather than relying on span/chord traversal order;
        # mirrored exports may describe the same stations in opposite directions.
        a = reflected.reshape(reflected.shape[0], -1, 3)
        b = grid_b.reshape(grid_b.shape[0], -1, 3)
        distances = torch.cdist(a, b)
        max_nearest = torch.maximum(
            distances.amin(dim=-1).amax(), distances.amin(dim=-2).amax()
        )
        return bool(max_nearest <= _MIRROR_MATCH_TOL)

    # A centered surface (for example a vertical center fin) is its own mirror;
    # adding a second copy would create coincident panels even without a partner.
    for i, grid in enumerate(grids):
        if symmetric[i] and is_y_mirror(grid, grid):
            symmetric[i] = False

    # Match distinct exports once. Unpaired odd surfaces retain the historical
    # one-sided behavior and are mirrored by the assembly solver.
    for i, grid_i in enumerate(grids):
        if not symmetric[i]:
            continue
        for j in range(i + 1, len(grids)):
            if symmetric[j] and is_y_mirror(grid_i, grids[j]):
                symmetric[i] = symmetric[j] = False
                break

    return symmetric


def _solve_assembly(prog, request: AeroRequest) -> Any:
    """Solve every wing-bearing export as one coupled multi-surface system.

    Per-surface symmetry is derived from each wing's own ``symmetric`` flag and
    the geometry of all wing-bearing exports. A lone one-sided wing is mirrored
    to full span, while both members of an already-exported mirror pair are left
    unchanged to avoid coincident panels.
    """
    from torchcad.extralib.aero import (
        collect_wing_shapes,
        solve_assembly_lifting_line,
        solve_assembly_nonlinear_lifting_line,
        solve_assembly_vlm,
    )

    wings = collect_wing_shapes(prog)
    symmetric = _infer_assembly_symmetry(wings)

    if request.solver == SOLVER_VLM:
        return solve_assembly_vlm(
            prog,
            velocity=request.velocity,
            alpha_deg=request.alpha_deg,
            beta_deg=request.beta_deg,
            n_span=request.n_span,
            n_chord=request.n_chord,
            symmetric=symmetric,
        )
    if request.solver == SOLVER_LL_LINEAR:
        return solve_assembly_lifting_line(
            prog,
            velocity=request.velocity,
            alpha_deg=request.alpha_deg,
            n_span=request.n_span,
            symmetric=symmetric,
        )
    if request.solver == SOLVER_LL_NONLINEAR:
        return solve_assembly_nonlinear_lifting_line(
            prog,
            velocity=request.velocity,
            alpha_deg=request.alpha_deg,
            n_span=request.n_span,
            symmetric=symmetric,
        )
    raise ValueError(f"Unknown solver {request.solver!r}; expected one of {SOLVERS!r}.")


# Map the GUI solver strings onto the ``solver=`` argument of
# ``stability_derivatives`` (which itself is solver-agnostic and assembles
# internally). The GUI solver combo selects the underlying method; the Stability
# toggle is the orthogonal axis that routes here.
_STABILITY_SOLVER = {
    SOLVER_VLM: "vlm",
    SOLVER_LL_LINEAR: "ll",
    SOLVER_LL_NONLINEAR: "nll",
}


def _solve_stability(prog, request: AeroRequest) -> Any:
    """Run ``stability_derivatives`` for the picked body or coupled assembly.

    ``stability_derivatives`` always assembles its ``source`` internally. The two
    body choices mirror the two non-stability solve paths so the geometry (and
    the numbers) match between modes:

    * Coupled assembly: pass the whole program with the same mirror-pair-aware
      inference as :func:`_solve_assembly`.
    * Single body: pass a one-entry ``{name: shape}`` with ``symmetric=False``,
      i.e. no extra mirror. The assembler's base grid is exactly
      ``camber_grid(shape)`` -- the same call :func:`solve_wing_vlm` makes -- so
      a single wing is solved as modeled (a one-sided wing stays one-sided),
      matching the non-stability single-body solve instead of doubling it.
    """
    from torchcad.extralib.aero import collect_wing_shapes, stability_derivatives

    if request.shape_name == ASSEMBLY_BODY:
        wings = collect_wing_shapes(prog)
        source: Any = prog
        symmetric = _infer_assembly_symmetry(wings)
    else:
        shape = prog.get_shape(request.shape_name)
        source = {request.shape_name: shape}
        symmetric = [False]

    return stability_derivatives(
        source,
        velocity=request.velocity,
        alpha_deg=request.alpha_deg,
        beta_deg=request.beta_deg,
        solver=_STABILITY_SOLVER[request.solver],
        x_cg=request.x_cg,
        n_span=request.n_span,
        n_chord=request.n_chord,
        symmetric=symmetric,
    )


def _solve(request: AeroRequest) -> Any:
    """Build the program, fetch the shape, dispatch to the matching solver."""
    if request.text is not None:
        prog = load_program_from_text(
            request.text, request.yaml_path, request.overrides
        )
    else:
        prog = load_program(request.yaml_path, request.overrides)

    if request.stability:
        return _solve_stability(prog, request)

    if request.shape_name == ASSEMBLY_BODY:
        return _solve_assembly(prog, request)

    shape = prog.get_shape(request.shape_name)

    if request.solver == SOLVER_VLM:
        from torchcad.extralib.aero import solve_wing_vlm

        return solve_wing_vlm(
            shape,
            velocity=request.velocity,
            alpha_deg=request.alpha_deg,
            beta_deg=request.beta_deg,
            n_span=request.n_span,
            n_chord=request.n_chord,
        )
    if request.solver == SOLVER_LL_LINEAR:
        from torchcad.extralib.aero import solve_wing_lifting_line

        return solve_wing_lifting_line(
            shape,
            velocity=request.velocity,
            alpha_deg=request.alpha_deg,
            n_span=request.n_span,
        )
    if request.solver == SOLVER_LL_NONLINEAR:
        from torchcad.extralib.aero import solve_wing_nonlinear_lifting_line

        return solve_wing_nonlinear_lifting_line(
            shape,
            velocity=request.velocity,
            alpha_deg=request.alpha_deg,
            n_span=request.n_span,
        )
    raise ValueError(f"Unknown solver {request.solver!r}; expected one of {SOLVERS!r}.")


class AeroWorker:
    """Single-threaded, latest-wins aero-solve worker."""

    def __init__(self) -> None:
        self._latest: AeroRequest | None = None
        self._version = 0
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self.results: queue.Queue[AeroResultMsg] = queue.Queue()
        self._thread = threading.Thread(
            target=self._run, name="torchcad-aero", daemon=True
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
        solver: str,
        shape_name: str,
        velocity: float,
        alpha_deg: float,
        beta_deg: float,
        n_span: int,
        n_chord: int,
        stability: bool,
        x_cg: float | None,
    ) -> int:
        """Queue an aero solve, superseding any pending request.

        Args:
            yaml_path: Program to solve.
            overrides: Param overlay.
            text: Unsaved buffer to solve against, or ``None`` to load
                ``yaml_path`` from disk.
            solver: One of :data:`SOLVERS`.
            shape_name: Output-shape name (e.g. ``"wing"``).
            velocity, alpha_deg, beta_deg, n_span, n_chord: Solver inputs
                (``n_chord`` is ignored for the lifting-line solvers).
            stability: Run ``stability_derivatives`` instead of a force solve.
            x_cg: Center-of-gravity x for the static margin (stability only), or
                ``None`` to skip it.

        Returns:
            The version assigned to this request.
        """
        with self._lock:
            self._version += 1
            version = self._version
            self._latest = AeroRequest(
                version=version,
                yaml_path=Path(yaml_path),
                overrides=dict(overrides),
                text=text,
                solver=solver,
                shape_name=shape_name,
                velocity=float(velocity),
                alpha_deg=float(alpha_deg),
                beta_deg=float(beta_deg),
                n_span=int(n_span),
                n_chord=int(n_chord),
                stability=bool(stability),
                x_cg=None if x_cg is None else float(x_cg),
            )
        self._wake.set()
        return version

    def _take(self) -> AeroRequest | None:
        with self._lock:
            request = self._latest
            self._latest = None
            return request

    def _superseded(self, request: AeroRequest) -> bool:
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

    def _process(self, request: AeroRequest) -> None:
        if self._superseded(request):
            return
        start = time.perf_counter()
        try:
            result = _solve(request)
        except Exception as exc:
            elapsed = (time.perf_counter() - start) * 1e3
            self.results.put(
                AeroResultMsg(
                    version=request.version,
                    solver=request.solver,
                    shape_name=request.shape_name,
                    stability=request.stability,
                    result=None,
                    error=f"{type(exc).__name__}: {exc}",
                    build_ms=elapsed,
                )
            )
            return
        elapsed = (time.perf_counter() - start) * 1e3
        self.results.put(
            AeroResultMsg(
                version=request.version,
                solver=request.solver,
                shape_name=request.shape_name,
                stability=request.stability,
                result=result,
                error=None,
                build_ms=elapsed,
            )
        )
