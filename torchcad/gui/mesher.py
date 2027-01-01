"""Background meshing worker for the TorchCAD interactive GUI.

A latest-wins worker meshes one request at a time and produces results on a
queue. Each request is meshed in one or two passes: an optional cheap
``"preview"`` (see :func:`preview_resolution`), then the ``"final"`` pass at
the requested resolution, via the ``sparse-dmc`` backend.

A request in ``"points"`` display mode runs the same passes but samples a
surface point cloud (``prog.point_cloud``) instead of meshing; no mesh is built.
A request in ``"feature"`` mode runs the sharp mesher (labels) in one pass; its
preview is the DMC mesh of the sharp mesher's own extraction.

The actual meshing runs in a persistent ``spawn`` **subprocess**, not a thread.
A single ``prog.mesh(mesher="sparse-dmc")`` call is atomic and uninterruptible
from Python, so the only way to truly cancel an in-flight mesh when the user
switches YAML is to ``terminate()`` the process running it. A manager thread
owns the child: it forwards the child's per-pass results to ``results``, and the
instant a newer request arrives it kills and respawns the child — cancelling the
whole load + SDF eval + contour pipeline at once. The child is reused while idle,
so only a mid-pass switch pays the ~1-3 s cold start of re-importing torch.

Requests and results carry a monotonic ``version``. The consumer (the GUI main
thread) applies only results whose version matches the latest submitted request,
so a slow fine pass from a superseded edit can never clobber a newer preview.

All pyvista / OpenGL calls happen on the main thread; this module (and its child
process) only compute vertex/face arrays and hand them back as NumPy. The child
imports no Qt/pyvista — ``torchcad.gui.__init__`` is lazy so importing this
module stays headless.
"""

import atexit
import multiprocessing as mp
import os
import queue
import threading
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import yaml

# Bodies map: body name -> (vertices [V, 3] float, faces [F, 3] int). In points
# mode the vertices are the surface samples and faces is an empty [0, 3] array,
# so face-based consumers (export, measure) skip the body naturally.
Bodies = dict[str, "tuple[np.ndarray, np.ndarray]"]

# Normals map (points mode only): body name -> unit outward normals [N, 3].
Normals = dict[str, np.ndarray]

# Display modes a request can carry.
MODE_MESH = "mesh"
MODE_POINTS = "points"
MODE_FEATURE = "feature"  # the sharp mesher, as prog.feature_mesh (labels)
MODES = (MODE_MESH, MODE_POINTS, MODE_FEATURE)
# Default resolution per display mode; the sharp mesher (Feature mesh) is slow at the fine levels.
DEFAULT_RES = {MODE_MESH: 256, MODE_POINTS: 256, MODE_FEATURE: 64}


def preview_resolution(mode: str, resolution: int, preview: bool) -> int | None:
    """The resolution of the cheap pass before the final one, or None for no such pass.

    With preview, Mesh and Points first run a pass at max(32, resolution // 8), none at or below 64. Feature mesh
    has no extra pass: its preview is the DMC mesh of its own extraction.

    Args:
        mode: Display mode.
        resolution: The final resolution.
        preview: Whether to show a preview first.

    Returns:
        The preview resolution, or None.
    """
    if preview and mode != MODE_FEATURE and resolution > 64:
        return max(32, resolution // 8)
    return None


# sparse-dmc requires power-of-two resolutions. The GUI meshes on CPU or CUDA, so the
# cap is only a sanity ceiling for the (user-selected) fine pass — the MPS
# coordinate-key limit in sparsedmc/core.py does not apply here.
_MIN_RES = 16
_MAX_RES = 1024


def _device() -> str:
    """Device of the loaded programs: TORCHCAD_GUI_DEVICE if set, else cuda when there is one (Solve then runs the
    compiled fields), else cpu (never MPS: sparse-dmc faces are broken there)."""
    import torch

    return os.environ.get("TORCHCAD_GUI_DEVICE") or (
        "cuda" if torch.cuda.is_available() else "cpu"
    )


# How often the manager thread polls the child's result queue. This is also the
# worst-case latency to notice a supersede and kill an in-flight mesh, so keep
# it small enough to feel instant.
_POLL_S = 0.05

# Warnings raised in the child are forwarded to the GUI only when they are
# UserWarnings raised from torchcad code (e.g. OrphanShapeWarning,
# ClippingWarning), so third-party Deprecation/FutureWarnings stay out.
_TORCHCAD_DIR = str(Path(__file__).resolve().parents[1]) + os.sep


def _snap_pow2(value: int) -> int:
    """Snap ``value`` to the nearest power of two within the allowed range.

    Args:
        value: Desired grid resolution.

    Returns:
        A power-of-two resolution in ``[_MIN_RES, _MAX_RES]``.
    """
    value = max(_MIN_RES, min(_MAX_RES, int(value)))
    lower = 1 << (value.bit_length() - 1)
    upper = lower << 1
    snapped = lower if (value - lower) < (upper - value) else upper
    return max(_MIN_RES, min(_MAX_RES, snapped))


@dataclass
class FeatureLabels:
    """The labels of one feature-meshed body as NumPy (see torchcad.sharp.labels.Labels).

    Triangle i of the body's faces has face tri_face[i].

    Attributes:
        tri_face: Face per triangle (T,).
        face_names: Tap path per face; a blend sub-face is "blend|fa|fb".
        face_kinds: Kind per face (flat, axial, freeform, a primitive type, blend sub-face, fillet, ...).
        face_parent: Per face the blend face of a blend sub-face, else -1 (F,).
        seg: Curve segments (S, 2), ordered along each curve.
        seg_curve: Curve per segment (S,).
        curve_faces: The two faces of each curve (K, 2).
        curve_smooth: Per curve whether it is a tangent seam (K,).
        corners: Corner node ids (C,).
        normals: Unit SDF gradient per vertex (V, 3), for smooth shading.
    """

    tri_face: np.ndarray
    face_names: list[str]
    face_kinds: list[str]
    face_parent: np.ndarray
    seg: np.ndarray
    seg_curve: np.ndarray
    curve_faces: np.ndarray
    curve_smooth: np.ndarray
    corners: np.ndarray
    normals: np.ndarray


@dataclass
class MeshRequest:
    """A single rebuild request.

    Attributes:
        version: Monotonic id; results inherit it for staleness checks.
        yaml_path: Program to load.
        resolution: Resolution of the final pass (snapped to a power of two).
        overrides: Param overlay applied via ``CADProgram.with_params``.
        text: Unsaved buffer to mesh instead of the file on disk (live edit), or
            ``None`` to load ``yaml_path`` from disk.
        mode: ``"mesh"`` to mesh, ``"points"`` to sample a surface point
            cloud instead (no mesh is built), or ``"feature"`` for the sharp
            mesher with labels.
        preview: Send a cheap ``"preview"`` pass first (see
            :func:`preview_resolution`).
    """

    version: int
    yaml_path: Path
    resolution: int
    overrides: dict[str, float]
    text: str | None = None
    mode: str = MODE_MESH
    preview: bool = False


@dataclass
class MeshResultMsg:
    """A meshing result for one pass of one request.

    Attributes:
        version: Source request version.
        pass_name: ``"preview"`` or ``"final"``.
        bodies: Body name -> (vertices, faces), or ``None`` on error. In points
            mode the vertices are the samples and faces are empty.
        error: Error message, or ``None`` on success.
        build_ms: Wall-clock duration of this pass.
        normals: Body name -> sample normals in points mode, else ``None``.
        spacing: Sample spacing of this pass in points mode, else ``None``.
        labels: Body name -> its labels on a feature pass, else ``None``.
        warnings: TorchCAD warnings first raised during this pass (or the load
            before it); each message is sent once per request.
    """

    version: int
    pass_name: str
    bodies: Bodies | None
    error: str | None
    build_ms: float
    normals: Normals | None = None
    spacing: float | None = None
    labels: "dict[str, FeatureLabels] | None" = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class _Done:
    """Internal sentinel the child pushes after a request's last pass.

    Lives only on the child -> manager queue; the manager consumes it and never
    forwards it to ``MeshWorker.results``, which carries ``MeshResultMsg`` only.

    Attributes:
        version: The request version that just finished (all passes emitted).
    """

    version: int


def _mesh_result_to_numpy(mesh_result) -> "tuple[np.ndarray, np.ndarray]":
    """Convert a single-body ``MeshResult`` to NumPy vertex/face arrays."""
    verts = mesh_result.vertices[0].detach().cpu().numpy()
    faces = mesh_result.faces[0].detach().cpu().numpy().astype(np.int64)
    return verts, faces


def _to_bodies(result) -> Bodies:
    """Normalize ``prog.mesh()`` output (single body or dict) to a Bodies map."""
    if isinstance(result, dict):
        return {name: _mesh_result_to_numpy(mr) for name, mr in result.items()}
    return {"body": _mesh_result_to_numpy(result)}


def _point_cloud_to_numpy(cloud) -> "tuple[np.ndarray, np.ndarray]":
    """Convert a single-body ``PointCloudResult`` to NumPy points/normals."""
    points = cloud.points[0].detach().cpu().numpy()
    normals = cloud.normals[0].detach().cpu().numpy()
    return points, normals


def _point_cloud_to_bodies(result) -> "tuple[Bodies, Normals, float | None]":
    """Normalize ``prog.point_cloud()`` output to Bodies, normals and spacing.

    Each body gets an empty ``[0, 3]`` face array so the Bodies shape matches
    the mesh path. Single-body output is keyed ``"body"`` like ``_to_bodies``.
    All bodies share one sampling grid, so a single spacing is returned
    (``None`` when there are no bodies).
    """
    clouds = result if isinstance(result, dict) else {"body": result}
    bodies: Bodies = {}
    normals: Normals = {}
    spacing: float | None = None
    for name, cloud in clouds.items():
        points, body_normals = _point_cloud_to_numpy(cloud)
        bodies[name] = (points, np.zeros((0, 3), dtype=np.int64))
        normals[name] = body_normals
        spacing = float(cloud.spacing)
    return bodies, normals, spacing


def load_program(yaml_path: Path, overrides: dict[str, float]):
    """Load a YAML program on CUDA when there is one, else CPU, and apply param overrides.

    Loading is done once per edit and reused for the preview and the final pass,
    so the YAML is parsed only once. Never MPS (sparse-dmc faces are broken
    there), see :func:`_device`.

    Args:
        yaml_path: Path to a TorchCAD YAML program.
        overrides: Param overlay; only keys present in the program are applied.

    Returns:
        A ready-to-mesh ``CADProgram``.
    """
    from torchcad.program import CADProgram

    prog = CADProgram.load_from_yaml(yaml_path, device=_device())
    return _apply_overrides(prog, overrides)


def load_program_from_text(text: str, yaml_path: Path, overrides: dict[str, float]):
    """Build a program from an unsaved YAML buffer (live edit).

    Mirrors :func:`load_program` / ``CADProgram.load_from_yaml`` but parses an
    in-memory string instead of reading the file, so the preview can track edits
    before they are saved. ``yaml_path`` is still passed to ``CADProgram`` so a
    neural primitive's relative asset paths resolve against the file's directory.

    Args:
        text: Raw YAML buffer contents.
        yaml_path: Path the buffer belongs to (for relative asset resolution).
        overrides: Param overlay; only keys present in the program are applied.

    Returns:
        A ready-to-mesh ``CADProgram``.
    """
    from torchcad.loader import _eval_binding_derived, _extract_binding_params
    from torchcad.program import CADProgram

    config = yaml.safe_load(text) or {}
    params = dict(config.get("params", {}) or {})
    params = {**params, **_extract_binding_params(config)}
    params = _eval_binding_derived(config, params)
    prog = CADProgram(config, params, yaml_path=Path(yaml_path), device=_device())
    return _apply_overrides(prog, overrides)


def _apply_overrides(prog, overrides: dict[str, float]):
    """Apply a param overlay to ``prog`` (only keys it declares)."""
    if overrides:
        known = getattr(prog, "params", None) or {}
        applicable = {k: float(v) for k, v in overrides.items() if k in known}
        if applicable:
            prog = prog.with_params(**applicable)
    return prog


def mesh_program(prog, resolution: int) -> Bodies:
    """Mesh an already-loaded program at a power-of-two resolution.

    Args:
        prog: A ``CADProgram`` from :func:`load_program`.
        resolution: Grid resolution; snapped to a power of two for sparse-dmc.

    Returns:
        Body name -> (vertices, faces) for every output body.
    """
    prog.resolution = _snap_pow2(resolution)
    # No torch.no_grad() here: sparse-dmc and the neural-shape gradient probe
    # both need autograd enabled. Wrapping the
    # mesh in no_grad makes neural shapes fail to build ("Model blocks gradient
    # computation").
    result = prog.mesh(mesher="sparse-dmc")
    return _to_bodies(result)


def point_cloud_program(
    prog, resolution: int
) -> "tuple[Bodies, Normals, float | None]":
    """Sample a surface point cloud of a loaded program (no meshing).

    Uses the same power-of-two snap as :func:`mesh_program`, so a resolution
    means the same grid density in both modes.

    Args:
        prog: A ``CADProgram`` from :func:`load_program`.
        resolution: Grid resolution; snapped to a power of two.

    Returns:
        (bodies, normals, spacing): body name -> (points, empty faces), body
        name -> unit outward normals, and the sample spacing.
    """
    # No torch.no_grad() here, for the same reason as mesh_program (neural
    # shapes need autograd enabled to build).
    result = prog.point_cloud(resolution=_snap_pow2(resolution))
    return _point_cloud_to_bodies(result)


def face_kinds(prog64, body: str | None, names: list[str], device) -> list[str]:
    """The kind of each face: its face field (flat, axial, freeform, ...), else its primitive type. A name with "|"
    is a "fillet" (a round edge or corner) or a "blend sub-face".

    Args:
        prog64: The program, float64 params.
        body: The body (None for a single-body program).
        names: Face names from the labels.
        device: The program's device.

    Returns:
        One kind per name.
    """
    import torch

    from torchcad.compiler import taps
    from torchcad.sharp.faces import faces_in

    with taps.record(prog64) as recorder:
        prog64.get_shape(body)(torch.zeros(1, 3, dtype=torch.float64, device=device))
    table = taps.NodeTable(recorder.nodes)
    # labels show a face without the fillets on its path (taps.face_name)
    nodes = {taps.face_name(table, p): table.nodes[p] for p in faces_in(table, None)}
    kinds = []
    for name in names:
        node = nodes.get(name)
        if node is not None and node.face == "fillet":
            kinds.append("fillet")
        elif "|" in name:
            kinds.append("blend sub-face")
        elif node is None:
            kinds.append("face")
        else:
            kinds.append(node.face or node.kind or "face")
    return kinds


def field_normals(prog64, body: str | None, verts: np.ndarray, device) -> np.ndarray:
    """Unit SDF gradients of one body at its vertices: one field evaluation with autograd.

    Args:
        prog64: The program, float64 params.
        body: Output name, or None for a single-body program.
        verts: (V, 3) vertices.
        device: The program's device.

    Returns:
        (V, 3) unit normals (zero where the gradient vanishes).
    """
    import torch

    shape = prog64.get_shape(body)
    with torch.inference_mode(False), torch.enable_grad():
        points = torch.tensor(verts, dtype=torch.float64, device=device)
        points = points.unsqueeze(0).requires_grad_(True)
        (grad,) = torch.autograd.grad(shape(points).sum(), points)
    grad = grad[0].detach().cpu().numpy()
    return grad / np.maximum(np.linalg.norm(grad, axis=1, keepdims=True), 1e-30)


def _body_key(body: str | None) -> str:
    """The Bodies key of a body: its name, "body" for a single-body program."""
    return "body" if body is None else body


def dmc_bodies(ext) -> Bodies:
    """The DMC mesh of each body's first design in a sharp extraction, its vertices on the surface.

    Args:
        ext: A torchcad.sharp.extract.Extraction.

    Returns:
        Body name -> (vertices, faces).
    """
    import torch

    points = ext.projected.detach().cpu()
    triangles = ext.triangles.cpu()
    slot = ext.slot.cpu()
    bodies: Bodies = {}
    for s, (k, design) in enumerate(ext.slots.pairs):
        if design != 0:
            continue
        keep = slot == s
        new_id = torch.cumsum(keep, 0) - 1
        tri = new_id[triangles[keep[triangles[:, 0]]]]
        bodies[_body_key(ext.slots.bodies[k])] = (points[keep].numpy(), tri.numpy())
    return bodies


def feature_program(
    prog, resolution: int, on_preview=None
) -> "tuple[Bodies, dict[str, FeatureLabels]]":
    """Feature-mesh the rendered bodies of a loaded program, as ``prog.feature_mesh`` does, in one batched run.

    The extraction runs first so that its DMC mesh can go to on_preview; the sharp mesher then goes on from it.

    Args:
        prog: A ``CADProgram`` from :func:`load_program`.
        resolution: Grid resolution; snapped to a power of two.
        on_preview: Called with the DMC meshes (body name -> (vertices, faces)), or None.

    Returns:
        (bodies, labels): body name -> (vertices, faces) of its first design, as for :func:`mesh_program`, and body
        name -> its labels.
    """
    import torch

    from torchcad.sharp.config import Config
    from torchcad.sharp.extract import extract
    from torchcad.sharp.faces import with_float_params
    from torchcad.sharp.feature import feature_meshes

    res = _snap_pow2(resolution)
    names: list[str | None] = [*prog.render_names] if prog.is_multi_body else [None]
    prog64 = with_float_params(prog, torch.float64)
    config = Config()
    with torch.inference_mode(False):  # the solves use autograd
        ext = extract(prog64, names, res)
    if on_preview is not None:
        on_preview(dmc_bodies(ext))
    results = feature_meshes(prog64, names, res, None, config, ext)
    device = ext.vertices.device
    bodies: Bodies = {}
    labels: dict[str, FeatureLabels] = {}
    for body, result in results.items():
        name = _body_key(body)
        bodies[name] = _mesh_result_to_numpy(result)
        one = result.labels[0]
        labels[name] = FeatureLabels(
            tri_face=one.tri_face.cpu().numpy(),
            face_names=list(one.face_names),
            face_kinds=face_kinds(prog64, body, one.face_names, device),
            face_parent=one.face_parent.cpu().numpy(),
            seg=one.seg.cpu().numpy(),
            seg_curve=one.seg_curve.cpu().numpy(),
            curve_faces=one.curve_faces.cpu().numpy(),
            curve_smooth=one.curve_smooth.cpu().numpy(),
            corners=one.corners.cpu().numpy(),
            normals=field_normals(prog64, body, bodies[name][0], device),
        )
    return bodies, labels


def build_and_mesh(
    yaml_path: Path, resolution: int, overrides: dict[str, float]
) -> Bodies:
    """Load, override, and mesh a YAML program in one call (used by tests)."""
    return mesh_program(load_program(yaml_path, overrides), resolution)


def _compute_passes(request: MeshRequest) -> "list[tuple[str, int]]":
    """The (pass_name, resolution) passes of a request: maybe a ``"preview"``, then the ``"final"`` one."""
    final = [("final", request.resolution)]
    low = preview_resolution(request.mode, request.resolution, request.preview)
    return final if low is None else [("preview", low), *final]


def _new_warnings(caught: list, sent: set[str]) -> list[str]:
    """Messages of torchcad UserWarnings in ``caught`` not yet in ``sent``.

    Adds the returned messages to ``sent`` and empties ``caught``.
    """
    new = []
    for record in caught:
        message = str(record.message)
        if (
            issubclass(record.category, UserWarning)
            and record.filename.startswith(_TORCHCAD_DIR)
            and message not in sent
        ):
            sent.add(message)
            new.append(message)
    caught.clear()
    return new


def _new_warnings(caught: list, sent: set[str]) -> list[str]:
    """Messages of torchcad UserWarnings in ``caught`` not yet in ``sent``.

    Adds the returned messages to ``sent`` and empties ``caught``.
    """
    new = []
    for record in caught:
        message = str(record.message)
        if (
            issubclass(record.category, UserWarning)
            and record.filename.startswith(_TORCHCAD_DIR)
            and message not in sent
        ):
            sent.add(message)
            new.append(message)
    caught.clear()
    return new


def _process_request_in_child(request: MeshRequest, res_q) -> None:
    """Mesh one request, emitting a ``MeshResultMsg`` per pass then a ``_Done``.

    Runs in the child process. A load/parse failure emits a single error message
    (so the GUI keeps the last good mesh and clears its spinner); a per-pass mesh
    failure emits an error for that pass and stops. ``_Done`` is always emitted
    last so the manager knows the child is idle and can be kept warm.

    Warnings raised during load and meshing are recorded and sent with the
    pass results (see :func:`_new_warnings`) instead of printed to stderr.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _mesh_passes_in_child(request, res_q, caught)


def _mesh_passes_in_child(request: MeshRequest, res_q, caught: list) -> None:
    """Body of :func:`_process_request_in_child`; ``caught`` collects warnings."""
    sent: set[str] = set()
    try:
        if request.text is not None:
            prog = load_program_from_text(
                request.text, request.yaml_path, request.overrides
            )
        else:
            prog = load_program(request.yaml_path, request.overrides)
    except Exception as exc:  # parse/build failure — keep the last good mesh
        res_q.put(
            MeshResultMsg(
                request.version, "final", None, f"{type(exc).__name__}: {exc}", 0.0
            )
        )
        res_q.put(_Done(request.version))
        return

    points_mode = request.mode == MODE_POINTS
    for pass_name, res in _compute_passes(request):
        start = time.perf_counter()
        normals = spacing = labels = None
        try:
            if points_mode:
                bodies, normals, spacing = point_cloud_program(prog, res)
            elif request.mode == MODE_FEATURE:

                def send_preview(dmc: Bodies, start=start) -> None:
                    elapsed = (time.perf_counter() - start) * 1e3
                    res_q.put(
                        MeshResultMsg(
                            request.version,
                            "preview",
                            dmc,
                            None,
                            elapsed,
                            warnings=_new_warnings(caught, sent),
                        )
                    )

                on_preview = send_preview if request.preview else None
                bodies, labels = feature_program(prog, res, on_preview)
            else:
                bodies = mesh_program(prog, res)
        except Exception as exc:
            elapsed = (time.perf_counter() - start) * 1e3
            res_q.put(
                MeshResultMsg(
                    request.version,
                    pass_name,
                    None,
                    f"{type(exc).__name__}: {exc}",
                    elapsed,
                )
            )
            res_q.put(_Done(request.version))
            return
        elapsed = (time.perf_counter() - start) * 1e3
        res_q.put(
            MeshResultMsg(
                request.version,
                pass_name,
                bodies,
                None,
                elapsed,
                normals,
                spacing,
                labels,
                _new_warnings(caught, sent),
            )
        )
    res_q.put(_Done(request.version))


def _mesh_child_main(req_q, res_q) -> None:
    """Entry point for the meshing subprocess: mesh requests until told to stop.

    Blocks on ``req_q`` for a :class:`MeshRequest`, meshes it (streaming results
    to ``res_q``), and loops. A ``None`` request is the shutdown sentinel. The
    parent cancels an in-flight mesh by ``terminate()``-ing this process, so no
    supersede check is needed here.

    Imports only the numpy/torch compute path (via ``load_program`` /
    ``mesh_program``) — never Qt or pyvista.
    """
    while True:
        try:
            request = req_q.get()
        except (EOFError, OSError):
            return  # parent went away
        if request is None:
            return
        _process_request_in_child(request, res_q)


class MeshWorker:
    """Latest-wins meshing worker that meshes in a kill-on-switch subprocess.

    Public surface is unchanged from the previous thread-only worker
    (``start`` / ``stop`` / ``submit`` -> version / ``results`` queue /
    ``latest_version``), so the GUI needs no changes. Internally a manager thread
    drives a persistent ``spawn`` child: it forwards the child's per-pass results
    and ``terminate()``s the child the moment a newer request arrives, truly
    cancelling the in-flight (otherwise uninterruptible) ``sparse-dmc`` mesh.
    """

    def __init__(self) -> None:
        self._latest: MeshRequest | None = None
        self._version = 0
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self.results: queue.Queue[MeshResultMsg] = queue.Queue()
        # spawn (not fork) so the child is a clean interpreter — fork would
        # inherit the parent's Qt/Metal/thread state and crash on macOS.
        self._ctx = mp.get_context("spawn")
        # Child handles are touched only by the manager thread, so no lock.
        self._child = None
        self._req_q = None
        self._res_q = None
        self._thread = threading.Thread(
            target=self._run, name="torchcad-mesher", daemon=True
        )

    def start(self) -> None:
        """Start the manager thread (the child is spawned on first request)."""
        # Belt-and-suspenders teardown: daemon=True already lets multiprocessing
        # terminate the child at interpreter exit, but a daemon manager thread is
        # killed without running its ``finally``, so kill the child here too.
        atexit.register(self._kill_child)
        self._thread.start()

    def stop(self) -> None:
        """Signal the worker to exit and tear down the child (does not block)."""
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
        resolution: int,
        overrides: dict[str, float],
        *,
        text: str | None = None,
        mode: str = MODE_MESH,
        preview: bool = False,
    ) -> int:
        """Queue a rebuild, superseding any pending request.

        Args:
            yaml_path: Program to mesh.
            resolution: Final-pass resolution.
            overrides: Param overlay.
            text: Unsaved buffer to mesh instead of the file on disk, or ``None``
                to load from disk.
            mode: ``"mesh"``, ``"points"`` (sample a point cloud instead) or
                ``"feature"`` (the sharp mesher with labels).
            preview: Send a cheap preview pass first.

        Returns:
            The version assigned to this request.
        """
        if mode not in MODES:
            raise ValueError(f"Unknown display mode {mode!r}. Use one of {MODES}.")
        with self._lock:
            self._version += 1
            version = self._version
            self._latest = MeshRequest(
                version,
                Path(yaml_path),
                resolution,
                dict(overrides),
                text,
                mode,
                preview,
            )
        self._wake.set()
        return version

    def _take(self) -> MeshRequest | None:
        with self._lock:
            request = self._latest
            self._latest = None
            return request

    def _superseded(self, request: MeshRequest) -> bool:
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
                    continue
                try:
                    self._dispatch(request)
                except Exception as exc:
                    # A dispatch failure (e.g. spawn/IPC error) must never kill
                    # the manager thread. Reset the child and surface the error
                    # so the GUI's building spinner clears, then keep serving.
                    self._kill_child()
                    self.results.put(
                        MeshResultMsg(
                            request.version,
                            "final",
                            None,
                            f"mesher error: {type(exc).__name__}: {exc}",
                            0.0,
                        )
                    )
        finally:
            self._kill_child()

    def _dispatch(self, request: MeshRequest) -> None:
        """Send one request to the child and forward its passes to ``results``.

        Returns when the child finishes the request (``_Done``), the request is
        superseded (child killed — the cancel), the worker is stopping, or the
        child dies. A surviving child is left idle and warm for the next request.
        """
        if self._child is None or not self._child.is_alive():
            self._spawn_child()
        self._req_q.put(request)
        while True:
            if self._stop.is_set():
                return
            if self._superseded(request):
                self._kill_child()  # cancel the in-flight mesh; respawn next time
                return
            try:
                msg = self._res_q.get(timeout=_POLL_S)
            except queue.Empty:
                if not self._child.is_alive():
                    # Child died without a _Done (segfault / OOM-kill): surface
                    # an error for this version so the spinner clears, then drop
                    # the dead child so the next request respawns.
                    self._child = None
                    self.results.put(
                        MeshResultMsg(
                            request.version,
                            "final",
                            None,
                            "meshing subprocess exited unexpectedly",
                            0.0,
                        )
                    )
                    return
                continue
            if isinstance(msg, _Done):
                return  # request complete; keep the child warm
            self.results.put(msg)

    def _spawn_child(self) -> None:
        """Spawn a fresh child with fresh queues (no stale-message leakage)."""
        self._req_q = self._ctx.Queue()
        self._res_q = self._ctx.Queue()
        self._child = self._ctx.Process(
            target=_mesh_child_main,
            args=(self._req_q, self._res_q),
            name="torchcad-mesher-child",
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
                    child.kill()  # SIGKILL fallback if terminate was ignored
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
            q.cancel_join_thread()  # we are discarding it — do not flush
            q.close()
        except Exception:
            pass
