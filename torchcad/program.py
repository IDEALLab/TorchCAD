"""
CADProgram - Main Entry Point for File-Based CAD Programs

The CADProgram class loads CAD definitions from YAML files and provides
a unified interface for mesh extraction and visualization.

Supports both single-body and multi-body output:
- Single body: `output: my_shape` -> returns tensor/tuple directly
- Multi body: `output: [shape1, shape2]` -> returns Dict[str, ...] keyed by name
"""

import copy
import functools
import importlib
import importlib.util
import threading
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from .core import Backend, Shape, build_hook, cache_hook
from .graph import graph_to_yaml, visualize_graph, yaml_to_graph
from .graph import save_graph as _save_graph
from .loader import (
    SHAPE_LOADERS,
    LoadContext,
    _eval_binding_derived,
    _eval_param_expr,
    _extract_binding_params,
    deep_copy_config,
    load_yaml,
    substitute_params,
    validate_config,
    validate_shapes,
)
from .measure.mass_report import MassReport
from .measure.materials import resolve_shape_density
from .measure.metrics import (
    _compute_surface_area_and_flux_from_mesh,
    _compute_surface_area_from_mesh,
    _compute_volume_from_mesh,
    _is_watertight,
)
from .measure.moments import (
    MASS_DATUM_PREFIX,
    MassDatum,
    MassOverride,
    Moments,
    mesh_moments_list,
    mesh_moments_soup,
    override_to_moments,
    parse_mass_properties,
)
from .mesh import (
    MeshResult,
    check_mesher_options,
    renamed_mesher_args,
)
from .utils import tensorify_control_points, tensorify_shape_def

if TYPE_CHECKING:
    from torch_geometric.data import Data

    from .constraints import Residual
    from .measure.intersection import (
        IntersectionPathResult,
        IntersectionResult,
        SequenceIntersectionResult,
    )
    from .measure.isocontour import IsocontourResult
    from .measure.overlap import OverlapIntegralResult, SweptOverlapSequenceResult
    from .measure.rasterize import RasterResult
    from .measure.raycast import RayHit
    from .measure.structural import SectionProperties
    from .mesh import MeshTimer
    from .render.field_slice import FieldSlice
    from .stdlib.curves import Curve2D
    from .transform.paths import BSplinePath


_HAS_AERO = importlib.util.find_spec("neuralfoil") is not None
"""Whether the [aero] optional extras are installed (gated on neuralfoil)."""


# Curve control points still tensorify through this shared helper (moved to
# torchcad.utils). Cable knot tensorization now runs inside the cable loaders.
_tensorify_cp = tensorify_control_points


def _tensorify_control_net(raw: list, batch_size: int, device=None) -> Tensor:
    """Convert nested list -> [B, 4, 4, 3] tensor, preserving gradients.

    After substitute_params, raw is [4][4][3] containing [B, 1] gradient
    tensors and plain floats.  torch.tensor() would detach all of them.
    A net of plain numbers only is one torch.tensor call (same float32 values
    as one torch.full per number; a trace records 1 op instead of ~70).
    """
    if not any(isinstance(val, Tensor) for u_row in raw for pt in u_row for val in pt):
        net = [[[float(val) for val in pt] for pt in u_row] for u_row in raw]
        return torch.tensor([net] * batch_size, device=device)
    rows_u = []
    for u_row in raw:
        rows_v = []
        for pt in u_row:
            cols = []
            for val in pt:
                if isinstance(val, Tensor):
                    cols.append(val)  # [B, 1]
                else:
                    cols.append(torch.full((batch_size, 1), float(val), device=device))
            rows_v.append(torch.cat(cols, dim=1))  # [B, 3]
        rows_u.append(torch.stack(rows_v, dim=1))  # [B, 4, 3]
    return torch.stack(rows_u, dim=1)  # [B, 4, 4, 3]


def output_colors_from_config(config: dict[str, Any]) -> dict[str, str]:
    """
    Resolve per-output-body ``color:`` render hints from a YAML config dict.

    Color lives on the shape definition; this maps it to output body names
    across all ``output`` forms (scalar, list, and the ``{body: shape_ref}``
    rename dict). Shapes without a ``color`` are omitted. Pure function over a
    config dict so non-program callers (e.g. the GUI) can share the logic.
    """
    shapes_config = config.get("shapes", {})
    output = config.get("output")
    if isinstance(output, dict):
        pairs = list(output.items())  # rename form: {body_name: shape_ref}
    elif isinstance(output, list):
        pairs = [(name, name) for name in output]
    elif output:
        pairs = [(output, output)]
    else:
        pairs = []
    colors: dict[str, str] = {}
    for body_name, shape_ref in pairs:
        sdef = shapes_config.get(shape_ref)
        if isinstance(sdef, dict) and sdef.get("color") is not None:
            colors[body_name] = sdef["color"]
    return colors


def shape_densities_from_config(config: dict[str, Any]) -> dict[str, float]:
    """
    Resolve per-shape ``density:``/``material:`` declarations to density (kg/m^3).

    Unlike :func:`output_colors_from_config`, this maps every named SHAPE
    NODE key in ``config['shapes']`` (not just output body names) — a mass
    override may sit on a part nested deep under transforms, not only at the
    top-level output. Shapes without a density/material are omitted. Pure
    function over a config dict (see :func:`torchcad.measure.materials.
    resolve_shape_density` for the resolution/validation logic).
    """
    shapes_config = config.get("shapes", {})
    densities: dict[str, float] = {}
    for name, sdef in shapes_config.items():
        if not isinstance(sdef, dict):
            continue
        density = resolve_shape_density(sdef)
        if density is not None:
            densities[name] = density
    return densities


def shape_mass_overrides_from_config(
    config: dict[str, Any], device=None
) -> dict[str, MassOverride]:
    """
    Resolve per-shape ``mass_properties:`` declarations to ``MassOverride`` objects.

    Maps every named SHAPE NODE key in ``config['shapes']`` that declares a
    ``mass_properties:`` block (any node, not just output bodies — same
    reasoning as :func:`shape_densities_from_config`). Values are validated
    and tensorized (see :func:`torchcad.measure.moments.parse_mass_properties`)
    but NOT yet converted to raw ``Moments`` — a ``cg``-omitted override needs
    the geometric CG, which is only known at measurement time (Phase 3). Pure
    function over a config dict.
    """
    shapes_config = config.get("shapes", {})
    batch_size = config.get("bounds", {}).get("batch_size", 1)
    overrides: dict[str, MassOverride] = {}
    for name, sdef in shapes_config.items():
        if not isinstance(sdef, dict):
            continue
        raw = sdef.get("mass_properties")
        if raw is not None:
            overrides[name] = parse_mass_properties(raw, batch_size, device=device)
    return overrides


def _namespace_import_mass_datums(shape: Shape, ns: str) -> None:
    """Rename un-namespaced ``MassDatum`` entries on an imported shape in place.

    Called at the single point where a sub-program's built shape enters the
    parent graph (:meth:`CADProgram._resolve_imports`). Without this, two
    different imported files that happen to declare an inner node with the
    same name (e.g. both call it ``body``) would carry colliding
    ``MassDatum.name`` values -- ``CADProgram.mass_properties()`` matches
    parts by ``datum.name``, not by the ``shape.datums`` dict key, so an
    un-namespaced name would either fail to match the namespaced part name
    (``ns.body``, from :func:`shape_densities_from_config` applied to the
    sub-program) or collide with another import's same-named part.

    Idempotent: a name that already carries the ``ns.`` prefix is left
    alone, so re-running this on a cached/reused sub-program (see the
    ``self._sub_programs`` reuse branch of ``_resolve_imports``) is safe.

    Args:
        shape: The sub-program's already-built output shape, about to be
            exposed to the parent as ``ns.<name>``. Mutated in place.
        ns: The import's namespace.
    """
    prefix = f"{ns}."
    for key, datum in list(shape.datums.items()):
        if isinstance(datum, MassDatum) and not datum.name.startswith(prefix):
            shape.datums[key] = MassDatum(f"{ns}.{datum.name}", datum.chain)


def import_spec(spec) -> tuple[str, dict]:
    """An `import:` entry's file and param overrides: a path, or {file: path, params: {...}}."""
    if isinstance(spec, str):
        return spec, {}
    return spec["file"], spec.get("params", {})


def _local_bounds_for_part(
    datum: MassDatum,
    xyz_min: tuple[float, float, float],
    xyz_max: tuple[float, float, float],
    batch_size: int,
    device,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Map the program's world bounds into a part's own local frame.

    A massive part's OWN geometry is authored in its local frame, which need
    not overlap the world bounds at all once posed (e.g. a unit sphere at
    the local origin, posed far away by an ancestor ``translate``) -- if it
    were meshed directly over the world bounds, the mesh would come back
    empty. Instead: take the 8 corners of the world bounding box, map each
    through the part's INVERSE resolved affine (``local = A⁻¹(world - t)``),
    and return the AABB of the result -- "which part of the part's own local
    frame corresponds to the program's region of interest".

    ``(A, t)`` are DETACHED before use: mesh bounds are discretization
    parameters, not something a pose-parameter gradient should flow
    through (this mirrors the existing convention that ``resolution``/
    ``xyz_min``/``xyz_max`` are plain Python floats, never tensors).

    For ``batch_size > 1``, each batch element may have a different pose, so
    the 8-corner AABB is taken over ALL batch elements too (a single,
    conservative box that covers every element's relevant local region --
    meshing itself only supports one shared bounding box per call).

    Args:
        datum: The part's ``MassDatum`` (declaring-node-local -> world).
        xyz_min: Program world bounds minimum corner.
        xyz_max: Program world bounds maximum corner.
        batch_size: Program batch size (for the identity/probe tensors).
        device: Program device.

    Returns:
        ``(local_min, local_max)``, each a ``(x, y, z)`` float tuple.
    """
    A, t = datum.resolve(batch_size, device)
    A = A.detach()
    t = t.detach()

    eye = (
        torch.eye(3, device=A.device, dtype=A.dtype)
        .unsqueeze(0)
        .expand(batch_size, 3, 3)
    )
    zero = torch.zeros(batch_size, 3, device=t.device, dtype=t.dtype)
    if torch.allclose(A, eye, atol=1e-9) and torch.allclose(t, zero, atol=1e-9):
        return xyz_min, xyz_max

    corners = torch.tensor(
        [
            [x, y, z]
            for x in (xyz_min[0], xyz_max[0])
            for y in (xyz_min[1], xyz_max[1])
            for z in (xyz_min[2], xyz_max[2])
        ],
        device=A.device,
        dtype=A.dtype,
    )  # [8, 3]

    try:
        A_inv = torch.linalg.inv(A)  # [B, 3, 3]
    except RuntimeError as exc:
        raise ValueError(
            f"mass_properties(): part '{datum.name}' has a singular pose "
            f"affine (not invertible) -- cannot recover local mesh bounds. "
            "This usually means a degenerate transform (e.g. a scale "
            f"factor of 0) sits between the declaring node and the program "
            f"output. Original error: {exc}"
        ) from exc

    diff = corners.unsqueeze(0) - t.unsqueeze(1)  # [B, 8, 3]
    local_corners = torch.einsum("bij,bcj->bci", A_inv, diff)  # [B, 8, 3]

    local_min = local_corners.amin(dim=(0, 1))  # [3]
    local_max = local_corners.amax(dim=(0, 1))  # [3]
    return (
        (local_min[0].item(), local_min[1].item(), local_min[2].item()),
        (local_max[0].item(), local_max[1].item(), local_max[2].item()),
    )


class CADProgram:
    """
    Loads a CAD program from YAML and provides mesh/visualize methods.

    A CADProgram represents a parametric shape definition. Parameters can be
    overridden using with_params() to create variations, including batched
    tensors for parallel evaluation of multiple variants.

    Supports multi-body output via `output: [shape1, shape2]` syntax.
    Multi-body programs return Dict[str, ...] keyed by body name.

    Attributes:
        config: The raw YAML configuration dictionary
        params: Current parameter values (can be modified via with_params)

    Example:
        >>> # Single body
        >>> prog = CADProgram.load_from_yaml("examples/core/yaml/sphere.yaml")
        >>> verts, faces = prog.mesh(xyz_min=(-2,-2,-2), xyz_max=(2,2,2))
        >>>
        >>> # Multi-body
        >>> prog = CADProgram.load_from_yaml("examples/core/yaml/assembly.yaml")
        >>> meshes = prog.mesh(xyz_min=(-2,-2,-2), xyz_max=(2,2,2))
        >>> # meshes = {"bracket": (verts, faces), "bolt": (verts, faces)}
        >>>
        >>> # Create 100 variants with different radii
        >>> prog_batch = prog.with_params(radius=torch.linspace(0.5, 2.0, 100))
        >>> meshes = prog_batch.mesh(xyz_min=(-3,-3,-3), xyz_max=(3,3,3))
    """

    def __init__(
        self,
        config: dict[str, Any],
        params: dict[str, Any],
        yaml_path: Path | None = None,
        device=None,
    ) -> None:
        """
        Initialize a CADProgram with configuration and parameters.

        You typically don't call this directly - use CADProgram.load_from_yaml() instead.

        Args:
            config: Parsed YAML configuration dictionary
            params: Parameter values to use (can be overridden later)
            yaml_path: Path to the YAML file (for relative path resolution in neural primitives)
            device (torch.device | str | None): PyTorch device for tensor creation (None = CPU, default)
        """
        # In order to register all available shapes to `SHAPE_LOADERS`,
        # the corresponding modules have to be executed:
        if _HAS_AERO:
            exec_module("torchcad.extralib.aero.cst")
        exec_module("torchcad.stdlib.neural_primitives")
        exec_module("torchcad.stdlib.primitives")
        exec_module("torchcad.stdlib.operations")
        # Validate config has required bounds fields
        validate_config(config)
        self._init_fields(config, params, yaml_path, device)

    def _init_fields(
        self,
        config: dict[str, Any],
        params: dict[str, Any],
        yaml_path: Path | None,
        device,
    ) -> None:
        """Set the instance state of __init__ (no module loading, no config validation)."""
        self._device = torch.device(device) if device is not None else None
        # (the params dict scanned, device of its first tensor) for _build_device
        self._param_device: tuple[dict | None, torch.device | None] = (None, None)

        self.config = config

        # Keep raw params - tensorify happens in _build_single_shape
        self.params = params

        # Store YAML path for neural primitive path resolution
        self._yaml_path = yaml_path
        self._yaml_dir = yaml_path.parent if yaml_path else Path.cwd()

        # Extract and store bounds from config
        bounds = config["bounds"]
        self.xyz_min: tuple[float, float, float] = (
            bounds["x"][0],
            bounds["y"][0],
            bounds["z"][0],
        )
        self.xyz_max: tuple[float, float, float] = (
            bounds["x"][1],
            bounds["y"][1],
            bounds["z"][1],
        )
        self.resolution: int = bounds["resolution"]
        self.batch_size: int = bounds["batch_size"]

        # Single-body output (backwards compatible)
        self._shape: Shape | None = None
        # Multi-body output: Dict[name, Shape]
        self._shapes: dict[str, Shape] | None = None
        # Imported shapes from assembly imports: Dict[ns.name, Shape]
        self._imported_shapes: dict[str, Shape] = {}
        # Retained sub-programs for with_bindings propagation
        self._sub_programs: dict[str, CADProgram] = {}
        # Compiled kernels per program tree (torchcad.compiler.dispatch), shared with
        # with_params / with_bindings copies: a new param value never recompiles.
        self._compiled: dict = {}
        # compile(strict=True): a compile failure raises instead of running eager (copied by with_params)
        self._strict = False
        # Curves (lazy-built from YAML)
        self._curves: dict | None = None
        # Workplanes (lazy-built from YAML)
        self._workplanes: dict | None = None
        # Paths (lazy-built from YAML); maps path name to LinearPath
        self._paths: dict | None = None
        # Per-part LOCAL-frame Moments cache for mass_properties(), keyed by
        # (part_name, resolution, backend). Pose does NOT invalidate a hit by
        # itself -- pose enters via the part's MassDatum affine, not the
        # mesh -- BUT the LOCAL mesh bounds a part is meshed over ARE
        # derived from its pose (`_local_bounds_for_part`: the world program
        # bounds mapped through the pose's inverse affine), so a hit is only
        # honored when the CACHED mesh's own vertex bounding box (stored
        # alongside the moments) still lies within the CURRENT pose's
        # derived local bounds window (`_bounds_contain` in
        # `_local_part_moments_for`) -- i.e. "would re-meshing over today's
        # window still find the exact same surface". A pose change that
        # keeps the part comfortably inside its meshing window (the common
        # case -- e.g. a small pose-optimization step) still hits the cache
        # (zero re-meshing, pose gradients flow through the analytic
        # transform only); a pose change that moves the part far enough that
        # its cached mesh extent falls outside the new window invalidates
        # the entry and re-meshes (or raises the same actionable empty-mesh
        # error a fresh instance at that pose would) -- this is what fixes
        # the audit-found bug where mutating a pose param in place to move a
        # part entirely outside the program bounds silently kept returning
        # the stale pre-mutation mass. `with_params()` always returns a NEW
        # CADProgram, so a cache entry never survives a shape-geometry-
        # changing parameter override either way. Only populated for parts
        # whose local moments don't require grad (see
        # `_local_part_moments_for`); an active-grad part is remeshed every
        # call so shape gradients stay live.
        self._mass_moments_cache: dict[
            tuple[str, int, str],
            tuple[
                Moments,
                bool,
                tuple[float, float, float],
                tuple[float, float, float],
            ],
        ] = {}

    @classmethod
    def load_from_yaml(cls, path: str | Path, device=None) -> "CADProgram":
        """
        Load a CAD program from a YAML file.

        The YAML file should have the following structure:
        ```yaml
        name: "my_shape"

        params:
          radius: 1.0
          center_x: 0.0

        shapes:
          my_sphere:
            type: sphere
            radius: $radius
            center: [$center_x, 0, 0]

        output: my_sphere
        ```

        Args:
            path: Path to the YAML file
            device (torch.device | str | None): PyTorch device for tensor creation (None = CPU, default)

        Returns:
            CADProgram instance ready for mesh extraction

        Raises:
            FileNotFoundError: If the YAML file doesn't exist
            yaml.YAMLError: If the YAML is malformed
        """
        path = Path(path)
        config = load_yaml(path)
        params = config.get("params", {})
        # Extract binding defaults and evaluate derived expressions
        binding_params = _extract_binding_params(config)
        params = {**params, **binding_params}
        params = _eval_binding_derived(config, params)
        return cls(config, params, yaml_path=path, device=device)

    @classmethod
    def load_from_graph(
        cls, path_or_data: "str | Path | Data", device: torch.device | None = None
    ) -> "CADProgram":
        """
        Load a CAD program from a PyG graph (.pt file or Data object).

        The graph is converted to YAML config internally, then the normal
        shape building process is used. Note that numeric parameters (radius,
        size, etc.) are NOT preserved in graph format - placeholder values
        are used.

        Args:
            path_or_data: Either:
                - Path to .pt file containing a single Data object
                - PyG Data object directly
            device: PyTorch device for tensor creation (None = CPU, default)

        Returns:
            CADProgram instance ready for mesh extraction

        Raises:
            FileNotFoundError: If .pt file doesn't exist
            ValueError: If graph is invalid

        Example:
            >>> # From file
            >>> prog = CADProgram.load_from_graph("examples/core/graph/sphere.pt")
            >>>
            >>> # From Data object
            >>> from torchcad.graph import yaml_to_graph, load_graphs
            >>> graphs = load_graphs("dataset.pt")
            >>> prog = CADProgram.load_from_graph(graphs[0])
        """
        # Handle Data object vs path
        if isinstance(path_or_data, (str, Path)):
            import torch

            path = Path(path_or_data)
            data = torch.load(path, weights_only=False)
            # Handle both single Data and list of Data
            if isinstance(data, list):
                if len(data) == 0:
                    raise ValueError(f"Empty graph list in {path}")
                data = data[0]
        else:
            data = path_or_data

        # Convert graph to YAML config
        config = graph_to_yaml(data)

        # Validate shapes before adding bounds (catches invalid GNN output)
        validate_shapes(config)

        # Add default bounds (required by CADProgram)
        if "bounds" not in config:
            config["bounds"] = {
                "x": [-2.0, 2.0],
                "y": [-2.0, 2.0],
                "z": [-2.0, 2.0],
                "resolution": 64,
                "batch_size": 1,
            }

        return cls(config, config.get("params", {}), device=device)

    def show_graph(self, show_attrs: bool = True) -> None:
        """
        Display the CAD program graph in a matplotlib popup window.

        Converts the internal YAML config to a graph and renders it using
        Graphviz, then displays in a matplotlib window.

        Args:
            show_attrs: Show axis/plane attributes in node labels

        Example:
            >>> prog = CADProgram.load_from_yaml("examples/core/yaml/difference.yaml")
            >>> prog.show_graph()  # Opens matplotlib popup
        """
        from io import BytesIO

        import matplotlib.image as mpimg
        import matplotlib.pyplot as plt

        data = yaml_to_graph(self.config)
        png_bytes = visualize_graph(data, show_attrs=show_attrs, format="png")

        img = mpimg.imread(BytesIO(png_bytes))
        plt.figure(figsize=(12, 8))
        plt.imshow(img)
        plt.axis("off")
        plt.tight_layout()
        plt.show()

    def save_graph(
        self, path: str, show_attrs: bool = True, format: str = "pdf"
    ) -> None:
        """
        Save the CAD program graph as an image file.

        Args:
            path: Output path (extension added based on format if not present)
            show_attrs: Show axis/plane attributes in node labels
            format: Output format ('pdf' or 'png')

        Example:
            >>> prog = CADProgram.load_from_yaml("examples/core/yaml/difference.yaml")
            >>> prog.save_graph("my_shape_graph")  # Saves my_shape_graph.pdf
            >>> prog.save_graph("my_shape_graph", format='png')  # Saves my_shape_graph.png
        """
        data = yaml_to_graph(self.config)
        _save_graph(data, path, show_attrs=show_attrs, format=format)

    def save_mesh_image(
        self,
        mesh_result: MeshResult | dict[str, MeshResult],
        path: str,
        view: str = "iso",
        format: str = "png",
        colors: dict[str, str] | None = None,
        **kwargs,
    ) -> None:
        """
        Save mesh visualization to image file.

        Args:
            mesh_result: MeshResult (single-body) or dict[str, MeshResult] (multi-body)
            path: Output file path (extension added if not present)
            view: Camera view - one of:
                - 'iso': isometric (default)
                - 'front': looking along -X, views YZ plane
                - 'back': looking along +X, views YZ plane
                - 'left': looking along -Y, views XZ plane
                - 'right': looking along +Y, views XZ plane
                - 'top': looking along -Z, views XY plane
                - 'bottom': looking along +Z, views XY plane
            format: Output format ('png', 'jpg', 'pdf')
            colors: Color dict for multi-body (default: auto-assign from palette)
            **kwargs (Any): Additional arguments passed to the render backend.
                backend: 'pyvista' (default) or 'blender'.
                samples: Blender Cycles samples (default: 128).
                blender_path: Explicit Blender binary path (default: auto-detect).
                outlines: Black silhouette + crease lines (default: False,
                    PyVista only).

        Example:
            >>> prog = CADProgram.load_from_yaml("examples/core/yaml/sphere.yaml")
            >>> mesh = prog.mesh(mesher='skimage')
            >>> prog.save_mesh_image(mesh, "sphere_iso.png", view='iso')
            >>> # Blender backend:
            >>> prog.save_mesh_image(mesh, "fig.png", backend='blender')
        """
        from .render import save_mesh_image as _save_mesh_image

        # Default per-body colors from YAML shape `color:` hints; runtime
        # `colors=` overrides per body.
        colors = {**self.output_colors, **(colors or {})}

        _save_mesh_image(
            mesh_result, path, view=view, format=format, colors=colors, **kwargs
        )

    def with_params(self, **overrides) -> "CADProgram":
        """
        Create a new CADProgram with overridden parameters.

        This returns a new instance - the original is not modified.
        Supports batched tensors for parallel evaluation.

        Namespaced overrides (e.g. ``ns.param_name``) are delegated to
        sub-programs when this is an assembly with retained sub-programs.

        Args:
            **overrides (Any): Parameter values to override.
                        Python scalars/lists are auto-converted to [batch_size, K] format.
                        Tensors must already be in [B, K] format.
                        If any tensor has B > 1, all other params will be expanded to match.

        Returns:
            New CADProgram with updated parameters

        Example:
            >>> prog = CADProgram.load_from_yaml("sphere.yaml")
            >>> # Override single parameter (auto-converted to [1, 1])
            >>> prog2 = prog.with_params(radius=2.0)
            >>> # Batched parameters for parallel evaluation (must use .unsqueeze(1))
            >>> prog_batch = prog.with_params(radius=torch.linspace(0.5, 2.0, 100).unsqueeze(1))
        """
        # Split namespaced vs local overrides
        ns_overrides: dict[str, dict[str, Any]] = {}
        local_overrides: dict[str, Any] = {}
        for name, value in overrides.items():
            if "." in name and name.split(".", 1)[0] in self._sub_programs:
                ns, param_name = name.split(".", 1)
                ns_overrides.setdefault(ns, {})[param_name] = value
            else:
                local_overrides[name] = value

        new_params = {**self.params, **local_overrides}

        # Detect effective batch size from tensor overrides
        effective_batch_size = self.batch_size  # Start with YAML batch_size
        for name, value in local_overrides.items():
            if isinstance(value, Tensor) and value.dim() >= 1:
                param_batch = value.shape[0]
                if param_batch > 1:
                    if effective_batch_size > 1 and param_batch != effective_batch_size:
                        raise ValueError(
                            f"Batch size mismatch in with_params: "
                            f"'{name}' has B={param_batch} but expected B={effective_batch_size}. "
                            f"All batched parameters must have the same batch size."
                        )
                    effective_batch_size = param_batch

        # Create modified config with effective batch size
        if effective_batch_size != self.batch_size:
            new_config = copy.deepcopy(self.config)
            new_config["bounds"]["batch_size"] = effective_batch_size
        else:
            new_config = self.config
        new_prog = self._derive(new_config, new_params)

        # Propagate namespaced overrides to sub-programs
        updated_subs = dict(self._sub_programs)
        for ns, group in ns_overrides.items():
            updated_subs[ns] = self._sub_programs[ns].with_params(**group)
        new_prog._sub_programs = updated_subs
        new_prog._compiled = self._compiled
        new_prog._strict = self._strict

        return new_prog

    def _derive(self, config: dict[str, Any], params: dict[str, Any]) -> "CADProgram":
        """A new program as CADProgram(config, params, ...) without re-loading modules or re-validating.

        The shape modules are loaded and the config was validated when this program was made; the
        config here is it or a copy with only a new (positive int) batch_size.
        """
        new_prog = CADProgram.__new__(CADProgram)
        new_prog._init_fields(config, params, self._yaml_path, self._device)
        return new_prog

    def with_bindings(self, **tensors) -> "CADProgram":
        """Unpack named tensors into params using YAML-declared bindings.

        Each keyword argument maps a binding name (declared in the YAML
        ``bindings:`` section) to a ``[B, K]`` tensor.  Columns are unpacked
        according to the binding's ``map:``, and ``derived:`` expressions are
        evaluated afterwards.

        For assemblies, namespaced bindings (e.g. ``ns.binding_name``) are
        delegated to the corresponding sub-program's ``with_bindings()``.

        Args:
            **tensors (Tensor): ``name=tensor`` pairs where *name* matches a key in
                the YAML ``bindings:`` section (or ``ns.binding`` for
                assembly sub-programs) and *tensor* is ``[B, K]``.

        Returns:
            New CADProgram with the unpacked parameters applied (via
            ``with_params``).

        Raises:
            KeyError: If a binding name is not declared in the YAML or
                a namespace is not found.
            ValueError: If a tensor's shape doesn't match the declared shape.
        """
        # Split namespaced vs local bindings
        ns_groups: dict[str, dict[str, Tensor]] = {}
        local_tensors: dict[str, Tensor] = {}
        for name, tensor in tensors.items():
            if "." in name and name.split(".", 1)[0] in self._sub_programs:
                ns, bind_name = name.split(".", 1)
                ns_groups.setdefault(ns, {})[bind_name] = tensor
            else:
                local_tensors[name] = tensor

        # Process local bindings (existing logic)
        bindings = self.config.get("bindings", {})
        overrides: dict[str, Any] = {}

        for name, tensor in local_tensors.items():
            if name not in bindings:
                raise KeyError(
                    f"Binding '{name}' not declared in YAML. "
                    f"Available bindings: {sorted(bindings.keys())}"
                )
            spec = bindings[name]
            expected_cols = spec["shape"][1]
            if tensor.dim() != 2 or tensor.shape[1] != expected_cols:
                raise ValueError(
                    f"Binding '{name}' expects shape [B, {expected_cols}], "
                    f"got {list(tensor.shape)}"
                )

            # Unpack mapped columns -> [B, 1] or [B, K] slices
            for col_key, entry in spec.get("map", {}).items():
                param_name = next(iter(entry.keys()))
                col_str = str(col_key)
                if ":" in col_str:
                    start, end = map(int, col_str.split(":"))
                    overrides[param_name] = tensor[:, start:end]
                else:
                    idx = int(col_str)
                    overrides[param_name] = tensor[:, idx : idx + 1]

        # Merge mapped overrides with current params for derived eval
        merged = {**self.params, **overrides}

        # Evaluate derived expressions (in YAML order, can chain)
        for name, tensor in local_tensors.items():
            spec = bindings[name]
            for param_name, expr in spec.get("derived", {}).items():
                overrides[param_name] = _eval_param_expr(expr, merged)
                merged[param_name] = overrides[param_name]

        # Delegate namespaced bindings to sub-programs
        updated_subs = dict(self._sub_programs)
        for ns, group in ns_groups.items():
            if ns not in self._sub_programs:
                raise KeyError(
                    f"Namespace '{ns}' not found. "
                    f"Available: {sorted(self._sub_programs)}"
                )
            updated_subs[ns] = self._sub_programs[ns].with_bindings(**group)

        # Build new program with local overrides
        new_prog = (
            self.with_params(**overrides)
            if overrides
            else self._derive(self.config, self.params)
        )
        new_prog._sub_programs = updated_subs
        new_prog._compiled = self._compiled
        new_prog._strict = self._strict
        return new_prog

    @property
    def is_multi_body(self) -> bool:
        """Check if this program outputs multiple bodies."""
        output = self.config.get("output")
        return isinstance(output, (list, dict))

    @property
    def body_names(self) -> list[str]:
        """Get list of output body names (the full Python-API surface)."""
        output = self.config.get("output")
        if isinstance(output, dict):
            return list(output.keys())
        if isinstance(output, list):
            return output
        return [output] if output else []

    @property
    def device(self) -> torch.device:
        """The program's device: its ``device=``, else that of its first tensor param, else the CPU."""
        if self._device is not None:
            return self._device
        for value in self.params.values():
            if isinstance(value, Tensor):
                return value.device
        return torch.device("cpu")

    @device.setter
    def device(self, device: str | torch.device) -> None:
        """Pin the device, as ``device=`` at construction (before the shapes are built)."""
        self._device = torch.device(device)

    def _build_device(self) -> torch.device | None:
        """Device for the tensors a build makes: ``device=``, else the first tensor param's, else None (torch default).

        The param scan is cached per params dict (a build asks once per node and value).
        """
        if self._device is not None:
            return self._device
        scanned, device = self._param_device
        if scanned is not self.params:
            device = next(
                (v.device for v in self.params.values() if isinstance(v, Tensor)), None
            )
            self._param_device = (self.params, device)
        return device

    @property
    def render_names(self) -> list[str]:
        """
        Body names to mesh/visualize.

        Defaults to all ``body_names``. When the YAML provides an optional
        ``render`` list, only those bodies are meshed and shown — the rest stay
        reachable via the Python API (SDF queries, measure, optimization) but
        are skipped by :meth:`mesh` and :meth:`visualize`. Order follows
        ``body_names`` so palette assignment is stable.
        """
        render = self.config.get("render")
        if render is None:
            return self.body_names
        render_set = set(render)
        return [name for name in self.body_names if name in render_set]

    @property
    def output_colors(self) -> dict[str, str]:
        """
        Map body name -> its shape's ``color:`` (render hint), where set.

        Color lives on the shape definition; this resolves it to body names
        across all output forms. Used as the default ``colors`` for
        :meth:`visualize` / :meth:`save_mesh_image`; a runtime ``colors=`` arg
        overrides per-key. The GUI reuses :func:`output_colors_from_config`.
        """
        return output_colors_from_config(self.config)

    @property
    def shape_densities(self) -> dict[str, float]:
        """
        Map shape node name -> its ``density:``/``material:`` (kg/m^3), where set.

        Keyed by node name across the WHOLE shape graph (not just output
        bodies) — see :func:`shape_densities_from_config`. Phase 3's
        ``mass_properties()`` reads this (or the equivalent ``.density``
        attribute on a built ``Shape``, set in ``_build_single_shape``) to
        decide which parts get density x geometric-moments treatment.
        """
        return shape_densities_from_config(self.config)

    @property
    def mass_property_overrides(self) -> dict[str, MassOverride]:
        """
        Map shape node name -> its parsed ``mass_properties:`` override, where set.

        Keyed by node name across the whole shape graph — see
        :func:`shape_mass_overrides_from_config`. Values are declared in the
        node's OWN local frame; Phase 3 must apply whatever transform stack
        sits between the declaring node and the aggregation frame (world, or
        an output body) before summing — see the frame-recoverability note in
        ``torchcad.measure.moments`` and on ``_build_single_shape``.
        """
        return shape_mass_overrides_from_config(
            self.config, device=self._build_device()
        )

    def _build_single_shape(
        self, shape_name: str, shapes_config: dict[str, Any]
    ) -> Shape:
        """Build a single Shape (see _build_named_shape); through torchcad.core.build_hook if one is set."""
        hook = build_hook.get()
        if hook is not None:
            return hook(self, shape_name, shapes_config, CADProgram._build_named_shape)
        return self._build_named_shape(shape_name, shapes_config)

    def _build_named_shape(
        self, shape_name: str, shapes_config: dict[str, Any]
    ) -> Shape:
        """
        Build a single Shape and tag it with its node name.

        Tagging every built node with ``shape.name = shape_name`` is what makes
        ``merge_datums`` namespacing work (e.g. ``union(motor, esc)`` ->
        ``motor.power_out``) and improves datum-reference errors. The tag never
        affects the SDF. All build logic lives in ``_build_shape_node``; because
        child shapes are built through this wrapper (via the ``lookup_shape``
        callback), they are already name-tagged when a parent op's
        ``merge_datums`` runs.

        Also attaches ``.density`` (float | None) and ``.mass_override``
        (``MassOverride`` | None) parsed from THIS node's own
        ``density``/``material``/``mass_properties`` YAML keys — mirroring the
        ``.name`` tag, these describe the node as declared, in its own local
        frame, and do NOT ride along when this Shape is later wrapped by a
        transform op (translate/rotate/scale/... build a brand-new Shape
        object with its own ``.name``/``.density``/``.mass_override`` — see
        the frame-recoverability note in ``torchcad.measure.moments``). Read
        via ``CADProgram.shape_densities`` / ``.mass_property_overrides`` for
        the equivalent config-level dicts keyed by node name (usable without
        building a Shape at all).

        Args:
            shape_name: Name of the shape in shapes_config
            shapes_config: The shapes section of the YAML config

        Returns:
            Shape object ready for evaluation, with ``.name``, ``.density``,
            and ``.mass_override`` set.
        """
        shape = self._build_shape_node(shape_name, shapes_config)
        shape.name = shape_name
        raw_def = shapes_config.get(shape_name)
        if isinstance(raw_def, dict):
            shape.density = resolve_shape_density(raw_def)
            raw_mass_properties = raw_def.get("mass_properties")
            shape.mass_override = (
                parse_mass_properties(
                    raw_mass_properties, self.batch_size, device=self._build_device()
                )
                if raw_mass_properties is not None
                else None
            )
        else:
            shape.density = None
            shape.mass_override = None

        # Attach a MassDatum (empty chain -- see MassDatum.resolve) at the
        # declaring node so the frame it's meshed in can be recovered later,
        # wherever this Shape ends up in the graph -- see the Phase 3 note in
        # torchcad.measure.moments and CADProgram.mass_properties.
        if shape.density is not None or shape.mass_override is not None:
            mass_key = f"{MASS_DATUM_PREFIX}{shape_name}"
            if mass_key in shape.datums:
                raise ValueError(
                    f"Shape '{shape_name}' already carries a datum keyed "
                    f"'{mass_key}', which collides with the internal "
                    "MassDatum key. This should not happen through normal "
                    "YAML/Python API usage."
                )
            shape.datums = {
                **shape.datums,
                mass_key: MassDatum(shape_name),
            }
        return shape

    def _build_shape_node(
        self, shape_name: str, shapes_config: dict[str, Any]
    ) -> Shape:
        """
        Build a single Shape from its definition.

        Args:
            shape_name: Name of the shape in shapes_config
            shapes_config: The shapes section of the YAML config

        Returns:
            Shape object ready for evaluation
        """
        # Imports populate lazily (via _build_shapes); a direct call to a query
        # method (intersection_min / overlap_volume / structural_properties /
        # the sweep solves) can reach here before that ran. Resolve on demand so
        # dot-notation refs ('fus.shell') resolve regardless of entry point.
        if not self._imported_shapes and self.config.get("import"):
            self._imported_shapes = self._resolve_imports()

        # Check imported shapes first (dot-notation refs like 'fus.shell')
        if hasattr(self, "_imported_shapes") and shape_name in self._imported_shapes:
            return self._imported_shapes[shape_name]

        if shape_name not in shapes_config:
            available = list(shapes_config.keys())
            if hasattr(self, "_imported_shapes"):
                available.extend(sorted(self._imported_shapes.keys()))
            raise ValueError(
                f"Shape '{shape_name}' not found. Available shapes: {available}"
            )

        # Get shape definition and substitute parameters
        shape_def = deep_copy_config(shapes_config[shape_name])
        # Protect runtime-expression keys from param substitution — they
        # contain SDF/span variables (x, y, z, eta) that _eval_param_expr can't
        # handle. 'expression' (formula primitives) is always protected; a
        # shape's loader can declare further raw args (e.g. cst_wing providers).
        _raw_keys = {"expression"}
        _type = shape_def.get("type")
        _loader_peek = SHAPE_LOADERS.get(_type) if _type is not None else None
        if _loader_peek is not None:
            _raw_keys.update(_loader_peek.raw_expr_args)
        _raw = {k: shape_def.pop(k) for k in _raw_keys if k in shape_def}
        shape_def = substitute_params(shape_def, self.params)
        shape_def.update(_raw)

        # 'density' / 'material' / 'mass_properties' are mass-properties
        # metadata resolved separately (see shape_densities /
        # mass_property_overrides and the .density / .mass_override
        # attributes _build_single_shape attaches below); drop them before
        # tensorify_shape_def, which would otherwise recurse into the
        # 'mass_properties' dict and tensorify it in a shape-unaware way.
        shape_def.pop("density", None)
        shape_def.pop("material", None)
        shape_def.pop("mass_properties", None)

        # Convert all numeric literals to tensors (pure-tensor architecture)
        # Pass batch_size so scalars/lists get converted to [batch_size, K] tensors
        shape_def = tensorify_shape_def(
            shape_def, batch_size=self.batch_size, device=self._build_device()
        )

        # Extract type and dispatch to primitive factory
        shape_type = shape_def.pop("type")
        # 'color' is a render hint resolved separately (see output_colors); it is
        # not a geometry argument, so drop it before the shape factory sees it.
        shape_def.pop("color", None)

        loader = SHAPE_LOADERS.get(shape_type)
        if loader is not None:

            def lookup_shape(name: str) -> Shape:
                return self._build_single_shape(name, shapes_config)

            def lookup_curve(name: str) -> "Curve2D":
                curves = self._build_curves()
                try:
                    curve_obj, _plane_str, _color = curves[name]
                except KeyError:
                    available = list(curves.keys())
                    raise ValueError(f"Available curves: {available}") from None
                return curve_obj

            # Resolve a named workplane reference (e.g. the aero wing
            # primitives' symmetry plane) the same way curves resolve theirs:
            # look the name up in the workplanes: section and hand the factory
            # the resolved Workplane object.
            wp_ref = shape_def.get("workplane")
            if isinstance(wp_ref, str):
                workplanes = self._build_workplanes()
                if wp_ref not in workplanes:
                    available = list(workplanes.keys())
                    raise ValueError(
                        f"Shape '{shape_name}' references workplane '{wp_ref}' "
                        f"which was not found. Define it under 'workplanes:'. "
                        f"Available workplanes: {available}"
                    )
                shape_def = {**shape_def, "workplane": workplanes[wp_ref][0]}

            injectable = {
                "batch_size": self.batch_size,
                "yaml_dir": self._yaml_dir,
                # device= only: neural/imported loaders auto-pick cuda > mps > cpu without one
                "device": self._device,
                # Program params exposed to loaders whose runtime-expression args
                # (raw_expr_args) reference $names — e.g. cst_wing span functions
                # like chord: "$c0*(1 - $taper*eta)". These are popped before
                # substitute_params (so eta stays symbolic), so the loader must
                # resolve their $names itself from this scope.
                "span_params": self.params,
            }
            inject = {key: injectable[key] for key in loader.inject}
            ctx = LoadContext(
                batch_size=self.batch_size,
                device=self._build_device(),
                lookup_shape=lookup_shape,
                available_nodes=list(shapes_config),
            )
            return loader.load({**shape_def, **inject}, lookup_shape, lookup_curve, ctx)

        if shape_type == "bezier_surface":
            from .stdlib import surface

            flip = shape_def.get("flip", False)
            if isinstance(flip, Tensor):
                flip = bool(flip)

            # --- Control-net mode: explicit 4x4x3 control points ---
            control_net_raw = shape_def.get("control_net")
            if control_net_raw is not None:
                net = _tensorify_control_net(
                    control_net_raw, self.batch_size, device=self._build_device()
                )
                if net.dim() != 4 or net.shape[1:] != (4, 4, 3):
                    raise ValueError(
                        f"bezier_surface control_net must be 4x4x3 "
                        f"(got shape {list(net.shape)}). Example:\n"
                        "  control_net:\n"
                        "    - [[x,y,z], [x,y,z], [x,y,z], [x,y,z]]\n"
                        "    - [[x,y,z], [x,y,z], [x,y,z], [x,y,z]]\n"
                        "    - [[x,y,z], [x,y,z], [x,y,z], [x,y,z]]\n"
                        "    - [[x,y,z], [x,y,z], [x,y,z], [x,y,z]]"
                    )
                return surface.bezier_surface(
                    control_net=net,
                    flip=flip,
                )

            # --- Curve-based mode: two curves + r1/r2 ---
            curve1_name = shape_def.get("curve1")
            curve2_name = shape_def.get("curve2")
            if curve1_name is None or curve2_name is None:
                raise ValueError(
                    "bezier_surface requires either 'control_net' or "
                    "'curve1'+'curve2' fields. Examples:\n"
                    "  # Curve mode:\n"
                    "  type: bezier_surface\n"
                    "  curve1: bottom_curve\n  curve2: top_curve\n"
                    "  r1: 1.0\n  r2: 1.0\n\n"
                    "  # Control-net mode:\n"
                    "  type: bezier_surface\n"
                    "  control_net:\n"
                    "    - [[x,y,z], ...]\n    - ..."
                )

            curves = self._build_curves()
            for cname in (curve1_name, curve2_name):
                if cname not in curves:
                    available = list(curves.keys())
                    raise ValueError(
                        f"bezier_surface references curve '{cname}' "
                        f"which was not found. Available curves: {available}"
                    )

            curve1_obj, _plane1, _color1 = curves[curve1_name]
            curve2_obj, _plane2, _color2 = curves[curve2_name]

            surface_params = {}
            for key in ("r1", "r2"):
                val = shape_def.get(key)
                if val is None:
                    raise ValueError(
                        f"bezier_surface requires '{key}' parameter. "
                        f"Example: {key}: 1.0"
                    )
                surface_params[key] = val

            return surface.bezier_surface(
                curve1_obj,
                curve2_obj,
                r1=surface_params["r1"],
                r2=surface_params["r2"],
                flip=flip,
            )

        supported = [
            # Legacy explicit-dispatch node (not yet registry-based).
            "bezier_surface",
            *SHAPE_LOADERS.keys(),
        ]
        raise ValueError(
            f"Unknown shape type: '{shape_type}'. Supported types: {supported}"
        )

    def _resolve_imports(self) -> dict[str, Shape]:
        """
        Load imported sub-programs and return dict of ns.name -> Shape.

        Each import entry is loaded as a full CADProgram. The assembly's
        batch_size is forced onto sub-programs so tensor dimensions match
        when shapes are composed.

        If sub-programs were already injected (by with_bindings/with_params),
        they are reused instead of re-loading from disk.

        Only shapes listed in the sub-program's output are exposed.

        Returns:
            Dict mapping 'namespace.shape_name' -> pre-built Shape objects
        """
        # Reuse sub-programs injected by with_bindings/with_params
        if self._sub_programs:
            imported: dict[str, Shape] = {}
            for ns, sub_prog in self._sub_programs.items():
                if sub_prog._shape is None and sub_prog._shapes is None:
                    sub_prog._build_shapes()
                sub_output = sub_prog.config.get("output")
                if sub_prog._shapes is not None:
                    for name, shape in sub_prog._shapes.items():
                        _namespace_import_mass_datums(shape, ns)
                        imported[f"{ns}.{name}"] = shape
                elif sub_prog._shape is not None:
                    _namespace_import_mass_datums(sub_prog._shape, ns)
                    if isinstance(sub_output, str):
                        imported[f"{ns}.{sub_output}"] = sub_prog._shape
                    else:
                        imported[f"{ns}.output"] = sub_prog._shape
            return imported

        imports = self.config.get("import")
        if not imports:
            return {}

        imported = {}

        for ns, spec in imports.items():
            file_path, param_overrides = import_spec(spec)

            # Resolve relative to this YAML's directory
            full_path = self._yaml_dir / file_path

            if not full_path.exists():
                raise ValueError(
                    f"Import '{ns}' references '{file_path}' but file not found "
                    f"at {full_path}"
                )

            # Load sub-program config and override batch_size
            sub_config = load_yaml(full_path)
            if "bounds" in sub_config:
                sub_config["bounds"]["batch_size"] = self.batch_size

            # Extract params with bindings
            sub_params = sub_config.get("params", {})
            sub_binding_params = _extract_binding_params(sub_config)
            sub_params = {**sub_params, **sub_binding_params}
            sub_params = _eval_binding_derived(sub_config, sub_params)

            # Apply param overrides from assembly
            if param_overrides:
                sub_params = {**sub_params, **param_overrides}

            sub_prog = CADProgram(
                sub_config,
                sub_params,
                yaml_path=full_path,
                device=self._build_device(),
            )

            # Build shapes in sub-program
            sub_prog._build_shapes()

            # Retain sub-program for with_bindings propagation
            self._sub_programs[ns] = sub_prog

            # Extract exported shapes under namespace
            sub_output = sub_config.get("output")
            if sub_prog._shapes is not None:
                # Multi-body: all output shapes
                for name, shape in sub_prog._shapes.items():
                    _namespace_import_mass_datums(shape, ns)
                    imported[f"{ns}.{name}"] = shape
            elif sub_prog._shape is not None:
                # Single-body: use the output name
                _namespace_import_mass_datums(sub_prog._shape, ns)
                if isinstance(sub_output, str):
                    imported[f"{ns}.{sub_output}"] = sub_prog._shape
                else:
                    imported[f"{ns}.output"] = sub_prog._shape

        return imported

    def _build_shapes(self) -> None:
        """
        Build Shape object(s) from config with current parameters.

        This method is called lazily when mesh() or visualize() is called.
        Shapes are cached until parameters change (via with_params).

        For single-body output, sets self._shape.
        For multi-body output, sets self._shapes dict.
        For dict output, keys are export names, values are shape refs.
        """
        # Already built
        if self._shape is not None or self._shapes is not None:
            return

        # Resolve imports first (populates self._imported_shapes)
        self._imported_shapes = self._resolve_imports()

        shapes_config = self.config.get("shapes", {})
        output = self.config.get("output")

        if not output:
            raise ValueError("YAML config must specify 'output' field")

        if isinstance(output, dict):
            # Dict output: {export_name: shape_ref}
            self._shapes = {}
            for export_name, shape_ref in output.items():
                self._shapes[export_name] = self._build_single_shape(
                    shape_ref, shapes_config
                )
        elif isinstance(output, list):
            # Multi-body output (list of shape refs)
            self._shapes = {}
            for name in output:
                self._shapes[name] = self._build_single_shape(name, shapes_config)
        else:
            # Single-body output (backwards compatible)
            self._shape = self._build_single_shape(output, shapes_config)

    def _build_curves(self) -> dict[str, tuple]:
        """_build_curves_impl; through torchcad.core.cache_hook if one is set."""
        hook = cache_hook.get()
        if hook is not None:
            return hook(self, "curves", CADProgram._build_curves_impl)
        return self._build_curves_impl()

    def _build_curves_impl(self) -> dict[str, tuple]:
        """
        Parse the 'curves:' section from YAML config.

        Each curve definition has:
            - control_points: list of 4 [x, y] pairs
            - workplane: name referencing workplanes: section (new format)
              OR plane: 'xy' | 'xz' | 'yz' (backward compat format)
            - color: optional, default 'blue'

        The curve object carries its workplane internally. The tuple still
        stores plane_str for visualization backward compat (to_polyline_3d needs it).

        Returns:
            Dict[str, Tuple[CubicBezier2D, str, str]] mapping
            name -> (curve, plane_str, color)
        """
        if self._curves is not None:
            return self._curves

        from .stdlib.curves import CubicBezier2D

        # Ensure workplanes are built first (curves may reference them)
        workplanes = self._build_workplanes()

        curves_config = self.config.get("curves", {})
        if not curves_config:
            self._curves = {}
            return self._curves

        self._curves = {}
        for name, curve_def in curves_config.items():
            curve_def = substitute_params(curve_def, self.params)
            if "control_points" not in curve_def:
                raise ValueError(
                    f"Curve '{name}' missing required 'control_points' field. "
                    f"Expected list of 4 [x, y] pairs."
                )

            cp_list = curve_def["control_points"]
            color = curve_def.get("color", "blue")

            # Convert control points to [1, 4, 2] tensor
            cp_tensor = _tensorify_cp(
                cp_list, self.batch_size, device=self._build_device()
            )  # [B, 4, 2]

            has_workplane = "workplane" in curve_def
            has_plane = "plane" in curve_def

            if has_workplane and has_plane:
                raise ValueError(
                    f"Curve '{name}' has both 'workplane' and 'plane'. "
                    f"Use one or the other."
                )

            if has_workplane:
                # New format: reference named workplane
                wp_name = curve_def["workplane"]
                if wp_name not in workplanes:
                    available = list(workplanes.keys())
                    raise ValueError(
                        f"Curve '{name}' references workplane '{wp_name}' "
                        f"which was not found. Available workplanes: {available}"
                    )
                wp, _wp_color = workplanes[wp_name]
                curve = CubicBezier2D(cp_tensor, workplane=wp)

                # Derive plane_str from workplane definition for visualization
                wp_def = self.config["workplanes"][wp_name]
                plane_str = wp_def["base"]

            elif has_plane:
                # Backward compat format: simple plane string
                plane_str = curve_def["plane"]
                curve = CubicBezier2D(cp_tensor, workplane=plane_str)

            else:
                raise ValueError(
                    f"Curve '{name}' missing required 'workplane' or 'plane' field. "
                    f"Use 'workplane: wp_name' to reference a named workplane, "
                    f"or 'plane: xz' for a simple axis-aligned plane."
                )

            self._curves[name] = (curve, plane_str, color)

        return self._curves

    def _prepare_curves_data(self) -> list[tuple]:
        """
        Prepare curve data for rendering: polylines + control points in 3D.

        Returns:
            List of (polyline_np, cp_np, color, name) tuples where:
                polyline_np: (S, 3) numpy array of sampled curve points
                cp_np: (N_cp, 3) numpy array of control points
        """
        curves = self._build_curves()
        curves_data = []
        for name, (curve, _plane, color) in curves.items():
            # Use stored workplane (handles offset/rotation) when available
            pts_3d = curve.to_polyline_3d()  # (1, S, 3)
            polyline_np = pts_3d[0].detach().cpu().numpy()  # (S, 3)

            cp_3d = curve.control_points_3d()  # (1, N_cp, 3)
            cp_np = cp_3d[0].detach().cpu().numpy()  # (N_cp, 3)

            curves_data.append((polyline_np, cp_np, color, name))
        return curves_data

    def _build_workplanes(self) -> dict[str, tuple]:
        """_build_workplanes_impl; through torchcad.core.cache_hook if one is set."""
        hook = cache_hook.get()
        if hook is not None:
            return hook(self, "workplanes", CADProgram._build_workplanes_impl)
        return self._build_workplanes_impl()

    def _build_workplanes_impl(self) -> dict[str, tuple]:
        """
        Parse the 'workplanes:' section from YAML config.

        Each workplane definition has:
            - base: 'xy' | 'xz' | 'yz' (required)
            - offset: float (default 0)
            - rotate: float in degrees (default 0)
            - rotate_axis: 'x' | 'y' | 'z' (required if rotate != 0)
            - color: str (default 'yellow')

        Returns:
            Dict[str, Tuple[Workplane, str]] mapping name -> (workplane, color)
        """
        if self._workplanes is not None:
            return self._workplanes

        from .stdlib.workplane import Workplane

        wp_config = self.config.get("workplanes", {})
        if not wp_config:
            self._workplanes = {}
            return self._workplanes

        self._workplanes = {}
        for name, wp_def in wp_config.items():
            wp_def = substitute_params(wp_def, self.params)
            wp_def = tensorify_shape_def(
                wp_def, batch_size=self.batch_size, device=self._build_device()
            )
            if "base" not in wp_def:
                raise ValueError(
                    f"Workplane '{name}' missing required 'base' field. "
                    f"Must be one of: 'xy', 'xz', 'yz'."
                )

            base = wp_def["base"]
            offset = wp_def.get(
                "offset", torch.zeros(self.batch_size, 1, device=self._build_device())
            )
            rotate = wp_def.get(
                "rotate", torch.zeros(self.batch_size, 1, device=self._build_device())
            )
            rotate_axis = wp_def.get("rotate_axis", None)
            color = wp_def.get("color", "yellow")

            wp = Workplane.from_base(
                base=base,
                offset=offset,
                rotate=rotate,
                rotate_axis=rotate_axis,
            )
            self._workplanes[name] = (wp, color)

        return self._workplanes

    def _prepare_workplanes_data(self) -> list[tuple]:
        """
        Prepare workplane data for rendering.

        Returns:
            List of (origin_np, normal_np, u_np, v_np, color, name) tuples
        """
        workplanes = self._build_workplanes()
        data = []
        for name, (wp, color) in workplanes.items():
            origin_np = wp.origin[0].detach().cpu().numpy()
            normal_np = wp.normal[0].detach().cpu().numpy()
            u_np = wp.u[0].detach().cpu().numpy()
            v_np = wp.v[0].detach().cpu().numpy()
            data.append((origin_np, normal_np, u_np, v_np, color, name))
        return data

    def get_shape(self, name: str | None = None) -> "Shape":
        """Return a built output Shape by name (or the sole output if None).

        Builds the program lazily if needed. Useful for handing an output shape
        to an external analysis, e.g. solve_wing_vlm(prog.get_shape("wing"), ...).

        Args:
            name: output name for a multi-body program; omit for single-body.

        Returns:
            The built Shape.
        """
        self._build_shapes()
        if self._shapes is not None:
            if name is None:
                raise ValueError(
                    f"Multi-body program; pass an output name from "
                    f"{sorted(self._shapes)}."
                )
            if name not in self._shapes:
                raise ValueError(
                    f"No output shape '{name}'. Available: {sorted(self._shapes)}."
                )
            return self._shapes[name]
        output = self.config.get("output")
        if name is not None and name != output:
            raise ValueError(f"This program's only output is '{output}', not '{name}'.")
        if self._shape is None:
            raise RuntimeError("Single-body output unset shape. Should not happen.")
        return self._shape

    def _build_paths(self) -> dict[str, tuple]:
        """
        Parse the 'paths:' section from YAML config.

        Each path entry maps a path name to (LinearPath, shape_ref_name):
            shape: <shape_name>      — required: which shape this path moves
            translate_by: [x, y, z]  — required: total translation at t = 1
            rotate_by:               — optional dict
              axis: 'x'|'y'|'z'
              angle: <degrees>

        Returns:
            Dict[str, Tuple[LinearPath, str]] mapping path name to
            (LinearPath object, name of the shape the path moves).
        """
        if self._paths is not None:
            return self._paths

        from .transform.paths import (
            PATH_FACTORIES,
            BSplinePath,
            CubicBezierPath,
            LinearPath,
        )

        paths_config = self.config.get("paths", {})
        if not paths_config:
            self._paths = {}
            return self._paths

        shapes_config = self.config.get("shapes", {})
        # A path may move an imported shape (dot-ref like 'bwb.lid'); imports are
        # populated lazily by _build_shapes, which need not have run yet, so
        # resolve them here before validating shape refs.
        if not self._imported_shapes and self.config.get("import"):
            self._imported_shapes = self._resolve_imports()
        known_shapes = set(shapes_config) | set(self._imported_shapes)
        self._paths = {}
        for name, path_def in paths_config.items():
            path_def = substitute_params(path_def, self.params)
            path_def = tensorify_shape_def(
                path_def, batch_size=self.batch_size, device=self._build_device()
            )
            ptype = path_def.get("type")
            if ptype is None:
                raise ValueError(f"Path '{name}' missing required 'type' field.")
            if ptype not in PATH_FACTORIES:
                raise ValueError(
                    f"Path '{name}' has unknown type '{ptype}'. "
                    f"Known: {sorted(PATH_FACTORIES.keys())}"
                )
            shape_ref = path_def.get("shape")
            if shape_ref is None:
                raise ValueError(
                    f"Path '{name}' missing required 'shape' field "
                    f"(referencing a shape in the 'shapes' section)."
                )
            if shape_ref not in known_shapes:
                available = sorted(known_shapes)
                raise ValueError(
                    f"Path '{name}' references shape '{shape_ref}' which "
                    f"is not in shapes. Available: {available}"
                )

            rotate_by = path_def.get("rotate_by")
            if rotate_by is not None and (
                not isinstance(rotate_by, dict)
                or "axis" not in rotate_by
                or "angle" not in rotate_by
            ):
                raise ValueError(
                    f"Path '{name}' has invalid 'rotate_by'. "
                    f"Expected dict with 'axis' and 'angle' keys."
                )
            rot_kwargs = (
                {}
                if rotate_by is None
                else {
                    "rotate_by_axis": rotate_by["axis"],
                    "rotate_by_angle": rotate_by["angle"],
                }
            )
            if ptype == "linear":
                translate_by = path_def.get("translate_by")
                if translate_by is None:
                    raise ValueError(
                        f"Linear path '{name}' missing required 'translate_by' "
                        f"field (e.g. [2.0, 0.0, 0.0])."
                    )
                path_obj: LinearPath | CubicBezierPath | BSplinePath = LinearPath(
                    translate_by=translate_by, **rot_kwargs
                )
            elif ptype == "bezier":
                missing = [k for k in ("p1", "p2", "p3") if path_def.get(k) is None]
                if missing:
                    raise ValueError(
                        f"Bezier path '{name}' missing required field(s) "
                        f"{missing}. Provide p1, p2, p3 as [x, y, z] each."
                    )
                path_obj = CubicBezierPath(
                    p1=path_def["p1"],
                    p2=path_def["p2"],
                    p3=path_def["p3"],
                    **rot_kwargs,
                )
            elif ptype == "bspline":
                path_obj = self._bspline_path(name, path_def)
            else:
                raise ValueError(
                    f"Path '{name}' uses unsupported type '{ptype}'. "
                    f"Known: {sorted(PATH_FACTORIES.keys())}"
                )
            self._paths[name] = (path_obj, shape_ref)

        return self._paths

    def _bspline_path(self, name: str, path_def: dict[str, Any]) -> "BSplinePath":
        """The BSplinePath of a 'type: bspline' entry (points, degree, optional rotations)."""
        from .transform.paths import BSplinePath

        if path_def.get("rotate_by") is not None:
            raise ValueError(
                f"B-spline path '{name}' takes 'rotations' (one rotation vector per point), not 'rotate_by'."
            )
        missing = [k for k in ("points", "degree") if path_def.get(k) is None]
        if missing:
            raise ValueError(
                f"B-spline path '{name}' missing required field(s) {missing}. "
                f"Provide points as a list of [x, y, z] and degree as an int."
            )
        degree = path_def["degree"]
        if isinstance(degree, Tensor):  # tensorified YAML number
            if degree.numel() != degree.shape[0] or not bool(
                (degree == degree.flatten()[0]).all()
            ):
                raise ValueError(
                    f"B-spline path '{name}' degree must be one int, got {degree.tolist()}."
                )
            value = float(degree.flatten()[0])
            if value != int(value):
                raise ValueError(
                    f"B-spline path '{name}' degree must be an int, got {value}."
                )
            degree = int(value)
        rotations = path_def.get("rotations")
        return BSplinePath(
            points=self._path_points(name, "points", path_def["points"]),
            degree=degree,
            rotations=None
            if rotations is None
            else self._path_points(name, "rotations", rotations),
        )

    def _path_points(self, name: str, key: str, rows: Any) -> Tensor:
        """[B, K, 3] from a YAML list of [x, y, z] rows (numbers, [B, 1] params, or a [B, 3] vector param each)."""
        if not isinstance(rows, list) or not rows:
            raise ValueError(
                f"Path '{name}' {key} must be a non-empty list of [x, y, z], got {rows!r}."
            )
        stacked = []
        for row in rows:
            if isinstance(row, Tensor) and row.dim() == 2 and row.shape[1] == 3:
                stacked.append(row)
            elif isinstance(row, list) and len(row) == 3:
                stacked.append(
                    tensorify_control_points(
                        [row], self.batch_size, device=self._build_device()
                    )[:, 0]
                )
            else:
                raise ValueError(
                    f"Path '{name}' {key}: every entry must be [x, y, z], got {row!r}."
                )
        if len({row.shape[0] for row in stacked}) > 1:
            raise ValueError(
                f"Path '{name}' {key}: entries have different batch sizes."
            )
        dtype = functools.reduce(torch.promote_types, [row.dtype for row in stacked])
        return torch.stack([row.to(dtype) for row in stacked], dim=1)

    def path_bending_energy(self, path_name: str) -> Tensor:
        """Bending energy of a path: the integral over t in [0, 1] of |p''(t)|^2 (translation only).

        Exact for every path type (piecewise polynomial). 0 for linear paths and degree 1 B-splines.
        Differentiable in the path's params, so a script can add it to its own objective.

        Args:
            path_name: Name of an entry in the YAML 'paths:' block.

        Returns:
            [B] tensor, in length^2 (t has no unit).
        """
        paths = self._build_paths()
        if path_name not in paths:
            raise ValueError(
                f"Unknown path '{path_name}'. Declared paths: {sorted(paths)}"
            )
        path_obj, _ = paths[path_name]
        return path_obj._spline().bending_energy()

    def visualize_path(
        self,
        path_name: str,
        n_frames: int = 8,
        resolution: int | None = None,
        mesher: Backend | None = None,
        show: bool = True,
        origin: bool = True,
        color: str = "lightgrey",
        backend: Backend | None = None,
    ):
        """
        Render the named path as N translucent snapshots of its bound shape.

        The shape referenced by ``paths.<path_name>.shape`` is meshed at each of
        N evenly spaced parameter values t in [0, 1]. The t = 0 snapshot is
        drawn opaque (placed); the rest are 50% translucent. A polyline through
        each snapshot's mesh-vertex mean indicates the path.

        Args:
            path_name: Name of an entry in the YAML ``paths:`` block.
            n_frames: Number of snapshots (default 8, minimum 2).
            resolution: Override the YAML's bounds.resolution. Default: use YAML value.
            mesher: Mesher (default 'skimage').
            show: Open interactive window if True (default True).
            origin: Draw origin reference planes (default True).
            backend: Deprecated name of mesher.

        Returns:
            (pyvista.Plotter): PyVista plotter object.
        """
        from .render.path_animation import render_path

        mesher, _ = renamed_mesher_args(
            "CADProgram.visualize_path", mesher, backend, field=False
        )
        paths = self._build_paths()
        if path_name not in paths:
            raise ValueError(
                f"Path '{path_name}' not defined in YAML. "
                f"Available: {sorted(paths.keys())}"
            )
        linear_path, shape_ref = paths[path_name]
        shapes_config = self.config.get("shapes", {})
        shape = self._build_single_shape(shape_ref, shapes_config)
        res = resolution if resolution is not None else self.resolution
        return render_path(
            shape,
            linear_path,
            self.xyz_min,
            self.xyz_max,
            resolution=res,
            n_frames=n_frames,
            mesher=mesher or "skimage",
            show=show,
            origin=origin,
            color=color,
        )

    def visualize_intersection_along_path(
        self,
        name_static: str,
        name_moving: str,
        path_name: str,
        *,
        resolution: int | None = None,
        mesher: Backend | None = None,
        show: bool = True,
        origin: bool = True,
        batch_idx: int = 0,
        grid_size: int = 3,
        n_t_inits: int = 5,
        t_bounds: tuple[float, float] = (0.0, 1.0),
        max_iters: int = 20,
        tau: float = 0.01,
        lam_init: float = 0.1,
        tol: float = 5e-3,
        backend: Backend | None = None,
    ):
        """
        Render the worst-case overlap configuration of two shapes along a path.

        Runs ``intersection_min_along_path`` internally and renders a single
        still frame combining:
        - the static body (opaque),
        - the moving body at t = 0 (opaque) and t = 1 (translucent),
        - the moving body at the worst-case t* (translucent, red if overlap,
          green if clear),
        - a marker at the worst-case point x*,
        - a polyline through the moving body's centroid as t sweeps [0, 1],
        - a text label with signed value and t*.

        Args:
            name_static: Static shape name in ``shapes:``.
            name_moving: Moving shape name in ``shapes:``. The path's transform
                is applied to this body.
            path_name: Path name in ``paths:``.
            resolution: Override the YAML's ``bounds.resolution``. Default: use
                YAML value.
            mesher: Mesher (default 'skimage').
            show: If True, open the interactive window (default True).
            origin: Draw origin reference planes (default True).
            batch_idx: Which batch element to render (default 0).
            grid_size (int): Forwarded to ``intersection_min_along_path``; see that method for details.
            n_t_inits (int): Forwarded to ``intersection_min_along_path``; see that method for details.
            t_bounds (tuple[float, float]): Forwarded to ``intersection_min_along_path``; see that method for details.
            max_iters (int): Forwarded to ``intersection_min_along_path``; see that method for details.
            tau (float): Forwarded to ``intersection_min_along_path``; see that method for details.
            lam_init (float): Forwarded to ``intersection_min_along_path``; see that method for details.
            tol (float): Forwarded to ``intersection_min_along_path``; see that method for details.
            backend: Deprecated name of mesher.

        Returns:
            (pyvista.Plotter): PyVista plotter object.

        Raises:
            ValueError: If a referenced shape or path is not in the program.
        """
        from .render.intersection_path import render_intersection_along_path

        mesher, _ = renamed_mesher_args(
            "CADProgram.visualize_intersection_along_path", mesher, backend, field=False
        )

        shapes_config = self.config.get("shapes", {})
        shape_static = self._build_single_shape(name_static, shapes_config)
        shape_moving = self._build_single_shape(name_moving, shapes_config)

        paths = self._build_paths()
        if path_name not in paths:
            raise ValueError(
                f"Path '{path_name}' not defined in YAML. "
                f"Available: {sorted(paths.keys())}"
            )
        path_obj, _shape_ref = paths[path_name]

        result = self.intersection_min_along_path(
            name_static,
            name_moving,
            path_name,
            grid_size=grid_size,
            n_t_inits=n_t_inits,
            t_bounds=t_bounds,
            max_iters=max_iters,
            tau=tau,
            lam_init=lam_init,
            tol=tol,
        )

        res = resolution if resolution is not None else self.resolution
        return render_intersection_along_path(
            shape_static,
            shape_moving,
            path_obj,
            result,
            self.xyz_min,
            self.xyz_max,
            resolution=res,
            mesher=mesher or "skimage",
            show=show,
            origin=origin,
            batch_idx=batch_idx,
        )

    def mesh(
        self,
        mesher: Backend | None = None,
        timer: "MeshTimer | None" = None,
        bodies: str = "render",
        resolution: int | None = None,
        spacing: float | None = None,
        backend: str | None = None,
        surface: str | None = None,
        field_backend: str | None = None,
    ):
        """
        Extract mesh from the CAD program.

        Bounds come from the YAML 'bounds' section. The grid size is resolution or spacing (at
        most one); if neither is given, the YAML bounds resolution is used.

        Args:
            mesher: 'octree' (default: all bodies and designs in one call), 'sparse-dmc' or 'skimage'.
            bodies: Which multi-body outputs to mesh. 'render' (default) meshes
                only the YAML ``render`` subset (all output bodies if ``render``
                is absent), skipping measure/optimization-only bodies. 'all'
                force-meshes every output body.
            timer: MeshTimer for phase profiling, sparse-dmc only.
            resolution: Grid resolution, overrides the YAML bounds resolution.
            spacing: Cell size in model units, instead of resolution.
            backend: How the field is evaluated: "compiled", "eager", or None
                for the default (as in __call__). A mesher name here is the old spelling of
                mesher= (deprecated, warns).
            surface: mesher 'octree' only: 'dmc' or 'dc' (dual contouring, sharp edges; None: 'dc').
                The octree mesher meshes all selected bodies and designs in one call.
            field_backend: Deprecated name of backend.

        Returns:
            (MeshResult | dict[str, MeshResult]): Single-body output returns a
                MeshResult; multi-body output returns a Dict[str, MeshResult]
                keyed by body name.

        Raises:
            ValueError: If bodies is not 'render'/'all', or an option is given that the mesher
                does not use (surface: octree only; timer: sparse-dmc only).
        """
        mesher, backend = renamed_mesher_args(
            "CADProgram.mesh", mesher, backend, field_backend
        )
        mesher = "octree" if mesher is None else mesher
        check_mesher_options(mesher, surface, timer)
        resolution, spacing = self._grid_size(resolution, spacing)
        if mesher == "octree":
            return self._mesh_octree(
                bodies,
                resolution,
                spacing,
                surface or "dc",
                backend,
            )
        return self._for_bodies(
            bodies,
            lambda shape: shape.get_mesh(
                self.xyz_min,
                self.xyz_max,
                resolution,
                mesher,
                device=self._build_device(),
                timer=timer,
                spacing=spacing,
            ),
            backend,
        )

    def _mesh_octree(
        self,
        bodies: str,
        resolution: int | None,
        spacing: float | None,
        surface: str,
        backend: str | None,
    ):
        """mesh() with mesher 'octree': every selected body and design in one mesher call."""
        from .octree.api import mesh_program

        names = self._selected_bodies(bodies)
        meshes = mesh_program(self, names, resolution, spacing, surface, backend)
        return meshes[None] if names == [None] else meshes

    def _selected_bodies(self, bodies: str) -> list[str | None]:
        """The bodies a batched mesher runs on: [None] for a single-body program.

        Args:
            bodies: 'render' (the YAML ``render`` subset) or 'all'.

        Returns:
            Body names, in output order.

        Raises:
            ValueError: bodies not 'render' or 'all'.
        """
        if bodies not in ("render", "all"):
            raise ValueError(f"bodies must be 'render' or 'all', got {bodies!r}.")
        self._build_shapes()
        if self._shapes is None:
            return [None]
        render = set(self.render_names)
        return [name for name in self._shapes if bodies == "all" or name in render]

    def feature_mesh(
        self,
        resolution: int | None = None,
        spacing: float | None = None,
        bodies: str = "render",
        **settings: Any,
    ):
        """Sharp-edge mesh with labels: triangles per CAD face, sharp edges as ordered curves, corners.

        Runs torchcad.sharp (extract -> build -> improve) once for every body and design (each body x design a
        slot, as the batched DMC), then drops unused nodes and builds the labels. Not differentiable. The grid
        size works as in mesh().

        Args:
            resolution: DMC grid resolution, overrides the YAML bounds resolution.
            spacing: DMC cell size in model units, instead of resolution.
            bodies: 'render' (default: the YAML ``render`` subset) or 'all'.
            **settings: Mesher settings, the fields of torchcad.sharp.Config by name (defaults: Config's).

        Returns:
            (FeatureMeshResult | dict[str, FeatureMeshResult]): Single-body output returns a
                FeatureMeshResult; multi-body output returns a dict keyed by body name. Each holds one
                mesh and labels per design of its body.

        Raises:
            ValueError: An unknown setting, or bodies not 'render'/'all'.
        """
        from dataclasses import fields

        from .sharp.config import Config
        from .sharp.feature import feature_meshes

        known = {f.name for f in fields(Config)}
        unknown = sorted(set(settings) - known)
        if unknown:
            raise ValueError(
                f"Unknown feature_mesh settings {unknown}. Valid: {sorted(known)}."
            )
        names = self._selected_bodies(bodies)
        config = Config(**settings)
        resolution, spacing = self._grid_size(resolution, spacing)
        meshes = feature_meshes(self, names, resolution, spacing, config)
        return meshes[None] if names == [None] else meshes

    def volume_mesh(
        self,
        spacing: float | None = None,
        bodies: str = "render",
        resolution: int | None = None,
        backend: str | None = None,
        field_backend: str | None = None,
    ):
        """
        Extract a tet mesh of the CAD program by isosurface stuffing.

        Uses the YAML 'bounds'. The lattice planes lie at bounds min + k * spacing, so a flat
        face is meshed exactly when it lies on such a plane. The grid size is spacing or
        resolution (at most one); if neither is given, the YAML bounds resolution is used.

        Args:
            spacing: Lattice spacing (tet size), in model units.
            bodies: 'render' (default) meshes only the YAML ``render`` subset (all output
                bodies if ``render`` is absent). 'all' meshes every output body.
            resolution: Cells across the largest bounds extent, instead of spacing.
            backend: Field evaluation, as in mesh.
            field_backend: Deprecated name of backend.

        Returns:
            Single body: VolumeMeshResult
            Multi-body: Dict[str, VolumeMeshResult] keyed by body name

        Raises:
            ValueError: If bodies is not 'render'/'all'
        """
        _, backend = renamed_mesher_args(
            "CADProgram.volume_mesh", None, backend, field_backend
        )
        resolution, spacing = self._grid_size(resolution, spacing)
        return self._for_bodies(
            bodies,
            lambda shape: shape.get_volume_mesh(
                self.xyz_min,
                self.xyz_max,
                spacing,
                device=self._build_device(),
                resolution=resolution,
            ),
            backend,
        )

    def point_cloud(
        self,
        resolution: int | None = None,
        spacing: float | None = None,
        snap_steps: int = 1,
        uniform: bool = True,
        generator: torch.Generator | None = None,
        bodies: str = "render",
        backend: str | None = None,
        field_backend: str | None = None,
    ):
        """
        Sample surface points of the CAD program, about one per spacing^2 of area.

        Differentiable: points move with the surface and normals carry grad (see
        pointcloud/core.py). Uses the YAML 'bounds'. The grid size is resolution or spacing (at
        most one); if neither is given, the YAML bounds resolution is used.

        Args:
            resolution: Cells across the largest bounds extent.
            spacing: Cell size in model units, instead of resolution.
            snap_steps: Snap cycles of one move and one field call (at least 1; 3 reaches float32 precision).
            uniform: If True, subsample to about uniform density for all face orientations.
            generator: Random generator for the subsampling.
            bodies: 'render' (default) samples only the YAML ``render`` subset (all output
                bodies if ``render`` is absent). 'all' samples every output body.
            backend: Field evaluation, as in mesh. Batched programs (B > 1) query each design at
                its own points, which the compiled kernel does not take: they run eager.
            field_backend: Deprecated name of backend.

        Returns:
            Single body: PointCloudResult
            Multi-body: Dict[str, PointCloudResult] keyed by body name, each body sampled alone

        Raises:
            ValueError: If bodies is not 'render'/'all'
        """
        _, backend = renamed_mesher_args(
            "CADProgram.point_cloud", None, backend, field_backend
        )
        resolution, spacing = self._grid_size(resolution, spacing)
        return self._for_bodies(
            bodies,
            lambda shape: shape.get_point_cloud(
                self.xyz_min,
                self.xyz_max,
                resolution=resolution,
                spacing=spacing,
                snap_steps=snap_steps,
                uniform=uniform,
                generator=generator,
                device=self._build_device(),
            ),
            backend,
        )

    def _grid_size(
        self, resolution: int | None, spacing: float | None
    ) -> tuple[int | None, float | None]:
        """(resolution, spacing) with at most one given; neither -> YAML bounds resolution."""
        if resolution is not None and spacing is not None:
            raise ValueError(
                f"Give at most one of resolution and spacing, got resolution={resolution}, "
                f"spacing={spacing}."
            )
        if resolution is None and spacing is None:
            return self.resolution, None
        return resolution, spacing

    def _for_bodies(
        self,
        bodies: str,
        extract: Callable[[Shape], Any],
        backend: str | None = None,
    ):
        """extract(shape) for the single output, or {name: extract(shape)} for multi-body.

        The shape evaluates its field through the compiler dispatch (body_shape):
        compiled by default, eager for backend="eager".
        """
        from .compiler.dispatch import body_shape

        if bodies not in ("render", "all"):
            raise ValueError(f"bodies must be 'render' or 'all', got {bodies!r}.")

        self._build_shapes()

        if self._shapes is not None:
            # Multi-body output — skip non-render bodies unless bodies='all'.
            selected = set(self._shapes) if bodies == "all" else set(self.render_names)
            return {
                name: extract(body_shape(self, name, backend))
                for name in self._shapes
                if name in selected
            }
        if self._shape is None:
            raise RuntimeError(
                "Neither single shape output nor multi shape output is available"
            )
        return extract(body_shape(self, None, backend))

    def visualize(
        self,
        mesh_or_meshes: MeshResult | dict[str, MeshResult] | None = None,
        origin: bool = True,
        show_edges: bool = False,
        color: str | None = None,
        colors: dict[str, str] | None = None,
        show_bounds: bool = True,
        outlines: bool = False,
        show_curves: bool = False,
        show_workplanes: bool = False,
        sdf_slice: str | None = None,
        raster_slice: str | None = None,
        raster_epsilon: float = 0.01,
        raster_resolution: int | None = None,
        field_slices: "list[FieldSlice] | FieldSlice | None" = None,
        isocontour: list | None = None,
        isocontour_normals: bool = False,
        vlm=None,
        ll=None,
        batch_idx: int = 0,
    ):
        """
        Visualize pre-computed mesh(es) and/or interactive SDF slice using PyVista.

        **Box fast-path**: If ``mesh_or_meshes`` is None and no overlays are
        requested, the config is checked for box-only composition (box/box_sharp
        primitives under union, translate, scale, mirror). When detected, boxes
        are rendered directly with ``pv.Box()`` — no ``mesh()`` call needed::

            prog = CADProgram.load_from_yaml("buildings.yaml")
            prog.visualize()  # instant if all shapes are boxes

        Args:
            mesh_or_meshes: Either MeshResult (single-body), Dict[str, MeshResult] (multi-body),
                           or None (box fast-path / slice-only mode). Default: None.
            origin: Show origin reference planes (default: True)
            show_edges: Show wireframe edges (default: False)
            outlines: Draw black silhouette and crease lines (default: False)
            color: Mesh color for single-body (default: 'lightgrey')
            colors: Color dict for multi-body (default: auto-assign from palette)
            show_bounds: Show bounding box wireframe (default: True)
            show_curves: Show YAML-defined curves and control points (default: False)
            show_workplanes: Show YAML-defined workplanes with normal/axis arrows (default: False)
            sdf_slice: Interactive SDF slice plane - 'xy', 'xz', 'yz', or None (default: None).
                       Adds a draggable plane widget that shows SDF values as a heatmap with
                       isolines and a bold zero-level contour.
            raster_slice: Interactive B/W raster occupancy slice - 'xy', 'xz', 'yz', or None
                       (default: None). Adds a draggable plane widget showing sigmoid occupancy
                       as black (inside) on white (outside).
            raster_epsilon: Sigmoid sharpness for raster_slice (default: 0.01). Use a very
                       small value (e.g. 1e-8) for hard black/white pixels.
            raster_resolution: Grid resolution for raster_slice (default: None → 5 * bounds resolution).
            field_slices: Pre-computed 2D scalar field(s) to overlay on the scene. Pass a single
                       FieldSlice or a list of them. Each is rendered as a static colored grid
                       at its specified plane and offset. Useful for visualizing external simulation
                       results (wind, stress, temperature) alongside the CAD geometry.
            isocontour: List of IsocontourResult from prog.isocontour() to overlay as 3D
                        polylines (default: None). Each contour is drawn as a closed line in
                        3D at its station position.
            isocontour_normals: If True, show outward normal arrows on isocontour lines
                        (default: False). Requires isocontour to be provided.
            vlm (Any): An analysis-result overlay with an ``add_to_plotter(plotter)`` method
                        (e.g. the VLMResult from solve_wing_vlm). The mesh is drawn
                        semi-transparent and the overlay is added on top.
            ll (Any): A lifting-line overlay with an ``add_to_plotter(plotter)`` method
                        (the LiftingLineResult from solve_wing_lifting_line). Drawn
                        like ``vlm``: the mesh goes semi-transparent and the span
                        loading is added on top.
            batch_idx: Which batch element to use for SDF/raster slice and isocontour display (default: 0)

        Returns:
            (pyvista.Plotter): PyVista plotter object

        Example:
            # Single-body with mesh
            mesh = prog.mesh(mesher='skimage')
            prog.visualize(mesh, origin=True, color='red')

            # Mesh + interactive SDF slice
            mesh = prog.mesh(mesher='skimage')
            prog.visualize(mesh, sdf_slice='xy')

            # Slice only (no mesh needed)
            prog.visualize(sdf_slice='xy')

            # Mesh + isocontour overlay
            mesh = prog.mesh(mesher='skimage')
            contours = prog.isocontour(plane='xz', stations=[0.0, 0.5, 1.0], normal_mode='in_plane')
            prog.visualize(mesh, isocontour=contours, isocontour_normals=True)

            # Multi-body
            meshes = prog.mesh(mesher='skimage')
            prog.visualize(meshes, colors={'bracket': 'blue', 'bolt': 'green'})

            # With batch selection
            prog.visualize(sdf_slice='xz', batch_idx=2)
        """
        from .render.pyvista import (
            _add_sdf_slice_widget,
            _create_plotter,
            render_mesh_result,
            render_meshes,
        )

        # Default per-body colors from the YAML shape `color:` hints; an explicit
        # runtime `colors=`/`color=` arg overrides per body.
        _default_colors = self.output_colors
        colors = {**_default_colors, **(colors or {})}
        if color is None and not self.is_multi_body:
            names = self.body_names
            if names:
                color = _default_colors.get(names[0])

        if isocontour_normals and isocontour is None:
            raise ValueError(
                "isocontour_normals=True requires isocontour results.\n\n"
                "Usage:\n"
                "  contours = prog.isocontour(plane='xz', stations=[0.0], normal_mode='in_plane')\n"
                "  prog.visualize(mesh, isocontour=contours, isocontour_normals=True)"
            )

        has_overlay = (
            sdf_slice is not None
            or raster_slice is not None
            or isocontour is not None
            or field_slices is not None
            or vlm is not None
            or ll is not None
        )
        if mesh_or_meshes is None and not has_overlay:
            # Box fast-path: if the config is box-only, render directly
            # with pv.Box() — no SDF evaluation or meshing needed.
            from .render.box_detect import extract_boxes

            boxes = extract_boxes(
                self.config, self.params, self.batch_size, batch_idx=batch_idx
            )
            if boxes is not None:
                from .render.pyvista import render_boxes

                return render_boxes(
                    boxes,
                    show=True,
                    origin=origin,
                    show_bounds=show_bounds,
                    xyz_min=self.xyz_min,
                    xyz_max=self.xyz_max,
                    color=color,
                    colors=colors,
                    show_edges=show_edges,
                    outlines=outlines,
                )

            raise ValueError(
                "visualize() requires a mesh for non-box shapes.\n\n"
                "Usage:\n"
                "  mesh = prog.mesh(mesher='skimage')\n"
                "  prog.visualize(mesh)                     # mesh only\n"
                "  prog.visualize(mesh, sdf_slice='xy')     # mesh + SDF slice\n"
                "  prog.visualize(raster_slice='xy')        # B/W raster only\n"
                "  prog.visualize(field_slices=my_field)     # field overlay only\n"
                "  contours = prog.isocontour(plane='xz', stations=[0.0], normal_mode='in_plane')\n"
                "  prog.visualize(mesh, isocontour=contours)  # mesh + contours\n\n"
                "Tip: If your config uses only box/box_sharp primitives (with union,\n"
                "translate, scale, mirror), prog.visualize() works without mesh()."
            )

        # Prepare curve data if requested
        curves_data = self._prepare_curves_data() if show_curves else None
        # Prepare workplane data if requested
        workplanes_data = self._prepare_workplanes_data() if show_workplanes else None

        plotter = None
        has_slice = (
            sdf_slice is not None
            or raster_slice is not None
            or field_slices is not None
            or vlm is not None
            or ll is not None
        )
        mesh_opacity = 0.3 if has_slice else 1.0

        # Type detection and routing for mesh
        if mesh_or_meshes is not None:
            if isinstance(mesh_or_meshes, dict):
                # Multi-body: Dict[str, MeshResult]
                for name, mesh in mesh_or_meshes.items():
                    if not isinstance(mesh, MeshResult):
                        raise TypeError(
                            f"Multi-body dict expects Dict[str, MeshResult], "
                            f"but '{name}' has type {type(mesh).__name__}"
                        )
                show = not has_slice  # don't show yet if adding slice
                plotter = render_meshes(
                    mesh_or_meshes,
                    show=show,
                    origin=origin,
                    show_edges=show_edges,
                    colors=colors,
                    show_bounds=show_bounds,
                    curves_data=curves_data,
                    workplanes_data=workplanes_data,
                    opacity=mesh_opacity,
                    outlines=outlines,
                )

            elif isinstance(mesh_or_meshes, MeshResult):
                # Single-body: MeshResult
                mesh_color = color or "lightgrey"
                show = not has_slice  # don't show yet if adding slice
                plotter = render_mesh_result(
                    mesh_or_meshes,
                    show=show,
                    origin=origin,
                    show_edges=show_edges,
                    color=mesh_color,
                    show_bounds=show_bounds,
                    curves_data=curves_data,
                    workplanes_data=workplanes_data,
                    opacity=mesh_opacity,
                    outlines=outlines,
                )

            elif isinstance(mesh_or_meshes, tuple):
                raise TypeError(
                    "visualize() expects MeshResult, not raw (verts, faces) tuple.\n\n"
                    "Correct usage:\n"
                    "  mesh = prog.mesh(mesher='skimage')\n"
                    "  prog.visualize(mesh)"
                )

            elif isinstance(mesh_or_meshes, list):
                raise TypeError(
                    "visualize() does not support batched meshes (List[MeshResult]).\n\n"
                    "To visualize from a batch:\n"
                    "  meshes = prog.mesh(...)  # Returns List[MeshResult]\n"
                    "  prog.visualize(meshes[0])  # Visualize specific item"
                )

            else:
                raise TypeError(
                    f"visualize() expects MeshResult or Dict[str, MeshResult], "
                    f"got {type(mesh_or_meshes).__name__}.\n\n"
                    f"Correct usage:\n"
                    f"  mesh = prog.mesh(mesher='skimage')\n"
                    f"  prog.visualize(mesh)"
                )

        # Add SDF slice widget if requested
        if sdf_slice is not None:
            self._build_shapes()

            # Get SDF function (via Shape.__call__ which handles [N,3] -> [1,N,3])
            if self._shapes is not None:
                first_name = next(iter(self._shapes.keys()))
                if len(self._shapes) > 1:
                    print(
                        f"Warning: Multi-body output. Using '{first_name}' for SDF slice."
                    )
                sdf_fn = self._shapes[first_name]
            else:
                if self._shape is None:
                    raise RuntimeError("visualize: Undefined single-body shape")
                sdf_fn = self._shape

            slice_resolution = 5 * self.resolution

            # Create fresh plotter if no mesh was provided
            if plotter is None:
                plotter = _create_plotter()
                plotter.add_axes()
                if origin:
                    from .render.pyvista import _add_bounding_box, _add_origin_reference

                    bounds = (
                        self.xyz_min[0],
                        self.xyz_max[0],
                        self.xyz_min[1],
                        self.xyz_max[1],
                        self.xyz_min[2],
                        self.xyz_max[2],
                    )
                    _add_origin_reference(plotter, bounds)
                    if show_bounds:
                        _add_bounding_box(
                            plotter,
                            self.xyz_min,
                            self.xyz_max,
                            color="black",
                            line_width=0.5,
                        )

            _add_sdf_slice_widget(
                plotter,
                sdf_fn,
                self.xyz_min,
                self.xyz_max,
                plane=sdf_slice,
                slice_resolution=slice_resolution,
                batch_idx=batch_idx,
            )

        # Add raster occupancy slice widget if requested
        if raster_slice is not None:
            from .render.pyvista import _add_raster_slice_widget

            self._build_shapes()

            if self._shapes is not None:
                first_name = next(iter(self._shapes.keys()))
                if len(self._shapes) > 1:
                    print(
                        f"Warning: Multi-body output. Using '{first_name}' for raster slice."
                    )
                sdf_fn = self._shapes[first_name]
            else:
                if self._shape is None:
                    raise RuntimeError("visualize: Undefined single-body shape")
                sdf_fn = self._shape

            slice_resolution = (
                raster_resolution
                if raster_resolution is not None
                else 5 * self.resolution
            )

            if plotter is None:
                plotter = _create_plotter()
                plotter.add_axes()
                if origin:
                    from .render.pyvista import _add_bounding_box, _add_origin_reference

                    bounds = (
                        self.xyz_min[0],
                        self.xyz_max[0],
                        self.xyz_min[1],
                        self.xyz_max[1],
                        self.xyz_min[2],
                        self.xyz_max[2],
                    )
                    _add_origin_reference(plotter, bounds)
                    if show_bounds:
                        _add_bounding_box(
                            plotter,
                            self.xyz_min,
                            self.xyz_max,
                            color="black",
                            line_width=0.5,
                        )

            _add_raster_slice_widget(
                plotter,
                sdf_fn,
                self.xyz_min,
                self.xyz_max,
                plane=raster_slice,
                slice_resolution=slice_resolution,
                batch_idx=batch_idx,
                epsilon=raster_epsilon,
            )

        # Add pre-computed field slices if provided
        if field_slices is not None:
            from .render.field_slice import FieldSlice
            from .render.pyvista import _add_field_slice

            # Normalize to list
            if isinstance(field_slices, FieldSlice):
                field_slices = [field_slices]

            if plotter is None:
                plotter = _create_plotter()
                plotter.add_axes()
                if origin:
                    from .render.pyvista import _add_bounding_box, _add_origin_reference

                    bounds = (
                        self.xyz_min[0],
                        self.xyz_max[0],
                        self.xyz_min[1],
                        self.xyz_max[1],
                        self.xyz_min[2],
                        self.xyz_max[2],
                    )
                    _add_origin_reference(plotter, bounds)
                    if show_bounds:
                        _add_bounding_box(
                            plotter,
                            self.xyz_min,
                            self.xyz_max,
                            color="black",
                            line_width=0.5,
                        )

            # Validate extents against program bounds
            _PLANE_AXES = {
                "xy": (0, 1, 2),
                "xz": (0, 2, 1),
                "yz": (1, 2, 0),
            }
            axis_names = ["x", "y", "z"]

            for i, fs in enumerate(field_slices):
                if fs.plane not in _PLANE_AXES:
                    raise ValueError(
                        f"FieldSlice plane must be 'xy', 'xz', or 'yz', got '{fs.plane}'"
                    )
                ax_u, ax_v, ax_n = _PLANE_AXES[fs.plane]
                (u_min, u_max), (v_min, v_max) = fs.extents
                violations = []
                if u_min < self.xyz_min[ax_u] or u_max > self.xyz_max[ax_u]:
                    violations.append(
                        f"{axis_names[ax_u]}: field [{u_min}, {u_max}] vs bounds "
                        f"[{self.xyz_min[ax_u]}, {self.xyz_max[ax_u]}]"
                    )
                if v_min < self.xyz_min[ax_v] or v_max > self.xyz_max[ax_v]:
                    violations.append(
                        f"{axis_names[ax_v]}: field [{v_min}, {v_max}] vs bounds "
                        f"[{self.xyz_min[ax_v]}, {self.xyz_max[ax_v]}]"
                    )
                if fs.offset < self.xyz_min[ax_n] or fs.offset > self.xyz_max[ax_n]:
                    violations.append(
                        f"{axis_names[ax_n]} (offset): {fs.offset} vs bounds "
                        f"[{self.xyz_min[ax_n]}, {self.xyz_max[ax_n]}]"
                    )
                if violations:
                    raise ValueError(
                        f"FieldSlice '{fs.name}' extents exceed program bounds.\n"
                        + "\n".join(f"  {v}" for v in violations)
                        + "\nAdjust the field extents or the program bounds to match."
                    )

                _add_field_slice(
                    plotter,
                    fs,
                    batch_idx=batch_idx,
                    actor_name=f"field_slice_{i}_{fs.name}",
                )

        # Add isocontour polylines if provided
        if isocontour is not None:
            from .measure.isocontour import IsocontourResult
            from .measure.quadtree import _axis_mapping

            if plotter is None:
                plotter = _create_plotter()
                plotter.add_axes()
                if origin:
                    from .render.pyvista import _add_bounding_box, _add_origin_reference

                    bounds = (
                        self.xyz_min[0],
                        self.xyz_max[0],
                        self.xyz_min[1],
                        self.xyz_max[1],
                        self.xyz_min[2],
                        self.xyz_max[2],
                    )
                    _add_origin_reference(plotter, bounds)
                    if show_bounds:
                        _add_bounding_box(
                            plotter,
                            self.xyz_min,
                            self.xyz_max,
                            color="black",
                            line_width=0.5,
                        )

            import numpy as np
            import pyvista as pv

            # Uniform arrow scale from program bounds (not per-polyline)
            domain_diag = float(
                np.linalg.norm(np.array(self.xyz_max) - np.array(self.xyz_min))
            )
            normal_scale = domain_diag * 0.02

            for result in isocontour:
                if not isinstance(result, IsocontourResult):
                    raise TypeError(
                        f"isocontour list must contain IsocontourResult, "
                        f"got {type(result).__name__}"
                    )

                axis_idx, u_idx, v_idx, _, _ = _axis_mapping(result.axis)
                b = min(batch_idx, len(result.polylines) - 1)

                for poly in result.polylines[b]:
                    pts_2d = poly.detach().cpu().numpy()
                    K = len(pts_2d)
                    if K < 2:
                        continue

                    # Lift 2D contour to 3D
                    pts_3d = np.zeros((K + 1, 3))
                    pts_3d[:K, u_idx] = pts_2d[:, 0]
                    pts_3d[:K, v_idx] = pts_2d[:, 1]
                    pts_3d[:K, axis_idx] = result.station
                    pts_3d[K] = pts_3d[0]  # close the loop

                    line = pv.lines_from_points(pts_3d)
                    plotter.add_mesh(line, color="black", line_width=3)

                if isocontour_normals:
                    for poly_i, poly in enumerate(result.polylines[b]):
                        if poly_i >= len(result.normals[b]):
                            continue
                        norms = result.normals[b][poly_i]
                        pts_2d = poly.detach().cpu().numpy()
                        n_2d = norms.detach().cpu().numpy()
                        K = len(pts_2d)
                        step = max(1, K // 30)

                        # Build 3D arrows
                        idxs = list(range(0, K, step))
                        origins_3d = np.zeros((len(idxs), 3))
                        dirs_3d = np.zeros_like(origins_3d)
                        for j, idx in enumerate(idxs):
                            origins_3d[j, u_idx] = pts_2d[idx, 0]
                            origins_3d[j, v_idx] = pts_2d[idx, 1]
                            origins_3d[j, axis_idx] = result.station
                            if n_2d.shape[1] == 3:
                                # 3D normals: already in xyz space
                                dirs_3d[j] = n_2d[idx]
                            else:
                                # In-plane normals: lift to 3D
                                dirs_3d[j, u_idx] = n_2d[idx, 0]
                                dirs_3d[j, v_idx] = n_2d[idx, 1]

                        arrows = pv.PolyData(origins_3d)
                        arrows["vectors"] = dirs_3d
                        arrows.set_active_vectors("vectors")
                        glyphs = arrows.glyph(
                            orient="vectors",
                            scale=False,
                            factor=normal_scale,
                        )
                        plotter.add_mesh(glyphs, color="grey", opacity=0.6)

        # Add a VLM (or other analysis) overlay that knows how to draw itself.
        if vlm is not None:
            if plotter is None:
                plotter = _create_plotter()
                plotter.add_axes()
            vlm.add_to_plotter(plotter)

        # Add a lifting-line span-loading overlay.
        if ll is not None:
            if plotter is None:
                plotter = _create_plotter()
                plotter.add_axes()
            ll.add_to_plotter(plotter)

        # Show if not already shown by slice widget
        if (
            has_slice
            and plotter is not None
            or (
                isocontour is not None
                and mesh_or_meshes is None
                and not has_slice
                and plotter is not None
            )
        ):
            plotter.show()

        return plotter

    def compute_volume(
        self, mesh_result: MeshResult | dict[str, MeshResult]
    ) -> Tensor | dict[str, Tensor]:
        """
        Compute volume from surface mesh using divergence theorem.

        This method only works with surface meshes (requires faces). For watertight
        surface meshes, volume is computed by summing signed tetrahedra formed by
        each triangle and the origin. Higher mesh resolution produces more accurate
        results.

        Args:
            mesh_result: MeshResult from mesh() call. Can be:
                - Single MeshResult (single body, no batch)
                - Dict[str, MeshResult] (multi-body, no batch)
                - List[MeshResult] (single body, batched)
                - List[Dict[str, MeshResult]] (multi-body, batched)

        Returns:
            - Single body, no batch: Tensor (scalar)
            - Single body, batched: Tensor shape [B]
            - Multi-body, no batch: Dict[str, Tensor] (scalars)
            - Multi-body, batched: Dict[str, Tensor] shape [B]

        Raises:
            ValueError: If mesh has no faces (tet-only mesh)
            ValueError: If shape is 2D (infinite volume)

        Examples:
            >>> # Single body
            >>> prog = CADProgram.load_from_yaml("examples/core/yaml/sphere.yaml")
            >>> mesh = prog.mesh(mesher='skimage')
            >>> volume = prog.compute_volume(mesh)
            >>> print(volume)  # tensor(33.5103) for r=2 sphere

            >>> # Multi-body
            >>> prog = CADProgram.load_from_yaml("examples/core/yaml/assembly.yaml")
            >>> meshes = prog.mesh(mesher='skimage')
            >>> volumes = prog.compute_volume(meshes)
            >>> print(volumes)  # {'bracket': tensor(4.0), 'bolt': tensor(0.113)}

            >>> # Batched
            >>> prog_batch = prog.with_params(radius=torch.linspace(1.0, 2.0, 10))
            >>> meshes = prog_batch.mesh(mesher='skimage')
            >>> volumes = prog_batch.compute_volume(meshes)
            >>> print(volumes.shape)  # torch.Size([10])
        """
        # Validate shape is 3D (check self._shape or self._shapes)
        if not self.is_multi_body:
            if self._shape is None:
                raise RuntimeError(
                    "Computation of volume for undefined single body shape"
                )
            if self._shape.plane is not None:
                raise ValueError(
                    f"Cannot compute volume for 2D shape in plane '{self._shape.plane}'. "
                    f"Volume is infinite for 2D shapes (circle, rectangle). "
                    f"Only 3D shapes (sphere, box, etc.) have finite volume."
                )
        else:
            named_shapes = self._shapes.items() if self._shapes is not None else ()
            for name, shape in named_shapes:
                if shape.plane is not None:
                    raise ValueError(
                        f"Cannot compute volume for 2D shape '{name}' in plane '{shape.plane}'. "
                        f"Volume is infinite for 2D shapes. Only 3D shapes have finite volume."
                    )

        # Handle different input types
        if isinstance(mesh_result, dict):
            # Multi-body: Dict[str, MeshResult]
            volumes = {}
            for name, mesh in mesh_result.items():
                if mesh.faces is None:
                    raise ValueError(
                        f"Body '{name}': MeshResult contains no surface mesh. "
                        f"Need faces for volume computation."
                    )
                if mesh.batch_size == 1:
                    volumes[name] = _compute_volume_from_mesh(
                        mesh.vertices[0], mesh.faces[0]
                    )
                else:
                    vols = [
                        _compute_volume_from_mesh(mesh.vertices[b], mesh.faces[b])
                        for b in range(mesh.batch_size)
                    ]
                    volumes[name] = torch.stack(vols)
            return volumes

        # Single body: MeshResult (batch_size >= 1)
        if mesh_result.faces is None:
            raise ValueError(
                "MeshResult contains no surface mesh. "
                "Need faces for volume computation."
            )
        if mesh_result.batch_size == 1:
            return _compute_volume_from_mesh(
                mesh_result.vertices[0],
                mesh_result.faces[0],
            )
        return torch.stack(
            [
                _compute_volume_from_mesh(mesh_result.vertices[b], mesh_result.faces[b])
                for b in range(mesh_result.batch_size)
            ]
        )

    def compute_surface_area(
        self,
        mesh_result: MeshResult | dict[str, MeshResult] | list[MeshResult],
        return_flux: bool = False,
    ) -> (
        Tensor
        | dict[str, Tensor]
        | tuple[Tensor, Tensor]
        | tuple[dict[str, Tensor], dict[str, Tensor]]
    ):
        """
        Compute surface area from triangle mesh. Higher mesh resolution produces
        more accurate results.

        Optionally also computes normal flux, a differentiable measure of mesh
        closure. For a watertight mesh, flux should be ~0. Non-zero flux indicates
        holes or boundary edges.

        Args:
            mesh_result: MeshResult from mesh() call. Can be:
                - Single MeshResult (single body, no batch)
                - Dict[str, MeshResult] (multi-body, no batch)
                - List[MeshResult] (single body, batched)
                - List[Dict[str, MeshResult]] (multi-body, batched)
            return_flux: If True, also return normal flux loss (default: False)

        Returns:
            If return_flux=False:
                - Single body, no batch: Tensor (scalar)
                - Single body, batched: Tensor shape [B]
                - Multi-body, no batch: Dict[str, Tensor] (scalars)
                - Multi-body, batched: Dict[str, Tensor] shape [B]
            If return_flux=True:
                - Single body, no batch: (area: Tensor, flux: Tensor)
                - Single body, batched: (areas: Tensor[B], fluxes: Tensor[B])
                - Multi-body: (areas_dict, fluxes_dict)

        Raises:
            ValueError: If mesh has no faces (tet-only mesh)
            ValueError: If shape is 2D (infinite surface area)

        Examples:
            >>> # Single body
            >>> prog = CADProgram.load_from_yaml("examples/core/yaml/sphere.yaml")
            >>> mesh = prog.mesh(mesher='skimage')
            >>> area = prog.compute_surface_area(mesh)
            >>> print(area)  # tensor(50.265) for r=2 sphere

            >>> # With flux (for watertightness checking)
            >>> area, flux = prog.compute_surface_area(mesh, return_flux=True)
            >>> print(f"Area: {area}, Flux: {flux}")  # flux ~0 for watertight

            >>> # Batched
            >>> prog_batch = prog.with_params(radius=torch.linspace(1.0, 2.0, 10))
            >>> meshes = prog_batch.mesh(mesher='skimage')
            >>> areas = prog_batch.compute_surface_area(meshes)
            >>> print(areas.shape)  # torch.Size([10])
        """
        # Validate shape is 3D
        if not self.is_multi_body:
            if self._shape is None:
                raise RuntimeError(
                    "Computation of surface area for undefined single body shape"
                )
            if self._shape.plane is not None:
                raise ValueError(
                    f"Cannot compute surface area for 2D shape in plane '{self._shape.plane}'. "
                    f"Surface area is infinite for 2D shapes (circle, rectangle). "
                    f"Only 3D shapes (sphere, box, etc.) have finite surface area."
                )
        else:
            named_shapes = self._shapes.items() if self._shapes is not None else ()
            for name, shape in named_shapes:
                if shape.plane is not None:
                    raise ValueError(
                        f"Cannot compute surface area for 2D shape '{name}' in plane '{shape.plane}'. "
                        f"Surface area is infinite for 2D shapes. Only 3D shapes have finite surface area."
                    )

        # Handle different input types
        # NEW: MeshResult always contains lists (batch_size >= 1)
        if isinstance(mesh_result, dict):
            # Multi-body
            areas_by_body = {}
            fluxes_by_body = {}
            for name, mesh in mesh_result.items():
                if mesh.faces is None:
                    raise ValueError(
                        f"Body '{name}': MeshResult contains no surface mesh. "
                        f"Surface area computation requires surface mesh faces."
                    )

                # Compute area (and flux) for each batch element
                areas = []
                fluxes = []
                for b in range(mesh.batch_size):
                    if return_flux:
                        area, flux = _compute_surface_area_and_flux_from_mesh(
                            mesh.vertices[b], mesh.faces[b]
                        )
                        fluxes.append(flux)
                    else:
                        area = _compute_surface_area_from_mesh(
                            mesh.vertices[b], mesh.faces[b]
                        )
                    areas.append(area)

                if mesh.batch_size == 1:
                    # Return scalar for single batch
                    areas_by_body[name] = areas[0]
                    if return_flux:
                        fluxes_by_body[name] = fluxes[0]
                else:
                    # Return stacked tensor for multiple batches
                    areas_by_body[name] = torch.stack(areas)
                    if return_flux:
                        fluxes_by_body[name] = torch.stack(fluxes)

            if return_flux:
                return areas_by_body, fluxes_by_body
            return areas_by_body

        # Single body
        if isinstance(mesh_result, list):
            raise TypeError("Got multi-body mesh result in single body mode")
        if mesh_result.faces is None:
            raise ValueError(
                "MeshResult contains no surface mesh. "
                "Surface area computation requires surface mesh faces."
            )

        # Compute area (and flux) for each batch element
        areas = []
        fluxes = []
        for b in range(mesh_result.batch_size):
            if return_flux:
                area, flux = _compute_surface_area_and_flux_from_mesh(
                    mesh_result.vertices[b], mesh_result.faces[b]
                )
                fluxes.append(flux)
            else:
                area = _compute_surface_area_from_mesh(
                    mesh_result.vertices[b], mesh_result.faces[b]
                )
            areas.append(area)

        if mesh_result.batch_size == 1:
            # Return scalar for single batch
            if return_flux:
                return areas[0], fluxes[0]
            return areas[0]
        # Return stacked tensor [B] for multiple batches
        if return_flux:
            return torch.stack(areas), torch.stack(fluxes)
        return torch.stack(areas)

    def is_watertight(
        self, mesh_result: MeshResult | dict[str, MeshResult]
    ) -> bool | list[bool] | dict[str, bool | list[bool]]:
        """
        Check if a mesh is watertight (every edge shared by exactly 2 faces).

        Args:
            mesh_result: MeshResult from mesh() call

        Returns:
            - Single body, batch_size=1: bool
            - Single body, batch_size>1: List[bool]
            - Multi-body, batch_size=1: Dict[str, bool]
            - Multi-body, batch_size>1: Dict[str, List[bool]]
        """
        if isinstance(mesh_result, dict):
            results = {}
            for name, mesh in mesh_result.items():
                if mesh.faces is None:
                    raise ValueError(f"Body '{name}': no surface mesh")
                batch_results = [
                    _is_watertight(mesh.faces[b]) for b in range(mesh.batch_size)
                ]
                results[name] = (
                    batch_results[0] if mesh.batch_size == 1 else batch_results
                )
            return results
        if mesh_result.faces is None:
            raise ValueError("No surface mesh")
        results_l = [
            _is_watertight(mesh_result.faces[b]) for b in range(mesh_result.batch_size)
        ]
        return results_l[0] if mesh_result.batch_size == 1 else results_l

    def _merge_imported_massive_parts(
        self,
        densities: dict[str, float],
        overrides: dict[str, MassOverride],
    ) -> None:
        """Extend ``densities``/``overrides`` in place with one level of
        imported sub-programs' massive parts, namespaced ``ns.node_name``
        (matching the ``with_params("ns.param")`` convention).

        Requires ``self._sub_programs`` to already be populated (call after
        ``self._build_shapes()``). v1 supports only ONE level of import for
        mass properties: a sub-program that itself imports a file declaring
        massive parts (a "grandchild") raises a clear error rather than
        silently reporting an incomplete total.

        Args:
            densities: Parent's own ``shape_densities`` dict, extended in
                place with ``ns.name -> density`` for each retained
                sub-program's own massive parts.
            overrides: Parent's own ``mass_property_overrides`` dict,
                extended in place the same way.

        Raises:
            ValueError: If a sub-program itself imports a file with massive
                parts (nested import, unsupported in v1), or if a
                sub-program's batch_size/device diverges from the parent's
                (should not happen through normal YAML/Python API usage --
                ``_resolve_imports`` forces both onto sub-programs at load
                time -- but checked defensively rather than silently mixing
                tensors across devices/batch sizes).
        """
        for ns, sub_prog in self._sub_programs.items():
            for gc_ns, gc_prog in sub_prog._sub_programs.items():
                gc_massive = set(gc_prog.shape_densities) | set(
                    gc_prog.mass_property_overrides
                )
                if gc_massive:
                    raise ValueError(
                        f"mass_properties(): import '{ns}' itself imports "
                        f"'{gc_ns}', which declares massive parts "
                        f"{sorted(gc_massive)}. Only one level of import is "
                        f"supported for mass properties in v1 -- declare "
                        f"massive parts directly in '{ns}''s own YAML "
                        f"(flatten the nested import), or import '{gc_ns}' "
                        "directly from the top-level assembly instead of "
                        "through an intermediate file."
                    )

            sub_densities = sub_prog.shape_densities
            sub_overrides = sub_prog.mass_property_overrides
            if not sub_densities and not sub_overrides:
                continue

            if (
                sub_prog.batch_size != self.batch_size
                or sub_prog._build_device() != self._build_device()
            ):
                raise ValueError(
                    f"mass_properties(): imported program '{ns}' has "
                    f"batch_size={sub_prog.batch_size}, "
                    f"device={sub_prog._build_device()}, but the parent program has "
                    f"batch_size={self.batch_size}, device={self._build_device()}. "
                    "Massive parts in an imported file must share "
                    "batch_size/device with the parent (this should not "
                    "normally happen -- CADProgram forces both onto "
                    "sub-programs at import time)."
                )

            for name, density in sub_densities.items():
                densities[f"{ns}.{name}"] = density
            for name, override in sub_overrides.items():
                overrides[f"{ns}.{name}"] = override

    def _massive_subtree_conflict(
        self, massive_names: set[str]
    ) -> "tuple[str, str] | None":
        """Find a massive node whose own config subtree contains ANOTHER
        massive node (a double-count -- see ``mass_properties``' USER
        DECISION note).

        Walks each massive node's ``shape``/``shapes`` refs recursively
        (everything the node is BUILT FROM, following the config graph, not
        built ``Shape`` objects). A dotted ref (``ns.name``) recurses into
        the owning sub-program's OWN ``shapes`` config (one level of
        import, matching the rest of the mass-properties import support);
        local refs found while inside a sub-program are re-namespaced under
        the same ``ns.`` so the recursion stays consistent.

        Args:
            massive_names: ``set(densities) | set(overrides)`` -- every
                node (local or ``ns.name``) declaring mass metadata.

        Returns:
            ``(outer_name, inner_name)`` for the first conflict found
            (``outer_name``'s subtree contains ``inner_name``), or ``None``.
        """

        def children_of(name: str) -> list[str]:
            if "." in name:
                ns, node = name.split(".", 1)
                sub_prog = self._sub_programs.get(ns)
                if sub_prog is None:
                    return []
                sdef = sub_prog.config.get("shapes", {}).get(node)
                prefix = f"{ns}."
            else:
                sdef = self.config.get("shapes", {}).get(name)
                prefix = ""
            if not isinstance(sdef, dict):
                return []
            refs: list[str] = []
            shape_ref = sdef.get("shape")
            if isinstance(shape_ref, str):
                refs.append(shape_ref)
            shapes_ref = sdef.get("shapes")
            if isinstance(shapes_ref, list):
                refs.extend(r for r in shapes_ref if isinstance(r, str))
            return [r if "." in r else f"{prefix}{r}" for r in refs]

        for outer in sorted(massive_names):
            visited: set[str] = set()
            stack = children_of(outer)
            while stack:
                child = stack.pop()
                if child in visited:
                    continue
                visited.add(child)
                if child in massive_names:
                    return outer, child
                stack.extend(children_of(child))
        return None

    def mass_properties(
        self,
        shapes: list[str] | None = None,
        resolution: int | None = None,
        mesher: Backend | None = None,
        backend: Backend | None = None,
    ) -> MassReport:
        """Aggregate mass/CG/inertia for every "massive part" in the program.

        A "massive part" is any shape node that declares ``density:``/
        ``material:`` or a ``mass_properties:`` override. Each massive part
        is meshed (or, for a fully-specified override, NOT meshed at all)
        exactly once in ITS OWN local frame, then posed into world via the
        exact affine recovered from its ``MassDatum`` (see
        ``torchcad.measure.moments`` and ``_build_single_shape``) and summed.

        Boolean-clipping caveat: a massive part later intersected/differenced
        by another shape is NOT re-clipped -- see ``MassReport``'s docstring.

        Multi-file assemblies: massive parts declared inside a file loaded
        via ``import:`` are discovered too, reported under the namespaced
        name ``ns.node_name`` (matching the ``with_params("ns.param")``
        convention) -- see ``_merge_imported_massive_parts``. Only ONE level
        of import is supported for mass properties in v1; a sub-program that
        itself imports a file declaring massive parts raises a clear error
        rather than silently omitting them.

        Args:
            shapes: Part (declaring node) names to report on. ``None``
                (default) reports on every massive part in the program.
            resolution: Mesh grid resolution for parts that need meshing.
                Defaults to the program's ``bounds.resolution`` (same
                fallback as ``mesh()``).
            mesher: ``'skimage'`` or ``'sparse-dmc'`` (default) mesher.
            backend: Deprecated name of mesher.

        Returns:
            A ``MassReport`` with per-part and total ``Moments`` (world
            frame, mass moments), plus a ``warnings`` list (e.g. a
            non-watertight part mesh -- moments still computed, not a hard
            failure).

        Raises:
            ValueError: If ``shapes`` names a node with no mass metadata; if
                the program declares no massive parts at all; if a massive
                part's frame can't be recovered (not reachable from
                ``output:``, or -- raised earlier, at build time, by
                ``ensure_no_datums`` -- it sits under a non-affine op like
                loft/extrude/revolve); or if a massive part is instanced
                (reached through more than one branch of the output graph);
                or if an imported sub-program itself imports a file
                declaring massive parts (nested import, unsupported in v1);
                or if an imported sub-program's batch_size/device diverges
                from the parent's.
        """
        mesher, _ = renamed_mesher_args(
            "CADProgram.mass_properties", mesher, backend, field=False
        )
        mesher = "sparse-dmc" if mesher is None else mesher
        densities = dict(self.shape_densities)
        overrides = dict(self.mass_property_overrides)

        if self.config.get("import"):
            # Massive parts declared inside an imported sub-program's own
            # YAML are otherwise invisible: shape_densities/
            # mass_property_overrides only scan self.config['shapes'], the
            # parent's own nodes. Building resolves imports and populates
            # self._sub_programs (harmless no-op if already built).
            self._build_shapes()
            self._merge_imported_massive_parts(densities, overrides)

        # YAML loading catches this at validate_shapes() time (load/validate
        # time -- see loader._validate_mass_metadata); this is the
        # Python-API/direct-CADProgram-construction safety net, since that
        # path never calls validate_shapes(). shape_densities/
        # mass_property_overrides are computed independently (each scans
        # for its own key only), so a node declaring BOTH would otherwise
        # silently take the override (a dead "override wins" precedence
        # that used to live in the per-part loop below -- removed in favor
        # of this hard error).
        both = sorted(set(densities) & set(overrides))
        if both:
            raise ValueError(
                f"mass_properties(): node(s) {both} declare both "
                "'density'/'material' and 'mass_properties'; the override "
                "REPLACES density-based measurement entirely -- pick one."
            )

        all_parts = set(densities) | set(overrides)

        # Double-count guard (USER DECISION: hard error): a massive node
        # whose config subtree (its `shape`/`shapes` refs, recursively --
        # i.e. everything it's BUILT FROM) contains another massive node
        # means the same physical material is counted twice when
        # mass_properties() sums independent per-massive-node moments (e.g.
        # `union(motor, esc)` where BOTH the union result and `motor` itself
        # declare density -- motor's volume is inside the union's volume).
        # Disjoint siblings (each declaring density, never one feeding into
        # the other) are unaffected.
        conflict = self._massive_subtree_conflict(all_parts)
        if conflict is not None:
            outer, inner = conflict
            raise ValueError(
                f"mass_properties(): node '{outer}' declares mass metadata "
                f"and its own config subtree contains another massive node "
                f"'{inner}' (also declaring density/material/"
                f"mass_properties). This double-counts '{inner}''s mass -- "
                f"'{outer}' is built from '{inner}', so both nodes' "
                "independently-measured moments would be summed even "
                f"though '{inner}' geometry is already part of '{outer}'. "
                f"Declare mass metadata on only ONE of '{outer}'/'{inner}' "
                "(usually the outermost one, since it already includes the "
                "inner geometry)."
            )

        if shapes is None:
            part_names = sorted(all_parts)
        else:
            unknown = [n for n in shapes if n not in all_parts]
            if unknown:
                raise ValueError(
                    f"mass_properties(): {sorted(unknown)} declare no mass "
                    "metadata (no density/material/mass_properties). Massive "
                    f"parts in this program: {sorted(all_parts)}."
                )
            part_names = list(shapes)

        if not part_names:
            raise ValueError(
                "mass_properties(): this program declares no massive parts "
                "-- no shape node has density/material/mass_properties set. "
                "Declare one via e.g. `density: 1200.0`, `material: pla`, or "
                "`mass_properties: {mass: 0.05}` on a shape node."
            )

        self._build_shapes()
        if self._shapes is not None:
            output_shapes = list(self._shapes.values())
        else:
            assert self._shape is not None  # _build_shapes() guarantees this
            output_shapes = [self._shape]

        matches_by_name: dict[str, list[MassDatum]] = {}
        for out_shape in output_shapes:
            for datum in out_shape.datums.values():
                if isinstance(datum, MassDatum):
                    matches_by_name.setdefault(datum.name, []).append(datum)

        if shapes is None:
            # Orphan shapes (not reachable from `output:`) are ignored, as in the build.
            part_names = [name for name in part_names if name in matches_by_name]
            if not part_names:
                raise ValueError(
                    "mass_properties(): no shape with density/material/"
                    "mass_properties is reachable from `output:`. Declare the "
                    "mass metadata on a shape that output reaches."
                )

        need_mesh_names = []
        for name in part_names:
            matches = matches_by_name.get(name, [])
            if not matches:
                raise ValueError(
                    f"mass_properties(): shape '{name}' declares mass "
                    "metadata but its frame could not be recovered from the "
                    "program output -- it is not reachable from `output:` "
                    "(e.g. an orphan node, or a dead branch of a boolean). "
                    "A part that sits under a non-affine op like "
                    "loft/extrude/revolve would have already raised a "
                    "separate error when the output was built. Declare the "
                    "mass metadata on the reachable node instead."
                )
            if len(matches) > 1:
                raise ValueError(
                    f"mass_properties(): shape '{name}' is instanced -- it "
                    f"reaches the program output through {len(matches)} "
                    "separate branches (e.g. placed via two different "
                    "translate/rotate/... wrapper nodes and then combined by "
                    "a boolean). Instanced massive parts are not supported "
                    f"in v1: give each instance of '{name}' its own "
                    "separately-declared shape node."
                )
            density = densities.get(name)
            override = overrides.get(name)
            if density is not None or (override is not None and override.cg is None):
                need_mesh_names.append(name)

        shapes_config = self.config.get("shapes", {})
        warnings_list: list[str] = []

        # Pass resolution through un-resolved (may be None): a namespaced
        # part meshes via its own sub-program's bounds/resolution default
        # when the caller didn't explicitly override it -- see
        # _local_part_moments_for. mesh_datums (LOCAL names only) lets
        # _local_part_moments_for mesh each part over ITS OWN pose-corrected
        # local bounds instead of the program's raw world bounds (a part
        # posed far from the origin would otherwise mesh an empty region --
        # see the "local mesh bounds" note there).
        mesh_datums = {
            name: matches_by_name[name][0]
            for name in need_mesh_names
            if "." not in name
        }
        local_moments = self._local_part_moments_for(
            need_mesh_names,
            shapes_config,
            resolution,
            mesher,
            warnings_list,
            mesh_datums,
        )

        part_moments: dict[str, Moments] = {}
        for name in part_names:
            mass_datum = matches_by_name[name][0]
            override = overrides.get(name)
            density = densities.get(name)
            if override is not None:
                cg_local = (
                    override.cg if override.cg is not None else local_moments[name].cg
                )
                local_mass_moments = override_to_moments(
                    override.mass, cg_local, override.inertia, frame="local"
                )
                # A `mass_properties:` override's mass is a fixed, declared
                # physical fact (datasheet/COTS semantics) -- it must be
                # CONSERVED under the part's pose affine, including any
                # non-uniform scale between the declaring node and the
                # program output. Only the distribution (S) and position
                # (M1/cg) move; see Moments.transform's docstring.
                conserve = "mass"
            else:
                assert density is not None  # every massive part has one or the other
                local_mass_moments = local_moments[name].scaled(density)
                # Density-derived moments are still a volume-like measure
                # (volume x constant density) -- a non-uniform scale between
                # the declaring node and the output genuinely grows/shrinks
                # the part's volume (and hence its mass). Default semantics.
                conserve = "volume"
            # Resolve the datum's chain FRESH here (not cached from build
            # time): picks up in-place pose-param mutations, gets its own
            # autograd graph every call (no "graph freed" crash on a second
            # backward through a nonlinear op like rotate), and its dtype
            # comes from whatever the chain's closures actually return (see
            # MassDatum.resolve).
            mass_A, mass_t = mass_datum.resolve(self.batch_size, self._build_device())
            part_moments[name] = local_mass_moments.transform(
                mass_A, mass_t, frame="world", conserve=conserve
            )

        total: Moments | None = None
        for m in part_moments.values():
            total = m if total is None else total + m
        assert total is not None  # part_names is non-empty (validated above)

        return MassReport(parts=part_moments, total=total, warnings=warnings_list)

    def _local_part_moments_for(
        self,
        names: list[str],
        shapes_config: dict[str, Any],
        resolution: int | None,
        backend: Backend,
        warnings_list: list[str],
        mesh_datums: "dict[str, MassDatum] | None" = None,
    ) -> dict[str, Moments]:
        """Get each part's LOCAL-frame geometric ``Moments`` (mesh required).

        Cache hits are reused when the CACHED mesh's own vertex bounding box
        still lies within the CURRENT pose's derived local mesh bounds (see
        the cache docstring in ``__init__`` and ``_bounds_contain`` below).
        Cache misses (including invalidated hits) are meshed and, when
        ``batch_size == 1`` and there is more than one LOCAL (non-imported)
        part, fused through
        ``mesh_moments_soup`` in a single pass (the assembly hot path);
        otherwise each part goes through the simpler per-part
        ``mesh_moments_list`` -- still correct, just not fused.

        Local mesh bounds (LOCAL parts only): a part is authored in its OWN
        local frame, which need not overlap the program's world bounds AT
        ALL once posed (e.g. a unit sphere authored at the origin, then
        translated far away by an ancestor ``translate`` node) -- meshing it
        directly over the program's raw world bounds would mesh an empty
        region. Instead, each local part's mesh bounds are the AABB of the
        program's 8 world-bound corners mapped through the part's INVERSE
        resolved affine (``mesh_datums[name].resolve()``, DETACHED -- these
        are discretization params, not something to carry gradients through)
        -- i.e. "which part of the part's own local frame does the program's
        world region of interest correspond to". Falls back to the program's
        raw world bounds when the affine is (near-)identity (the common
        undonstormed case -- cheap, and avoids an unnecessary matrix
        inverse). See :func:`_local_bounds_for_part`.

        A namespaced part (``ns.node_name``, from a massive part declared
        inside a one-level-deep ``import:`` -- see
        ``CADProgram._merge_imported_massive_parts``) meshes via ITS OWN
        sub-program's build path: ``self._sub_programs[ns]`` builds the node
        by name and meshes it over THAT sub-program's own
        ``xyz_min``/``xyz_max``/``resolution`` default, not the parent's (a
        separate, coarser fix for the same class of bug, predating this
        method's per-local-part bounds correction -- not extended to
        namespaced parts here, see the audit report). A sub-part's
        local-frame geometry is authored relative to its own file's bounds,
        which need not overlap the parent assembly's (often much larger,
        whole-scene) bounds at all. Namespaced parts always take the simple
        per-part loop (never fused into the local soup pass) -- fusion only
        concatenates already-meshed vertices/faces, so it would still be
        correct, but there's no shared-bounds win to fuse for across
        sub-programs.

        Args:
            names: Part names that need meshing (already de-duplicated,
                already validated to have a reachable ``MassDatum``). May be
                local names or ``ns.node_name`` namespaced names.
            shapes_config: ``self.config['shapes']`` (used for local names
                only; namespaced names build through their own
                sub-program's shapes config instead).
            resolution: Mesh grid resolution, or ``None`` to use each part's
                own program's ``bounds.resolution`` default (the parent's
                for local names, the owning sub-program's for namespaced
                names).
            backend: Mesh backend.
            warnings_list: Appended to in place for non-watertight parts.
            mesh_datums: Map of LOCAL part name -> its ``MassDatum``, used to
                compute pose-corrected local mesh bounds. ``None`` (or a
                name missing from it) falls back to the program's raw world
                bounds -- kept optional so existing internal callers that
                don't have datums handy (there are none today, but this
                keeps the method's contract loose) still work.

        Returns:
            Map of part name -> LOCAL-frame ``Moments``.

        Raises:
            ValueError: If a part's mesh comes back empty (e.g. its local
                geometry doesn't actually intersect the computed local
                bounds) -- names the part, the bounds used, and likely
                causes, instead of letting a bare ``IndexError`` propagate
                out of ``mesh_moments``.
        """
        mesh_datums = mesh_datums or {}

        def _local_bounds(
            name: str,
        ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
            datum = mesh_datums.get(name)
            if datum is None:
                return self.xyz_min, self.xyz_max
            return _local_bounds_for_part(
                datum, self.xyz_min, self.xyz_max, self.batch_size, self._build_device()
            )

        def _effective_bounds(
            name: str,
        ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
            # Namespaced (imported) parts always mesh over their OWNING
            # sub-program's own bounds (see the ns_names loop below) --
            # fixed per sub-program, not pose-derived, so this mirrors that
            # choice for cache-key purposes rather than calling
            # `_local_bounds` (which only knows about `mesh_datums`, LOCAL
            # names only).
            if "." in name:
                ns = name.split(".", 1)[0]
                sub_prog = self._sub_programs[ns]
                return sub_prog.xyz_min, sub_prog.xyz_max
            return _local_bounds(name)

        def _mesh_bbox(
            vertices: Tensor,
        ) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
            """AABB of a [N, 3] (or concatenated multi-batch) vertex tensor."""
            vmin = vertices.amin(dim=0)
            vmax = vertices.amax(dim=0)
            return (
                (vmin[0].item(), vmin[1].item(), vmin[2].item()),
                (vmax[0].item(), vmax[1].item(), vmax[2].item()),
            )

        def _bounds_contain(
            local_min: tuple[float, float, float],
            local_max: tuple[float, float, float],
            bbox_min: tuple[float, float, float],
            bbox_max: tuple[float, float, float],
            tol: float = 1e-6,
        ) -> bool:
            # Item 1 fix: the LOCAL mesh bounds a part is meshed over are
            # derived from its pose (see `_local_bounds_for_part` -- world
            # program bounds mapped through the part's inverse resolved
            # affine), so a cache entry keyed only by (name, resolution,
            # backend) is unsound -- an in-place mutation of a pose-param
            # tensor can move the part's derived local bounds (e.g. entirely
            # outside the program's world bounds) without changing that key,
            # silently returning a stale mass instead of re-meshing (or
            # raising the actionable empty-mesh error a fresh instance at
            # that pose would). Rather than keying on the exact (pose-
            # sensitive) bounds tuple -- which would ALSO invalidate the
            # cache on any tiny pose nudge, defeating the "zero re-meshing
            # under pose-only optimization" design goal the cache exists
            # for -- validity is a CONTAINMENT check: a cache hit is honored
            # only if the CACHED mesh's own vertex extent still lies inside
            # the CURRENT local bounds window. Re-meshing over any window
            # that still contains the same extent would find the exact same
            # surface (the local mesh itself is pose-independent -- only the
            # window used to look at it changed), so reuse is exact, not an
            # approximation. `tol` absorbs float noise for a genuinely
            # unmoved pose.
            return all(
                local_min[i] - tol <= bbox_min[i] and bbox_max[i] <= local_max[i] + tol
                for i in range(3)
            )

        def _check_nonempty(
            name: str,
            vertices: Tensor,
            faces: Tensor,
            local_min: tuple[float, float, float],
            local_max: tuple[float, float, float],
        ) -> None:
            if vertices.shape[0] == 0 or faces.shape[0] == 0:
                raise ValueError(
                    f"mass_properties(): part '{name}' meshed to an EMPTY "
                    f"surface over its local bounds x={local_min[0]:.4g}.."
                    f"{local_max[0]:.4g}, y={local_min[1]:.4g}.."
                    f"{local_max[1]:.4g}, z={local_min[2]:.4g}.."
                    f"{local_max[2]:.4g}. Likely causes: the part's own "
                    "geometry (in its own local, pre-pose frame) doesn't "
                    "actually intersect the program bounds once un-posed "
                    "(check the part's size/position against the program's "
                    "`bounds:`), or a degenerate pose transform (e.g. a "
                    "near-singular scale) collapsed the local bounds to "
                    "nothing."
                )

        def _effective_resolution(name: str) -> int:
            if resolution is not None:
                return resolution
            if "." in name:
                ns = name.split(".", 1)[0]
                return self._sub_programs[ns].resolution
            return self.resolution

        result: dict[str, Moments] = {}
        uncached: list[str] = []
        for name in names:
            cache_key = (name, _effective_resolution(name), backend)
            cached = self._mass_moments_cache.get(cache_key)
            if cached is not None:
                moments, watertight, bbox_min, bbox_max = cached
                local_min, local_max = _effective_bounds(name)
                if _bounds_contain(local_min, local_max, bbox_min, bbox_max):
                    if not watertight:
                        warnings_list.append(
                            f"Part '{name}': mesh is not watertight; moments may "
                            "be inaccurate (signed-tet decomposition degrades "
                            "gracefully but is not exact for an open mesh)."
                        )
                    result[name] = moments
                    continue
            uncached.append(name)

        if not uncached:
            return result

        local_names = [n for n in uncached if "." not in n]
        ns_names = [n for n in uncached if "." in n]

        local_shapes = {
            n: self._build_single_shape(n, shapes_config) for n in local_names
        }

        def _record(
            name: str,
            moments: Moments,
            watertight: bool,
            bbox: tuple[tuple[float, float, float], tuple[float, float, float]],
        ) -> None:
            # A signed volume <= 0 means inside-out (inverted / clockwise)
            # winding -- not a valid solid. mesh_moments/mesh_moments_soup
            # themselves stay raw/signed (their contract: composable via
            # plain addition, no sign-fixing -- see their docstrings); the
            # part-measurement level is where "is this a valid solid" is a
            # meaningful question. USER DECISION: hard error, not a
            # best-effort abs()/warning (the audit found mesh_summary's
            # abs()-based volume alongside signed, un-abs'd inertia was
            # already a self-inconsistent result for a reversed mesh).
            if (moments.V <= 0).any():
                raise ValueError(
                    f"mass_properties(): part '{name}' meshed to a "
                    f"NON-POSITIVE signed volume ({moments.V.tolist()}) -- "
                    "this indicates inside-out (inverted / clockwise-wound) "
                    "triangle orientation, not a valid solid. Check the "
                    "mesh source (a hand-authored mesh import, or a shape "
                    "combination that flips winding); the signed-tet "
                    "decomposition requires consistently outward-oriented "
                    "faces."
                )
            if not watertight:
                warnings_list.append(
                    f"Part '{name}': mesh is not watertight; moments may be "
                    "inaccurate (signed-tet decomposition degrades "
                    "gracefully but is not exact for an open mesh)."
                )
            grad_free = not (
                moments.V.requires_grad
                or moments.M1.requires_grad
                or moments.S.requires_grad
            )
            if grad_free:
                bbox_min, bbox_max = bbox
                self._mass_moments_cache[
                    (name, _effective_resolution(name), backend)
                ] = (moments, watertight, bbox_min, bbox_max)
            result[name] = moments

        if self.batch_size == 1 and len(local_names) > 1:
            all_vertices = []
            all_faces = []
            part_ids = []
            watertight_by_name: dict[str, bool] = {}
            offset = 0
            for idx, name in enumerate(local_names):
                local_min, local_max = _local_bounds(name)
                mesh_result = local_shapes[name].get_mesh(
                    local_min,
                    local_max,
                    _effective_resolution(name),
                    backend,
                    device=self._build_device(),
                )
                verts = mesh_result.vertices[0]
                fcs = mesh_result.faces[0]
                _check_nonempty(name, verts, fcs, local_min, local_max)
                watertight_by_name[name] = _is_watertight(fcs)
                all_vertices.append(verts)
                all_faces.append(fcs + offset)
                part_ids.append(
                    torch.full(
                        (fcs.shape[0],), idx, dtype=torch.long, device=fcs.device
                    )
                )
                offset += verts.shape[0]

            soup_vertices = torch.cat(all_vertices, dim=0)
            soup_faces = torch.cat(all_faces, dim=0)
            soup_part_ids = torch.cat(part_ids, dim=0)
            soup_moments = mesh_moments_soup(
                soup_vertices,
                soup_faces,
                soup_part_ids,
                len(local_names),
                frame="local",
            )
            for idx, name in enumerate(local_names):
                part_moments = Moments(
                    V=soup_moments.V[idx : idx + 1],
                    M1=soup_moments.M1[idx : idx + 1],
                    S=soup_moments.S[idx : idx + 1],
                    ref=soup_moments.ref[idx : idx + 1],
                    frame="local",
                )
                _record(
                    name,
                    part_moments,
                    watertight_by_name[name],
                    _mesh_bbox(all_vertices[idx]),
                )
        else:
            for name in local_names:
                local_min, local_max = _local_bounds(name)
                mesh_result = local_shapes[name].get_mesh(
                    local_min,
                    local_max,
                    _effective_resolution(name),
                    backend,
                    device=self._build_device(),
                )
                for verts, fcs in zip(mesh_result.vertices, mesh_result.faces):
                    _check_nonempty(name, verts, fcs, local_min, local_max)
                watertight = all(_is_watertight(f) for f in mesh_result.faces)
                part_moments = mesh_moments_list(
                    list(zip(mesh_result.vertices, mesh_result.faces)), frame="local"
                )
                bbox = _mesh_bbox(torch.cat(list(mesh_result.vertices), dim=0))
                _record(name, part_moments, watertight, bbox)

        for name in ns_names:
            ns, node_name = name.split(".", 1)
            sub_prog = self._sub_programs[ns]
            sub_shapes_config = sub_prog.config.get("shapes", {})
            part_shape = sub_prog._build_single_shape(node_name, sub_shapes_config)
            mesh_result = part_shape.get_mesh(
                sub_prog.xyz_min,
                sub_prog.xyz_max,
                _effective_resolution(name),
                backend,
                device=sub_prog._build_device(),
            )
            for verts, fcs in zip(mesh_result.vertices, mesh_result.faces):
                _check_nonempty(name, verts, fcs, sub_prog.xyz_min, sub_prog.xyz_max)
            watertight = all(_is_watertight(f) for f in mesh_result.faces)
            part_moments = mesh_moments_list(
                list(zip(mesh_result.vertices, mesh_result.faces)), frame="local"
            )
            bbox = _mesh_bbox(torch.cat(list(mesh_result.vertices), dim=0))
            _record(name, part_moments, watertight, bbox)

        return result

    def overlap_volume(
        self,
        name_a: str,
        name_b: str,
        bounds: dict | None = None,
        base_res: int = 8,
        levels: int = 4,
        step: int = 1,
        lipschitz: float = 1.0,
        epsilon: float = 0.01,
    ) -> "OverlapIntegralResult":
        """Compute overlap volume between two named shapes.

        Auto-detects unrotated axis-aligned boxes for fast AABB path.
        Falls back to hierarchical SDF evaluation for general shapes.

        Args:
            name_a: First shape name
            name_b: Second shape name
            bounds: Evaluation domain {x: [min, max], y: ..., z: ...}.
                Defaults to program bounds.
            base_res: Grid cells per axis at coarsest level (SDF path only)
            levels: Refinement levels (SDF path only)
            step: Octree levels per refinement (SDF path only). step=2
                subdivides 4x per axis, skipping intermediate evaluations.
            lipschitz: Lipschitz constant of the SDFs (SDF path only)
            epsilon: Sigmoid sharpness for differentiable volume (SDF path only)

        Returns:
            OverlapIntegralResult with value [B] (= volume) and uncertainty [B]

        Raises:
            ValueError: If shape name not found
        """
        from .measure.overlap import (
            OverlapIntegralResult,
            _resolve_box_params,
            aabb_overlap_volume,
            sdf_overlap_volume,
        )

        # Try AABB fast path (only when local shapes exist)
        if self.config.get("shapes"):
            result_a = _resolve_box_params(
                self.config,
                self.params,
                name_a,
                self.batch_size,
                device=self._build_device(),
            )
            result_b = _resolve_box_params(
                self.config,
                self.params,
                name_b,
                self.batch_size,
                device=self._build_device(),
            )

            if result_a is not None and result_b is not None:
                vol = aabb_overlap_volume(*result_a, *result_b)
                return OverlapIntegralResult(
                    value=vol, witness_point=None, uncertainty=torch.zeros_like(vol)
                )

        # SDF path — build individual shapes from config
        shapes_config = self.config.get("shapes", {})
        shape1 = self._build_single_shape(name_a, shapes_config)
        shape2 = self._build_single_shape(name_b, shapes_config)

        # Extract bounds
        b = bounds if bounds is not None else self.config.get("bounds", {})
        bounds_min = torch.tensor(
            [b["x"][0], b["y"][0], b["z"][0]],
            dtype=torch.float32,
            device=self._build_device(),
        )
        bounds_max = torch.tensor(
            [b["x"][1], b["y"][1], b["z"][1]],
            dtype=torch.float32,
            device=self._build_device(),
        )

        return sdf_overlap_volume(
            shape1,
            shape2,
            bounds_min,
            bounds_max,
            base_res=base_res,
            levels=levels,
            step=step,
            lipschitz=lipschitz,
            epsilon=epsilon,
        )

    def overlap_integral(
        self,
        name_a: str,
        name_b: str,
        bounds: dict | None = None,
        *,
        kind: str = "depth",
        reduce: str = "mean",
        relation: str = "keepout",
        band: float = 0.01,
        standoff: float = 0.0,
        base_res: int = 8,
        levels: int = 1,
        step: int = 1,
        lipschitz: float = 1.2,
        smooth_max_tau: float = 0.001,
        region: str = "auto",
    ) -> "OverlapIntegralResult":
        """Unified keep-out / overlap / containment integral between two shapes.

        Wraps ``measure.sdf_overlap_integral``. With ``region="auto"`` the
        integration region is resolved per batch row from config for unrotated
        boxes (cheap param arithmetic, no SDF kernels): ``AABB(A) ∩ AABB(B)`` for
        ``relation="keepout"``, ``AABB(A)`` (the body box) for ``relation="contain"``.
        Shapes without the needed analytic AABB fall back to ``bounds``.

        Scale disclaimer (kind="depth", reduce="mean"): the mean cost is nonzero
        only in a thin ~``band``-wide shell around contact, so it tends to live
        at small magnitudes. For a training loss or a readable value, multiply
        by a fixed factor (e.g. 1e3) — a pure rescale that leaves the gradient
        direction unchanged.

        Args:
            name_a: First shape name (the body for "contain").
            name_b: Second shape name (the obstacle/container for "contain").
            bounds: Evaluation domain {x: [min, max], ...}. Defaults to program
                bounds. Used as the region for ``region="bounds"`` or as the
                fallback when an analytic AABB is unavailable.
            kind: "depth" (CHOMP cost) or "volume" (product-of-sigmoids).
            reduce: "mean" | "sum" | "max".
            relation: "keepout" (symmetric overlap) or "contain" (A inside B).
            band: epsilon > 0 (CHOMP ramp / sigmoid sharpness).
            standoff: required separation (s >= 0); shifts depth -> depth + s.
            base_res: Grid cells per axis at coarsest level.
            levels: 1 = fixed grid; >1 = octree refinement.
            step: Octree levels per refinement.
            lipschitz: Lipschitz constant for culling / certificate bound.
            smooth_max_tau: smoothmax scale (<< band).
            region: "auto" or "bounds".

        Returns:
            OverlapIntegralResult with value [B] (+ witness_point/uncertainty).

        Raises:
            ValueError: If shape name not found, or invalid kind/reduce/band.
        """
        from .measure.overlap import (
            _resolve_box_params,
            sdf_overlap_integral,
        )

        shapes_config = self.config.get("shapes", {})
        shape1 = self._build_single_shape(name_a, shapes_config)
        shape2 = self._build_single_shape(name_b, shapes_config)

        b = bounds if bounds is not None else self.config.get("bounds", {})
        bounds_min = torch.tensor(
            [b["x"][0], b["y"][0], b["z"][0]],
            dtype=torch.float32,
            device=self._build_device(),
        )
        bounds_max = torch.tensor(
            [b["x"][1], b["y"][1], b["z"][1]],
            dtype=torch.float32,
            device=self._build_device(),
        )

        # Resolve analytic AABBs from config for unrotated boxes (region="auto").
        # keepout needs both AABBs (intersection); contain needs only A's (body box).
        aabb_a = aabb_b = None
        if region == "auto" and self.config.get("shapes"):
            box_a = _resolve_box_params(
                self.config,
                self.params,
                name_a,
                self.batch_size,
                device=self._build_device(),
            )
            box_b = _resolve_box_params(
                self.config,
                self.params,
                name_b,
                self.batch_size,
                device=self._build_device(),
            )
            if box_a is not None:
                size_a, center_a = box_a
                aabb_a = (center_a - size_a / 2, center_a + size_a / 2)
            if box_b is not None:
                size_b, center_b = box_b
                aabb_b = (center_b - size_b / 2, center_b + size_b / 2)

            need_b = relation == "keepout"
            if aabb_a is None or (need_b and aabb_b is None):
                # No analytic AABB for a required shape -> use bounds.
                region = "bounds"

        return sdf_overlap_integral(
            shape1,
            shape2,
            bounds_min,
            bounds_max,
            kind=kind,
            reduce=reduce,
            relation=relation,
            band=band,
            standoff=standoff,
            base_res=base_res,
            levels=levels,
            step=step,
            lipschitz=lipschitz,
            smooth_max_tau=smooth_max_tau,
            region=region,
            aabb_a=aabb_a,
            aabb_b=aabb_b,
        )

    def overlap_integral_swept(
        self,
        name_a: str,
        name_b: str,
        path: object,
        bounds: dict | None = None,
        *,
        n_frames: int = 32,
        mode: str = "grid",
        kind: str = "depth",
        relation: str = "contain",
        reduce: str = "sum",
        band: float = 0.002,
        standoff: float = 0.0,
        lipschitz: float = 1.0,
        levels: int = 1,
        base_res: int = 31,
        step: int = 1,
        velocity_weight: bool = True,
        smooth_max_tau: float = 1e-3,
        n_t_init: int = 8,
    ) -> "OverlapIntegralResult":
        """CHOMP overlap cost integrated over a translation path.

        Wraps ``measure.sdf_overlap_integral_swept``. Uses program bounds as the
        swept AABB (pass ``bounds`` to override).

        Args:
            name_a: Body shape name (A; its AABB is the integration domain).
            name_b: Container shape name (B; sdf_b is the cost field).
            path: LinearPath or CubicBezierPath (translation-only).
            bounds: Override evaluation domain. Defaults to program bounds.
            n_frames: Discrete time frames (grid mode).
            mode: ``"grid"`` or ``"hexadecatree"``.
            kind: ``"depth"`` (CHOMP) or ``"volume"`` (sigmoid).
            relation: ``"contain"`` (A inside B) or ``"keepout"`` (A outside B).
            reduce: ``"sum"`` or ``"mean"``.
            band: CHOMP ramp width (> 0).
            standoff: Required separation (>= 0).
            lipschitz: Lipschitz constant of both SDFs.
            levels: Spatial octree levels (grid) or hexadecatree max levels.
            base_res: Grid cells per axis at coarsest level.
            step: Subdivisions per refinement level.
            velocity_weight: Use arc-length weights (True) or uniform (False).
            smooth_max_tau: Smoothmax scale (reserved).
            n_t_init: Initial temporal grid size for hexadecatree.

        Returns:
            OverlapIntegralResult with value [B] and t_worst [B].
        """
        warnings.warn(
            "prog.overlap_integral_swept is deprecated and will be removed; use a `type: interference` entry with `path:` (prog.evaluate_interferences) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        from .measure.overlap import sdf_overlap_integral_swept

        shapes_config = self.config.get("shapes", {})
        shape_a = self._build_single_shape(name_a, shapes_config)
        shape_b = self._build_single_shape(name_b, shapes_config)

        b = bounds if bounds is not None else self.config.get("bounds", {})
        bounds_min = torch.tensor(
            [b["x"][0], b["y"][0], b["z"][0]],
            dtype=torch.float32,
            device=self._build_device(),
        )
        bounds_max = torch.tensor(
            [b["x"][1], b["y"][1], b["z"][1]],
            dtype=torch.float32,
            device=self._build_device(),
        )

        return sdf_overlap_integral_swept(
            shape_a,
            shape_b,
            path,
            bounds_min,
            bounds_max,
            n_frames=n_frames,
            mode=mode,
            kind=kind,
            relation=relation,
            reduce=reduce,
            band=band,
            standoff=standoff,
            lipschitz=lipschitz,
            levels=levels,
            base_res=base_res,
            step=step,
            velocity_weight=velocity_weight,
            smooth_max_tau=smooth_max_tau,
            n_t_init=n_t_init,
        )

    def overlap_integral_swept_sequence(
        self,
        active_path: str,
        bounds: dict | None = None,
        *,
        n_frames: int = 32,
        mode: str = "grid",
        kind: str = "depth",
        relation: str = "contain",
        reduce: str = "sum",
        band: float = 0.002,
        standoff: float = 0.0,
        lipschitz: float = 1.0,
        levels: int = 1,
        base_res: int = 31,
        step: int = 1,
        velocity_weight: bool = True,
        smooth_max_tau: float = 1e-3,
        n_t_init: int = 8,
    ) -> "SweptOverlapSequenceResult":
        """Sequence-aware swept CHOMP overlap for one disassembly step.

        CHOMP (depth / overlap-volume) counterpart of the deprecated
        ``intersection_min_along_sequence``. Paths declared in ``paths:`` form a
        disassembly sequence in YAML order. For the active step, every other body
        is posed by its place in that sequence and the active body is swept along
        ``active_path``, all in a single batched solve:

        - bodies of paths declared **before** the active path are held at their
          own ``t = 1`` (already extracted),
        - bodies of paths declared **after** are held at ``t = 0`` (not yet moved),
        - output bodies not moved by any path are static at their placed pose,
        - the active body sweeps along its path for ``t`` in ``[0, 1]``.

        Uses program bounds as the swept AABB (pass ``bounds`` to override).

        Args:
            active_path: Name of the path being extracted (in ``paths:``).
            bounds: Override evaluation domain. Defaults to program bounds.
            n_frames (int): forwarded to ``measure.sdf_overlap_integral_swept``.
            mode (str): forwarded to ``measure.sdf_overlap_integral_swept``.
            kind (str): forwarded to ``measure.sdf_overlap_integral_swept``.
            relation (str): forwarded to ``measure.sdf_overlap_integral_swept``.
            reduce (str): forwarded to ``measure.sdf_overlap_integral_swept``.
            band (float): forwarded to ``measure.sdf_overlap_integral_swept``.
            standoff (float): forwarded to ``measure.sdf_overlap_integral_swept``.
            lipschitz (float): forwarded to ``measure.sdf_overlap_integral_swept``.
            levels (int): forwarded to ``measure.sdf_overlap_integral_swept``.
            base_res (int): forwarded to ``measure.sdf_overlap_integral_swept``.
            step (int): forwarded to ``measure.sdf_overlap_integral_swept``.
            velocity_weight (bool): forwarded to ``measure.sdf_overlap_integral_swept``.
            smooth_max_tau (float): forwarded to ``measure.sdf_overlap_integral_swept``.
            n_t_init (int): forwarded to ``measure.sdf_overlap_integral_swept``.

        Returns:
            ``SweptOverlapSequenceResult`` batched over the static bodies
            (``value`` [N], ``t_worst`` [N]). Empty (no ``bodies``) when the
            active body has no other bodies to check against.

        Raises:
            ValueError: if ``active_path`` is not defined in ``paths:``.
        """
        warnings.warn(
            "prog.overlap_integral_swept_sequence is deprecated and will be removed; use one `type: interference` entry with `path:` per step (prog.evaluate_interferences) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        from .measure.overlap import (
            SweptOverlapSequenceResult,
            sdf_overlap_integral_swept_sequence,
        )

        shapes_config = self.config.get("shapes", {})
        paths = self._build_paths()
        if active_path not in paths:
            raise ValueError(
                f"Path '{active_path}' not defined in YAML. "
                f"Available: {sorted(paths.keys())}"
            )

        order = list(paths.keys())
        active_index = order.index(active_path)
        active_obj, active_ref = paths[active_path]
        active_shape = self._build_single_shape(active_ref, shapes_config)
        moved_refs = {ref for _path, ref in paths.values()}

        static_names: list[str] = []
        static_shapes: list[Shape] = []
        # Other path bodies, posed by sequence order (before → t=1, after → t=0).
        for index, name in enumerate(order):
            if name == active_path:
                continue
            path_obj, ref = paths[name]
            shape = self._build_single_shape(ref, shapes_config)
            if index < active_index:
                shape = self._pose_shape_along(shape, path_obj, 1.0)
            static_shapes.append(shape)
            static_names.append(ref)
        # Output bodies not moved by any path: static at their placed pose.
        for ref in self._output_refs():
            if ref in moved_refs:
                continue
            static_shapes.append(self._build_single_shape(ref, shapes_config))
            static_names.append(ref)

        empty = torch.empty(0, device=self._build_device())
        if not static_shapes:
            return SweptOverlapSequenceResult(bodies=[], value=empty, t_worst=empty)

        b = bounds if bounds is not None else self.config.get("bounds", {})
        bounds_min = torch.tensor(
            [b["x"][0], b["y"][0], b["z"][0]],
            dtype=torch.float32,
            device=self._build_device(),
        )
        bounds_max = torch.tensor(
            [b["x"][1], b["y"][1], b["z"][1]],
            dtype=torch.float32,
            device=self._build_device(),
        )

        result = sdf_overlap_integral_swept_sequence(
            active_shape,
            active_obj,
            static_shapes,
            bounds_min,
            bounds_max,
            n_frames=n_frames,
            mode=mode,
            kind=kind,
            relation=relation,
            reduce=reduce,
            band=band,
            standoff=standoff,
            lipschitz=lipschitz,
            levels=levels,
            base_res=base_res,
            step=step,
            velocity_weight=velocity_weight,
            smooth_max_tau=smooth_max_tau,
            n_t_init=n_t_init,
        )
        t_worst = result.t_worst
        if t_worst is None:  # defensive: both modes now return t_worst
            t_worst = torch.zeros_like(result.value)
        return SweptOverlapSequenceResult(
            bodies=static_names, value=result.value, t_worst=t_worst
        )

    def overlap_sequence_at_t(
        self,
        active_path: str,
        t: float,
        bounds: dict | None = None,
        *,
        kind: str = "depth",
        relation: str = "contain",
        reduce: str = "sum",
        band: float = 0.002,
        standoff: float = 0.0,
        lipschitz: float = 1.0,
        levels: int = 1,
        base_res: int = 31,
        step: int = 1,
        smooth_max_tau: float = 1e-3,
    ) -> "SweptOverlapSequenceResult":
        """Instantaneous sequence overlap at a single path parameter ``t``.

        Single-frame counterpart of :meth:`overlap_integral_swept_sequence`: the
        active body is posed at one ``t`` (no sweep, no time integration) and
        checked against every other body posed by its place in the disassembly
        sequence, via the static :func:`measure.sdf_overlap_integral`. This is
        what the GUI "Compute" button reports at the current slider position.

        The sequence posing matches the swept method exactly: bodies of paths
        declared before ``active_path`` are held at their ``t = 1`` (already
        extracted), bodies after at ``t = 0`` (not yet moved), and output bodies
        not moved by any path stay at their placed pose.

        Args:
            active_path: Name of the path being extracted (in ``paths:``).
            t: Path parameter in ``[0, 1]`` at which to pose the active body.
            bounds: Override evaluation domain. Defaults to program bounds.
            kind: ``"depth"`` (CHOMP) or ``"volume"`` (sigmoid).
            relation: ``"contain"`` (A inside B) or ``"keepout"`` (A outside B).
            reduce: ``"sum"`` or ``"mean"``.
            band: CHOMP ramp width (> 0).
            standoff: Required separation (>= 0).
            lipschitz: Lipschitz constant of both SDFs.
            levels: Spatial octree levels (1 = fixed grid).
            base_res: Grid cells per axis at coarsest level.
            step: Subdivisions per refinement level.
            smooth_max_tau: smoothmax scale (<< band).

        Returns:
            ``SweptOverlapSequenceResult`` batched over the static bodies
            (``value`` [N]); ``t_worst`` is filled with ``t`` for every body
            since the pose is frozen. Empty (no ``bodies``) when the active body
            has no other bodies to check against.

        Raises:
            ValueError: if ``active_path`` is not defined in ``paths:``.
        """
        warnings.warn(
            "prog.overlap_sequence_at_t is deprecated and will be removed; use a `type: interference` entry with `path:` (prog.evaluate_interferences) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        from .measure.overlap import (
            SweptOverlapSequenceResult,
            sdf_overlap_integral,
        )

        shapes_config = self.config.get("shapes", {})
        paths = self._build_paths()
        if active_path not in paths:
            raise ValueError(
                f"Path '{active_path}' not defined in YAML. "
                f"Available: {sorted(paths.keys())}"
            )

        order = list(paths.keys())
        active_index = order.index(active_path)
        active_obj, active_ref = paths[active_path]
        active_shape = self._build_single_shape(active_ref, shapes_config)
        active_posed = self._pose_shape_along(active_shape, active_obj, float(t))
        moved_refs = {ref for _path, ref in paths.values()}

        static_names: list[str] = []
        static_shapes: list[Shape] = []
        # Other path bodies, posed by sequence order (before → t=1, after → t=0).
        for index, name in enumerate(order):
            if name == active_path:
                continue
            path_obj, ref = paths[name]
            shape = self._build_single_shape(ref, shapes_config)
            if index < active_index:
                shape = self._pose_shape_along(shape, path_obj, 1.0)
            static_shapes.append(shape)
            static_names.append(ref)
        # Output bodies not moved by any path: static at their placed pose.
        for ref in self._output_refs():
            if ref in moved_refs:
                continue
            static_shapes.append(self._build_single_shape(ref, shapes_config))
            static_names.append(ref)

        empty = torch.empty(0, device=self._build_device())
        if not static_shapes:
            return SweptOverlapSequenceResult(bodies=[], value=empty, t_worst=empty)

        b = bounds if bounds is not None else self.config.get("bounds", {})
        bounds_min = torch.tensor(
            [b["x"][0], b["y"][0], b["z"][0]],
            dtype=torch.float32,
            device=self._build_device(),
        )
        bounds_max = torch.tensor(
            [b["x"][1], b["y"][1], b["z"][1]],
            dtype=torch.float32,
            device=self._build_device(),
        )

        # Static (frozen-pose) overlap of the active body at t vs each other
        # body, one batch-1 solve per body. N is the body count (small), so the
        # loop is cheap and sidesteps the swept kernel's batched-shape plumbing.
        values = [
            sdf_overlap_integral(
                active_posed,
                static_shape,
                bounds_min,
                bounds_max,
                kind=kind,
                reduce=reduce,
                relation=relation,
                band=band,
                standoff=standoff,
                base_res=base_res,
                levels=levels,
                step=step,
                lipschitz=lipschitz,
                smooth_max_tau=smooth_max_tau,
                region="bounds",
            ).value.reshape(-1)[0]
            for static_shape in static_shapes
        ]
        value = torch.stack(values)
        t_fill = torch.full_like(value, float(t))
        return SweptOverlapSequenceResult(
            bodies=static_names, value=value, t_worst=t_fill
        )

    def intersection_min(
        self,
        name_a: str,
        name_b: str,
        *,
        mode: str | None = None,
        softmin_beta: float = 50.0,
        bounds: dict | None = None,
        x_init: Tensor | None = None,
        grid_size: int = 3,
        max_iters: int = 15,
        tau: float = 0.01,
        lam_init: float = 0.1,
        tol: float = 5e-3,
    ) -> "IntersectionResult":
        """Find x* minimizing max(SDF_A(x), SDF_B(x)) between two named shapes.

        The returned value is signed: negative = the two shapes overlap (its
        magnitude is roughly the deepest mutual penetration), positive = the
        shapes are clear (its magnitude is roughly half the closest-approach
        gap). Inner solve uses damped Newton on a bias-corrected smooth-max
        with a ``grid_size**3`` multi-restart over the bounds; see
        ``sdf_intersection_min`` for details.

        Args:
            name_a: First shape name
            name_b: Second shape name
            mode: restart-reduction mode, REQUIRED (no default): 'hard' / 'soft'
                / 'hybrid'. See ``sdf_intersection_min`` for the trade-offs.
            softmin_beta: softmax sharpness for soft/hybrid (default 50.0).
            bounds: Evaluation domain ``{x: [min, max], y: ..., z: ...}``.
                Defaults to program bounds.
            x_init: [B, 3] optional warm-start; added as an extra restart on
                top of the grid (e.g., previous outer-step's x*).
            grid_size: Cells per axis in the restart grid (default 3 → 27 inits).
            max_iters: Maximum LM iterations (default 15)
            tau: Smooth-max scale (default 0.01)
            lam_init: Initial Levenberg-Marquardt damping (default 0.1)
            tol: Per-batch convergence threshold on gradient norm (default 5e-3)

        Returns:
            IntersectionResult with point [B, 3], value [B], converged [B] bool

        Raises:
            ValueError: If shape name not found
        """
        from .measure.intersection import sdf_intersection_min

        shapes_config = self.config.get("shapes", {})
        shape1 = self._build_single_shape(name_a, shapes_config)
        shape2 = self._build_single_shape(name_b, shapes_config)

        b = bounds if bounds is not None else self.config.get("bounds", {})
        bounds_min = torch.tensor(
            [b["x"][0], b["y"][0], b["z"][0]],
            dtype=torch.float32,
            device=self._build_device(),
        )
        bounds_max = torch.tensor(
            [b["x"][1], b["y"][1], b["z"][1]],
            dtype=torch.float32,
            device=self._build_device(),
        )

        return sdf_intersection_min(
            shape1,
            shape2,
            bounds_min,
            bounds_max,
            mode=mode,
            softmin_beta=softmin_beta,
            x_init=x_init,
            grid_size=grid_size,
            max_iters=max_iters,
            tau=tau,
            lam_init=lam_init,
            tol=tol,
        )

    def evaluate_constraints(self, constraints="all") -> dict[str, "Residual"]:
        """The rows of the face constraints the YAML declares (`constraints:`), at the program's params.

        Each Residual has equalities (B, k), want == 0, and inequalities (B, m), want <= 0, in the params' float
        type with the graph to every param, plus the detached points where they were measured and the resolved
        face paths. B = bounds.batch_size. What to optimize, and how, is up to the caller. The types, their keys
        and the column order of their rows: docs/content/constraint_decisions.md. Entries of `type: interference`
        are not evaluated here.

        After them, one automatic row "within bounds" over the bodies whose faces they read: inequality (B, 1) =
        s^3 * the sum over those bodies of relu(how far the body reaches past the farthest bounds face), 0 inside
        the bounds (s: the interferences' cell scale, see torchcad/constraints/bounds.py).

        Args:
            constraints: "all" (every face constraint, in YAML order) or a list of their names.

        Returns:
            Name -> Residual, then "within bounds" -> Residual (faces = its bodies, points = two per body).

        Raises:
            ValueError: An entry has an unknown type or keys, or its faces do not fit its type.
            KeyError: A name that is not declared, or a face reference that matches no face or several.
        """
        from .constraints import bounds
        from .constraints.declare import evaluate

        rows = evaluate(self, constraints)
        return {**rows, **bounds.evaluate(self, bounds.face_bodies(rows))}

    def evaluate_interferences(self, constraints="all") -> dict[str, "Residual"]:
        """The interference rows of the YAML's `type: interference` entries (`constraints:`), at the program's params.

            constraints:
              lid_clear_of_arm: {type: interference, bodies: [lid, arm], clearance: 0.02, resolution: 64}

        One inequality row per entry, want <= 0: 0 when the two bodies are apart by at least `clearance` (default 0),
        > 0 when they come closer (an integral of the overlap of the bodies inflated by clearance / 2, plus a
        penetration depth term, exact 0 at touch). `resolution` (required, 16 times a power of 2) sets the final
        octree cells per axis across the bounds. In the params' float type with the graph to every param. Runs the
        compiled field on CUDA, eager on CPU.

        After them, one automatic "within bounds" row over the bodies of these entries (as evaluate_constraints):
        the octree measures only inside the bounds, so this row keeps the bodies there.

        Args:
            constraints: "all" (every interference, in YAML order) or a list of their names.

        Returns:
            Name -> Residual: equalities (B, 0), inequalities (B, 1), points = [the deepest point (B, 3)] (NaN for a
            design without overlap, [] when no design overlaps), faces = []. Then "within bounds" -> Residual.

        Raises:
            ValueError: An entry has an unknown type or keys, a bad value, or names a body that is not an output.
            KeyError: A name that is not declared as an interference.
        """
        from .constraints import bounds
        from .constraints.interference import evaluate

        rows = evaluate(self, constraints)
        return {
            **rows,
            **bounds.evaluate(self, bounds.interference_bodies(self.config, rows)),
        }

    def ray_cast(
        self,
        name: str | None,
        origin: Tensor,
        direction: Tensor,
        *,
        max_distance: float | Tensor | None = None,
        inside: bool = False,
        backend: str | None = None,
    ) -> "RayHit":
        """Where rays first meet one body's surface, differentiable.

        All rays of all designs march together (sphere tracing, one field evaluation per step, no graph). One
        Newton step with the graph follows, so t, point and normal have exact slopes with respect to the
        origin, the direction and the params (implicit function theorem). See torchcad.measure.raycast.

        Args:
            name: Output body name; None for a single-body program.
            origin: [B, N, 3] ray origins, B = the body's batch size.
            direction: [B, N, 3] unit directions.
            max_distance: Largest distance of interest, a float or [B, N]; None for no limit.
            inside: False: the rays start outside the body and stop where they enter it. True: they start
                inside and stop where they leave it.
            backend: How the field is evaluated: "compiled", "eager", or None for the default (as in mesh).

        Returns:
            RayHit with t [B, N], point [B, N, 3], normal [B, N, 3] (unit, outward) and mask [B, N] (hit).
            A ray that leaves the program bounds moving away is a miss.

        Raises:
            ValueError: If the name is not an output, or origin and direction are not [B, N, 3].
        """
        from .compiler.dispatch import body_shape
        from .measure.raycast import ray_cast

        shape = body_shape(self, name, backend)
        bounds_min = torch.tensor(
            self.xyz_min, dtype=origin.dtype, device=origin.device
        )
        bounds_max = torch.tensor(
            self.xyz_max, dtype=origin.dtype, device=origin.device
        )
        return ray_cast(
            shape,
            origin,
            direction,
            bounds_min,
            bounds_max,
            max_distance=max_distance,
            inside=inside,
        )

    def intersection_min_along_path(
        self,
        name_static: str,
        name_moving: str,
        path_name: str,
        *,
        mode: str | None = None,
        softmin_beta: float = 50.0,
        bounds: dict | None = None,
        grid_size: int = 3,
        n_t_inits: int = 5,
        t_bounds: tuple[float, float] = (0.0, 1.0),
        max_iters: int = 20,
        tau: float = 0.01,
        lam_init: float = 0.1,
        tol: float = 5e-3,
    ) -> "IntersectionPathResult":
        """Worst-case overlap between a static shape and a path-swept shape.

        Sweeps ``name_moving`` along the named path for t ∈ [0, 1] and finds
        the position and time at which it most deeply overlaps the static
        ``name_static``. Returns signed value (negative = overlap, positive =
        clear) along with the worst-case (x*, t*).

        Solver is 4-D damped Newton on (x, y, z, t) with a per-axis
        trust-region step cap keeping the search inside the bounds box × [0, 1].
        Restart grid is ``grid_size**3 * n_t_inits`` (default 27 × 5 = 135);
        see ``sdf_intersection_min_along_path`` for details.

        Args:
            name_static: Static shape name in ``shapes:``.
            name_moving: Moving shape name in ``shapes:``. Need not be the
                same as the path's bound shape (the path here is used only for
                its transform; we apply it to ``name_moving`` directly).
            path_name: Path name in ``paths:``.
            mode: restart-reduction mode, REQUIRED (no default): 'hard' / 'soft'
                / 'hybrid'. See ``sdf_intersection_min``.
            softmin_beta: softmax sharpness for soft/hybrid (default 50.0).
            bounds: xyz evaluation domain ``{x: [min, max], y: ..., z: ...}``.
                Defaults to program bounds.
            grid_size: cells per xyz axis (default 3 → 27 xyz inits).
            n_t_inits: number of t-values in the restart grid (default 5).
            t_bounds: ``(t_lo, t_hi)`` parameter range to search (default ``(0.0, 1.0)``).
            max_iters: LM iteration cap (default 20).
            tau: smooth-max scale (default 0.01).
            lam_init: initial LM damping (default 0.1).
            tol: per-restart gradient-norm convergence threshold (default 5e-3).

        Returns:
            ``IntersectionPathResult`` with point [B, 3], t [B], value [B],
            converged [B].

        Raises:
            ValueError: if a referenced shape or path is not in the program.
        """
        warnings.warn(
            "prog.intersection_min_along_path is deprecated and will be removed; use the deepest point and its path time of a `type: interference` entry with `path:` (Residual.points, Residual.times) instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        from .measure.intersection import sdf_intersection_min_along_path

        shapes_config = self.config.get("shapes", {})
        shape_static = self._build_single_shape(name_static, shapes_config)
        shape_moving = self._build_single_shape(name_moving, shapes_config)

        paths = self._build_paths()
        if path_name not in paths:
            raise ValueError(
                f"Path '{path_name}' not defined in YAML. "
                f"Available: {sorted(paths.keys())}"
            )
        path_obj, _shape_ref = paths[path_name]

        b = bounds if bounds is not None else self.config.get("bounds", {})
        bounds_min = torch.tensor(
            [b["x"][0], b["y"][0], b["z"][0]],
            dtype=torch.float32,
            device=self._build_device(),
        )
        bounds_max = torch.tensor(
            [b["x"][1], b["y"][1], b["z"][1]],
            dtype=torch.float32,
            device=self._build_device(),
        )

        return sdf_intersection_min_along_path(
            shape_static,
            shape_moving,
            path_obj,
            bounds_min,
            bounds_max,
            mode=mode,
            softmin_beta=softmin_beta,
            grid_size=grid_size,
            n_t_inits=n_t_inits,
            t_bounds=t_bounds,
            max_iters=max_iters,
            tau=tau,
            lam_init=lam_init,
            tol=tol,
        )

    def _pose_shape_along(self, shape: "Shape", path_obj, t: float) -> "Shape":
        """Pose a shape rigidly at parameter ``t`` of ``path_obj``.

        Applies the path's transform at ``t`` (rotate about the origin, then
        translate), matching ``move_along_path`` / ``render_path``. ``t = 0``
        returns the shape unchanged (placed pose).
        """
        from .stdlib.operations.rotate import rotate
        from .stdlib.operations.translate import translate

        t_tensor = torch.tensor([[float(t)]], device=self._build_device())
        translation, axis, angle = path_obj.transform_at(t_tensor)
        posed = shape
        if axis is not None and angle is not None:
            posed = rotate(posed, axis, angle)
        return translate(posed, translation)

    def intersection_min_along_sequence(
        self,
        active_path: str,
        *,
        mode: str | None = None,
        softmin_beta: float = 50.0,
        bounds: dict | None = None,
        grid_size: int = 3,
        n_t_inits: int = 5,
        max_iters: int = 20,
        tau: float = 0.01,
        lam_init: float = 0.1,
        tol: float = 5e-3,
    ) -> "SequenceIntersectionResult":
        """Sequence-aware worst-case overlap for one disassembly step.

        Paths declared in ``paths:`` form a disassembly sequence in YAML order.
        For the active step, every body is posed by its position in that
        sequence and checked against the swept active body in a single batched
        solve:

        - bodies of paths declared **before** the active path are held at their
          own ``t = 1`` (already removed / at the end of their extraction),
        - bodies of paths declared **after** are held at ``t = 0`` (not yet moved),
        - output bodies not moved by any path are static at their placed pose,
        - the active body sweeps along its path for ``t`` in ``[0, 1]``.

        The result is batched over those static bodies (one entry each), left
        unaggregated so the caller picks the reduction.

        Args:
            active_path: Name of the path being extracted (in ``paths:``).
            mode: restart-reduction mode, REQUIRED (no default): 'hard' / 'soft'
                / 'hybrid'. See ``sdf_intersection_min``.
            softmin_beta: softmax sharpness for soft/hybrid (default 50.0).
            bounds: xyz evaluation domain; defaults to program bounds.
            grid_size (int): solver knob, forwarded to the batched path-sweep solver.
            n_t_inits (int): solver knob, forwarded to the batched path-sweep solver.
            max_iters (int): solver knob, forwarded to the batched path-sweep solver.
            tau (float): solver knob, forwarded to the batched path-sweep solver.
            lam_init (float): solver knob, forwarded to the batched path-sweep solver.
            tol (float): solver knob, forwarded to the batched path-sweep solver.

        Returns:
            ``SequenceIntersectionResult`` batched over the static bodies. Empty
            (no ``bodies``) when the active body has no other bodies to hit.

        Raises:
            ValueError: if ``active_path`` is not defined in ``paths:``.
        """
        from .measure.intersection import (
            SequenceIntersectionResult,
            sdf_intersection_min_along_sequence,
        )

        shapes_config = self.config.get("shapes", {})
        paths = self._build_paths()
        if active_path not in paths:
            raise ValueError(
                f"Path '{active_path}' not defined in YAML. "
                f"Available: {sorted(paths.keys())}"
            )

        order = list(paths.keys())
        active_index = order.index(active_path)
        active_obj, active_ref = paths[active_path]
        active_shape = self._build_single_shape(active_ref, shapes_config)
        moved_refs = {ref for _path, ref in paths.values()}

        static_names: list[str] = []
        static_shapes: list[Shape] = []
        # Other path bodies, posed by sequence order (before → t=1, after → t=0).
        for index, name in enumerate(order):
            if name == active_path:
                continue
            path_obj, ref = paths[name]
            shape = self._build_single_shape(ref, shapes_config)
            if index < active_index:
                shape = self._pose_shape_along(shape, path_obj, 1.0)
            static_shapes.append(shape)
            static_names.append(ref)
        # Output bodies not moved by any path: static at their placed pose.
        for ref in self._output_refs():
            if ref in moved_refs:
                continue
            static_shapes.append(self._build_single_shape(ref, shapes_config))
            static_names.append(ref)

        empty = torch.empty(0, device=self._build_device())
        if not static_shapes:
            return SequenceIntersectionResult(
                bodies=[],
                point=empty.reshape(0, 3),
                t=empty,
                value=empty,
                converged=empty.to(torch.bool),
            )

        b = bounds if bounds is not None else self.config.get("bounds", {})
        bounds_min = torch.tensor(
            [b["x"][0], b["y"][0], b["z"][0]],
            dtype=torch.float32,
            device=self._build_device(),
        )
        bounds_max = torch.tensor(
            [b["x"][1], b["y"][1], b["z"][1]],
            dtype=torch.float32,
            device=self._build_device(),
        )

        result = sdf_intersection_min_along_sequence(
            active_shape,
            active_obj,
            static_shapes,
            bounds_min,
            bounds_max,
            mode=mode,
            softmin_beta=softmin_beta,
            grid_size=grid_size,
            n_t_inits=n_t_inits,
            max_iters=max_iters,
            tau=tau,
            lam_init=lam_init,
            tol=tol,
        )
        return SequenceIntersectionResult(
            bodies=static_names,
            point=result.point,
            t=result.t,
            value=result.value,
            converged=result.converged,
        )

    def _output_refs(self) -> list[str]:
        """Shape refs exposed by the ``output:`` block (dict values / list / str)."""
        output_cfg = self.config.get("output", {})
        if isinstance(output_cfg, dict):
            return list(output_cfg.values())
        if isinstance(output_cfg, list):
            return list(output_cfg)
        if isinstance(output_cfg, str):
            return [output_cfg]
        return []

    def structural_properties(
        self,
        axis: str,
        stations: list[float],
        name: str | None = None,
        base_res: int = 8,
        levels: int = 4,
        lipschitz: float = 1.0,
        epsilon: float = 1e-3,
        compute_torsion: bool = False,
        torsion_levels: int | None = None,
    ) -> "SectionProperties":
        """Compute structural cross-section properties at slice stations.

        Evaluates area, centroid, second moments of area, principal moments,
        radii of gyration, and maximum first moments for shear. Optionally
        computes torsion constant J via the Prandtl stress function PDE.

        Args:
            axis: Slicing axis ('x', 'y', or 'z')
            stations: Positions along the slicing axis
            name: Shape name for multi-body output. If None, uses the
                single-body output shape.
            base_res: Coarse quadtree grid resolution
            levels: Number of quadtree refinement levels
            lipschitz: Lipschitz constant of the SDF
            epsilon: Sigmoid sharpness for boundary cell occupancy
            compute_torsion: If True, solve PDE for torsion constant J

        Returns:
            SectionProperties with all fields as [B, S] tensors.
            J is None if compute_torsion=False.
        """
        from .measure.structural import structural_properties as _sp

        # Build shape
        if name is not None:
            shapes_config = self.config.get("shapes", {})
            shape = self._build_single_shape(name, shapes_config)
        else:
            self._build_shapes()
            if self._shapes is not None:
                raise ValueError(
                    "Multi-body output requires 'name' parameter. "
                    f"Available shapes: {sorted(self._shapes.keys())}"
                )
            if self._shape is None:
                raise RuntimeError("Single-body output unset shape. Should not happen.")
            shape = self._shape

        # Extract bounds from config
        b = self.config.get("bounds", {})
        bounds_min = (b["x"][0], b["y"][0], b["z"][0])
        bounds_max = (b["x"][1], b["y"][1], b["z"][1])

        return _sp(
            shape,
            axis=axis,
            stations=stations,
            bounds_min=bounds_min,
            bounds_max=bounds_max,
            base_res=base_res,
            levels=levels,
            lipschitz=lipschitz,
            epsilon=epsilon,
            compute_torsion=compute_torsion,
            torsion_levels=torsion_levels,
        )

    def isocontour(
        self,
        plane: str,
        stations: list[float],
        *,
        normal_mode: str,
        name: str | None = None,
        base_res: int = 8,
        levels: int = 5,
        lipschitz: float = 1.0,
    ) -> "list[IsocontourResult]":
        """Extract 2D isocontour polylines at slice planes through a shape.

        Each contour vertex has an outward normal and arc-length quadrature
        weight, ready for downstream integration (e.g. Cp surface loads).

        Args:
            plane: In-plane axes ('xy', 'xz', or 'yz'). The slicing axis
                is the remaining axis (e.g. 'xz' slices along y).
            stations: Positions along the slicing axis.
            normal_mode: How to compute surface normals. Required.
                'in_plane': [K, 2] normals from tangent rotation.
                '3d': [K, 3] true surface normals via autograd on the SDF.
            name: Shape name for multi-body output. If None, uses the
                single-body output shape.
            base_res: Coarse quadtree grid resolution.
            levels: Number of quadtree refinement levels.
            lipschitz: Lipschitz constant of the SDF.

        Returns:
            List of IsocontourResult, one per station.
        """
        from .measure.isocontour import (
            _PLANE_TO_AXIS,
            isocontour_extract,
        )

        if plane not in _PLANE_TO_AXIS:
            raise ValueError(f"plane must be 'xy', 'xz', or 'yz', got '{plane}'")
        axis = _PLANE_TO_AXIS[plane]

        # Build shape
        if name is not None:
            shapes_config = self.config.get("shapes", {})
            shape = self._build_single_shape(name, shapes_config)
        else:
            self._build_shapes()
            if self._shapes is not None:
                raise ValueError(
                    "Multi-body output requires 'name' parameter. "
                    f"Available shapes: {sorted(self._shapes.keys())}"
                )
            if self._shape is None:
                raise RuntimeError("Single-body output unset shape. Should not happen.")
            shape = self._shape

        # Extract bounds from config
        b = self.config.get("bounds", {})
        bounds_min = (b["x"][0], b["y"][0], b["z"][0])
        bounds_max = (b["x"][1], b["y"][1], b["z"][1])

        return isocontour_extract(
            shape,
            axis=axis,
            stations=stations,
            bounds_min=bounds_min,
            bounds_max=bounds_max,
            normal_mode=normal_mode,
            base_res=base_res,
            levels=levels,
            lipschitz=lipschitz,
        )

    def rasterize_2d(
        self,
        plane: str = "xy",
        offset: float = 0.0,
        resolution: tuple[int, int] = (128, 128),
        extents: tuple[tuple[float, float], tuple[float, float]] | None = None,
        epsilon: float = 0.01,
        name: str | None = None,
    ) -> "RasterResult":
        """Rasterize a shape into differentiable 2D occupancy at a slice plane.

        Args:
            plane: Axis-aligned slice plane ('xy', 'xz', or 'yz').
            offset: Position along the normal axis (e.g. z-value for 'xy').
            resolution: (H, W) grid resolution in pixels.
            extents: ((u_min, u_max), (v_min, v_max)) bounds for the grid
                axes. Defaults to the program's bounds for those axes.
            epsilon: Sigmoid sharpness. Smaller = sharper boundary.
            name: Shape name for multi-body output. If None, uses the
                single-body output shape.

        Returns:
            RasterResult with occupancy [B, H, W] and raw SDF [B, H, W].
        """
        from .measure.rasterize import _PLANE_AXIS_MAP, rasterize_2d

        if plane not in _PLANE_AXIS_MAP:
            raise ValueError(f"plane must be 'xy', 'xz', or 'yz', got '{plane}'")

        # Resolve shape (same pattern as isocontour)
        if name is not None:
            shapes_config = self.config.get("shapes", {})
            shape = self._build_single_shape(name, shapes_config)
        else:
            self._build_shapes()
            if self._shapes is not None:
                raise ValueError(
                    "Multi-body output requires 'name' parameter. "
                    f"Available shapes: {sorted(self._shapes.keys())}"
                )
            if self._shape is None:
                raise RuntimeError("Single-body output unset shape. Should not happen.")
            shape = self._shape

        # Auto-derive extents from program bounds if not provided
        if extents is None:
            ax_u, ax_v, _ax_n = _PLANE_AXIS_MAP[plane]
            axis_names = ["x", "y", "z"]
            b = self.config["bounds"]
            extents = (
                tuple(b[axis_names[ax_u]]),
                tuple(b[axis_names[ax_v]]),
            )

        return rasterize_2d(
            shape,
            plane=plane,
            offset=offset,
            resolution=resolution,
            extents=extents,
            epsilon=epsilon,
        )

    def __call__(
        self, points: Tensor, backend: str | None = None
    ) -> Tensor | dict[str, Tensor]:
        """
        Evaluate the SDF at given points.

        Compiled by default (torchcad.compiler: one fused kernel for field and
        gradients on CUDA, CPU and MPS; params are kernel inputs, so new param
        values do not recompile). A program that cannot be compiled runs eager,
        with one warning naming the reason.

        Args:
            points: [N, 3] tensor of 3D points ([B, N, 3] points run eager)
            backend: "compiled", "eager", or None for the default
                (environment variable TORCHCAD_BACKEND, else "compiled")

        Returns:
            Single body: [B, N] tensor of signed distances
            Multi-body: Dict[str, Tensor] keyed by body name
        """
        from .compiler.dispatch import evaluate

        return evaluate(self, points, backend)

    def taps(
        self,
        points: Tensor,
        names: list[str],
        backend: str | None = None,
    ) -> dict[str, Tensor]:
        """
        Evaluate named nodes ("taps"): the value each node returns to its parent.

        Args:
            points: [N, 3] tensor of 3D points
            names: Node paths ("body/lobes/a") or YAML names used by exactly one call
            backend: As in __call__

        Returns:
            Dict name -> [B, N] tensor, differentiable, in request order
        """
        from .compiler.dispatch import evaluate_taps

        return evaluate_taps(self, points, names, backend)

    def compile(
        self,
        background: bool = False,
        dtype: torch.dtype = torch.float32,
        strict: bool = False,
    ) -> "threading.Thread | None":
        """Build the fused kernel of this program's tree and use it for later calls.

        On CUDA, calls first evaluate through per-primitive templates (short compile per new tree);
        the fused kernel is one kernel for the whole tree: slower to build, faster to run. A changed
        tree (another YAML structure) starts with templates again until compile() is called for it.
        CPU and MPS calls always use the fused kernel.

        Args:
            background: Return at once and swap the fused kernel in when it is ready (returns the thread;
                join() waits), else block until it is in place.
            dtype: Point dtype of the calls to serve.
            strict: Raise if the program cannot be compiled, now and in later calls (and in its
                with_params copies), instead of warning once and running eager.

        Returns:
            The compile thread with background=True, else None.
        """
        from torchcad.compiler.dispatch import compile_fused

        self._strict = strict
        return compile_fused(self, dtype=dtype, background=background)

    def _eager_call(self, points: Tensor) -> Tensor | dict[str, Tensor]:
        """Evaluate the SDF with the eager shape tree (the "eager" backend)."""
        self._build_shapes()

        if self._shapes is not None:
            # Multi-body output
            return {name: shape(points) for name, shape in self._shapes.items()}
        # Single-body output (backwards compatible)
        if self._shape is None:
            raise RuntimeError("Evaluation of sdf for undefined single body shape")
        return self._shape(points)

    def __repr__(self) -> str:
        name = self.config.get("name", "unnamed")
        output = self.config.get("output", "?")
        if self.is_multi_body:
            return f"<CADProgram '{name}' output={output}>"
        return f"<CADProgram '{name}' output='{output}'>"


def exec_module(name: str) -> None:
    """Execute a module, but dont bring them into scope.

    This is useful to populate `SHAPE_LOADERS`.
    """
    spec = importlib.util.find_spec(name)
    if spec is None or spec.loader is None:
        raise RuntimeError(
            f"Undefined spec or spec.loader when trying to execute module: {name}"
        )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
