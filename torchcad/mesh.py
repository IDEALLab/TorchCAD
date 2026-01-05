"""
Mesh Extraction Module

Converts SDF functions to triangle meshes, to tet meshes (sdf_to_volume_mesh, stuffing), and to
surface point clouds (sdf_to_point_cloud).

Grid size: every extractor takes resolution (cells across the largest extent of the box, a power
of 2) or spacing (cell size in model units). See grid_resolution_and_spacing().
Triangle mesh backends:
- 'skimage': scikit-image marching cubes (CPU only, not differentiable)
- 'sparse-dmc': Sparse octree + dual marching cubes (any device, differentiable)
- 'octree': batched sparse octree, surface 'dmc' or 'dc' (CUDA kernels on CUDA, for compiled
  programs and eager fields; torch reference on CPU/MPS; differentiable; torchcad/octree)

Boundary clipping detection:
    After SDF grid evaluation, the dense ``skimage`` backend checks whether any
    SDF values on the 6 boundary faces of the bounding box are negative. If so,
    a ``warnings.warn()`` is emitted listing which faces are clipped. The
    sparse-dmc backend performs the same check inside
    ``sparsedmc/core.py:octree_sdf_eval()``.
"""

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal, Protocol, cast, runtime_checkable

import numpy as np
import torch
from torch import Tensor

if TYPE_CHECKING:
    from torchcad.core import Backend


@runtime_checkable
class MeshTimer(Protocol):
    """Protocol for mesh extraction phase timing.

    Any object with a ``start(name)`` method satisfies this protocol.
    Each ``start()`` call implicitly ends the previous phase.
    """

    def start(self, name: str) -> None: ...


@dataclass
class MeshResult:
    """
    Batched mesh result.

    Uses lists of tensors because mesh sizes vary per batch.

    FUTURE: If batched meshing is implemented, redesign to use:
    - vertices: Tensor [B, V_max, 3] (padded)
    - vertex_mask: Tensor [B, V_max] (validity mask)

    Attributes:
        vertices: List of vertex tensors, one per batch element. Each: [V_i, 3]
        faces: List of face tensors, one per batch element. Each: [F_i, 3]
        batch_size: Number of batch elements (always >= 1, never None)
        backend: Which backend was used ('skimage' or 'sparse-dmc')
        xyz_min: Minimum bounds of mesh extraction volume [x, y, z]
        xyz_max: Maximum bounds of mesh extraction volume [x, y, z]
        resolution: Grid resolution used for mesh extraction
    """

    # Lists of per-batch tensors (length = batch_size)
    vertices: list[Tensor]
    faces: list[Tensor]

    # Metadata
    batch_size: int  # Always >= 1, never None
    backend: str
    xyz_min: tuple[float, float, float]
    xyz_max: tuple[float, float, float]
    resolution: int

    def __getitem__(self, idx: int) -> "MeshResult":
        """Extract single batch element."""
        if idx >= self.batch_size:
            raise IndexError(
                f"Index {idx} out of range for batch_size={self.batch_size}"
            )

        return MeshResult(
            vertices=[self.vertices[idx]],
            faces=[self.faces[idx]],
            batch_size=1,
            backend=self.backend,
            xyz_min=self.xyz_min,
            xyz_max=self.xyz_max,
            resolution=self.resolution,
        )

    def __iter__(self):
        """
        Tuple unpacking returns lists of tensors.

        Returns (List[vertices], List[faces]).
        """
        return iter((self.vertices, self.faces))

    def __repr__(self):
        if self.batch_size == 1:
            # Single batch - show mesh stats
            v = self.vertices[0].shape[0]
            f = self.faces[0].shape[0]
            return (
                f"<MeshResult batch=1 vertices={v} faces={f} backend='{self.backend}'>"
            )
        # Multiple batches - just show batch count
        return f"<MeshResult batch={self.batch_size} backend='{self.backend}'>"


@dataclass
class VolumeMeshResult:
    """
    Batched tet mesh result.

    Uses lists of tensors because mesh sizes vary per batch.

    Attributes:
        nodes: List of node tensors, one per batch element. Each: [N_i, 3]
        tets: List of tet tensors, one per batch element. Each: [M_i, 4], positive orientation
        batch_size: Number of batch elements (always >= 1)
        backend: Which mesher was used ('stuffing')
        xyz_min: Minimum bounds of the meshed volume [x, y, z]
        xyz_max: Maximum bounds of the meshed volume [x, y, z]
        spacing: Lattice spacing
    """

    nodes: list[Tensor]
    tets: list[Tensor]
    batch_size: int
    backend: str
    xyz_min: tuple[float, float, float]
    xyz_max: tuple[float, float, float]
    spacing: float

    def __getitem__(self, idx: int) -> "VolumeMeshResult":
        """Extract single batch element."""
        if idx >= self.batch_size:
            raise IndexError(
                f"Index {idx} out of range for batch_size={self.batch_size}"
            )
        return VolumeMeshResult(
            nodes=[self.nodes[idx]],
            tets=[self.tets[idx]],
            batch_size=1,
            backend=self.backend,
            xyz_min=self.xyz_min,
            xyz_max=self.xyz_max,
            spacing=self.spacing,
        )

    def __iter__(self):
        """
        Tuple unpacking returns lists of tensors.

        Returns (List[nodes], List[tets]).
        """
        return iter((self.nodes, self.tets))

    def __repr__(self):
        if self.batch_size == 1:
            n = self.nodes[0].shape[0]
            m = self.tets[0].shape[0]
            return f"<VolumeMeshResult batch=1 nodes={n} tets={m} backend='{self.backend}'>"
        return f"<VolumeMeshResult batch={self.batch_size} backend='{self.backend}'>"


def sdf_to_volume_mesh(
    sdf_fn: Callable[[Tensor], Tensor],
    xyz_min: tuple[float, float, float],
    xyz_max: tuple[float, float, float],
    spacing: float | None,
    batch_size: int | None = 1,
    device: torch.device | None = None,
    resolution: int | None = None,
) -> VolumeMeshResult:
    """
    Convert SDF to a tet mesh by isosurface stuffing.

    Args:
        sdf_fn: SDF function [N, 3] -> [B, N]
        xyz_min: Bounding box min corner. Lattice planes lie at xyz_min + k * spacing.
        xyz_max: Bounding box max corner
        spacing: Lattice spacing (tet size), or None if resolution is given
        batch_size: Batch size (None is treated as 1)
        device: Torch device (default CPU)
        resolution: Cells across the largest extent (spacing = extent / resolution, resolution
            rounded up to a power of 2), or None if spacing is given

    Returns:
        VolumeMeshResult with lists of per-batch tensors
    """
    from .stuffing import stuff

    if batch_size is None:
        batch_size = 1
    _, spacing = grid_resolution_and_spacing(xyz_min, xyz_max, resolution, spacing)

    nodes, tets = stuff(
        sdf_fn,
        xyz_min,
        xyz_max,
        spacing,
        device=device,
    )
    if len(nodes) != batch_size:
        raise ValueError(
            f"SDF returned batch size {len(nodes)}, expected {batch_size}. "
            "Pass the batch size of the shape."
        )
    return VolumeMeshResult(
        nodes=nodes,
        tets=tets,
        batch_size=batch_size,
        backend="stuffing",
        xyz_min=xyz_min,
        xyz_max=xyz_max,
        spacing=spacing,
    )


@dataclass
class PointCloudResult:
    """
    Batched surface point cloud.

    Uses lists of tensors because point counts vary per batch.

    Attributes:
        points: List of point tensors, one per batch element. Each: [N_i, 3]
        normals: List of unit outward normal tensors, one per batch element. Each: [N_i, 3]
        batch_size: Number of batch elements (always >= 1)
        backend: Which sampler was used ('pointcloud')
        xyz_min: Minimum corner of the sampling grid [x, y, z]
        xyz_max: Maximum corner of the sampling grid [x, y, z]
        spacing: Cell size of the sampling grid, about one point per spacing^2 of area
    """

    points: list[Tensor]
    normals: list[Tensor]
    batch_size: int
    backend: str
    xyz_min: tuple[float, float, float]
    xyz_max: tuple[float, float, float]
    spacing: float

    def __getitem__(self, idx: int) -> "PointCloudResult":
        """Extract single batch element."""
        if idx >= self.batch_size:
            raise IndexError(
                f"Index {idx} out of range for batch_size={self.batch_size}"
            )
        return PointCloudResult(
            points=[self.points[idx]],
            normals=[self.normals[idx]],
            batch_size=1,
            backend=self.backend,
            xyz_min=self.xyz_min,
            xyz_max=self.xyz_max,
            spacing=self.spacing,
        )

    def __iter__(self):
        """
        Tuple unpacking returns lists of tensors.

        Returns (List[points], List[normals]).
        """
        return iter((self.points, self.normals))

    def __repr__(self):
        if self.batch_size == 1:
            return f"<PointCloudResult batch=1 points={self.points[0].shape[0]}>"
        return f"<PointCloudResult batch={self.batch_size}>"


def grid_resolution_and_spacing(
    xyz_min: tuple[float, float, float],
    xyz_max: tuple[float, float, float],
    resolution: int | None,
    spacing: float | None,
) -> tuple[int, float]:
    """
    (resolution, spacing) of a cubic grid anchored at xyz_min that covers the box.

    Give exactly one of resolution and spacing. resolution is rounded up to a power of 2 and
    spacing = largest extent / resolution. For a given spacing, resolution is the smallest power
    of 2 (at least 8) with resolution * spacing >= largest extent.

    Args:
        xyz_min: Bounding box min corner.
        xyz_max: Bounding box max corner.
        resolution: Cells across the largest extent, or None.
        spacing: Cell size in model units, or None.

    Returns:
        (resolution, spacing)
    """
    if (resolution is None) == (spacing is None):
        raise ValueError(
            f"Give exactly one of resolution and spacing, got resolution={resolution}, "
            f"spacing={spacing}."
        )
    extent = max(hi - lo for lo, hi in zip(xyz_min, xyz_max))
    if spacing is not None:
        if spacing <= 0:
            raise ValueError(f"spacing must be positive, got {spacing}.")
        resolution = 8
        while resolution * spacing < extent:
            resolution *= 2
        return resolution, spacing
    assert resolution is not None  # exactly one of the two is set (checked above)
    if resolution < 2:
        raise ValueError(f"resolution must be at least 2, got {resolution}.")
    power = 2
    while power < resolution:
        power *= 2
    return power, extent / power


def _check_boundary_clipping(
    sdf_grid: "Tensor | np.ndarray",
    xyz_min: tuple[float, float, float],
    xyz_max: tuple[float, float, float],
    batch_index: int | None = None,
) -> None:
    """
    Check if SDF values on boundary faces of the bounding box are negative.

    Negative SDF on a boundary face means the shape extends beyond the mesh
    extraction volume and is being clipped. Emits a warning listing which
    faces are affected.

    Args:
        sdf_grid: 3D SDF grid [res_x, res_y, res_z] (numpy or torch tensor).
        xyz_min: Bounding box min corner (x, y, z).
        xyz_max: Bounding box max corner (x, y, z).
        batch_index: If not None, include batch index in warning message.
    """
    # Convert to numpy for uniform handling
    if isinstance(sdf_grid, Tensor):
        grid = sdf_grid.detach().cpu().numpy()
    else:
        grid = sdf_grid

    face_labels = {
        "x_min": grid[0, :, :],
        "x_max": grid[-1, :, :],
        "y_min": grid[:, 0, :],
        "y_max": grid[:, -1, :],
        "z_min": grid[:, :, 0],
        "z_max": grid[:, :, -1],
    }

    clipped_faces = []
    for label, face_sdf in face_labels.items():
        if np.any(face_sdf < 0):
            clipped_faces.append(label)

    if clipped_faces:
        warn_clipped(clipped_faces, xyz_min, xyz_max, batch_index)


class ClippingWarning(UserWarning):
    """The shape crosses the mesh bounds and is cut off there."""


class ThinFaceWarning(UserWarning):
    """Part of the shape is thinner than a grid cell, so the mesher's grid misses it."""


_default_formatwarning = warnings.formatwarning


def _formatwarning(message, category, filename, lineno, line=None):
    """Print ClippingWarning as one line, other warnings as usual."""
    if issubclass(category, ClippingWarning):
        return f"TorchCAD warning: {message}\n"
    return _default_formatwarning(message, category, filename, lineno, line)


warnings.formatwarning = _formatwarning


def warn_clipped(
    clipped_faces: list[str],
    xyz_min: tuple[float, float, float],
    xyz_max: tuple[float, float, float],
    batch_index: int | None = None,
) -> None:
    """Warn in one line that the shape is cut off at the given bound faces."""
    batch_str = f" (batch {batch_index})" if batch_index is not None else ""
    box = ", ".join(
        f"{axis}=[{lo:g}, {hi:g}]" for axis, lo, hi in zip("xyz", xyz_min, xyz_max)
    )
    warnings.warn(
        f"shape{batch_str} is cut off at the mesh bounds on {', '.join(clipped_faces)} "
        f"(bounds {box}). Enlarge the bounds to include the full shape.",
        ClippingWarning,
    )


def project_mesh(
    mesh: "MeshResult",
    sdf_fn: Callable[[Tensor], Tensor],
    max_displacement: float | None = None,
) -> "MeshResult":
    """
    Project existing mesh vertices onto a new isosurface.

    Lightweight alternative to full remeshing: v_new = v - sdf(v) * normal.
    Requires only 1 SDF eval per vertex with zero octree/table overhead.
    Differentiable — gradients flow through sdf_fn back to network weights.

    All heavy compute (normals, SDF eval, projection) is fully vectorized
    over the batch dimension — no Python for-loops over B.

    Args:
        mesh: Existing MeshResult to project
        sdf_fn: SDF function. Accepts [B, N, 3] -> [B, N] (Shape objects work).
        max_displacement: If set, clamp per-vertex displacement magnitude.

    Returns:
        New MeshResult with updated vertices, same faces and metadata.
    """
    B = mesh.batch_size
    device = mesh.vertices[0].device
    dtype = mesh.vertices[0].dtype

    V_counts = [v.shape[0] for v in mesh.vertices]
    F_counts = [f.shape[0] for f in mesh.faces]
    V_max = max(V_counts)
    F_max = max(F_counts)

    # 1. Pad vertices and faces to [B, V_max/F_max, 3]
    #    Padded faces point to vertex 0, whose padded position is [0,0,0],
    #    so cross products for padded faces are zero — no corruption.
    verts_padded = torch.zeros(B, V_max, 3, device=device, dtype=dtype)
    faces_padded = torch.zeros(B, F_max, 3, device=device, dtype=torch.long)
    for b in range(B):
        verts_padded[b, : V_counts[b]] = mesh.vertices[b]
        faces_padded[b, : F_counts[b]] = mesh.faces[b]

    # 2. Batched vertex normals — fully vectorized
    #    Gather face corner vertices via the padded face indices
    def _gather_corner(corner: int) -> Tensor:
        idx = (
            faces_padded[:, :, corner].unsqueeze(-1).expand(-1, -1, 3)
        )  # [B, F_max, 3]
        return torch.gather(verts_padded, 1, idx)  # [B, F_max, 3]

    v0, v1, v2 = _gather_corner(0), _gather_corner(1), _gather_corner(2)
    face_normals = torch.cross(v1 - v0, v2 - v0, dim=-1)  # [B, F_max, 3]

    #    Scatter-add face normals onto vertices (dim=1 operates per batch)
    vertex_normals = torch.zeros_like(verts_padded)  # [B, V_max, 3]
    for corner in range(3):
        idx = (
            faces_padded[:, :, corner].unsqueeze(-1).expand(-1, -1, 3)
        )  # [B, F_max, 3]
        vertex_normals.scatter_add_(1, idx, face_normals)

    norms = vertex_normals.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    vertex_normals = vertex_normals / norms

    # 3. Batched SDF eval: [B, V_max, 3] -> [B, V_max]
    sdf_vals = sdf_fn(verts_padded)

    # 4. Project: v_new = v - sdf * normal  (fully batched)
    displacement = sdf_vals.unsqueeze(-1) * vertex_normals  # [B, V_max, 3]

    if max_displacement is not None:
        disp_mag = displacement.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        scale = (max_displacement / disp_mag).clamp(max=1.0)
        displacement = displacement * scale

    new_verts_padded = verts_padded - displacement

    # 5. Unpad back to list
    new_vertices = [new_verts_padded[b, : V_counts[b]] for b in range(B)]

    return MeshResult(
        vertices=new_vertices,
        faces=list(mesh.faces),
        batch_size=B,
        backend=mesh.backend,
        xyz_min=mesh.xyz_min,
        xyz_max=mesh.xyz_max,
        resolution=mesh.resolution,
    )


def sdf_to_point_cloud(
    sdf_fn: Callable[[Tensor], Tensor],
    xyz_min: tuple[float, float, float],
    xyz_max: tuple[float, float, float],
    resolution: int | None,
    spacing: float | None,
    batch_size: int | None = 1,
    snap_steps: int = 1,
    uniform: bool = True,
    generator: torch.Generator | None = None,
    device: torch.device | None = None,
) -> PointCloudResult:
    """
    Sample points on the surface f = 0, about one per spacing^2 of area.

    Differentiable: if the field carries grad, points move with the surface and normals carry
    grad (see pointcloud/core.py).

    Args:
        sdf_fn: SDF function [N, 3] -> [B, N], and [B, N, 3] -> [B, N]
        xyz_min: Bounding box min corner. The grid is anchored here.
        xyz_max: Bounding box max corner
        resolution: Cells across the largest extent, or None if spacing is given
        spacing: Cell size in model units, or None if resolution is given
        batch_size: Batch size (None is treated as 1)
        snap_steps: Snap cycles of one move and one field call (at least 1; 3 reaches float32 precision)
        uniform: If True, subsample to about uniform density for all face orientations
        generator: Random generator for the subsampling
        device: Torch device (default CPU)

    Returns:
        PointCloudResult with lists of per-batch tensors
    """
    from .pointcloud import sample_surface_points

    if batch_size is None:
        batch_size = 1
    resolution, spacing = grid_resolution_and_spacing(
        xyz_min, xyz_max, resolution, spacing
    )
    points, normals = sample_surface_points(
        sdf_fn,
        xyz_min,
        xyz_max,
        resolution=None,
        spacing=spacing,
        snap_steps=snap_steps,
        uniform=uniform,
        device=device,
        generator=generator,
    )
    if len(points) != batch_size:
        raise ValueError(
            f"SDF returned batch size {len(points)}, expected {batch_size}. "
            "Pass the batch size of the shape."
        )
    return PointCloudResult(
        points=points,
        normals=normals,
        batch_size=batch_size,
        backend="pointcloud",
        xyz_min=xyz_min,
        xyz_max=cast(
            tuple[float, float, float],
            tuple(lo + resolution * spacing for lo in xyz_min),
        ),
        spacing=spacing,
    )


MESHERS = ("octree", "sparse-dmc", "skimage", "diso-mc", "diso-dmc")


def renamed_mesher_args(
    where: str,
    mesher: "Backend | None",
    backend: str | None = None,
    field_backend: str | None = None,
    field: bool = True,
) -> "tuple[Backend | None, str | None]":
    """Map the old argument names of the mesh entry points to the new ones (one release).

    New: mesher= selects the mesher ('octree', 'sparse-dmc', ...) and backend= selects the field
    evaluation ('compiled' or 'eager'), as in prog(points, backend=...). Old: backend= was the
    mesher and field_backend= the field. Each old use warns (DeprecationWarning).

    Args:
        where: Name of the entry point (for the messages).
        mesher: The mesher= argument.
        backend: The backend= argument. A mesher name (or any value, if field is False) is the
            old spelling of mesher=.
        field_backend: The old field_backend= argument.
        field: Whether the entry point has a field backend= argument.

    Returns:
        (mesher, field backend), each None if not given.

    Raises:
        ValueError: If the old and the new spelling are both given.
    """
    if backend is not None and (backend in MESHERS or not field):
        if mesher is not None:
            raise ValueError(
                f"{where}: give the mesher once, as mesher= (backend={backend!r} is its old name)."
            )
        warnings.warn(
            f"{where}(backend={backend!r}) is deprecated: the mesher is now mesher={backend!r}"
            + (
                " and backend= selects the field evaluation ('compiled' or 'eager')."
                if field
                else "."
            ),
            DeprecationWarning,
            stacklevel=3,
        )
        # The old spelling passes the name through unchecked, as mesher= does: the mesher validates it.
        mesher, backend = cast("Backend", backend), None
    if field_backend is not None:
        if backend is not None:
            raise ValueError(
                f"{where}: give the field backend once, as backend= (field_backend= is its old name)."
            )
        warnings.warn(
            f"{where}(field_backend=...) is deprecated: use backend={field_backend!r}.",
            DeprecationWarning,
            stacklevel=3,
        )
        backend = field_backend
    return mesher, backend


def check_mesher_options(
    mesher: str,
    surface: str | None = None,
    timer: MeshTimer | None = None,
) -> None:
    """Raise for an option the chosen mesher does not use (instead of ignoring it).

    Args:
        mesher: 'octree', 'sparse-dmc', 'skimage' or 'diso-*'.
        surface: Octree only (None: not given).
        timer: Sparse-dmc only (None: not given).

    Raises:
        ValueError: If an option is given that this mesher does not use.
    """
    if surface is not None and mesher != "octree":
        raise ValueError(
            f"surface={surface!r} is an option of the 'octree' mesher; {mesher!r} does not use it."
        )
    if mesher != "sparse-dmc" and timer is not None:
        raise ValueError(
            f"timer is an option of the 'sparse-dmc' mesher; {mesher!r} does not use it."
        )


def sdf_to_mesh(
    sdf_fn: Callable[[Tensor], Tensor],
    xyz_min: tuple[float, float, float],
    xyz_max: tuple[float, float, float],
    resolution: int | None,
    mesher: "Backend | None" = None,
    batch_size: int | None = 1,
    device: torch.device | None = None,
    timer: MeshTimer | None = None,
    spacing: float | None = None,
    surface: str | None = None,
    backend: str | None = None,
) -> MeshResult:
    """
    Convert SDF to mesh.

    Always returns single MeshResult with lists (batch_size always int >= 1).

    Args:
        sdf_fn: SDF function [N, 3] -> [B, N]
        xyz_min: Bounding box min corner
        xyz_max: Bounding box max corner
        resolution: Grid resolution per axis, or None if spacing is given
        mesher: 'octree' (default), 'sparse-dmc' or 'skimage'
        batch_size: Batch size (always int >= 1, default 1)
        spacing: Cell size in model units, or None if resolution is given. The grid is then a
            cube of a power-of-2 resolution anchored at xyz_min, which covers the box.
        surface: octree only: 'dmc' (vertex = mean of the edge crossings) or 'dc' (dual contouring:
            QEF of the exact normals, sharp edges and corners). None: 'dc'.
        backend: Deprecated name of mesher.

    Returns:
        MeshResult with lists of per-batch tensors

    Raises:
        ValueError: If mesher is invalid, or an option is given that it does not use
            (surface: octree only; timer: sparse-dmc only).
    """
    mesher, _ = renamed_mesher_args("sdf_to_mesh", mesher, backend, field=False)
    mesher = "octree" if mesher is None else mesher
    check_mesher_options(mesher, surface, timer)
    # Treat None batch_size as 1 (unbatched)
    if batch_size is None:
        batch_size = 1
    if mesher == "octree":
        from .octree.api import mesh_function

        return mesh_function(
            sdf_fn,
            xyz_min,
            xyz_max,
            resolution,
            batch_size,
            device,
            surface or "dc",
            spacing,
        )
    if spacing is not None or resolution is None:
        resolution, spacing = grid_resolution_and_spacing(
            xyz_min, xyz_max, resolution, spacing
        )
        xyz_max = (
            xyz_min[0] + resolution * spacing,
            xyz_min[1] + resolution * spacing,
            xyz_min[2] + resolution * spacing,
        )

    # Validate mesher
    valid_meshers = ("skimage", "sparse-dmc", "octree")
    if mesher not in valid_meshers:
        raise ValueError(f"mesher must be one of {valid_meshers}, got '{mesher}'.")

    # Dispatch to mesher
    if mesher == "skimage":
        return _mesh_skimage(sdf_fn, xyz_min, xyz_max, resolution, batch_size)
    if mesher == "sparse-dmc":
        return _mesh_sparse_dmc(
            sdf_fn,
            xyz_min,
            xyz_max,
            resolution,
            batch_size,
            device=device,
            timer=timer,
        )
    mesher_base, algorithm = mesher.split("-", 1)
    if mesher_base == "diso" and algorithm in {"mc", "dmc"}:
        return _mesh_diso(
            sdf_fn,
            xyz_min,
            xyz_max,
            resolution,
            batch_size,
            algorithm=cast(Algorithm, algorithm),
        )
    raise ValueError(f"Unknown mesher: {mesher}")


Algorithm = Literal["mc", "dmc"]


def _mesh_diso(
    sdf_fn: Callable[[Tensor], Tensor],
    xyz_min: tuple[float, float, float],
    xyz_max: tuple[float, float, float],
    resolution: int,
    batch_size: int,
    algorithm: Algorithm,
) -> MeshResult:
    """
    Mesh extraction using diso (DiffMC or DiffDMC).

    CUDA-only. Raises RuntimeError on CPU/MPS devices.
    """
    # CUDA check - ERROR not warning
    if not torch.cuda.is_available():
        raise RuntimeError(
            f"diso backend 'diso-{algorithm}' requires CUDA. "
            f"No CUDA device available. "
            f"Use 'skimage' instead."
        )

    from diso import DiffDMC, DiffMC

    device = "cuda"

    # Select algorithm
    if algorithm == "mc":
        extractor = DiffMC(dtype=torch.float32).cuda()
    else:
        extractor = DiffDMC(dtype=torch.float32).cuda()

    # Create 3D grid for SDF evaluation
    x = torch.linspace(float(xyz_min[0]), float(xyz_max[0]), resolution, device=device)
    y = torch.linspace(float(xyz_min[1]), float(xyz_max[1]), resolution, device=device)
    z = torch.linspace(float(xyz_min[2]), float(xyz_max[2]), resolution, device=device)
    grid = torch.stack(torch.meshgrid(x, y, z, indexing="ij"), dim=-1)
    grid_points = grid.reshape(-1, 3)

    # Evaluate SDF
    sdf_values = sdf_fn(grid_points)  # [B, N] or [N]
    if sdf_values.dim() == 1:
        sdf_values = sdf_values.unsqueeze(0)

    # Reshape to 3D grid: [B, res, res, res]
    sdf_grids = sdf_values.reshape(batch_size, resolution, resolution, resolution)

    # Check for boundary clipping
    for b in range(batch_size):
        _check_boundary_clipping(
            sdf_grids[b],
            xyz_min,
            xyz_max,
            batch_index=b if batch_size > 1 else None,
        )

    # Extract meshes per batch
    vertices_list = []
    faces_list = []

    for b in range(batch_size):
        # diso outputs vertices in [0,1], normalize=True
        verts, faces = extractor(sdf_grids[b], isovalue=0.0, normalize=True)

        # Scale from [0,1] to world coordinates
        scale = torch.tensor(
            [xyz_max[0] - xyz_min[0], xyz_max[1] - xyz_min[1], xyz_max[2] - xyz_min[2]],
            device=device,
        )
        offset = torch.tensor([xyz_min[0], xyz_min[1], xyz_min[2]], device=device)
        verts = verts * scale + offset

        vertices_list.append(verts)
        faces_list.append(faces)

    return MeshResult(
        vertices=vertices_list,
        faces=faces_list,
        batch_size=batch_size,
        backend=f"diso-{algorithm}",
        xyz_min=xyz_min,
        xyz_max=xyz_max,
        resolution=resolution,
    )


def _mesh_skimage(
    sdf_fn: Callable[[Tensor], Tensor],
    xyz_min: tuple[float, float, float],
    xyz_max: tuple[float, float, float],
    resolution: int,
    batch_size: int,
) -> MeshResult:
    """
    Mesh extraction using scikit-image marching cubes.

    Always returns single MeshResult with lists (batch_size always int >= 1).
    """
    from skimage.measure import marching_cubes

    # Create 3D grid
    x = torch.linspace(float(xyz_min[0]), float(xyz_max[0]), resolution)
    y = torch.linspace(float(xyz_min[1]), float(xyz_max[1]), resolution)
    z = torch.linspace(float(xyz_min[2]), float(xyz_max[2]), resolution)
    grid = torch.stack(torch.meshgrid(x, y, z, indexing="ij"), dim=-1)
    points = grid.reshape(-1, 3)

    # Evaluate SDF
    with torch.no_grad():
        sdf_values = sdf_fn(points)

    # Handle unbatched SDF output: [N] -> [1, N]
    if sdf_values.dim() == 1:
        sdf_values = sdf_values.unsqueeze(0)

    def extract_single(sdf_3d: np.ndarray) -> tuple[Tensor, Tensor]:
        """Extract mesh from single 3D SDF grid. Returns (vertices, faces)."""
        verts, faces, _normals, _values = marching_cubes(sdf_3d, level=0.0)

        # Scale to world coordinates
        scale = np.array(
            [
                (xyz_max[0] - xyz_min[0]) / (resolution - 1),
                (xyz_max[1] - xyz_min[1]) / (resolution - 1),
                (xyz_max[2] - xyz_min[2]) / (resolution - 1),
            ]
        )
        offset = np.array([xyz_min[0], xyz_min[1], xyz_min[2]])
        verts = verts * scale + offset

        return (
            torch.from_numpy(verts.copy()).float(),
            torch.from_numpy(faces.copy()).long(),
        )

    # Always return single MeshResult with lists
    # batch_size is always int >= 1
    sdf_grids = sdf_values.reshape(batch_size, resolution, resolution, resolution)

    # Check for boundary clipping
    for b in range(batch_size):
        _check_boundary_clipping(
            sdf_grids[b],
            xyz_min,
            xyz_max,
            batch_index=b if batch_size > 1 else None,
        )

    # Extract per-batch meshes
    vertices_list = []
    faces_list = []

    for b in range(batch_size):
        verts_b, faces_b = extract_single(sdf_grids[b].cpu().numpy())
        vertices_list.append(verts_b)
        faces_list.append(faces_b)

    return MeshResult(
        vertices=vertices_list,
        faces=faces_list,
        batch_size=batch_size,
        backend="skimage",
        xyz_min=xyz_min,
        xyz_max=xyz_max,
        resolution=resolution,
    )


def _mesh_sparse_dmc(
    sdf_fn: Callable[[Tensor], Tensor],
    xyz_min: tuple[float, float, float],
    xyz_max: tuple[float, float, float],
    resolution: int,
    batch_size: int,
    device: torch.device | None = None,
    timer: MeshTimer | None = None,
) -> MeshResult:
    """
    Mesh extraction using sparse octree + dual marching cubes.

    Works on any device (CPU, MPS, CUDA). Differentiable.
    Resolution must be a power of 2. If not, rounds up to the next power of 2.
    """
    from .sparsedmc import sparse_sdf_to_mesh

    # Round resolution up to next power of 2 if needed
    if resolution < 2 or (resolution & (resolution - 1)) != 0:
        res_po2 = 1
        while res_po2 < resolution:
            res_po2 *= 2
        resolution = res_po2

    vertices_list, faces_list, _ = sparse_sdf_to_mesh(
        sdf_fn,
        xyz_min,
        xyz_max,
        resolution,
        batch_size,
        triangulate=True,
        device=device,
        timer=timer,
    )

    return MeshResult(
        vertices=vertices_list,
        faces=faces_list,
        batch_size=batch_size,
        backend="sparse-dmc",
        xyz_min=xyz_min,
        xyz_max=xyz_max,
        resolution=resolution,
    )
