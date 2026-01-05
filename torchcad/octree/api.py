"""Entry points of the octree mesher: a slot field, a plain SDF callable, or the bodies of a program.

Path: every field on CUDA runs the CUDA pipeline (octree/cuda/pipeline.py): a compiled program inside the
kernels, an eager field (EagerSlotField: shapes, SDF callables) by torch between the kernels. CPU and MPS run the
torch reference (octree/reference.py).
Vertex gradients (Hermite-plane velocity): HermiteVelocity when the field has a param buffer (compiled), else
attach_reference (autograd through the eager field).
"""

import warnings
import weakref
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import torch
from torch import Tensor

from torchcad.compiler.cache_limits import LRUCache
from torchcad.compiler.indexed import IndexedField, design_major_pairs
from torchcad.mesh import (
    MeshResult,
    ThinFaceWarning,
    grid_resolution_and_spacing,
    warn_clipped,
)
from torchcad.octree import layout, reference, split
from torchcad.octree.fields import EagerSlotField, SlotField
from torchcad.octree.gradient import HermiteVelocity, attach_reference
from torchcad.octree.layout import Grid, per_slot
from torchcad.octree.reference import Extraction

# the faces of the bounds box, in the order of Extraction.clipped columns (a body cut by the bounds)
BOUNDS_FACE_NAMES = ("x_min", "x_max", "y_min", "y_max", "z_min", "z_max")


LIPSCHITZ_SAFETY = 2.0  # after a raise, L = this * the largest |grad f| measured at the crossings of the slot
MAX_RAISES = 4
HOLE_CHECK = True  # a slot with a bipolar edge next to a pruned cell (Extraction.missing) is redone more safely
REGION_RES = 32  # power of two (divides every level resolution) or 0 (off); > 0: cells at levels >= this use a learned L per region of a REGION_RES^3 grid (heuristic)
THIN_MIN = 8  # thin cells (Extraction.thin) of a slot before the octree mesher warns that it misses a thin part
REGION_FACTOR = 1.5  # region L = this * the largest |grad f| at the last crossings in the region and its neighbours


@dataclass(frozen=True)
class _Pruning:
    """Heuristic pruning state of the slots (L <= 0: the slot uses the compiled enclosure).

    Attributes:
        lip: Per-slot L (cap of the region L).
        factor: Per-slot region factor (0: the slot does not use the region table).
        table: [S, R^3] region L (R = REGION_RES), or None before the first run that found the surface.
    """

    lip: tuple[float, ...]
    factor: tuple[float, ...]
    table: Tensor | None = None


_learned: dict[tuple, _Pruning] = (
    LRUCache()
)  # the pruning state that worked last, per compiled program and grid


def mesh_slots(
    field: SlotField, grid: Grid, surface: str = "dmc", lipschitz: float = 1.1
) -> tuple[list[Tensor], list[Tensor], Extraction]:
    """Mesh every slot of a field.

    Pruning: a compiled field on CUDA prunes with the enclosure of each body (compiler/bounds: sound
    up to a rounding margin). Bodies with an op that has no bound rule (warned once), and other
    fields, keep a cell if |f(centre)| <= L * half diagonal with a self-correcting L per slot (a
    heuristic, not a bound): a slot whose largest |grad f| at its crossings exceeds its L gets
    L = LIPSCHITZ_SAFETY * that value and the run is repeated. The L that worked is remembered for
    the program (or the eager shapes) and grid, so a design loop pays the extra run once.

    Args:
        field: Slot field (on CUDA: the CUDA pipeline, compiled or eager; else the torch reference).
        grid: Box, resolution and slots.
        surface: "dmc" or "dc".
        lipschitz: Starting L of the field (all slots), > 0 for an eager field.

    Returns:
        (vertices per slot, triangles per slot, extraction). Vertices carry gradients to the
        field's params when grad is enabled.
    """
    start = per_slot(lipschitz, grid.n_slots)
    cuda = field.slot_body.device.type == "cuda"
    if not isinstance(field, IndexedField) and min(start) <= 0:
        raise ValueError(
            f"lipschitz={lipschitz}: an eager field has no compiled enclosure to prune with, so it needs "
            "a Lipschitz constant > 0 (e.g. the default 1.1)"
        )
    if isinstance(field, IndexedField) and cuda:
        _warn_unbounded(field)
        certified = [not ops for ops in field.program.unbounded]
        start = tuple(
            0.0 if certified[int(body)] else L
            for body, L in zip(field.slot_body.tolist(), start)
        )
    key = _learned_key(field, grid)
    region = (
        REGION_RES > 0 and key is not None
    )  # the table is learned per program (or shapes) and grid
    state = (_learned.get(key) if key is not None else None) or _Pruning(
        start, per_slot(REGION_FACTOR if region else 0.0, grid.n_slots)
    )
    state = replace(
        state, lip=tuple(max(a, b) if a > 0 else a for a, b in zip(start, state.lip))
    )
    ex, state = _extract_self_correcting(field, grid, surface, state)
    if key is not None:
        _learned[key] = state
    for s, row in enumerate(ex.clipped.tolist()):
        hit = [name for name, flag in zip(BOUNDS_FACE_NAMES, row) if flag]
        if hit:
            warn_clipped(
                hit,
                grid.lo,
                grid.hi,
                int(field.slot_design[s]) if grid.n_slots > 1 else None,
            )
    if ex.thin is not None and ex.thin.numel() >= THIN_MIN:
        _warn_thin(ex.thin, grid, field)
    vertices = ex.vertices
    if torch.is_grad_enabled() and vertices.shape[0]:
        if isinstance(field, IndexedField) and field.params.requires_grad:
            vertices = HermiteVelocity.apply(
                field.params, ex.vertices, ex.hermite, ex.vertex_edges, field.param_vjp
            )
        elif hasattr(field, "value_with_param_grad"):
            vertices = attach_reference(
                ex.vertices, ex.hermite, ex.vertex_edges, field.value_with_param_grad
            )
    verts, faces = split(ex, vertices)
    return verts, faces, ex


def _warn_thin(keys: Tensor, grid: Grid, field: SlotField) -> None:
    """Warn per slot with at least THIN_MIN thin cells (Extraction.thin) where the mesh misses part of it."""
    slot, xyz = layout.decode(keys)
    centre = layout.positions(grid, xyz, grid.resolution) + 0.5 * grid.cell_size(
        grid.resolution, keys.device
    )
    count = torch.bincount(slot, minlength=grid.n_slots).tolist()
    cell = max(grid.cell_size(grid.resolution, torch.device("cpu")).tolist())
    for s, n in enumerate(count):
        if n < THIN_MIN:
            continue
        mine = centre[slot == s]
        lo, hi = mine.min(0).values.tolist(), mine.max(0).values.tolist()
        box = ", ".join(f"{a}=[{u:.3g}, {v:.3g}]" for a, u, v in zip("xyz", lo, hi))
        body, design = int(field.slot_body[s]), int(field.slot_design[s])
        which = f" (body {body}, design {design})" if grid.n_slots > 1 else ""
        warnings.warn(
            f"octree mesher{which}: the surface passes through {n} grid cells in {box} without a sign "
            f"change at their corners, so the mesh misses it there: part of the shape is thinner than a "
            f"grid cell ({cell:.3g}). Mesh at resolution >= {2 * grid.resolution} (cell <= {cell / 2:.3g}) "
            "or finer, or make that part thicker.",
            ThinFaceWarning,
            stacklevel=3,
        )


def _learned_key(field: SlotField, grid: Grid) -> tuple | None:
    """Key of the remembered pruning state: (program, grid) of a compiled field; (weak references to the shapes,
    grid) of an eager field, which never matches once a shape is gone; None if a shape has no weak reference."""
    if isinstance(field, IndexedField):
        return (field.program, grid)
    try:
        refs = tuple(weakref.ref(shape) for shape in getattr(field, "shapes", ()))
        hash(refs)
    except TypeError:
        return None
    return (refs, tuple(field.slot_body.tolist()), grid) if refs else None


def _region_index(grid: Grid, points: Tensor, slot: Tensor) -> Tensor:
    """Flat index slot * R^3 + region of each point in the REGION_RES^3 grid."""
    r = REGION_RES
    cell = (
        ((points - grid.origin(points.device)) / grid.cell_size(r, points.device))
        .floor()
        .long()
        .clamp(0, r - 1)
    )
    return ((slot * r + cell[:, 0]) * r + cell[:, 1]) * r + cell[:, 2]


def _region_table(
    grid: Grid, ex: Extraction, lip: tuple[float, ...], factor: tuple[float, ...]
) -> Tensor:
    """[S, R^3] region L: the slot's factor * max |grad f| over the crossings of the region and its 26
    neighbours, at least 1.1, at most the slot's L; regions with no crossing nearby and slots with
    factor 0 keep the slot's L."""
    r, n = REGION_RES, grid.n_slots
    if (
        r & (r - 1)
    ):  # the kernels index a level-r' cell's region by xyz // (r' // R): R must divide r'
        raise ValueError(
            f"REGION_RES={r} must be a power of two (0 turns region L off)"
        )
    herm = ex.hermite
    device = herm.grad_norm.device
    steepest = torch.zeros(n * r**3, device=device).scatter_reduce(
        0, _region_index(grid, herm.crossing, herm.slot), herm.grad_norm.float(), "amax"
    )
    near = torch.nn.functional.max_pool3d(steepest.view(n, 1, r, r, r), 3, 1, 1).view(
        n, -1
    )
    slot_lip = torch.tensor(lip, device=device)[:, None].expand(n, r**3)
    slot_factor = torch.tensor(factor, device=device)[:, None]
    regional = torch.clamp(slot_factor * near, min=1.1)
    return torch.where(
        (near > 0) & (slot_factor > 0), torch.minimum(regional, slot_lip), slot_lip
    ).contiguous()


def _extract_self_correcting(
    field: SlotField, grid: Grid, surface: str, state: _Pruning
) -> tuple[Extraction, _Pruning]:
    """Extraction where slots with L > 0 get a self-correcting L (slots with L <= 0 use the enclosure).

    A slot is redone if its largest |grad f| at the crossings exceeds its L (L = LIPSCHITZ_SAFETY * that
    value), or (HOLE_CHECK) if a bipolar edge has a pruned cell around it: the region factor, else L is
    multiplied by LIPSCHITZ_SAFETY. A crossing steeper than the L of its
    region rebuilds the table from this run and redoes the slot.

    Returns:
        (extraction, the pruning state of that extraction with the region table of its crossings).
    """
    for _ in range(MAX_RAISES + 1):
        table = state.table
        ex = _extract(field, grid, surface, state.lip, table)
        if all(L <= 0 for L in state.lip):
            return ex, state
        herm = ex.hermite
        n = grid.n_slots
        steepest = torch.zeros(n, device=herm.grad_norm.device).scatter_reduce(
            0, herm.slot, herm.grad_norm.float(), "amax"
        )
        region_bad = torch.zeros(n, device=herm.grad_norm.device)
        if table is not None:
            over = (
                herm.grad_norm.float()
                > table.view(-1)[_region_index(grid, herm.crossing, herm.slot)]
            ).float()
            region_bad.scatter_reduce_(0, herm.slot, over, "amax")
        host = torch.cat([steepest, region_bad]).tolist()  # one sync
        holes = ex.missing.tolist() if HOLE_CHECK else [0] * n
        lip, factor = list(state.lip), list(state.factor)
        rebuild = False
        for s in range(n):
            g, L = host[s], lip[s]
            if L <= 0:
                continue
            if g > L:
                lip[s] = LIPSCHITZ_SAFETY * g
            elif holes[s] > 0:
                if factor[s] > 0 and table is not None:
                    factor[s] *= LIPSCHITZ_SAFETY
                else:
                    lip[s] = LIPSCHITZ_SAFETY * L
            elif host[n + s] > 0 and factor[s] > 0:
                rebuild = True
        new = _Pruning(
            tuple(lip),
            tuple(factor),
            _region_table(grid, ex, tuple(lip), tuple(factor))
            if any(f > 0 for f in factor)
            else None,
        )
        if new.lip == state.lip and new.factor == state.factor and not rebuild:
            return ex, new
        if (
            rebuild and new.table is not None and state.table is not None
        ):  # rerun with the table of this run's crossings, merged with the old one
            new = replace(new, table=torch.maximum(new.table, state.table))
        state = new
    warnings.warn(
        f"octree mesher: |grad f| above L or holes after {MAX_RAISES} raises; parts may be missing"
    )
    return ex, state


_warned_unbounded: dict[tuple, bool] = (
    LRUCache()
)  # (program, body) already warned about; capped like the other per-program caches


def _warn_unbounded(field: IndexedField) -> None:
    """Warn once per program about bodies whose enclosure has no rule for some op (no pruning near them)."""
    for k, ops in enumerate(field.program.unbounded):
        key = (field.program, k)
        if ops and key not in _warned_unbounded:
            _warned_unbounded[key] = True
            warnings.warn(
                f"octree mesher: body {k} has no sound bound for {sorted(ops)}; it is pruned with a "
                "self-correcting Lipschitz constant (a heuristic)",
                stacklevel=3,
            )


def _extract(
    field: SlotField,
    grid: Grid,
    surface: str,
    lipschitz: tuple[float, ...] | None,
    table: Tensor | None = None,
) -> Extraction:
    """One extraction: the CUDA pipeline for a field on CUDA (compiled or eager), else the torch reference."""
    device = field.slot_body.device
    if device.type == "cuda":
        from torchcad.octree.cuda import pipeline

        return pipeline.extract(field, grid, surface, lipschitz, region=table)
    return reference.extract(
        field, grid, surface, lipschitz, device=device, region=table
    )


def _grid(
    xyz_min: tuple,
    xyz_max: tuple,
    resolution: int | None,
    spacing: float | None,
    n_slots: int,
) -> Grid:
    """Grid of a power-of-2 resolution (rounded up, as sparse-dmc) or of a cell size."""
    if spacing is not None or resolution is None:
        resolution, spacing = grid_resolution_and_spacing(
            xyz_min, xyz_max, resolution, spacing
        )
        xyz_max = tuple(lo + resolution * spacing for lo in xyz_min)
    po2 = 2
    while po2 < resolution:
        po2 *= 2
    return Grid(tuple(xyz_min), tuple(xyz_max), po2, n_slots)


def mesh_function(
    sdf_fn: Callable[[Tensor], Tensor],
    xyz_min: tuple,
    xyz_max: tuple,
    resolution: int | None,
    batch_size: int,
    device: torch.device | None,
    surface: str = "dc",
    spacing: float | None = None,
) -> MeshResult:
    """One SDF callable ([N, 3] -> [B, N]): the CUDA pipeline on CUDA (field by torch between the kernels), the
    torch reference elsewhere.

    Args:
        sdf_fn: Field.
        xyz_min, xyz_max: Box.
        resolution: Cells per axis (rounded up to a power of 2), or None with spacing.
        batch_size: B.
        device: Work device.
        surface: "dmc" or "dc".
        spacing: Cell size instead of resolution.

    Returns:
        MeshResult with backend "octree".
    """
    device = torch.device(device or "cpu")
    grid = _grid(xyz_min, xyz_max, resolution, spacing, batch_size)
    field = EagerSlotField([sdf_fn], [batch_size], device)
    verts, faces, _ = mesh_slots(field, grid, surface)
    return MeshResult(
        verts, faces, batch_size, "octree", grid.lo, grid.hi, grid.resolution
    )


def mesh_program(
    prog,
    names: Sequence[str | None],
    resolution: int | None,
    spacing: float | None,
    surface: str = "dc",
    backend: str | None = None,
) -> dict[str | None, MeshResult]:
    """All these bodies of a program, all designs, in one mesher call.

    Args:
        prog: CADProgram.
        names: Bodies (None for a single-body program).
        resolution, spacing: Grid size (at most one).
        surface: "dmc" or "dc".
        backend: Field evaluation: "compiled", "eager" or None (default: compiled if possible).

    Returns:
        Body name -> MeshResult (one mesh per design of the body).
    """
    from torchcad.compiler import dispatch

    field: SlotField | None = None
    if dispatch._resolve_backend(backend, prog._device or "cpu") == "compiled":
        field = dispatch.indexed_field(prog, names)
        if field is not None and any(
            isinstance(v, Tensor) and v.dtype == torch.float64
            for v in prog.params.values()
        ):
            from torchcad.octree.cuda.pipeline import warn_fp32

            warn_fp32()
    designs = [dispatch._body_batch_size(prog, name) for name in names]
    if field is None:
        device = prog.device
        field = EagerSlotField(
            [prog.get_shape(name) for name in names],
            designs,
            device,
        )
    grid = _grid(
        prog.xyz_min, prog.xyz_max, resolution, spacing, field.slot_body.shape[0]
    )
    verts, faces, _ = mesh_slots(field, grid, surface)
    out = {}
    pairs = design_major_pairs(
        designs
    )  # the slot order of both fields, known on the host
    for k, name in enumerate(names):
        slots = [s for s, (body, _) in enumerate(pairs) if body == k]  # in design order
        out[name] = MeshResult(
            [verts[s] for s in slots],
            [faces[s] for s in slots],
            designs[k],
            "octree",
            grid.lo,
            grid.hi,
            grid.resolution,
        )
    return out
