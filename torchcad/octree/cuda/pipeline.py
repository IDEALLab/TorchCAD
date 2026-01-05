"""CUDA octree mesher: the stages of octree/reference.py as kernels, with no host sync until the end.

Every buffer has a fixed capacity and every count stays on the device. After the last stage one
read brings back the counts, the overflow flag and the clipped faces.

Capacities: the first call for a (program, resolution, slots, surface) is a sizing run: it reads
each stage's count when it is known (one sync per stage) and allocates that count times GROWTH.
Later calls reuse those capacities with no sync until the end. If a stage then does not fit (the
designs changed a lot), it sets need[stage] and an overflow flag; the capacities grow to the
measured needs and the call is repeated. Memory use is the measured sizes, never a guess.
Scans and sorts are torch ops (cub); all shapes are fixed by the capacities.

Field: a compiled field (IndexedField) is called inside the field kernels (field_kernels.cuh, _FusedField). Any other
slot field (an eager torch field) runs the same pipeline with the buffer kernels (buffer_kernels.cuh, _BufferField): a
stage that needs field values writes its query points to a buffer, torch evaluates the field there (in chunks), and
the next kernel reads the values. The count of each such stage is read before the torch call (one sync each), and
the capacities are measured every call (a sizing run), so an eager field never overflows.
"""

import ctypes
import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from torchcad.compiler.backends.cuda.runtime import CudaKernel, LaunchArg, launch_args
from torchcad.compiler.cache_limits import LRUCache
from torchcad.compiler.indexed import IndexedField
from torchcad.octree import reference
from torchcad.octree.cuda import source
from torchcad.octree.fields import SlotField
from torchcad.octree.layout import KEY_NONE, Grid, per_slot
from torchcad.octree.qef import QEF_CUT
from torchcad.octree.reference import (
    DC_STEPS,
    GUARD_ROUNDS,
    START_RESOLUTION,
    Extraction,
    Hermite,
    bound_margin,
)

GROWTH = 1.25  # capacity = measured size * GROWTH
CORNER_DEDUPE = "hash"  # "hash" (peak memory ~ corners) or "sort" (peak memory ~ 8 * cells int64 pairs + sort)
HASH_SIZING_FACTOR = (
    4  # sizing run: hash table >= 4 * cells (corners per cell is ~1.3-2 on surfaces)
)
# need / capacity index of each stage: 1 .. L-1 cells of level 1 .. L-1, then these (L = number of levels)
CELLS, CORNERS, EDGES, VERTICES, FACES = range(5)


def _level_resolutions(resolution: int) -> list[int]:
    """Resolutions of the levels, coarse to fine (the last one is the target)."""
    r = min(resolution, START_RESOLUTION)
    out = [r]
    while r < resolution:
        r *= 2
        out.append(r)
    return out


class _Sizes:
    """Capacity of each stage: from remembered capacities, or (sizing run) from the device count."""

    def __init__(self, caps: dict[int, int] | None) -> None:
        self.caps = caps
        self.measured: dict[int, int] = {}
        self.hash_factor = (
            HASH_SIZING_FACTOR  # sizing run: hash table size >= hash_factor * cells
        )

    def __call__(self, stage: int, wanted: Tensor) -> int:
        """Capacity for this stage; wanted is the count on the device (read only in a sizing run)."""
        if self.caps is not None:
            return self.caps[stage]
        self.measured[stage] = max(math.ceil(int(wanted.item()) * GROWTH), 1)
        return self.measured[stage]


_remembered: dict[tuple, dict[int, int]] = LRUCache()
last_stats: dict[
    str, object
] = {}  # host counts of the last call (benchmarks; no device tensors: they would stay alive)


@dataclass
class _Run:
    """Device results of one run (sizes are capacities until the final read)."""

    counts: Tensor  # [5] int32: finest cells, corners, edges, vertices, faces
    tested: Tensor  # [L] int32: cells tested per level
    need: Tensor
    overflow: Tensor
    missing: Tensor  # [S] int32 bipolar edges next to a pruned cell (holes)
    clip: Tensor
    vertices: Tensor
    faces: Tensor
    vertex_edges: Tensor
    vertex_slot: Tensor
    herm: dict[str, Tensor] = field(default_factory=dict)
    # cells, centre values, corner minima, cases (capacity buffers; for thin_cells)
    thin: tuple[Tensor, Tensor, Tensor, Tensor] | None = None


def extract(
    fld: SlotField,
    grid: Grid,
    surface: str = "dmc",
    lipschitz: float | tuple[float, ...] | None = None,
    region: Tensor | None = None,
) -> Extraction:
    """All stages on the GPU; same result as reference.extract with the same field.

    Args:
        fld: Indexed field of the program (CUDA; field called in the kernels), or any slot field on CUDA (field
            evaluated by torch between the kernels; every slot needs L > 0).
        grid: Box, resolution and slots.
        surface: "dmc" or "dc".
        lipschitz: Per slot (or one for all): L > 0 is a Lipschitz constant (centre test); L <= 0 or None
            prunes with the compiled enclosure of the slot's body (sound, compiler/bounds; compiled fields only).
        region: [S, R^3] L per region of an R^3 grid (heuristic), or None: slots with L > 0 use it in
            place of their L for the cells of levels >= R.

    Returns:
        Extraction (vertices, faces and Hermite data are views of the capacity buffers).
    """
    if surface not in ("dmc", "dc"):
        raise ValueError(f"surface must be 'dmc' or 'dc', got {surface!r}")
    steps = DC_STEPS if surface == "dc" else 0  # Illinois steps per edge
    lipschitz = per_slot(0.0 if lipschitz is None else lipschitz, grid.n_slots)
    ev: _FusedField | _BufferField
    key: tuple | None = None
    if isinstance(fld, IndexedField):
        source.start_compiles(fld.program, torch.float32)
        ev = _FusedField(fld, torch.float32)
        key = (fld.program, grid, surface, lipschitz, steps)
    else:
        if min(lipschitz) <= 0:
            raise ValueError(
                "an eager field has no enclosure: pass lipschitz > 0 for every slot"
            )
        ev = _BufferField(fld, torch.float32)
    n_levels = len(_level_resolutions(grid.resolution))
    caps = (
        _remembered.get(key) if key is not None else None
    )  # eager: counts are read anyway, size every call
    hash_factor = HASH_SIZING_FACTOR
    while True:
        sizes = _Sizes(caps)
        sizes.hash_factor = hash_factor
        run = _run(ev, grid, sizes, surface == "dc", lipschitz, steps, QEF_CUT, region)
        host = torch.cat(
            [
                run.overflow,
                run.counts,
                run.tested,
                run.need,
                run.missing,
                run.clip.reshape(-1),
            ]
        ).tolist()
        overflow, counts = host[0], host[1:6]  # (one sync)
        tested, need = host[6 : 6 + n_levels], host[6 + n_levels : 6 + 2 * n_levels + 5]
        rest = 6 + 2 * n_levels + 5
        missing, clip = host[rest : rest + grid.n_slots], host[rest + grid.n_slots :]
        if not overflow:
            break
        if (
            caps is None
        ):  # a sizing run overflows only when its hash table is full: larger table
            hash_factor *= 4
            continue
        caps = {j: max(c, math.ceil(need[j] * GROWTH)) for j, c in caps.items()}
    caps = caps if caps is not None else sizes.measured
    if (
        key is not None
    ):  # shrink capacities far above the measured need (designs got smaller): less memory, shorter sorts
        _remembered[key] = {
            j: c if need[j] * GROWTH * 2 > c else math.ceil(need[j] * GROWTH) + 1
            for j, c in caps.items()
        }
    n_cells, n_corners, n_edges, n_vertices, n_faces = counts
    last_stats.update(
        tested=tested,
        missing=missing,
        cells=n_cells,
        corners=n_corners,
        edges=n_edges,
        vertices=n_vertices,
        faces=n_faces,
        steps=steps,
        value_evals=sum(tested) + n_corners + steps * n_edges,
        value_grad_evals=n_edges,
    )
    herm = Hermite(
        run.herm["slot"][:n_edges].long(),
        run.herm["crossing"][:n_edges],
        run.herm["query"][:n_edges],
        run.herm["normal"][:n_edges],
        run.herm["grad_norm"][:n_edges],
    )
    bounds = torch.arange(
        grid.n_slots + 1, device=run.vertices.device, dtype=torch.int32
    )
    vertex_offsets = torch.searchsorted(run.vertex_slot, bounds)
    face_slot = torch.where(
        torch.arange(run.faces.shape[0], device=bounds.device) < n_faces,
        run.vertex_slot[run.faces[:, 0].clamp(min=0)],
        grid.n_slots,
    )
    face_offsets = torch.searchsorted(face_slot.int(), bounds)
    return Extraction(
        run.vertices[:n_vertices],
        run.faces[:n_faces].long(),
        vertex_offsets,
        face_offsets,
        run.vertex_edges[:n_vertices].long(),
        herm,
        torch.tensor(clip, dtype=torch.bool).reshape(grid.n_slots, 6),
        torch.tensor(missing),
        _thin(run.thin, n_cells, grid),
    )


def _run(
    ev: "_FusedField | _BufferField",
    grid: Grid,
    sizes: _Sizes,
    dc: bool,
    lipschitz: tuple[float, ...],
    steps: int,
    qef_cut: float,
    region: Tensor | None,
) -> _Run:
    """One pass of all stages (no host sync, except the count reads of a sizing run and of an eager field)."""
    device, dtype, k = ev.device, ev.dtype, ev.kernels
    geo = torch.cat([grid.origin(device), grid.cell_size(grid.resolution, device)]).to(
        dtype
    )
    lip = torch.tensor(
        lipschitz, dtype=dtype, device=device
    )  # per slot; <= 0: the compiled enclosure
    region_res = 0 if region is None else round(region.shape[1] ** (1 / 3))
    region = lip if region is None else region.to(dtype).contiguous()
    rs = _level_resolutions(grid.resolution)
    n_levels = len(rs)
    need = torch.zeros(n_levels + 5, dtype=torch.int32, device=device)
    overflow = torch.zeros(1, dtype=torch.int32, device=device)
    i32: dict[str, Any] = {"dtype": torch.int32, "device": device}

    def scan(flags: Tensor) -> Tensor:
        return torch.cumsum(flags, 0, dtype=torch.int32)

    # stage 1: refine
    keys = torch.empty(grid.n_slots * rs[0] ** 3, dtype=torch.long, device=device)
    count = torch.zeros(1, **i32)
    launch_args(k["oct_init"], keys.shape[0], [keys, count, rs[0], grid.n_slots])
    tested = []
    for level, r in enumerate(rs):
        cap = keys.shape[0]
        tested.append(count)
        last = level == n_levels - 1
        centre = torch.zeros(cap, dtype=dtype, device=device) if last else None
        flags = ev.keep(keys, count, geo, grid, r, lip, region, region_res, centre)
        positions = scan(flags)
        stage = n_levels + CELLS if last else level + 1
        out_cap = sizes(stage, positions[-1:] if last else 8 * positions[-1:])
        out = (
            torch.full((out_cap,), KEY_NONE, dtype=torch.long, device=device)
            if last
            else torch.empty(out_cap, dtype=torch.long, device=device)
        )  # the last level is sorted: unused = KEY_NONE
        count = torch.zeros(1, **i32)
        launch_args(
            k["oct_compact" if last else "oct_children"],
            cap,
            [keys, flags, positions, cap, out, out_cap, count, need, stage, overflow],
        )
        keys = out
    assert centre is not None  # the last level's
    # the centre values in the order of the compacted keys (as oct_compact), then of the sorted cells
    at = torch.where(flags != 0, positions - 1, keys.shape[0]).long()
    centre = keys.new_zeros(keys.shape[0] + 1, dtype=dtype).scatter_(
        0, at.clamp(max=keys.shape[0]), centre
    )[:-1]
    del flags, positions  # buffers no longer used are freed at once (peak memory)
    cells, order = torch.sort(keys)  # KEY_NONE (unused) sorts last
    centre = centre[order]
    del keys, order
    n_cells, cap = count, cells.shape[0]

    # stage 2: corners
    n_corner_cap, corners, corner_of, n_corners = (
        _corners_hash if CORNER_DEDUPE == "hash" else _corners_sort
    )(k, cells, n_cells, cap, sizes, n_levels, need, overflow)
    values = ev.corner_values(corners, n_corners, geo)
    clip = torch.zeros(grid.n_slots, 6, **i32)
    launch_args(
        k["oct_clipped"],
        n_corner_cap,
        [corners, n_corners, values, grid.resolution, clip],
    )

    # stage 3: cases
    case_raw, cases = torch.empty(cap, **i32), torch.empty(cap, **i32)
    launch_args(k["oct_cases"], cap, [corner_of, n_cells, cap, values, case_raw])
    launch_args(
        k["oct_resolve"], cap, [cells, n_cells, cap, case_raw, grid.resolution, cases]
    )

    # stage 4: edges
    edge_flag = torch.zeros(3 * n_corner_cap, **i32)
    edge_upper = torch.zeros(3 * n_corner_cap, **i32)
    launch_args(
        k["oct_edge_mark"],
        cap,
        [corner_of, n_cells, cap, values, edge_flag, edge_upper],
    )
    edge_scan = scan(edge_flag)
    ecap = sizes(n_levels + EDGES, edge_scan[-1:])
    edge_id, upper = torch.zeros(ecap, **i32), torch.zeros(ecap, **i32)
    n_edges = torch.zeros(1, **i32)
    launch_args(
        k["oct_edge_list"],
        3 * n_corner_cap,
        [
            edge_flag,
            edge_scan,
            edge_upper,
            3 * n_corner_cap,
            edge_id,
            upper,
            ecap,
            n_edges,
            need,
            n_levels + EDGES,
            overflow,
        ],
    )
    del edge_flag, edge_upper

    # stage 5: Hermite data
    herm = {
        "crossing": torch.zeros(ecap, 3, dtype=dtype, device=device),
        "query": torch.zeros(ecap, 3, dtype=dtype, device=device),
        "normal": torch.zeros(ecap, 3, dtype=dtype, device=device),
        "grad_norm": torch.ones(ecap, dtype=dtype, device=device),
        "slot": torch.zeros(ecap, **i32),
    }
    ev.hermite(edge_id, upper, n_edges, corners, values, geo, steps, herm)

    # stage 6: vertices
    per_cell = torch.empty(cap, **i32)
    launch_args(k["oct_vertex_count"], cap, [cases, n_cells, cap, per_cell])
    vscan = scan(per_cell)
    del per_cell
    vcap = sizes(n_levels + VERTICES, vscan[-1:])
    vertices = torch.zeros(vcap, 3, dtype=dtype, device=device)
    mass = torch.zeros(vcap, 3, dtype=dtype, device=device)
    vertex_edges = torch.full((vcap, 12), -1, **i32)
    vertex_slot = torch.zeros(vcap, **i32)
    n_vertices = torch.zeros(1, **i32)
    launch_args(
        k["oct_place"],
        cap,
        [
            cells,
            cases,
            n_cells,
            cap,
            corner_of,
            vscan,
            edge_scan,
            herm["crossing"],
            herm["normal"],
            ecap,
            geo,
            int(dc),
            ctypes.c_double(qef_cut),
            vertices,
            mass,
            vertex_edges,
            vertex_slot,
            vcap,
            n_vertices,
            need,
            n_levels + VERTICES,
            overflow,
        ],
    )

    # stage 7: quads
    quad_v = torch.zeros(ecap, 4, **i32)
    face_flag = torch.zeros(2 * ecap, **i32)
    quad_nb = (
        torch.empty(ecap, 4, **i32) if dc and reference.CROSS_QUAD_GUARD else None
    )  # cross-quad guard
    nb_arg = quad_nb if quad_nb is not None else ctypes.c_void_p(0)
    missing = torch.zeros(
        grid.n_slots, **i32
    )  # hole check: bipolar edges next to a pruned cell, per slot
    launch_args(
        k["oct_quads"],
        ecap,
        [
            edge_id,
            n_edges,
            ecap,
            corners,
            values,
            cells,
            n_cells,
            cases,
            vscan,
            vcap,
            grid.resolution,
            quad_v,
            face_flag,
            corner_of,
            edge_scan,
            nb_arg,
            missing,
        ],
    )
    # thin_cells input (cut to the cell count after the sync): smallest corner value per cell (corner_of is
    # [8 * cap], cell-major, zero past the count)
    corner_min = values[corner_of.view(cap, 8).long()].amin(1)
    del corner_of, case_raw, vscan, upper, edge_id, edge_scan, corners, values
    null = ctypes.c_void_p(0)
    diag = (
        torch.full((ecap,), -1, **i32)
        if quad_nb is not None and reference.CUT_REPAIR
        else None
    )
    if dc:  # fold guard (reference.py guard); then, optionally, the cross-quad guard
        reset = torch.zeros(vcap, **i32)
        phases = [(null, null)] + (
            [(quad_nb, diag if diag is not None else null)]
            if quad_nb is not None
            else []
        )
        changed = torch.zeros(
            len(phases) * GUARD_ROUNDS + 1, **i32
        )  # changed[r]: round r - 1 changed something
        request = torch.zeros(ecap, **i32) if diag is not None else null
        rots = torch.zeros(ecap, **i32) if quad_nb is not None else null
        r = 0
        for nb_arg, diag_arg in phases:
            cross = nb_arg is not null
            for _ in range(GUARD_ROUNDS):
                first = r % GUARD_ROUNDS == 0  # the first round of a phase always runs
                if cross:
                    launch_args(
                        k["oct_guard_rot"],
                        ecap,
                        [
                            quad_v,
                            face_flag,
                            n_edges,
                            ecap,
                            vertices,
                            diag_arg,
                            rots,
                            changed,
                            -1 if first else r,
                        ],
                    )
                launch_args(
                    k["oct_guard_mark"],
                    ecap,
                    [
                        quad_v,
                        face_flag,
                        n_edges,
                        ecap,
                        vertices,
                        mass,
                        reset,
                        nb_arg,
                        diag_arg,
                        rots if cross else null,
                        request,
                        changed,
                        -1 if first else r,
                    ],
                )
                launch_args(
                    k["oct_guard_apply"],
                    vcap,
                    [reset, mass, vertices, vcap, changed, r],
                )
                if diag is not None and cross:
                    launch_args(
                        k["oct_guard_cut"], ecap, [request, diag, ecap, changed, r]
                    )
                r += 1
        del reset, request, rots
    del mass, quad_nb
    faces = torch.zeros(2 * ecap, 3, **i32)
    launch_args(
        k["oct_split"],
        ecap,
        [
            quad_v,
            face_flag,
            n_edges,
            ecap,
            vertices,
            faces,
            diag if diag is not None else null,
        ],
    )
    del quad_v, diag

    # stage 8: pack
    used = torch.zeros(vcap, **i32)
    launch_args(k["oct_mark_used"], 2 * ecap, [faces, face_flag, 2 * ecap, used])
    renumber = scan(used)
    face_scan = scan(face_flag)
    fcap = sizes(n_levels + FACES, face_scan[-1:])
    packed_faces = torch.full((fcap, 3), -1, **i32)
    n_faces = torch.zeros(1, **i32)
    launch_args(
        k["oct_pack_faces"],
        2 * ecap,
        [
            faces,
            face_flag,
            face_scan,
            2 * ecap,
            renumber,
            packed_faces,
            fcap,
            n_faces,
            need,
            n_levels + FACES,
            overflow,
        ],
    )
    del faces, face_flag, face_scan
    packed_vertices = torch.zeros_like(vertices)
    packed_edges = torch.full_like(vertex_edges, -1)
    packed_slot = torch.full_like(vertex_slot, grid.n_slots)
    n_used = torch.zeros(1, **i32)
    launch_args(
        k["oct_pack_vertices"],
        vcap,
        [
            vertices,
            vertex_edges,
            vertex_slot,
            used,
            renumber,
            vcap,
            packed_vertices,
            packed_edges,
            packed_slot,
            n_used,
            grid.n_slots,
        ],
    )
    counts = torch.cat([n_cells, n_corners, n_edges, n_used, n_faces])
    return _Run(
        counts,
        torch.cat(tested),
        need,
        overflow,
        missing,
        clip,
        packed_vertices,
        packed_faces,
        packed_edges,
        packed_slot,
        herm,
        (cells, centre, corner_min, cases),
    )


def _thin(
    thin: tuple[Tensor, Tensor, Tensor, Tensor] | None, n_cells: int, grid: Grid
) -> Tensor | None:
    """reference.thin_cells on the first n_cells of the run's capacity buffers (cells, centre values, corner
    minima, cases)."""
    if thin is None:
        return None
    cells, centre, corner_min, cases = (t[:n_cells] for t in thin)
    return reference.thin_cells(cells, centre, corner_min, cases, grid)


class _FusedField:
    """Compiled field: the field kernels (field_kernels.cuh) call it as device functions (no extra buffers)."""

    def __init__(self, fld: IndexedField, dtype: torch.dtype) -> None:
        self.device, self.dtype = fld.device, dtype
        self.kernels = source.kernels(
            fld.program, dtype
        )  # one module: mesher kernels linked with the program's field
        ext = fld.ext.to(dtype).contiguous()
        tables = [t.int().contiguous() for t in (fld.slot_body, fld.slot_design)]
        self.args: list[LaunchArg] = [*tables, ext, ext.shape[1]]

    def keep(
        self,
        keys: Tensor,
        count: Tensor,
        geo: Tensor,
        grid: Grid,
        r: int,
        lip: Tensor,
        region: Tensor,
        region_res: int,
        centre: Tensor | None = None,
    ) -> Tensor:
        """[cap] keep flag of each cell of level resolution r; centre: also the centre values (thin_cells)."""
        cap = keys.shape[0]
        flags = torch.empty(cap, dtype=torch.int32, device=self.device)
        launch_args(
            self.kernels["oct_keep"],
            cap,
            [
                keys,
                count,
                cap,
                geo,
                grid.resolution,
                r,
                lip,
                ctypes.c_float(bound_margin(grid)),
                region,
                region_res,
                *self.args,
                flags,
                ctypes.c_void_p(0) if centre is None else centre,
            ],
        )
        return flags

    def corner_values(self, corners: Tensor, n_corners: Tensor, geo: Tensor) -> Tensor:
        """[ucap] field at each unique corner (1 past the count)."""
        cap = corners.shape[0]
        values = torch.empty(cap, dtype=self.dtype, device=self.device)
        launch_args(
            self.kernels["oct_corner_values"],
            cap,
            [corners, n_corners, cap, geo, *self.args, values],
        )
        return values

    def hermite(
        self,
        edge_id: Tensor,
        upper: Tensor,
        n_edges: Tensor,
        corners: Tensor,
        values: Tensor,
        geo: Tensor,
        steps: int,
        herm: dict[str, Tensor],
    ) -> None:
        """Fill herm (crossing, query, normal, grad_norm, slot) of each bipolar edge."""
        ecap = edge_id.shape[0]
        launch_args(
            self.kernels["oct_hermite"],
            ecap,
            [
                edge_id,
                upper,
                n_edges,
                ecap,
                corners,
                values,
                geo,
                steps,
                *self.args,
                herm["crossing"],
                herm["query"],
                herm["normal"],
                herm["grad_norm"],
                herm["slot"],
            ],
        )


_warned_fp32 = False


def warn_fp32() -> None:
    """Warn once per process that the CUDA pipeline meshes a float64 field in float32."""
    global _warned_fp32
    if not _warned_fp32:
        _warned_fp32 = True
        warnings.warn(
            "octree mesher: the CUDA pipeline runs in float32, so this float64 field is meshed with "
            "float32 values and vertices",
            stacklevel=3,
        )


class _BufferField:
    """Eager field: kernels write query points, torch evaluates the field (field.value / value_grad, chunked by the
    field), the next kernel reads the values (buffer_kernels.cuh). One count read per field stage."""

    def __init__(self, fld: SlotField, dtype: torch.dtype) -> None:
        self.field = fld
        self.device, self.dtype = fld.slot_body.device, dtype
        self.kernels = source.buffer_kernels(dtype)

    def _value(self, points: Tensor, slot: Tensor, n: int) -> Tensor:
        """[cap] field at the first n points (0 past n)."""
        out = torch.zeros(points.shape[0], dtype=self.dtype, device=self.device)
        if n:
            values = self.field.value(points[:n], slot[:n].long())
            if values.dtype == torch.float64:
                warn_fp32()
            out[:n] = values.to(self.dtype)
        return out

    def keep(
        self,
        keys: Tensor,
        count: Tensor,
        geo: Tensor,
        grid: Grid,
        r: int,
        lip: Tensor,
        region: Tensor,
        region_res: int,
        centre: Tensor | None = None,
    ) -> Tensor:
        """[cap] keep flag of each cell of level resolution r; centre: also the centre values (thin_cells)."""
        cap = keys.shape[0]
        points = torch.empty(cap, 3, dtype=self.dtype, device=self.device)
        slot = torch.empty(cap, dtype=torch.int32, device=self.device)
        launch_args(
            self.kernels["oct_keep_points"],
            cap,
            [keys, count, cap, geo, grid.resolution, r, points, slot],
        )
        f = self._value(points, slot, min(int(count.item()), cap))
        if centre is not None:
            centre.copy_(f)
        flags = torch.empty(cap, dtype=torch.int32, device=self.device)
        launch_args(
            self.kernels["oct_keep_values"],
            cap,
            [
                keys,
                count,
                cap,
                geo,
                grid.resolution,
                r,
                lip,
                region,
                region_res,
                f,
                flags,
            ],
        )
        return flags

    def corner_values(self, corners: Tensor, n_corners: Tensor, geo: Tensor) -> Tensor:
        """[ucap] field at each unique corner (1 past the count)."""
        cap = corners.shape[0]
        points = torch.empty(cap, 3, dtype=self.dtype, device=self.device)
        slot = torch.empty(cap, dtype=torch.int32, device=self.device)
        launch_args(
            self.kernels["oct_corner_points"],
            cap,
            [corners, n_corners, cap, geo, points, slot],
        )
        n = min(int(n_corners.item()), cap)
        values = self._value(points, slot, n)
        values[n:] = 1
        return values

    def hermite(
        self,
        edge_id: Tensor,
        upper: Tensor,
        n_edges: Tensor,
        corners: Tensor,
        values: Tensor,
        geo: Tensor,
        steps: int,
        herm: dict[str, Tensor],
    ) -> None:
        """Fill herm (crossing, query, normal, grad_norm, slot) of each bipolar edge: `steps` rounds of Illinois
        trial points, then one value + gradient call at the query points."""
        ecap = edge_id.shape[0]
        n = min(int(n_edges.item()), ecap)
        common: list[LaunchArg] = [edge_id, upper, n_edges, ecap, corners, values, geo]
        state = torch.zeros(ecap, 8, dtype=self.dtype, device=self.device)
        points = torch.zeros(ecap, 3, dtype=self.dtype, device=self.device)
        if steps:
            launch_args(
                self.kernels["oct_hermite_start"],
                ecap,
                [*common, state, points, herm["slot"]],
            )
            for _ in range(steps):
                ft = self._value(points, herm["slot"], n)
                launch_args(
                    self.kernels["oct_hermite_step"], ecap, [*common, state, ft, points]
                )
        launch_args(
            self.kernels["oct_hermite_query"],
            ecap,
            [*common, steps, state, herm["crossing"], herm["query"], herm["slot"]],
        )
        grad = torch.zeros(ecap, 3, dtype=self.dtype, device=self.device)
        if n:
            grad[:n] = self.field.value_grad(
                herm["query"][:n], herm["slot"][:n].long()
            )[1].to(self.dtype)
        launch_args(
            self.kernels["oct_hermite_normal"],
            ecap,
            [*common, grad, herm["normal"], herm["grad_norm"], herm["slot"]],
        )


def _corners_sort(
    k: Mapping[str, CudaKernel],
    cells: Tensor,
    n_cells: Tensor,
    cap: int,
    sizes: _Sizes,
    n_levels: int,
    need: Tensor,
    overflow: Tensor,
) -> tuple[int, Tensor, Tensor, Tensor]:
    """Unique corners by a sort of all 8 * cap corner keys (peak: the sort of 8 * cap int64 pairs).

    Returns:
        (corner capacity, sorted unique corner keys (KEY_NONE past the count), corner_of [8 * cap], count [1]).
    """
    i32: dict[str, Any] = {"dtype": torch.int32, "device": cells.device}
    corner_keys = torch.empty(8 * cap, dtype=torch.long, device=cells.device)
    launch_args(k["oct_corner_keys"], 8 * cap, [cells, n_cells, cap, corner_keys])
    sorted_keys, order = torch.sort(corner_keys)
    del corner_keys
    starts = torch.empty(8 * cap, **i32)
    launch_args(k["oct_run_starts"], 8 * cap, [sorted_keys, 8 * cap, starts])
    starts_scan = torch.cumsum(starts, 0, dtype=torch.int32)
    n_corner_cap = sizes(n_levels + CORNERS, starts_scan[-1:])
    corners = torch.full(
        (n_corner_cap,), KEY_NONE, dtype=torch.long, device=cells.device
    )
    corner_of = torch.zeros(8 * cap, **i32)
    n_corners = torch.zeros(1, **i32)
    launch_args(
        k["oct_unique"],
        8 * cap,
        [
            sorted_keys,
            order,
            starts,
            starts_scan,
            8 * cap,
            corners,
            n_corner_cap,
            corner_of,
            n_corners,
            need,
            n_levels + CORNERS,
            overflow,
        ],
    )
    return n_corner_cap, corners, corner_of, n_corners


def _corners_hash(
    k: Mapping[str, CudaKernel],
    cells: Tensor,
    n_cells: Tensor,
    cap: int,
    sizes: _Sizes,
    n_levels: int,
    need: Tensor,
    overflow: Tensor,
) -> tuple[int, Tensor, Tensor, Tensor]:
    """Unique corners by a hash table (same result as _corners_sort): insert all corners, compact the table,
    sort only the unique keys, store each key's rank in the table, look up corner_of.

    Table size: a power of 2 >= 2 * the corner capacity (sizing run: >= sizes.hash_factor * cells). A full
    table sets the overflow flag (the run is redone with a larger capacity).

    Returns:
        (corner capacity, sorted unique corner keys (KEY_NONE past the count), corner_of [8 * cap], count [1]).
    """
    device = cells.device
    i32: dict[str, Any] = {"dtype": torch.int32, "device": device}
    want = (
        2 * sizes.caps[n_levels + CORNERS]
        if sizes.caps is not None
        else sizes.hash_factor * int(n_cells.item())
    )
    size = 1 << max(want - 1, 1).bit_length()
    table = torch.full((size,), KEY_NONE, dtype=torch.long, device=device)
    launch_args(
        k["oct_hash_insert"], 8 * cap, [cells, n_cells, cap, table, size, overflow]
    )
    used = torch.empty(size, **i32)
    launch_args(k["oct_hash_used"], size, [table, size, used])
    used_scan = torch.cumsum(used, 0, dtype=torch.int32)
    del used
    n_corner_cap = sizes(n_levels + CORNERS, used_scan[-1:])
    keys = torch.full((n_corner_cap,), KEY_NONE, dtype=torch.long, device=device)
    slots = torch.zeros(n_corner_cap, **i32)
    n_corners = torch.zeros(1, **i32)
    launch_args(
        k["oct_hash_compact"],
        size,
        [
            table,
            used_scan,
            size,
            keys,
            slots,
            n_corner_cap,
            n_corners,
            need,
            n_levels + CORNERS,
            overflow,
        ],
    )
    del used_scan
    corners, order = torch.sort(keys)  # KEY_NONE (unused) sorts last
    del keys
    rank = torch.zeros(size, **i32)
    launch_args(
        k["oct_hash_rank"], n_corner_cap, [order, slots, n_corners, n_corner_cap, rank]
    )
    del order, slots
    corner_of = torch.zeros(8 * cap, **i32)
    launch_args(
        k["oct_hash_corner_of"],
        8 * cap,
        [cells, n_cells, cap, table, size, rank, corner_of],
    )
    return n_corner_cap, corners, corner_of, n_corners
