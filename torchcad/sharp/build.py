"""Build: the conforming mesh of one extraction, with the thin-wedge strips cut out and zipped closed.

Every DMC triangle is split at its flip edges' edge points (two faces: 3 children, a corner: 6). Where DMC stops
short of a sharp edge that is thinner than a cell (its edge points moved far), a strip of triangles along the edge
is cut out (the hole) and filled with rows that run from the strip's boundary (the fronts) to new samples on the
curve. The phases, in the order the data needs them:

    wedge   a far flip (edge point moved > FAR cells) counts where its faces form a wedge, n_f . n_g < WEDGE
            (the normals of the extraction's check step), phantoms excepted (a face thinner than a cell)
    freeze  phantom edge points and points more than OFF_BODY cells off the body go back to their DMC edge, onto
            the body, as corner nodes that no later stage moves
    strip   the hole: triangles with a far flip; vertices within D of the curve (one solve per candidate onto
            its pair); corner caps per junction of coincident corners (an alias picks one node per junction);
            islands
    loops   the hole's boundary edges as loops (list ranking), cut at nodes of degree != 2
    fronts  runs of DMC vertices of one face along the loops; a run's partner face is its most common strip
            partner (ties: the smallest face id); a run without one is a cap run (a third face)
    feet    every front node's foot on its pair's curve (the strip solve's point, then the check step); a foot
            past the curve's end goes to the nearest hole corner
    chains  a pair's curve samples (feet and curve nodes, one per MERGE grid key), each linked to the nearest
            sample ahead along the tangent; walks longest first, a walk near an earlier chain is a branch;
            arc length s; chains clipped at bound nodes
    s       per front: ring unwrap, reversal, monotone s, span clip, feet re-interpolated, tails
    rows    K - 1 rows per front between its nodes and their feet, on the face (Newton)
    tips    row tips at an end on a third face's curve and radial chains from a cap end to its corner, solved
            onto their curves in one batch
    zips    rows zipped row to row, the last row to the curve samples, fans and tip triangles: a stable merge
            of the two sides' s
    caps    a third face's patch at a junction between two tip chains and its run, interior rows on the face,
            dropped where the face does not own them
    orient  one area-weighted vote per front and per cap
    check   a slot whose surface area the strips changed beyond AREA_LOST / AREA_GAINED warns (ThinFaceWarning)

Field calls (res 64): strip 6, feet 1 (+ 1 tie, + 6 where no strip foot fits), tangents 1, rows 3, tips 6,
caps 3 + 1 (+ 1 tie), orient 1. Python loops run over fixed counts (Newton steps, doubling rounds, at most
MAX_STARTS greedy rounds), distance chunks and a few small host-side index builds (corner aliases).

Several slots (body x design) build as one disjoint mesh: global faces and node ids keep them apart in every key,
sort and union, and within a slot every id keeps its order, so each slot's mesh is the one it builds alone. Per
slot: the row spacing h, the strip width D, and the distance searches to corners (the meshes overlap in space).
"""

import warnings

import torch
from torch import Tensor

from torchcad.mesh import ThinFaceWarning
from torchcad.program import CADProgram
from torchcad.sharp.curves import feet, find_chains, front_s
from torchcad.sharp.extract import Extraction, project_slots
from torchcad.sharp.field import SharpField
from torchcad.sharp.hole import (
    Runs,
    Strip,
    far_wedges,
    find_strip,
    frozen_points,
    group_fronts,
    hole_runs,
)
from torchcad.sharp.mesh import CORNER, Mesh
from torchcad.sharp.ops import TINY, degenerate, median
from torchcad.sharp.rows import Ends, make_rows, tips
from torchcad.sharp.template import Nodes, initial_nodes, template_split
from torchcad.sharp.zips import (
    Jobs,
    Patch,
    cap_jobs,
    front_jobs,
    merge_jobs,
    orient,
    zip_jobs,
)

AREA_LOST = 0.9  # a slot whose built area is below this x its DMC area warns
AREA_GAINED = 1.5  # or above this (strips restore cut wedge tips: 1.0-1.2 on the gate)


def build(prog: CADProgram, ext: Extraction) -> Mesh:
    """The conforming mesh of one extraction (see the module docstring).

    Args:
        prog: The program the extraction was made from.
        ext: The extraction.

    Returns:
        The mesh.

    Raises:
        ValueError: Params that are not float64, or an extraction without surface.
    """
    check_inputs(prog, ext)
    nodes = initial_nodes(ext)
    n_old = len(nodes.points)
    far = far_wedges(ext)
    freeze(prog, ext, nodes, far)
    strip = find_strip(prog, ext, far)
    kept_tri, kept_face, kept_seg = template_split(ext).outside(strip.hole)
    if not bool(strip.hole.any()):
        return Mesh(
            nodes.points,
            kept_tri,
            kept_face,
            kept_seg,
            nodes.kind,
            nodes.which,
            nodes.slot,
        )
    fronts, caps, corners = hole_runs(ext, strip, kept_tri, n_old)
    spacing = row_spacing(ext)
    segs: list[Tensor] = [kept_seg]
    patches = []
    jobs: list[Jobs] = []
    ends = Ends.empty(kept_tri.device)
    if len(fronts.face):
        front_zips, tips_patch, ends = fill_fronts(
            prog, ext, nodes, strip, fronts, caps, corners, spacing, segs
        )
        jobs.append(front_zips)
        patches.append(tips_patch)
    jobs.append(cap_jobs(prog, ext, nodes, caps, ends, spacing, len(ends.fan)))
    patch = Patch.cat([zip_jobs(merge_jobs(jobs)), *patches])
    patch = patch.take(~degenerate(patch.tri))
    if len(patch.tri):
        grad = SharpField(prog, ext).face_grad(
            nodes.points[patch.tri].mean(1), patch.face, nodes.slot[patch.tri[:, 0]]
        )
        patch.tri = orient(grad, nodes.points, patch.tri, patch.group, patch.parity)
    mesh = Mesh(
        nodes.points,
        torch.cat([kept_tri, patch.tri]),
        torch.cat([kept_face, patch.face]),
        torch.cat(segs),
        nodes.kind,
        nodes.which,
        nodes.slot,
    )
    message = area_report(prog, ext, mesh)
    if message is not None:
        warnings.warn(message, ThinFaceWarning, stacklevel=2)
    return mesh


def check_inputs(prog: CADProgram, ext: Extraction) -> None:
    """Raises a ValueError for a program or extraction the build cannot take.

    Args:
        prog: The program.
        ext: The extraction.
    """
    low = sorted(
        name
        for name, value in prog.params.items()
        if isinstance(value, Tensor) and value.is_floating_point()
        if value.dtype != torch.float64
    )
    if low:
        raise ValueError(
            f"sharp build: params {low} are not float64; the solve tolerances assume float64. Pass the "
            "program as with_float_params(prog, torch.float64) to extract and build (feature_mesh does this)."
        )
    if len(ext.vertices) == 0:
        raise ValueError(
            "sharp build: the extraction has no surface (no DMC vertices). Check that the body lies inside "
            "the bounds and that the resolution resolves it."
        )


def row_spacing(ext: Extraction) -> Tensor:
    """Row spacing h per slot: the median length of the projected DMC edges.

    Args:
        ext: The extraction.

    Returns:
        (S,) lengths.
    """
    tri = ext.triangles
    edges = torch.cat([tri[:, [0, 1]], tri[:, [1, 2]]])
    length = (ext.projected[edges[:, 0]] - ext.projected[edges[:, 1]]).norm(dim=1)
    return median(length, ext.slot[edges[:, 0]], len(ext.slots.pairs))


def freeze(prog: CADProgram, ext: Extraction, nodes: Nodes, far: Tensor) -> None:
    """Frozen edge and corner points (hole.frozen_points) go back to their DMC edge, onto the body, as corners:
    relax and untangle leave them there.

    Args:
        prog: The program.
        ext: The extraction.
        nodes: The node table, changed in place.
        far: Far wedge flips (E,).
    """
    frozen = frozen_points(prog, ext, far).nonzero()[:, 0]
    if len(frozen):
        node = len(ext.vertices) + frozen
        start = torch.cat([ext.edge_points.start, ext.corner_points.start])[frozen]
        nodes.points[node] = project_slots(prog, ext.slots, start, nodes.slot[node])
        nodes.kind[node] = CORNER


def fill_fronts(
    prog: CADProgram,
    ext: Extraction,
    nodes: Nodes,
    strip: Strip,
    fronts: Runs,
    caps: Runs,
    corners: Tensor,
    spacing: Tensor,
    segs: list[Tensor],
) -> tuple[Jobs, Patch, Ends]:
    """Feet, chains, s, rows and tips of the fronts, and their zips.

    Args:
        prog: The program.
        ext: The extraction.
        nodes: The node table; curve, row and tip nodes are added.
        strip: The strip.
        fronts: The fronts.
        caps: The cap runs.
        corners: Hole corner node ids (H,).
        spacing: Row spacing per slot (S,).
        segs: Collects new segments (S, 2).

    Returns:
        The front zips, the tip triangles and the front ends.
    """
    fronts, pairs = group_fronts(fronts, nodes, ext.slots.count)
    foot = feet(prog, ext, nodes, fronts, pairs, strip, corners)
    chains = find_chains(prog, ext, nodes, fronts, pairs, foot, corners, segs)
    info = front_s(fronts, pairs, foot, chains, nodes)
    n_pairs = len(pairs.faces)
    n_rows, table = make_rows(
        prog, ext, nodes, info, spacing[ext.slots.slot[pairs.faces[:, 0]]], n_pairs
    )
    ends = tips(
        prog,
        ext,
        nodes,
        info,
        n_rows,
        table,
        chains,
        caps,
        corners,
        spacing,
        pairs,
        segs,
    )
    zips, tip_triangles = front_jobs(info, n_rows, table, chains, ends, ext.cell)
    return zips, tip_triangles, ends


def slot_area(points: Tensor, tri: Tensor, slot: Tensor, n_slots: int) -> Tensor:
    """Triangle area per slot (n_slots,), slot per triangle given."""
    corner_a, corner_b, corner_c = points[tri].unbind(1)
    area = torch.linalg.cross(corner_b - corner_a, corner_c - corner_a).norm(dim=1) / 2
    return area.new_zeros(n_slots).index_add_(0, slot, area)


def area_report(prog: CADProgram, ext: Extraction, mesh: Mesh) -> str | None:
    """The warning text where the strips changed a slot's surface area against the DMC mesh's to below
    AREA_LOST or above AREA_GAINED, None elsewhere. Strips that rebuild a thin wedge only move its tip; on a part
    thinner than a cell they swallow or explode the surface.

    Args:
        prog: The program (its bounds give the resolution to suggest).
        ext: The extraction.
        mesh: The built mesh.

    Returns:
        The message or None.
    """
    n_slots = len(ext.slots.pairs)
    before = slot_area(
        ext.vertices, ext.triangles, ext.slot[ext.triangles[:, 0]], n_slots
    )
    after = slot_area(mesh.points, mesh.tri, mesh.node_slot[mesh.tri[:, 0]], n_slots)
    ratio = (after / before.clamp_min(TINY)).tolist()
    bad = [
        (slot, ratio_of)
        for slot, ratio_of in enumerate(ratio)
        if not AREA_LOST <= ratio_of <= AREA_GAINED
    ]
    if not bad:
        return None
    slot, ratio_of = bad[0]
    extent = max(hi - lo for lo, hi in zip(prog.xyz_min, prog.xyz_max))
    res = 2 * round(extent / ext.cell)
    where = f" (slot {slot})" if n_slots > 1 else ""
    return (
        f"sharp mesher{where}: the sharp-edge strips changed the surface area to {ratio_of:.0%} of the DMC mesh's: a "
        f"part thinner than the grid cell ({ext.cell:.3g}) was replaced, so the mesh is wrong there. Mesh at "
        f"resolution >= {res} (cell <= {ext.cell / 2:.3g}), or make the part thicker."
    )
