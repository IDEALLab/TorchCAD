"""Sharp edges of every slot (body x design) from the batched DMC mesh, as one disjoint mesh with global faces
(faces.Slots). All torch, on the program's device.

1. dmc      octree DMC mesh (vertex = mean of the edge crossings), meshed in float32; the cell is the largest axis
            spacing of the octree's power-of-2 grid
2. project  Newton steps move each vertex onto the surface
3. label    the face that owns each vertex (first face with margin < 0, else the smallest margin up to OWNS)
4. flips    a mesh edge whose ends have different faces A, B crosses the edge A|B; a triangle with three
            different faces holds a corner
5. solve    damped Gauss-Newton from the flip edge's midpoint (the triangle's center for a corner), edges and
            corners in one batch, on {f_A = 0, margin rows of A against the others = 0} (see faces.equations)
6. check    flags, nothing deleted: residual, all its faces own the point, rank, how far it moved; smooth (the two
            faces have the same normal there) and the unit outward normals of the first two faces
7. guard    many phantoms (points no face owns, far from their DMC edge: a face thinner than a cell lies
            between their faces) warn with a ThinFaceWarning; build drops them (`phantoms`)

Coplanar seams. Two faces that are one surface (the coplanar bottoms of two boxes in a union) both own where
they overlap (the tie rule of faces.margins); the first in face order gets the label there. Every face keeps its
own label. The label switches where the first face's coverage ends: the boundary of the region where its branch
and the other's are both the surface. There f_A - f_B is zero with its gradient, so the edge's margin row reads
the two branch taps as they are (the seam row, faces.equations), which is zero on the overlap and grows past it.
The seam row is one-sided: Newton finds the boundary from outside the overlap, so the solve of a coincident
flip edge starts at its end outside the first face's region. The seam is smooth (equal normals).

Field calls: the recorded built shape (faces.tap_values, body_field), on the program's device, one call per body
for all its designs (points padded per design). The DMC uses the compiled field on CUDA. Loops have a fixed step
count; host syncs only between steps.
"""

import math
import warnings
from dataclasses import dataclass, fields

import torch
from torch import Tensor

from torchcad.mesh import ThinFaceWarning
from torchcad.octree.api import mesh_program
from torchcad.octree.fields import points_by_design
from torchcad.program import CADProgram
from torchcad.sharp.faces import (
    SAME_NORMAL,
    TIE,
    Faces,
    Slots,
    build_slots,
    check_clashes,
    equations,
    face_rows,
    margins,
    tap_rows,
    tap_values,
    with_float_params,
)
from torchcad.sharp.ops import TINY, newton_step, unit

# Newton steps that move a mesh vertex onto the surface before it is labeled
PROJECT_STEPS = 3
SOLVE_STEPS = 6  # Gauss-Newton steps: regular points converge in 2-4, a tangent seam (double root) in 5-6
# clamp of the margin rows' multiplicity estimate k (see `solve`)
MULTIPLICITY = (1.0, 4.0)
FLAT = 1e-8  # a margin row whose gradient is below this is flat (coplanar faces): the seam row stands in
DAMPING = 1e-12  # added to J J^T: keeps the minimum-norm step finite where the rows are parallel
RESIDUAL = 1e-10  # a solve has converged when every equation is at most this
OWNS = 1e-9  # a face owns a point where its margin is at most this (exact zero on the edge, plus round-off)
RANK = 1e-6  # smallest / largest singular value of the row-normalized Jacobian below this: degenerate
WEDGE = 0.0  # n_a . n_b below this (interior angle < 90 deg): the faces form a wedge
PHANTOM_MOVED = 1.0  # thin-face guard: an edge or corner point no face owns, this many cells from its DMC edge
PHANTOM_MIN = 8  # the guard warns above this many such points
PHANTOM_SHARE = 0.02  # and above this share of all edge and corner points
THIN_TARGET = 2.0  # the suggested resolution makes the thin face this many cells thick
COINCIDE = 1e-6  # |f_B| at A's vertex below this many cells: B passes through the vertex (a coplanar seam)


# ---- 1. DMC -------------------------------------------------------------------------------------------------------


def dmc(
    prog: CADProgram,
    slots: Slots,
    resolution: int | None,
    spacing: float | None = None,
) -> tuple[Tensor, Tensor, Tensor, float]:
    """Octree DMC meshes of every slot in one mesher call, meshed in float32 (the octree's dtype; the solves run
    in float64), as one mesh: slot by slot, vertex ids offset.

    Args:
        prog: The program.
        slots: The slots.
        resolution: Cells per axis, rounded up to a power of 2 by the octree.
        spacing: Cell size instead of resolution.

    Returns:
        Vertices (V, 3) float64, triangles (T, 3), slot per vertex (V,), and the cell: the largest axis spacing of
        the grid (one grid for every slot).
    """
    results = mesh_program(
        with_float_params(prog, torch.float32),
        slots.bodies,
        resolution,
        spacing,
        surface="dmc",
    )
    vertices, triangles, slot, base = [], [], [], 0
    for slot_id, (body, design) in enumerate(slots.pairs):
        result = results[slots.bodies[body]]
        points = result.vertices[design].detach().double()
        vertices.append(points)
        triangles.append(result.faces[design].long() + base)
        slot.append(
            torch.full((len(points),), slot_id, dtype=torch.long, device=points.device)
        )
        base += len(points)
    cell = (
        max(h - lo for lo, h in zip(result.xyz_min, result.xyz_max)) / result.resolution
    )
    return torch.cat(vertices), torch.cat(triangles), torch.cat(slot), cell


# ---- 2. project, 3. label -------------------------------------------------------------------------------------------


def body_field(
    prog: CADProgram, faces: Faces, points: Tensor, design: Tensor
) -> Tensor:
    """The body's field at points (N, 3), each for its own design, one call of the built shape (on points padded
    per design with several designs).

    Args:
        prog: The program.
        faces: The body's face table.
        points: (N, 3).
        design: Design per point (N,).

    Returns:
        (N,) values.
    """
    shape = prog.get_shape(faces.body)
    if faces.designs == 1 or len(points) == 0:
        return shape(points)[0]
    table, column = points_by_design(points, design, faces.designs)
    return shape(table)[design, column]


def project(
    prog: CADProgram,
    faces: Faces,
    points: Tensor,
    design: Tensor,
    steps: int = PROJECT_STEPS,
) -> Tensor:
    """Points moved onto the body's surface by Newton steps (ops.newton_step).

    Args:
        prog: The program.
        faces: The body's face table.
        points: (N, 3).
        design: Design per point (N,).
        steps: Newton steps.

    Returns:
        (N, 3) projected points.
    """
    x = points.detach()
    for _ in range(steps):
        with torch.enable_grad():
            x.requires_grad_(True)
            value = body_field(prog, faces, x, design)
            (gradient,) = torch.autograd.grad(value.sum(), x)
        x = newton_step(x, value, gradient).detach()
    return x


def owners(
    prog: CADProgram, faces: Faces, points: Tensor, values: Tensor, design: Tensor
) -> Tensor:
    """The owning face per point from the tap values there, -1 where no face owns it.

    The first face with margin < 0; else (a point exactly on an edge has margin 0 for both faces) the face with
    the smallest margin if it is at most OWNS (first in face order on equal margins).

    Args:
        prog: The program.
        faces: The face table.
        points: (N, 3).
        values: Tap values at points (len(names), N).
        design: Design per point (N,).

    Returns:
        (N,) face indices.
    """
    margin = margins(prog, faces, points, values, design)
    owned = margin < 0
    first = owned.to(torch.int64).argmax(dim=0)  # argmax returns the first maximum
    smallest, low = margin.min(dim=0)  # min returns the first of equal values
    return torch.where(owned.any(dim=0), first, torch.where(smallest <= OWNS, low, -1))


def project_and_label(
    prog: CADProgram, faces: Faces, points: Tensor, design: Tensor
) -> tuple[Tensor, Tensor]:
    """Steps 2 and 3 for one body.

    Args:
        prog: The program.
        faces: The body's face table.
        points: DMC vertices (V, 3).
        design: Design per vertex (V,).

    Returns:
        Projected vertices (V, 3) and their owners (V,), faces of the body's table.
    """
    x = project(prog, faces, points, design)
    with torch.no_grad():
        values = tap_values(prog, faces, x, design)
        if len(x):
            check_clashes(faces, x, values)
    return x, owners(prog, faces, x, values, design)


def project_and_label_slots(
    prog: CADProgram, slots: Slots, points: Tensor, slot: Tensor
) -> tuple[Tensor, Tensor]:
    """`project_and_label` for every slot: per body one batch of all its designs.

    Args:
        prog: The program.
        slots: The slots.
        points: DMC vertices (V, 3).
        slot: Slot per vertex (V,).

    Returns:
        Projected vertices (V, 3) and their owners (V,), global faces.
    """
    x, owner = points.clone(), torch.full_like(slot, -1)
    for faces, idx, design in slots.groups(slot):
        x[idx], own = project_and_label(prog, faces, points[idx], design)
        owner[idx] = torch.where(own >= 0, own + slots.start[slot[idx]], -1)
    return x, owner


# ---- 4. flips -----------------------------------------------------------------------------------------------------


def flip_edges(triangles: Tensor, owner: Tensor) -> Tensor:
    """Mesh edges whose two ends have different faces (both labeled).

    Args:
        triangles: (T, 3).
        owner: Face per vertex (V,), -1 for none.

    Returns:
        (E, 2) vertex pairs, each edge once, sorted lexicographically.
    """
    edges = torch.cat(
        [triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]
    )
    edges = torch.unique(edges.sort(dim=1).values, dim=0)
    owner_a, owner_b = owner[edges[:, 0]], owner[edges[:, 1]]
    return edges[(owner_a >= 0) & (owner_b >= 0) & (owner_a != owner_b)]


def corner_triangles(triangles: Tensor, owner: Tensor) -> Tensor:
    """Triangles whose three vertices have three different faces (all labeled).

    Args:
        triangles: (T, 3).
        owner: Face per vertex (V,).

    Returns:
        Triangle indices (C,), ascending.
    """
    owner_a, owner_b, owner_c = owner[triangles].T
    return (
        (owner_a >= 0)
        & (owner_b >= 0)
        & (owner_c >= 0)
        & (owner_a != owner_b)
        & (owner_b != owner_c)
        & (owner_a != owner_c)
    ).nonzero()[:, 0]


# ---- 5. solve, 6. check -----------------------------------------------------------------------------------------------


def jacobian(
    prog: CADProgram,
    faces: Faces,
    shape: tuple[int, ...],
    x: Tensor,
    point: Tensor,
    slot: Tensor,
    coeff: Tensor,
    const: Tensor,
    design: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """The equations (coeff, const) at the used slots (point, slot), one field call.

    Args:
        prog: The program.
        faces: The face table.
        shape: (N, S) slots per point.
        x: Points (N, 3).
        point: Point of each used slot.
        slot: Slot of each used slot; slot 0 is used for every point.
        coeff: Coefficients of each used slot over names.
        const: Constant of each used slot.
        design: Design per point (N,).

    Returns:
        F (N, S), J (N, S, 3), zero at unused slots, and the taps at each used slot's point (len(names), len(point)),
        zeros for those that only a margin reads (see faces.tap_rows).
    """
    values, picked, gradient = tap_rows(
        prog, faces, x[point], coeff, const, design[point]
    )
    F = torch.zeros(shape, dtype=x.dtype, device=x.device).index_put(
        (point, slot), picked
    )
    J = torch.zeros((*shape, 3), dtype=x.dtype, device=x.device).index_put(
        (point, slot), gradient
    )
    return F, J, values


def with_seams(
    faces: Faces, which: Tensor, design: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """The equations of `which` (faces.equations) and, in 3 more slots, the seam row of every equation that
    has a different one.

    Args:
        faces: The face table.
        which: Faces per point (N, 3), -1 for an unused slot.
        design: Design per point (N,).

    Returns:
        Coefficients (N, 6, len(names)), constants (N, 6), margin-row flags (N, 3), used slots (N, 6).
    """
    coeff, const, is_row, seam = equations(faces, which, design)
    has_seam = (seam != coeff).any(dim=-1)
    used = torch.cat([which >= 0, has_seam], dim=1)
    return (
        torch.cat([coeff, seam], dim=1),
        torch.cat([const, const], dim=1),
        is_row,
        used,
    )


def pick_seams(
    F: Tensor, J: Tensor, is_row: Tensor, used: Tensor
) -> tuple[Tensor, Tensor, Tensor]:
    """Per point the 3 equations from the 6 slots of `with_seams`: a margin row whose gradient is flat (below
    FLAT, coplanar faces) and that has a seam row gives way to it. At a corner whose rows are then still
    degenerate (rank below RANK: where a coplanar seam meets a crease, the base face's row against one of the
    coplanar faces repeats its row against the other) every row that has a seam row takes it, if that is
    better conditioned. The second of two coincident faces (f = 0) has a seam row at a corner with a round edge
    (faces.flush_corner), taken only where it does coincide with the base face.

    A seam row below TIE counts as zero, as the tie rule of the labels does: coplanar faces that differ by round-off
    (float32 constants) leave a tiny value with a tiny gradient there, and a Newton step on it would jump.

    Args:
        F: (N, 6).
        J: (N, 6, 3).
        is_row: Which of the first 3 slots are margin rows (N, 3).
        used: The used slots (N, 6).

    Returns:
        F (N, 3), J (N, 3, 3), and which rows took their seam row (N, 3).
    """
    seam = used[:, 3:]
    F_seam = F[:, 3:].masked_fill(F[:, 3:].abs() < TIE, 0.0)
    flat = seam & (J[:, :3].norm(dim=-1) < FLAT)
    F_out = torch.where(flat, F_seam, F[:, :3])
    J_out = torch.where(flat[..., None], J[:, 3:], J[:, :3])
    # a subtracted face has the other sign
    along = (J[:, :3] * J[:, :1]).sum(dim=-1).sign()
    coincident = (F[:, :3] - along * F[:, :1]).abs() < TIE
    seam = seam & (is_row | coincident)
    J_seam = torch.where(seam[..., None], J[:, 3:], J_out)
    before, after = rank_ratio(J_out), rank_ratio(J_seam)
    corner = used[:, :3].all(dim=1) & seam.any(dim=1)
    swap = (corner & (before < RANK) & (after > before))[:, None] & seam
    return (
        torch.where(swap, F_seam, F_out),
        torch.where(swap[..., None], J[:, 3:], J_out),
        flat | swap,
    )


def rank_ratio(J: Tensor) -> Tensor:
    """Smallest / largest singular value of 3 x 3 systems with unit rows (N,), 0 for an all-zero system."""
    singular = torch.linalg.svdvals(unit(J))
    return singular[:, 2] / singular[:, 0].clamp_min(TINY)


def solve(
    prog: CADProgram, faces: Faces, which: Tensor, start: Tensor, design: Tensor
) -> Tensor:
    """Points on the edge or corner of the faces `which` of one body, from start.

    At most SOLVE_STEPS damped Gauss-Newton steps with the minimum-norm step -J^T (J J^T + DAMPING I)^-1 F: the
    point moves straight towards the edge, not along it. An unused slot has a zero row and F = 0. A point whose
    plain and taken steps are both exactly zero stops (every later step would be zero too); the solve ends when
    every point has stopped.

    Multiplicity-estimated Newton on the margin rows: where two faces meet tangentially the margin row is a double
    root and plain Newton only halves the error per step. The ratio r of successive plain step sizes estimates
    the multiplicity k = 1 / (1 - r), rounded and clamped to MULTIPLICITY (k = 1 on the first step and where
    r >= 1); every margin row of a point is scaled by k. A flat margin row gives way to its seam row (`pick_seams`), which is
    not scaled.

    Args:
        prog: The program.
        faces: The face table.
        which: Faces per point (N, 3), -1 for an unused slot. which[:, 1] = -1: plain Newton onto one face.
        start: (N, 3).
        design: Design per point (N,).

    Returns:
        (N, 3) solved points.
    """
    coeff, const, is_row, used = with_seams(faces, which, design)
    point, slot = used.nonzero(
        as_tuple=True
    )  # one row per used slot, fixed for every step
    coeff, const = coeff[point, slot], const[point, slot]
    eye = DAMPING * torch.eye(3, dtype=start.dtype, device=start.device)
    x = start.detach()
    multiplicity = torch.ones(len(x), dtype=x.dtype, device=x.device)
    moving = torch.ones(len(x), dtype=torch.bool, device=x.device)
    rows = torch.arange(len(point), device=x.device)  # the rows of the moving points
    previous = None
    for step_no in range(SOLVE_STEPS):
        if step_no:
            rows = moving[point].nonzero()[:, 0]  # one host sync per step
            if len(rows) == 0:
                break
        # a point that stopped has zero rows: its step is zero and it stays
        F, J, _ = jacobian(
            prog,
            faces,
            tuple(used.shape),
            x,
            point[rows],
            slot[rows],
            coeff[rows],
            const[rows],
            design,
        )
        F, J, took = pick_seams(F, J, is_row, used)
        # a seam row is one-sided (zero on the overlap): a scaled step could jump into the overlap and stop there
        scaled = torch.where(is_row & ~took, multiplicity[:, None] * F, F)
        rhs = torch.stack(
            [F, scaled], dim=-1
        )  # the plain step for the estimate, the scaled one to take
        step, _ = torch.linalg.solve_ex(
            J @ J.transpose(1, 2) + eye, rhs
        )  # _ex: no host sync
        plain, taken = (J.transpose(1, 2) @ step).unbind(dim=-1)
        x = x - taken
        size = plain.norm(dim=-1)
        if previous is not None:
            ratio = size / previous  # 0 / 0 = nan -> k = 1
            multiplicity = (
                torch.where(ratio < 1, 1 / (1 - ratio), torch.ones_like(ratio))
                .nan_to_num(1.0)
                .clamp(*MULTIPLICITY)
                .round()
            )
        previous = size
        moving &= (taken != 0).any(dim=-1) | (plain != 0).any(dim=-1)
    return x


@dataclass
class Solved:
    """Edge points (2 faces) or corners (3 faces), one per flip edge or corner triangle.

    Attributes:
        which: Faces (N, 3), -1 for an unused slot.
        start: (N, 3).
        point: (N, 3).
        residual: Largest |equation| (N,).
        margin: Largest margin of its faces (N,): <= OWNS where they all own the point.
        rank: Smallest / largest singular value of the Jacobian with unit rows (N,).
        moved: Distance from start in cells (N,).
        smooth: An edge point whose two faces have the same normal there (a tangent seam) (N,) bool. A crease
            between two sub-faces of one blend is judged by the faces of a (or b) it separates.
        normal: Unit outward normals of which[:, 0] and which[:, 1] at the point (N, 2, 3).
    """

    which: Tensor
    start: Tensor
    point: Tensor
    residual: Tensor
    margin: Tensor
    rank: Tensor
    moved: Tensor
    smooth: Tensor
    normal: Tensor

    @property
    def flags(self) -> dict[str, Tensor]:
        """Why a point is suspect, per reason (N,) bool. Nothing is deleted. A smooth point is not a flag."""
        return {
            "not converged": self.residual > RESIDUAL,
            "not owned": self.margin > OWNS,
            "degenerate": self.rank < RANK,
        }

    def __getitem__(self, rows: Tensor | slice) -> "Solved":
        return Solved(*(getattr(self, f.name)[rows] for f in fields(self)))


def crease_faces(faces: Faces, which: Tensor) -> tuple[Tensor, Tensor]:
    """Per edge point between two sub-faces of one blend, the two faces of a (or b) its crease separates.

    Args:
        faces: The face table.
        which: (N, 3).

    Returns:
        Two (N,) face indices, -1 where the point is no such crease.
    """
    sub_a, sub_b = (
        faces.sub[which[:, 0].clamp(min=0)],
        faces.sub[which[:, 1].clamp(min=0)],
    )
    crease = (
        (which[:, :2] >= 0).all(1)
        & (which[:, 2] < 0)
        & (sub_a[:, 0] >= 0)
        & (sub_a[:, 0] == sub_b[:, 0])
    )
    column = torch.where(sub_a[:, 1] != sub_b[:, 1], 1, 2)[:, None]
    none = torch.full_like(column[:, 0], -1)
    return torch.where(crease, sub_a.gather(1, column)[:, 0], none), torch.where(
        crease, sub_b.gather(1, column)[:, 0], none
    )


def solve_points(
    prog: CADProgram,
    faces: Faces,
    which: Tensor,
    start: Tensor,
    cell: float,
    design: Tensor,
    solved: Tensor | None = None,
) -> Solved:
    """Solve, then check: one more field call at the solved points (the equations, the plain taps of the first two
    faces and of the crease faces for the normals, every tap for the margins), and one where siblings tie.

    Args:
        prog: The program.
        faces: The face table.
        which: Faces per point (N, 3), -1 padded.
        start: (N, 3).
        cell: Cell size.
        design: Design per point (N,).
        solved: The points `solve` gives for (which, start), when known: only the check runs.

    Returns:
        The solved points.
    """
    if len(which) == 0:
        empty = start.new_zeros(0)
        return Solved(
            which,
            start,
            start,
            empty,
            empty,
            empty,
            empty,
            empty.bool(),
            start.new_zeros(0, 2, 3),
        )
    x = solve(prog, faces, which, start, design) if solved is None else solved
    coeff, const, is_row, with_seam = with_seams(faces, which, design)
    crease_a, crease_b = crease_faces(faces, which)
    plain = torch.stack(
        [which[:, 0], which[:, 1], crease_a, crease_b], 1
    )  # f_a, f_b, the crease's two faces
    one_hot = torch.nn.functional.one_hot(plain.clamp(min=0), len(faces.names)).to(
        coeff.dtype
    )
    coeff = torch.cat([coeff, one_hot], dim=1)  # (N, 10, T)
    const = torch.cat([const, const.new_zeros(len(which), 4)], dim=1)
    used = torch.cat(
        [
            with_seam,
            torch.ones_like(which[:, :2], dtype=torch.bool),
            plain[:, 2:] >= 0,
        ],
        dim=1,
    )
    point, slot = used.nonzero(as_tuple=True)
    F, J, values = jacobian(
        prog,
        faces,
        tuple(used.shape),
        x,
        point,
        slot,
        coeff[point, slot],
        const[point, slot],
        design,
    )
    if faces.margin_taps:  # tap_rows left them out
        with torch.no_grad():
            values = tap_values(prog, faces, x, design)
    else:
        values = values[:, slot == 0]  # slot 0 is used for every point
    normal, crease = J[:, 6:8], J[:, 8:]
    F, J, _ = pick_seams(F[:, :6], J[:, :6], is_row, with_seam)
    used = which >= 0
    face_margins = margins(prog, faces, x, values, design).T.gather(
        1, which.clamp(min=0)
    )  # (N, 3)
    singular = torch.linalg.svdvals(unit(J))  # descending: an unused slot adds a 0
    n_used = used.sum(dim=1)
    normal = unit(normal)
    smooth = (n_used == 2) & (
        1 - (normal[:, 0] * normal[:, 1]).sum(-1).abs() < SAME_NORMAL
    )
    crease = unit(crease)
    smooth = torch.where(
        crease_a >= 0,
        1 - (crease[:, 0] * crease[:, 1]).sum(-1).abs() < SAME_NORMAL,
        smooth,
    )
    outward = normal * faces.sign[which[:, :2].clamp(min=0)][..., None]
    return Solved(
        which,
        start,
        x,
        F.abs().amax(dim=1),
        face_margins.masked_fill(~used, -torch.inf).amax(dim=1),
        singular.gather(1, (n_used - 1)[:, None])[:, 0] / singular[:, 0],
        (x - start).norm(dim=-1) / cell,
        smooth,
        outward,
    )


def body_field_slots(
    prog: CADProgram, slots: Slots, points: Tensor, slot: Tensor
) -> Tensor:
    """`body_field` for every slot: per body one call of all its designs.

    Args:
        prog: The program.
        slots: The slots.
        points: (N, 3).
        slot: Slot per point (N,).

    Returns:
        (N,) values.
    """
    out = points.new_zeros(len(points))
    for faces, idx, design in slots.groups(slot):
        out[idx] = body_field(prog, faces, points[idx], design)
    return out


def project_slots(
    prog: CADProgram, slots: Slots, points: Tensor, slot: Tensor
) -> Tensor:
    """`project` for every slot: per body one batch of all its designs.

    Args:
        prog: The program.
        slots: The slots.
        points: (N, 3).
        slot: Slot per point (N,).

    Returns:
        (N, 3) projected points.
    """
    out = points.clone()
    for faces, idx, design in slots.groups(slot):
        out[idx] = project(prog, faces, points[idx], design)
    return out


def local_which(slots: Slots, which: Tensor) -> Tensor:
    """Global faces per point (N, 3) as faces of their body's table, -1 kept."""
    return torch.where(which >= 0, slots.local[which.clamp(min=0)], -1)


def solve_slots(prog: CADProgram, slots: Slots, which: Tensor, start: Tensor) -> Tensor:
    """`solve` on global faces (which[:, 0] >= 0): per body one solve of all its designs.

    Args:
        prog: The program.
        slots: The slots.
        which: Global faces per point (N, 3), -1 for an unused slot.
        start: (N, 3).

    Returns:
        (N, 3) solved points.
    """
    out = start.clone()
    for faces, idx, design in slots.groups(slots.slot[which[:, 0]]):
        out[idx] = solve(
            prog, faces, local_which(slots, which[idx]), start[idx], design
        )
    return out


def solve_points_slots(
    prog: CADProgram,
    slots: Slots,
    which: Tensor,
    start: Tensor,
    cell: float,
    solved: Tensor | None = None,
) -> Solved:
    """`solve_points` on global faces (which[:, 0] >= 0), per body one batch of all its designs.

    Args:
        prog: The program.
        slots: The slots.
        which: Global faces per point (N, 3), -1 padded.
        start: (N, 3).
        cell: Cell size.
        solved: See `solve_points`.

    Returns:
        The solved points, `which` in global faces.
    """
    if len(which) == 0:
        return solve_points(prog, slots.faces[0], which, start, cell, which[:, 0])
    parts = []
    for faces, idx, design in slots.groups(slots.slot[which[:, 0]]):
        known = None if solved is None else solved[idx]
        one = solve_points(
            prog, faces, local_which(slots, which[idx]), start[idx], cell, design, known
        )
        one.which = which[idx]
        parts.append((idx, one))
    order = torch.cat([idx for idx, _ in parts])
    back = torch.empty_like(order)
    back[order] = torch.arange(len(order), device=order.device)
    return Solved(
        *(
            torch.cat([getattr(one, f.name) for _, one in parts])[back]
            for f in fields(Solved)
        )
    )


# ---- extraction ---------------------------------------------------------------------------------------------------


@dataclass
class Extraction:
    """The sharp edges of every slot (body x design), as one mesh: slot by slot, global faces (see Slots).

    Attributes:
        slots: The face tables of the slots.
        slot: Slot per DMC vertex (V,).
        vertices: DMC vertices (V, 3).
        triangles: (T, 3).
        projected: Vertices moved onto the surface (V, 3).
        owner: Face per vertex (V,), -1 for none.
        cell: Largest axis spacing of the DMC grid (one grid for every slot).
        flips: Flip edges (E, 2).
        corners: Corner triangle indices (C,).
        edge_points: One per flip edge.
        corner_points: One per corner triangle.
    """

    slots: Slots
    slot: Tensor
    vertices: Tensor
    triangles: Tensor
    projected: Tensor
    owner: Tensor
    cell: float
    flips: Tensor
    corners: Tensor
    edge_points: Solved
    corner_points: Solved


def coincident(
    prog: CADProgram,
    slots: Slots,
    owner: Tensor,
    points: Tensor,
    flips: Tensor,
    cell: float,
) -> Tensor:
    """Flip edges on a coplanar seam: at one end, the other end's face passes through the vertex (|f| below
    COINCIDE cells) with the vertex's face normal.

    Args:
        prog: The program.
        slots: The slots.
        owner: Face per vertex (V,).
        points: Projected vertices (V, 3).
        flips: Flip edges (E, 2).
        cell: Cell size.

    Returns:
        (E,) bool.
    """
    if len(flips) == 0:
        return torch.zeros(0, dtype=torch.bool, device=flips.device)
    vertex_a, vertex_b = flips.T
    face_a, face_b = owner[vertex_a], owner[vertex_b]
    face = torch.cat(
        [face_a, face_b, face_b, face_a]
    )  # at x[a]: A and B, at x[b]: B and A
    value, grad = face_rows(
        prog,
        slots,
        torch.cat(
            [points[vertex_a], points[vertex_a], points[vertex_b], points[vertex_b]]
        ),
        face,
    )
    values = value.chunk(4)
    normal = unit(grad).chunk(4)

    def passes(i: int) -> Tensor:  # i = 0: B at x[a] (A's), i = 2: A at x[b]
        dot = (normal[i] * normal[i + 1]).sum(1).abs()
        return (values[i + 1].abs() < COINCIDE * cell) & (1 - dot < SAME_NORMAL)

    return (passes(0) | passes(2)) & ~slots.related(face_a, face_b)


def starts(
    prog: CADProgram,
    slots: Slots,
    owner: Tensor,
    points: Tensor,
    triangles: Tensor,
    flips: Tensor,
    corners: Tensor,
    cell: float,
) -> tuple[Tensor, Tensor]:
    """Where the solves start: a flip edge's midpoint, a corner triangle's center. On a coplanar seam (a corner
    with a coincident edge) the vertex with the latest face instead: no earlier face owns it, so it lies outside
    the first face's region, where the one-sided seam row is not flat (see the module docstring).

    Args:
        prog: The program.
        slots: The slots.
        owner: Face per vertex (V,).
        points: Projected vertices (V, 3).
        triangles: (T, 3).
        flips: Flip edges (E, 2), sorted.
        corners: Corner triangle indices (C,).
        cell: Cell size.

    Returns:
        (E, 3) and (C, 3) start points.
    """
    seam = coincident(prog, slots, owner, points, flips, cell)
    latest = owner[flips].argmax(dim=1, keepdim=True)
    edge = torch.where(
        seam[:, None], points[flips.gather(1, latest)[:, 0]], points[flips].mean(dim=1)
    )
    tri = triangles[corners]
    sides = torch.stack([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], 1).sort(-1)
    n_vertices = len(owner)
    key = sides.values[..., 0] * n_vertices + sides.values[..., 1]  # (C, 3)
    # every side of a corner triangle is a flip edge (no corners without flips)
    row = torch.searchsorted(flips[:, 0] * n_vertices + flips[:, 1], key)
    on_seam = seam[row].any(dim=1)
    latest = owner[tri].argmax(dim=1, keepdim=True)
    corner = torch.where(
        on_seam[:, None], points[tri.gather(1, latest)[:, 0]], points[tri].mean(dim=1)
    )
    return edge, corner


def extract(
    prog: CADProgram,
    body: str | None | list[str | None],
    resolution: int | None,
    spacing: float | None = None,
) -> Extraction:
    """Sharp edges and corners of every design of one body, or of several bodies (see the module docstring).

    Args:
        prog: The program, float64 params, detached.
        body: The body (None for a single-body program), or a list of bodies.
        resolution: DMC cells per axis (rounded up to a power of 2).
        spacing: DMC cell size instead of resolution.

    Returns:
        The extraction of every slot.
    """
    slots = build_slots(prog, body if isinstance(body, list) else [body])
    vertices, triangles, slot, cell = dmc(prog, slots, resolution, spacing)
    device = prog.device
    vertices, triangles, slot = (
        vertices.to(device),
        triangles.to(device),
        slot.to(device),
    )
    projected, owner = project_and_label_slots(prog, slots, vertices, slot)
    flips = flip_edges(triangles, owner)
    corners = corner_triangles(triangles, owner)
    pad = torch.full((len(flips), 1), -1, dtype=torch.int64, device=owner.device)
    which = torch.cat(
        [
            torch.cat([owner[flips].sort(dim=1).values, pad], 1),
            owner[triangles[corners]].sort(dim=1).values,
        ]
    )
    start = torch.cat(
        starts(prog, slots, owner, projected, triangles, flips, corners, cell)
    )
    solved = solve_points_slots(
        prog, slots, which, start, cell
    )  # edges and corners in one batch
    n_flips = len(flips)
    result = Extraction(
        slots,
        slot,
        vertices,
        triangles,
        projected,
        owner,
        cell,
        flips,
        corners,
        solved[:n_flips],
        solved[n_flips:],
    )
    message = thin_face_report(prog, result)
    if message is not None:
        warnings.warn(message, ThinFaceWarning, stacklevel=2)
    return result


# ---- thin-face guard ------------------------------------------------------------------------------------------------


def phantoms(ext: Extraction) -> tuple[Tensor, Tensor]:
    """Edge and corner points that no face owns and that moved more than PHANTOM_MOVED cells, where a face
    thinner than a cell lies between their faces. Such an edge point lies where the two faces, extended past
    the missed face, cross: their normals form a wedge (n_a . n_b < WEDGE). It counts only if no owned point of
    its face pair is such a far wedge point: that marks a real thin wedge, whose tip DMC cuts off. A degenerate
    point (rank below RANK) is none.

    Args:
        ext: The extraction.

    Returns:
        (E,) and (C,) bool.
    """
    edge, corner = ext.edge_points, ext.corner_points
    far = edge.moved > PHANTOM_MOVED
    owned = edge.margin <= OWNS
    wedge = far & ((edge.normal[:, 0] * edge.normal[:, 1]).sum(1) < WEDGE)
    key = edge.which[:, 0] * ext.slots.count + edge.which[:, 1]
    lost = wedge & ~owned & (edge.rank >= RANK) & ~torch.isin(key, key[wedge & owned])
    lost_corner = (
        (corner.moved > PHANTOM_MOVED) & (corner.margin > OWNS) & (corner.rank >= RANK)
    )
    return lost, lost_corner


def thin_face_report(prog: CADProgram, ext: Extraction) -> str | None:
    """The thin-face warning text, None where the grid resolves every face (detector 1, no field call).

    Fires when more than PHANTOM_MIN and PHANTOM_SHARE of the edge and corner points are phantoms (see
    `phantoms`). The thickness of the missed face is estimated per edge phantom from the wedge of its two faces:
    t = 2 moved tan(angle / 2).

    Args:
        prog: The program (its bounds give the resolution to suggest).
        ext: The extraction.

    Returns:
        The message or None.
    """
    edge_phantom, corner_phantom = phantoms(ext)
    n_phantoms, total = (
        int(edge_phantom.sum() + corner_phantom.sum()),
        len(edge_phantom) + len(corner_phantom),
    )  # one sync
    if n_phantoms <= PHANTOM_MIN or n_phantoms <= PHANTOM_SHARE * total:
        return None
    edge_points, corner_points, slots = ext.edge_points, ext.corner_points, ext.slots
    points = torch.cat(
        [edge_points.start[edge_phantom], corner_points.start[corner_phantom]]
    )  # where the grid is too coarse
    lo, hi = points.min(0).values.tolist(), points.max(0).values.tolist()
    box = ", ".join(f"{axis}=[{u:.3g}, {v:.3g}]" for axis, u, v in zip("xyz", lo, hi))
    which = torch.cat(
        [edge_points.which[edge_phantom], corner_points.which[corner_phantom]]
    )[:, :2]
    pairs, count = torch.unique(which, dim=0, return_counts=True)
    face_a, face_b = pairs[count.argmax()].tolist()

    def name(face: int) -> str:
        return slots.faces[slots.pairs[int(slots.slot[face])][0]].display[
            int(slots.local[face])
        ]

    factor, thick = 2, ""
    if bool(edge_phantom.any()):
        cos = (
            edge_points.normal[edge_phantom, 0] * edge_points.normal[edge_phantom, 1]
        ).sum(1)
        angle = torch.acos((-cos).clamp(-1.0, 1.0))
        thickness = float(
            (2 * edge_points.moved[edge_phantom] * torch.tan(angle / 2)).median()
        )  # in cells
        # a thickness below 1e-3 cells (round-off) asks for at most THIN_TARGET / 1e-3 x the resolution
        factor = 2 ** math.ceil(math.log2(max(THIN_TARGET / max(thickness, 1e-3), 2.0)))
        thick = f" (about {thickness * ext.cell:.3g} thick)"
    extent = max(hi - lo for lo, hi in zip(prog.xyz_min, prog.xyz_max))
    res = round(extent / ext.cell) * factor
    moved = float(
        torch.cat(
            [edge_points.moved[edge_phantom], corner_points.moved[corner_phantom]]
        ).median()
    )
    return (
        f"sharp mesher: {n_phantoms} of {total} edge and corner points have no owning face and sit {moved:.1f} cells "
        f"(median) from their DMC edge, mostly between faces '{name(face_a)}' and '{name(face_b)}', in {box}. A face "
        f"between them{thick} is thinner than the grid cell ({ext.cell:.3g}), so the grid misses it. These "
        f"points are dropped (kept at their DMC edge), so the sharp edges and face labels there are only "
        f"approximate. To resolve the face, mesh at resolution >= {res} (cell <= {ext.cell / factor:.3g}), or "
        "make the face thicker."
    )
