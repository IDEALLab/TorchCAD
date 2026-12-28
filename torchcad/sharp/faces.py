"""The face table of one body: faces, their margin rows, blend sub-faces, and the equations of edges and corners.
Slots: the tables of every body x design as one table of global faces.

A face owns a point where its margin is < 0. The margin is the largest over the face's rows: one row per
(min/max node on the face's path, sibling at that node), side * (face branch - sibling branch) + offset.

Blend sub-faces: a cubic blend strip B = blend(a, b) is split by the faces of a and b that are active there.
Sub-face B|fa|fb has the field f_B and owns where B owns, fa owns inside a and fb owns inside b:

    margin(B|fa|fb) = max(margin(B), inner(fa), inner(fb))

inner(f) reads only f's rows below the blend (no inner rows: -inf, it owns all of it). The blend itself owns
nothing (+inf). Blends nested inside a or b are not split again.

A loft of two different profiles is split the same way: its side S = (1 - t) start + t end (taps.LOFT_KINDS) has
sub-faces S|fa|fb for every face fa of the start profile and fb of the end profile; one owns where fa owns in the
start profile and fb in the end profile. Pairs that never meet own nothing (empty faces).

Round edges (fillet): each is a plain face with a field of its own (display name "part[plate/right,plate/top]"). The
fillet node ("part") is their parent and owns nothing, as a blend. A round face's
rows are single taps that the fillet computes (taps.fillet_margins), a row whose sibling has the sign 0. The rows of a
face of the filleted shape stay as they are, plus one for what round edges take from it. Where a round edge ends on a
face, that face grows past its own edge: its rows then give way to a relief tap, min(row, relief). The seam of a round
edge and a face it touches is tangent, f_a - f_b has a double root there. It is solved on the zero set of the round
edge's side tap instead (Faces.seams), which crosses the face at a right angle.

Coincident siblings: a sibling that ties with the face's branch (|difference| < TIE) and has the same normal
(1 - n . n' < SAME_NORMAL) is the same surface and does not count (its row is moved FAR out of the way). The same
rule as `taps.margin` with points (taps.node_margins).

Flush ends: a round edge can end on two coincident faces (the backs of a plate and a wall). Both then grow over its
flat end, up to a margin of 0. There only the row of one against the other counts, without its relief: each face owns
the part closer to its own shape (`flush_ends`). So the row that gives their seam on the sharp shape gives it on the end
too: where both shapes are equally far away. That line runs through the center of the ball and crosses the round edge at
a right angle (`flush_corner`). To go on straight instead, the seam would have to run into the round edge tangentially.
With three or more coincident faces, two of them can also grow over the surface of another one, or over the start of the
round edge. These have an owner already, and it stays the only one.
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from torchcad.compiler import taps
from torchcad.compiler.indexed import design_major_pairs
from torchcad.octree.fields import points_by_design
from torchcad.program import CADProgram

TIE = 1e-5  # a sibling whose value is closer than this to the face's own ties with it
SAME_NORMAL = 1e-3  # 1 - n_sibling . n_face below this (about 2.6 deg): a tied sibling is the same surface
FAR = 1.0  # how far a coincident sibling is moved out of the way
CLASH = 1e-6  # an outside and an inside round edge that both change the field by more than this overlap
NORMAL_EPS = 1e-12  # added to |grad| when the tie rule normalizes tap gradients


def with_float_params(prog: CADProgram, dtype: torch.dtype) -> CADProgram:
    """The program with its floating point params detached and cast to dtype (the program itself if it has none).

    Args:
        prog: The program.
        dtype: torch.float32 for the DMC, torch.float64 for the solves.

    Returns:
        The program.
    """
    cast = {
        name: value.detach().to(dtype)
        for name, value in prog.params.items()
        if isinstance(value, Tensor) and value.is_floating_point()
    }
    return prog.with_params(**cast) if cast else prog


@dataclass
class Faces:
    """A body's faces and their margin rows, as index tensors on the program's device.

    Attributes:
        body: The body's name (None for a single-body program).
        designs: The body's number of designs B (its built shape's batch size, 1 when unbatched).
        names: Tap paths: per face its tap (a sub-face: its blend's), then the other taps the margins read.
        count: The first `count` names are the faces.
        display: Per face its name (a sub-face: "blend|fa|fb").
        taps: The distinct paths of names, evaluated once per field call.
        tap_index: Per name its index into taps (N_names,).
        face: Per row the face (R,).
        mine: Per row the tap of the face's branch at the row's node (R,), index into names.
        mine_sign: Its sign (R,): -1 for a subtracted child.
        other: Per row the sibling's tap (R,).
        other_sign: Its sign (R,).
        side: +1 at a min node, -1 at a max node, per design (B, R) (a select node's side is per design).
        offset: Added to the row's gap, per design (B, R): + radius under a cubic blend, - radius for a blend
            strip.
        relief: Per row the tap of its relief (R,), -1 for none.
        seams: (face, round face that has a tangent seam with it) -> the row that is zero on the seam. The first can
            be a round face too, e.g. an edge that runs into a corner.
        clashes: Indices of the taps that are > 0 where round edges overlap that cannot be told apart (role "clash"
            of core.FilletTap).
        margin_taps: Indices of the taps that only a margin reads (taps.MARGIN_ROLES). These cost far more than the
            other taps together, and no equation reads them: `tap_rows` leaves them out.
        inner: Per row whether it is an inner row of its face (R,) bool (see the module docstring).
        node_path: Per row the path of its node.
        other_path: Per row the path of the sibling's child at that node.
        branch_sign: Per face: branch on its path -> sign of the branch value in f_face units.
        sign: Per face +1 or -1 (count,): the sign of the body field in f_face units where the face owns.
        rows: The rows on the host: (face, mine, mine_sign, other, other_sign).
        sub: Per face (blend, fa, fb) face indices for a sub-face, -1 for a plain face (count, 3).
        subs: The same on the host.
        blends: Indices of the faces that own nothing: fillet nodes (their round faces do), and if there are
            sub-faces, blends, loft sides and the profile faces under a loft side (their sub-faces do).
        parent: Per face (count,): the blend of a sub-face, the fillet node of a round face, else -1.
        related: (count, count) bool: same blend parent or tap paths in an ancestor relation. A flip edge of
            related faces is never a coplanar seam (extract.coincident).
        loft_sides: Indices of the loft sides among the blends (see the module docstring).
    """

    body: str | None
    designs: int
    names: list[str]
    count: int
    display: list[str]
    taps: list[str]
    tap_index: Tensor
    face: Tensor
    mine: Tensor
    mine_sign: Tensor
    other: Tensor
    other_sign: Tensor
    side: Tensor
    offset: Tensor
    relief: Tensor
    seams: dict[tuple[int, int], int]
    clashes: list[int]
    margin_taps: frozenset[int]
    inner: Tensor
    node_path: list[str]
    other_path: list[str]
    branch_sign: list[dict[str, float]]
    sign: Tensor
    rows: list[tuple[int, int, float, int, float]]
    sub: Tensor
    subs: list[tuple[int, int, int]]
    blends: list[int]
    parent: Tensor
    related: Tensor
    loft_sides: list[int]


def _inside(path: str, root: str) -> bool:
    return path == root or path.startswith(root + "/")


def faces_in(table: taps.NodeTable, body: str | None) -> list[str]:
    """The body's faces in call order: named face fields, and every named leaf primitive without face fields
    (sphere, cst_wing, ...) as one face.

    Args:
        table: The node table of one evaluation.
        body: The body (None: all nodes).

    Returns:
        Face paths.
    """

    def leaf(node: taps.NodeInfo) -> bool:
        if node.kind is None or node.kind in taps.MARGIN_KINDS:
            return False
        return not node.children and node.tappable

    return [
        path
        for path, node in table.nodes.items()
        if (body is None or _inside(path, body)) and (node.face or leaf(node))
    ]


def build_faces(prog: CADProgram, body: str | None) -> Faces:
    """The face table of one body, from one recorded evaluation at one point. The tree is the same for every
    design; the select sides and blend radii are per design.

    Args:
        prog: The program.
        body: The body (None for a single-body program).

    Returns:
        The table.
    """
    device = prog.device
    shape = prog.get_shape(body)
    designs = shape.batch_size or 1
    with taps.record(prog) as recorder:
        shape(torch.zeros(1, 3, dtype=torch.float64, device=device))
    table = taps.NodeTable(recorder.nodes)
    # the recording holds only this body's calls; its root is the output shape, which may be named unlike the
    # body (output: {motor: motor_mount})
    faces = faces_in(table, None)
    n_faces = len(faces)
    names = list(
        dict.fromkeys(faces + [t for f in faces for t in taps.margin_taps(table, f)])
    )
    names += [
        p
        for p, n in table.nodes.items()
        if n.fillet is not None and n.fillet.role == "clash"
    ]
    found = margin_rows(table, faces, names, designs)
    rows, branch_sign, sign = found.rows, found.branch_sign, found.sign
    relief = found.relief
    blends, plain, subs = blend_subfaces(table, faces)
    n_subs = len(subs)
    if n_subs:  # sub-faces go after the faces, before the other taps
        names = faces + [faces[i] for i, _, _ in subs] + names[n_faces:]

        def shifted(tap: int) -> int:
            return tap + n_subs if tap >= n_faces else tap

        rows = [(f, shifted(m), ms, shifted(o), os_) for f, m, ms, o, os_ in rows]
        relief = [shifted(r) for r in relief]
        branch_sign += [dict(branch_sign[i]) for i, _, _ in subs]
        sign += [sign[i] for i, _, _ in subs]
    count = n_faces + n_subs

    # inner rows: a face's rows whose node lies inside the blend child that holds the face
    inner = [
        any(
            _inside(faces[f], c) and _inside(node, c)
            for i in blends
            if n_subs
            for c in table.nodes[faces[i]].children
        )
        for (f, *_), (node, _) in zip(rows, found.paths)
    ]
    # the profile faces of a loft side own nothing either: its pairs do
    loft_sides = [i for i in blends if table.nodes[faces[i]].kind in taps.LOFT_KINDS]
    void = blends + [
        j for j in plain if any(_inside(faces[j], faces[i]) for i in loft_sides)
    ]
    fillets = [
        i for i, p in enumerate(faces) if table.nodes[p].kind in taps.FILLET_KINDS
    ]
    parent = [-1] * n_faces + [i for i, _, _ in subs]
    for i in fillets:
        for path in taps.round_faces(table, faces[i]):
            parent[faces.index(path)] = i
    sub = [(-1, -1, -1)] * n_faces + subs
    display = [taps.face_name(table, f) for f in faces] + [
        f"{taps.face_name(table, faces[i])}|{faces[a].split('/')[-1]}|{faces[b].split('/')[-1]}"
        for i, a, b in subs
    ]
    related = [
        [_inside(p, q) or _inside(q, p) for q in names[:count]] for p in names[:count]
    ]
    for a, b in found.seams:  # tangent, not coplanar
        related[a][b] = related[b][a] = True
    distinct = list(dict.fromkeys(names))

    def column(i: int, dtype: torch.dtype) -> Tensor:
        return torch.tensor([r[i] for r in rows], dtype=dtype, device=device)

    def per_row(values: list[Tensor]) -> Tensor:
        """(B, R) from one (B,) tensor per row."""
        if not values:
            return torch.zeros(designs, 0, dtype=torch.float64, device=device)
        return torch.stack([v.to(device) for v in values], 1)

    return Faces(
        body=body,
        designs=designs,
        names=names,
        count=count,
        display=display,
        taps=distinct,
        tap_index=torch.tensor(
            [distinct.index(n) for n in names], dtype=torch.int64, device=device
        ),
        face=column(0, torch.int64),
        mine=column(1, torch.int64),
        mine_sign=column(2, torch.float64),
        other=column(3, torch.int64),
        other_sign=column(4, torch.float64),
        side=per_row(found.sides),
        offset=per_row(found.offsets),
        relief=torch.tensor(relief, dtype=torch.int64, device=device),
        seams=found.seams,
        clashes=[
            i
            for i, n in enumerate(names)
            if (info := table.nodes[n].fillet) is not None and info.role == "clash"
        ],
        margin_taps=frozenset(
            i
            for i, n in enumerate(names)
            if (info := table.nodes[n].fillet) is not None
            and info.role in taps.MARGIN_ROLES
        ),
        inner=torch.tensor(inner, dtype=torch.bool, device=device),
        node_path=[node for node, _ in found.paths],
        other_path=[other for _, other in found.paths],
        branch_sign=branch_sign,
        sign=torch.tensor(sign, dtype=torch.float64, device=device),
        rows=rows,
        subs=sub,
        sub=torch.tensor(sub, dtype=torch.int64, device=device).reshape(-1, 3),
        blends=fillets + (void if n_subs else []),
        parent=torch.tensor(parent, dtype=torch.int64, device=device),
        related=torch.tensor(related, dtype=torch.bool, device=device).reshape(
            count, count
        ),
        loft_sides=loft_sides,
    )


@dataclass
class MarginRows:
    """The margin rows of a body's faces, on the host.

    Attributes:
        rows: Per row (face, mine, mine_sign, other, other_sign), taps as indices into the names.
        sides: Per row its side per design (B,).
        offsets: Per row its offset per design (B,).
        paths: Per row (node path, sibling path), "" for a single tap.
        relief: Per row the tap of its relief, -1 for none (see the module docstring).
        seams: As Faces.seams.
        branch_sign: Per face: branch on its path -> sign of the branch value in f_face units.
        sign: Per face the sign of the body field in f_face units where the face owns.
    """

    rows: list[tuple[int, int, float, int, float]]
    sides: list[Tensor]
    offsets: list[Tensor]
    paths: list[tuple[str, str]]
    relief: list[int]
    seams: dict[tuple[int, int], int]
    branch_sign: list[dict[str, float]]
    sign: list[float]


def margin_rows(
    table: taps.NodeTable, faces: list[str], names: list[str], designs: int
) -> MarginRows:
    """Per face one row per (min/max node on its path, sibling at that node), a blend strip's two rows,
    and the taps of the fillets on its path (taps.fillet_margins).

    Args:
        table: The node table of one evaluation.
        faces: Face paths.
        names: Tap paths (faces first).
        designs: Number of designs B.

    Returns:
        The rows.
    """

    def per_design(value: Tensor) -> Tensor:
        """A node's [B] (or [1]) value as (designs,) float64."""
        return value.detach().reshape(-1).to(torch.float64).expand(designs)

    def single(f: int, tap: str, side: float, node: str) -> None:
        """A row that is side * tap: a sibling with the sign 0."""
        index = names.index(tap)
        out.rows.append((f, index, 1.0, index, 0.0))
        out.sides.append(torch.full((designs,), side))
        out.offsets.append(torch.zeros(designs, dtype=torch.float64))
        out.paths.append((node, ""))
        out.relief.append(-1)

    out = MarginRows([], [], [], [], [], {}, [], [])
    for f, face in enumerate(faces):
        first_row = len(out.rows)
        out.branch_sign.append({face: 1.0})
        own = table.nodes[face]
        if own.kind in taps.BLEND_KINDS:
            # a strip owns where |a - b| - radius < 0: two rows, a - b and b - a
            radius = per_design(recorded(own.radius, "radius", face))
            a, b = (names.index(c) for c in own.children)
            out.rows += [(f, a, 1.0, b, 1.0), (f, a, 1.0, b, 1.0)]
            out.sides += [torch.ones_like(radius), -torch.ones_like(radius)]
            out.offsets += [-radius, -radius]
            # a - b = radius: b wins past it
            out.paths += [(face, own.children[1]), (face, own.children[0])]
            out.relief += [-1, -1]
        below = 1.0  # sign of the branch below the node, in f_face units
        for node, child in taps.path_nodes(table, face):
            out.branch_sign[f][child] = below
            if node.kind in taps.FILLET_KINDS:
                at = taps.fillet_margins(table, node, face)
                if at.lost is None or at.unit is None:
                    for side_tap, beyond in at.sides.items():
                        out.seams[faces.index(beyond), f] = len(out.rows)
                        single(f, side_tap, -1.0, node.path)
                    single(f, at.margin, 1.0, node.path)
                    continue
                single(f, at.lost, 1.0, node.path)
                for r in range(first_row, len(out.rows)):
                    if not _inside(out.paths[r][0], at.unit):
                        out.relief[r] = names.index(at.margin)
                continue
            if node.kind in taps.LOFT_KINDS:  # a positive mix of both profiles, no row
                continue
            signs = {
                c: -1.0 if node.kind == "difference" and i > 0 else 1.0
                for i, c in enumerate(node.children)
            }
            below *= signs[child]
            if node.kind in taps.SELECT_KINDS:
                side = per_design(recorded(node.is_min, "is_min", node.path)) * 2 - 1
            else:
                is_min = node.kind in taps.MIN_KINDS | taps.BLEND_KINDS
                side = torch.full((designs,), 1.0 if is_min else -1.0)
            if node.kind in taps.BLEND_KINDS and node.radius is not None:
                offset = per_design(node.radius)
            else:
                offset = torch.zeros(designs, dtype=torch.float64)
            for c in node.children:
                if c != child:
                    mine, other = names.index(child), names.index(c)
                    out.rows.append((f, mine, signs[child], other, signs[c]))
                    out.sides.append(side)
                    out.offsets.append(offset)
                    out.paths.append((node.path, c))
                    out.relief.append(-1)
        out.sign.append(below)
    return out


def recorded(value: Tensor | None, what: str, path: str) -> Tensor:
    """A value the tap recorder stores for a node, with a clear error where it did not."""
    if value is None:
        raise RuntimeError(
            f"sharp mesher: the recorded node '{path}' has no {what}. The tap recorder "
            "(torchcad.compiler.taps) must store it for this node kind; please report this as a bug."
        )
    return value


def blend_subfaces(
    table: taps.NodeTable, faces: list[str]
) -> tuple[list[int], list[int], list[tuple[int, int, int]]]:
    """Blend sub-faces: (blend, fa, fb) for every plain face fa inside child a and fb inside child b; a
    two-profile loft's side is split the same way, by the faces of its start and end profiles.

    Args:
        table: The node table of one evaluation.
        faces: Face paths.

    Returns:
        The blends and loft sides, the plain faces, and the sub-faces.
    """
    split = taps.BLEND_KINDS | taps.LOFT_KINDS
    blends = [i for i, p in enumerate(faces) if table.nodes[p].kind in split]
    # a fillet node owns nothing, its round faces are plain faces
    whole = split | taps.FILLET_KINDS
    plain = [j for j, p in enumerate(faces) if table.nodes[p].kind not in whole]
    subs = []
    for i in blends:
        child_a, child_b = table.nodes[faces[i]].children
        in_a = [j for j in plain if _inside(faces[j], child_a)]
        in_b = [j for j in plain if _inside(faces[j], child_b)]
        subs += [(i, a, b) for a in in_a for b in in_b]
    return blends, plain, subs


# ---- field calls --------------------------------------------------------------------------------------------------


def check_clashes(faces: Faces, points: Tensor, values: Tensor) -> None:
    """Raise where an outside and an inside round edge of one fillet overlap on the surface.

    Args:
        faces: The face table.
        points: Points on the surface (N, 3).
        values: Tap values there (len(names), N).

    Raises:
        NotImplementedError: Naming the fillet and the place.
    """
    for tap in faces.clashes:
        worst, at = values[tap].max(dim=0)
        if float(worst) > CLASH:
            node = faces.names[tap].rpartition("/")[0]
            place = ", ".join(f"{x:.3g}" for x in points[at].tolist())
            raise NotImplementedError(
                f"feature_mesh: an outside and an inside round edge of fillet {node!r} overlap near ({place}), where "
                "no single face is the surface (e.g. a round upright edge that ends in a round foot). Leave one of the "
                "two edges sharp, make the radius smaller, or use prog.mesh."
            )


def recorded_taps(
    prog: CADProgram,
    faces: Faces,
    points: Tensor,
    design: Tensor,
    only: list[str] | None,
    margins: bool,
) -> dict[str, Tensor]:
    """Every tap of faces.names at points, each point for its own design, one field call: the body's built shape,
    recorded (with several designs on points padded per design).

    Args:
        prog: The program.
        faces: The face table.
        points: (N, 3).
        design: Design per point (N,).
        only: The taps to evaluate (taps.record), or None: all. The others read as zeros.
        margins: False: the taps that only a margin reads (Faces.margin_taps) are not evaluated and read as zeros.

    Returns:
        Tap path -> (N,) values.
    """
    one_row = faces.designs == 1 or len(points) == 0
    if one_row:
        table = points
    else:
        table, column = points_by_design(points, design, faces.designs)
    with taps.record(prog, only=only, margins=margins) as recorder:
        body = prog.get_shape(faces.body)(table)
    if only is not None or not margins:
        zeros = torch.zeros_like(body)
        for name in faces.taps:
            recorder.values.setdefault(name, zeros)
    at = (0,) if one_row else (design, column)
    return {name: recorder.values[name][at] for name in faces.taps}


def tap_values(
    prog: CADProgram, faces: Faces, points: Tensor, design: Tensor
) -> Tensor:
    """Every tap at points, one field call (see `recorded_taps`).

    Args:
        prog: The program.
        faces: The face table.
        points: (N, 3).
        design: Design per point (N,).

    Returns:
        (len(names), N) values.
    """
    found = recorded_taps(prog, faces, points, design, None, margins=True)
    return torch.stack(list(found.values()))[faces.tap_index]


def tap_rows(
    prog: CADProgram,
    faces: Faces,
    points: Tensor,
    coeff: Tensor,
    const: Tensor,
    design: Tensor,
) -> tuple[Tensor, Tensor, Tensor]:
    """The taps at points, and per point m the combination sum_t coeff[m, t] * tap_t + const[m] with its gradient.
    One forward, and one backward through the taps that a combination reads. None reads a tap that only a margin
    reads (Faces.margin_taps): these are not evaluated, their values are zeros. In a body with such taps (a fillet)
    this holds for every tap that no combination reads: the filleted value costs more than the faces.

    Args:
        prog: The program.
        faces: The face table.
        points: (M, 3).
        coeff: (M, len(names)).
        const: (M,).
        design: Design per point (M,).

    Returns:
        Tap values (len(names), M), combinations (M,) and their gradients (M, 3), detached.

    Raises:
        RuntimeError: A combination reads a tap of Faces.margin_taps.
    """
    with torch.enable_grad():
        points = points.detach().requires_grad_(True)
        read = [i for i, is_read in enumerate(coeff.any(dim=0).tolist()) if is_read]
        only = [faces.names[i] for i in read] if faces.margin_taps else None
        found = recorded_taps(prog, faces, points, design, only, margins=False)
        values = torch.stack([v.detach() for v in found.values()])[faces.tap_index]
        if len(points) == 0:
            return values, const, points.detach()
        if not faces.margin_taps.isdisjoint(read):
            names = [faces.names[i] for i in read if i in faces.margin_taps]
            raise RuntimeError(
                f"sharp mesher: an equation reads the margin taps {names}, which are not evaluated here. Please "
                "report this as a bug."
            )
        taps_read = torch.stack([found[faces.names[i]] for i in read])
        picked = (coeff[:, read] * taps_read.T).sum(dim=1) + const
        # + 0 * points: a tap that does not depend on the points has a zero gradient, not an error
        total = picked.sum() + 0 * points.sum()
        (gradient,) = torch.autograd.grad(total, points)
    return values, picked.detach(), gradient


def same_surface(
    prog: CADProgram,
    faces: Faces,
    points: Tensor,
    design: Tensor,
    tap_a: Tensor,
    tap_b: Tensor,
    sign: Tensor,
    point: Tensor,
) -> Tensor:
    """Whether two taps have the same normal (see SAME_NORMAL), one field call.

    Args:
        prog: The program.
        faces: The face table.
        points: (N, 3).
        design: Design per point (N,).
        tap_a: First tap of each entry (M,), index into faces.names.
        tap_b: Second tap (M,).
        sign: The product of their signs (M,).
        point: The entry's point (M,), index into points.

    Returns:
        (M,) bool.
    """
    n_points = len(points)
    key, inverse = torch.unique(
        torch.cat([tap_a, tap_b]) * n_points + torch.cat([point, point]),
        return_inverse=True,
    )
    coeff = torch.nn.functional.one_hot(key // n_points, len(faces.names)).to(
        points.dtype
    )
    at = key % n_points
    _, _, gradient = tap_rows(
        prog, faces, points[at], coeff, coeff.new_zeros(len(key)), design[at]
    )
    # + NORMAL_EPS: a vanishing tap gradient gives a zero normal, which never counts as the same surface
    normal = gradient / (gradient.norm(dim=-1, keepdim=True) + NORMAL_EPS)
    normal_a, normal_b = normal[inverse].chunk(2)
    return 1 - sign * (normal_a * normal_b).sum(-1) < SAME_NORMAL


def flush_ends(
    prog: CADProgram,
    faces: Faces,
    points: Tensor,
    values: Tensor,
    design: Tensor,
    margin: Tensor,
    grown: Tensor,
    gap: Tensor,
) -> Tensor:
    """The margins with one owner on the flat end of a round edge that coincident faces close: there only the rows of a
    grown face against the coincident faces count, without the relief (see the module docstring). Where a face is the
    surface already, nothing changes.

    Args:
        prog: The program.
        faces: The face table.
        points: (N, 3).
        values: Tap values at points (len(names), N).
        design: Design per point (N,).
        margin: Margins (count, N).
        grown: Whether a face has a margin of 0 only because it grows over the end (count, N) bool.
        gap: The rows without their relief (R, N).

    Returns:
        (count, N) margins.
    """
    # a fillet node and the profiles of a loft side own nothing, a split blend does (its sub-faces)
    split = {blend for blend, _, _ in faces.subs}
    present = margin < TIE
    present[[face for face in faces.blends if face not in split]] = False
    owned = (present & (margin < -TIE)).any(dim=0)
    point = ((grown.sum(dim=0) > 1) & ~owned).nonzero()[:, 0]
    if len(point) == 0:
        return margin
    # also against a face that is there without growing: at its edges its margin is about 0, so it is not `owned`
    pairs = grown[:, point].T[:, :, None] & present[:, point].T[:, None, :]
    entry, face_a, face_b = pairs.nonzero(as_tuple=True)
    point = point[entry]
    sign = faces.sign[face_a] * faces.sign[face_b]
    apart = (values[face_a, point] - sign * values[face_b, point]).abs()
    same = (face_a != face_b) & (apart < TIE)
    same &= same_surface(prog, faces, points, design, face_a, face_b, sign, point)
    face_a, face_b, point = face_a[same], face_b[same], point[same]
    against = torch.full_like(margin, -torch.inf)
    for a, b in torch.unique(torch.stack([face_a, face_b], 1), dim=0).tolist():
        row = _row_of(faces, a, b)
        at = point[(face_a == a) & (face_b == b)]
        if row >= 0 and faces.relief[row] >= 0:
            against[a, at] = torch.maximum(against[a, at], gap[row, at])
    return torch.where(against > -torch.inf, against, margin)


def margins(
    prog: CADProgram, faces: Faces, points: Tensor, values: Tensor, design: Tensor
) -> Tensor:
    """Every face's margin at points from the tap values there: < 0 where the face is the surface.

    Ties (see the module docstring) need normals: one more field call, for the tied entries only.

    Args:
        prog: The program.
        faces: The face table.
        points: (N, 3).
        values: Tap values at points (len(names), N).
        design: Design per point (N,).

    Returns:
        (count, N) margins.
    """
    n_points = len(points)
    mine = faces.mine_sign[:, None] * values[faces.mine]
    other = faces.other_sign[:, None] * values[faces.other]
    gap = faces.side[design].T * (mine - other) + faces.offset[design].T
    tie = ((mine - other).abs() < TIE) & (faces.other_sign != 0)[:, None]
    row, point = tie.nonzero(as_tuple=True)
    if len(row):
        signs = faces.mine_sign[row] * faces.other_sign[row]
        same = same_surface(
            prog, faces, points, design, faces.mine[row], faces.other[row], signs, point
        )
        gap[row[same], point[same]] = -FAR
    sharp = gap
    grows = bool((faces.relief >= 0).any())
    if grows:
        relief = values[faces.relief.clamp(min=0)]
        gap = torch.where(faces.relief[:, None] >= 0, torch.minimum(gap, relief), gap)

    def amax(rows: Tensor, gap: Tensor) -> Tensor:
        out = torch.full(
            (faces.count, n_points),
            -torch.inf,
            dtype=values.dtype,
            device=values.device,
        )
        return out.scatter_reduce(
            0, faces.face[rows][:, None].expand(-1, n_points), gap[rows], "amax"
        )

    every = torch.ones_like(faces.inner)
    out = amax(every, gap)
    if grows:
        grown = (out.abs() < TIE) & (amax(every, sharp) > TIE)
        out = flush_ends(prog, faces, points, values, design, out, grown, sharp)
    if not faces.blends:
        return out
    inner = amax(faces.inner, gap)
    sub_face = (faces.sub[:, 0] >= 0).nonzero()[:, 0]
    blend, face_a, face_b = faces.sub[sub_face].T
    out[sub_face] = torch.maximum(
        out[blend], torch.maximum(inner[face_a], inner[face_b])
    )
    out[torch.tensor(faces.blends, device=out.device)] = (
        torch.inf
    )  # a blend or a fillet node owns nothing: its sub-faces do
    return out


# ---- equations of edges and corners ---------------------------------------------------------------------------------


def _row_of(faces: Faces, a: int, b: int) -> int:
    """The row of plain face a whose zero set is where the label switches from a to b, -1 if none."""
    path = faces.names[b]
    for r, row in enumerate(faces.rows):
        if row[0] == a:
            other, node = faces.other_path[r], faces.node_path[r]
            if _inside(path, other) or path == node:
                return r
    return -1


def pair_row(faces: Faces, a: int, b: int) -> int:
    """The row whose zero set is the a|b boundary, as a row of face a (or of its blend), -1 if none.

    The row at the lowest node where a and b split: its sibling's subtree holds b, or b is the node itself (a blend
    strip). Two sub-faces of one blend: the crease row of a's (or b's) own faces; both differ (a crossing): -1. Two
    pairs of one loft side that differ in both faces meet where both profiles' creases coincide (aligned
    profiles): the start profile's crease row.

    Args:
        faces: The face table.
        a: Face index.
        b: Face index.

    Returns:
        Row index or -1.
    """
    sa, sb = faces.subs[a], faces.subs[b]
    if sa[0] >= 0 and sb[0] >= 0 and sa[0] == sb[0]:
        if sa[2] == sb[2] and sa[1] != sb[1]:
            return _row_of(faces, sa[1], sb[1])
        if sa[1] == sb[1] and sa[2] != sb[2]:
            return _row_of(faces, sa[2], sb[2])
        if sa[0] in faces.loft_sides:
            return _row_of(faces, sa[1], sb[1])
        return -1
    return _row_of(faces, sa[0] if sa[0] >= 0 else a, sb[0] if sb[0] >= 0 else b)


Equation = tuple[dict[int, float], int]


def combo_equations(
    faces: Faces, combo: list[int], substitute: bool = True
) -> list[Equation]:
    """The equations of an edge (two faces) or a corner (three): {tap index: coefficient} and the margin row it
    is (-1: a face, f = 0). A row's coefficients are at side +1: `equations` multiplies them by the row's side
    and adds its offset, per design.

    Edge a|b: f_a = 0 and a's row against b = 0, else b's row against a, else f_a = f_b = 0. Corner: f_a = 0 and
    a's rows against the other two, for the first base face a that has two distinct rows (a crease entering a
    blend strip: from the plain base both rows are the seam row), then the first that has both, else all f = 0.
    With substitute, a branch that a (or b) owns reads f_a (or f_b) times its sign in a row: smooth where the
    branch has kinks. Without, the row reads its two branch taps as they are (see `equations`: coplanar faces).

    With a tangent seam between two of the faces (Faces.seams): see seam_equations.

    Without substitute, two coincident faces and the round edge that ends on them: see flush_corner.

    Args:
        faces: The face table.
        combo: Two or three face indices.
        substitute: Read the faces' own fields for the branches they own.

    Returns:
        One equation per face of the combo.
    """

    def face(f: int) -> Equation:
        return {f: 1.0}, -1

    def row(r: int, a: int, b: int) -> Equation:
        _, mine, mine_sign, other, other_sign = faces.rows[r]
        coeff: dict[int, float] = {}
        for tap, sign in ((mine, mine_sign), (other, -other_sign)):
            path = faces.names[tap]
            for f in (a, b) if substitute else ():
                if path in faces.branch_sign[f]:
                    tap, sign = f, sign * faces.branch_sign[f][path]
                    break
            coeff[tap] = coeff.get(tap, 0.0) + sign
        return coeff, r

    def with_base(base: int, distinct: bool) -> list[Equation] | None:
        rest = [f for f in combo if f != base]
        rows = [pair_row(faces, base, f) for f in rest]
        if all(r >= 0 for r in rows) and (not distinct or rows[0] != rows[1]):
            return [face(base)] + [row(r, base, f) for r, f in zip(rows, rest)]
        return None

    if any((a, b) in faces.seams for a in combo for b in combo):
        return seam_equations(faces, combo)
    for distinct in [True, False] if len(combo) == 3 else [False]:
        for base in combo:
            if (out := with_base(base, distinct)) is not None:
                return out
    corner = None
    if len(combo) == 3 and not substitute:
        corner = flush_corner(faces, combo)
    return corner or [face(f) for f in combo]


def flush_corner(faces: Faces, combo: list[int]) -> list[Equation] | None:
    """The corner of two coincident faces and the round edge that ends on them (see the module docstring). f = 0 of the
    three has only rank 2, so the row of one face against the other replaces f = 0 of the other.

    Args:
        faces: The face table.
        combo: Three faces that no face has two rows against.

    Returns:
        {f_a = 0, the row of a against b on their branches = 0, f_round = 0}, None for other faces.
    """
    round_faces = {ball for _, ball in faces.seams}
    for ball in round_faces.intersection(combo):
        a, b = [f for f in combo if f != ball]
        r = pair_row(faces, a, b)
        if r >= 0 and faces.relief[r] >= 0:
            _, mine, mine_sign, other, other_sign = faces.rows[r]
            between = {mine: mine_sign, other: -other_sign}
            return [({a: 1.0}, -1), (between, r), ({ball: 1.0}, -1)]
    return None


def seam_equations(faces: Faces, combo: list[int]) -> list[Equation]:
    """The equations of an edge or a corner with a tangent seam (Faces.seams) between two of its faces: f = 0 of one
    of them (a face before a round edge before a corner ball), the seam row of every face joined to it by seams, and
    f = 0 of the others.

    Args:
        faces: The face table.
        combo: Two or three face indices.

    Returns:
        One equation per face of the combo.
    """

    def seam(a: int, b: int) -> int:
        return faces.seams.get((a, b), faces.seams.get((b, a), -1))

    # the first face of a seam is never the ball of another face in it
    base = next(
        a
        for a in combo
        if any((a, b) in faces.seams for b in combo)
        and not any((b, a) in faces.seams for b in combo)
    )
    out: list[Equation] = [({base: 1.0}, -1)]
    joined, rest = [base], [f for f in combo if f != base]
    for _ in range(len(rest)):
        for f in rest:
            rows = [seam(a, f) for a in joined if seam(a, f) >= 0]
            if f not in joined and rows:
                joined.append(f)
                out.append(({faces.rows[rows[0]][1]: 1.0}, rows[0]))
    return out + [({f: 1.0}, -1) for f in rest if f not in joined]


def equations(
    faces: Faces, which: Tensor, design: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Per point and slot of `which` its equation, built once per distinct face combination, then gathered; the
    rows' sides and offsets of the point's design.

    Each row also comes as its seam row: the same row on the two branch taps as they are (combo_equations
    without substitute). Where two faces are one surface (coplanar), f_a - f_b vanishes with its gradient, but the
    branches still differ past the end of a's coverage: the seam row is zero where both branches are the surface
    and grows where one ends, so its zero set's boundary is where the label switches (see extract.solve).

    Args:
        faces: The face table.
        which: Faces per point (N, 3), -1 for an unused slot.
        design: Design per point (N,).

    Returns:
        Coefficients over names (N, 3, len(names)), constants (N, 3), margin-row flags (N, 3), and the seam rows'
        coefficients (N, 3, len(names)), the faces' (f = 0) slots as in the coefficients. An unused slot is all
        zero.
    """
    combos, inverse = torch.unique(which, dim=0, return_inverse=True)
    n_names = len(faces.names)
    coeff = [[[0.0] * n_names for _ in range(3)] for _ in range(len(combos))]
    seam = [[[0.0] * n_names for _ in range(3)] for _ in range(len(combos))]
    row = [[-1] * 3 for _ in range(len(combos))]
    for combo_id, combo in enumerate(combos.tolist()):
        used = [f for f in combo if f >= 0]
        both = zip(combo_equations(faces, used), combo_equations(faces, used, False))
        for slot, ((eq, row_id), (raw, _)) in enumerate(both):
            for tap, value in eq.items():
                coeff[combo_id][slot][tap] = value
            for tap, value in raw.items():
                seam[combo_id][slot][tap] = value
            row[combo_id][slot] = row_id
    device = which.device
    coeff_t = torch.tensor(coeff, dtype=torch.float64, device=device).reshape(
        -1, 3, n_names
    )
    seam_t = torch.tensor(seam, dtype=torch.float64, device=device).reshape(
        -1, 3, n_names
    )
    row_t = torch.tensor(row, dtype=torch.long, device=device).reshape(-1, 3)[inverse]
    is_row = row_t >= 0
    # No select or blend rows in this table: nothing to gather.
    if faces.side.shape[-1] == 0:
        side = torch.ones(row_t.shape, dtype=torch.float64, device=device)
        const = torch.zeros(row_t.shape, dtype=torch.float64, device=device)
    else:
        at = (design[:, None].expand(-1, 3), row_t.clamp(min=0))
        side = torch.where(is_row, faces.side[at], 1.0)
        const = torch.where(is_row, faces.offset[at], 0.0)
    # + 0.0: a coefficient 0 times side -1 is -0.0, made +0.0 as a sum of +-1 terms gives it
    return (
        coeff_t[inverse] * side[..., None] + 0.0,
        const,
        is_row,
        seam_t[inverse] * side[..., None] + 0.0,
    )


# ---- slots: every body x design as one table --------------------------------------------------------------------


@dataclass
class Slots:
    """Every slot (body x design, design-major as the batched DMC) as one face table: global face first[s] + f
    is face f of slot s's body table. Keys, sorts and unions over global faces keep the slots apart.

    Attributes:
        bodies: The bodies, in body order.
        faces: Per body its face table.
        pairs: Per slot its (body, design) (host).
        first: Per slot its first global face, then the total (S + 1,) (host).
        count: Number of global faces.
        body: Per slot its body (S,).
        design: Per slot its design (S,).
        start: `first` on the device (S + 1,).
        slot: Per global face its slot (count,).
        local: Per global face its face in its body's table (count,).
        sign: Per global face (count,), as Faces.sign.
        sub: Per global face (count, 3), as Faces.sub in global ids.
        parent: Per global face (count,), as Faces.parent in global ids.
    """

    bodies: list[str | None]
    faces: list[Faces]
    pairs: list[tuple[int, int]]
    first: list[int]
    count: int
    body: Tensor
    design: Tensor
    start: Tensor
    slot: Tensor
    local: Tensor
    sign: Tensor
    sub: Tensor
    parent: Tensor

    def related(self, a: Tensor, b: Tensor) -> Tensor:
        """Per pair of global faces whether they are related (see Faces.related); faces of two slots are not.

        Args:
            a: Global faces (N,).
            b: Global faces (N,).

        Returns:
            (N,) bool.
        """
        same = self.slot[a] == self.slot[b]
        body = self.body[self.slot[a]]
        out = torch.zeros_like(same)
        for k, faces in enumerate(self.faces):
            la = self.local[a].clamp(max=faces.count - 1)
            lb = self.local[b].clamp(max=faces.count - 1)
            out = out | (same & (body == k) & faces.related[la, lb])
        return out

    def groups(self, slot: Tensor) -> list[tuple[Faces, Tensor, Tensor]]:
        """The points of each body: its table, their indices and their designs.

        Args:
            slot: Slot per point (N,).

        Returns:
            One entry per body that has points (one host sync per body with several bodies).
        """
        if len(self.faces) == 1:
            every = torch.arange(len(slot), device=slot.device)
            return [(self.faces[0], every, self.design[slot])]
        body = self.body[slot]
        out: list[tuple[Faces, Tensor, Tensor]] = []
        for k, faces in enumerate(self.faces):
            idx = (body == k).nonzero()[:, 0]
            if len(idx):
                out.append((faces, idx, self.design[slot[idx]]))
        return out


def build_slots(prog: CADProgram, bodies: list[str | None]) -> Slots:
    """The face tables of these bodies and their slots.

    Args:
        prog: The program.
        bodies: The bodies (None for a single-body program).

    Returns:
        The slots.
    """
    faces = [build_faces(prog, b) for b in bodies]
    device = prog.device
    pairs = design_major_pairs([f.designs for f in faces])
    first = [0]
    for k, _ in pairs:
        first.append(first[-1] + faces[k].count)
    tables = [faces[k] for k, _ in pairs]

    def cat(values: list[Tensor]) -> Tensor:
        return torch.cat(values).to(device)

    sub = [torch.where(f.sub >= 0, f.sub + first[s], -1) for s, f in enumerate(tables)]
    parent = [
        torch.where(f.parent >= 0, f.parent + first[s], -1)
        for s, f in enumerate(tables)
    ]
    count = first[-1]
    return Slots(
        bodies=list(bodies),
        faces=faces,
        pairs=pairs,
        first=first,
        count=count,
        body=torch.tensor([k for k, _ in pairs], dtype=torch.long, device=device),
        design=torch.tensor([d for _, d in pairs], dtype=torch.long, device=device),
        start=torch.tensor(first, dtype=torch.long, device=device),
        slot=torch.repeat_interleave(
            torch.arange(len(pairs), device=device),
            torch.tensor([f.count for f in tables], device=device),
        ),
        local=cat([torch.arange(f.count) for f in tables]),
        sign=cat([f.sign for f in tables]),
        sub=cat(sub).reshape(-1, 3),
        parent=cat(parent),
    )


def face_rows(
    prog: CADProgram, slots: Slots, points: Tensor, face: Tensor
) -> tuple[Tensor, Tensor]:
    """f_face and its gradient at points, as the face's own tap (no outward sign). One field call per body.

    Args:
        prog: The program.
        slots: The slots.
        points: (N, 3).
        face: Global face per point (N,), >= 0.

    Returns:
        Values (N,) and gradients (N, 3).
    """
    value, grad = points.new_zeros(len(points)), points.new_zeros(len(points), 3)
    for faces, idx, design in slots.groups(slots.slot[face]):
        coeff = torch.nn.functional.one_hot(slots.local[face[idx]], len(faces.names))
        coeff = coeff.to(points.dtype)
        _, value[idx], grad[idx] = tap_rows(
            prog, faces, points[idx], coeff, coeff.new_zeros(len(idx)), design
        )
    return value, grad


def face_margins(
    prog: CADProgram, slots: Slots, points: Tensor, face: Tensor
) -> Tensor:
    """The margin of each point's face there (see `margins`). One field call per body (+ one where siblings tie).

    Args:
        prog: The program.
        slots: The slots.
        points: (N, 3).
        face: Global face per point (N,), >= 0.

    Returns:
        (N,) margins.
    """
    out = points.new_zeros(len(points))
    for faces, idx, design in slots.groups(slots.slot[face]):
        points_of = points[idx]
        values = tap_values(prog, faces, points_of, design)
        every = margins(prog, faces, points_of, values, design)
        out[idx] = every[
            slots.local[face[idx]],
            torch.arange(len(points_of), device=points_of.device),
        ]
    return out
