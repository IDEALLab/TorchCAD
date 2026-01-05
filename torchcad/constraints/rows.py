"""The constraint types and their rows. Private to torchcad.constraints: declare them in the YAML.

A constraint names faces (face references, see face.resolve), maybe a target, and has one method:

    residual(prog) -> Residual        prog with the params as they are now

Equalities should be 0 and inequalities should be <= 0. Each type's docstring gives its row layout,
which is a public contract (docs/content/constraint_decisions.md).
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from torchcad.compiler import taps
from torchcad.constraints import Residual
from torchcad.constraints.face import (
    ON_FACE,
    SHOWS,
    Face,
    exposed_seeds,
    face,
    follow,
    normal,
    seed_spacing,
)
from torchcad.constraints.pair import FEASIBLE, SignedGap, signed_gap
from torchcad.utils.autodiff import value_and_gradient_graph

AXIS_PICK_SCALE = 1e9  # tangent_frame rounds the local normal to 1 / AXIS_PICK_SCALE: rounding noise cannot pick its axis
DEEP = 1e6  # floor of a margin: a face with no edge (its body's whole surface, a sphere) has margin -inf, and a
# solver's active-row mask would make 0 x inf = NaN of it


@dataclass
class Touch:
    """Flat face `face_a` lies against flat face `face_b`, normals opposite (as NX Touch, Inventor Mate).

    equalities    [gap, turn_1, turn_2]   gap: as in Distance; turn: how far n_b is from -n_a, see turn_rows
    inequalities  [exists]                <= 0 when some part of each face is the surface, see exists

    The faces' planes touch. The faces need not overlap: they may lie side by side, as in CAD tools.
    """

    face_a: str
    face_b: str

    def residual(self, prog) -> Residual:
        return flush(prog, self, "Touch", facing=-1.0)


@dataclass
class Align:
    """Flat face `face_a` lies in the plane of flat face `face_b`, normals the same (as NX Align, Inventor Flush).

    equalities    [gap, turn_1, turn_2]   turn: how far n_b is from +n_a
    inequalities  [exists]

    Example: the tops of two boxes in one plane, side by side.
    """

    face_a: str
    face_b: str

    def residual(self, prog) -> Residual:
        return flush(prog, self, "Align", facing=1.0)


def flush(prog, constraint, name: str, facing: float) -> Residual:
    """Touch (facing -1) or Align (facing +1): gap 0 and n_b = facing * n_a.

    gap: a's field at b's centroid (plane_contact_gap). Once flush, every point of b has the same gap, so this is the
    min gap there, and the row has no kink at the solution.
    """
    a, b = faces_of_kind(prog, constraint, name)
    value, x_a, gap, x_b, n_a, n_b = plane_contact(a, b)
    turn = turn_rows(n_a, -facing * n_b, a)  # 0 when -facing * n_b = -n_a
    return two_faces(a, b, torch.cat([gap[:, None], turn], dim=-1), value, [x_a, x_b])


def two_faces(
    a: Face, b: Face, equalities: Tensor, exists_row: Tensor, points: list
) -> Residual:
    """The Residual of a constraint on faces a and b whose one inequality is exists_row (B,)."""
    return Residual(equalities, exists_row[:, None], points, [a.path, b.path])


def plane_contact(a: Face, b: Face) -> tuple[Tensor, ...]:
    """Flat faces a and b in plane contact: exists, a's centroid, the gap (plane_contact_gap), b's centroid and both
    normals there (the same everywhere on a flat face)."""
    value, x_a, _ = exists(a, b)
    gap, x_b = plane_contact_gap(a, b)
    points = x_b[:, None]  # on face b
    return value, x_a, gap, x_b, normal(a, points)[:, 0], normal(b, points)[:, 0]


def two_axes(prog, a: Face, b: Face) -> tuple[Tensor, ...]:
    """Axial faces a and b: exists, both centroids, both axis directions and the offset between the axes at the
    midpoint of the centroids (axis_offset), fixed on both parts, no pick."""
    value, x_a, x_b = exists(a, b)
    c_a, d_a = world_axis(prog, a, x_a)
    c_b, d_b = world_axis(prog, b, x_b)
    off = axis_offset(c_a, d_a, c_b, d_b, (centroid(a) + centroid(b)) / 2, a)
    return value, x_a, x_b, d_a, d_b, off


@dataclass
class Parallel:
    """Faces `face_a` and `face_b` are parallel: their directions (a flat face's normal, an axial face's axis) are
    parallel, facing each other or the same way. The faces may be apart.

    flat-flat, axial-axial:  equalities [tilt_1, tilt_2]   see tilt_rows: 0 when d_b = +d_a or -d_a
    flat-axial:              equalities [d . n]            the axis lies parallel to the plane (1 row: it may turn in it)
    inequalities  [exists]   <= 0 when some part of each face is the surface, see exists
    """

    face_a: str
    face_b: str

    def residual(self, prog) -> Residual:
        a, b = faces_of_kind(prog, self, "Parallel", DIRECTED)
        value, x_a, x_b = exists(a, b)
        d_a, d_b = direction(prog, a, x_a), direction(prog, b, x_b)
        if a.kind == b.kind:
            rows = tilt_rows(d_a, d_b, a)
        else:
            rows = (d_a * d_b).sum(-1)[:, None]
        return two_faces(a, b, rows, value, [x_a, x_b])


@dataclass
class Distance:
    """Faces `face_a` and `face_b` are `distance` apart.

    flat-flat: the planes are parallel and `distance` apart, facing each other or the same way. No `to`.
        equalities    [gap - distance, tilt_1, tilt_2]   gap: signed, along a's outward normal, from a's plane to b's
                      centroid (plane_contact_gap): < 0 behind a's plane (a penetration), so distance < 0 is a press
        inequalities  [exists]   <= 0 when some part of each face is the surface (flat faces count as unbounded planes)
    Any other pair needs `to`: "axis" (to an axial face's axis, as CAD's center distance) or "closest" (to its surface).
    to="axis", flat-axial: the axis lies parallel to the plane, `distance` from it, along the plane's outward normal.
        equalities    [s - distance, axis . n]   s: signed distance from the plane to the axis at the anchor
    to="axis", axial-axial: the axes are parallel and `distance` apart. For distance 0 use Coaxial.
        equalities    [|off| - distance, tilt_1, tilt_2]   off: from axis a to axis b at the anchor, across axis a
    to="axis" inequalities  [exists], as flat-flat
        The anchor is the axial face's centroid on its axis (axial-axial: the midpoint of both), fixed on the parts.
    to="closest", any pair with a face that is not flat: the closest pair of points of the faces where they show
    (pair.py; a flat face is unbounded), as CAD's minimum distance. No rows on the normals.
        equalities    [gap - distance]   gap: signed (pair.signed_gap), |p - q| apart, the depth (< 0) in overlap
        inequalities  [at_contact]   <= 0 when each face is the surface at the gap's points (no search of its own)
    """

    face_a: str
    face_b: str
    distance: float
    to: str | None = None

    def residual(self, prog) -> Residual:
        a, b = face(prog, self.face_a), face(prog, self.face_b)
        kinds = {a.kind, b.kind}
        if kinds == {"flat"}:
            if self.to is not None:
                raise ValueError(
                    "Distance between two flat faces takes no `to`: the gap is the same everywhere."
                )
            return self.between_planes(a, b)
        if self.to not in ("axis", "closest"):
            raise ValueError(
                'Distance with a face that is not flat needs to="axis" (to its axis) or to="closest" (to its surface).'
            )
        if self.to == "closest":
            return self.closest(a, b)
        if not kinds <= {"flat", "axial"}:
            raise ValueError(
                f'Distance to="axis" needs flat or axial faces ({KIND_HINT["axial"]}); use to="closest".'
            )
        if kinds == {"axial"}:
            return self.between_axes(prog, a, b)
        return self.plane_to_axis(prog, a, b)

    def between_planes(self, a: Face, b: Face) -> Residual:
        # once parallel, the gap is the same everywhere
        value, x_a, gap, x_b, n_a, n_b = plane_contact(a, b)
        rows = torch.cat(
            [(gap - self.distance)[:, None], tilt_rows(n_a, n_b, a)], dim=-1
        )
        return two_faces(a, b, rows, value, [x_a, x_b])

    def plane_to_axis(self, prog, a: Face, b: Face) -> Residual:
        value, x_a, x_b = exists(a, b)
        (plane, x_plane), (round_, x_round) = sorted(
            [(a, x_a), (b, x_b)], key=lambda pair: pair[0].kind != "flat"
        )
        c, d = world_axis(prog, round_, x_round)
        anchor = on_axis(
            c, d, centroid(round_)
        )  # the axis where the axial face is: fixed on its part, no pick
        n = normal(plane, x_plane[:, None])[:, 0]
        s = plane.plain(anchor[:, None])[
            :, 0
        ]  # signed distance from the plane: both bodies' motion enters the slope
        rows = torch.stack([s - self.distance, (d * n).sum(-1)], dim=-1)
        return two_faces(a, b, rows, value, [x_a, x_b, anchor.detach()])

    def between_axes(self, prog, a: Face, b: Face) -> Residual:
        value, x_a, x_b, d_a, d_b, off = two_axes(prog, a, b)
        length = safe_norm(off)  # finite slope at 0 (but use Coaxial there)
        rows = torch.cat(
            [(length - self.distance)[:, None], tilt_rows(d_a, d_b, a)], dim=-1
        )
        return two_faces(a, b, rows, value, [x_a, x_b])

    def closest(self, a: Face, b: Face) -> Residual:
        gap = signed_gap(a, b)
        rows = (gap.value - self.distance)[:, None]
        return two_faces(a, b, rows, at_contact(a, b, gap), [gap.p, gap.q])


def world_axis(prog, f: Face, like: Tensor) -> tuple[Tensor, Tensor]:
    """The axial face's declared axis in the world: a point and a unit direction, (B, 3) each, in like's dtype."""
    c, d = taps.face_axis(prog, f.path)
    return c.to(like.dtype), d.to(like.dtype)


def on_axis(c: Tensor, d: Tensor, x: Tensor) -> Tensor:
    """The foot of points x (B, 3) on the axis through c along unit d. (B, 3)"""
    return c + ((x - c) * d).sum(-1, keepdim=True) * d


def axis_offset(
    c_a: Tensor, d_a: Tensor, c_b: Tensor, d_b: Tensor, anchor: Tensor, f: Face
) -> Tensor:
    """From axis a to axis b where they pass the anchor, in a tangent frame across axis a (of face f): 2 numbers (B, 2)."""
    step = on_axis(c_b, d_b, anchor) - on_axis(c_a, d_a, anchor)
    t1, t2 = tangent_frame(d_a, f)
    return torch.stack([(step * t1).sum(-1), (step * t2).sum(-1)], dim=-1)


@dataclass
class Angle:
    """Faces `face_a` and `face_b` are `degrees` apart. The faces may be apart.

    about None: undirected (as NX 3D Angle), one row for each pair of face kinds:
        flat-flat     between the normals, 0 to 180
        axial-axial   between the axes as lines (an axis has no sign), 0 to 90
        flat-axial    between the axis and the plane, 0 to 90: 0 when the axis lies parallel to the plane
    At the ends (flat-flat 0, 180, axial-axial 0, flat-axial 90) the faces are exactly parallel, which takes away 2
    turns, but this is 1 row: LM can wander there from far away (seen at flat-axial 90). Use Parallel (or Touch) at
    flat-flat and axial-axial 0. Undirected 90 raises: use Perpendicular.
    about "x", "y" or "z": flat-flat only. An axis of face_a's body, turning with it. Directed, -180 to 180 (as NX
    Orient Angle): the right-hand turn about the axis from n_a to n_b, with both normals projected into the plane across
    the axis. The row is the wrapped difference, so 179 and -179 are 2 apart. No direction where a normal is along the
    axis.

    equalities    [angle - degrees]   in degrees
    inequalities  [exists]            <= 0 when some part of each face is the surface, see exists
    """

    face_a: str
    face_b: str
    degrees: float
    about: str | None = None

    def __post_init__(self):
        if self.about is None and self.degrees == 90.0:
            raise ValueError(
                "angle 90 without `about`: use type perpendicular (flat-axial needs its 2 rows)."
            )
        if self.about not in (None, "x", "y", "z"):
            raise ValueError(
                f'angle `about` is "x", "y" or "z" (an axis of face_a\'s body), not {self.about!r}.'
            )

    def residual(self, prog) -> Residual:
        if self.about is not None:
            a, b = faces_of_kind(prog, self, "Angle about an axis")
        else:
            a, b = faces_of_kind(prog, self, "Angle", DIRECTED)
        value, x_a, x_b = exists(a, b)
        d_a, d_b = direction(prog, a, x_a), direction(prog, b, x_b)
        if self.about is None:
            sine = safe_norm(torch.cross(d_a, d_b, dim=-1))
            cosine = (d_a * d_b).sum(-1)
            if a.kind == b.kind == "flat":
                angle = torch.atan2(sine, cosine)
            elif a.kind == b.kind:
                angle = torch.atan2(sine, cosine.abs())
            else:
                angle = torch.atan2(
                    cosine.abs(), sine
                )  # to the plane: 90 minus the angle to its normal
            row = torch.rad2deg(angle) - self.degrees
        else:
            angle = turn_about(body_axis(a, self.about), d_a, d_b)
            off = angle - torch.deg2rad(torch.tensor(self.degrees, dtype=angle.dtype))
            row = torch.rad2deg(
                torch.atan2(torch.sin(off), torch.cos(off))
            )  # wrapped to -180 .. 180
        return two_faces(a, b, row[:, None], value, [x_a, x_b])


@dataclass
class Perpendicular:
    """Faces `face_a` and `face_b` are perpendicular: their directions (a flat face's normal, an axial face's axis) are
    at 90 degrees. The faces may be apart.

    flat-flat, axial-axial:  equalities [d_a . d_b]          1 row: b may still turn about d_a
    flat-axial:              equalities [tilt_1, tilt_2]     the axis along the normal, see tilt_rows (2 rows)
    inequalities  [exists]   <= 0 when some part of each face is the surface, see exists
    """

    face_a: str
    face_b: str

    def residual(self, prog) -> Residual:
        a, b = faces_of_kind(prog, self, "Perpendicular", DIRECTED)
        value, x_a, x_b = exists(a, b)
        d_a, d_b = direction(prog, a, x_a), direction(prog, b, x_b)
        if a.kind == b.kind:
            rows = (d_a * d_b).sum(-1)[:, None]
        else:
            rows = tilt_rows(d_a, d_b, a)
        return two_faces(a, b, rows, value, [x_a, x_b])


def direction(prog, f: Face, x: Tensor) -> Tensor:
    """A flat face's unit normal at x (B, 3), or an axial face's declared axis direction (no sign). (B, 3)"""
    if f.kind == "flat":
        return normal(f, x[:, None])[:, 0]
    return world_axis(prog, f, x)[1]


def safe_norm(v: Tensor) -> Tensor:
    """|v| over the last dim, with a finite slope at 0. (B,)"""
    return v.pow(2).sum(-1).clamp_min(1e-24).sqrt()


def body_axis(f: Face, name: str) -> Tensor:
    """Axis "x", "y" or "z" of the face's body frame (the root of its subtree), in world directions. (B, 3)

    world -> local is local = M world + offset, so the local axis k is column k of M^-1. Keeps the graph to the pose.
    """
    column = torch.linalg.inv(f.to_local.matrix)[..., "xyz".index(name)]
    return column / column.norm(dim=-1, keepdim=True)


@dataclass
class Coaxial:
    """Axial faces `face_a` and `face_b` share their axis (a pin in a hole). They may be apart along it.

    equalities    [tilt_1, tilt_2, off_1, off_2]   tilt: the axis directions as in Parallel (axes have no sign);
                                                    off: where the axes pass the anchor, across axis a
    inequalities  [exists]                          <= 0 when some part of each face is the surface, see exists

    The axes are declared by the faces' nodes and mapped to the world (taps.face_axis), not fitted. The anchor is
    the midpoint of the two exists points: near the faces, so the lever arms are short. 4 rows, rank 4.
    """

    face_a: str
    face_b: str

    def residual(self, prog) -> Residual:
        a, b = faces_of_kind(prog, self, "Coaxial", ("axial",))
        value, x_a, x_b, d_a, d_b, off = two_axes(prog, a, b)
        rows = torch.cat([tilt_rows(d_a, d_b, a), off], dim=-1)
        return two_faces(a, b, rows, value, [x_a, x_b])


@dataclass
class Tangent:
    """Faces `face_a` and `face_b` touch with their normals opposite at the contact (as CAD tangency), no overlap.

    flat-axial:    equalities [gap, (n_a + n_b) . d]   d: the axial face's axis. A cylinder or cone lies along a line;
                                                        a rim touching the plane is not tangent (the row is not 0)
    axial-axial:   equalities [gap, tilt_1, tilt_2]    the axes parallel (see tilt_rows): line contact
    flat-axial inequalities [side, at_contact]         side: -plain of the flat face at the axis, <= 0 when the axis is
                                                        in front of the plane (a flat face is unbounded: beside its
                                                        body the axial face could touch the plane from behind)
    axial-axial inequalities [at_contact]              <= 0 when each face is the surface at the gap's points
    with a freeform face: equalities [gap, turn_1, turn_2]   normals opposite at the contact (turn_rows, as Touch):
                                                        point contact. A rim or a corner is not tangent (the turn
                                                        is not 0), nor is touching a plane from behind (normals the
                                                        same way, pi)
                          inequalities [at_contact]

    gap: the signed gap (pair.signed_gap): 0 touches, < 0 overlaps. n: the faces' unit normals at its points. Two flat
    faces: use Touch. Why these rows: constraint_decisions.md (Tangent).
    """

    face_a: str
    face_b: str

    def residual(self, prog) -> Residual:
        a, b = face(prog, self.face_a), face(prog, self.face_b)
        if a.kind == b.kind == "flat":
            raise ValueError(
                "Tangent between two flat faces: use Touch (the planes lie against each other)."
            )
        gap = signed_gap(a, b)
        inequalities = at_contact(a, b, gap)[:, None]
        if "freeform" in (a.kind, b.kind):
            n_a, n_b = (
                normal(a, gap.p.detach()[:, None])[:, 0],
                normal(b, gap.q.detach()[:, None])[:, 0],
            )
            rows = turn_rows(n_a, n_b, a)
        elif a.kind == b.kind:
            d_a, d_b = world_axis(prog, a, gap.p)[1], world_axis(prog, b, gap.q)[1]
            rows = tilt_rows(d_a, d_b, a)
        else:
            (flat, axial), on = (
                ((b, a), gap.p) if a.kind == "axial" else ((a, b), gap.q)
            )
            c, d = world_axis(prog, axial, on)
            n_a, n_b = normal(a, gap.p[:, None])[:, 0], normal(b, gap.q[:, None])[:, 0]
            rows = ((n_a + n_b) * d).sum(-1)[:, None]
            side = -flat.plain(
                on_axis(c, d, on)[:, None]
            )  # the axis in front of the plane
            inequalities = torch.cat([side, inequalities], -1)
        equalities = torch.cat([gap.value[:, None], rows], dim=-1)
        return Residual(equalities, inequalities, [gap.p, gap.q], [a.path, b.path])


@dataclass
class Gap:
    """The gap between faces `face_a` and `face_b` is at least `minimum` and/or at most `maximum` (clearance).

    flat-flat:            equalities [turn_1, turn_2]   parallel, normals opposite (as Touch); the gap is then the
                                                        same everywhere: a's field at b's centroid
                                                        (plane_contact_gap)
    with a face not flat: no equalities                 the gap is the signed gap (pair.signed_gap), its smallest value
    inequalities  [minimum - gap] and/or [gap - maximum], then [exists] (flat-flat) or [at_contact] (at the gap's
                  points, no search of its own)

    The gap is signed: < 0 overlaps, so a negative range is a press fit. The largest gap between faces that are not
    both flat (where they face each other) is not measured yet: such a maximum raises.
    """

    face_a: str
    face_b: str
    minimum: float | None = None
    maximum: float | None = None

    def __post_init__(self):
        if self.minimum is None and self.maximum is None:
            raise ValueError(
                "gap needs `minimum`, `maximum` or both, e.g. {type: gap, face_a: ..., face_b: ..., minimum: 0.1}."
            )
        if (
            self.minimum is not None
            and self.maximum is not None
            and self.minimum > self.maximum
        ):
            raise ValueError(
                f"gap minimum {self.minimum} is above its maximum {self.maximum}."
            )

    def residual(self, prog) -> Residual:
        a, b = face(prog, self.face_a), face(prog, self.face_b)
        if a.kind == b.kind == "flat":
            # the turn rows make the faces parallel: the gap is the same everywhere
            value, x_a, gap, x_b, n_a, n_b = plane_contact(a, b)
            equalities, shown = turn_rows(n_a, n_b, a), [x_a, x_b]
        else:
            if self.maximum is not None:
                raise NotImplementedError(
                    "Gap maximum with a face that is not flat is not measured yet (the largest gap where the faces "
                    "face each other). Use minimum, or Distance."
                )
            signed = signed_gap(a, b)
            value = at_contact(a, b, signed)
            gap, equalities, shown = (
                signed.value,
                value.new_zeros(len(value), 0),
                [signed.p, signed.q],
            )
        bounds = []
        if self.minimum is not None:
            bounds.append(self.minimum - gap)
        if self.maximum is not None:
            bounds.append(gap - self.maximum)
        return Residual(
            equalities, torch.stack([*bounds, value], dim=-1), shown, [a.path, b.path]
        )


@dataclass
class Seat:
    """A part seated on three walls, 3-2-1, as a fixture locates it (3DCS Step Plane move). `walls` and `faces` are
    (primary, secondary, tertiary) flat faces: the walls of a fixed body, the faces of the part, which moves.

    primary:    plane contact, Touch's rows      [gap, turn_1, turn_2]        3 DOF
    secondary:  line contact                     [edge gap, turn about n]     2 DOF
    tertiary:   point contact                    [corner gap]                 1 DOF
    inequalities  [exists] for each pair

    edge gap: line_contact_gap. corner gap: plane_gap (lowest). turn about n: turn_about from -n_wall to n_face about
    the primary wall's normal n. Why not three Touches: constraint_decisions.md (Seat).
    """

    walls: tuple
    faces: tuple

    def __post_init__(self):
        self.walls, self.faces = tuple(self.walls), tuple(self.faces)
        if len(self.walls) != 3 or len(self.faces) != 3:
            raise ValueError(
                "seat needs 3 `walls` and 3 `faces`: [primary, secondary, tertiary]."
            )

    def residual(self, prog) -> Residual:
        parts = [face(prog, f) for f in self.faces]
        if len({f.path.split("/")[0] for f in parts}) != 1:
            raise ValueError(
                f"Seat's faces must all be faces of the part (one body): {self.faces}."
            )
        primary = Touch(self.walls[0], self.faces[0]).residual(prog)
        walls = [face(prog, w) for w in self.walls]
        pairs = list(zip(walls[1:], parts[1:]))
        for (a, b), w, f in zip(pairs, self.walls[1:], self.faces[1:]):
            if a.kind != "flat" or b.kind != "flat":
                raise ValueError(
                    f"Seat needs flat faces ({KIND_HINT['flat']}): {w} is {a.kind}, {f} is {b.kind}."
                )
        across = normal(parts[0], primary.points[1][:, None])[
            :, 0
        ]  # the part's primary normal: fixed on the part
        (wall_s, face_s), (wall_t, face_t) = pairs
        gap_s, q_s = line_contact_gap(wall_s, face_s, across)
        gap_t, q_t = plane_gap(wall_t, face_t, lowest=True)
        gaps, points = [gap_s, gap_t], [q_s, q_t]
        shown = [exists(a, b)[0] for a, b in pairs]
        n = normal(walls[0], primary.points[0][:, None])[:, 0]
        (a, b), q = pairs[0], points[0]
        turn = turn_about(
            n, -normal(a, q[:, None])[:, 0], normal(b, q[:, None])[:, 0]
        )  # flat: same normal everywhere
        equalities = torch.cat(
            [primary.equalities, torch.stack([gaps[0], turn, gaps[1]], dim=-1)], dim=-1
        )
        inequalities = torch.cat(
            [primary.inequalities, torch.stack(shown, dim=-1)], dim=-1
        )
        paths = [f.path for f in (*walls, *parts)]
        return Residual(equalities, inequalities, [*primary.points, *points], paths)


def turn_about(n: Tensor, u: Tensor, v: Tensor) -> Tensor:
    """The right-hand turn about unit n from u to v (B, 3), both projected across n, in radians (B,): 0 when
    aligned, +-pi when opposite, so opposite is no solution."""
    u, v = u - (u * n).sum(-1, keepdim=True) * n, v - (v * n).sum(-1, keepdim=True) * n
    return torch.atan2((n * torch.cross(u, v, dim=-1)).sum(-1), (u * v).sum(-1))


DIRECTED = (
    "flat",
    "axial",
)  # face kinds with a direction: a flat face's normal, an axial face's axis
KIND_HINT = {
    "flat": "a box face, an extrude cap (start, end), an extruded rectangle edge, a revolve's annulus",
    "axial": "a circle under an extrude (its side), a revolve's cylinders, cones and tori",
    "freeform": "a sphere, formula3d, neural3d, bezier_surface or CST wing (its whole surface), the side of an "
    "extruded formula2d, neural2d, bezier_halfplane or CST airfoil",
}


def faces_of_kind(
    prog, constraint, name: str, kinds: tuple[str, ...] = ("flat",)
) -> tuple[Face, Face]:
    """The constraint's two faces, which must be of one of `kinds`. Raises a ValueError that says what would work."""
    a, b = face(prog, constraint.face_a), face(prog, constraint.face_b)
    for f in (a, b):
        if f.kind not in kinds:
            hint = " or ".join(f"{kind} ({KIND_HINT[kind]})" for kind in kinds)
            raise ValueError(
                f"{name} needs faces that are {hint}; {f.path!r} is {f.kind}."
            )
    return a, b


def tilt_rows(n_a: Tensor, n_b: Tensor, f: Face) -> Tensor:
    """n_b in a tangent frame of n_a (face f's), 2 rows (B, 2): 0 when n_b = +n_a or -n_a (parallel either way).
    Length = sin."""
    t1, t2 = tangent_frame(n_a, f)
    return torch.stack([(n_b * t1).sum(-1), (n_b * t2).sum(-1)], dim=-1)


def turn_rows(n_a: Tensor, n_b: Tensor, f: Face) -> Tensor:
    """The turn that takes n_b to -n_a, as 2 rows (B, 2): angle (radians) times direction in a tangent frame of n_a.

    s = n_b in the tangent frame (2 numbers), c = n_a . n_b, angle = atan2(|s|, -c): 0 when opposed, pi when the
    same. Near 0 the rows are s. They grow up to pi, so the cost has no flat part (the 3D form of the 2D angle).
    Written as s * angle / |s|: at exactly opposed normals (s = 0, the solution) the factor is its limit 1 / -c, so the
    rows keep their slope there (a solver needs it). Exactly the same direction (s = 0, c > 0) has no direction: rows
    [pi, 0] there, without gradient.
    """
    t1, t2 = tangent_frame(n_a, f)
    s = torch.stack([(n_b * t1).sum(-1), (n_b * t2).sum(-1)], dim=-1)
    c = (n_a * n_b).sum(-1)
    length = s.norm(dim=-1)
    some = length > 0
    safe = torch.where(some, length, torch.ones_like(length))
    factor = torch.where(some, torch.atan2(length, -c) / safe, 1 / -c.clamp(max=-1e-12))
    same = ~some & (c > 0)
    return torch.where(
        same[:, None],
        torch.tensor([torch.pi, 0.0], dtype=s.dtype, device=s.device),
        s * factor[:, None],
    )


def tangent_frame(n: Tensor, f: Face) -> tuple[Tensor, Tensor]:
    """Two unit vectors (B, 3) perpendicular to the unit normals n (B, 3) and to each other: t1, t2 = n x t1.

    t1 starts from the axis of face f's own frame (its root's) least aligned with n, so it is never close to parallel.
    Picked in that frame, so the pick turns with f's part and does not switch while the part moves (a pick in the
    world's axes would, where two of n's components tie).
    """
    to_local = f.to_local.matrix.to(n.dtype).expand(len(n), 3, 3)  # world -> local
    local = (to_local @ n.detach()[..., None])[..., 0]
    local = local / local.norm(dim=-1, keepdim=True)
    k = (
        (local.abs() * AXIS_PICK_SCALE).round().argmin(dim=-1)
    )  # a box face's normal ties two axes at 0: rounded, the first wins
    axis = torch.linalg.inv(to_local)[
        torch.arange(len(n), device=n.device), :, k
    ]  # local axis k in the world
    t1 = axis - (axis * n).sum(-1, keepdim=True) * n
    t1 = t1 / t1.norm(dim=-1, keepdim=True)
    return t1, torch.cross(n, t1, dim=-1)


def foot(f: Face, world: Tensor) -> Tensor:
    """The closest points of the face's own zero set to world points (B, N, 3). Keeps the graph to the params."""
    return world - f.plain(world)[..., None] * normal(f, world)


def exists(a: Face, b: Face) -> tuple[Tensor, Tensor, Tensor]:
    """Whether some part of each face is the surface: the worse of the two faces' best exposures. (B,)

    Each face's best exposure is the min of its sharp exposure over its seeds (best_exposure), the quantity the row
    reports. Returns the value and both faces' centroids (B, 3), detached: points fixed on the parts, for a flat
    face's normal (the same everywhere) and for plots.
    """
    value = torch.maximum(best_exposure(a), best_exposure(b))
    return value, centroid(a).detach(), centroid(b).detach()


def best_exposure(f: Face) -> Tensor:
    """The min of f's sharp exposure over its seeds, which move with its part (part_seeds), found in its root's frame:
    a rigid move does not change it (slope 0). It keeps its slope to the other params. (B,)"""
    local, _ = local_part_seeds(f)
    # as foot: the normal by autograd, with the graph to the params. One copy per design, with the seeds' slope
    # (follow)
    x = local.expand(f.designs(local), -1, -1)
    value, gradient = value_and_gradient_graph(f.plain_local, x)
    if value.shape != x.shape[:-1]:  # a field batched other than its root says
        x = local.expand(*value.shape, 3)
        value, gradient = value_and_gradient_graph(f.plain_local, x)
    feet = x - value[..., None] * gradient / gradient.norm(dim=-1, keepdim=True)
    return f.margin_local(feet).clamp(min=-DEEP).amin(dim=-1)


def part_seeds(f: Face) -> tuple[Tensor, Tensor]:
    """f's seeds, fixed on its part: snapped once in its root's frame (as seeds), carried to the world with the graph
    to the pose (B, M, 3). And which of them reached the part of f that shows (B, M), told in that frame, so the same
    seeds in every pose. A min over them is continuous in the pose."""
    local, good = local_part_seeds(f)
    return f.to_local.inverse().apply(local), good


def local_part_seeds(f: Face) -> tuple[Tensor, Tensor]:
    """part_seeds in f's root's frame (B, M, 3), and which of them show (B, M), told in that frame. The seeds keep
    their face's slope to its params (follow)."""
    local = follow(f, exposed_seeds(f))
    return local, shown(f, local)


def shown(f: Face, local: Tensor) -> Tensor:
    """Which of f's seeds `local` (B, M, 3) in its root's frame reached the part of f that shows (B, M)."""
    with torch.no_grad():
        good = (f.plain_local(local).abs() <= ON_FACE * seed_spacing(f.bounds)) & (
            f.margin_local(local) <= SHOWS
        )
    good = good.expand(local.shape[:-1])
    return good | ~good.any(
        dim=-1, keepdim=True
    )  # none shows (a buried face): all of them, exists says so


def mean(values: Tensor, good: Tensor) -> Tensor:
    """The mean of values (B, M, ...) over the good ones (B, M)."""
    weights = good.to(values.dtype).reshape(*good.shape, *[1] * (values.dim() - 2))
    return (values * weights).sum(1) / weights.sum(1)


def plane_contact_gap(a: Face, b: Face) -> tuple[Tensor, Tensor]:
    """The gap from flat face a's plane to flat face b in plane contact: a's field at b's centroid (the mean over b's
    part_seeds). For rows that also make the faces parallel: there every point of b has the same gap, so this is the
    min gap, and the row has no kink at the solution (the min over the seeds would, as they all tie there). Away from
    it, the min gap is at least this less R sin(tilt), R the farthest seed from the centroid. Returns the gap (B,) and
    the centroid (B, 3), detached."""
    point = centroid(b)
    return a.plain(point[:, None])[:, 0], point.detach()


def line_contact_gap(a: Face, b: Face, across: Tensor) -> tuple[Tensor, Tensor]:
    """The gap from flat face a's plane to flat face b in line contact along one of b's two edges across `across`
    (B, 3), a direction fixed on b's part. Each edge is read at one point fixed on the part, b's centroid moved along
    `across` to its farthest seed either way, and the lower of the two is kept. Once that edge is parallel to a, the
    whole edge has this gap: no kink at the solution. Returns the gap (B,) and the point (B, 3), detached."""
    local, good = local_part_seeds(b)
    to_local = b.to_local.matrix.detach().to(local.dtype).expand(len(across), 3, 3)
    n = normal(b, centroid(b).detach()[:, None])[
        :, 0
    ].detach()  # b's normal: the same everywhere on a flat face
    n, e = [
        (to_local @ v[..., None])[..., 0] for v in (n, across.detach())
    ]  # in b's root's frame: fixed on the part
    n = n / n.norm(dim=-1, keepdim=True)
    e = e - (e * n).sum(-1, keepdim=True) * n
    e = e / e.norm(dim=-1, keepdim=True)
    s = (local * e[:, None]).sum(-1)  # each seed along e
    middle = mean(local, good)
    s_middle = (middle * e).sum(-1)
    lowest = torch.where(good, s, torch.inf).amin(-1)
    highest = torch.where(good, s, -torch.inf).amax(-1)
    ends = torch.stack(
        [
            middle + (lowest - s_middle)[:, None] * e,
            middle + (highest - s_middle)[:, None] * e,
        ],
        dim=1,
    )
    world = b.to_local.inverse().apply(ends)
    gaps = a.plain(world)
    k = gaps.detach().argmin(dim=-1)
    rows = torch.arange(len(k), device=k.device)
    return gaps[rows, k], world[rows, k].detach()


def plane_gap(a: Face, b: Face, lowest: bool) -> tuple[Tensor, Tensor]:
    """Flat face a's field over flat face b's seeds (part_seeds), its min (lowest) or max: the gap from a's plane to b
    where b comes closest (or goes farthest). The pick is the quantity reported, over seeds fixed on b's part, so the
    gap is continuous in both poses (a kink where two seeds tie). Returns the gap (B,) and that seed (B, 3), detached."""
    world, good = part_seeds(b)
    values = a.plain(world)
    k = torch.where(good, values if lowest else -values, torch.inf).argmin(dim=-1)
    rows = torch.arange(len(k), device=k.device)
    return values[rows, k], world[rows, k].detach()


def centroid(f: Face) -> Tensor:
    """The mean of f's seeds that show, fixed on its part, in the world with the graph to its pose. (B, 3)"""
    return mean(*part_seeds(f))


def at_contact(a: Face, b: Face, gap: SignedGap) -> Tensor:
    """Whether each face is the surface where it counts, the worse of the two faces. (B,),
    detached: a check, no slope.

    A face that is not flat: its sharp margin at the foot from the gap's point (p on a, q on b), less the pair
    search's tolerance (FEASIBLE h: a point it accepts on the face reads <= 0). No search: the gap's pair search found
    the points. A flat face: its best exposure anywhere (best_exposure), as exists. It is an unbounded plane in the pair
    search and in CAD: a part may touch its plane beside it.
    No slope: on an edge (a rim, or the end of a line contact) the margin is 0, so a solver would keep the row and its
    slope would hold the contact on that edge. As exists, the row reports a face that is not there, it does not move
    the part.
    """
    tolerance = FEASIBLE * gap.closest.pair.h
    return torch.maximum(
        where_it_counts(a, gap.p, tolerance), where_it_counts(b, gap.q, tolerance)
    ).detach()


def where_it_counts(f: Face, point: Tensor, tolerance) -> Tensor:
    """f's margin where it counts: anywhere for a flat face, at the foot from point (B, 3) less tolerance for any
    other. (B,)"""
    if f.kind == "flat":
        return best_exposure(f)
    return f.margin(foot(f, point.detach()[:, None]))[:, 0].clamp(min=-DEEP) - tolerance
