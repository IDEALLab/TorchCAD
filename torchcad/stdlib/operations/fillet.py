"""fillet: round single edges with a rolling ball. An edge is named by the two faces that meet in it.

Faces: every round edge (corner) is a face of its own, for taps, margins and the feature mesher. Its name is the fillet
node and the faces it touches: "part|plate/top|plate/right". While taps are recorded, the fillet calls extra named nodes
that hold these fields and what the margins read (core.FilletTap).

Margins: let lo and hi be the value of the filleted shape with a face x moved away to -inf and to +inf (no node runs
again: Tree.evaluate). The value is x clamped to [lo, hi], so x is the surface where

    margin(x) = max(lo - x, x - hi) < 0

A ball (T) and a face it touches (S), or a corner ball (T) and a round edge that runs into it (S), have a tangent seam:
their difference is a double root there. The ball's side s_T (Ball.sides: distance to the seam, > 0 on the ball's side)
has a simple root. So lo and hi of S read S + min(s_T) instead of T, those of T leave S out, and T owns only where every
s_T > 0. An edge that does not exist has s_T < 0 everywhere: its face owns nothing.

Where an outside and an inside edge overlap (a round upright edge that ends in a round foot), the field is their mix and
no face owns the surface. The tap "clash" is > 0 there, and the feature mesher raises an error.
"""

import copy
import math
from dataclasses import replace
from itertools import combinations

import torch
from torch import Tensor

from torchcad.core import FilletTap, Shape, TapInfo, recording_taps
from torchcad.datum import reject_solid_bound_datums
from torchcad.loader import loadable_shape
from torchcad.stdlib.face_tree import (
    Ball,
    Tree,
    largest,
    record_tree,
    smallest,
)
from torchcad.stdlib.operations.blend_union import validate_positive
from torchcad.stdlib.operations.revolve import FAR_BELOW
from torchcad.utils import validate_tensor
from torchcad.utils.iteration import is_marking
from torchcad.utils.point_gradient import point_gradient

DATUM_POLICY = "propagate"
"""Geometry doesn't move (only the edges change): copy datums unchanged. Solid-bound datums are rejected, as in shell."""

# faces whose first ball position is exact (TapInfo.face)
FLAT_FACES = {"flat", "straight"}
# More Newton steps to the ball's center for curved faces (_newton_steps). A plane square to a cylinder needs none. A
# tilted one does: without them the surface is off by 2% of the radius at 30 degrees and 5% at 45 (radius = half of the
# cylinder's).
CURVED_STEPS = 2
# Newton steps from the ball's center to the sharp edge, to see if curved faces meet at all
EDGE_STEPS = 4
# step of the central differences for the normals of a face with a solver loop, relative to the radius
NORMAL_STEP = 0.01
# how far a solved ball center may be off, relative to the radius
SOLVED = 0.1
# two curved faces with a gap below this (relative to the radius) count as meeting
MEETS = 0.01
# two faces with sin^2(angle) below this (about 0.6 deg) are parallel: no edge
PARALLEL = 1e-4
# A ball changes the field by at most ROOM_SLOPE * min(depth below DEPTH, distance within REACH), all relative to the
# radius (_room). So the field is the sharp one away from the edge.
ROOM_SLOPE = 2.0
DEPTH = 2.0
REACH = 4.0
# the part of a margin that comes from round edges, where they change nothing
NO_LOSS = -1.0


@loadable_shape(raw_expr_args=("edges",))
def fillet(shape: Shape, edges: list[list[str]], radius: Tensor) -> Shape:
    """
    Round edges with a rolling ball: outside edges lose material, inside edges gain it.

    The ball touches both faces of the edge. Where three given edges meet in a corner of three faces, a ball that
    touches all three rounds the corner. An edge that does not exist at the current parameters changes nothing. An edge
    where the ball does not fit (the rim of a pin thinner than the radius) stays sharp. Neither is an error.

    More than a few radii away from the round edges, the field is that of the sharp shape.

    Args:
        shape: The shape.
        edges: Pairs of face names. A face name is a node path or an end of one that only this face has, e.g.
            [plate/top, boss_circle]. Every curve where the two faces meet is rounded. A node that is called twice
            (path p and p#2) is meant with all its calls: p/right names both.
        radius: [B, 1] radius of the ball.

    Returns:
        The shape with round edges.

    Raises:
        ValueError: If an edge is not a pair of two faces, radius is not positive, or (on the first call) a face
            name matches no face or several.
        NotImplementedError: On the first call, if an op between a face and `shape` has no rule for single faces
            (e.g. shell, blend_union, the sides of a revolve or a loft, another fillet).

    Example:
        >>> cube = box(size=torch.tensor([[1.0, 1.0, 1.0]]))
        >>> rounded = fillet(cube, edges=[["top", "right"]], radius=torch.tensor([[0.1]]))
    """
    _check_edges(edges)
    validate_tensor(radius, vec_size=1, name="radius")
    validate_positive(radius, [shape], "fillet", "edges", "radius")
    reject_solid_bound_datums(shape.datums, "fillet")

    if shape.name is None:
        shape = copy.copy(shape)
        shape.name = "shape"  # only named nodes are recorded

    def sdf_fn(p: Tensor) -> Tensor:
        """Evaluate the filleted shape: [B, N, 3] -> [B, N]"""
        tree = record_tree(shape, p)
        balls = _balls(tree, edges, radius)
        if recording_taps.get():
            _record_faces(tree, balls, p)
        return _round_edges(tree, balls)

    return Shape(
        sdf_fn,
        batch_size=shape.batch_size,
        plane=shape.plane,
        device=shape.device,
        datums=dict(shape.datums),
    )


def _check_edges(edges: list[list[str]]) -> None:
    """Raise a ValueError unless edges is a list of pairs of two different names."""
    example = "Example: edges: [[plate/top, plate/right]]"
    if not isinstance(edges, (list, tuple)) or not edges:
        raise ValueError(f"fillet requires a list of edges, got {edges!r}. {example}")
    for edge in edges:
        is_pair = isinstance(edge, (list, tuple)) and len(edge) == 2
        if not is_pair or not all(isinstance(face, str) for face in edge):
            raise ValueError(
                f"a fillet edge is a pair of face names, got {edge!r}. {example}"
            )
        if edge[0] == edge[1]:
            raise ValueError(
                f"a fillet edge needs two different faces, got {edge!r}. {example}"
            )


def _balls(tree: Tree, edges: list[list[str]], radius: Tensor) -> list[Ball]:
    """The balls of the round edges and corners at the recorded points.

    Args:
        tree: The recorded shape.
        edges: Pairs of face names.
        radius: [B, 1] radius of the ball.

    Returns:
        One Ball per edge and corner, sorted by their faces.
    """
    outside, inside = _ball_groups(tree, edges)
    names = {face for group in outside + inside for face in group}
    faces = {name: _Face(tree, name, radius) for name in sorted(names)}
    balls = []
    for group in sorted(outside + inside):
        side = 1.0 if group in outside else -1.0
        touched = [faces[name] for name in group]
        steps = _newton_steps(tree, touched)
        distance, sides = _ball_distance(tree.points, touched, side, radius, steps)
        touches = smallest(sides) > 0
        node = tree.meeting_node(group)
        room = _room(tree, group, node, side, radius)
        balls.append(Ball(group, side, distance, sides, touches, node, room))
    return balls


def _room(
    tree: Tree, faces: tuple[str, ...], node: str, side: float, radius: Tensor
) -> Tensor:
    """[B, N] how much a ball may change the field (Ball.room).

    It must not limit the round surface, only the field away from it. The surface lies at most a radius below the sharp
    one, where no face is further away than two radii. There the room is at least two radii.

    Args:
        tree: The recorded shape.
        faces: The faces the ball touches.
        node: Path of the node where they meet.
        side: 1.0 or -1.0 (Ball.side).
        radius: [B, 1] radius of the ball.
    """
    height = side * tree.lift(node, tree.value(node))
    below = DEPTH * radius + height
    distances = [tree.lift(face, tree.value(face)).abs() for face in faces]
    within = REACH * radius - largest(distances)
    return ROOM_SLOPE * torch.minimum(below, within).clamp(min=0)


def _round_edges(tree: Tree, balls: list[Ball]) -> Tensor:
    """[B, N] the field of the recorded shape with round edges."""
    sharp = tree.value(tree.top)
    cuts = [ball for ball in balls if ball.side > 0]
    fills = [ball for ball in balls if ball.side < 0]
    # Cuts only raise the field, fills only lower it: no edge undoes another.
    cut, filled = tree.evaluate({}, cuts), tree.evaluate({}, fills)
    if not fills:
        return cut
    if not cuts:
        return filled
    # The clamp changes nothing (filled <= sharp <= cut). It gives the compiler a tight bound.
    return torch.clamp(cut + (filled - sharp), min=filled, max=cut)


def _ball_groups(
    tree: Tree, edges: list[list[str]]
) -> tuple[list[tuple[str, ...]], list[tuple[str, ...]]]:
    """The faces each ball touches: two per edge, three per corner where three edges of one kind meet.

    Args:
        tree: The recorded shape.
        edges: Pairs of face names.

    Returns:
        (groups of outside edges and corners, groups of inside edges and corners), as face paths.
    """
    outside: list[tuple[str, ...]] = []
    inside: list[tuple[str, ...]] = []
    for edge in edges:
        for first, second in tree.edges(*edge):
            if first == second:
                raise ValueError(
                    f"a fillet edge needs two different faces, but {edge!r} names {first!r} twice"
                )
            tree.check_path(first)
            tree.check_path(second)
            pairs = outside if tree.is_outside_edge(first, second) else inside
            if (first, second) not in pairs:
                pairs.append((first, second))
    for pairs in (outside, inside):
        names = sorted({face for pair in pairs for face in pair})
        pairs += [
            corner
            for corner in combinations(names, 3)
            if all(pair in pairs for pair in combinations(corner, 2))
        ]
    return outside, inside


class _Face:
    """One face of the recorded shape, turned so that its distance grows out of the solid."""

    def __init__(self, tree: Tree, name: str, radius: Tensor) -> None:
        self.name = name
        self.sign = tree.sign(name)
        info = tree.nodes[name].shape.tap_info
        self.is_flat = info is not None and info.face in FLAT_FACES
        self.field = tree.face_field(name)
        self.step = NORMAL_STEP * radius.detach()
        # The compiler has no tangents through a solver loop. The eager field must use the same normals.
        # A loop of a node above counts too: a primitive may compute all its faces in one solve.
        self.has_loop = any(
            node.has_loop for node in [tree.nodes[name], *tree.ancestors(name)]
        )
        self.reads_grad = tree.value(name).requires_grad
        # distance and normal at the points of the call
        self.here = self.at(tree.points.expand(len(radius), -1, -1))

    def at(self, points: Tensor) -> tuple[Tensor, Tensor]:
        """Distance to the face and its unit normal.

        Args:
            points: [B, N, 3] points.

        Returns:
            (distance [B, N], normal [B, N, 3]).
        """
        # eager autograd does not run in inference mode
        no_autograd = torch.is_inference_mode_enabled() and not is_marking()
        if self.has_loop or no_autograd:
            value = self.field(points)
            slope = _central_differences(self.field, points, self.step)
        else:
            needs_grad = points.requires_grad or self.reads_grad
            keep_graph = torch.is_grad_enabled() and needs_grad
            value, slope = point_gradient(self.field, points, keep_graph)
        length = slope.norm(dim=-1).clamp(min=1e-6)
        return self.sign * value / length, self.sign * slope / length[..., None]


def _central_differences(field, points: Tensor, step: Tensor) -> Tensor:
    """Gradient of a field by central differences.

    Args:
        field: [B, N, 3] -> [B, N].
        points: [B, N, 3] points.
        step: [B, 1] half the distance between the two samples per axis.

    Returns:
        [B, N, 3] gradient.
    """
    slopes = []
    for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)):
        shift = step[..., None] * points.new_tensor(axis)  # [B, 1, 3]
        slopes.append((field(points + shift) - field(points - shift)) / (2 * step))
    return torch.stack(slopes, dim=-1)


def _newton_steps(tree: Tree, faces: list[_Face]) -> int:
    """Newton steps after the first one: 0 if the first one is exact for every two of the faces (both flat, or a plane
    square to a cylinder), else CURVED_STEPS. Known from the structure, the same for all parameter values."""
    for pair in combinations(faces, 2):
        flat = [face.name for face in pair if face.is_flat]
        curved = [face.name for face in pair if not face.is_flat]
        if len(curved) == 2:
            return CURVED_STEPS
        if curved and not tree.is_square_cut(flat[0], curved[0]):
            return CURVED_STEPS
    return 0


def _ball_distance(
    points: Tensor, faces: list[_Face], side: float, radius: Tensor, steps: int
) -> tuple[Tensor, list[Tensor]]:
    """Distance to the ball that touches the faces from inside the solid (side -1.0: from outside).

    The center lies where all distances are -radius. For flat faces one linear solve gives it. For curved faces this
    is the first Newton step, and more follow. The center is checked if it may be wrong: after more steps, and inside a
    cylinder (one thinner than the ball has its center past the axis).

    Args:
        points: [B, N, 3] points.
        faces: Two or three faces.
        side: 1.0 or -1.0.
        radius: [B, 1] radius of the ball.
        steps: Newton steps after the first one.

    Returns:
        (distance [B, N], per face [B, N] the point's distance to the plane through the ball's center and its other
        contact points, > 0 on this face's side. The ball is the surface where all are > 0. -radius where there is no
        ball or no edge).
    """
    distances = [side * face.here[0] for face in faces]
    normals = [side * face.here[1] for face in faces]
    duals, solvable = _dual_vectors(normals)
    offset = _combine([d + radius for d in distances], duals)  # center to point

    inside_cylinder = any(not face.is_flat and side * face.sign > 0 for face in faces)
    if steps > 0 or inside_cylinder:
        center = points - offset
        for _ in range(steps):
            distances, normals = _faces_at(faces, side, center)
            duals, _ = _dual_vectors(normals)
            move = -_combine([d + radius for d in distances], duals)
            if len(faces) == 2:
                # along the edge: to the center closest to the point
                along = torch.linalg.cross(normals[0], normals[1])
                along = along / along.norm(dim=-1, keepdim=True).clamp(min=1e-6)
                move = move + along * _dot(along, points - center)[..., None]
            center = center + move
        distances, normals = _faces_at(faces, side, center)
        duals, solvable = _dual_vectors(normals)
        solved = _all_below([d + radius for d in distances], SOLVED * radius)
        solvable = solvable & solved
        if steps > 0:  # else they are a plane and a cylinder across it, which meet
            solvable = solvable & _faces_meet(faces, side, center, duals, radius)
        offset = points - center

    sides = []
    for dual in duals:
        length = dual.norm(dim=-1).clamp(min=1e-6)
        sides.append(torch.where(solvable, _dot(offset, dual) / length, -radius))
    return offset.norm(dim=-1) - radius, sides


def _faces_at(
    faces: list[_Face], side: float, points: Tensor
) -> tuple[list[Tensor], list[Tensor]]:
    """Distances [B, N] and unit normals [B, N, 3] of the faces at points, times side."""
    states = [face.at(points) for face in faces]
    return [side * d for d, _ in states], [side * n for _, n in states]


@torch.no_grad()
def _faces_meet(
    faces: list[_Face], side: float, center: Tensor, duals: list[Tensor], radius: Tensor
) -> Tensor:
    """[B, N] bool: the faces cross next to the ball. Curved faces that only come close have a ball but no edge.

    Args:
        faces: The faces.
        side: 1.0 or -1.0.
        center: [B, N, 3] center of the ball.
        duals: Dual vectors of the normals at the center.
        radius: [B, 1] radius of the ball.
    """
    edge = center + radius[..., None] * sum(duals)
    for _ in range(EDGE_STEPS - 1):
        distances, normals = _faces_at(faces, side, edge)
        duals, _ = _dual_vectors(normals)
        edge = edge - _combine(distances, duals)
    distances, _ = _faces_at(faces, side, edge)
    return _all_below(distances, MEETS * radius)


def _dual_vectors(normals: list[Tensor]) -> tuple[list[Tensor], Tensor]:
    """Per normal the vector with product 1 with it and 0 with the others, in the span of the normals.

    Args:
        normals: Two or three unit normals, [B, N, 3].

    Returns:
        (dual vectors, bool [B, N]: False where the normals are too close to parallel to solve for them).
    """
    if len(normals) == 2:
        a, b = normals
        cosine = _dot(a, b)
        size = 1 - cosine * cosine
        scaled = [a - cosine[..., None] * b, b - cosine[..., None] * a]
        solvable = size > PARALLEL
    else:
        a, b, c = normals
        cross = torch.linalg.cross
        scaled = [cross(b, c), cross(c, a), cross(a, b)]
        size = _dot(a, scaled[0])
        solvable = size.abs() > PARALLEL
    size = torch.where(solvable, size, torch.ones_like(size))
    return [vector / size[..., None] for vector in scaled], solvable


def _all_below(values: list[Tensor], limit: Tensor) -> Tensor:
    """[B, N] bool: every |value| [B, N] is below limit [B, 1]."""
    out = values[0].abs() < limit
    for value in values[1:]:
        out = out & (value.abs() < limit)
    return out


def _combine(weights: list[Tensor], vectors: list[Tensor]) -> Tensor:
    """Sum of weight [B, N] * vector [B, N, 3]."""
    total = weights[0][..., None] * vectors[0]
    for weight, vector in zip(weights[1:], vectors[1:]):
        total = total + weight[..., None] * vector
    return total


def _dot(a: Tensor, b: Tensor) -> Tensor:
    """[B, N, 3] . [B, N, 3] -> [B, N]"""
    return (a * b).sum(dim=-1)


# ---- faces and margins for taps ----


def _record_faces(tree: Tree, balls: list[Ball], points: Tensor) -> None:
    """Call the round faces, and what the margins read, as named nodes (see the module docstring).

    Args:
        tree: The recorded shape.
        balls: Its round edges and corners.
        points: The points the fillet received.
    """

    def call(tap: FilletTap, field) -> None:
        """One named node. Its field runs only if the recorder asks for the node."""
        short = [face.partition("/")[2].replace("/", ":") for face in tap.faces]
        name = "|".join(short)
        if tap.role != "face":
            name += f"~{tap.role}"
        if tap.touch is not None:
            name += f"~{short[tap.faces.index(tap.touch)]}"
        is_face = tap.role == "face"
        info = TapInfo(
            face="fillet" if is_face else None,
            kind=None if is_face else "fillet_margin",
            fillet=tap,
        )
        batch_size = len(tree.value(tree.top))
        node = Shape(field, batch_size=batch_size, name=name, tap_info=info)
        node(points)

    for ball in balls:
        call(FilletTap("face", ball.faces), lambda p, b=ball: b.side * b.distance)
        for face, side in zip(ball.faces, ball.sides):
            beyond = tuple(other for other in ball.faces if other != face)
            tap = FilletTap("side", ball.faces, face, beyond)
            call(tap, lambda p, s=side: s)
        call(
            FilletTap("margin", ball.faces),
            lambda p, b=ball: _ball_margin(tree, balls, b),
        )
    if len({ball.side for ball in balls}) == 2:
        call(FilletTap("clash", ()), lambda p: _clash(tree, balls))
    for unit in tree.units():
        call(
            FilletTap("margin", (unit,)),
            lambda p, u=unit: _unit_margin(tree, balls, u),
        )
        call(FilletTap("lost", (unit,)), lambda p, u=unit: _unit_loss(tree, balls, u))


def _seen_from(balls: list[Ball], faces: tuple[str, ...], value: Tensor) -> list[Ball]:
    """The balls as the margin of a face or ball reads them (see the module docstring).

    Args:
        balls: All balls.
        faces: The face, or the faces the ball touches. The ball itself and the round edges that run into it are
            left out.
        value: [B, N] its field, > 0 outside. Read instead of a ball that touches it: plus how far inside the seam.
    """
    out = []
    for ball in balls:
        if set(ball.faces) <= set(faces):
            continue
        if set(ball.faces) > set(faces):
            distance = ball.side * value + smallest(ball.sides)
            ball = replace(ball, distance=distance, touches=None)
        out.append(ball)
    return out


def _unit_range(tree: Tree, balls: list[Ball], unit: str) -> tuple:
    """(lo, hi): the top value with a unit moved away to -inf and to +inf, [B, N] each or +-math.inf."""
    away = tree.sign(unit) * math.inf
    return (
        tree.evaluate({unit: -away}, balls),
        tree.evaluate({unit: away}, balls),
    )


def _unit_margin(tree: Tree, balls: list[Ball], unit: str) -> Tensor:
    """[B, N] max(lo - x, x - hi) of a face of the sharp shape."""
    value = tree.lift(unit, tree.value(unit))
    lo, hi = _unit_range(tree, _seen_from(balls, (unit,), value), unit)
    return _outside_range(value, lo, hi)


def _unit_loss(tree: Tree, balls: list[Ball], unit: str) -> Tensor:
    """[B, N] _unit_margin where round edges move lo or hi, else NO_LOSS."""
    value = tree.lift(unit, tree.value(unit))
    sharp = _unit_range(tree, [], unit)
    rounded = _unit_range(tree, _seen_from(balls, (unit,), value), unit)
    out = torch.full_like(value, NO_LOSS)
    for before, after, sign in zip(sharp, rounded, (1.0, -1.0)):
        if isinstance(after, Tensor):
            loss = torch.where(after != before, sign * (after - value), NO_LOSS)
            out = torch.maximum(out, loss)
    return out


def _ball_margin(tree: Tree, balls: list[Ball], ball: Ball) -> Tensor:
    """[B, N] max(lo - x, x - hi) of a round edge or corner, without its sides (they are taps of their own)."""
    value = ball.side * ball.distance
    others = _seen_from(balls, ball.faces, value)
    # the faces it touches do not count against it
    gone = {face: -ball.side * tree.sign(face) * math.inf for face in ball.faces}
    without = tree.evaluate(gone, others)
    everywhere = replace(ball, distance=math.inf, touches=None, room=math.inf)
    alone = tree.evaluate(gone, [*others, everywhere])
    lo, hi = (without, alone) if ball.side > 0 else (alone, without)
    return _outside_range(value, lo, hi)


def _clash(tree: Tree, balls: list[Ball]) -> Tensor:
    """[B, N] how much an outside and an inside edge both change the field at a point: the smaller of the two, minus
    the distance to the surface (another shape may cover the place where they overlap)."""
    sharp = tree.value(tree.top)
    cut = tree.evaluate({}, [ball for ball in balls if ball.side > 0])
    filled = tree.evaluate({}, [ball for ball in balls if ball.side < 0])
    overlap = torch.minimum(cut - sharp, sharp - filled)
    return overlap - (cut + (filled - sharp)).abs()


def _outside_range(value: Tensor, lo: Tensor | float, hi: Tensor | float) -> Tensor:
    """[B, N] max(lo - value, value - hi). An infinite end does not count."""
    out = torch.full_like(value, -FAR_BELOW)
    if isinstance(lo, Tensor):
        out = torch.maximum(out, lo - value)
    if isinstance(hi, Tensor):
        out = torch.maximum(out, value - hi)
    return out
