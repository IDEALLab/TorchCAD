"""fillet: round single edges with a rolling ball. An edge is named by the two faces that meet in it.

Faces: every round edge (corner) is a face of its own, for taps, margins and the feature mesher. Its name is the fillet
node and the faces it touches: "part[plate/right,plate/top]". While taps are recorded, the fillet calls extra named nodes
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
from collections.abc import Callable
from dataclasses import replace
from functools import cache, cached_property
from itertools import combinations
from typing import Any

import torch
from torch import Tensor

from torchcad.core import FilletTap, Shape, TapInfo, recording_taps
from torchcad.datum import reject_solid_bound_datums
from torchcad.loader import LoadContext, loadable_shape
from torchcad.stdlib.face_tree import (
    Ball,
    Tree,
    is_inside,
    largest,
    record_tree,
    smallest,
)
from torchcad.stdlib.operations.blend_union import validate_positive
from torchcad.stdlib.operations.revolve import FAR_BELOW
from torchcad.utils import validate_tensor
from torchcad.utils.iteration import is_marking
from torchcad.utils.point_gradient import point_gradient
from torchcad.utils.utils import tensorify_shape_def

DATUM_POLICY = "propagate"
"""Geometry doesn't move (only the edges change): copy datums unchanged. Solid-bound datums are rejected, as in shell."""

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
# Two faces of the two bodies that look at each other (cosine of their normals below OPPOSITE), with a gap below
# TOUCHING * radius: the bodies touch there. The gap of two bodies that touch is only zero up to rounding.
OPPOSITE = -0.999
TOUCHING = 1e-3
# A ball changes the field by at most ROOM_SLOPE * min(depth below DEPTH, distance within REACH), all relative to the
# radius (_room). So the field is the sharp one away from the edge.
ROOM_SLOPE = 2.0
DEPTH = 2.0
REACH = 4.0
# the part of a margin that comes from round edges, where they change nothing
NO_LOSS = -1.0


def _load_groups(groups: Any, ctx: LoadContext) -> Any:
    """The groups of a shape def, with radii that are numbers as [B, 1] tensors."""
    if not isinstance(groups, list):
        return groups  # fillet raises the error
    return [
        tensorify_shape_def(group, ctx.batch_size, ctx.device)
        if isinstance(group, dict)
        else group
        for group in groups
    ]


@loadable_shape(raw_expr_args=("edges",), deserialize_args={"groups": _load_groups})
def fillet(
    shape: Shape,
    edges: list[list[str]] | None = None,
    radius: Tensor | None = None,
    groups: list[dict[str, Any]] | None = None,
) -> Shape:
    """
    Round edges with a rolling ball: outside edges lose material, inside edges gain it.

    The ball touches both faces of the edge. Where three given edges meet in a corner of three faces, a ball that
    touches all three rounds the corner. An edge that does not exist at the current parameters changes nothing. An edge
    where the ball does not fit (the rim of a pin thinner than the radius) stays sharp. Neither is an error.

    For more than one radius, give `groups` instead of `edges` and `radius`. Every group has its own ball. Where three
    round edges meet in a corner, they must be in one group: a corner between different radii is not supported.

    More than a few radii away from the round edges, the field is that of the sharp shape. Where two bodies touch or
    overlap next to a round edge, it is also better than the sharp one inside: their hidden faces do not count.

    Args:
        shape: The shape.
        edges: Pairs of face names. A face name is a node path or an end of one that only this face has, e.g.
            [plate/top, boss_circle]. Every curve where the two faces meet is rounded. A node that is called twice
            (path p and p#2) is meant with all its calls: p/right names both.
        radius: [B, 1] radius of the ball.
        groups: Instead of edges and radius: a list of {"edges": ..., "radius": ...}, one per radius.

    Returns:
        The shape with round edges.

    Raises:
        ValueError: If an edge is not a pair of two faces, radius is not positive, or (on the first call) a face
            name matches no face or several, an edge is in two groups, or three edges of different groups meet in a
            corner.
        NotImplementedError: On the first call, if an op between a face and `shape` has no rule for single faces
            (e.g. shell, blend_union, the sides of a revolve or a loft, another fillet).

    Example:
        >>> cube = box(size=torch.tensor([[1.0, 1.0, 1.0]]))
        >>> rounded = fillet(cube, edges=[["top", "right"]], radius=torch.tensor([[0.1]]))
    """
    rounds = _rounds(edges, radius, groups)
    for group_edges, group_radius in rounds:
        _check_edges(group_edges)
        validate_tensor(group_radius, vec_size=1, name="radius")
        validate_positive(group_radius, [shape], "fillet", "edges", "radius")
    reject_solid_bound_datums(shape.datums, "fillet")

    if shape.name is None:
        shape = copy.copy(shape)
        shape.name = "shape"  # only named nodes are recorded

    def sdf_fn(p: Tensor) -> Tensor:
        """Evaluate the filleted shape: [B, N, 3] -> [B, N]"""
        tree = record_tree(shape, p)
        if recording_taps.get():
            return _record_faces(tree, rounds, p)
        return _round_edges(tree, _balls(tree, rounds))

    return Shape(
        sdf_fn,
        batch_size=shape.batch_size,
        plane=shape.plane,
        device=shape.device,
        datums=dict(shape.datums),
    )


Rounds = list[tuple[list[list[str]], Tensor]]
"""The edges to round: (pairs of face names, [B, 1] radius of their ball) per group."""


def _rounds(
    edges: list[list[str]] | None, radius: Tensor | None, groups: Any
) -> Rounds:
    """The groups of a fillet from either form of its arguments. Raise a ValueError unless exactly one is given."""
    example = "Example: groups: [{edges: [[plate/top, plate/right]], radius: 0.1}]"
    if groups is None:
        if edges is None or radius is None:
            raise ValueError("fillet requires edges and radius, or groups")
        return [(edges, radius)]
    if edges is not None or radius is not None:
        raise ValueError("fillet takes edges and radius, or groups, not both")
    if not isinstance(groups, (list, tuple)) or not groups:
        raise ValueError(f"fillet requires a list of groups, got {groups!r}. {example}")
    for group in groups:
        if not isinstance(group, dict) or set(group) != {"edges", "radius"}:
            raise ValueError(
                f"a fillet group has edges and a radius, got {group!r}. {example}"
            )
    return [(group["edges"], group["radius"]) for group in groups]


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


def _balls(tree: Tree, rounds: Rounds) -> list[Ball]:
    """The balls of the round edges and corners at the recorded points.

    Args:
        tree: The recorded shape.
        rounds: The edges to round, per group.

    Returns:
        One Ball per edge and corner, sorted by their faces.
    """
    faces: _Faces = {}
    return _with_bounds(tree, _unbounded_balls(tree, rounds, faces), faces)


def _unbounded_balls(tree: Tree, rounds: Rounds, faces: "_Faces") -> list[Ball]:
    """The balls without what bounds them (Ball.room, Ball.limits): enough for the round faces and their seams.

    Args:
        tree: The recorded shape.
        rounds: The edges to round, per group.
        faces: Group -> name -> face. The touched faces are added.

    Returns:
        One Ball per edge and corner, sorted by their faces.
    """
    balls: list[Ball] = []
    touched = _ball_groups(tree, [edges for edges, _ in rounds])
    for index, ((_, radius), kinds) in enumerate(zip(rounds, touched)):
        own = faces.setdefault(index, {})
        for ball in _group_balls(tree, kinds, radius, own):
            balls.append(replace(ball, radius=radius, group=index))
    return sorted(balls, key=lambda ball: ball.faces)


def _group_balls(
    tree: Tree, kinds: "_Kinds", radius: Tensor, faces: "dict[str, _Face]"
) -> list[Ball]:
    """The balls of one group, without bounds.

    Args:
        tree: The recorded shape.
        kinds: The faces each ball of the group touches (_ball_groups).
        radius: [B, 1] radius of the ball.
        faces: Name -> face of this group. The touched faces are added.

    Returns:
        One Ball per edge and corner, sorted by their faces.
    """
    outside, inside = kinds
    for name in sorted({face for group in outside + inside for face in group}):
        faces[name] = _Face(tree, name, radius)
    balls = []
    for group in sorted(outside + inside):
        side = 1.0 if group in outside else -1.0
        touched = [faces[name] for name in group]
        pin = any(not face.is_flat and side * face.sign > 0 for face in touched)
        if tree.are_square(group) and not pin:
            distance, sides = _square_ball_distance(tree, group, side, radius)
        elif all(face.gradient is not None for face in touched):
            distance, sides = _flat_ball_distance(touched, side, radius)
        else:
            steps = _newton_steps(tree, touched)
            distance, sides = _ball_distance(tree.points, touched, side, radius, steps)
        touches = smallest(sides) > 0
        node = tree.meeting_node(group)
        balls.append(Ball(group, side, distance, sides, touches, node, math.inf))
    return balls


def _with_bounds(tree: Tree, balls: list[Ball], all_faces: "_Faces") -> list[Ball]:
    """The balls with Ball.room and Ball.limits.

    Args:
        tree: The recorded shape.
        balls: The balls of _unbounded_balls.
        all_faces: Group -> name -> face. The faces that end a ball are added, as far as needed.
    """
    out = []
    for ball in balls:
        radius, faces = ball.radius, all_faces[ball.group]
        limits, buried = _limits(tree, ball.faces, ball.node, ball.side, radius, faces)
        room = _room(tree, ball.faces, ball.node, ball.side, radius, buried)
        if limits:
            # A hidden face still bounds the sharp field. Without this the field would jump to it at the seams. A ball
            # on two faces never needs more room: it is at most as far from the sharp faces as from its seams.
            room = torch.minimum(room, ROOM_SLOPE * smallest(ball.sides).clamp(min=0))
        out.append(replace(ball, room=room, limits=limits))
    return out


def _limits(
    tree: Tree,
    group: tuple[str, ...],
    node: str,
    side: float,
    radius: Tensor,
    faces: "dict[str, _Face]",
) -> tuple[dict[str, dict[str, Tensor]], Tensor | None]:
    """The faces that end a ball, without their hidden parts (Ball.limits).

    A wall stands on a plate, the edge between them is filled. The other faces of the wall end the fill where the wall
    ends. But the wall's bottom lies on or in the plate: it is no surface, and the fill must not be 0 there. The part
    of a face behind the other touched face (the plate's top) is hidden. Its value is therefore read from the union of
    the two half-spaces. That moves no surface: the plate is solid behind its top anyway. An outside edge is the same
    with solid and air swapped (a hole that ends flush with the plate's top).

    Only faces that can lie on each other are read like this (Tree.can_touch), and none with a solver loop (too slow).
    Of two parallel planes one is hidden as a whole or not at all. A corner keeps all values: the round edges that run
    into it already fill the hidden faces there.

    Args:
        tree: The recorded shape.
        group: The faces the ball touches.
        node: Path of the node where they meet.
        side: 1.0 or -1.0 (Ball.side).
        radius: [B, 1] radius of the ball.
        faces: Name -> face. New ones are added.

    Returns:
        (touched face -> {other face of its branch: [B, N] value}, only what differs; bool [B, N]: a parallel plane is
        hidden, None if there is none).
    """
    if len(group) > 2:
        return {}, None
    buried: Tensor | None = None
    units = set(tree.units())
    leaves = [
        name
        for name in tree.faces()
        if name in units and name not in group and not tree.has_loop(name)
    ]
    limits: dict[str, dict[str, Tensor]] = {}
    for touched in group:
        branch = next(c for c in tree.nodes[node].children if is_inside(touched, c))
        across = [other for other in group if not is_inside(other, branch)]
        for name in leaves:
            if not is_inside(name, branch):
                continue
            hiding = [other for other in across if tree.can_touch(name, other)]
            if not hiding:
                continue
            value = tree.value(name)
            for other in hiding:
                if tree.is_opposite(name, other):
                    gap = tree.lift(name, tree.value(name))
                    gap = -side * (gap + tree.lift(other, tree.value(other)))
                    hidden = gap < TOUCHING * radius
                    buried = hidden if buried is None else buried | hidden
                    read = value.new_tensor(side * tree.sign(name) * FAR_BELOW)
                else:
                    if name not in faces:
                        faces[name] = _Face(tree, name, radius)
                    face = faces[name]
                    hidden, depth = _depth_in_union(face, faces[other], side, radius)
                    read = side * face.sign * face.slope * depth
                value = torch.where(hidden, read, value)
            limits.setdefault(touched, {})[name] = value
    return limits, buried


def _depth_in_union(
    face: "_Face", other: "_Face", side: float, radius: Tensor
) -> tuple[Tensor, Tensor]:
    """How deep a point lies in the union of two half-spaces, where the line in which their planes cross is closest.

    Elsewhere one of the two planes is closest, and the smaller of the two distances is right as it is.

    Args:
        face: One face.
        other: The other one.
        side: 1.0 or -1.0 (Ball.side). For 1.0 the half-spaces are the air in front of the faces.
        radius: [B, 1] radius of the ball.

    Returns:
        (bool [B, N]: the line is closest, [B, N] distance to it).
    """
    a, b = -side * face.here[0], -side * other.here[0]
    cosine = _dot(face.here[1], other.here[1])
    b = b - torch.where(cosine < OPPOSITE, TOUCHING * radius, 0.0)
    # the foot of the point on either plane, seen from the other plane: < 0 if it is hidden
    foot_a, foot_b = b - cosine * a, a - cosine * b
    sine = (1 - cosine * cosine).clamp(min=1e-8).sqrt()
    distance = torch.stack([a, foot_a / sine], dim=-1).norm(dim=-1)
    return (foot_a < 0) & (foot_b < 0), distance


def _room(
    tree: Tree,
    faces: tuple[str, ...],
    node: str,
    side: float,
    radius: Tensor,
    buried: Tensor | None,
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
        buried: See _limits. There the sharp field is 0 or too small on all of the hidden plane, so the ball counts at
            any distance from the edge. Else a wide hole that ends flush would keep a disk of zeros in its middle.
    """
    height = side * tree.lift(node, tree.value(node))
    below = DEPTH * radius + height
    distances = [tree.lift(face, tree.value(face)).abs() for face in faces]
    within = REACH * radius - largest(distances)
    if buried is not None:
        within = torch.where(buried, below, within)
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


_Kinds = tuple[list[tuple[str, ...]], list[tuple[str, ...]]]
"""(faces of the outside balls, faces of the inside balls), as face paths."""


def _ball_groups(tree: Tree, groups: list[list[list[str]]]) -> list[_Kinds]:
    """The faces each ball touches: two per edge, three per corner where three edges of one kind meet.

    Args:
        tree: The recorded shape.
        groups: Pairs of face names, per group.

    Returns:
        Per group, the faces of its edges and corners.

    Raises:
        ValueError: An edge is in two groups, or three edges that meet in a corner are not in one group.
    """
    pairs = [_edge_pairs(tree, edges) for edges in groups]
    for kind in (0, 1):
        owner: dict[tuple[str, ...], int] = {}
        for index, kinds in enumerate(pairs):
            for pair in kinds[kind]:
                if owner.setdefault(pair, index) != index:
                    raise ValueError(
                        f"the fillet edge {list(pair)} is in two groups: an edge has one radius"
                    )
        for corner in _corners(list(owner)):
            if len({owner[pair] for pair in combinations(corner, 2)}) > 1:
                raise ValueError(
                    f"the faces {list(corner)} meet in a corner, and their three edges are in different fillet "
                    "groups: a corner between different radii is not supported. Put the three edges in one group, or "
                    "leave one of them sharp."
                )
    return [(out + _corners(out), ins + _corners(ins)) for out, ins in pairs]


def _corners(pairs: list[tuple[str, ...]]) -> list[tuple[str, ...]]:
    """The triples of faces of which every pair is in pairs: the corners where three round edges meet."""
    names = sorted({face for pair in pairs for face in pair})
    return [
        corner
        for corner in combinations(names, 3)
        if all(pair in pairs for pair in combinations(corner, 2))
    ]


def _edge_pairs(tree: Tree, edges: list[list[str]]) -> _Kinds:
    """The pairs of faces of the given edges: (outside edges, inside edges)."""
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
    return outside, inside


_Faces = dict[int, dict[str, "_Face"]]
"""Group -> name -> face."""


class _Face:
    """One face of the recorded shape, turned so that its distance grows out of the solid."""

    def __init__(self, tree: Tree, name: str, radius: Tensor) -> None:
        self.tree = tree
        self.name = name
        self.sign = tree.sign(name)
        self.is_flat = tree.is_flat(name)
        self.value = tree.value(name)
        self.step = NORMAL_STEP * radius.detach()
        # The compiler has no tangents through a solver loop. The eager field must use the same normals.
        self.has_loop = tree.has_loop(name)
        self.reads_grad = self.value.requires_grad
        self.points = tree.points.expand(len(radius), -1, -1)

    @cached_property
    def field(self) -> Callable[[Tensor], Tensor]:
        """The face's value as a function of points: [B, N, 3] -> [B, N]."""
        return self.tree.face_field(self.name)

    @cached_property
    def gradient(self) -> Tensor | None:
        """[B or 1, 1, 3] gradient of the field if it is the same at every point (Tree.flat_gradient), else None."""
        return self.tree.flat_gradient(self.name)

    @cached_property
    def _measured(self) -> tuple[Tensor, Tensor, Tensor]:
        """_measure at the points of the call."""
        if self.gradient is not None:
            return self._per_length(self.value, self.gradient)
        return self._measure(self.points)

    @property
    def here(self) -> tuple[Tensor, Tensor]:
        """Distance and normal at the points of the call (the normal [B, 1, 3] if the gradient is known)."""
        return self._measured[:2]

    @property
    def slope(self) -> Tensor:
        """[B, N] how fast the field grows at the points of the call."""
        return self._measured[2]

    def at(self, points: Tensor) -> tuple[Tensor, Tensor]:
        """Distance to the face and its unit normal.

        Args:
            points: [B, N, 3] points.

        Returns:
            (distance [B, N], normal [B, N, 3], or [B, 1, 3] if the gradient is known).
        """
        distance, normal, _ = self._measure(points)
        return distance, normal

    def _measure(self, points: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """at, and the length of the field's gradient [B, N] (or [B, 1])."""
        if self.gradient is not None:
            return self._per_length(self.field(points), self.gradient)
        # eager autograd does not run in inference mode
        no_autograd = torch.is_inference_mode_enabled() and not is_marking()
        if self.has_loop or no_autograd:
            value = self.field(points)
            slope = _central_differences(self.field, points, self.step)
        else:
            needs_grad = points.requires_grad or self.reads_grad
            keep_graph = torch.is_grad_enabled() and needs_grad
            value, slope = point_gradient(self.field, points, keep_graph)
        return self._per_length(value, slope)

    def _per_length(
        self, value: Tensor, slope: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """_measure from the field's value and gradient."""
        length = slope.norm(dim=-1).clamp(min=1e-6)
        distance = self.sign * value / length
        return distance, self.sign * slope / length[..., None], length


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


def _square_ball_distance(
    tree: Tree, faces: tuple[str, ...], side: float, radius: Tensor
) -> tuple[Tensor, list[Tensor]]:
    """_ball_distance for faces that are square to each other (Tree.are_square): their distances are coordinates.

    It needs no normals. The axis of a hole has none, but the ball is there too: without it the field would jump to
    the sharp one in this line.
    """
    sides = [side * tree.lift(face, tree.value(face)) + radius for face in faces]
    return torch.stack(sides, dim=-1).norm(dim=-1) - radius, sides


def _flat_ball_distance(
    faces: list[_Face], side: float, radius: Tensor
) -> tuple[Tensor, list[Tensor]]:
    """_ball_distance for flat faces at any angle: their normals are the same at every point, so the ball's center is
    a linear function of the recorded distances."""
    duals, solvable = _dual_vectors([side * face.here[1] for face in faces])
    to_offset = torch.cat(duals, dim=1)  # [B, faces, 3]
    gaps = torch.stack([side * face.here[0] + radius for face in faces], dim=-1)
    offset = gaps @ to_offset  # [B, N, 3] center to point
    length = to_offset.norm(dim=-1, keepdim=True).clamp(min=1e-6)
    sides = offset @ (to_offset / length).transpose(1, 2)  # [B, N, faces]
    sides = torch.where(solvable[..., None], sides, -radius[..., None])
    return offset.norm(dim=-1) - radius, list(sides.unbind(dim=-1))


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


def _record_faces(tree: Tree, rounds: Rounds, points: Tensor) -> Tensor:
    """The filleted value, with the round faces and what the margins read called as named nodes (see the module
    docstring).

    Args:
        tree: The recorded shape.
        rounds: The edges to round, per group.
        points: The points the fillet received.

    Returns:
        [B, N] the value (zeros if the recorder skips it: nobody reads it).
    """
    faces: _Faces = {}
    balls = _unbounded_balls(tree, rounds, faces)

    @cache
    def bounded() -> list[Ball]:
        """The balls with their bounds. The round faces do not read them, only the value and the margins."""
        return _with_bounds(tree, balls, faces)

    def call(tap: FilletTap, field) -> Tensor:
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
        return node(points)

    for index, ball in enumerate(balls):
        call(FilletTap("face", ball.faces), lambda p, b=ball: b.side * b.distance)
        for face, side in zip(ball.faces, ball.sides):
            beyond = tuple(other for other in ball.faces if other != face)
            tap = FilletTap("side", ball.faces, face, beyond)
            call(tap, lambda p, s=side: s)
        call(
            FilletTap("margin", ball.faces),
            lambda p, i=index: _ball_margin(tree, bounded(), bounded()[i]),
        )
    if len({ball.side for ball in balls}) == 2:
        call(FilletTap("clash", ()), lambda p: _clash(tree, bounded()))
    for unit in tree.units():
        call(
            FilletTap("margin", (unit,)),
            lambda p, u=unit: _unit_margin(tree, bounded(), u),
        )
        call(
            FilletTap("lost", (unit,)),
            lambda p, u=unit: _unit_loss(tree, bounded(), u),
        )
    return call(FilletTap("value", ()), lambda p: _round_edges(tree, bounded()))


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
