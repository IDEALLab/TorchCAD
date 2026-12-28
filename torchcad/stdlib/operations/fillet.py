"""fillet: round single edges with a rolling ball. An edge is named by the two faces that meet in it."""

import copy
import math
from itertools import combinations

import torch
from torch import Tensor

from torchcad.core import Shape
from torchcad.datum import reject_solid_bound_datums
from torchcad.loader import loadable_shape
from torchcad.stdlib.face_tree import Tree, record_tree
from torchcad.stdlib.operations.blend_union import validate_positive
from torchcad.utils import validate_tensor

DATUM_POLICY = "propagate"
"""Geometry doesn't move (only the edges change): copy datums unchanged. Solid-bound datums are rejected, as in shell."""

# faces whose first ball position is exact (TapInfo.face)
FLAT_FACES = {"flat", "straight"}
# more Newton steps to the ball's center if a face is not flat
CURVED_STEPS = 2
# Newton steps from the ball's center to the sharp edge, to see if curved faces meet at all
EDGE_STEPS = 4
# step of the differences for the normals, relative to the radius
NORMAL_STEP = 0.01
# how far a solved ball center may be off, relative to the radius
SOLVED = 0.1
# two curved faces with a gap below this (relative to the radius) count as meeting
MEETS = 0.01
# two faces with sin^2(angle) below this (about 0.6 deg) are parallel: no edge
PARALLEL = 1e-4


@loadable_shape(raw_expr_args=("edges",))
def fillet(shape: Shape, edges: list[list[str]], radius: Tensor) -> Shape:
    """
    Round edges with a rolling ball: outside edges lose material, inside edges gain it.

    The ball touches both faces of the edge. Where three given edges meet in a corner of three faces, a ball that
    touches all three rounds the corner. An edge that does not exist at the current parameters changes nothing.

    Args:
        shape: The shape.
        edges: Pairs of face names. A face name is a node path or an end of one that only this face has, e.g.
            [plate/top, boss_circle]. Every curve where the two faces meet is rounded.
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
        return _round_edges(record_tree(shape, p), edges, radius)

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


def _round_edges(tree: Tree, edges: list[list[str]], radius: Tensor) -> Tensor:
    """The field of a recorded shape with round edges.

    Args:
        tree: The recorded shape.
        edges: Pairs of face names.
        radius: [B, 1] radius of the ball.

    Returns:
        [B, N] field.
    """
    sharp = tree.value(tree.top)
    outside_groups, inside_groups = _ball_groups(tree, edges)
    names = {face for group in outside_groups + inside_groups for face in group}
    faces = {name: _Face(tree, name, radius) for name in sorted(names)}

    # Cuts only raise the field, fills only lower it: no edge undoes another.
    cut = filled = sharp
    for group in outside_groups:
        ball = _ball_field(tree, [faces[name] for name in group], 1.0, radius)
        cut = torch.maximum(cut, ball)
    for group in inside_groups:
        ball = _ball_field(tree, [faces[name] for name in group], -1.0, radius)
        filled = torch.minimum(filled, -ball)
    if not inside_groups:
        return cut
    if not outside_groups:
        return filled
    return cut + (filled - sharp)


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
        first, second = sorted(tree.resolve(face) for face in edge)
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
        # distance and normal at the points of the call
        self.here = self.at(tree.points, tree.value(name))

    def at(self, points: Tensor, value: Tensor | None = None) -> tuple[Tensor, Tensor]:
        """Distance to the face and its unit normal.

        Args:
            points: [B, N, 3] points.
            value: [B, N] the face's value there, if known.

        Returns:
            (distance [B, N], normal [B, N, 3]).
        """
        if value is None:
            value = self.field(points)
        slope = _gradient(self.field, points, self.step)
        length = slope.norm(dim=-1).clamp(min=1e-6)
        return self.sign * value / length, self.sign * slope / length[..., None]


def _gradient(field, points: Tensor, step: Tensor) -> Tensor:
    """Gradient of a field by central differences (exact for flat faces).

    To be replaced by the compiler's forward-mode tangents (torchcad.compiler.ad.forward) once an op can ask for them.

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


def _ball_field(tree: Tree, faces: list[_Face], side: float, radius: Tensor) -> Tensor:
    """The field of the round edge (or corner) between two (three) faces, the sharp field where the ball is not.

    Args:
        tree: The recorded shape.
        faces: The faces the ball touches.
        side: 1.0 for an outside edge. -1.0 for an inside edge: the same, with solid and void exchanged.
        radius: [B, 1] radius of the ball.

    Returns:
        [B, N] field, times side.
    """
    distance, touches = _ball_distance(tree.points, faces, side, radius)
    # The rest of the shape bounds the blend: the top value with a face moved away to infinity.
    for face in faces:
        limit = tree.fold(face.name, side * face.sign * math.inf)
        if isinstance(limit, Tensor):
            distance = torch.minimum(distance, side * limit)
    return torch.where(touches, distance, side * tree.value(tree.top))


def _ball_distance(
    points: Tensor, faces: list[_Face], side: float, radius: Tensor
) -> tuple[Tensor, Tensor]:
    """Distance to the ball that touches the faces from inside the solid (side -1.0: from outside).

    The center lies where all distances are -radius. For flat faces one linear solve gives it. For curved faces this
    is the first Newton step, and CURVED_STEPS more follow.

    Args:
        points: [B, N, 3] points.
        faces: Two or three faces.
        side: 1.0 or -1.0.
        radius: [B, 1] radius of the ball.

    Returns:
        (distance [B, N], bool [B, N]: the point lies between the contact points of the ball, so it is the surface).
    """
    distances = [side * face.here[0] for face in faces]
    normals = [side * face.here[1] for face in faces]
    duals, solvable = _dual_vectors(normals)
    offset = _combine([d + radius for d in distances], duals)  # center to point

    if not all(face.is_flat for face in faces) and CURVED_STEPS > 0:
        center = points - offset
        for _ in range(CURVED_STEPS):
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
        meet = _faces_meet(faces, side, center, duals, radius)
        solvable = solvable & solved & meet
        offset = points - center

    between = solvable
    for dual in duals:
        between = between & (_dot(offset, dual) > 0)
    return offset.norm(dim=-1) - radius, between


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
