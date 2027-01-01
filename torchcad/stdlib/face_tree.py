"""The tree below an op: one recorded evaluation, and what each face means for the value at the top.

An op that works on single faces (fillet) needs more of its child shape than one field. record_tree evaluates the
shape once and keeps the value of every named node. From these values alone Tree.evaluate tells what the top value
would be if some faces had other values, or if edges were round. No node runs twice for that.
"""

import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import combinations

import torch
from torch import Tensor

from torchcad.core import Shape, node_call_hook
from torchcad.frames import Affine, compose_frame
from torchcad.stdlib.operations.revolve import FAR_BELOW
from torchcad.utils.iteration import watch_iterations
from torchcad.utils.norm import vector_length

# value = min over the children
MIN_OPS = {"union"}
# value = max over the children (difference: children 1.. negated)
MAX_OPS = {"intersection", "difference", "extrude", "revolve"}
# value = max over the faces, in (+, -) pairs per axis
SHARP_BOX_OPS = {"box_sharp", "rectangle_sharp"}
# ... and the Euclidean distance outside
EXACT_BOX_OPS = {"box", "rectangle"}
# moves along or mirrors at the coordinate axes: a coordinate direction stays one
KEEPS_AXES = {"translate", "mirror", "scale"}
# value = value of the one child
SAME_VALUE_OPS = {"translate", "rotate", "mirror", "add_port"}
FOLDED_OPS = (
    MIN_OPS
    | MAX_OPS
    | SHARP_BOX_OPS
    | EXACT_BOX_OPS
    | SAME_VALUE_OPS
    | {"select", "inverse", "scale"}
)

# TapInfo.face of the faces that are planes
FLAT_FACES = {"flat", "straight"}

NodeCall = Callable[[Shape, Tensor], Tensor]


@dataclass
class Node:
    """One recorded call of a named Shape.

    Attributes:
        path: Names of the named calls from the top down to this one, "/"-joined ("#k" for the k-th call of a name).
        shape: The Shape that was called.
        value: [B, N] its output.
        parent: Path of the caller, None for the top.
        children: Paths of the named nodes it called, in call order.
        has_loop: Its own code (not the named nodes below) ran a fixed_iterations loop.
    """

    path: str
    shape: Shape
    parent: str | None
    children: list[str] = field(default_factory=list)
    value: Tensor | None = None
    has_loop: bool = False

    @property
    def op(self) -> str | None:
        """How the value comes from the children: TapInfo.kind inside a primitive or op, else the op's name."""
        info = self.shape.tap_info
        if info is not None and info.kind is not None:
            return info.kind
        return self.shape.op


@dataclass(frozen=True)
class Ball:
    """A round edge (two faces) or corner (three faces) of a recorded shape: a ball that rolls along the faces.

    Attributes:
        faces: Paths of the faces it touches, sorted.
        side: 1.0 for an outside edge (it cuts), -1.0 for an inside edge (it fills).
        distance: [B, N] distance to the ball for an outside edge, minus the field of the filled shape for an inside
            edge.
        sides: Per face [B, N]: how far the point lies inside the seam where the ball leaves this face, < 0 past it
            or if there is no edge.
        touches: [B, N] bool, where the ball is the surface: every side > 0. None: everywhere.
        node: Path of the node where the faces meet.
        room: [B, N] the most the ball may change the top value here, >= 0 (math.inf: no limit).
        limits: Per touched face: path -> [B, N] value of the other faces of its branch that end the ball elsewhere
            than their recorded values say, because they are partly hidden.
    """

    faces: tuple[str, ...]
    side: float
    distance: Tensor | float
    sides: list[Tensor]
    touches: Tensor | None
    node: str
    room: Tensor | float
    limits: dict[str, dict[str, Tensor]] = field(default_factory=dict)
    radius: Tensor | None = None
    group: int = 0


def same_face(path: str) -> str:
    """A path without its call numbers: "swept/p#2/right" -> "swept/p/right"."""
    return re.sub(r"#\d+", "", path)


class _Recorder:
    """Node call hook that records every named call and passes it on to the hook that was set before (outer)."""

    def __init__(self, outer: Callable[..., Tensor] | None) -> None:
        self.outer = outer
        self.nodes: dict[str, Node] = {}
        self.stack: list[str] = []

    def __call__(self, shape: Shape, points: Tensor, evaluate: NodeCall) -> Tensor:
        parent = self.stack[-1] if self.stack else None
        base = shape.name if parent is None else f"{parent}/{shape.name}"
        assert base is not None, "only named nodes call the hook"
        path, k = base, 1
        while path in self.nodes:
            k += 1
            path = f"{base}#{k}"
        node = self.nodes[path] = Node(path, shape, parent)
        if parent is not None:
            self.nodes[parent].children.append(path)
        self.stack.append(path)
        try:
            with watch_iterations() as watch:
                node.value = self._run(shape, points, evaluate)
            node.has_loop = watch.has_loop
        finally:
            self.stack.pop()
        return node.value

    def _run(self, shape: Shape, points: Tensor, evaluate: NodeCall) -> Tensor:
        """Run the node through the outer hook. An outer hook may skip a node (it has the value from before, or does
        not need it). The tree needs the values below it, so the node then runs here, unseen by the outer hook."""
        outer = self.outer
        if outer is None:
            return evaluate(shape, points)
        ran = False

        def evaluate_seen(shape: Shape, points: Tensor) -> Tensor:
            nonlocal ran
            ran = True
            return evaluate(shape, points)

        value = outer(shape, points, evaluate_seen)
        if ran:
            return value
        self.outer = None
        try:
            return evaluate(shape, points)
        finally:
            self.outer = outer


def record_tree(shape: Shape, points: Tensor) -> "Tree":
    """Evaluate a named shape once and keep the value of every named node.

    Args:
        shape: Named Shape, the top of the tree.
        points: [B, N, 3] points (B = 1 if shared).

    Returns:
        The Tree.
    """
    recorder = _Recorder(node_call_hook.get())
    token = node_call_hook.set(recorder)
    try:
        shape(points)
    finally:
        node_call_hook.reset(token)
    return Tree(recorder.nodes, points)


class Tree:
    """The recorded nodes of one evaluation.

    evaluate remembers its results. So the nodes do not change after the record, and a ball does not change after it
    is made (dataclasses.replace makes a new one).

    Attributes:
        nodes: Path -> Node, in call order. The first one is the top.
        points: [B, N, 3] the points the top received.
    """

    def __init__(self, nodes: dict[str, Node], points: Tensor) -> None:
        self.nodes = nodes
        self.points = points
        self.top = next(iter(nodes))
        self._evaluated: dict = {}
        self._frames: dict[str | None, Affine] = {}

    def value(self, path: str) -> Tensor:
        """[B, N] recorded value of a node."""
        value = self.nodes[path].value
        assert value is not None, f"{path!r} was recorded"
        return value

    def faces(self) -> list[str]:
        """Paths of the nodes that call no other named node (without the extra nodes of a fillet below)."""
        return [
            path
            for path, node in self.nodes.items()
            if not node.children
            and (node.shape.tap_info is None or node.shape.tap_info.fillet is None)
        ]

    def resolve(self, face: str) -> list[str]:
        """Paths of a face: one per call of it.

        Args:
            face: Its path, or an end of the path that only this face has ("plate/top", "top"). Without call
                numbers ("p/right"), it means every call ("p/right" and "p#2/right").

        Raises:
            ValueError: No face, or several faces (the message lists them).
        """
        faces = self.faces()
        if face in faces and "#" in face:
            return [face]
        found = [
            path
            for path in faces
            if f"/{path}".endswith(f"/{face}")
            or f"/{same_face(path)}".endswith(f"/{face}")
        ]
        exact = [path for path in found if same_face(path) == face]
        found = exact or found
        if len({same_face(path) for path in found}) == 1:
            return found
        if found:
            raise ValueError(
                f"face {face!r} is ambiguous, it matches {found}. Give more of the path."
            )
        inside = [path for path in faces if f"/{face}/" in f"/{path}"]
        if inside:
            raise ValueError(
                f"{face!r} is a shape with several faces. Name one of them: {inside}"
            )
        raise ValueError(f"there is no face {face!r}. The faces are {faces}")

    def edges(self, first: str, second: str) -> list[tuple[str, str]]:
        """Pairs of face paths of an edge: the two faces of the same call of every node both lie in.

        Args:
            first: Face name (see resolve).
            second: Face name.
        """
        pairs = []
        for a in self.resolve(first):
            for b in self.resolve(second):
                split = [(x, y) for x, y in zip(a.split("/"), b.split("/")) if x != y]
                # they part at two calls of one node: faces of two copies
                if split and same_face(split[0][0]) == same_face(split[0][1]):
                    continue
                pairs.append((min(a, b), max(a, b)))
        return pairs

    def ancestors(self, path: str) -> list[Node]:
        """The nodes above a node, from its parent up to the top."""
        out = []
        parent = self.nodes[path].parent
        while parent is not None:
            node = self.nodes[parent]
            out.append(node)
            parent = node.parent
        return out

    def check_path(self, face: str) -> None:
        """Raise unless every op from a face up to the top can be folded and passes points on by a known map.

        Raises:
            NotImplementedError: An op on the path that has no rule.
            ValueError: An op on the path with an unnamed input: its nodes cannot be told from its own.
        """
        for node in self.ancestors(face):
            if node.op not in FOLDED_OPS:
                raise NotImplementedError(
                    f"face {face!r} passes through {node.op or 'an unknown op'} {node.path!r}, which has no rule for "
                    f"single faces. Supported on a face's path: {', '.join(sorted(FOLDED_OPS - {'select'}))}. "
                    "Apply the operation below that node instead."
                )
            if any(child.name is None for child in node.shape.inputs):
                raise ValueError(
                    f"face {face!r} passes through {node.op} {node.path!r}, which has an input without a name. "
                    "Set .name on every shape of the tree (a CADProgram does this)."
                )

    def sign(self, face: str) -> float:
        """1.0 if the top value rises with the face's value, -1.0 if it falls (the face is subtracted)."""
        return self._sign_below(face, None)

    def _sign_below(self, path: str, stop: str | None) -> float:
        """Product of the signs with which the values enter, from a node up to the node `stop` (None: the top)."""
        sign = 1.0
        child = path
        for node in self.ancestors(path):
            if child == stop:
                break
            sign *= _child_sign(node, child)
            child = node.path
        return sign

    def is_outside_edge(self, first: str, second: str) -> bool:
        """True if the solid is where both faces are negative (a convex edge), False if where either is (concave).

        The node where the two paths meet decides: a max or a min, turned around if it is subtracted above.

        Raises:
            NotImplementedError: The two angle caps of a partial revolve: a max or a min per design.
        """
        meet = self.nodes[self.meeting_node((first, second))]
        if meet.op == "select":
            raise NotImplementedError(
                f"the edge between the angle caps {first!r} and {second!r}: it is an outside or an inside edge "
                "depending on the angles, which is not supported"
            )
        return (meet.op not in MIN_OPS) == (self._sign_below(meet.path, None) > 0)

    def is_square_cut(self, plane: str, cylinder: str) -> bool:
        """True if a flat face is square to a face that is a straight cylinder, for all parameter values.

        Known from the structure only: a circle (its field is an endless cylinder along its axis) and a flat face with
        its normal along the same coordinate axis, below ops that keep both. False if that is not certain.
        """
        if self.nodes[cylinder].shape.op != "circle":
            return False
        meet = self.meeting_node((plane, cylinder))
        axis = self._fixed_axis(plane, meet)
        return axis is not None and axis == self._fixed_axis(cylinder, meet)

    def are_square(self, faces: tuple[str, ...]) -> bool:
        """True if every two of these faces are square to each other for all parameter values: flat faces along
        different coordinate axes, or is_square_cut. False if that is not certain. Then lift gives their distances."""
        return all(self._is_square_pair(*pair) for pair in combinations(faces, 2))

    def _is_square_pair(self, first: str, second: str) -> bool:
        flat = [face for face in (first, second) if self.is_flat(face)]
        if len(flat) == 1:
            return self.is_square_cut(flat[0], second if flat[0] == first else first)
        meet = self.meeting_node((first, second))
        axes = [self._fixed_axis(face, meet) for face in flat]
        return len(flat) == 2 and None not in axes and axes[0] != axes[1]

    def is_flat(self, face: str) -> bool:
        """True if a face is a plane."""
        info = self.nodes[face].shape.tap_info
        return info is not None and info.face in FLAT_FACES

    def has_loop(self, face: str) -> bool:
        """True if a face's value comes from a solver loop. A loop of a node above counts too: a primitive may compute
        all its faces in one solve."""
        return any(node.has_loop for node in [self.nodes[face], *self.ancestors(face)])

    def can_touch(self, first: str, second: str) -> bool:
        """True if two faces may lie on each other and look at each other, for some parameter values: two flat faces,
        or two curved ones of the same kind (two circles)."""
        shapes = [self.nodes[face].shape for face in (first, second)]
        flat = [self.is_flat(face) for face in (first, second)]
        if not all(flat):
            return not any(flat) and shapes[0].op == shapes[1].op is not None
        meet = self.meeting_node((first, second))
        axes = [self._fixed_axis(face, meet) for face in (first, second)]
        if None in axes:
            return True
        directions = [self._outward(face, meet) for face in (first, second)]
        return axes[0] == axes[1] and (
            None in directions or self.is_opposite(first, second)
        )

    def is_opposite(self, first: str, second: str) -> bool:
        """True if two flat faces are parallel and look in opposite directions for all parameter values. False if that
        is not certain."""
        meet = self.meeting_node((first, second))
        axis = self._fixed_axis(first, meet)
        if axis is None or axis != self._fixed_axis(second, meet):
            return False
        directions = [self._outward(face, meet) for face in (first, second)]
        return None not in directions and directions[0] == -directions[1]

    def _outward(self, face: str, meet: str) -> float | None:
        """1.0 or -1.0: the direction out of the solid along a flat face's _fixed_axis at node `meet`. None if an op
        below it may turn it around."""
        info = self.nodes[face].shape.tap_info
        if info is None or info.outward is None:
            return None
        for node in self.ancestors(face):
            if node.path == meet:
                break
            if node.shape.point_map is not None and node.op not in {
                "translate",
                "rotate",
            }:
                return None
        return self.sign(face) * info.outward

    def _fixed_axis(self, face: str, meet: str) -> int | None:
        """The coordinate axis at node `meet` of a face's TapInfo.axis_index. None if an op may turn it away from
        the axis, or stretch the face there or further up."""
        info = self.nodes[face].shape.tap_info
        axis = None if info is None else info.axis_index
        is_below = True
        for node in self.ancestors(face):
            is_below = is_below and node.path != meet
            if node.shape.point_map is None:
                continue
            move = node.shape.tap_info
            if move is None or not move.similarity:
                return None
            # above the meeting node both faces turn together
            turns = node.op not in KEEPS_AXES and move.axis_index != axis
            if is_below and turns:
                return None
        return axis

    def meeting_node(self, faces: tuple[str, ...]) -> str:
        """Path of the lowest node above all of these faces."""
        return next(
            node.path
            for node in self.ancestors(faces[0])
            if all(is_inside(face, node.path) for face in faces)
        )

    def units(self) -> list[str]:
        """The parts the top value is folded from: every face, and every node with an op that cannot be folded (its
        faces count as one)."""
        out, open_nodes = [], [self.top]
        while open_nodes:
            node = self.nodes[open_nodes.pop(0)]
            named = all(child.name is not None for child in node.shape.inputs)
            if node.children and node.op in FOLDED_OPS and named:
                open_nodes += node.children
            else:
                out.append(node.path)
        return out

    def lift(self, path: str, value: Tensor) -> Tensor:
        """[B, N] a value at a node with the sign and the scale it has in the top value."""
        return self.sign(path) * self._scale_above(path) * value

    def _scale_above(self, path: str) -> Tensor | float:
        """What the scale ops above a node multiply its value by: [B, 1], or 1.0 without any."""
        factor: Tensor | float = 1.0
        for node in self.ancestors(path):
            if node.op == "scale":
                factor = factor * _scale_factor(node)
        return factor

    def fold(self, face: str, value: Tensor | float) -> Tensor | float:
        """The top value if one face had another value, from the recorded values of all other nodes.

        Args:
            face: Path of the face.
            value: [B, N] value, or +-math.inf.

        Returns:
            [B, N] tensor, or +-math.inf if nothing else bounds the top value.
        """
        return self.evaluate({face: value}, [])

    def evaluate(
        self,
        changed: dict[str, Tensor | float],
        balls: "list[Ball]",
        path: str | None = None,
    ) -> Tensor | float:
        """The value of a node with other values at some nodes below it and with round edges. No node runs again.

        A ball is one more child of the node where its faces meet: a max (of an outside edge's faces) or a min.

        Args:
            changed: Path -> [B, N] value or +-math.inf.
            balls: The round edges and corners.
            path: The node, None for the top.

        Returns:
            [B, N] tensor, or +-math.inf if nothing bounds the value.
        """
        path = self.top if path is None else path
        changed = {k: v for k, v in changed.items() if is_inside(k, path)}
        balls = [ball for ball in balls if is_inside(ball.node, path)]
        changes = tuple(
            (k, v if _is_infinite(v) else id(v))
            for k, v in sorted(changed.items(), key=lambda c: c[0])
        )
        key = (path, changes, tuple(map(id, balls)))
        if key not in self._evaluated:
            # the inputs are kept too: an id is only unique while its object lives
            self._evaluated[key] = (
                self._evaluate(changed, balls, path),
                changed,
                balls,
            )
        return self._evaluated[key][0]

    def _evaluate(self, changed, balls, path):
        if path in changed:
            return changed[path]
        node = self.nodes[path]
        touched = [*changed, *(ball.node for ball in balls)]
        below = {
            child: self.evaluate(changed, balls, child)
            for child in node.children
            if any(is_inside(other, child) for other in touched)
        }
        value = self._combine(node, below) if below else self.value(path)
        for ball in balls:
            if ball.node == path:
                value = self._add_ball(node, value, ball, changed, balls)
        return value

    def _add_ball(
        self,
        node: Node,
        value: Tensor | float,
        ball: "Ball",
        changed: dict[str, Tensor | float],
        balls: "list[Ball]",
    ) -> Tensor | float:
        """The value of a node with a ball as one more child."""
        turn = -1.0 if node.op in MIN_OPS else 1.0
        # The rest of each branch bounds the ball: the branch with the touched face, and every other ball on it, moved
        # away to infinity. (With those balls the bound would jump at their seams.)
        heights = [ball.distance / self._scale_above(node.path)]
        ends = []
        for face in ball.faces:
            branch = next(c for c in node.children if is_inside(face, c))
            away = turn * self._sign_below(face, node.path) * math.inf
            others = [other for other in balls if face not in other.faces]
            sign = turn * _child_sign(node, branch)
            limits = ball.limits.get(face, {})
            end = sign * self.evaluate({**changed, face: away}, others, branch)
            if limits:
                ends.append(end)
                moved = {**limits, **changed, face: away}
                end = sign * self.evaluate(moved, others, branch)
            heights.append(end)
        # A branch may end behind the face of another one, which is solid there. Where two end, the ball ends.
        heights += [largest(pair) for pair in combinations(ends, 2)]
        height = smallest(heights)
        if ball.touches is not None:
            like = self.value(node.path)
            height = torch.as_tensor(height, dtype=like.dtype, device=like.device)
            height = torch.where(ball.touches, height, -FAR_BELOW)
        value = turn * value
        limit = turn * self.value(node.path) + ball.room / self._scale_above(node.path)
        if _is_infinite(value) or not isinstance(height, Tensor):
            return turn * largest([value, smallest([height, limit])])
        # A clamp, not a max of a min: the compiler has no bound for height, but one for a clamp between bounded
        # values (compiler/bounds). The octree mesher needs it to skip cells.
        return turn * torch.clamp(height, min=value, max=torch.maximum(value, limit))

    def _combine(
        self, node: Node, changed: dict[str, Tensor | float]
    ) -> Tensor | float:
        """The value of one node if some of its children had other values."""
        if node.op in SAME_VALUE_OPS | {"inverse", "scale"}:
            (value,) = changed.values()
            if node.op == "inverse":
                return -value
            if node.op == "scale" and not _is_infinite(value):
                return value * _scale_factor(node)
            return value
        values = [changed.get(c, self.nodes[c].value) for c in node.children]
        if node.op in SHARP_BOX_OPS | EXACT_BOX_OPS:
            return _box_value(node, values)

        values = [_child_sign(node, c) * v for c, v in zip(node.children, values)]
        if node.op == "select":
            info = node.shape.tap_info
            assert info is not None and info.is_min is not None, "a select has is_min"
            now = self.value(node.path)
            chosen = torch.where(
                info.is_min.reshape(-1, 1),
                torch.as_tensor(smallest(values), dtype=now.dtype, device=now.device),
                torch.as_tensor(largest(values), dtype=now.dtype, device=now.device),
            )
            # the wedge of a full revolve: a constant far below, the angle caps do not count
            return torch.where(now <= -FAR_BELOW, now, chosen)
        return smallest(values) if node.op in MIN_OPS else largest(values)

    def flat_gradient(self, face: str) -> Tensor | None:
        """The gradient of a flat face's value in the points of the top: the same at every point.

        Returns:
            [B or 1, 1, 3] gradient, None if the face is no plane or its direction is not known from the structure.
        """
        info = self.nodes[face].shape.tap_info
        if not self.is_flat(face) or info.axis_index is None or info.outward is None:
            return None
        return info.outward * self._to_face(face).matrix[:, None, info.axis_index]

    def _to_face(self, face: str) -> Affine:
        """The map from the points of the top to the points a face receives. The faces of one node share it."""
        parent = self.nodes[face].parent
        if parent not in self._frames:
            objects = {path: node.shape for path, node in self.nodes.items()}
            self._frames[parent] = compose_frame(self, objects, face, 1, self.points)
        return self._frames[parent]

    def face_field(self, face: str) -> Callable[[Tensor], Tensor]:
        """A face's value as a function of points where the top receives them: [B, N, 3] -> [B, N].

        It runs only the face, at points moved by the transforms on its path (Shape.point_map).
        """
        leaf = self.nodes[face].shape
        to_face: Affine | None = None
        if any(node.shape.point_map is not None for node in self.ancestors(face)):
            to_face = self._to_face(face)

        def field_at(points: Tensor) -> Tensor:
            local = points if to_face is None else to_face.apply(points)
            # not leaf(points): a node call hook must not see this call as a node of the tree
            return Shape._eval(leaf, local)

        return field_at


def is_inside(path: str, node: str) -> bool:
    """True if path is the node or below it."""
    return path == node or path.startswith(node + "/")


def _box_value(node: Node, values: list[Tensor | float]) -> Tensor | float:
    """A box or rectangle from its faces: their max, and the Euclidean distance outside if it is exact."""
    per_axis = [
        largest([plus, minus]) for plus, minus in zip(values[::2], values[1::2])
    ]
    inside = largest(per_axis)
    if _is_infinite(inside) or node.op in SHARP_BOX_OPS:
        return inside
    like = torch.zeros_like(inside)
    outside = torch.stack([like + v for v in per_axis], dim=-1).clamp(min=0)
    return torch.where(inside > 0, vector_length(outside), inside)


def _child_sign(node: Node, child: str) -> float:
    """-1.0 if the child's value enters the node negated, else 1.0."""
    subtracted = node.op == "difference" and child != node.children[0]
    return -1.0 if subtracted or node.op == "inverse" else 1.0


def _scale_factor(node: Node) -> Tensor:
    """[B, 1] what scale multiplies its child's value by: the smallest factor (point_map holds 1 / factor)."""
    assert node.shape.point_map is not None, "scale has a point map"
    inverse_factors = node.shape.point_map().matrix.diagonal(dim1=-2, dim2=-1)  # [B, 3]
    return 1 / inverse_factors.max(dim=-1, keepdim=True).values


def _is_infinite(value: Tensor | float) -> bool:
    """True for +-math.inf. An infinite value stays a float until another value bounds it."""
    return not isinstance(value, Tensor)


def largest(values: list[Tensor | float]) -> Tensor | float:
    """Pointwise max of tensors and +-math.inf."""
    if math.inf in [v for v in values if _is_infinite(v)]:
        return math.inf
    finite = [v for v in values if isinstance(v, Tensor)]
    if not finite:
        return -math.inf
    out = finite[0]
    for value in finite[1:]:
        out = torch.maximum(out, value)
    return out


def smallest(values: list[Tensor | float]) -> Tensor | float:
    """Pointwise min of tensors and +-math.inf."""
    if -math.inf in [v for v in values if _is_infinite(v)]:
        return -math.inf
    finite = [v for v in values if isinstance(v, Tensor)]
    if not finite:
        return math.inf
    out = finite[0]
    for value in finite[1:]:
        out = torch.minimum(out, value)
    return out
