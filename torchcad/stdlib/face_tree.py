"""The tree below an op: one recorded evaluation, and what each face means for the value at the top.

An op that works on single faces (fillet) needs more of its child shape than one field. record_tree evaluates the
shape once and keeps the value of every named node. From these values alone Tree.fold tells what the top value would
be if one face had another value. No node runs twice for that.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass, field

import torch
from torch import Tensor

from torchcad.core import Shape, node_call_hook
from torchcad.frames import Affine, compose_frame
from torchcad.stdlib.operations.revolve import FAR_BELOW

# value = min over the children
MIN_OPS = {"union"}
# value = max over the children (difference: children 1.. negated)
MAX_OPS = {"intersection", "difference", "extrude", "revolve"}
# value = max over the faces, in (+, -) pairs per axis
SHARP_BOX_OPS = {"box_sharp", "rectangle_sharp"}
# ... and the Euclidean distance outside
EXACT_BOX_OPS = {"box", "rectangle"}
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
    """

    path: str
    shape: Shape
    parent: str | None
    children: list[str] = field(default_factory=list)
    value: Tensor | None = None

    @property
    def op(self) -> str | None:
        """How the value comes from the children: TapInfo.kind inside a primitive or op, else the op's name."""
        info = self.shape.tap_info
        if info is not None and info.kind is not None:
            return info.kind
        return self.shape.op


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
            node.value = self._run(shape, points, evaluate)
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

    Attributes:
        nodes: Path -> Node, in call order. The first one is the top.
        points: [B, N, 3] the points the top received.
    """

    def __init__(self, nodes: dict[str, Node], points: Tensor) -> None:
        self.nodes = nodes
        self.points = points
        self.top = next(iter(nodes))

    def value(self, path: str) -> Tensor:
        """[B, N] recorded value of a node."""
        value = self.nodes[path].value
        assert value is not None, f"{path!r} was recorded"
        return value

    def faces(self) -> list[str]:
        """Paths of the nodes that call no other named node."""
        return [path for path, node in self.nodes.items() if not node.children]

    def resolve(self, face: str) -> str:
        """Path of a face.

        Args:
            face: Its path, or an end of the path that only this face has ("plate/top", "top").

        Raises:
            ValueError: No face, or several faces (the message lists them).
        """
        faces = self.faces()
        if face in faces:
            return face
        found = [path for path in faces if path.endswith(f"/{face}")]
        if len(found) == 1:
            return found[0]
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
        above = {node.path for node in self.ancestors(second)}
        meet = next(node for node in self.ancestors(first) if node.path in above)
        if meet.op == "select":
            raise NotImplementedError(
                f"the edge between the angle caps {first!r} and {second!r}: it is an outside or an inside edge "
                "depending on the angles, which is not supported"
            )
        return (meet.op not in MIN_OPS) == (self._sign_below(meet.path, None) > 0)

    def fold(self, face: str, value: Tensor | float) -> Tensor | float:
        """The top value if one face had another value, from the recorded values of all other nodes.

        Args:
            face: Path of the face.
            value: [B, N] value, or +-math.inf.

        Returns:
            [B, N] tensor, or +-math.inf if nothing else bounds the top value.
        """
        child = face
        for node in self.ancestors(face):
            value = self._fold_node(node, child, value)
            child = node.path
        return value

    def _fold_node(
        self, node: Node, child: str, value: Tensor | float
    ) -> Tensor | float:
        """The value of one node if its child had another value."""
        if node.op in SAME_VALUE_OPS:
            return value
        if node.op == "inverse":
            return -value
        if node.op == "scale":
            return value if _is_infinite(value) else value * _scale_factor(node)
        if node.op in SHARP_BOX_OPS | EXACT_BOX_OPS:
            return self._fold_box(node, child, value)

        value = _child_sign(node, child) * value
        others = [
            _child_sign(node, other) * self.value(other)
            for other in node.children
            if other != child
        ]
        if node.op == "select":
            info = node.shape.tap_info
            assert info is not None and info.is_min is not None, "a select has is_min"
            smallest, largest = _smallest([value, *others]), _largest([value, *others])
            like = others[0]
            chosen = torch.where(
                info.is_min.reshape(-1, 1),
                torch.as_tensor(smallest, dtype=like.dtype, device=like.device),
                torch.as_tensor(largest, dtype=like.dtype, device=like.device),
            )
            # the wedge of a full revolve: a constant far below, the angle caps do not count
            now = self.value(node.path)
            return torch.where(now <= -FAR_BELOW, now, chosen)
        if node.op in MIN_OPS:
            return _smallest([value, *others])
        return _largest([value, *others])

    def _fold_box(
        self, node: Node, child: str, value: Tensor | float
    ) -> Tensor | float:
        """A box or rectangle: the max of its faces, and the Euclidean distance outside if it is exact."""
        values = [value if c == child else self.value(c) for c in node.children]
        per_axis = [
            _largest([plus, minus]) for plus, minus in zip(values[::2], values[1::2])
        ]
        largest = _largest(per_axis)
        if _is_infinite(largest) or node.op in SHARP_BOX_OPS:
            return largest
        outside = torch.stack(per_axis, dim=-1).clamp(min=0).norm(dim=-1)
        return torch.where(largest > 0, outside, largest)

    def face_field(self, face: str) -> Callable[[Tensor], Tensor]:
        """A face's value as a function of points where the top receives them: [B, N, 3] -> [B, N].

        It runs only the face, at points moved by the transforms on its path (Shape.point_map).
        """
        leaf = self.nodes[face].shape
        to_face: Affine | None = None
        if any(node.shape.point_map is not None for node in self.ancestors(face)):
            objects = {path: node.shape for path, node in self.nodes.items()}
            to_face = compose_frame(self, objects, face, 1, self.points)

        def field_at(points: Tensor) -> Tensor:
            local = points if to_face is None else to_face.apply(points)
            # not leaf(points): a node call hook must not see this call as a node of the tree
            return Shape._eval(leaf, local)

        return field_at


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


def _largest(values: list[Tensor | float]) -> Tensor | float:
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


def _smallest(values: list[Tensor | float]) -> Tensor | float:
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
