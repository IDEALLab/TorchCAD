"""Named taps (node IR v1): the field of any named TorchCAD node as an extra kernel output.

A tap is the value that a named node (a YAML shape: leaf or CSG node) returns to its
parent, per point and design. How it works:
- During the trace, `record` sets torchcad.core.node_call_hook. Every call
  of a named Shape gets a path (names of the named calls on the stack, "/"-joined) and
  its output tensor is kept.
- node_program traces once and returns the bodies and every node output. The frontend
  lowers them as usual: each node becomes one tape output "tap:<path>". No new op.
  Marked loops (fixed_iterations) are rolled while lowering, as without taps.
- NodeProgram.with_taps keeps the bodies and the requested taps (keep_outputs). A different
  tap set needs no new trace, only a new kernel.
- A node table (path -> name, kind, parent, children, owned instructions) sits next to the
  unchanged scalar tape. Margins and burial are computed in torch from child taps.

Leaf identity: a tap is a tape output, not an instruction. Two identical leaves are two
instruction chains in the frontend tape (the builder merges input ops only); passes.cse
may merge them later, then two output names point at one value. Both names stay.
"""

from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import torch
from torch import Tensor

from torchcad.compiler.frontend.lower import Lowered, lower_fn
from torchcad.compiler.ir import Tape, keep_outputs
from torchcad.compiler.ops import INPUT_OPS
from torchcad.compiler.program import CompiledProgram, body_outputs, numeric_params
from torchcad.core import (
    FilletTap,
    Shape,
    TapInfo,
    node_call_hook,
    recording_taps,
)
from torchcad.loader import load_yaml
from torchcad.program import CADProgram, import_spec
from torchcad.stdlib.primitives import FACE_NAMES

# tape output name of a tap: TAP_PREFIX + path
TAP_PREFIX = "tap:"
# key of the [n_taps, B, N] tensor in the output dict of a compiled program
TAPS = "taps"
# value = min over children ("min": a node inside a primitive or op, TapInfo.kind)
MIN_KINDS = {"union", "min"}
# min or max per design (TapInfo.is_min)
SELECT_KINDS = {"select"}
# blend_union of two shapes: a min where its children differ by >= radius, else the strip (kind exp: an effective
# radius, see blend_union.EXP_TOL)
BLEND_KINDS = {"blend_cubic", "blend_exp"}
# no margins
SMOOTH_MAX_KINDS = {"smooth_intersection", "smooth_difference"}
# (1 - t) start + t end of a loft's two profiles: its faces are the pairs (sharp.faces); no margin row
LOFT_KINDS = {"loft_side"}
# round single edges: the round faces are named nodes next to the shape, with the margins as taps (stdlib fillet)
FILLET_KINDS = {"fillet"}
# a named node that holds a part of a margin, no face
MARGIN_KINDS = {"fillet_margin"}
# FilletTap.role of the nodes that only a margin reads: each one folds the whole shape with every round edge again
MARGIN_ROLES = {"margin", "lost", "clash"}
# value = max over children (difference: children 1.. negated)
MAX_KINDS = {
    "intersection",
    "difference",
    "box",  # its faces own where the max of them is 0; the exact box only differs outside
    "box_sharp",
    "extrude",  # max(2D shape, start, end)
    "loft",  # max(profile, start, end); two different profiles: max(side, start, end)
    "ruled_loft",  # max(profile, start, end)
    "revolve",  # max(swept, wedge) for partial designs; a full revolve has only swept
    "max",  # a node inside a primitive or op (TapInfo.kind)
    "rectangle",  # its 4 edges, as the box
    "rectangle_sharp",
    "cst_airfoil_2d",  # its upper, lower and te edges, as the rectangle (the exact SDF only differs off the surface)
    "cst_wing",  # its upper, lower, te, tip (and root) faces
}
# YAML primitives whose node is their one face (2D: its edge), by type
FACE_TYPES = {
    "circle": "round",
    # freeform: no plane, no axis. The whole surface of the primitive is the face (CST: named faces, MAX_KINDS).
    "sphere": "freeform",
    "neural3d": "freeform",
    "bezier_surface": "freeform",
    # free: a 2D edge that is neither straight nor a circle. Extruded: freeform. Revolved: axial.
    "neural2d": "free",
    "bezier_halfplane": "free",
    # all round edges and corners of the op together. Each one is a face of its own too (face_name).
    "fillet": "fillet",
}
# 2D edge kind -> kind of the side face extrude makes of it
EXTRUDED = {"round": "axial", "straight": "flat", "free": "freeform"}
# ops that pass their child's field unchanged
SAME_FIELD = {"add_port"}
# box faces, rectangle edges: name -> axis of the normal
NORMAL_AXIS = {name: axis for axis, pair in FACE_NAMES.items() for name in pair}


@dataclass
class NodeInfo:
    """One call of a named node.

    Attributes:
        path: Names of the named calls from the body down to this one, "/"-joined
            ("#k" appended for the k-th call of the same name under the same parent).
        name: YAML shape name.
        kind: YAML type (union, sphere, ...), None if not in the program's shapes section
            or a face.
        parent: Path of the named caller, None for a body.
        children: Paths of the named nodes this call called, in call order.
        tappable: True if the output is one value per point and design ([B, N]).
        own_instrs: Indices of the instructions this call owns (see _owned_instrs) in
            NodeProgram.full's tape. For later pruning.
        face: Label of a face: "flat", "axial", "freeform" (3D) or "round", "straight", "free" (a 2D edge), from
            TapInfo.face or FACE_TYPES, else None. face_kind gives the 3D kind on the face's path.
    """

    path: str
    name: str
    kind: str | None
    parent: str | None
    children: list[str] = field(default_factory=list)
    face: str | None = None
    # a transform with a point map (Shape.point_map)
    affine: bool = False
    # ... that keeps angles for all params (TapInfo.similarity)
    similarity: bool = False
    # TapInfo.axis_index: the coordinate axis of its declared axis, its normal or its rotation, else None
    axis_index: int | None = None
    # SELECT_KINDS only: [B] bool, True where the node is a min
    is_min: Tensor | None = None
    # BLEND_KINDS only: [B] blend radius
    radius: Tensor | None = None
    # nodes that a fillet calls next to its shape: what they hold
    fillet: FilletTap | None = None
    tappable: bool = True
    own_instrs: tuple[int, ...] = ()


@dataclass(frozen=True)
class NodeTable:
    """The named node calls of one program evaluation, in call order."""

    nodes: dict[str, NodeInfo]

    def resolve(self, tap: str) -> str:
        """Path of a tap request: a full path, a node name used by exactly one call, or the name of a face in labels
        (see face_name: "part/plate/top" below a fillet, a round face "rounded[plate/top,plate/right]").

        Args:
            tap: Path or name.

        Returns:
            Path.

        Raises:
            KeyError: Unknown, or a name with several calls (the message lists their paths).
        """
        if tap in self.nodes:
            return tap
        paths = [p for p, n in self.nodes.items() if n.name == tap]
        paths = paths or [p for p in self.nodes if face_name(self, p) == tap]
        if len(paths) != 1:
            found = (
                "no node with this path or name"
                if not paths
                else "several calls: " + ", ".join(paths)
            )
            raise KeyError(f"tap {tap!r}: {found}; give a path")
        return paths[0]

    def leaves(self) -> list[str]:
        """Paths of the named nodes that call no other named node (faces)."""
        return [
            p
            for p, n in self.nodes.items()
            if not n.children and n.kind not in MARGIN_KINDS
        ]


class Recorder:
    """Collects named node calls while active (see record).

    Attributes:
        nodes: Path -> NodeInfo, in call order.
        values: Path -> output tensor of the call.
        objects: Path -> the Shape that was called.
        inputs: Path -> the points the call received, [B, N, 3] (B = 1 if shared).
        only: Paths to evaluate, or None (all). See record.
        margins: False: the MARGIN_ROLES nodes are not evaluated. See record.

    Node kinds come from the YAML of the program the node was written in: a node of an imported file
    (`import:`, see CADProgram) takes its kind from that file. An imported shape is called as
    "ns.name" (ns: the import's namespace), and every node below it belongs to that file.
    """

    def __init__(
        self,
        prog: CADProgram,
        only: Iterable[str] | None = None,
        margins: bool = True,
    ) -> None:
        self.only = None if only is None else tuple(only)
        self.margins = margins
        self.scopes: list[Scope] = [
            Scope.of(prog.config, getattr(prog, "_yaml_dir", None))
        ]  # per open call
        self.stack: list[str] = []
        self.nodes: dict[str, NodeInfo] = {}
        self.values: dict[str, Tensor] = {}
        self.objects: dict[str, Shape] = {}
        self.inputs: dict[str, Tensor] = {}

    def call(
        self, shape: Shape, points: Tensor, call: Callable[[Shape, Tensor], Tensor]
    ) -> Tensor:
        """Run one named Shape call and record it (torchcad.core.node_call_hook contract).

        Args:
            shape: Named Shape.
            points: Its input points.
            call: Shape._eval; called once.

        Returns:
            The Shape's output, unchanged.
        """
        name = shape.name
        assert name is not None, "only named nodes are recorded"
        scope, local = self.scopes[-1], name
        ns, _, rest = name.partition(".")
        if (
            rest and ns in scope.imports
        ):  # an imported shape: it and its nodes are written in the sub-file
            scope, local = scope.sub(ns), rest
        parent = self.stack[-1] if self.stack else None
        base = f"{parent}/{name}" if parent else name
        path, k = base, 1
        while path in self.nodes:
            k += 1
            path = f"{base}#{k}"
        info = shape.tap_info or TapInfo()
        # a face "top" is not a YAML shape "top"
        kind = info.kind or (None if info.face else scope.kinds.get(local))
        self.nodes[path] = NodeInfo(
            path,
            name,
            kind,
            parent,
            face=info.face or FACE_TYPES.get(kind or ""),
            affine=shape.point_map is not None,
            similarity=info.similarity,
            axis_index=info.axis_index,
            is_min=None if info.is_min is None else info.is_min.reshape(-1),
            radius=info.radius,
            fillet=info.fillet,
        )
        if parent is not None:
            self.nodes[parent].children.append(path)
        is_margin = info.fillet is not None and info.fillet.role in MARGIN_ROLES
        if (is_margin and not self.margins) or (
            self.only is not None
            and not any(_related(path, target) for target in self.only)
        ):
            self.objects[path] = shape
            self.inputs[path] = points if points.dim() == 3 else points[None]
            designs = max(
                shape.batch_size or 1, points.shape[0] if points.dim() == 3 else 1
            )
            return points.new_zeros(
                designs, points.shape[-2]
            )  # not evaluated: only its parent reads it
        self.stack.append(path)
        self.scopes.append(scope)
        try:
            out = call(shape, points)
        finally:
            self.stack.pop()
            self.scopes.pop()
        self.nodes[path].tappable = out.dim() == 2 and out.shape[-1] == points.shape[-2]
        if self.only is None or any(_below(path, target) for target in self.only):
            self.values[path] = (
                out  # an ancestor's value read pruned siblings: not stored
            )
        self.objects[path] = shape
        self.inputs[path] = points if points.dim() == 3 else points[None]
        return out


def _below(path: str, target: str) -> bool:
    """path is target or a node below it."""
    return path == target or path.startswith(target + "/")


def _related(path: str, target: str) -> bool:
    """path is target, below it, or on the way to it."""
    return _below(path, target) or target.startswith(path + "/")


@dataclass
class Scope:
    """The shapes written in one YAML file: name -> type, and its imports (namespace -> spec), loaded on use."""

    kinds: dict[str, str | None]
    imports: dict
    folder: Path | None
    subs: dict[str, "Scope"] = field(default_factory=dict)

    @staticmethod
    def of(config: dict, folder: Path | None) -> "Scope":
        shapes = config.get("shapes", {})
        kinds = {
            name: d.get("type") for name, d in shapes.items() if isinstance(d, dict)
        }
        return Scope(kinds, config.get("import") or {}, folder)

    def sub(self, ns: str) -> "Scope":
        """The imported file of namespace ns (relative to this file's folder, as CADProgram loads it)."""
        if ns not in self.subs:
            file_path, _ = import_spec(self.imports[ns])
            path = Path(file_path)
            if self.folder is not None:
                path = Path(self.folder) / path
            self.subs[ns] = Scope.of(load_yaml(path), path.parent)
        return self.subs[ns]


@contextmanager
def record(
    prog: CADProgram, only: Iterable[str] | None = None, margins: bool = True
) -> Iterator[Recorder]:
    """Record every named Shape call (eager or traced) while the context is open.

    Sets torchcad.core.node_call_hook (a context variable: thread- and task-safe). Unnamed
    Shapes (built inside a primitive) are transparent: their named callees get the named
    caller as parent.

    With `only`, a node that is not a target, not below one and not on the way to one is not
    evaluated: it is in the table, but returns zeros. Its ancestors then compute with those zeros,
    so only the values of the targets and the nodes below them are recorded. The targets' values
    and gradients are those of the full walk (each node's points come from its ancestors only).

    Args:
        prog: Program whose YAML gives the node kinds.
        only: Node paths to evaluate (as the recorder names them), or None: all. Eager only.
        margins: False: what a fillet computes only for margins (MARGIN_ROLES) is in the table, but not evaluated.
            No other value reads it. Eager only.

    Yields:
        The Recorder.

    Raises:
        RuntimeError: `only` or margins=False while a compiler trace is active (the zeros would be in the kernel).
    """
    if (only is not None or not margins) and _tracing():
        raise RuntimeError(
            "taps.record(only=..., margins=False) is eager only: a compiler trace is active."
        )
    rec = Recorder(prog, only, margins)
    token = node_call_hook.set(rec.call)
    recording = recording_taps.set(True)
    try:
        yield rec
    finally:
        recording_taps.reset(recording)
        node_call_hook.reset(token)


def _tracing() -> bool:
    """True while torchcad.compiler.frontend.record traces."""
    from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

    from .frontend.record import _Recorder

    return any(
        isinstance(mode, _Recorder) for mode in _get_current_dispatch_mode_stack()
    )


def eager_taps(
    prog: CADProgram, points: Tensor, values: dict[str, Tensor]
) -> tuple[dict[str, Tensor], Recorder]:
    """Eager body fields and the eager output of every named node call (reference and fallback).

    Args:
        prog: Program.
        points: [N, 3] points.
        values: Param name -> [B, K] tensor.

    Returns:
        (body name -> [B, N], Recorder with the node table and values).
    """
    with record(prog) as rec:
        bodies = body_outputs(prog, points, values)
    return bodies, rec


def has_taps(tape: Tape) -> bool:
    """True if the tape has a tap output (torch_ops then uses the full VJP, not the blocked one)."""
    return any(name.startswith(TAP_PREFIX) for name, _ in tape.outputs)


def _common_ancestor(a: str | None, b: str) -> str:
    """Deepest node path that is a or an ancestor of a and of b ("" if none: different bodies); a None = unset."""
    if a is None:
        return b
    common = []
    for x, y in zip(a.split("/"), b.split("/")):
        if x != y:
            break
        common.append(x)
    return "/".join(common)


def _owned_instrs(tape: Tape) -> dict[str, tuple[int, ...]]:
    """Per node: the instructions it owns. A tap's output instruction belongs to the tap. Any other
    instruction belongs to the common ancestor of the owners of the instructions that read it.

    So a node owns what its named children do not compute, plus values its children share
    (e.g. a point view used by every leaf belongs to their common parent). Input ops and
    values shared by several bodies belong to no node. Owned instructions are not contiguous in
    general: a Shape's build-time param work (e.g. box half sizes) is traced before any call.

    Args:
        tape: Tape with a "tap:<path>" output per tappable node.

    Returns:
        Path -> owned instruction indices (ascending), only for nodes that own any.
    """
    # a tap's output instruction: the tap, not the parent that reads it
    tap_owner: dict[int, str] = {}
    for name, k in tape.outputs:
        if name.startswith(TAP_PREFIX):
            path, other = name[len(TAP_PREFIX) :], tap_owner.get(k)
            common = _common_ancestor(other, path)
            # nested, e.g. a node that returns its child unchanged
            if other is not None and common in (other, path):
                tap_owner[k] = max(other, path, key=len)
            else:
                tap_owner[k] = common
    owner: list[str | None] = [None] * len(tape.instrs)
    owned: dict[str, list[int]] = {}
    for k in reversed(range(len(tape.instrs))):
        own = owner[k] = tap_owner.get(k, owner[k])
        if own is None or tape.instrs[k].op in INPUT_OPS:
            continue
        for a in tape.instrs[k].args:
            owner[a] = _common_ancestor(owner[a], own)
        if own:
            owned.setdefault(own, []).append(k)
    return {path: tuple(reversed(ks)) for path, ks in owned.items()}


@dataclass(frozen=True)
class NodeProgram:
    """A program lowered once with every tappable node as an output.

    Attributes:
        full: Compiled program whose tape has the body outputs, then "tap:<path>" per node.
        table: Node table of the trace.
    """

    full: CompiledProgram
    table: NodeTable
    _by_taps: dict[tuple[str, ...], CompiledProgram] = field(
        default_factory=dict, compare=False, repr=False
    )

    def with_taps(self, taps: list[str]) -> CompiledProgram:
        """Compiled program with the body outputs and the requested taps (cached per tap set).

        Dead code (taps not requested) is removed from the full tape.

        Args:
            taps: Paths or unique names.

        Returns:
            CompiledProgram; tape outputs: bodies, then "tap:<path>" in request order.

        Raises:
            KeyError: Unknown or ambiguous name.
            ValueError: A tap requested twice, or a node that is not tappable.
        """
        paths = tuple(self.table.resolve(t) for t in taps)
        if len(set(paths)) != len(paths):
            raise ValueError(f"tap requested twice: {list(paths)}")
        for p in paths:
            if not self.table.nodes[p].tappable:
                raise ValueError(
                    f"tap {p!r}: output is not one value per point and design (not tappable in v1)"
                )
        if paths not in self._by_taps:
            full = self.full
            bodies = [
                n for n, _ in full.lowered.tape.outputs if not n.startswith(TAP_PREFIX)
            ]
            if TAPS in bodies:
                raise ValueError(
                    f"a body is named {TAPS!r}, which is the key of the taps output"
                )
            tape = keep_outputs(
                full.lowered.tape, bodies + [TAP_PREFIX + p for p in paths]
            )
            lowered = Lowered(tape, full.lowered.check_tape, full.lowered.param_slots)
            self._by_taps[paths] = CompiledProgram(
                full.prog,
                lowered,
                full.defaults,
                full.lowered_device,
                full.lowered_dtype,
                nodes=self.table,
            )
        return self._by_taps[paths]


def node_program(prog: CADProgram, device: str, dtype: torch.dtype) -> NodeProgram:
    """Trace the program once with every body and tappable node as outputs (the caller caches it).

    Args:
        prog: Program, loaded on device.
        device: Device of the program and the points.
        dtype: Point and param dtype.

    Returns:
        NodeProgram.
    """
    defaults = numeric_params(prog, device, dtype)
    recorders: list[Recorder] = []

    def fn(points: Tensor, values: dict[str, Tensor]) -> dict[str, Tensor]:
        bodies, rec = eager_taps(prog, points, values)
        recorders.append(rec)
        return bodies | {
            TAP_PREFIX + p: rec.values[p] for p, n in rec.nodes.items() if n.tappable
        }

    lowered = lower_fn(fn, defaults, device, dtype)
    rec = recorders[-1]
    for path, instrs in _owned_instrs(lowered.tape).items():
        rec.nodes[path].own_instrs = instrs
    table = NodeTable(rec.nodes)
    return NodeProgram(
        CompiledProgram(prog, lowered, defaults, device, dtype, nodes=table), table
    )


def face_kind(table: NodeTable, face: str) -> str | None:
    """3D kind of a face: its label, turned by the 2D -> 3D op above it, checked against a whitelist.

    extrude: a round edge -> axial, a straight edge -> flat, a free edge -> freeform. revolve: a straight edge whose normal is along
    the revolve axis -> flat (an annulus), any other edge -> axial (cylinder, cone, torus). A rotate between the edge
    and the revolve may turn the edge, so its straight edges -> axial. Kinds come from the structure only, never
    from param values.

    Every op from the face up to its body must keep the kind: CSG nodes (union, intersection, difference, box,
    rectangle, extrude, revolve), ops that pass the field unchanged (SAME_FIELD), and transforms with a point
    map (any affine map keeps a flat face flat and a freeform face freeform; a round face needs a similarity:
    translate, rotate, mirror, uniform scale).

    Args:
        table: Node table.
        face: Leaf path or unique name.

    Returns:
        "flat", "axial", "freeform", a 2D label if no op lifts it, or None (not a face).

    Raises:
        ValueError: An op on the face's path that is not on the whitelist for its kind.
        NotImplementedError: A fillet or one of its round faces: it has no kind that a constraint can use.
    """
    path = table.resolve(face)
    node = table.nodes[path]
    kind = node.face
    if kind is None:
        return None
    if node.kind in FILLET_KINDS:
        raise NotImplementedError(
            f"face {path!r} is a fillet, all its round edges: constraints on a fillet face are not supported. Use one of "
            "the faces next to it."
        )
    if node.fillet is not None:
        raise NotImplementedError(
            f"face {face_name(table, path)!r} is a round edge of fillet {node.parent!r}: constraints on a fillet face "
            "are not supported. Use one of the faces next to it."
        )
    normal = NORMAL_AXIS.get(node.name)
    turned = False  # a rotate between a 2D edge and its lift
    while node.parent is not None:
        node = table.nodes[node.parent]
        if node.kind == "extrude":
            kind = EXTRUDED.get(kind, kind)
        elif node.kind == "revolve":
            if kind in ("straight", "round", "free"):
                flat = kind == "straight" and not turned and normal == node.axis_index
                kind = "flat" if flat else "axial"
        elif (
            node.kind
            in MIN_KINDS
            | MAX_KINDS
            | SELECT_KINDS
            | BLEND_KINDS
            | LOFT_KINDS
            | FILLET_KINDS
            | SAME_FIELD
        ):
            pass
        elif node.affine and (
            node.similarity or kind in ("flat", "straight", "freeform", "free")
        ):
            turned = turned or (node.kind == "rotate" and kind in ("straight", "round"))
        else:
            what = "keeps angles" if node.affine else "keeps faces"
            raise ValueError(
                f"face {path!r} ({kind}) passes through {node.kind or 'op'} {node.path!r}, which is not known to "
                f"keep its kind: not an op that {what}. Supported on a face's path: union, intersection, "
                "difference, extrude, revolve, translate, rotate, mirror, scale (uniform for round faces), "
                "add_port."
            )
    return kind


def face_axis(prog, face: str) -> tuple[Tensor, Tensor]:
    """World axis of an axial face, per design: (point [B, 3], unit direction [B, 3]). Keeps the graph to the params.

    The node that makes the face round declares the axis in its own points (TapInfo.axis): the revolve above the
    face if there is one, else the face itself (a circle under an extrude: center and plane normal).
    frames.frame maps it to the world exactly. Nothing is carried through the ops on the way.

    Args:
        prog: CADProgram.
        face: Leaf path or unique name.

    Raises:
        ValueError: The face is not axial, or no node declares its axis.
    """
    from torchcad.frames import frame

    with record(prog) as recorder:
        body_outputs(prog, torch.zeros(1, 3), {})
    table = NodeTable(recorder.nodes)
    path = table.resolve(face)
    kind = face_kind(table, path)
    declarer = path
    node = table.nodes[path]
    while node.parent is not None:
        node = table.nodes[node.parent]
        if node.kind == "revolve":
            declarer = node.path
    info = recorder.objects[declarer].tap_info
    declare = None if info is None else info.axis
    if kind != "axial" or declare is None:
        raise ValueError(
            f"face {path!r} is {kind}, it has no axis (axial faces: a circle under an extrude, a revolve's sides)"
        )
    to_local = frame(prog, declarer)
    point, direction = declare()
    inverse = torch.linalg.inv(to_local.matrix)  # local = M world + offset
    point = (inverse @ (point.to(inverse.dtype) - to_local.offset)[..., None])[..., 0]
    direction = (inverse @ direction.to(inverse.dtype)[..., None])[..., 0]
    return point, direction / direction.norm(dim=-1, keepdim=True)


# ---- margins in torch from child taps (per min/max node on a face's path) ----


def path_nodes(table: NodeTable, face: str) -> Iterator[tuple[NodeInfo, str]]:
    """(min/max or fillet node, its child towards the face), from the face up to the body.

    Nodes with one named child (transforms) are skipped: the branch value passes through.

    Args:
        table: Node table.
        face: Leaf path or unique name.

    Yields:
        (node, path of its child on the way to the face).

    Raises:
        NotImplementedError: A node with several children that is not union, intersection or difference.
    """
    child = table.resolve(face)
    while (parent := table.nodes[child].parent) is not None:
        node = table.nodes[parent]
        if len(node.children) > 1:
            if node.kind in SMOOTH_MAX_KINDS:
                raise NotImplementedError(
                    f"margin of face {face!r} through {node.kind} node {node.path!r}: feature_mesh does not "
                    f"support {node.kind} (its exp blend strip is wide and meshes badly); use prog.mesh"
                )
            if (
                node.kind
                not in MIN_KINDS
                | MAX_KINDS
                | SELECT_KINDS
                | BLEND_KINDS
                | LOFT_KINDS
                | FILLET_KINDS
            ):
                raise NotImplementedError(
                    f"margin of face {face!r} through {node.kind!r} node {node.path!r}: "
                    "only union, intersection, difference and blend_union of two shapes have margins"
                )
            yield node, child
        child = node.path


def face_name(table: NodeTable, path: str) -> str:
    """The name of a face in labels: its path without the fillet nodes above it. A fillet leaves the faces of its shape
    where they are, so they keep their names: "part/plate/top" stays "part/plate/top" below a fillet "rounded", not
    "rounded/part/plate/top". A round edge is its fillet node and the faces it touches, with their paths below the
    filleted shape: "rounded[plate/top,plate/right]". If two faces would get the same name, both keep their paths."""
    name = _shown_name(table, path)
    same = [p for p in table.nodes if p != path and _shown_name(table, p) == name]
    return path if same else name


def _shown_name(table: NodeTable, path: str) -> str:
    """face_name before the check that it is the only one."""
    node = table.nodes[path]
    if node.fillet is not None and node.fillet.role == "face":
        assert node.parent is not None, "a fillet calls its faces"
        faces = (f.partition("/")[2] for f in node.fillet.faces)
        return f"{_without_fillets(table, node.parent)}[{','.join(faces)}]"
    return _without_fillets(table, path)


def _without_fillets(table: NodeTable, path: str) -> str:
    """A path without the fillet nodes above its last node."""
    parts = path.split("/")
    kept = [
        part
        for i, part in enumerate(parts[:-1])
        if table.nodes["/".join(parts[: i + 1])].kind not in FILLET_KINDS
    ]
    return "/".join([*kept, parts[-1]])


def round_faces(table: NodeTable, fillet: str) -> list[str]:
    """Paths of the round edges and corners of a fillet node."""
    return [
        path
        for path in table.nodes[fillet].children
        if (info := table.nodes[path].fillet) is not None and info.role == "face"
    ]


@dataclass(frozen=True)
class FilletMargins:
    """The taps in the margin of one face that a fillet node on its path holds.

    A round face: max(margin, -side of every side). A face of the sharp shape, with `rows` the margins at the nodes
    from its unit up to the fillet: min(max(*rows, lost), margin). The min lets a face grow where a round edge ends
    on it. The rows know coincident siblings, `margin` does not.

    Attributes:
        margin: Path of the tap that is < 0 where the face is the surface.
        sides: Round face only: path of the tap -> the face past the seam where it is zero.
        lost: Sharp face only: path of the part of the margin that comes from round edges.
        unit: Sharp face only: the face, or the node above it that the fillet cannot look into (e.g. a shell). The
            rows inside it are not in the min.
    """

    margin: str
    sides: dict[str, str] = field(default_factory=dict)
    lost: str | None = None
    unit: str | None = None


def fillet_margins(table: NodeTable, node: NodeInfo, face: str) -> FilletMargins:
    """The margin taps of a face at a fillet node on its path.

    Args:
        table: Node table.
        node: The fillet node.
        face: Path of the face, below the node.
    """
    taps = [(p, info) for p in node.children if (info := table.nodes[p].fillet)]
    own = table.nodes[face].fillet
    if own is not None and table.nodes[face].parent == node.path:
        mine = {info.role: p for p, info in taps if info.faces == own.faces}
        # a face of the shape by its path, a round edge by the faces it touches
        edges = {info.faces: p for p, info in taps if info.role == "face"}
        sides = {
            p: edges.get(info.beyond, f"{node.path}/{info.beyond[0]}")
            for p, info in taps
            if info.faces == own.faces and info.role == "side"
        }
        return FilletMargins(mine["margin"], sides)
    lost = {info.faces[0]: p for p, info in taps if info.role == "lost"}
    margins = {info.faces: p for p, info in taps if info.role == "margin"}
    for name, path in lost.items():
        unit = f"{node.path}/{name}"
        if _below(face, unit):
            return FilletMargins(margins[(name,)], lost=path, unit=unit)
    raise KeyError(f"face {face!r} is not below fillet node {node.path!r}")


def margin_taps(table: NodeTable, face: str) -> list[str]:
    """The taps needed for the margins of one face: every child of every min/max node on its path, and the margin
    taps of every fillet node.

    Args:
        table: Node table.
        face: Leaf path or unique name.

    Returns:
        Paths, without repeats, from the leaf up.
    """
    out: list[str] = []
    own = table.nodes[table.resolve(face)]
    if own.kind in FILLET_KINDS:
        read = [t for f in round_faces(table, own.path) for t in margin_taps(table, f)]
        return list(dict.fromkeys(read))
    # a blend strip: its own condition reads its two children
    if own.kind in BLEND_KINDS:
        out += own.children
    for node, _ in path_nodes(table, face):
        if node.kind in FILLET_KINDS:
            found = fillet_margins(table, node, own.path)
            read = [found.margin, *found.sides]
            read += [found.lost] if found.lost is not None else []
        else:
            read = node.children
        out += [c for c in read if c not in out]
    return out


# the coincident-sibling rule of node_margins (with points)
# a sibling whose value is closer than TIE to the face's own branch ties with it
TIE = 1e-5
# 1 - n_sibling . n_face below this (about 2.6 deg): a tied sibling is the same surface
SAME_NORMAL = 1e-3
# how far a coincident sibling is moved out of the way (finite: no inf in slopes)
FAR = 1.0
# nodes whose children are their own faces: two of them tie only on an edge, never as one surface
OWN_FACES = {"box", "box_sharp", "rectangle", "rectangle_sharp"}


class _TapNormals:
    """Unit gradients of taps at the points they were recorded at, [B, N, 3], detached, on first use only."""

    def __init__(self, points: Tensor, values: Mapping[str, Tensor]) -> None:
        self.points, self.values = points, values
        self.done: dict[str, Tensor] = {}

    def __getitem__(self, path: str) -> Tensor:
        if path not in self.done:
            with torch.enable_grad():
                (gradient,) = torch.autograd.grad(
                    self.values[path].sum(), self.points, retain_graph=True
                )
            self.done[path] = gradient / (gradient.norm(dim=-1, keepdim=True) + 1e-12)
        return self.done[path]


def node_margins(
    table: NodeTable,
    values: Mapping[str, Tensor],
    face: str,
    points: Tensor | None = None,
) -> list[Tensor]:
    """Margin of a face at every min/max node on its path, leaf first.

    Union: mine - min(siblings). Intersection, difference: max(siblings) - mine, where a
    subtracted child's branch value is its negated tap. Blend: mine - other + radius (a child is
    the surface only where the other is at least radius above it). A blend strip (the face is the
    blend node itself) first: |a - b| - radius, its two children. Fillet: see FilletMargins. If the face is the
    fillet node itself: one margin, the smallest of its round faces (it owns where any of them does).

    Coincident siblings (with points): at a union, intersection, difference or select node, a
    sibling that ties with the face's branch (|difference| < TIE) and has the same normal
    (1 - n . n' < SAME_NORMAL) is the same surface, e.g. the coplanar bottoms of two boxes in a
    union. It does not count: it is moved FAR out of the way. The faces of one box (OWN_FACES)
    tie only on its edges and are never one surface.

    Args:
        table: Node table.
        values: Path -> tap value [B, N] (at least margin_taps(table, face)).
        face: Leaf path or unique name.
        points: The [B, N, 3] points the values were recorded at, with the graph from them to the
            values (requires_grad). None: no coincident rule.

    Returns:
        One [B, N] tensor per node.
    """
    out = []
    normals = None if points is None else _TapNormals(points, values)
    own = table.nodes[table.resolve(face)]
    if own.kind in FILLET_KINDS:
        parts = [margin(table, values, f, points) for f in round_faces(table, own.path)]
        return [torch.stack(parts).amin(dim=0)]
    if own.kind in BLEND_KINDS:
        assert own.radius is not None, "a blend node records its radius"
        first, second = (values[c] for c in own.children)
        out.append((first - second).abs() - own.radius[:, None])
    # nodes of the margins in out
    at = [own.path] * len(out)
    for node, child in path_nodes(table, face):
        if node.kind in FILLET_KINDS:
            found = fillet_margins(table, node, own.path)
            if found.lost is None or found.unit is None:
                out += [-values[side] for side in found.sides]
                out.append(values[found.margin])
            else:
                out.append(values[found.lost])
                at.append(node.path)
                out = [
                    v
                    if _below(p, found.unit)
                    else torch.minimum(v, values[found.margin])
                    for v, p in zip(out, at)
                ]
            at += [node.path] * (len(out) - len(at))
            continue
        # a profile face: its margin covers every pair (face, *)
        if node.kind in LOFT_KINDS:
            continue
        sign = [
            -1.0 if node.kind == "difference" and i > 0 else 1.0
            for i in range(len(node.children))
        ]
        branch = [s * values[c] for s, c in zip(sign, node.children)]
        i = node.children.index(child)
        mine = branch[i]
        if node.kind in SELECT_KINDS:
            assert node.is_min is not None, "a select node records is_min"
            is_min = node.is_min[:, None]
        else:
            is_min = torch.tensor(node.kind in MIN_KINDS)
        others = []
        for j, c in enumerate(node.children):
            if j == i:
                continue
            value = branch[j]
            if normals is not None and node.kind not in BLEND_KINDS | OWN_FACES:
                same = (value - mine).detach().abs() < TIE
                if (
                    same.any()
                ):  # a tie: the normals tell one surface from two that cross
                    cos = sign[j] * sign[i] * (normals[c] * normals[child]).sum(-1)
                    same = same & (1 - cos < SAME_NORMAL)
                away = mine.detach() + torch.where(is_min, FAR, -FAR)
                value = torch.where(same, away, value)
            others.append(value)
        siblings = torch.stack(others)
        as_min = mine - siblings.amin(dim=0)
        as_max = siblings.amax(dim=0) - mine
        if node.kind in SELECT_KINDS:
            out.append(torch.where(is_min, as_min, as_max))
        elif node.kind in BLEND_KINDS:
            assert node.radius is not None, "a blend node records its radius"
            out.append(as_min + node.radius[:, None])
        else:
            out.append(as_min if node.kind in MIN_KINDS else as_max)
        at.append(node.path)
    return out


def margin(
    table: NodeTable,
    values: Mapping[str, Tensor],
    face: str,
    points: Tensor | None = None,
) -> Tensor:
    """Largest margin on the face's path, [B, N]: < 0 where the face is the surface (-inf: no min/max node).

    Args:
        table: Node table.
        values: Path -> tap value [B, N] (margin_taps(table, face); at least one).
        face: Leaf path or unique name.
        points: The [B, N, 3] points of the values, with their graph: coincident siblings do not count
            (see node_margins). None: every sibling counts.

    Returns:
        [B, N] tensor.
    """
    per_node = node_margins(table, values, face, points)
    if not per_node:  # the face is the whole surface
        return torch.full_like(next(iter(values.values())), -torch.inf)
    return torch.stack(per_node).amax(dim=0)


def burial(table: NodeTable, values: Mapping[str, Tensor], face: str) -> Tensor:
    """Sum of the positive margins on the face's path, [B, N]: zero where the face is the surface.

    Args:
        table: Node table.
        values: Path -> tap value [B, N].
        face: Leaf path or unique name.

    Returns:
        [B, N] tensor.
    """
    total = torch.zeros_like(next(iter(values.values())))
    for value in node_margins(table, values, face):
        total = total + torch.relu(value)
    return total
