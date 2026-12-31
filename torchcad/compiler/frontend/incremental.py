"""Incremental trace (on by default, TORCHCAD_INCR_TRACE=0 turns it off): after a YAML edit, re-record only changed nodes.

A trace (record.py) of a program runs each named node twice: its *build* (CADProgram._build_single_shape:
param expressions, literal tensors, children) and its *eval* (Shape.__call__ through node_call_hook). Each run is
a contiguous run of graph nodes. A fragment is what one fresh run gave:

- its free inputs (graph values it reads that it did not make), each with a rule to find it in a later trace:
  a param placeholder (by name), the points placeholder, the eval's points argument, a tensor of a reused Shape
  (same Python object), or a value a shared node returned (shared_body_outputs);
- its exports (values read after it: the eval's result, the tensors its Shape holds, ...);
- the log of TapeBuilder.emit calls its lowering made, with args as fragment-local or free-input references.

A later trace looks a node up before it builds it: key = (mode, device, dtype, batch size, param signature,
node name, its YAML definition); the fragment also lists the definitions of every node its build looked up
(checked on reuse). On a hit the build returns the cached Shape and records one FRAG graph node (args: free inputs;
getitem per export); the eval of that Shape records one FRAG node too. Lowering a FRAG node replays its emit log.
TapeBuilder.emit merges only input ops and replays them through emit, so the tape is the tape of a fresh trace
(same instructions, same order), as long as the lowering of the run would make the same emit calls: checked
on replay (Mismatch, then lower_fn drops all fragments and traces again).

Not reusable (recorded as fresh every time): a run that reads a value the rules above cannot find, writes into
a value it did not make (or one made in it is written outside), holds a marked loop (iterate regions), or
built a program-level cache (curves, workplanes, paths).
"""

import functools
import operator
import os
import types
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch import Tensor
from torch.fx import Node

from torchcad.compiler.ir import TapeBuilder

if TYPE_CHECKING:
    from torchcad.compiler.frontend.record import _Recorder

ENV = "TORCHCAD_INCR_TRACE"
VERIFY_ENV = "TORCHCAD_INCR_VERIFY"  # debug: every incremental lowering is checked against a fresh one
active: ContextVar["Session | None"] = ContextVar("incr_session", default=None)
STATS: Counter = Counter()  # process totals (bench and tests read them)


class Mismatch(Exception):
    """A fragment's replay would not give the fresh tape (lower_fn then drops all fragments and traces fresh)."""

    def __init__(self, message: str, frag: "Fragment | None" = None) -> None:
        super().__init__(message)
        self.frag = frag


def FRAG(inputs: tuple) -> None:
    """Graph target of a reused fragment (lower_fn replays it)."""
    raise RuntimeError("incremental FRAG node is lowered, never run")


def enabled() -> bool:
    """TORCHCAD_INCR_TRACE: on by default ("0" turns it off)."""
    return os.environ.get(ENV, "1") == "1"


# ---- data ----


@dataclass(eq=False)
class Export:
    """A value of a fragment read after it."""

    meta: object  # TensorMeta
    reads_inputs: bool
    internal: int  # users inside the run (effective count)
    bucket: int  # min(all users, 2) in the fresh graph (lower._split_views)
    tensor: Tensor | None = None  # build: the Shape's tensor (same object on reuse)
    constant: Tensor | None = None  # build: recorder constant of the tensor
    written: bool = (
        False  # build: its storage holds input-dependent values written in place
    )
    structure: object = None  # lowered value: ndarray shape (filled after lowering)
    available: bool = True  # False: dead when recorded (lower skipped it); reuse where it is read raises Mismatch
    passthrough: bool = True  # its lowering passed older values through (then _split_views depends on its users)
    refs: tuple = ()
    # its graph node while the trace is lowered (dropped after)
    node: Node | None = None


@dataclass(eq=False)
class Fragment:
    """One fresh run (see module docstring)."""

    kind: str  # "build" | "eval"
    name: str
    inputs: list = field(default_factory=list)  # resolution specs, in FRAG arg order
    input_meta: list = field(default_factory=list)
    weights: list = field(default_factory=list)
    exports: list = field(default_factory=list)
    ret: int | None = None  # eval: export index of the result
    events: list = field(default_factory=list)  # eval: abstract named-call events
    call_exports: list = field(
        default_factory=list
    )  # eval: export index per "call" event (flat order)
    shape: object = None  # build: the Shape
    deps: tuple = ()  # build: ((node name, definition hash), ...) of every node its build looked up
    children: list = field(default_factory=list)
    evals: list = field(default_factory=list)  # build: eval fragments of its Shape
    captured: list = field(
        default_factory=list
    )  # build: (spec, meta, tensor) its Shape holds but did not make
    cache_state: tuple = ()  # build: which program-level caches were unbuilt when it started
    cache_kind: str | None = (
        None  # a program-level cache (workplanes, curves) instead of a node
    )
    log: tuple | None = None
    ext_slots: tuple = ()
    ext_sig: tuple = ()
    ext_read: tuple = ()  # per external slot: a rule read it (then checked on replay)
    deep: bool = False  # a rule read outside instructions beyond the externals: check ancestry hashes
    usable: bool = True
    reason: str = ""
    n_nodes: int = 0
    # its graph nodes while the trace is lowered (dropped after)
    region: list[Node] | None = None
    # its log has param checks (set by _encode); lower: then a FRAG node is never dead
    has_checks: bool = True

    def fail(self, reason: str) -> None:
        if self.usable:
            self.usable, self.reason = False, reason


@dataclass(eq=False)
class Run:
    """A fresh run in the current trace."""

    frag: Fragment
    after: Node  # last graph node before the run
    last: Node | None = None
    pts: Tensor | None = None  # eval: points argument
    value: Tensor | None = None  # eval: result
    events: list = field(
        default_factory=list
    )  # eval: concrete events ("call", key, children, value) / ("hit", key, value)
    bfrag: Fragment | None = None  # eval: build fragment of the Shape


class Cache:
    """Fragments of one (mode, device, dtype, batch size, params) family."""

    def __init__(self) -> None:
        self.builds: dict[tuple, list[Fragment]] = {}

    def all(self) -> list[Fragment]:
        return [f for frags in self.builds.values() for f in frags]


_caches: dict[tuple, Cache] = {}


def clear() -> None:
    """Forget every fragment (e.g. after the template registry was cleared)."""
    _caches.clear()


def _knobs() -> tuple:
    """Module-level settings the trace or its lowering reads (tests and benches change them): part of every key."""
    import sys

    from torchcad.compiler.frontend import iterate_detect, loop_detect, record

    registry = sys.modules.get(
        "torchcad.compiler.templates.registry"
    )  # CUDA templates: imported only where used
    return (
        getattr(registry, "INLINE_MAX_COST", None),
        loop_detect.MIN_ITEMS,
        iterate_detect.ENABLED,
        record.CONSTANT_NUMEL_LIMIT,
    )


def _defhash(config: dict, name: str, memo: dict) -> int:
    if name not in memo:
        memo[name] = hash(repr(config.get(name)))
    return memo[name]


def _last(graph) -> Node:
    return graph._root.prev


def _region(run: Run) -> list[Node]:
    assert run.last is not None, "run not finished"
    nodes, node = [], run.after.next
    stop = run.last.next
    while node is not stop:
        nodes.append(node)
        node = node.next
    return nodes


def effective_users(node: Node) -> int:
    """Users of node as a fresh graph would count them (a FRAG node counts as the run's users of node)."""
    return sum(
        u.meta["weights"].get(node, 1) if u.target is FRAG else 1 for u in node.users
    )


def _flat(value) -> list | None:
    """Tape indices of a lowered value (ndarray, list of them, None)."""
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        return [int(v) for v in value.flat]
    if isinstance(value, (list, tuple)):
        out = []
        for v in value:
            f = _flat(v)
            if f is None:
                return None
            out += f
        return out
    if isinstance(value, (int, np.integer)):
        return [int(value)]
    return None


# ---- session: one trace + lowering ----


class Session:
    """Incremental state of one lower_fn call."""

    def __init__(
        self, prog, mode: str, device: str, dtype: torch.dtype, names: list[str]
    ) -> None:
        sig: list[tuple] = []
        from torchcad.compiler.program import is_numeric  # program imports lower

        for name, value in prog.params.items():
            if is_numeric(value):
                k = (
                    len(value)
                    if isinstance(value, list)
                    else (value.shape[-1] if isinstance(value, Tensor) else 1)
                )
                sig.append((name, "num", k))
            else:
                sig.append((name, repr(value)))
        # The YAML directory is not in the base key: only nodes whose loader reads files next to the YAML depend on
        # it (their deps hold "__yaml_dir__", see build). An edited copy saved elsewhere reuses everything else.
        self.base = (mode, device, str(dtype), prog.batch_size, tuple(sig), _knobs())
        self.cache = _caches.setdefault(self.base, Cache())
        self.names = names  # param names (placeholders 1..)
        self.prog, self.args = prog, (mode, device, dtype, names)
        self.runs: list[Run] = []
        self.stack: list[Run] = []
        self.used: set[int] = set()
        self.consumed: set[int] = (
            set()
        )  # build fragments whose Shape this trace reuses (also inside a reused one)
        self.shape_frag: dict[int, Fragment] = {}
        self.hashes: dict[str, int] = {}
        self.stats: Counter = Counter()
        self.recorder: _Recorder | None = None
        self.placeholders: list[Node] = []
        self.unique = 0

    # -- recorder access --

    def _rec(self):
        if self.recorder is None:
            from torch.utils._python_dispatch import _get_current_dispatch_mode

            from torchcad.compiler.frontend.record import _Recorder

            mode = _get_current_dispatch_mode()
            if not isinstance(mode, _Recorder):
                return None
            self.recorder = mode
            self.placeholders = [
                n for n in mode.trace.graph.nodes if n.op == "placeholder"
            ]
        return self.recorder

    def _active(self) -> "_Recorder":
        """The recorder of the trace in progress (_rec found it before any run started)."""
        assert self.recorder is not None, "no active recording"
        return self.recorder

    def _graph(self):
        return self._active().trace.graph

    # -- build --

    def build(self, prog, name: str, config: dict, impl: Callable):
        """torchcad.core.build_hook: a cached Shape (FRAG node) or a fresh build (recorded as a run)."""
        if self._rec() is None:
            return impl(prog, name, config)
        shape = self._build(
            prog,
            name,
            _defhash(config, name, self.hashes),
            lambda: impl(prog, name, config),
            config,
            None,
        )
        if (
            _reads_files(config.get(name)) and self.stack is not None
        ):  # its loader reads files next to the YAML
            frag = self.shape_frag.get(id(shape))
            dep = (("__yaml_dir__", hash(str(prog._yaml_dir))),)
            if frag is not None and dep[0] not in frag.deps:
                frag.deps += dep
            for run in self.stack:  # the builds that contain it depend on it too
                run.frag.deps += dep
        return shape

    def program_cache(self, prog, kind: str, impl: Callable):
        """torchcad.core.cache_hook: a program-level cache (workplanes, curves) as a fragment of its own.

        Built already in this trace: the running build reads it (its section is then one of the build's deps)."""
        name, h = f"__{kind}__", self._section_hash(prog, kind)
        if getattr(prog, "_" + kind) is not None:
            if self.stack:
                self.stack[-1].frag.deps += ((name, h),)
            return getattr(prog, "_" + kind)
        if self._rec() is None:
            return impl(prog)
        return self._build(
            prog, name, h, lambda: impl(prog), prog.config.get("shapes", {}), kind
        )

    def _section_hash(self, prog, kind: str) -> int:
        key = "__" + kind
        if key not in self.hashes:
            sections = (
                ("workplanes",) if kind == "workplanes" else ("curves", "workplanes")
            )
            self.hashes[key] = hash(
                tuple(repr(prog.config.get(section)) for section in sections)
            )
        return self.hashes[key]

    def _dep_ok(self, prog, config: dict, name: str, h: int) -> bool:
        if name == "__yaml_dir__":
            return hash(str(prog._yaml_dir)) == h
        if name.startswith("__") and name.endswith("__"):
            return self._section_hash(prog, name[2:-2]) == h
        return _defhash(config, name, self.hashes) == h

    def _build(
        self,
        prog,
        name: str,
        own: int,
        run_impl: Callable,
        config: dict,
        kind: str | None,
    ):
        rec = self._active()
        state = _cache_state(prog)
        for frag in self.cache.builds.get((name, own), []):
            if not self.consumed.isdisjoint(
                _subtree(frag)
            ):  # a Shape in it is in this trace already
                continue
            if (
                not frag.usable
                or frag.cache_state != state
                or not all(self._dep_ok(prog, config, n, h) for n, h in frag.deps)
            ):
                continue
            nodes = self._resolve(frag, None, {})
            held = self._resolve_specs(
                [(spec, meta) for spec, meta, _ in frag.captured], None, {}
            )
            if nodes is None or held is None:
                self.stats["build_resolve_fail"] += 1
                continue
            for (_, _, tensor), node in zip(frag.captured, held):
                if (
                    rec._entry(tensor) is None
                ):  # e.g. the old param placeholder tensor: now the new placeholder
                    rec.track(tensor, node)
            self._splice(frag, nodes)
            self._register_shapes(frag)
            self._consume(frag)
            for f in _walk_builds(
                frag
            ):  # the program-level caches built inside it: the reused objects
                if f.cache_kind is not None:
                    setattr(prog, "_" + f.cache_kind, f.shape)
            if self.stack:
                parent = self.stack[-1].frag
                parent.deps += frag.deps
                parent.children.append(frag)
            self._mark_used(frag)
            self.stats["build_hit"] += 1
            return frag.shape
        frag = Fragment(
            "build", name, deps=((name, own),), cache_state=state, cache_kind=kind
        )
        run = Run(frag, _last(self._graph()))
        paths = id(prog._paths)
        self.stack.append(run)
        try:
            shape = run_impl()
        finally:
            self.stack.pop()
        run.last = _last(self._graph())
        if paths != id(prog._paths):
            frag.fail("built the paths cache")
        frag.shape = shape
        if self.stack:
            parent = self.stack[-1].frag
            parent.deps += frag.deps
            parent.children.append(frag)
        self.shape_frag[id(shape)] = frag
        self.runs.append(run)
        self.used.add(id(frag))
        self.stats["build_miss"] += 1
        return shape

    # -- eval (called from shared_body_outputs) --

    def note_hit(self, key: tuple, value: Tensor) -> None:
        """A shared node returned an earlier value."""
        if self.stack:
            self.stack[-1].events.append(("hit", key, value))

    def try_splice(self, shape, pts: Tensor, key: tuple, state: "SharedState"):
        """Reuse an eval fragment of shape (a cached Shape): its result tensor, or None (then evaluate)."""
        if self._rec() is None:
            return None
        bfrag = self.shape_frag.get(id(shape))
        if bfrag is None:
            return None
        for frag in bfrag.evals:
            if not frag.usable or frag.log is None:
                continue
            sim = _Simulation(self, state, pts)
            if not sim.run(frag.events, key):
                self.stats["eval_events_fail"] += 1
                continue
            nodes = self._resolve(frag, pts, sim.hit_values)
            if nodes is None:
                self.stats["eval_resolve_fail"] += 1
                continue
            outs = self._splice(frag, nodes)
            sim.commit(outs)
            if self.stack:
                self.stack[-1].events.append(
                    ("call", key, sim.concrete_events, outs[frag.ret])
                )
                self.stack[-1].frag.children.append(frag)
            self._mark_used(frag)
            self.stats["eval_hit"] += 1
            return outs[frag.ret], sim.nested
        return None

    def enter(self, shape, pts: Tensor) -> Run | None:
        if self._rec() is None:
            return None
        run = Run(Fragment("eval", str(shape.name)), _last(self._graph()), pts=pts)
        self.stack.append(run)
        run.bfrag = self.shape_frag.get(
            id(shape)
        )  # attached after lowering (finalize_lowering)
        if run.bfrag is None:
            run.frag.fail("shape not from a recorded build")
        self.stats["eval_miss"] += 1
        return run

    def exit(self, run: Run | None, key: tuple, value: Tensor) -> None:
        if run is None:
            return
        self.stack.pop()
        run.last = _last(self._graph())
        run.value = value
        self.runs.append(run)
        self.used.add(id(run.frag))
        if self.stack:
            self.stack[-1].events.append(("call", key, run.events, value))
            self.stack[-1].frag.children.append(run.frag)

    # -- splice --

    def _resolve(
        self, frag: Fragment, pts: Tensor | None, hit_values: dict
    ) -> list[Node] | None:
        return self._resolve_specs(
            list(zip(frag.inputs, frag.input_meta)), pts, hit_values
        )

    def _resolve_specs(
        self, specs: list, pts: Tensor | None, hit_values: dict
    ) -> list[Node] | None:
        rec = self._active()
        nodes = []
        for spec, meta in specs:
            kind = spec[0]
            if kind == "param":
                if spec[1] not in self.names:
                    return None
                node = self.placeholders[1 + self.names.index(spec[1])]
            elif kind == "points":
                node = self.placeholders[0]
            else:
                tensor = (
                    pts
                    if kind == "pts"
                    else (spec[1] if kind == "tensor" else hit_values.get(spec[1]))
                )
                entry = None if tensor is None else rec._entry(tensor)
                if entry is None:
                    return None
                node = entry[1]
            if node.meta.get("val") != meta:
                return None
            nodes.append(node)
        return nodes

    def _splice(self, frag: Fragment, nodes: list[Node]) -> list[Tensor | None]:
        """FRAG node + getitem per export; tracks the export tensors. Returns the tensor per export."""
        rec, graph = self._active(), self._graph()
        node = graph.create_node(
            "call_function", FRAG, (tuple(nodes),), {}, name="incr_frag"
        )
        node.meta["frag"] = frag
        node.meta["weights"] = dict(zip(nodes, frag.weights))
        node.meta["val"] = None
        node.meta["reads_inputs"] = True
        outs = []
        for i, ex in enumerate(frag.exports):
            item = graph.call_function(operator.getitem, (node, i))
            item.meta["val"] = ex.meta
            item.meta["reads_inputs"] = ex.reads_inputs
            if ex.tensor is not None:
                tensor = ex.tensor
                if ex.written:
                    storage = tensor.untyped_storage()
                    if storage.data_ptr():
                        rec.written_by_inputs[storage.data_ptr()] = storage
            else:
                tensor = torch.zeros(
                    ex.meta.shape, dtype=ex.meta.dtype, device=ex.meta.device
                )
            rec.track(tensor, item, ex.constant)
            outs.append(tensor)
        self.stats["spliced_nodes"] += frag.n_nodes
        return outs

    def _register_shapes(self, frag: Fragment) -> None:
        """Eval lookups find the build fragment of a reused Shape and of the Shapes inside it."""
        stack = [frag]
        while stack:
            f = stack.pop()
            if f.kind == "build":
                self.shape_frag[id(f.shape)] = f
                stack += f.children

    def _consume(self, frag: Fragment) -> None:
        stack = [frag]
        while stack:
            f = stack.pop()
            if f.kind == "build" and id(f) not in self.consumed:
                self.consumed.add(id(f))
                stack += f.children

    def _mark_used(self, frag: Fragment) -> None:
        stack = [frag]
        while stack:
            f = stack.pop()
            if id(f) in self.used:
                continue
            self.used.add(id(f))
            stack += f.children

    # -- after the trace --

    def finalize_trace(self) -> None:
        """Free inputs and exports of every fresh run (the graph is complete now)."""
        if self.recorder is None:
            return
        rec = self.recorder
        alive: dict[Node, tuple[Tensor, Tensor | None]] = {}
        for ref, node, constant in rec.tracked.values():
            tensor = ref()
            if tensor is not None:
                alive[node] = (tensor, constant)
        from torchcad.compiler.frontend import iterate_region
        from torchcad.compiler.frontend.lower import _base, _is_in_place

        writers: dict[Node, list[Node]] = {}
        for node in rec.trace.graph.nodes:
            if node.op == "call_function" and _is_in_place(node):
                writers.setdefault(_base(node.args[0]), []).append(node)
        markers = {iterate_region.BEGIN_OP, iterate_region.END_OP}
        self.points_entry = self.placeholders[0] if self.placeholders else None
        for run in self.runs:
            self._finalize_run(run, alive, writers, markers)

    def _finalize_run(self, run: Run, alive: dict, writers: dict, markers: set) -> None:
        frag = run.frag
        region = _region(run)
        inside = set(region)
        frag.n_nodes = len(region)
        rec = self._active()
        pts_node = None
        if run.pts is not None:
            entry = rec._entry(run.pts)
            pts_node = entry[1] if entry is not None else None
        # hit values inside this run: node -> flat hit index (abstract events below number them the same)
        hit_nodes: dict[Node, int] = {}
        flat_hits: list = []
        _collect_hits(run.events, flat_hits)
        for j, value in enumerate(flat_hits):
            entry = rec._entry(value)
            if entry is not None and entry[1] not in inside:
                hit_nodes.setdefault(entry[1], j)
        free: dict[Node, int] = {}
        for node in region:
            if node.op == "call_function" and str(node.target) in markers:
                frag.fail("marked loop step inside")
            if (
                node.op == "call_function"
                and node.target is not FRAG
                and _is_in_place_node(node)
            ):
                base = _base_node(node.args[0])  # the tensor it writes into
                if base not in inside:
                    frag.fail("writes into a value made outside")
            for w in writers.get(node, ()):
                if w not in inside:
                    frag.fail("a value made inside is written outside")
            seen: set[Node] = set()
            for a in node.all_input_nodes:
                if a not in inside and a not in seen:
                    seen.add(a)
                    free[a] = free.get(a, 0) + (
                        node.meta["weights"].get(a, 1) if node.target is FRAG else 1
                    )
        for a, weight in free.items():
            spec: tuple
            if (
                a is pts_node
            ):  # first: at body level the points argument is the points placeholder itself
                spec = ("pts",)
            elif a.op == "placeholder":
                k = self.placeholders.index(a)
                spec = ("points",) if k == 0 else ("param", self.names[k - 1])
            elif a in hit_nodes:
                spec = ("hit", hit_nodes[a])
            elif a in alive and a.op != "get_attr":
                spec = ("tensor", alive[a][0])
            else:
                frag.fail(f"free input {a.name} ({a.op} {a.target}) has no rule")
                spec = ("none",)
            frag.inputs.append(spec)
            frag.input_meta.append(a.meta.get("val"))
            frag.weights.append(weight)
        # exports
        export_nodes: dict[Node, Export] = {}

        def export(node: Node, tensor=None, constant=None) -> int:
            if node not in inside:
                frag.fail(f"exported value {node.name} not made inside")
                return -1
            if node not in export_nodes:
                internal = sum(
                    u.meta["weights"].get(node, 1) if u.target is FRAG else 1
                    for u in node.users
                    if u in inside
                )
                ex = Export(
                    node.meta.get("val"),
                    bool(node.meta.get("reads_inputs", False)),
                    internal,
                    min(effective_users(node), 2),
                    tensor,
                    constant,
                )
                ex.node = node
                export_nodes[node] = ex
                frag.exports.append(ex)
            return frag.exports.index(export_nodes[node])

        for node in region:
            if any(u not in inside for u in node.users):
                export(node)
        if frag.kind == "build":
            for node in region:
                if node in alive and node.op != "get_attr":
                    t, c = alive[node]
                    entry = rec._entry(t)
                    if entry is not None and entry[1] is node:
                        i = export(node)
                        if i >= 0:
                            frag.exports[i].tensor, frag.exports[i].constant = t, c
                            frag.exports[i].written = (
                                t.untyped_storage().data_ptr() in rec.written_by_inputs
                            )
            for ex in frag.exports:
                if ex.tensor is None:
                    frag.fail("build export without a live tensor")
            held = _captured(
                frag.shape
            )  # its Shape's tensors, and those of the reused Shapes inside it
            held += [
                t
                for child in frag.children
                if child.kind == "build"
                for _, _, t in child.captured
            ]
            seen_ids: set[int] = set()
            for t in held:
                if id(t) in seen_ids:
                    continue
                seen_ids.add(id(t))
                entry = rec._entry(t)
                if entry is None or entry[1] in inside:
                    continue  # a constant made before the trace (same object next time), or an export
                node = entry[1]
                if node.op == "placeholder":
                    k = self.placeholders.index(node)
                    spec = ("points",) if k == 0 else ("param", self.names[k - 1])
                elif node in alive and alive[node][0] is t:
                    spec = ("tensor", t)
                else:
                    frag.fail(f"holds {node.name}, made outside")
                    continue
                frag.captured.append((spec, node.meta.get("val"), t))
        else:
            entry = rec._entry(run.value) if isinstance(run.value, Tensor) else None
            if entry is None:
                frag.fail("result not a recorded tensor")
            else:
                frag.ret = export(entry[1])
            assert run.pts is not None, "eval run without points"
            frag.events = _abstract(run.events, run.pts, frag, rec, export)
        frag.region = region  # for lowering (dropped after)

    # -- after lowering --

    def finalize_lowering(
        self, b: "LoggingBuilder", env: dict, pos: dict, rpos: dict, ipos: dict
    ) -> None:
        """Emit logs of the fresh runs; commit fragments to the cache; drop unused ones."""
        memo: dict[int, object] = {}
        # Units a parent's log can call instead of copying their entries: reused fragments (FRAG nodes) and fresh
        # runs encoded before it (children come first in self.runs). (log start, log stop, frag, inputs, exports)
        units: list[tuple] = []
        nodes: Iterable[Node] = (
            self.recorder.trace.graph.nodes if self.recorder is not None else ()
        )
        for node in nodes:
            if node.op == "call_function" and node.target is FRAG and node in pos:
                items = {
                    u.args[1]: u for u in node.users if u.target is operator.getitem
                }
                frag_inputs = node.args[0]
                assert isinstance(frag_inputs, tuple), (
                    "a FRAG node's args are (inputs,)"
                )
                units.append(
                    (
                        pos[node],
                        pos.get(node.next, len(b.log)),
                        node.meta["frag"],
                        list(frag_inputs),
                        [items.get(k) for k in range(len(node.meta["frag"].exports))],
                    )
                )
        for run in self.runs:
            frag = run.frag
            region = frag.__dict__.pop("region", None)
            if not frag.usable or not region:
                if not region:
                    frag.fail("empty run")
                continue
            start = pos.get(region[0])
            stop = pos.get(region[-1].next, len(b.log))
            if start is None:
                frag.fail("run not lowered")
                continue
            rstart = rpos[region[0]]
            rstop = rpos.get(region[-1].next, len(b.instrs.reads))
            inside = [
                u
                for u in units
                if start <= u[0] and u[1] <= stop and (u[0], u[1]) != (start, stop)
            ]
            try:
                _encode(
                    frag,
                    b,
                    env,
                    region,
                    b.log[start:stop],
                    memo,
                    b.instrs.reads[rstart:rstop],
                    ipos[region[0]],
                    start,
                    inside,
                )
            except _Unusable as e:
                frag.fail(str(e))
            if frag.usable:
                units.append(
                    (
                        start,
                        stop,
                        frag,
                        _free_nodes(frag, region),
                        [ex.node for ex in frag.exports],
                    )
                )
        for run in self.runs:
            run.frag.__dict__.pop("region", None)
            for ex in run.frag.exports:
                ex.__dict__.pop("node", None)
            if run.frag.kind == "eval" and run.frag.usable and run.bfrag is not None:
                run.bfrag.evals.insert(0, run.frag)
            if run.frag.kind == "build" and run.frag.usable:
                key = (run.frag.name, run.frag.deps[0][1])
                # In build order: the k-th reference of a node gets the k-th recorded fragment (with shared_body_outputs
                # only one copy of a twice-built node is evaluated; the other copy's values are dead, not lowered).
                self.cache.builds.setdefault(key, []).append(run.frag)
        # eviction: keep the fragments this trace used (created, reused, or inside a reused one)
        for key in list(self.cache.builds):
            kept = [f for f in self.cache.builds[key] if id(f) in self.used]
            if kept:
                self.cache.builds[key] = (
                    kept  # one per reference of the node (each reference builds its own Shape)
                )
            else:
                del self.cache.builds[key]
        for f in self.cache.all():
            f.evals = [e for e in f.evals if e.usable][:2]
        self.stats["fragments"] = len(self.cache.all())
        self.stats["unusable"] = sum(not r.frag.usable for r in self.runs)
        for r in self.runs:
            if not r.frag.usable:
                self.stats["why:" + r.frag.reason[:40]] += 1
        STATS.update(self.stats)


class _Unusable(Exception):
    pass


def _subtree(frag: Fragment) -> set[int]:
    """ids of the build fragments in frag (itself included): Shapes a hit on it reuses."""
    ids = frag.__dict__.get("_subtree")
    if ids is None:
        ids = {id(frag)}
        for child in frag.children:
            if child.kind == "build":
                ids |= _subtree(child)
        frag.__dict__["_subtree"] = ids
    return ids


def _cache_state(prog) -> tuple:
    return (prog._curves is None, prog._workplanes is None, prog._paths is None)


def _walk_builds(frag: Fragment) -> list[Fragment]:
    out, stack = [], [frag]
    while stack:
        f = stack.pop()
        if f.kind == "build":
            out.append(f)
            stack += f.children
    return out


def _captured(shape) -> list[Tensor]:
    """Tensors a Shape (or a program-level cache dict) holds (closures, attributes, containers), and those of the
    Shapes inside it. An op can evaluate a Shape inside it again at other points (fillet), and then reads them."""
    out: list[Tensor] = []
    seen: set[int] = set()
    stack = [shape if isinstance(shape, dict) else vars(shape)]
    while stack:
        obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, Tensor):
            out.append(obj)
        elif isinstance(
            obj,
            (
                str,
                bytes,
                int,
                float,
                bool,
                type(None),
                types.ModuleType,
                type,
                types.BuiltinFunctionType,
                torch.dtype,
                torch.device,
            ),
        ):
            continue
        elif isinstance(obj, (list, tuple, set, frozenset)):
            stack += list(obj)
        elif isinstance(obj, dict):
            stack += list(obj.values())
        elif isinstance(obj, types.FunctionType):
            for cell in obj.__closure__ or ():
                try:
                    stack.append(cell.cell_contents)
                except ValueError:
                    pass
            if obj.__defaults__:
                stack.append(obj.__defaults__)
        elif isinstance(obj, functools.partial):
            stack += [obj.func, obj.args, obj.keywords]
        elif isinstance(obj, types.MethodType):
            stack += [obj.__func__, obj.__self__]
        elif hasattr(obj, "__dict__"):
            stack.append(vars(obj))
    return out


def _is_in_place_node(node: Node) -> bool:
    return isinstance(
        node.target, torch._ops.OpOverload
    ) and node.target._schema.name.endswith("_")


def _base_node(arg: object) -> Node:
    from torchcad.compiler.frontend.lower import _base

    assert isinstance(arg, Node), "an in-place op writes into a traced tensor"
    return _base(arg)


def _collect_hits(events: list, out: list) -> None:
    for ev in events:
        if ev[0] == "hit":
            out.append(ev[2])
        else:
            _collect_hits(ev[2], out)


def _abstract(events: list, pts: Tensor, frag: Fragment, rec, export) -> list:
    """Concrete named-call events -> keys relative to the run's points ("R": same memory, "I": a new tensor)."""
    region_ptr, region_version = pts.data_ptr(), pts._version
    inner: dict[tuple, int] = {}
    hits = [0]

    def akey(key: tuple) -> tuple:
        if len(key) == 2 and isinstance(key[1], tuple):
            name, (ptr, shape, stride, dtype, device, version) = key
        else:  # a by-id key or the token key of a call inside a reused fragment: never the run's points
            ptr = None
        if ptr == region_ptr and version == region_version:
            return ("R", name, shape, stride, dtype, device)
        if key not in inner:
            inner[key] = len(inner)
        return ("I", inner[key])

    def walk(evs: list) -> list:
        out: list[tuple] = []
        for ev in evs:
            if ev[0] == "hit":
                k = akey(ev[1])
                if k[0] == "I":
                    frag.fail("shared value at inner points")
                out.append(("hit", k, hits[0]))
                hits[0] += 1
            else:
                entry = rec._entry(ev[3]) if isinstance(ev[3], Tensor) else None
                i = export(entry[1]) if entry is not None else -1
                if i < 0:
                    frag.fail("inner call result not recorded")
                out.append(("call", akey(ev[1]), walk(ev[2]), i))
        return out

    return walk(events)


@dataclass
class SharedState:
    """shared_body_outputs' bookkeeping (done, called, inside), as the simulation needs it."""

    done: dict
    called: set
    inside: list


class _Simulation:
    """Replays a fragment's named-call events on shared_body_outputs' state (dry run, then commit)."""

    def __init__(self, session: Session, state: SharedState, pts: Tensor) -> None:
        self.session, self.state, self.pts = session, state, pts
        self.hit_values: dict[int, Tensor] = {}
        self.concrete_events: list = []
        from torchcad.compiler.program import _points_key

        self.ptskey = _points_key(pts)
        self.token = object()

    def key(self, akey: tuple) -> tuple:
        if akey[0] == "R":
            _, name, shape, stride, dtype, device = akey
            ptr, _, _, _, _, version = self.ptskey
            return (name, (ptr, shape, stride, dtype, device, version))
        return ("I", self.token, akey[1])

    def run(self, events: list, own_key: tuple) -> bool:
        """Dry run of call(own) with these inner events. True if every inner call misses / hits as before."""
        st = self.state
        self.called = set(st.called)
        self.inside = [set(s) for s in st.inside]
        self.added: dict = {}
        self.pending: list = []  # (key, nested, export index) to register on commit
        self.called.add(own_key)
        self.inside.append(set())
        ok = self._walk(events, self.concrete_events)
        if not ok:
            return False
        nested = frozenset(self.inside.pop())
        for calls in self.inside:
            calls.update(nested, [own_key])
        self.own = (own_key, nested)
        return True

    def _lookup(self, key):
        return self.added.get(key) or self.state.done.get(key)

    def _walk(self, events: list, out: list) -> bool:
        for ev in events:
            key = self.key(ev[1])
            entry = self._lookup(key)
            can_hit = entry is not None and self.called.isdisjoint(entry[1] | {key})
            if ev[0] == "hit":
                if not can_hit:
                    return False
                self.called.update(entry[1], [key])
                for calls in self.inside:
                    calls.update(entry[1], [key])
                self.hit_values[ev[2]] = entry[0]
                out.append(("hit", key, entry[0]))
            else:
                if can_hit:
                    return False
                self.called.add(key)
                self.inside.append(set())
                children: list = []
                if not self._walk(ev[2], children):
                    return False
                nested = frozenset(self.inside.pop())
                for calls in self.inside:
                    calls.update(nested, [key])
                record = [None, nested]
                self.added.setdefault(key, record)
                self.pending.append((key, record, ev[3]))
                out.append(["call", key, children, record])
        return True

    def commit(self, outs: list) -> None:
        st = self.state
        st.called.clear()
        st.called.update(self.called)
        for s, new in zip(st.inside, self.inside):
            s.clear()
            s.update(new)
        for key, record, i in self.pending:
            record[0] = outs[i]
            st.done.setdefault(key, (outs[i], record[1], None, self.pts))
        _fix_values(self.concrete_events)
        self.nested = self.own[1]


def _fix_values(events: list) -> None:
    for i, ev in enumerate(events):
        if ev[0] == "call" and isinstance(ev, list):
            _fix_values(ev[2])
            events[i] = ("call", ev[1], ev[2], ev[3][0])


# ---- lowering ----


class _ReadList(list):
    """The builder's instruction list; records the indices that rules read (instrs[k])."""

    reads: list[int]

    def __getitem__(self, k):
        if type(k) is int:
            self.reads.append(k)
        return list.__getitem__(self, k)


class LoggingBuilder(TapeBuilder):
    """TapeBuilder that logs every emit call (op, args, imm, result) and every instruction a rule reads."""

    instrs: _ReadList

    def __init__(self) -> None:
        super().__init__()
        self.instrs = _ReadList()
        self.instrs.reads = []
        self.log: list[tuple] = []

    def emit(self, op: str, *args: int, imm=None) -> int:
        k = super().emit(op, *args, imm=imm)
        self.log.append((op, args, imm, k))
        return k

    def truncate(self, length: int):
        self.log.append(("__truncate__", (), None, None))
        return super().truncate(length)


def _imm_key(imm) -> object:
    name = getattr(imm, "name", None)
    if name is not None:
        return name
    try:
        hash(imm)
        return imm
    except TypeError:
        return ("id", id(imm))


def _sig(b: TapeBuilder, k: int, deep: bool, memo: dict) -> object:
    """What a run's rules read of an outside value: (op, imm), or with deep a hash of its whole ancestry."""
    instrs = b.instrs
    if not deep:
        ins = list.__getitem__(instrs, k)
        return (ins.op, _imm_key(ins.imm))
    if k in memo:
        return memo[k]
    stack = [k]
    while stack:  # post-order, no recursion
        j = stack[-1]
        ins = list.__getitem__(instrs, j)
        todo = [a for a in ins.args if a not in memo]
        if todo:
            stack += todo
            continue
        stack.pop()
        memo[j] = hash((ins.op, _imm_key(ins.imm), tuple(memo[a] for a in ins.args)))
    return memo[k]


def _encode(
    frag: Fragment,
    b: LoggingBuilder,
    env: dict,
    region: list[Node],
    log: list,
    memo: dict,
    reads: list,
    first_instr: int,
    log_start: int = 0,
    units: Sequence[tuple] = (),
) -> None:
    """Fragment-local emit log, external slots and export references (raises _Unusable)."""
    ext: dict[int, tuple[int, int]] = {}
    inputs = [n for n in _free_nodes(frag, region)]
    input_flats: list[list] = []
    for i, node in enumerate(inputs):
        flat = _flat(env.get(node))
        if flat is None:
            raise _Unusable(f"free input {node.name} lowered to an unknown value")
        input_flats.append(flat)
        for p, t in enumerate(flat):
            ext.setdefault(t, (i, p))
    produced: dict[int, int] = {}
    slots: dict[tuple[int, int], int] = {}
    entries = []

    def ref(t: int) -> int:
        if t in produced:
            return produced[t]
        if t in ext:
            slot = ext[t]
            if slot not in slots:
                slots[slot] = len(slots)
            return -1 - slots[slot]
        raise _Unusable(
            f"value {t} ({b.instrs[t].op}) neither made inside nor a free input"
        )

    # top-level units inside this run: replace their log entries by one call entry
    calls: dict[int, tuple] = {}
    covered = -1
    for unit in sorted(units, key=lambda u: (u[0], -u[1])):
        if unit[0] >= covered and unit[1] > unit[0]:
            calls[unit[0] - log_start] = unit
            covered = unit[1]
    n_res = 0  # results so far (a call entry adds one per element of each export of the unit)
    j = 0
    while j < len(log):
        call = calls.get(j)
        if call is not None:
            _, stop, child, unit_inputs, unit_exports = call
            unit_values = [_flat(env.get(n)) for n in unit_inputs]
            if any(v is None for v in unit_values):
                raise _Unusable("unit input lowered to an unknown value")
            args = tuple(ref(unit_values[i][p]) for i, p in child.ext_slots)
            entries.append(("__call__", args, child))
            for ex, node in zip(child.exports, unit_exports):
                size = len(ex.refs)
                if node is not None:
                    flat = _flat(env.get(node))
                    if flat is not None and len(flat) == size:
                        for e, t in enumerate(flat):
                            produced[t] = n_res + e
                n_res += size
            j = stop - log_start
            continue
        op, args, imm, k = log[j]
        if op == "__truncate__":
            raise _Unusable("truncate inside")
        if op == "__check__":
            entries.append((op, (ref(args[0]),), None))
            n_res += 1
            j += 1
            continue
        entries.append((op, tuple(ref(a) for a in args), imm))
        produced[k] = n_res
        n_res += 1
        j += 1
    for ex in frag.exports:
        assert ex.node is not None, "export node is set while the trace is lowered"
        value = env.get(ex.node)
        if (
            value is None and ex.node not in env
        ):  # dead, not lowered (lower._live_nodes): fine while nothing reads it
            ex.available, ex.refs, ex.structure = False, (), None
            continue
        if not isinstance(value, np.ndarray):
            raise _Unusable(f"export {ex.node.name} lowered to {type(value).__name__}")
        ex.structure = value.shape
        ex.passthrough = bool(ex.node.meta.get("passthrough", True))
        ex.refs = tuple(ref(int(t)) for t in value.flat)
    order = sorted(slots, key=lambda slot: slots[slot])
    frag.log = tuple(entries)
    frag.has_checks = any(
        op == "__check__" or (op == "__call__" and getattr(imm, "has_checks", False))
        for op, _, imm in entries
    )  # lower: a FRAG node with param checks is never dead
    frag.ext_slots = tuple(order)
    # Outside instructions the rules read (not the input ops the log itself emits): immediate externals are
    # checked by (op, imm); any deeper read (loop_detect, Picker) -> every external by its ancestry hash.
    made = {k for _, _, _, k in log}
    read = {k for k in reads if k < first_instr and k not in made}
    values = [input_flats[i][p] for i, p in order]
    frag.deep = bool(read - set(values))
    frag.ext_read = tuple(frag.deep or t in read for t in values)
    frag.ext_sig = tuple(
        _sig(b, t, frag.deep, memo) if r else None
        for t, r in zip(values, frag.ext_read)
    )


def _free_nodes(frag: Fragment, region: list[Node]) -> list[Node]:
    inside = set(region)
    free: dict[Node, None] = {}
    for node in region:
        for a in node.all_input_nodes:
            if a not in inside:
                free.setdefault(a, None)
    return list(free)


def replay(b: TapeBuilder, node: Node, inputs: list, checks: list, memo: dict) -> list:
    """Lowered value of a FRAG node: replay its emit log. Raises Mismatch where a fresh lowering could differ."""
    frag: Fragment = node.meta["frag"]
    if frag.log is None:
        raise Mismatch(f"fragment {frag.name} has no log", frag)
    flats = [_flat(v) for v in inputs]
    ext = []
    for (i, p), sig, read in zip(frag.ext_slots, frag.ext_sig, frag.ext_read):
        if flats[i] is None or p >= len(flats[i]):
            raise Mismatch(f"fragment {frag.name}: input {i} has another shape", frag)
        t = flats[i][p]
        if read and _sig(b, t, frag.deep, memo) != sig:
            raise Mismatch(
                f"fragment {frag.name}: input {i} differs ({_sig(b, t, frag.deep, memo)} vs {sig}, deep={frag.deep})",
                frag,
            )
        ext.append(t)
    res = _replay_log(b, frag, ext, checks, memo)
    outs: list[np.ndarray | None] = []
    users = {}
    for u in node.users:
        if u.target is operator.getitem:
            users[u.args[1]] = u
    for i, ex in enumerate(frag.exports):
        item = users.get(i)
        if (
            not ex.available
        ):  # dead when recorded: a fresh lowering would emit it now that it is read
            if item is not None and effective_users(item) > 0:
                raise Mismatch(
                    f"fragment {frag.kind} {frag.name}: export {i} was dead when recorded, now read",
                    frag,
                )
            outs.append(None)
            continue
        if (
            ex.passthrough
            and getattr(ex.meta, "dtype", None) is not None
            and ex.meta.dtype.is_floating_point
        ):
            new = ex.internal + (effective_users(item) if item is not None else 0)
            if min(new, 2) != ex.bucket:
                readers = (
                    [
                        (str(u.target)[:30], u.meta.get("weights", {}).get(item))
                        for u in item.users
                    ]
                    if item is not None
                    else []
                )
                raise Mismatch(
                    f"fragment {frag.kind} {frag.name}: export {i} {ex.meta.shape} users {ex.internal}+{readers} "
                    f"was {ex.bucket}",
                    frag,
                )
        values = [res[r] if r >= 0 else ext[-1 - r] for r in ex.refs]
        outs.append(np.array(values, dtype=object).reshape(ex.structure))
    return outs


def session_for(
    prog, mode: str, device: str, dtype: torch.dtype, params: dict
) -> Session | None:
    """A session for this trace if the incremental trace is on (enabled()) and the program has no imports, else None."""
    if not enabled() or prog._sub_programs:
        return None
    return Session(prog, mode, device, dtype, list(params))


def same_lowered(a, b) -> bool:
    """Same tape, check tape and param slots (lower.Lowered)."""

    def tape_key(t):
        return None if t is None else (t.instrs, t.outputs, t.n_params)

    return (
        tape_key(a.tape) == tape_key(b.tape)
        and tape_key(a.check_tape) == tape_key(b.check_tape)
        and a.param_slots == b.param_slots
    )


def _replay_log(
    b: TapeBuilder, frag: Fragment, ext: list, checks: list, memo: dict
) -> list:
    """Replay frag's log with these external values; returns the result per log slot."""
    res: list = []
    emit = b.emit
    assert frag.log is not None, f"fragment {frag.name} has no log"
    for op, refs, imm in frag.log:
        args = [res[r] if r >= 0 else ext[-1 - r] for r in refs]
        if op == "__call__":
            child: Fragment = imm
            for (_, _), sig, read, t in zip(
                child.ext_slots, child.ext_sig, child.ext_read, args
            ):
                if read and _sig(b, t, child.deep, memo) != sig:
                    raise Mismatch(
                        f"fragment {child.name} (inside {frag.name}): input differs",
                        frag,
                    )
            child_res = _replay_log(b, child, args, checks, memo)
            for ex in child.exports:
                res += [child_res[r] if r >= 0 else args[-1 - r] for r in ex.refs]
        elif op == "__check__":
            checks.append(args[0])
            res.append(None)
            if isinstance(b, LoggingBuilder):
                b.log.append(("__check__", (args[0],), None, None))
        else:
            if op == "param":
                b.n_params = max(b.n_params, imm + 1)
            res.append(emit(op, *args, imm=imm))
    return res


def _reads_files(definition) -> bool:
    """A node whose loader takes the YAML directory (neural SDFs, imported meshes: files next to the YAML)."""
    from torchcad.loader import SHAPE_LOADERS

    loader = (
        SHAPE_LOADERS.get(definition.get("type", ""))
        if isinstance(definition, dict)
        else None
    )
    return loader is not None and "yaml_dir" in loader.inject
