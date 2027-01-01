"""Frontend: trace TorchCAD shapes (op recorder, record.py) and lower the aten graph to a scalar tape.

Compile time only. Each tensor in the graph becomes a numpy object array of tape
indices. The point dim (size N_TRACE in the trace) becomes size 1, so numpy
broadcasting and indexing match torch. Params are graph inputs (lower_fn) or baked constants (lower).
Every aten op needs a rule in RULES; an unknown op stops with an error.

Integer tensors (indices) are lowered like float tensors: their values live in the
tape as floats, which is exact for small integers.
"""

import importlib
import math
import operator
import os
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import numpy as np
import torch
from torch import Tensor
from torch.fx import Node

from torchcad.compiler import softmax
from torchcad.compiler.compile_env import paused_gc
from torchcad.compiler.frontend import (
    gradient_region,
    incremental,
    iterate_region,
    record,
)
from torchcad.compiler.frontend.record import TensorMeta, Trace
from torchcad.compiler.ir import Instr, Tape, TapeBuilder, keep_outputs
from torchcad.compiler.ops import INPUT_OPS, MAX_LOGSUMEXP, OPS, Imm
from torchcad.utils.iteration import marked_iterations
from torchcad.utils.point_gradient import grad_begin, grad_end

aten = torch.ops.aten
N_TRACE = 4099  # unusual point count: marks the point dim in traced shapes
CHECK_OP = "torchcad.check.default"  # torchcad.utils.checks; matched by name, TorchCAD may not have it
WARN_OP = "torchcad.warn.default"  # torchcad.utils.checks.warn_unless: eager warns, the tape drops it
LOWER_DEAD = False  # True: also lower graph nodes no output or check reads (tests: same tape either way)


@dataclass(frozen=True)
class Lowered:
    """Result of lowering a traced function.

    Attributes:
        tape: Outputs of the function. Reads params from the [B, P] buffer.
        check_tape: Param-only tape with one output "ok" (1 = every torchcad::check passes), or None.
        param_slots: Param name -> its slots in the [B, P] buffer (K slots for a [1, K] param).
    """

    tape: Tape
    check_tape: Tape | None
    param_slots: dict[str, list[int]]


def trace(
    fn: Callable[[Tensor, dict[str, Tensor]], dict[str, Tensor]],
    params: dict[str, Tensor],
    device: str,
    dtype: torch.dtype,
) -> tuple[Trace, list[str]]:
    """Aten graph of fn(points, params), placeholders = (points, *params), and its output names.

    Args:
        fn: points [N, 3], params (name -> [1, K] tensor) -> output name -> [1, N] tensor.
        params: Example value per param, [1, K].
        device: Device to trace on.
        dtype: Point dtype.

    Returns:
        Trace and output names in graph output order.
    """
    names = list(params)
    output_names: list[str] = []

    def traced(points: Tensor, *values: Tensor) -> list[Tensor]:
        outputs = fn(points, dict(zip(names, values)))
        output_names[:] = list(outputs)
        return list(outputs.values())

    points = torch.zeros(N_TRACE, 3, device=device, dtype=dtype)
    with marked_iterations():  # fixed_iterations loops: one step each (iterate_region)
        return record.record(traced, points, *params.values()), output_names


def lower_fn(
    fn: Callable[[Tensor, dict[str, Tensor]], dict[str, Tensor]],
    params: dict[str, Tensor],
    device: str,
    dtype: torch.dtype,
    session: "incremental.Session | None" = None,
) -> Lowered:
    """_lower_fn; with an incremental session (incremental.py) unchanged named nodes reuse recorded fragments.
    If a fragment's replay could differ from a fresh lowering (incremental.Mismatch), all fragments are dropped and
    the function is traced again (recording new ones)."""
    if session is None:
        return _lower_fn(fn, params, device, dtype, None)
    try:
        lowered = _lower_fn(fn, params, device, dtype, session)
    except incremental.Mismatch as e:
        incremental.STATS["mismatch"] += 1
        incremental.STATS["mismatch:" + str(e)[:60]] += 1
        incremental.clear()  # drop every fragment, trace fresh (recording new ones)
        return _lower_fn(
            fn, params, device, dtype, incremental.Session(session.prog, *session.args)
        )
    if (
        os.environ.get(incremental.VERIFY_ENV, "0") == "1"
    ):  # debug: the fresh lowering must give the same result
        fresh = _lower_fn(fn, params, device, dtype, None)
        if not incremental.same_lowered(lowered, fresh):
            incremental.STATS["verify_fail"] += 1
            warnings.warn(
                "incremental trace differs from a fresh trace; fragments dropped, fresh result used",
                stacklevel=2,
            )
            incremental.clear()
            return fresh
    return lowered


@paused_gc()
def _lower_fn(
    fn: Callable[[Tensor, dict[str, Tensor]], dict[str, Tensor]],
    params: dict[str, Tensor],
    device: str,
    dtype: torch.dtype,
    session: "incremental.Session | None",
) -> Lowered:
    """Trace fn(points, params) with the params as graph inputs and lower it.

    Args:
        fn: points [N, 3], params (name -> [1, K] tensor) -> output name -> [1, N] tensor.
        params: Example value per param, [1, K]. Checks run on these values while tracing.
        device: Device to trace on.
        dtype: Point dtype.

    Returns:
        Lowered tape, check tape and param slots.
    """
    names = list(params)
    token = incremental.active.set(session)  # None in a nested trace (template leaves)
    try:
        graph, output_names = trace(fn, params, device, dtype)
    finally:
        incremental.active.reset(token)
    if session is not None:
        session.finalize_trace()

    logging_b = incremental.LoggingBuilder() if session is not None else None
    b = TapeBuilder() if logging_b is None else logging_b
    pos: dict[Node, int] = {}  # incremental: emit log position before each node
    rpos: dict[Node, int] = {}  # incremental: read log position before each node
    ipos: dict[Node, int] = {}  # incremental: instruction count before each node
    memo: dict[int, object] = {}
    param_slots: dict[str, list[int]] = {}
    checks: list[int] = []
    # lowered values: ndarrays of tape indices, lists of them, None
    env: dict[Node, Any] = {}
    placeholders = [node for node in graph.graph.nodes if node.op == "placeholder"]
    # Storages written in place (numpy views see the writes; ids on them would not, see _split_views).
    written = {_base(node.args[0]) for node in graph.graph.nodes if _is_in_place(node)}
    if session is not None:
        for n in written:
            if _is_frag_item(n):
                raise incremental.Mismatch(
                    "a reused value is written in place", _node_arg(n).meta["frag"]
                )
    regions: list[iterate_region.Region] = []  # open marked loop steps, innermost last
    # an incremental session records a fragment per named node: lower them all, so fragments stay reusable
    live = None if LOWER_DEAD else _live_nodes(graph.graph)
    for node in graph.graph.nodes:
        if logging_b is not None:
            pos[node] = len(logging_b.log)
            rpos[node] = len(logging_b.instrs.reads)
            ipos[node] = len(logging_b.instrs)
        for region in regions:
            region.nodes.append(node)
        # Dead: no output or check reads it (keep_outputs would drop its instructions). Inside a marked loop step
        # every node is lowered (emit order shapes the loop); dead get_attr nodes still emit their consts (cheap).
        if (
            live is not None
            and node not in live
            and not regions
            and node.op == "call_function"
        ):
            continue
        if node.op == "placeholder":
            if node is placeholders[0]:
                env[node] = np.array(
                    [[b.point(a) for a in range(3)]], dtype=object
                )  # [N, 3] -> (1, 3)
            else:
                name = names[placeholders.index(node) - 1]
                first = sum(len(slots) for slots in param_slots.values())
                param_slots[name] = list(range(first, first + params[name].numel()))
                env[node] = np.array(
                    [b.param(slot) for slot in param_slots[name]], dtype=object
                ).reshape(params[name].shape)
        elif node.op == "get_attr":
            env[node] = _const_array(b, graph.constants[node.target])
        elif node.op == "call_function" and str(node.target) == CHECK_OP:
            ok = _lookup(node.args[0], env)
            checks.append(_reduce(b, "and", list(ok.flat)))
            if logging_b is not None:
                logging_b.log.append(("__check__", (checks[-1],), None, None))
            env[node] = None
        elif node.op == "call_function" and node.target is incremental.FRAG:
            if regions:
                raise incremental.Mismatch(
                    "a reused fragment inside a marked loop step", node.meta["frag"]
                )
            env[node] = incremental.replay(
                b, node, [env[a] for a in node.args[0]], checks, memo
            )
        elif node.op == "call_function" and str(node.target) == WARN_OP:
            env[node] = None
        elif node.op == "call_function" and str(node.target) == iterate_region.BEGIN_OP:
            region, env[node] = iterate_region.begin(b, _lookup(node.args[0], env))
            regions.append(region)
        elif node.op == "call_function" and str(node.target) == iterate_region.END_OP:
            regions[-1].nodes.pop()  # the end node itself
            env[node] = iterate_region.end(
                b, regions.pop(), node, _lookup(node.args[0], env), node.args[1]
            )
        elif node.op == "call_function":
            if node.target not in RULES:
                raise NotImplementedError(
                    f"no rule for {node.target} (node {node.name})"
                )
            first_new = len(b.instrs)
            env[node] = RULES[node.target](
                b, node, *_lookup(node.args, env), **_lookup(node.kwargs, env)
            )
            if (
                _base(node) not in written
                and not iterate_region.is_carry(node)
                and not _is_frag_item(node)
            ):
                env[node] = _split_views(b, node, env[node], first_new)
        elif node.op == "output":
            for name, out in zip(output_names, node.args[0]):
                values = env[out]
                if values.size != 1:
                    raise ValueError(
                        f"output {name!r} has shape {values.shape} after lowering, expected one value"
                    )
                b.output(name, values.item())
    if session is not None:
        assert logging_b is not None
        session.finalize_lowering(logging_b, env, pos, rpos, ipos)
    full = b.build()
    main_outputs = [name for name, _ in full.outputs]
    check_tape = None
    if checks:
        b.output("ok", _reduce(b, "and", checks))
        check_tape = keep_outputs(b.build(), ["ok"])
    tape = consts_at_first_use(keep_outputs(full, main_outputs))
    check_tape = None if check_tape is None else consts_at_first_use(check_tape)
    return Lowered(tape, check_tape, param_slots)


def lower(
    shapes: dict[str, Callable[[Tensor], Tensor]], device: str, dtype: torch.dtype
) -> Tape:
    """Trace shapes and lower them to one tape with one output per shape, all values baked in.

    Args:
        shapes: Output name -> SDF callable, points [N, 3] -> [1, N].
        device: Device to trace on (same as the shapes' tensors).
        dtype: Point dtype.

    Returns:
        Tape without params.
    """
    return lower_fn(
        lambda p, params: {n: s(p) for n, s in shapes.items()}, {}, device, dtype
    ).tape


# ---- helpers ----


def _is_frag_item(node: Node) -> bool:
    """A getitem of a reused fragment (incremental): its value is the fragment's, as lowered in it."""
    return (
        node.target is operator.getitem
        and isinstance(node.args[0], Node)
        and node.args[0].target is incremental.FRAG
    )


def consts_at_first_use(tape: Tape) -> Tape:
    """The tape with each const right before its first use (other instructions keep their order).

    Where a const is emitted first depends on which node happened to need it first, also on nodes whose
    values are dropped later (dead code). Values do not depend on it; at its first use it does not depend on them.
    """
    users_first: dict[int, int] = {}
    for k, ins in enumerate(tape.instrs):
        for a in ins.args:
            users_first.setdefault(a, k)
    order: list[int] = []
    pending: dict[int, list[int]] = {}
    for k, ins in enumerate(tape.instrs):
        if ins.op == "const" and k in users_first:
            pending.setdefault(users_first[k], []).append(k)
            continue
        order += pending.pop(k, [])
        order.append(k)
    order += [
        k
        for k, ins in enumerate(tape.instrs)
        if ins.op == "const" and k not in users_first
    ]  # outputs only
    new = {old: i for i, old in enumerate(order)}
    instrs = tuple(
        Instr(ins.op, tuple(new[a] for a in ins.args), ins.imm)
        for ins in (tape.instrs[k] for k in order)
    )
    out = Tape(instrs, tuple((name, new[k]) for name, k in tape.outputs), tape.n_params)
    out.validate()
    return out


def _live_nodes(graph) -> set[Node]:
    """Nodes an output or a param check depends on, plus in-place writes into storage a live node reads.

    The rest is lowered for nothing: keep_outputs drops its instructions (bwb_cst: 85 % of the graph, the CST
    precomputation of values its templates bake). Skipping it keeps the tape: user counts (_split_views) come from
    the graph, which is unchanged.
    """
    nodes = list(graph.nodes)
    stack = [
        n
        for n in nodes
        if n.op == "output"
        or (n.op == "call_function" and str(n.target) == CHECK_OP)
        or (
            n.op == "call_function"
            and n.target is incremental.FRAG
            and getattr(n.meta["frag"], "has_checks", True)
        )
    ]
    live: set[Node] = set()
    writes = [n for n in nodes if n.op == "call_function" and _is_in_place(n)]
    while True:
        while stack:
            n = stack.pop()
            if n not in live:
                live.add(n)
                stack += n.all_input_nodes
        bases = {_base(n) for n in live}
        stack = [w for w in writes if w not in live and _base(w.args[0]) in bases]
        if not stack:
            return live


def _is_in_place(node: Node) -> bool:
    """An aten in-place op (copy_, fill_, logical_and_, ...)."""
    return isinstance(
        node.target, torch._ops.OpOverload
    ) and node.target._schema.name.endswith("_")


def _base(node: Node) -> Node:
    """The node that owns node's storage: follows aten views and in-place ops (schema returns an alias) to their input."""
    while (
        isinstance(node.target, torch._ops.OpOverload)
        and node.target._schema.returns
        and node.target._schema.returns[0].alias_info is not None
    ):
        node = _node_arg(node)
    return node


def _node_arg(node: Node, i: int = 0) -> Node:
    """node.args[i], an argument that is a traced tensor (a graph node)."""
    arg = node.args[i]
    assert isinstance(arg, Node), f"{node.name}: argument {i} is not a traced tensor"
    return arg


def _split_views(b: TapeBuilder, node: Node, value, first_new: int):
    """Put an id instruction on each element a view-like node passes through, if the node has several users.

    Eager autograd sums the gradients of a node's users in the node's input buffer, then
    passes the sum on. A view in the tape (reshape, select, stack, ...) emits no instruction,
    so the users' adjoints would be added straight into the source's adjoint chain, in another
    association: 1 ulp off (e.g. bezier_surface's net.reshape used by two bmm, or a param in
    several control-net entries). The id gives the view its own adjoint sum.

    Not used on storages that an in-place op writes (lower_fn checks): the ids would be a copy
    that does not see the write (numpy views do).

    Args:
        b: Builder.
        node: Lowered node.
        value: Its lowered value.
        first_new: First instruction index the node's rule emitted; older values are passed through.

    Returns:
        value, with passed-through non-const elements replaced by id instructions.
    """
    val = node.meta.get("val")
    if isinstance(b, incremental.LoggingBuilder) and isinstance(
        value, np.ndarray
    ):  # incremental: does the user count matter
        node.meta["passthrough"] = any(
            k < first_new and b.instrs[k].op != "const" for k in value.flat
        )
    if (
        incremental.effective_users(node) < 2
        or not isinstance(value, np.ndarray)
        or not isinstance(val, (Tensor, TensorMeta))
        or not val.dtype.is_floating_point
    ):
        return value
    # One id per element (position): a value at two positions (e.g. a param in two control-net entries)
    # gets two adjoint sums, as eager's two tensor elements.
    wrap = np.frompyfunc(
        lambda k: k if k >= first_new or b.instrs[k].op == "const" else b.emit("id", k),
        1,
        1,
    )
    return np.array(wrap(value), dtype=object).reshape(value.shape)


def _lookup(x, env: dict[Node, Any]):
    """Replace graph nodes in args (also inside lists and dicts) by their lowered values."""
    if isinstance(x, Node):
        return env[x]
    if isinstance(x, (list, tuple)):
        return type(x)(_lookup(v, env) for v in x)
    if isinstance(x, dict):
        return {k: _lookup(v, env) for k, v in x.items()}
    return x


def _const_array(b: TapeBuilder, t: Tensor) -> np.ndarray:
    """Object array of const instructions with the shape of t."""
    ids = [b.const(v) for v in t.detach().flatten().tolist()]
    return np.array(ids, dtype=object).reshape(tuple(t.shape))


def _as_array(b: TapeBuilder, x) -> np.ndarray:
    """Lowered tensor as is; a Python number as a 0-d const array."""
    if isinstance(x, np.ndarray):
        return x
    return np.array(b.const(float(x)), dtype=object)


# Emission order along a last dim of size k when an input is broadcast along it.
# ad.reverse adds the adjoints of a value's uses in reverse emission order; torch sums the
# gradient of the broadcast input over that dim like a last-dim sum: (g0 + g2) + g1 for k = 3
# (two accumulators), g0 + g1 for k = 2. The orders below give these sums (exact when the
# input has no other use; e.g. bezier_surface's Bv.unsqueeze(-1) * tmp and normal / |normal|).
_BROADCAST_ORDER = {2: (1, 0), 3: (1, 2, 0)}


def _apply(b: TapeBuilder, op: str, *xs, imm: Imm = None) -> np.ndarray:
    """Emit op elementwise over broadcast arrays (C order; see _BROADCAST_ORDER for the last dim)."""
    arrays: tuple[Any, ...] = np.broadcast_arrays(*(_as_array(b, x) for x in xs))
    order = _BROADCAST_ORDER.get(arrays[0].shape[-1]) if arrays[0].ndim else None
    if order is None or not any(np.ndim(x) and np.shape(x)[-1] == 1 for x in xs):
        out = np.frompyfunc(lambda *ids: b.emit(op, *ids, imm=imm), len(arrays), 1)(
            *arrays
        )
        return np.array(out, dtype=object)
    out = np.empty(arrays[0].shape, dtype=object)
    for pos in np.ndindex(arrays[0].shape[:-1]):
        for j in order:
            out[pos + (j,)] = b.emit(op, *(a[pos + (j,)] for a in arrays), imm=imm)
    return out


def _reduce(b: TapeBuilder, op: str, values: list[int]) -> int:
    """Chain op over tape values: op(op(v0, v1), v2) ..."""
    out = values[0]
    for v in values[1:]:
        out = b.emit(op, out, v)
    return out


def _traced_shape(node: Node, i: int = 0) -> tuple[int, ...]:
    """Shape of the i-th tensor argument of node in the trace."""
    return tuple(_node_arg(node, i).meta["val"].shape)


def _check_not_point_dim(node: Node, dim: int) -> None:
    """Index ops on the point dim cannot be lowered: each thread sees one point."""
    if _traced_shape(node)[dim] == N_TRACE:
        raise NotImplementedError(f"{node.target} on the point dim (node {node.name})")


# ---- rules: rule(b, node, *args, **kwargs) -> lowered value ----


def _unary(op: str):
    return lambda b, node, x: _apply(b, op, x)


def _binary(op: str):
    def rule(b, node, x, y, alpha=1):
        if alpha != 1:
            raise NotImplementedError(f"{node.target} with alpha={alpha}")
        return _apply(b, op, x, y)

    return rule


def _div(b, node, x, y, rounding_mode=None):
    """x / y; torch divides by a scalar as x * (1 / s), with 1 / s rounded in the dtype.

    - y a Python number, CUDA and MPS: one const 1 / y (MPS: not measured).
    - y a 0-dim CPU tensor, CUDA: 1 / y computed on the tape.
    - otherwise (and always on CPU): div.
    Measured on CUDA fp32 / fp64, forward and backward (autograd's grad / s is mul's backward); torch CPU divides.
    """
    if rounding_mode is not None:
        raise NotImplementedError(f"div with rounding_mode={rounding_mode}")
    val = node.meta["val"]
    if not isinstance(y, np.ndarray) and val.device.type != "cpu":
        inverse = float(
            torch.tensor(1.0, dtype=val.dtype) / torch.tensor(float(y), dtype=val.dtype)
        )
        return _apply(b, "mul", x, inverse)
    if val.device.type == "cuda" and _is_cpu_scalar(node.args[1]):
        return _apply(b, "mul", x, _apply(b, "div", 1.0, y))
    return _apply(b, "div", x, y)


def _is_cpu_scalar(arg) -> bool:
    """A Python number, or a 0-dim tensor on the CPU (torch passes both to CUDA kernels as scalars)."""
    if not isinstance(arg, Node):
        return True
    val = arg.meta["val"]
    return val.ndim == 0 and val.device.type == "cpu"


def _rsub(b, node, x, other, alpha=1):
    if alpha != 1:
        raise NotImplementedError(f"rsub with alpha={alpha}")
    return _apply(b, "sub", other, x)


def _clamp(b, node, x, lo=None, hi=None):
    # torch.clamp(x, lo, hi) = min(max(x, lo), hi)
    if lo is not None:
        x = _apply(b, "clamp_min", x, imm=float(lo))
    if hi is not None:
        x = _apply(b, "clamp_max", x, imm=float(hi))
    return x


def _reduce_first(op: str):
    """max.dim / min.dim: chain of max_first / min_first. Returns (values, no indices)."""

    def rule(b, node, x, dim, keepdim=False):
        parts = _parts(node, x, dim)
        out = parts[0]
        for part in parts[1:]:
            out = _apply(b, op, out, part)
        if keepdim:
            out = np.expand_dims(out, dim)
        return (np.array(out, dtype=object), None)

    return rule


def _min_dim(b, node, x, dim, keepdim=False):
    """aten.min.dim: loop instructions over repeated items (loop_detect), else a min_first chain."""
    from torchcad.compiler.frontend import (
        loop_detect,  # loop_detect imports this module
    )

    return loop_detect.min_dim(b, node, x, dim, keepdim)


def _norm(b, node, x, ord=2, dim=None, keepdim=False, dtype=None):
    if ord != 2 or dim is None or len(dim) != 1 or dtype is not None:
        raise NotImplementedError(
            f"linalg_vector_norm(ord={ord}, dim={dim}, keepdim={keepdim}, dtype={dtype})"
        )
    parts = _parts(node, x, dim[0])
    if len(parts) not in (2, 3):
        raise NotImplementedError(f"norm over {len(parts)} values")
    out = _apply(b, f"norm{len(parts)}", *parts)
    return np.expand_dims(out, dim[0] % x.ndim) if keepdim else out


def _parts(node: Node, x: np.ndarray, dim: int) -> list[np.ndarray]:
    """Split x along dim into its k slices (k = size of dim)."""
    _check_not_point_dim(node, dim)
    return [np.take(x, i, axis=dim) for i in range(x.shape[dim])]


def _sum_in_order(b: TapeBuilder, parts: list, n_acc: int) -> np.ndarray:
    """Sum like torch CUDA: element i goes to accumulator i % n_acc; then add the accumulators.

    Measured against eager torch: last dim n_acc=2 (k <= 4), outer dim n_acc=4 (k <= 16).
    """
    accs = []
    for j in range(min(n_acc, len(parts))):
        acc = parts[j]
        for part in parts[j + n_acc :: n_acc]:
            acc = _apply(b, "add", acc, part)
        accs.append(acc)
    total = accs[0]
    for acc in accs[1:]:
        total = _apply(b, "add", total, acc)
    return total


def _sum(b, node, x, dims, keepdim=False, dtype=None):
    if len(dims) != 1 or keepdim or dtype is not None:
        raise NotImplementedError(f"sum(dims={dims}, keepdim={keepdim}, dtype={dtype})")
    d = dims[0] % x.ndim
    k = x.shape[d]
    is_last = d == x.ndim - 1
    if (is_last and k > 4) or (not is_last and k > 16):
        raise NotImplementedError(
            f"sum over {k} values ({'last' if is_last else 'outer'} dim): order not measured"
        )
    device = node.args[0].meta["val"].device.type
    if device == "mps":
        # torch MPS: last dim pairwise (x0 + x1) + (x2 + x3);
        # outer dim 8 accumulators (the order for > 6128 rows).
        if is_last:
            parts = _parts(node, x, d)
            while len(parts) > 1:
                parts = [
                    _apply(b, "add", *parts[i : i + 2])
                    if i + 1 < len(parts)
                    else parts[i]
                    for i in range(0, len(parts), 2)
                ]
            return parts[0]
        return _sum_in_order(b, _parts(node, x, d), n_acc=8)
    # torch CPU sums in sequence (measured: exact for k <= 4; outer dim k > 4 exact in fp64 only).
    return _sum_in_order(
        b, _parts(node, x, d), n_acc=1 if device == "cpu" else (2 if is_last else 4)
    )


def _logsumexp(b, node, x, dims, keepdim=False):
    if len(dims) != 1 or keepdim:
        raise NotImplementedError(f"logsumexp(dims={dims}, keepdim={keepdim})")
    d = dims[0] % x.ndim
    k = x.shape[d]
    # The op's sum order is the outer-dim order; on the last dim it only holds for k = 2.
    if k > MAX_LOGSUMEXP or (d == x.ndim - 1 and k > 2):
        raise NotImplementedError(
            f"logsumexp over {k} values (dim {d} of {x.ndim}): order not measured"
        )
    return _apply(b, f"logsumexp{k}", *_parts(node, x, d))


def _softmax(b, node, x, dim, half_to_float=False):
    """softmax over the last dim: per position one group of softmax{k} instructions (compiler.softmax)."""
    d = dim % x.ndim
    if d != x.ndim - 1 or half_to_float:
        raise NotImplementedError(
            f"_softmax(dim={dim}, half_to_float={half_to_float}): only the last dim"
        )
    k, device = x.shape[d], node.meta["val"].device.type
    if device == "mps" or (
        device == "cpu"
        and (k != 8 or torch.backends.cpu.get_cpu_capability() != "AVX2")
    ):
        raise NotImplementedError(
            f"softmax over {k} values on {device}: torch's order not measured "
            "(measured: CUDA k <= 16, CPU AVX2 k = 8)"
        )
    parts = np.broadcast_arrays(*_parts(node, x, d))
    out = np.empty(x.shape, dtype=object)
    for pos in np.ndindex(parts[0].shape):
        for j, y in enumerate(
            softmax.emit_softmax(b.emit, [int(part[pos]) for part in parts])
        ):
            out[pos + (j,)] = y
    return out


def _select(b, node, x, dim, index):
    # Basic indexing gives a numpy view, like torch: copy_ into the result writes into x.
    # The trailing ... keeps a 0-d view when x is 1-d (u[i] = 1.0 in workplane bases), not an element.
    _check_not_point_dim(node, dim)
    return x[(slice(None),) * (dim % x.ndim) + (index, ...)]


def _expand(b, node, x, size, implicit=False):
    shape = [1] * (len(size) - x.ndim) + list(x.shape)
    target = [
        shape[i] if s == -1 else (1 if s == N_TRACE else s) for i, s in enumerate(size)
    ]
    return np.broadcast_to(x, target)


def _diag_embed(b, node, x, offset=0, dim1=-2, dim2=-1):
    """x on the diagonal of new last two dims, zeros elsewhere (scale's point map)."""
    if (offset, dim1, dim2) != (0, -2, -1):
        raise NotImplementedError(
            f"diag_embed(offset={offset}, dim1={dim1}, dim2={dim2})"
        )
    _check_not_point_dim(node, -1)
    k = x.shape[-1]
    out = np.full((*x.shape, k), b.const(0.0), dtype=object)
    out[..., range(k), range(k)] = x
    return out


def _diagonal(b, node, x, offset=0, dim1=0, dim2=1):
    _check_not_point_dim(node, dim1)
    _check_not_point_dim(node, dim2)
    return np.diagonal(x, offset, dim1, dim2)


def _copy_(b, node, dst, src, non_blocking=False):
    # In-place: later users of dst (and of views into it) see the new values.
    dst[...] = np.broadcast_to(src, dst.shape)
    return dst


def _fill_(b, node, dst, value):
    # x[i] = 1.0 on a tensor (workplane bases): torch 2.15 records fill_ of the select view, not copy_.
    dst[...] = b.const(float(value))
    return dst


def _slice(b, node, x, dim=0, start=None, end=None, step=1):
    _check_not_point_dim(node, dim)
    index = [slice(None)] * x.ndim
    index[dim] = slice(start, end, step)
    return x[tuple(index)]


def _squeeze(b, node, x, dim):
    # Squeeze only dims of size 1 in the trace; the point dim has size N_TRACE there.
    return np.squeeze(x, axis=dim) if _traced_shape(node)[dim] == 1 else x


def _full(b, node, size, value, **kwargs):
    shape = tuple(1 if s == N_TRACE else s for s in size)
    return np.full(shape, b.const(float(value)), dtype=object)


def _linspace(b, node, start, end, steps, **kwargs):
    # All args are numbers: run torch's own kernel once (same device) and bake the values in.
    return _const_array(b, aten.linspace.default(start, end, steps, **kwargs))


def _to_copy(b, node, x, dtype=None, **kwargs):
    if _is_const_upcast(b, node, x, dtype):
        return x  # the same numbers: an upcast of a float is exact
    # Integer values are kept as floats in the tape. A cast to int truncates, which is
    # the identity only on whole numbers, so accept it only right after floor.
    if (
        dtype is None
        or dtype.is_floating_point
        or node.args[0].target is not aten.floor.default
    ):
        raise NotImplementedError(
            f"_to_copy(dtype={dtype}) of {node.args[0].target} (node {node.name})"
        )
    return x


def _is_const_upcast(b: TapeBuilder, node: Node, x, dtype) -> bool:
    """Whether node casts consts (e.g. a float32 linspace or control net) to the wider float type of the points.

    Casts of computed values stay refused: eager computed them in the narrower type.
    """
    source = cast(Node, node.args[0]).meta["val"].dtype
    points = next(iter(node.graph.find_nodes(op="placeholder"))).meta["val"].dtype
    return (
        isinstance(x, np.ndarray)
        and dtype == points
        and source.is_floating_point
        and torch.finfo(source).bits < torch.finfo(dtype).bits
        and all(b.instrs[k].op == "const" for k in x.flat)
    )


def _const_value(
    b: TapeBuilder, k: int, dtype: torch.dtype, memo: dict[int, float | None]
) -> float | None:
    """Value of tape value k if it depends on consts only (no point, param or local), else None.

    Args:
        b: Builder that holds k.
        k: Instruction index.
        dtype: Tape dtype (the ops run in it, as in the kernel).
        memo: Results so far (filled in place).

    Returns:
        The value (computed with the ops' torch functions on the CPU), or None.
    """
    if k not in memo:
        ins = b.instrs[k]
        if ins.op in INPUT_OPS:
            memo[k] = ins.imm if ins.op == "const" else None
        else:
            args = []
            for a in ins.args:
                value = _const_value(b, a, dtype, memo)
                if value is None:
                    memo[k] = None
                    return None
                args.append(torch.tensor(value, dtype=dtype))
            torch_fn = OPS[ins.op].torch_fn
            assert torch_fn is not None, f"{ins.op} has no torch function"
            memo[k] = float(torch_fn(*args, *([] if ins.imm is None else [ins.imm])))
    return memo[k]


def _gather(b, node, x, dim, index, sparse_grad=False):
    # out[..., i, ...] = x[..., index[..., i, ...], ...] along dim.
    # Index known at compile time (consts only): pick the tape value directly.
    # Index depends on params or points: a chain of selects per element,
    # select(index == 0, x_0, select(index == 1, x_1, ... x_{k-1})); an index outside
    # [0, k) then gives x_{k-1} (torch raises an error).
    _check_not_point_dim(node, dim)
    dim %= x.ndim
    picker = Picker(b, node)
    out = np.empty(index.shape, dtype=object)
    for pos in np.ndindex(index.shape):
        out[pos] = picker.pick(
            [x[pos[:dim] + (j,) + pos[dim + 1 :]] for j in range(x.shape[dim])],
            index[pos],
        )
    return out


class Picker:
    """options[index] for a tape value index (gather, index.Tensor), shared compares per lowered node."""

    def __init__(self, b: TapeBuilder, node: Node) -> None:
        self.b, self.node = b, node
        self.memo: dict[int, float | None] = {}
        self.is_j: dict[
            tuple[int, int], int
        ] = {}  # (index value, j) -> eq: compares get no adjoint, so sharing is safe for AD

    def pick(self, options: list[int], index: int) -> int:
        """Index known at compile time: the option itself; else a select chain (an index outside [0, k) gives the last option).

        Args:
            options: Tape value per position.
            index: Tape value of the index.

        Returns:
            Tape value of the picked option.
        """
        b, k = self.b, len(options)
        known = _const_value(b, index, self.node.meta["val"].dtype, self.memo)
        if known is not None:
            if known not in range(k):
                raise IndexError(
                    f"index {known} outside [0, {k}) (node {self.node.name})"
                )
            return options[int(known)]
        picked = options[-1]
        for j in reversed(range(k - 1)):
            if (index, j) not in self.is_j:
                self.is_j[index, j] = b.emit("eq", index, b.const(float(j)))
            picked = b.emit("select", self.is_j[index, j], options[j], picked)
        return picked


def _pow_tensor(b, node, x, exponent):
    # A CPU scalar exponent may take torch's scalar-exponent kernel (x * x for 2, ...): not measured.
    e = node.args[1].meta["val"]
    if e.ndim == 0 and e.device.type == "cpu":
        raise NotImplementedError(f"pow with a CPU scalar exponent (node {node.name})")
    return _apply(b, "pow", x, exponent)


def _ne(b, node, x, y):
    # a != b is exactly not (a == b), also for NaN.
    return _apply(b, "not", _apply(b, "eq", x, y))


def _bool_binary(op: str):
    """bitwise_and / bitwise_or: only on bool tensors (then they equal logical and / or)."""

    def rule(b, node, x, y):
        if any(
            isinstance(a, Node) and a.meta["val"].dtype != torch.bool
            for a in node.args[:2]
        ):
            raise NotImplementedError(
                f"{node.target} on non-bool tensors (node {node.name})"
            )
        return _apply(b, op, x, y)

    return rule


def _view(b, node, x, size):
    """view / _unsafe_view: the point dim must stay one whole dim, with the same dims before it."""
    shape_in = _traced_shape(node)
    shape_out = tuple(node.meta["val"].shape)
    if N_TRACE in shape_in or N_TRACE in shape_out:
        same_split = (
            shape_in.count(N_TRACE) == 1
            and shape_out.count(N_TRACE) == 1
            and math.prod(shape_in[: shape_in.index(N_TRACE)])
            == math.prod(shape_out[: shape_out.index(N_TRACE)])
        )
        if not same_split:
            raise NotImplementedError(
                f"{node.target} mixes the point dim with other dims: {shape_in} -> {shape_out} (node {node.name})"
            )
    return x.reshape(tuple(1 if s == N_TRACE else s for s in shape_out))


def _unbind(b, node, x, dim=0):
    # Basic indexing gives numpy views, like torch.
    _check_not_point_dim(node, dim)
    d = dim % x.ndim
    return [x[(slice(None),) * d + (i,)] for i in range(x.shape[d])]


def _squeeze_all(b, node, x):
    # Squeeze the dims of size 1 in the trace; the point dim has size N_TRACE there.
    dims = tuple(d for d, size in enumerate(_traced_shape(node)) if size == 1)
    return np.squeeze(x, axis=dims)


def _reduce_all(op: str):
    """all() / any() / max() / min() over every element: one chain (param checks only)."""

    def rule(b, node, x):
        if N_TRACE in _traced_shape(node):
            raise NotImplementedError(f"{node.target} over the point dim")
        return np.array(_reduce(b, op, list(x.flat)), dtype=object)

    return rule


RULES: dict[object, Callable] = {
    aten.add.Tensor: _binary("add"),
    aten.sub.Tensor: _binary("sub"),
    aten.mul.Tensor: _binary("mul"),
    aten.div.Tensor: _div,
    aten.rsub.Scalar: _rsub,
    aten.minimum.default: _binary("min"),
    aten.maximum.default: _binary("max"),
    aten.neg.default: _unary("neg"),
    aten.abs.default: _unary("abs"),
    aten.cos.default: _unary("cos"),
    aten.floor.default: _unary("floor"),
    aten.sin.default: _unary("sin"),
    aten.tan.default: _unary("tan"),
    aten.clamp.default: _clamp,
    aten.max.dim: _reduce_first("max_first"),
    aten.min.dim: _min_dim,
    aten.linalg_vector_norm.default: _norm,
    # torch.norm on MPS traces as aten.norm (on CUDA and CPU as linalg_vector_norm); p = None means 2.
    aten.norm.ScalarOpt_dim: lambda b, node, x, p, dim, keepdim=False: _norm(
        b, node, x, 2 if p is None else p, dim, keepdim
    ),
    aten.unsqueeze.default: lambda b, node, x, dim: np.expand_dims(x, dim),
    aten.squeeze.dim: _squeeze,
    aten.select.int: _select,
    aten.slice.Tensor: _slice,
    aten.view.default: _view,
    # numpy views, like torch
    aten.transpose.int: lambda b, node, x, dim0, dim1: np.swapaxes(x, dim0, dim1),
    aten.diagonal.default: _diagonal,
    aten.diag_embed.default: _diag_embed,
    aten.linspace.default: _linspace,
    aten._to_copy.default: _to_copy,
    aten.stack.default: lambda b, node, xs, dim=0: np.stack(xs, axis=dim),
    aten.cat.default: lambda b, node, xs, dim=0: np.concatenate(xs, axis=dim),
    aten.zeros.default: lambda b, node, size, **kwargs: _full(b, node, size, 0.0),
    aten.ones.default: lambda b, node, size, **kwargs: _full(b, node, size, 1.0),
    aten.full.default: _full,
    aten.sqrt.default: _unary("sqrt"),
    aten.squeeze.default: _squeeze_all,
    aten.bitwise_not.default: _unary("not"),
    aten.lt.Scalar: _binary("lt"),
    aten.le.Scalar: _binary("le"),
    aten.gt.Scalar: _binary("gt"),
    aten.ge.Scalar: _binary("ge"),
    aten.eq.Scalar: _binary("eq"),
    aten.lt.Tensor: _binary("lt"),
    aten.le.Tensor: _binary("le"),
    aten.gt.Tensor: _binary("gt"),
    aten.ge.Tensor: _binary("ge"),
    aten.eq.Tensor: _binary("eq"),
    aten.ne.Scalar: _ne,
    aten.ne.Tensor: _ne,
    aten.bitwise_and.Tensor: _bool_binary("and"),
    aten.bitwise_or.Tensor: _bool_binary("or"),
    aten.where.self: lambda b, node, c, x, y: _apply(b, "select", c, x, y),
    aten.clamp_min.default: lambda b, node, x, lo: _clamp(b, node, x, lo=lo),
    aten.clamp_max.default: lambda b, node, x, hi: _clamp(b, node, x, hi=hi),
    aten.reciprocal.default: _unary("reciprocal"),
    aten.exp.default: _unary("exp"),
    aten.log.default: _unary("log"),
    aten.atan2.default: _binary("atan2"),
    aten.pow.Tensor_Tensor: _pow_tensor,
    # x.detach() is recorded as aten.alias (record.py, as make_fx): same value, no gradient.
    aten.alias.default: _unary("detach"),
    aten._unsafe_view.default: _view,
    aten.unbind.int: _unbind,
    aten.all.default: _reduce_all("and"),
    aten.any.default: _reduce_all("or"),
    aten.max.default: _reduce_all("max"),
    aten.min.default: _reduce_all("min"),
    aten.logsumexp.default: _logsumexp,
    aten._softmax.default: _softmax,
    aten.expand.default: _expand,
    aten.clone.default: lambda b, node, x, memory_format=None: x.copy(),
    aten.lift_fresh_copy.default: lambda b, node, x: x.copy(),
    aten.copy_.default: _copy_,
    aten.fill_.Scalar: _fill_,
    operator.getitem: lambda b, node, x, i: x[i],
    # markers of torchcad.utils.point_gradient
    grad_begin._opoverload: gradient_region.begin,
    grad_end._opoverload: gradient_region.end,
}

# More rules (pow, argmin, factories, sum and gather on top of _sum / _gather, ...) live in solver_rules.
# A key in both tables would silently replace this module's rule: forbidden.
# Imported here, not at the top: solver_rules imports this module and reads its rules.
solver_rules = importlib.import_module("torchcad.compiler.frontend.solver_rules")

_overlap = RULES.keys() & solver_rules.RULES.keys()
if _overlap:
    raise RuntimeError(
        f"ops with a rule in both lower.RULES and solver_rules.RULES: {sorted(map(str, _overlap))}"
    )
RULES |= solver_rules.RULES
