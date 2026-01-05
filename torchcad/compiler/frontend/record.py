"""Op recorder: the aten graph of a function, recorded while it runs on real tensors (lower.trace).

A TorchDispatchMode that appends one torch.fx node per aten op, in the form make_fx(tracing_mode="real")
gives, so the frontend lowers both the same way (tests assert equal tapes). It is much cheaper per op:
no proxy objects, no fake tensor per output (node.meta["val"] is a TensorMeta: shape, dtype, device),
no stack or metadata capture, and no GraphModule code generation at the end.

What it copies from make_fx (torch 2.14, proxy_tensor.proxy_call), because the graph depends on it:
- every op is a node, also on constant inputs; a tensor the recorder did not produce (made before the
  trace, e.g. a cached tensor) is a get_attr node per use;
- a tuple or list output gets a getitem node per element, right after the op;
- an in-place op's output (the input tensor) is the in-place node from then on;
- detach is recorded as alias (make_fx's default decomposition), lift_fresh as lift_fresh_copy, and a
  CompositeImplicitAutograd op that reaches the mode is decomposed as autograd would have done;
- node.meta["reads_inputs"]: the value depends on a placeholder (reads_inputs; templates bake the rest);
- data-dependent ops (.item(), bool(tensor)) run without a node if their inputs are constants (made from
  Python numbers, at most one element, as make_fx tracks them), and raise otherwise.

Not supported (make_fx can, the recorder raises or does not know them): symbolic shapes, fake tensors,
tensor subclasses, pre-dispatch tracing. tests/compiler/test_record.py checks that make_fx gives the same
tapes.

The incremental trace (incremental.py) reuses runs of graph nodes across edits: a named node's ops are a
contiguous run between its node_call_hook call and return.
"""

import operator
import weakref
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, NamedTuple

import torch
from torch import Tensor
from torch.fx import Graph, Node
from torch.utils._python_dispatch import (
    TorchDispatchMode,
    _get_current_dispatch_mode,
    autograd_would_have_decomposed,
)

aten = torch.ops.aten
CONSTANT_NUMEL_LIMIT = (
    1  # as make_fx: only tensors with at most one element are tracked as constants
)


class TensorMeta(NamedTuple):
    """What the frontend reads from a recorded tensor (node.meta["val"])."""

    shape: torch.Size
    dtype: torch.dtype
    device: torch.device

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def is_cuda(self) -> bool:
        return self.device.type == "cuda"


@dataclass
class Trace:
    """A recorded (or make_fx) graph and the tensors its get_attr nodes name."""

    graph: Graph
    constants: dict[str, Tensor] = field(default_factory=dict)


def _meta(value: object) -> object:
    """node.meta["val"] of an op output: TensorMeta per tensor (also inside tuples and lists)."""
    if isinstance(value, Tensor):
        return TensorMeta(value.shape, value.dtype, value.device)
    if isinstance(value, (tuple, list)):
        return type(value)(_meta(v) for v in value)
    return value


class _Recorder(TorchDispatchMode):
    """Appends a node per aten op to a graph (see module docstring)."""

    @classmethod
    def _should_skip_dynamo(cls) -> bool:
        """False: torch does not wrap __torch_dispatch__ in torch._dynamo.disable. The recorder never runs
        under torch.compile, and the wrapper imports torch._dynamo on the first op (about 1 s in a new process)."""
        return False

    def __init__(self, trace: Trace) -> None:
        super().__init__()
        self.trace = trace
        # id(tensor) -> (weakref, node, constant or None). The weakref check keeps a reused id apart.
        self.tracked: dict[int, tuple[weakref.ref, Node, Tensor | None]] = {}
        self.attr_names: dict[int, tuple[weakref.ref, str]] = {}
        # Storages an in-place op wrote input-dependent values into, by address. The storage is kept alive while
        # recording: a freed address can be reused by a later tensor (caching allocator), which would then count
        # as input-dependent too, depending on what ran before (seen on stingray_uav: other template signatures).
        self.written_by_inputs: dict[int, torch.UntypedStorage] = {}

    def track(self, tensor: Tensor, node: Node, constant: Tensor | None = None) -> None:
        """From now on, tensor is the value of node."""
        self.tracked[id(tensor)] = (weakref.ref(tensor), node, constant)

    def _entry(self, tensor: Tensor) -> tuple[weakref.ref, Node, Tensor | None] | None:
        entry = self.tracked.get(id(tensor))
        return entry if entry is not None and entry[0]() is tensor else None

    def _arg(self, value: Any) -> Any:
        """Node args for op args: tracked tensors -> their nodes, other tensors -> a new get_attr node."""
        if isinstance(value, Tensor):
            entry = self._entry(value)
            return entry[1] if entry is not None else self._constant_node(value)
        if isinstance(value, (list, tuple)):
            return type(value)(self._arg(v) for v in value)
        return value

    def _constant_node(self, tensor: Tensor) -> Node:
        """get_attr node of a tensor the recorder did not produce (one name per tensor, one node per use)."""
        named = self.attr_names.get(id(tensor))
        if named is None or named[0]() is not tensor:
            name = f"_tensor_constant{len(self.trace.constants)}"
            self.trace.constants[name] = tensor
            named = self.attr_names[id(tensor)] = (weakref.ref(tensor), name)
        node = self.trace.graph.get_attr(named[1])
        node.meta["val"] = _meta(tensor)
        return node

    def _constants(self, flat: list[object]) -> tuple[bool, bool]:
        """(all_constant, any_constant) of the tensor args, as make_fx: untracked tensors count as constant."""
        entries = [self._entry(t) for t in flat if isinstance(t, Tensor)]
        tracked = [e for e in entries if e is not None]
        return all(e[2] is not None for e in tracked), any(
            e[2] is not None for e in tracked
        )

    def _constant_args(self, value: Any) -> Any:
        """Op args with each tracked tensor replaced by its constant."""
        if isinstance(value, Tensor):
            entry = self._entry(value)
            return value if entry is None else entry[2]
        if isinstance(value, (list, tuple)):
            return type(value)(self._constant_args(v) for v in value)
        if isinstance(value, dict):
            return {k: self._constant_args(v) for k, v in value.items()}
        return value

    def __torch_dispatch__(
        self,
        func: torch._ops.OpOverload,
        types: tuple,
        args: tuple = (),
        kwargs: dict | None = None,
    ) -> object:
        kwargs = kwargs or {}
        flat = _flatten((args, kwargs))
        if func is aten.detach.default:  # make_fx's default decomposition
            with self:
                return aten.alias.default(*args, **kwargs)
        if autograd_would_have_decomposed(func, flat):
            with self:
                out = func.decompose(*args, **kwargs)
                if out is not NotImplemented:
                    return out
        if func is aten.is_nonzero.default:
            with self:
                return (args[0] != 0).item()
        all_constant, any_constant = self._constants(flat)
        if torch.Tag.data_dependent_output in func.tags:
            if all_constant:
                return func(*self._constant_args(args), **self._constant_args(kwargs))
            raise RuntimeError(
                f"{func} reads a traced tensor's value (data-dependent control flow cannot be recorded)"
            )
        if func is aten.lift_fresh.default:
            func = aten.lift_fresh_copy.default
        node = self.trace.graph.create_node(
            "call_function",
            func,
            self._arg(args),
            self._arg(kwargs),
            name=self.trace.graph._target_to_str(func.overloadpacket.__name__),
        )
        out = func(*args, **kwargs)
        node.meta["val"] = _meta(out)
        node.meta["reads_inputs"] = any(
            isinstance(a, Node) and a.meta.get("reads_inputs", False)
            for a in _flatten((node.args, node.kwargs))
        ) or any(
            isinstance(t, Tensor)
            and t.untyped_storage().data_ptr() in self.written_by_inputs
            for t in flat
        )
        if node.meta[
            "reads_inputs"
        ]:  # an in-place write (x[i] = f(param)) makes the whole storage input-dependent,
            for t in _written(
                func, args, kwargs
            ):  # also the base tensor and other views of it
                storage = t.untyped_storage()
                if storage.data_ptr():  # empty storages share address 0: a write into one says nothing about the others
                    self.written_by_inputs[storage.data_ptr()] = storage
        constant = None
        if func is aten.lift_fresh_copy.default and out.numel() <= CONSTANT_NUMEL_LIMIT:
            constant = args[0].clone()
        elif (
            torch.Tag.nondeterministic_seeded not in func.tags
            and all_constant
            and any_constant
            and all(
                t.numel() <= CONSTANT_NUMEL_LIMIT
                for t in _flatten(out)
                if isinstance(t, Tensor)
            )
        ):
            constant = func(*self._constant_args(args), **self._constant_args(kwargs))
        self._track_output(out, node, constant)
        return out

    def _track_output(self, out: object, node: Node, constant: Any) -> None:
        """Map the op's output tensors to nodes; tuples and lists get a getitem node per element."""
        if isinstance(out, Tensor):
            self.track(out, node, constant)
        elif isinstance(out, (tuple, list)):
            for i, element in enumerate(out):
                item = self.trace.graph.call_function(operator.getitem, (node, i))
                item.meta["val"] = _meta(element)
                item.meta["reads_inputs"] = node.meta.get("reads_inputs", False)
                self._track_output(
                    element, item, None if constant is None else constant[i]
                )


def _written(func: torch._ops.OpOverload, args: tuple, kwargs: dict) -> list[Tensor]:
    """Tensors an op writes into (schema arguments with a write alias: in-place and out= ops)."""
    written = []
    for k, arg in enumerate(func._schema.arguments):
        if arg.alias_info is not None and arg.alias_info.is_write:
            value = args[k] if k < len(args) else kwargs.get(arg.name)
            written += [t for t in _flatten(value) if isinstance(t, Tensor)]
    return written


def _flatten(value: object) -> list[object]:
    """Leaves of nested tuples, lists and dict values."""
    if isinstance(value, (list, tuple)):
        return [leaf for v in value for leaf in _flatten(v)]
    if isinstance(value, dict):
        return [leaf for v in value.values() for leaf in _flatten(v)]
    return [value]


def record(fn: Callable[..., list[Tensor]], *inputs: Tensor) -> Trace:
    """Run fn(*inputs) and record its aten ops.

    Args:
        fn: Function of tensors that returns a list of tensors.
        *inputs: Example inputs (placeholders, in order).

    Returns:
        Trace: placeholders, op nodes, and an output node with the list of outputs.
    """
    trace = Trace(Graph())
    recorder = _Recorder(trace)
    for k, tensor in enumerate(inputs):
        node = trace.graph.placeholder(f"arg{k}_1")
        node.meta["val"] = _meta(tensor)
        node.meta["reads_inputs"] = True
        recorder.track(tensor, node)
    with recorder:
        outputs = fn(*inputs)
    trace.graph.output([recorder._arg(t) for t in outputs])
    return trace


def reads_inputs(tensor: Tensor) -> bool:
    """In the active recording: True if tensor depends on a traced input (points, params); False for a constant
    (made from Python numbers, or a tensor that existed before the trace). A tensor whose storage an in-place
    op wrote input-dependent values into counts as dependent (x = zeros(3); x[0] = cos(param)).
    Outside a recording: True (unknown)."""
    mode = _get_current_dispatch_mode()
    if not isinstance(mode, _Recorder):
        return True
    entry = mode._entry(tensor)
    if entry is not None and entry[1].meta.get("reads_inputs", False):
        return True
    return tensor.untyped_storage().data_ptr() in mode.written_by_inputs
