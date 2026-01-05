"""Compile a TorchCAD program with its numeric params as tape inputs.

One compile serves every param value and every batch of designs. The params
go into a [B, P] buffer. Before each run the param checks of the program
(torchcad::check) are evaluated per design; if one fails, the failing design is
rebuilt in eager TorchCAD, which raises the original error message.
"""

import weakref
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from torchcad.compiler import interp
from torchcad.compiler.backends.cuda import runtime as runtime_cuda
from torchcad.compiler.frontend import incremental
from torchcad.compiler.frontend.lower import Lowered, lower_fn
from torchcad.core import Shape, build_hook, cache_hook, node_call_hook
from torchcad.program import CADProgram

if TYPE_CHECKING:
    from torchcad.compiler.taps import NodeProgram, NodeTable


def is_numeric(value: object) -> bool:
    """True if a param value becomes a tape input: a number, a flat list of numbers, or a float [B, K] tensor.

    Every other value (bool, str, nested list, int tensor, ...) is baked into the tape.

    Args:
        value: Param value.

    Returns:
        bool.
    """
    if isinstance(value, bool):
        return False
    if isinstance(value, (int, float)):
        return True
    if isinstance(value, list):
        return bool(value) and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in value
        )
    return isinstance(value, Tensor) and value.is_floating_point() and value.dim() == 2


def as_row(value: object, device: str | torch.device, dtype: torch.dtype) -> Tensor:
    """A numeric param value as a [B, K] tensor (numbers and lists: B = 1).

    Args:
        value: Value with is_numeric(value).
        device: Target device.
        dtype: Target dtype.

    Returns:
        [B, K] tensor (keeps autograd for tensors).
    """
    if isinstance(value, Tensor):
        return value.to(device=device, dtype=dtype)
    if isinstance(value, (int, float)):
        row = [float(value)]
    else:
        assert isinstance(value, Iterable), f"not a numeric param value: {value!r}"
        row = [float(v) for v in value]
    return torch.tensor([row], device=device, dtype=dtype)


def numeric_params(
    prog: CADProgram, device: str, dtype: torch.dtype
) -> dict[str, Tensor]:
    """Params that become tape inputs (is_numeric), as [1, K] tensors: the values of the first design.

    Args:
        prog: Program.
        device: Device of the tensors.
        dtype: Dtype of the tensors.

    Returns:
        Param name -> [1, K] tensor, detached.
    """
    return {
        name: as_row(value, device, dtype)[:1].detach()
        for name, value in prog.params.items()
        if is_numeric(value)
    }


def body_outputs(
    prog: CADProgram, points: Tensor, values: dict[str, Tensor]
) -> dict[str, Tensor]:
    """Eager field of every body for these param values (the reference the tape must match)."""
    built = prog.with_params(**values)
    names = built.body_names if built.is_multi_body else [None]
    return {str(name): built.get_shape(name)(points) for name in names}


NodeCall = Callable[
    [Shape, Tensor, Callable[[Shape, Tensor], Tensor]], Tensor
]  # torchcad.core.node_call_hook contract
_Key = tuple  # shared_body_outputs: node (name or Shape id) and points layout (_points_key)


def shared_body_outputs(
    prog: CADProgram,
    points: Tensor,
    values: dict[str, Tensor],
    evaluate_node: NodeCall | None = None,
) -> dict[str, Tensor]:
    """body_outputs for the trace: a named node that several bodies call at the same points runs once.

    Bodies that share a subtree (bwb_analytical: the skin in the chassis and the lid) then trace and
    lower it once. "Same node": the same YAML name (the builder makes a new Shape per reference); in a
    program with imports, whose sub-programs may reuse names, the same Shape object. "Same points": the same memory, shape and strides, unchanged since (views such as
    each body's points.unsqueeze(0) count as the same); the points of every call are kept alive, so their
    memory is not reused while the trace runs. A second call inside the same body still runs again, as in eager: each body's own
    tape, and so each body's gradient block (blocked_vjp), stays what it was (same bits).

    Args:
        prog: Program.
        points: [N, 3] points.
        values: Param name -> [1, K] tensor.
        evaluate_node: How a named node runs (templates: a call for a costly leaf); None: it runs.

    Returns:
        Body name -> [1, N] field.
    """
    session = incremental.active.get()
    build_token = build_hook.set(session.build) if session is not None else None
    cache_token = cache_hook.set(session.program_cache) if session is not None else None
    try:
        return _shared_body_outputs(prog, points, values, evaluate_node, session)
    finally:
        if build_token is not None and cache_token is not None:
            build_hook.reset(build_token)
            cache_hook.reset(cache_token)


def _shared_body_outputs(
    prog: CADProgram,
    points: Tensor,
    values: dict[str, Tensor],
    evaluate_node: NodeCall | None,
    session: "incremental.Session | None",
) -> dict[str, Tensor]:
    """shared_body_outputs; with an incremental session, named nodes may reuse recorded fragments."""
    built = prog.with_params(**values)
    names = built.body_names if built.is_multi_body else [None]
    by_name = not prog._sub_programs
    done: dict[
        _Key, tuple[Tensor, frozenset[_Key], Shape, Tensor]
    ] = {}  # value, named calls inside it, refs
    out = {}
    for name in names:
        called: set[_Key] = (
            set()
        )  # named calls of this body so far (a shared one with the calls inside it)
        inside: list[set[_Key]] = []  # calls inside each running call
        state = (
            incremental.SharedState(done, called, inside)
            if session is not None
            else None
        )

        def call(
            shape: Shape,
            pts: Tensor,
            evaluate: Callable[[Shape, Tensor], Tensor],
            called: set = called,
            inside: list = inside,
            state=state,
        ) -> Tensor:
            # faces and nodes inside a primitive: names repeat across shapes ("top", "swept"), never cached
            info = shape.tap_info
            if info is not None and (info.face or info.kind is not None):
                return evaluate(shape, pts)
            key = (shape.name if by_name else id(shape), _points_key(pts))
            if key in done and called.isdisjoint(
                done[key][1] | {key}
            ):  # no node of it used in this body yet
                value, nested, _, _ = done[key]
                called.update(nested, [key])
                for calls in inside:
                    calls.update(nested, [key])
                if session is not None:
                    session.note_hit(key, value)
                return value
            if session is not None:
                spliced = session.try_splice(shape, pts, key, state)
                if spliced is not None:
                    value, nested = spliced
                    done.setdefault(key, (value, nested, shape, pts))
                    return value
            called.add(key)
            inside.append(set())
            run = session.enter(shape, pts) if session is not None else None
            value = (
                evaluate(shape, pts)
                if evaluate_node is None
                else evaluate_node(shape, pts, evaluate)
            )
            nested = frozenset(inside.pop())
            for calls in inside:
                calls.update(nested, [key])
            if session is not None:
                session.exit(run, key, value)
            done.setdefault(key, (value, nested, shape, pts))
            return value

        token = node_call_hook.set(call)
        try:
            out[str(name)] = built.get_shape(name)(points)
        finally:
            node_call_hook.reset(token)
    return out


def _points_key(points: Tensor) -> tuple:
    """Points with this key hold the same values (the caller keeps the tensors alive)."""
    return (
        points.data_ptr(),
        tuple(points.shape),
        points.stride(),
        points.dtype,
        points.device,
        points._version,
    )


@dataclass(frozen=True)
class CompiledProgram:
    """A program lowered once, with params as inputs.

    Attributes:
        prog: Source program (used to rebuild a design whose checks fail).
        lowered: Tape, check tape and param slots.
        defaults: Param values from the program, [1, K] each.
        lowered_device: Device the tape was traced on.
        lowered_dtype: Dtype the tape was traced with.
        nodes: Node table (taps) if the program was compiled with taps, else None.
    """

    prog: CADProgram
    lowered: Lowered
    defaults: dict[str, Tensor]
    lowered_device: str
    lowered_dtype: torch.dtype
    nodes: "NodeTable | None" = field(default=None, compare=False, repr=False)

    def param_buffer(self, values: dict[str, Tensor] | None = None) -> Tensor:
        """[B, P] buffer from param values ([B, K] each); missing params take their defaults.

        Args:
            values: Param name -> [B, K] tensor. All given tensors must have the same B.

        Returns:
            [B, P] tensor in slot order.
        """
        values = values or {}
        n_designs = next(iter(values.values())).shape[0] if values else 1
        columns = [
            values.get(name, self.defaults[name].expand(n_designs, -1))
            for name in self.lowered.param_slots
        ]
        if not columns:  # a program without numeric params
            return torch.zeros(
                n_designs, 0, device=self.lowered_device, dtype=self.lowered_dtype
            )
        return torch.cat(columns, dim=1)

    def check_flags(self, params: Tensor) -> Tensor:
        """[B] bool on the device: True where every param check passes. No host sync.

        The check tape runs as a CUDA kernel with one dummy point per design
        (on other devices it runs in the interpreter).
        """
        n_designs = params.shape[0]
        if self.lowered.check_tape is None:
            return torch.ones(n_designs, dtype=torch.bool, device=params.device)
        point = torch.zeros(1, 3, device=params.device, dtype=params.dtype)
        run = runtime_cuda.run if params.device.type == "cuda" else interp.run
        return run(self.lowered.check_tape, point, params)["ok"].reshape(n_designs) != 0

    def raise_failed_check(self, params: Tensor, ok: Tensor) -> None:
        """Rebuild the first failing design in eager TorchCAD, which raises the original error.

        Args:
            params: [B, P] buffer that was checked.
            ok: [B] flags from check_flags.
        """
        design = int((~ok).nonzero()[0])
        row = params[design : design + 1]
        values = {
            name: row[:, slots] for name, slots in self.lowered.param_slots.items()
        }
        point = torch.zeros(1, 3, device=params.device, dtype=params.dtype)
        body_outputs(
            self.prog, point, values
        )  # builds the shapes in eager: raises the original ValueError
        raise RuntimeError(
            f"tape check failed for design {design}, but eager TorchCAD accepted its params"
        )

    def check(self, params: Tensor) -> None:
        """Raise the eager TorchCAD error if a param check fails for any design (one host sync)."""
        ok = self.check_flags(params)
        if not bool(ok.all()):
            self.raise_failed_check(params, ok)

    def run(self, points: Tensor, params: Tensor) -> dict[str, Tensor]:
        """Check the params, then evaluate every body on the GPU: name -> [B, N]."""
        self.check(params)
        return runtime_cuda.run(self.lowered.tape, points, params)


def compile_program(
    prog: CADProgram, device: str, dtype: torch.dtype, taps: list[str] | None = None
) -> CompiledProgram:
    """Lower a program once with its numeric params as tape inputs.

    Args:
        prog: Program, loaded on device.
        device: Device of the program and the points.
        dtype: Point and param dtype.
        taps: Named nodes (paths or unique names, compiler.taps) to output after the bodies, or None.
            All tap sets of one program share one trace (node_program, cached per program object).

    Returns:
        CompiledProgram.
    """
    if taps is not None:
        return node_program(prog, device, dtype).with_taps(taps)
    defaults = numeric_params(prog, device, dtype)
    session = incremental.session_for(prog, "fused", device, dtype, defaults)
    lowered = lower_fn(
        lambda points, values: shared_body_outputs(prog, points, values),
        defaults,
        device,
        dtype,
        session=session,
    )
    return CompiledProgram(prog, lowered, defaults, device, dtype)


_node_programs: "weakref.WeakKeyDictionary[CADProgram, dict]" = (
    weakref.WeakKeyDictionary()
)


def node_program(prog: CADProgram, device: str, dtype: torch.dtype) -> "NodeProgram":
    """taps.node_program, cached per program object (weakly: the cache does not keep the program alive).

    Args:
        prog: Program.
        device: Device.
        dtype: Dtype.

    Returns:
        NodeProgram.
    """
    from torchcad.compiler import taps as node_taps  # taps imports this module

    per_prog = _node_programs.setdefault(prog, {})
    if (device, dtype) not in per_prog:
        per_prog[device, dtype] = node_taps.node_program(prog, device, dtype)
    return per_prog[device, dtype]
