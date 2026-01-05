"""torch custom ops of a compiled tape, with autograd.

Ops (CUDA only; CPU and MPS run eager TorchCAD):
- torchcad_compiler::eval(points [N, 3], params [B, P], handle) -> fields [n_out, B, N]
- torchcad_compiler::eval_vjp(points, params, grad_fields [n_out, B, N], handle) -> (grad_points [N, 3], grad_params [B, P])
- torchcad_compiler::eval_vjp_vjp(points, params, grad_fields, gg_points [N, 3], gg_params [B, P], handle)
  -> (d points, d params, d grad_fields): backward of eval_vjp (double backward, create_graph=True).
  It has no backward itself (no third derivative).
Points may also be [B, N, 3], one set per design (emit_cuda.header); then the point gradients are
[B, N, 3] too, not summed over designs.
All three ops have vmap rules (autograd.grad with is_grads_batched=True): the vmap dim folds into the designs.

A custom op cannot take a Python object, so the tapes live in a module registry
and the op gets an int handle. One handle per distinct tape (equal tapes share it).

Backward runs one VJP kernel. Without taps: blocked_vjp.build, one code block per field,
each recomputed and reversed only where its incoming gradient is not 0. Else the full VJP
tape: all forward instructions (recomputed in registers, nothing saved), then reverse mode
seeded with grad_fields. The double backward runs one kernel too. Without taps:
blocked_vjp.build_double, one code block per field (forward, first and second reverse).
Else the VJP tape of the VJP tape (ad.vjp twice) in one block. The kernel writes one
gradient row per (point, design); torch sums them: over designs for d/d points,
over points for d/d params. Eager autograd sums in another order (per use of a
value, through expand backward), so these sums match eager at parity, not bit for bit.

Both kernels compute their costly param-only values once per design in a prologue kernel
(passes.split_uniform, runtime_cuda.compile_hoisted) when the call is large enough (runtime_cuda.hoist_pays);
this keeps every bit.

A tape with taps (torchcad.compiler.taps) uses the full VJP and the full double backward
(blocked_vjp assumes one output per body).

A tape with template calls (torchcad.compiler.templates) has no second-order rule through a call: its
double backward runs on the fused tape of the same tree (same values, params and outputs; see
set_fused_source and double_tape), built on first use.
"""

import threading
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass
from functools import cache

import torch
from torch import Tensor

from torchcad.compiler.ad import vjp
from torchcad.compiler.backends.cuda import emit as emit_cuda
from torchcad.compiler.backends.cuda import runtime as runtime_cuda
from torchcad.compiler.compile_env import paused_gc
from torchcad.compiler.ir import Tape
from torchcad.compiler.kernels import blocked_vjp, blocks
from torchcad.compiler.macros import iterate as iterate_macro
from torchcad.compiler.passes import Split, cse
from torchcad.compiler.taps import has_taps
from torchcad.utils.custom_ops import without_dynamo_guard


@dataclass(frozen=True)
class OpEntry:
    """Tapes behind one handle.

    Attributes:
        tape: Forward tape, one output per field.
    """

    tape: Tape

    @property
    def vjp(self) -> Tape:
        """Full gradient tape (vjp_tape), built on first use: the blocked backward does not need it."""
        return vjp_tape(self.tape)


_entries: list[OpEntry] = []
_handles: dict[Tape, int] = {}
_prefetched: dict[
    int, Future
] = {}  # handle -> backward compile started by prefetch_backward
_fused_sources: dict[
    int, Callable[[], Tape]
] = {}  # handle of a tape with template calls -> its fused tape maker
_fused: dict[int, Tape] = {}  # handle -> fused tape (double_tape), once built


@cache
@paused_gc()
def vjp_tape(tape: Tape) -> Tape:
    """Gradient tape for any incoming gradient of the outputs (ad.vjp, seed in local slots 0..n_out-1).

    Args:
        tape: Forward tape.

    Returns:
        Tape with outputs grad_point0..2 and grad_param0..P-1 (P = tape.n_params).
    """
    return vjp(tape)


@cache
def vjp_vjp_tape(tape: Tape) -> Tape:
    """Double backward tape: the VJP of the VJP tape (built on first use).

    Local slots: 0..n_out-1 incoming gradient of the fields (as in vjp_tape), then the incoming
    gradient of the VJP outputs: 3 slots for grad_points, P slots for grad_params.

    Args:
        tape: Forward tape.

    Returns:
        Tape with outputs grad_point0..2, grad_param0..P-1, grad_local0..n_out-1 (d / d grad_fields).
    """
    return vjp(vjp_tape(tape), first_seed=len(tape.outputs))


def register(tape: Tape) -> int:
    """Handle of a tape for the torchcad_compiler ops (registers it on first use).

    Args:
        tape: Forward tape with at least one output.

    Returns:
        Int handle.
    """
    if tape not in _handles:
        if not tape.outputs:
            raise ValueError("tape has no outputs")
        _entries.append(OpEntry(tape))
        _handles[tape] = len(_entries) - 1
        global _generation
        _generation += 1  # a new tape (a new tree): upgrades of older tapes not yet started wait (_schedule_full)
    return _handles[tape]


def has_calls(tape: Tape) -> bool:
    """True if the tape calls templates (torchcad.compiler.templates)."""
    return any(ins.op == "call" for ins in tape.instrs)


def set_fused_source(handle: int, make: Callable[[], Tape]) -> None:
    """Register how to build the fused tape of a tape with template calls (for its double backward).

    Args:
        handle: From register(), of a tape with template calls.
        make: Returns the fused tape of the same tree: the same outputs (in order) and param slots.
    """
    _fused_sources.setdefault(handle, make)


def _unrolled(tape: Tape) -> Tape:
    """The tape with the loops a gradient flows through unrolled (second order through them: on the steps)."""
    return iterate_macro.unroll(tape, iterate_macro.differentiated_loops(tape))


def double_tape(handle: int) -> Tape:
    """The tape whose double backward eval_vjp_vjp runs: the forward tape, or for a tape with template calls
    (no second-order rule through a call) the fused tape of the same tree (set_fused_source), built once;
    iterate loops unrolled (macros.iterate.unroll: the reverse of a loop has no reverse rule).

    Args:
        handle: From register().

    Returns:
        Tape with the outputs and param slots of the forward tape.
    """
    tape = _entries[handle].tape
    if not has_calls(tape):
        return iterate_macro.unroll(
            tape
        )  # second order through a loop: on the unrolled steps
    if handle not in _fused:
        make = _fused_sources.get(handle)
        if make is None:
            raise NotImplementedError(
                "double backward through a template call (no fused tape registered)"
            )
        # the trace may differentiate (e.g. a Newton solve): not inside an op, where autograd is off
        with torch.enable_grad():
            fused = make()
        if fused.n_params != tape.n_params or [n for n, _ in fused.outputs] != [
            n for n, _ in tape.outputs
        ]:
            raise RuntimeError(
                "the fused tape does not match the templates tape (outputs or params)"
            )
        _fused[handle] = _unrolled(fused)
    return _fused[handle]


def prefetch_backward(handle: int, points: Tensor, params: Tensor) -> None:
    """Start building and compiling the backward kernel of a forward call in the compile threads (CUDA).

    Called before the first forward that needs gradients, so the backward compiles while the forward
    compiles and runs; vjp_rows waits for it. Only the blocked VJP (tapes without taps), with the
    prologue choice of this call size. Does nothing if already started, or off CUDA.

    Args:
        handle: From register().
        points: [N, 3] or [B, N, 3] points of the forward call.
        params: [B, P] param buffer of the forward call.
    """
    tape = _entries[handle].tape
    if points.device.type != "cuda" or handle in _prefetched or has_taps(tape):
        return
    _prefetched[handle] = runtime_cuda.workers().submit(
        _start_backward,
        tape,
        points.device,
        points.shape[-2],
        params.shape[0],
        points.dtype,
    )


def _start_backward(
    tape: Tape, device: torch.device, n_points: int, n_designs: int, dtype: torch.dtype
) -> None:
    """prefetch_backward in a compile thread: blocked_vjp.build, then start the part compiles (no wait)."""
    with torch.cuda.device(device):
        shape = (
            torch.empty(n_points, 3, device="meta"),
            torch.empty(n_designs, tape.n_params, device="meta"),
        )
        kernel = blocked_vjp.build(tape)
        blocks.start_cuda(kernel, dtype, True, blocks.hoist_pays(kernel, *shape))
    if UPGRADE and len(kernel.blocks) > len(
        tape.outputs
    ):  # segmented: the full kernel builds and compiles behind it
        if (
            UPGRADE_DELAY > 0
        ):  # scheduled by the first backward that runs (vjp_rows): after this tree's first call
            _deferred[tape] = (tape, device, shape, dtype)
        else:
            _schedule_full(tape, device, shape, dtype)


def _schedule_full(
    tape: Tape, device: torch.device, shape: tuple[Tensor, Tensor], dtype: torch.dtype
) -> None:
    """Start the upgrade compile after UPGRADE_DELAY s, unless a newer tape was registered meanwhile (then it
    would take compile threads from the new tree's first call; it is started again at this tape's next backward)."""
    if UPGRADE_DELAY <= 0:
        runtime_cuda.workers().submit(_start_full, tape, device, shape, dtype)
        return
    generation = _generation

    def fire() -> None:
        if _generation == generation:
            runtime_cuda.workers().submit(_start_full, tape, device, shape, dtype)
        else:
            _deferred[tape] = (tape, device, shape, dtype)

    timer = threading.Timer(UPGRADE_DELAY, fire)
    timer.daemon = True
    timer.start()


def _start_full(
    tape: Tape, device: torch.device, shape: tuple[Tensor, Tensor], dtype: torch.dtype
) -> None:
    """Build the unsegmented blocked VJP and start its compile (compile thread); vjp_rows runs it once compiled."""
    with torch.cuda.device(device):
        full = blocked_vjp.build(tape, 0)
        # every prologue choice the segmented kernel ran with so far (call sizes): all compile while the process idles
        shapes = [shape] + [
            (torch.empty(n, 3, device="meta"), torch.empty(b, p, device="meta"))
            for n, b, p in _shapes_used.get(tape, ())
        ]
        for hoist in {blocks.hoist_pays(full, *s) for s in shapes}:
            blocks.start_cuda(full, dtype, True, hoist)
    _upgrades[tape] = full


UPGRADE = (
    True  # a segmented VJP is swapped for the unsegmented one once that is compiled
)
UPGRADE_DELAY = 1.0  # s; 0: start at once
_generation = 0  # number of registered tapes
_deferred: dict[
    Tape, tuple
] = {}  # upgrades skipped because a newer tape came; started at the tape's next backward
_shapes_used: dict[
    Tape, set[tuple]
] = {}  # (N, B, P) a tape's segmented VJP ran with: its upgrade compiles their prologue choices
_upgrades: dict[
    Tape, blocks.Kernel
] = {}  # forward tape -> unsegmented VJP whose compile has started


def _emit_seeded(
    tape: Tape, fills: list[str], extra_inputs: tuple[str, ...], emitter=emit_cuda
) -> str:
    """Source of a kernel that fills the local slots from extra inputs, then runs the tape (with CSE).

    Args:
        tape: Tape that reads local slots 0..len(fills)-1.
        fills: C expression per local slot.
        extra_inputs: Names of the extra input buffers the expressions read.
        emitter: emit_cuda.

    Returns:
        Kernel source.
    """
    em = emitter
    tape = cse(tape)
    lines = em.table_declarations(tape) + em.header(
        n_local=len(fills), extra_inputs=extra_inputs
    )
    lines += [f"  loc[{j}] = {expr};" for j, expr in enumerate(fills)]
    lines += em.block(
        tape, {name: em.output_slot(j) for j, (name, _) in enumerate(tape.outputs)}
    )
    return em.kernel_source(lines)


def _seed_fills(n_fields: int, emitter=emit_cuda) -> list[str]:
    """C expressions of the incoming field gradient seed [n_fields, B, N] for this thread (same layout as out)."""
    return [emitter.output_slot(j).replace("out[", "seed[", 1) for j in range(n_fields)]


def _check_inputs(entry: OpEntry, points: Tensor, params: Tensor) -> None:
    """Raise ValueError on shapes or dtypes the kernel cannot take."""
    if points.ndim not in (2, 3) or points.shape[-1] != 3:
        raise ValueError(
            f"points must be [N, 3] or [B, N, 3], got {tuple(points.shape)}"
        )
    if points.ndim == 3 and points.shape[0] != params.shape[0]:
        raise ValueError(
            f"points [B, N, 3] must have one set per design: B = {points.shape[0]}, params B = {params.shape[0]}"
        )
    if params.ndim != 2 or params.shape[1] != entry.tape.n_params:
        raise ValueError(
            f"params must be [B, {entry.tape.n_params}], got {tuple(params.shape)}"
        )
    if params.dtype != points.dtype:
        raise ValueError(f"params dtype {params.dtype} != points dtype {points.dtype}")


@torch.library.custom_op(
    "torchcad_compiler::eval", mutates_args=(), device_types=("cuda",)
)
def eval_fields(points: Tensor, params: Tensor, handle: int) -> Tensor:
    """Fields of a registered tape.

    Args:
        points: [N, 3] CUDA points shared by all designs, or [B, N, 3] per design.
        params: [B, P] param buffer, same dtype as points.
        handle: From register().

    Returns:
        [n_out, B, N] tensor, outputs in tape order.
    """
    entry = _entries[handle]
    _check_inputs(entry, points, params)
    hoist = runtime_cuda.hoist_pays(points, params)
    kernel, split = runtime_cuda.compile_hoisted(entry.tape, points.dtype, hoist=hoist)
    return runtime_cuda.launch_buffer(
        kernel, len(entry.tape.outputs), points, runtime_cuda.main_params(split, params)
    )


@eval_fields.register_fake
def _(points: Tensor, params: Tensor, handle: int) -> Tensor:
    return points.new_empty(
        len(_entries[handle].tape.outputs), params.shape[0], points.shape[-2]
    )


def vjp_kernel(
    handle: int, dtype: torch.dtype, hoist: bool = True
) -> tuple[runtime_cuda.CudaKernel, Split | None]:
    """Compiled VJP kernel (cached). Extra input: seed [n_out, B, N].

    Args:
        handle: From register().
        dtype: Kernel dtype.
        hoist: Split param-only values into a prologue (if the cost model finds any worth moving).

    Returns:
        (kernel, split). With a split, launch with main_params(split, params).
    """
    entry = _entries[handle]
    fills = _seed_fills(len(entry.tape.outputs))
    split = runtime_cuda.split_tape(entry.vjp) if hoist else None
    main = entry.vjp if split is None else split.main
    return runtime_cuda.compile_source(
        ("vjp", main), lambda: _emit_seeded(main, fills, ("seed",)), dtype
    ), split


def _full_double_source(handle: int, emitter) -> str:
    """Source of the full double backward kernel (vjp_vjp_tape in one block, with CSE).

    Extra inputs: seed [n_out, B, N], gpoint (shape of points), gparam [B, P]. No hoist: the gparam fill
    indexes with n_params, which a split would change to P + U.
    """
    tape = double_tape(handle)
    fills = _seed_fills(len(tape.outputs), emitter) + [
        f"gpoint[3 * i + {a}]" for a in range(3)
    ]
    fills += [f"gparam[b * n_params + {k}]" for k in range(tape.n_params)]
    return _emit_seeded(
        vjp_vjp_tape(tape), fills, ("seed", "gpoint", "gparam"), emitter=emitter
    )


def vjp_vjp_kernel(handle: int, dtype: torch.dtype) -> runtime_cuda.CudaKernel:
    """Compiled full double backward kernel on CUDA (cached; _full_double_source)."""
    double = vjp_vjp_tape(double_tape(handle))
    return runtime_cuda.compile_source(
        ("vjp_vjp", double), lambda: _full_double_source(handle, emit_cuda), dtype
    )


def vjp_rows(
    points: Tensor,
    params: Tensor,
    grad_fields: Tensor,
    handle: int,
    blocked: bool | None = None,
) -> Tensor:
    """Gradient rows per (point, design), before the sums (runs the VJP kernel).

    Args:
        points: [N, 3] or [B, N, 3] CUDA points.
        params: [B, P] param buffer.
        grad_fields: [n_out, B, N] incoming gradient of the fields.
        handle: From register().
        blocked: Blocked VJP (blocked_vjp.build) or the full VJP tape. None: blocked unless the tape has taps.

    Returns:
        [3 + P, B, N]: d/d point axis 0..2, then d/d param slot 0..P-1.
    """
    entry = _entries[handle]
    _check_inputs(entry, points, params)
    n_fields = len(entry.tape.outputs)
    if grad_fields.shape != (n_fields, params.shape[0], points.shape[-2]):
        raise ValueError(
            f"grad_fields must be [{n_fields}, B, N], got {tuple(grad_fields.shape)}"
        )
    if blocked is None:
        blocked = not has_taps(entry.tape)
    if blocked:
        started = _prefetched.get(handle)
        if started is not None:
            started.exception()  # wait; on an error the normal path below builds again and raises it
        kernel = blocked_vjp.build(entry.tape)
        if (
            entry.tape in _deferred
        ):  # its upgrade was skipped for a newer tree: start it now
            _schedule_full(*_deferred.pop(entry.tape))
        full = _upgrades.get(
            entry.tape
        )  # same bits, faster to run: use it once compiled
        if full is not None:
            full_hoist = blocks.hoist_pays(full, points, params)
            if blocks.ready_cuda(full, points.dtype, True, full_hoist):
                kernel = full
            else:  # started for another call size (prologue choice): start this one too, no wait
                blocks.start_cuda(full, points.dtype, True, full_hoist)
        hoist = blocks.hoist_pays(kernel, points, params)
        if kernel is not full:
            _shapes_used.setdefault(entry.tape, set()).add(
                (points.shape[-2], params.shape[0], params.shape[1])
            )
        return blocks.launch(kernel, points, params, (grad_fields,), hoist=hoist)
    n_rows = 3 + entry.tape.n_params
    hoist = runtime_cuda.hoist_pays(points, params)
    cuda_kernel, split = vjp_kernel(handle, points.dtype, hoist)
    return runtime_cuda.launch_buffer(
        cuda_kernel,
        n_rows,
        points,
        runtime_cuda.main_params(split, params),
        extra_inputs=(grad_fields,),
    )


@torch.library.custom_op(
    "torchcad_compiler::eval_vjp", mutates_args=(), device_types=("cuda",)
)
def eval_vjp(
    points: Tensor, params: Tensor, grad_fields: Tensor, handle: int
) -> tuple[Tensor, Tensor]:
    """Gradients of sum(grad_fields * fields) w.r.t. points and params.

    Args:
        points: [N, 3] or [B, N, 3] CUDA points.
        params: [B, P] param buffer.
        grad_fields: [n_out, B, N] incoming gradient of the fields.
        handle: From register().

    Returns:
        grad_points (shape of points; [N, 3]: summed over designs), grad_params [B, P] (summed over points).
    """
    rows = vjp_rows(points, params, grad_fields, handle)
    return _point_grad(rows[:3], points), rows[3:].sum(dim=2).T.contiguous()


def _point_grad(rows: Tensor, points: Tensor) -> Tensor:
    """d/d points from the [3, B, N] rows: [B, N, 3] for per-design points, else summed over designs to [N, 3]."""
    if points.dim() == 3:
        return rows.permute(1, 2, 0).contiguous()
    return rows.sum(dim=1).T.contiguous()


@eval_vjp.register_fake
def _(
    points: Tensor, params: Tensor, grad_fields: Tensor, handle: int
) -> tuple[Tensor, Tensor]:
    return points.new_empty(points.shape), params.new_empty(params.shape)


def _setup_vjp_context(ctx, inputs: tuple, output: tuple[Tensor, Tensor]) -> None:
    points, params, grad_fields, handle = inputs
    ctx.save_for_backward(points, params, grad_fields)
    ctx.handle = handle


def _vjp_backward(
    ctx, gg_points: Tensor | None, gg_params: Tensor | None
) -> tuple[Tensor | None, ...]:
    points, params, grad_fields = ctx.saved_tensors
    double_tape(
        ctx.handle
    )  # templates: the fused tape is traced here, at the autograd level, not in the op
    gg_points = torch.zeros_like(points) if gg_points is None else gg_points
    gg_params = torch.zeros_like(params) if gg_params is None else gg_params
    grads = torch.ops.torchcad_compiler.eval_vjp_vjp(
        points, params, grad_fields, gg_points, gg_params, ctx.handle
    )
    return tuple(
        g if needed else None for g, needed in zip(grads, ctx.needs_input_grad)
    ) + (None,)


eval_vjp.register_autograd(_vjp_backward, setup_context=_setup_vjp_context)
without_dynamo_guard(eval_vjp)


def vjp_vjp_rows(
    points: Tensor,
    params: Tensor,
    grad_fields: Tensor,
    gg_points: Tensor,
    gg_params: Tensor,
    handle: int,
    blocked: bool | None = None,
) -> Tensor:
    """Double backward rows per (point, design), before the sums (runs the double backward kernel).

    Args:
        points: [N, 3] or [B, N, 3] CUDA points.
        params: [B, P] param buffer.
        grad_fields: [n_out, B, N] incoming gradient of the fields (seed of eval_vjp).
        gg_points: Incoming gradient of eval_vjp's grad_points (shape of points).
        gg_params: [B, P] incoming gradient of eval_vjp's grad_params.
        handle: From register().
        blocked: Blocked double backward (blocked_vjp.build_double, one block per field) or the full
            double backward tape. None: blocked unless the tape has taps.

    Returns:
        [3 + P + n_out, B, N]: d/d point axis 0..2, d/d param slot 0..P-1, d/d grad_fields 0..n_out-1.
    """
    entry = _entries[handle]
    _check_inputs(entry, points, params)
    n_fields, n_params = len(entry.tape.outputs), params.shape[1]
    if grad_fields.shape != (n_fields, params.shape[0], points.shape[-2]):
        raise ValueError(
            f"grad_fields must be [{n_fields}, B, N], got {tuple(grad_fields.shape)}"
        )
    if gg_points.shape != points.shape or gg_params.shape != params.shape:
        raise ValueError(
            "gg_points / gg_params must have the shapes of points / params"
        )
    gg_points, gg_params = gg_points.to(points.dtype), gg_params.to(params.dtype)
    if blocked is None:
        blocked = not has_taps(entry.tape)
    if blocked:
        kernel = blocked_vjp.build_double(double_tape(handle))
        hoist = blocks.hoist_pays(kernel, points, params)
        return blocks.launch(
            kernel,
            points,
            torch.cat([params, gg_params], dim=1),
            (grad_fields, gg_points),
            hoist=hoist,
        )
    n_rows, extra = 3 + n_params + n_fields, (grad_fields, gg_points, gg_params)
    return runtime_cuda.launch_buffer(
        vjp_vjp_kernel(handle, points.dtype),
        n_rows,
        points,
        params,
        extra_inputs=extra,
    )


@torch.library.custom_op(
    "torchcad_compiler::eval_vjp_vjp",
    mutates_args=(),
    device_types=("cuda",),
)
def eval_vjp_vjp(
    points: Tensor,
    params: Tensor,
    grad_fields: Tensor,
    gg_points: Tensor,
    gg_params: Tensor,
    handle: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Backward of eval_vjp: gradients of sum(gg_points * grad_points) + sum(gg_params * grad_params).

    Args:
        points, params, grad_fields, handle: Inputs of eval_vjp.
        gg_points: Incoming gradient of grad_points (shape of points).
        gg_params: [B, P] incoming gradient of grad_params.

    Returns:
        d points (shape of points; [N, 3]: summed over designs), d params [B, P] (summed over points),
        d grad_fields [n_out, B, N].
    """
    rows = vjp_vjp_rows(points, params, grad_fields, gg_points, gg_params, handle)
    n_params = params.shape[1]
    return (
        _point_grad(rows[:3], points),
        rows[3 : 3 + n_params].sum(dim=2).T.contiguous(),
        rows[3 + n_params :].contiguous(),
    )


@eval_vjp_vjp.register_fake
def _(
    points: Tensor,
    params: Tensor,
    grad_fields: Tensor,
    gg_points: Tensor,
    gg_params: Tensor,
    handle: int,
) -> tuple[Tensor, Tensor, Tensor]:
    return (
        points.new_empty(points.shape),
        params.new_empty(params.shape),
        grad_fields.new_empty(grad_fields.shape),
    )


def _setup_context(ctx, inputs: tuple, output: Tensor) -> None:
    points, params, handle = inputs
    ctx.save_for_backward(points, params)
    ctx.handle = handle


def _backward(ctx, grad_fields: Tensor) -> tuple[Tensor | None, Tensor | None, None]:
    points, params = ctx.saved_tensors
    grad_points, grad_params = torch.ops.torchcad_compiler.eval_vjp(
        points, params, grad_fields, ctx.handle
    )
    return (
        grad_points if ctx.needs_input_grad[0] else None,
        grad_params if ctx.needs_input_grad[1] else None,
        None,
    )


eval_fields.register_autograd(_backward, setup_context=_setup_context)
without_dynamo_guard(eval_fields)
without_dynamo_guard(eval_vjp_vjp)


# ---- vmap rules (autograd.grad with is_grads_batched=True vmaps the backward) ----
# The vmap dim V folds into the designs: V * B designs with per-design points [V * B, N, 3]. Shared points [N, 3]
# are given to every design, and their gradients are summed back over the B designs of each vmap entry.


def _lead(x: Tensor, dim: int | None, size: int) -> Tensor:
    """x with its vmap dim first (expanded to size if it has none)."""
    return x.movedim(dim, 0) if dim is not None else x.expand(size, *x.shape)


def _fold(
    points: Tensor,
    points_dim: int | None,
    params: Tensor,
    params_dim: int | None,
    size: int,
) -> tuple[Tensor, Tensor, int, bool]:
    """Points [V * B, N, 3] and params [V * B, P], B, and whether the points were shared ([N, 3])."""
    params = _lead(params, params_dim, size)
    points = _lead(points, points_dim, size)
    designs = params.shape[1]
    shared = points.dim() == 3
    if shared:
        points = points[:, None].expand(size, designs, *points.shape[1:])
    return (
        points.reshape(size * designs, *points.shape[2:]).contiguous(),
        params.reshape(size * designs, -1).contiguous(),
        designs,
        shared,
    )


def _fold_fields(fields: Tensor, dim: int | None, size: int, designs: int) -> Tensor:
    """[n_out, B, N] per vmap entry -> [n_out, V * B, N]."""
    fields = _lead(fields, dim, size)  # [V, n_out, B', N], B' = 1 or B
    n_out = fields.shape[1]
    fields = fields.expand(size, n_out, designs, fields.shape[-1]).movedim(0, 1)
    return fields.reshape(n_out, size * designs, -1).contiguous()


def _unfold_points(grad: Tensor, size: int, designs: int, shared: bool) -> Tensor:
    """d/d points [V * B, N, 3] -> [V, N, 3] (shared: summed over designs) or [V, B, N, 3]."""
    grad = grad.reshape(size, designs, *grad.shape[1:])
    return grad.sum(1) if shared else grad


@torch.library.register_vmap("torchcad_compiler::eval")
def _eval_vmap(info, in_dims, points, params, handle):
    size = info.batch_size
    points, params, designs, _ = _fold(points, in_dims[0], params, in_dims[1], size)
    out = torch.ops.torchcad_compiler.eval(points, params, handle)  # [n_out, V * B, N]
    return out.reshape(out.shape[0], size, designs, -1).movedim(1, 0), 0


@torch.library.register_vmap("torchcad_compiler::eval_vjp")
def _eval_vjp_vmap(info, in_dims, points, params, grad_fields, handle):
    size = info.batch_size
    points, params, designs, shared = _fold(
        points, in_dims[0], params, in_dims[1], size
    )
    grad_fields = _fold_fields(grad_fields, in_dims[2], size, designs)
    grad_points, grad_params = torch.ops.torchcad_compiler.eval_vjp(
        points, params, grad_fields, handle
    )
    return (
        _unfold_points(grad_points, size, designs, shared),
        grad_params.reshape(size, designs, -1),
    ), (0, 0)


@torch.library.register_vmap("torchcad_compiler::eval_vjp_vjp")
def _eval_vjp_vjp_vmap(
    info, in_dims, points, params, grad_fields, gg_points, gg_params, handle
):
    size = info.batch_size
    points, params, designs, shared = _fold(
        points, in_dims[0], params, in_dims[1], size
    )
    grad_fields = _fold_fields(grad_fields, in_dims[2], size, designs)
    gg_points = _lead(gg_points, in_dims[3], size)
    if shared:  # each design's grad_points adds into the shared one: each gets its incoming gradient
        gg_points = gg_points[:, None].expand(size, designs, *gg_points.shape[1:])
    gg_points = gg_points.reshape(size * designs, *gg_points.shape[2:])
    gg_params = _lead(gg_params, in_dims[4], size).expand(size, designs, -1)
    d_points, d_params, d_fields = torch.ops.torchcad_compiler.eval_vjp_vjp(
        points,
        params,
        grad_fields,
        gg_points.contiguous(),
        gg_params.reshape(size * designs, -1).contiguous(),
        handle,
    )
    n_out = d_fields.shape[0]
    return (
        _unfold_points(d_points, size, designs, shared),
        d_params.reshape(size, designs, -1),
        d_fields.reshape(n_out, size, designs, -1).movedim(1, 0),
    ), (0, 0, 0)
