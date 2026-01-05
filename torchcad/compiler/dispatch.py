"""CADProgram evaluation: compiled by default on CUDA, eager TorchCAD on the CPU, on MPS and as fallback.

CADProgram.__call__ and CADProgram.taps call evaluate / evaluate_taps here. Meshing, volume meshing
and point clouds (CADProgram.mesh, volume_mesh, point_cloud) evaluate each body through body_shape.
The backend:
- "compiled" (default on CUDA; CUDA only): one compile per program tree; params are kernel inputs, so a new
  param value (with_params, with_bindings, tensors that require grad) never recompiles. A new tree
  (a changed non-numeric param such as an axis name, a changed nested list, other imported
  sub-programs) compiles once more.
- "eager" (default on the CPU and on MPS): the TorchCAD shape tree, as before. Also used when the program cannot be
  compiled (backend="compiled" on a non-CUDA device included): then the whole program runs eager and one warning names the reason (once per reason and process).

Select per call (backend="eager") or for the process with the environment variable
TORCHCAD_BACKEND=eager|compiled.

Compiled field on CUDA: per-primitive templates (torchcad.compiler.templates) by default, so a new tree
evaluates after a short glue compile; CADProgram.compile() builds the fused kernel of the tree (one kernel,
faster to run) and swaps it in (compile_fused). A new tree starts with templates again.
"""

import copy
import dataclasses
import os
import threading
import warnings
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass, replace
from typing import TypeVar

import torch
from torch import Tensor

from torchcad.compiler.field import CompiledField
from torchcad.compiler.indexed import IndexedField, design_major_slots, indexed_program
from torchcad.compiler.ir import keep_outputs
from torchcad.compiler.program import (
    CompiledProgram,
    as_row,
    compile_program,
    is_numeric,
    node_program,
)
from torchcad.compiler.taps import TAPS, NodeTable, eager_taps
from torchcad.compiler.toolchain import problem
from torchcad.core import Shape
from torchcad.program import CADProgram

BACKENDS = ("compiled", "eager")
BACKEND_ENV = "TORCHCAD_BACKEND"
_warned: set[str] = set()
T = TypeVar("T")


def default_backend(device: torch.device | str | None = None) -> str:
    """Backend from TORCHCAD_BACKEND, else "compiled" on CUDA and "eager" on other devices.

    The compiled backend is CUDA only: backend="compiled" or TORCHCAD_BACKEND=compiled on the CPU or MPS
    runs eager with one warning (warn_fallback).

    Args:
        device: Device of the evaluation (None: unknown, "compiled").

    Returns:
        "compiled" or "eager".
    """
    backend = os.environ.get(BACKEND_ENV)
    if backend is None:
        return (
            "eager"
            if device is not None and torch.device(device).type != "cuda"
            else "compiled"
        )
    if backend not in BACKENDS:
        raise ValueError(f"{BACKEND_ENV}={backend!r}: use one of {BACKENDS}")
    return backend


def _resolve_backend(
    backend: str | None, device: torch.device | str | None = None
) -> str:
    """The given backend, or the default for the device; raises on an unknown name."""
    if backend is None:
        return default_backend(device)
    if backend not in BACKENDS:
        raise ValueError(f"backend={backend!r}: use one of {BACKENDS}")
    return backend


def warn_fallback(reason: str) -> None:
    """Warn once per reason that a program runs eager.

    Args:
        reason: Why it cannot be compiled.
    """
    if reason not in _warned:
        _warned.add(reason)
        warnings.warn(
            f"torchcad.compiler: {reason}; evaluating with eager TorchCAD", stacklevel=5
        )


def raise_if_strict(prog: CADProgram, reason: str) -> None:
    """Raise instead of the eager fallback for a program compiled with prog.compile(strict=True).

    Args:
        prog: Program.
        reason: Why it cannot be compiled.
    """
    if prog._strict:
        raise RuntimeError(
            f"torchcad.compiler: {reason}. The program was compiled with strict=True, so it does not "
            "fall back to eager TorchCAD. Fix the reason above, or call prog.compile() without strict."
        )


@dataclass
class Entry:
    """Compile result of one program tree on one device and dtype.

    Attributes:
        prog: Program the tree was traced from (batch size 1).
        field: The compiled program, or None if it failed. Templates or fused (see fused); compile_fused
            replaces it (calls read it each time).
        reason: Why it failed, or None.
        trace_values: Numeric params that were Python values at trace time (unchanged values need no tensor).
        tap_fields: Compiled tap programs per requested tap tuple.
        body_fields: Compiled single-body programs per body name (meshing evaluates one body at a time).
        sub_programs: The imported sub-programs of the key (kept alive: the key holds their ids).
        key: Cache key in prog._compiled.
    """

    prog: CADProgram
    field: CompiledField | None
    reason: str | None
    trace_values: dict[str, object]
    tap_fields: dict[tuple[str, ...], CompiledField] = dataclasses.field(
        default_factory=dict
    )
    body_fields: dict[str, CompiledField] = dataclasses.field(default_factory=dict)
    sub_programs: tuple[CADProgram, ...] = ()
    key: Hashable = None
    fused: bool = True


def _freeze(value: object) -> Hashable:
    """Hashable form of a baked param value (part of the tree key)."""
    if isinstance(value, Tensor):
        return (
            "tensor",
            str(value.dtype),
            tuple(value.shape),
            tuple(value.detach().flatten().tolist()),
        )
    if isinstance(value, (list, tuple)):
        return tuple(_freeze(v) for v in value)
    if isinstance(value, dict):
        return tuple(sorted((str(k), _freeze(v)) for k, v in value.items()))
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value


def _width(value: object) -> int:
    """K of a numeric param value."""
    if isinstance(value, Tensor):
        return value.shape[1]
    return len(value) if isinstance(value, list) else 1


def tree_key(prog: CADProgram) -> Hashable:
    """What makes two programs need different kernels: the baked params and the imported sub-programs.

    Numeric params (is_numeric) enter with their name and width only: they are kernel inputs.

    Args:
        prog: Program.

    Returns:
        Hashable key.
    """
    params = tuple(
        (name, "input", _width(value))
        if is_numeric(value)
        else (name, "baked", _freeze(value))
        for name, value in sorted(prog.params.items())
    )
    subs = tuple((ns, id(sub)) for ns, sub in sorted(prog._sub_programs.items()))
    return params, subs


def _trace_program(prog: CADProgram, imported: bool = False) -> CADProgram:
    """The program with batch size 1 (the trace sees one design; params are inputs).

    The params of an imported sub-program are baked into the kernel, not inputs. It goes to batch 1 only
    when every design has the same values; else it stays as it is and the trace falls back to eager.
    """
    if prog.batch_size == 1:
        return prog
    per_design = [
        value
        for value in prog.params.values()
        if isinstance(value, Tensor) and value.dim() >= 1 and value.shape[0] > 1
    ]
    if imported and per_design:
        return prog
    config = copy.copy(prog.config)
    config["bounds"] = {**config["bounds"], "batch_size": 1}
    params = {
        name: value[:1] if is_numeric(value) and isinstance(value, Tensor) else value
        for name, value in prog.params.items()
    }
    traced = CADProgram(config, params, yaml_path=prog._yaml_path, device=prog._device)
    traced._sub_programs = {
        ns: _trace_program(sub, imported=True) for ns, sub in prog._sub_programs.items()
    }
    return traced


def canonical_device(device: str | torch.device) -> torch.device:
    """The device with an explicit index: "cuda" is the current CUDA device (cuda:N), other devices are unchanged.

    Args:
        device: Device or device string.

    Returns:
        torch.device whose str() is the same for every spelling of one device.
    """
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


def _entry(prog: CADProgram, device: torch.device, dtype: torch.dtype) -> Entry:
    """Compile result for this program's tree (cached in prog._compiled, shared by with_params)."""
    device = canonical_device(device)
    key = (tree_key(prog), str(device), dtype)
    entry = prog._compiled.get(key)
    if entry is None:
        traced = _trace_program(prog)
        trace_values = {
            n: v
            for n, v in prog.params.items()
            if is_numeric(v) and not isinstance(v, Tensor)
        }
        field_ = _template_field(traced, device, dtype)
        try:
            if field_ is None:
                field_ = CompiledField(compile_program(traced, str(device), dtype))
            entry = Entry(
                traced,
                field_,
                None,
                trace_values,
                fused=not isinstance(field_, _TemplateField),
            )
        except (
            Exception
        ) as e:  # any trace or lowering failure: the whole program runs eager
            entry = Entry(
                traced,
                None,
                f"cannot compile this program ({type(e).__name__}: {e})",
                trace_values,
            )
        entry.sub_programs = tuple(prog._sub_programs.values())
        entry.key = key
        prog._compiled[key] = entry
    return entry


class _TemplateField(CompiledField):
    """A CompiledField through templates (marks the entry as not fused yet)."""


def _template_field(
    prog: CADProgram, device: torch.device, dtype: torch.dtype
) -> CompiledField | None:
    """Templates field of a tree on CUDA, or None (other devices, no nvJitLink, or templates cannot)."""
    from torchcad.compiler.backends.cuda import link

    if (
        device.type != "cuda" or link.link_problem() is not None
    ):  # templates are linked with nvJitLink
        return None
    from torchcad.compiler import templates  # CUDA only; imports the template ops

    try:
        return _TemplateField(templates.compile_program(prog, str(device), dtype))
    except Exception:  # anything templates cannot do (imports, a lowering failure): the fused path decides
        return None


def compile_fused(
    prog: CADProgram,
    device: str | torch.device | None = None,
    dtype: torch.dtype = torch.float32,
    background: bool = False,
) -> threading.Thread | None:
    """CADProgram.compile: build the fused kernel of the program's tree and use it from then on.

    Builds the tape and compiles its forward kernels and its first-order backward kernel, then swaps the
    entry's field (calls in flight finish with the old one). With background=True this runs in a thread
    and the calls use templates until it is done. A tree that is fused already (or failed) is left alone;
    a failed tree raises if the program is strict (raise_if_strict).

    Args:
        prog: Program.
        device: Device of the kernels; None: the program's device (CUDA if it has none).
        dtype: Point dtype of the calls to serve.
        background: Return at once (the thread), else block until the fused kernel is in place.

    Returns:
        The thread with background=True (join() to wait), else None.
    """
    device = canonical_device(
        device if device is not None else (prog._device or "cuda")
    )
    entry = _entry(prog, device, dtype)
    if entry.field is None and entry.reason is not None:
        raise_if_strict(prog, entry.reason)
    if entry.fused or entry.field is None:
        return None

    def build() -> None:
        with torch.cuda.device(device):
            field_ = CompiledField(compile_program(entry.prog, str(device), dtype))
            _compile_kernels(field_, dtype)
        entry.field, entry.fused = (
            field_,
            True,
        )  # the swap: the next call reads the fused field
        entry.body_fields.clear()

    if not background:
        build()
        return None
    thread = threading.Thread(target=build, name="torchcad-compile", daemon=True)
    thread.start()
    return thread


def _compile_kernels(field_: CompiledField, dtype: torch.dtype) -> None:
    """Compile the CUDA kernels a call of the field uses: forward with and without the prologue, first-order backward."""
    from torchcad.compiler import torch_ops
    from torchcad.compiler.backends.cuda import runtime as runtime_cuda
    from torchcad.compiler.kernels import blocked_vjp, blocks

    tape = field_.compiled.lowered.tape
    for hoist in (True, False):
        runtime_cuda.compile_hoisted(tape, dtype, hoist=hoist)
    if not torch_ops.has_taps(tape):
        blocks.compile_parts(blocked_vjp.build(tape), "cuda", dtype, True, True)


def _points(prog: CADProgram, points: Tensor) -> tuple[Tensor, str | None]:
    """Points as [N, 3] (shared) or [B, N, 3] (per design) on the program's device, or the points as given and a
    reason why they cannot run compiled."""
    if points.dim() == 3 and points.shape[0] == 1:
        points = points[0]
    shapes = "compiled kernels take [N, 3] points shared by all designs or [B, N, 3] points per design"
    if points.dim() not in (2, 3) or points.shape[-1] != 3:
        return points, f"points of shape {tuple(points.shape)} ({shapes})"
    if points.dim() == 3 and prog.batch_size not in (
        1,
        points.shape[0],
    ):  # one reason for every B: warn once
        return points, "points [B, N, 3] whose B is not the program's batch size"
    if prog._device is not None and points.device != prog._device:
        points = points.to(prog._device)
    return points, None


def _param_values(
    prog: CADProgram, entry: Entry, device: torch.device, dtype: torch.dtype
) -> dict[str, Tensor]:
    """Param name -> [B, K] or [1, K] tensor for the kernel: tensors, and Python values that differ from the trace."""
    assert entry.field is not None, entry.reason
    values = {}
    for name in entry.field.param_names:
        value = prog.params[name]
        if isinstance(value, Tensor) or value != entry.trace_values.get(name):
            values[name] = as_row(value, device, dtype)
    return values


def _n_designs(prog: CADProgram, points: Tensor) -> int:
    """B of a compiled call: the program's batch size, or the number of point sets of [B, N, 3] points."""
    return points.shape[0] if points.dim() == 3 else prog.batch_size


def _compiled_inputs(
    prog: CADProgram, points: Tensor
) -> tuple[Entry | None, Tensor, str | None]:
    """Entry and [N, 3] or [B, N, 3] points for a compiled call, or the reason to run eager."""
    flat, reason = _points(prog, points)
    if reason is not None:
        return None, points, reason
    reason = problem(flat.device, flat.dtype)
    if reason is not None:
        return None, points, reason
    entry = _entry(prog, flat.device, flat.dtype)
    return entry, flat, entry.reason


def _eager_fallback(prog: CADProgram, entry: Entry | None, run: Callable[[], T]) -> T:
    """Run eager after a failed compile. If eager fails too (e.g. invalid param values made the trace
    fail), forget the failed compile, so the next call with valid values compiles again.

    Args:
        prog: Program.
        entry: The failed entry, or None if the call never reached the compiler.
        run: The eager evaluation.

    Returns:
        run().
    """
    try:
        return run()
    except Exception:
        if entry is not None and entry.field is None:
            prog._compiled.pop(entry.key, None)
        raise


def _run(
    prog: CADProgram,
    points: Tensor,
    backend: str | None,
    eager: Callable[[], T],
    compiled: Callable[[Entry, Tensor], T],
) -> T:
    """Run compiled(entry, points), or eager() for the eager backend and after a failed compile.

    The compiled call gets [N, 3] points, or [B, N, 3] points whose B is 1 or the program's batch size.

    Args:
        prog: Program.
        points: Points as the caller gave them.
        backend: "compiled", "eager", or None (TORCHCAD_BACKEND; default: compiled on CUDA, else eager).
        eager: The eager evaluation.
        compiled: The compiled evaluation.

    Returns:
        The result of compiled or eager.
    """
    if _resolve_backend(backend, getattr(points, "device", None)) == "eager":
        return eager()
    entry, flat, reason = _compiled_inputs(prog, points)
    if reason is not None:
        raise_if_strict(prog, reason)
        warn_fallback(reason)
        return _eager_fallback(prog, entry, eager)
    assert entry is not None
    return compiled(entry, flat)


def evaluate(
    prog: CADProgram, points: Tensor, backend: str | None = None
) -> Tensor | dict[str, Tensor]:
    """CADProgram.__call__: the field of every body at the points.

    Args:
        prog: Program.
        points: [N, 3] points, or [B, N, 3]: one set per design (B: 1 or the program's batch size).
        backend: "compiled", "eager", or None (TORCHCAD_BACKEND; default: compiled on CUDA, else eager).

    Returns:
        Single body: [B, N]. Multi-body: body name -> [B, N].
    """

    def compiled(entry: Entry, flat: Tensor) -> Tensor | dict[str, Tensor]:
        assert entry.field is not None, entry.reason
        out = entry.field(
            flat,
            n_designs=_n_designs(prog, flat),
            **_param_values(prog, entry, flat.device, flat.dtype),
        )
        return out if prog.is_multi_body else out["None"]

    return _run(prog, points, backend, lambda: prog._eager_call(points), compiled)


def evaluate_taps(
    prog: CADProgram, points: Tensor, names: list[str], backend: str | None = None
) -> dict[str, Tensor]:
    """CADProgram.taps: the value of named nodes (taps) at the points.

    Args:
        prog: Program.
        points: [N, 3] points, or [B, N, 3] (see evaluate).
        names: Node paths ("part/body/lobes") or names used by exactly one call.
        backend: As in evaluate.

    Returns:
        Requested name -> [B, N], in request order.
    """

    def eager() -> dict[str, Tensor]:
        _, rec = eager_taps(prog, points, {})
        table = NodeTable(rec.nodes)
        return {name: rec.values[table.resolve(name)] for name in names}

    return _run(
        prog,
        points,
        backend,
        eager,
        lambda entry, flat: _compiled_taps(prog, entry, flat, names),
    )


def _compiled_taps(
    prog: CADProgram, entry: Entry, points: Tensor, names: list[str]
) -> dict[str, Tensor]:
    """evaluate_taps on the compiled backend (one trace per tree, one kernel per tap set)."""
    key = tuple(names)
    if key not in entry.tap_fields:
        nodes = node_program(
            entry.prog, str(points.device), points.dtype
        )  # one trace per tree
        compiled: CompiledProgram = nodes.with_taps(list(names))
        entry.tap_fields[key] = CompiledField(compiled)
    field_ = entry.tap_fields[key]
    out = field_(
        points,
        n_designs=_n_designs(prog, points),
        **_param_values(prog, entry, points.device, points.dtype),
    )
    return dict(zip(names, out[TAPS].unbind(0)))


def _body_field(entry: Entry, name: str) -> CompiledField:
    """Compiled field of one body: the program tape cut down to that body's output (cached in the entry)."""
    assert entry.field is not None, entry.reason
    if entry.field.output_names == [name]:  # single body: the program itself
        return entry.field
    if name not in entry.body_fields:
        compiled = entry.field.compiled
        lowered = replace(
            compiled.lowered, tape=keep_outputs(compiled.lowered.tape, [name])
        )
        entry.body_fields[name] = CompiledField(replace(compiled, lowered=lowered))
    return entry.body_fields[name]


def evaluate_body(
    prog: CADProgram, name: str | None, points: Tensor, backend: str | None = None
) -> Tensor:
    """The field of one body at the points (one kernel for that body only).

    Args:
        prog: Program.
        name: Body name; None for a single-body program.
        points: [N, 3] points, or [B, N, 3] (see evaluate).
        backend: As in evaluate.

    Returns:
        [B, N] field. B is the body shape's batch size (1 if unbatched), as in eager; B of the points for [B, N, 3].
    """

    def compiled(entry: Entry, flat: Tensor) -> Tensor:
        body = _body_field(entry, str(name))
        values = _param_values(prog, entry, flat.device, flat.dtype)
        out = body(flat, n_designs=_n_designs(prog, flat), **values)[str(name)]
        if flat.dim() == 3:
            return out
        return out[
            : _body_batch_size(prog, name)
        ]  # an unbatched body has equal rows; eager gives one

    return _run(prog, points, backend, lambda: prog.get_shape(name)(points), compiled)


def _body_batch_size(prog: CADProgram, name: str | None) -> int:
    """shape.batch_size or 1 of a body; the program's batch size when every param has it (no eager build).

    Without imports, every tensor a build makes has the program's batch size, so a body has it too
    when every tensor param does. Otherwise (imports, a [1, K] param in a batched program) the
    body's eager shape tells.
    """
    no_imports = "import" not in prog.config and not prog._sub_programs
    if no_imports and all(
        _has_batch(value, prog.batch_size) for value in prog.params.values()
    ):
        return prog.batch_size
    return prog.get_shape(name).batch_size or 1


def _has_batch(value: object, batch_size: int) -> bool:
    """A param value that builds with batch_size rows: a Python value, or a [batch_size, K] tensor."""
    if isinstance(value, Tensor):
        return value.dim() == 2 and value.shape[0] == batch_size
    if isinstance(value, list):
        return not any(isinstance(item, Tensor) for item in value)
    return True


def indexed_field(
    prog: CADProgram, names: Sequence[str | None], dtype: torch.dtype = torch.float32
) -> IndexedField | None:
    """The bodies of a program as one indexed field (each point for its own (body, design) slot).

    Slots are design-major; a body without batch has one design. The param checks start without a sync.

    Args:
        prog: Program.
        names: Bodies (None for a single-body program), in slot-body order.
        dtype: Point and param dtype.

    Returns:
        IndexedField, or None if the program cannot be compiled (a warning names the reason).
    """
    device = canonical_device(prog._device or "cpu")
    reason = problem(device, dtype)
    entry = None if reason else _entry(prog, device, dtype)
    if entry is not None:
        reason = entry.reason
    if reason is not None:
        raise_if_strict(prog, reason)
        warn_fallback(reason)
        return None
    assert entry is not None and entry.field is not None
    buffer = entry.field.param_buffer(
        _param_values(prog, entry, device, dtype), n_designs=prog.batch_size
    )
    entry.field.check_async(buffer.detach())
    program = indexed_program(
        entry.field.compiled.lowered.tape, [str(name) for name in names]
    )
    body, design = design_major_slots(
        [_body_batch_size(prog, name) for name in names], device
    )
    return IndexedField(program, buffer, body, design)


def body_shape(prog: CADProgram, name: str | None, backend: str | None = None) -> Shape:
    """One body as a Shape whose field runs through evaluate_body (for the meshers and the point cloud).

    Args:
        prog: Program.
        name: Body name; None for a single-body program.
        backend: As in evaluate. "eager" returns the eager shape itself.

    Returns:
        Shape with the body's batch size, plane and device.
    """
    shape = prog.get_shape(name)
    if (
        _resolve_backend(
            backend,
            shape.device if shape.device is not None else (prog._device or "cpu"),
        )
        == "eager"
    ):
        return shape
    return Shape(
        lambda points: evaluate_body(prog, name, points, backend),
        batch_size=shape.batch_size,
        plane=shape.plane,
        device=shape.device,
    )
