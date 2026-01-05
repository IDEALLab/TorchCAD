"""Compiled program as a differentiable function: points, params -> body fields (and taps).

compile(prog, device, dtype) returns a CompiledField, or an EagerField (eager TorchCAD, same call
contract) when the program cannot be compiled. Both are called as fn(points, **params) and return
{body name: [B, N]} (with taps also "taps": [n_taps, B, N]).
"""

import warnings

import torch
from torch import Tensor

from torchcad.compiler import torch_ops
from torchcad.compiler.ir import Tape, keep_outputs
from torchcad.compiler.program import CompiledProgram, body_outputs, compile_program
from torchcad.compiler.taps import TAP_PREFIX, TAPS, NodeTable, eager_taps
from torchcad.compiler.toolchain import problem
from torchcad.program import CADProgram


class CompiledField:
    """Compiled program as a differentiable function: points, params -> body fields (and taps).

    Params never recompile: they are kernel inputs. The param checks of the program (torchcad::check)
    run on the device with each call. They do not sync: a failure raises at the next call (or at
    check_now()), with the eager error. The kernels are CUDA only (CPU and MPS run eager).
    """

    def __init__(self, compiled: CompiledProgram, check: bool = True) -> None:
        """
        Args:
            compiled: From program.compile_program.
            check: Run the param checks with each call.
        """
        self.compiled = compiled
        self.check = check
        # Last check not yet read: (params buffer, ok flags, event). all(ok) lands in self._all_ok.
        self._pending: tuple[Tensor, Tensor, torch.cuda.Event | None] | None = None
        self._device = torch.device(compiled.lowered_device).type
        # Reused: pinned allocation is slow.
        self._all_ok = torch.empty(
            (), dtype=torch.bool, pin_memory=self._device == "cuda"
        )
        self.handle = torch_ops.register(compiled.lowered.tape)
        if torch_ops.has_calls(
            compiled.lowered.tape
        ):  # templates: the double backward runs on the fused tape
            torch_ops.set_fused_source(self.handle, lambda: _fused_tape(compiled))
        names = [name for name, _ in compiled.lowered.tape.outputs]
        self.output_names = [
            name for name in names if not name.startswith(TAP_PREFIX)
        ]  # bodies come first
        self.tap_paths = [
            name[len(TAP_PREFIX) :] for name in names if name.startswith(TAP_PREFIX)
        ]
        self.table: NodeTable | None = compiled.nodes
        self.param_names = list(compiled.lowered.param_slots)
        self.defaults = compiled.param_buffer()  # [1, P], built once

    def param_buffer(
        self, values: dict[str, Tensor], n_designs: int | None = None
    ) -> Tensor:
        """[B, P] buffer like CompiledProgram.param_buffer, with few torch ops per call.

        Runs of params not given are one slice of the cached default buffer, so the cost
        grows with the number of given params, not with P (lidar: 117 slots).

        Args:
            values: Param name -> [B, K] or [1, K] tensor ([1, K] is expanded to B).
            n_designs: B. None: the largest first dim of the given values (1 if none).

        Returns:
            [B, P] tensor in slot order.
        """
        if n_designs is None:
            n_designs = max((v.shape[0] for v in values.values()), default=1)
        if not values:
            return self.defaults.expand(n_designs, -1)
        columns, start = [], 0
        for name, slots in self.compiled.lowered.param_slots.items():
            if name in values:
                if slots[0] > start:
                    columns.append(
                        self.defaults[:, start : slots[0]].expand(n_designs, -1)
                    )
                columns.append(values[name].expand(n_designs, -1))
                start = slots[-1] + 1
        if start < self.defaults.shape[1]:
            columns.append(self.defaults[:, start:].expand(n_designs, -1))
        return torch.cat(columns, dim=1)

    def __call__(
        self, points: Tensor, n_designs: int | None = None, **params: Tensor
    ) -> dict[str, Tensor]:
        """Evaluate every body.

        Args:
            points: [N, 3] points shared by all designs, or [B, N, 3]: one set per design.
            n_designs: Batch size B; None: from [B, N, 3] points, else from the given params (see param_buffer).
            **params: Param name -> [B, K] tensor; missing params take their defaults.
                Tensors with requires_grad get gradients.

        Returns:
            Body name -> [B, N] field; with taps also "taps" -> [n_taps, B, N] (rows in tap_paths order).
        """
        unknown = set(params) - set(self.compiled.lowered.param_slots)
        if unknown:
            raise KeyError(f"unknown or non-numeric params: {sorted(unknown)}")
        if points.dim() == 3 and points.shape[0] == 1:
            points = points[0]  # one set for all designs: the shared kernel path
        if n_designs is None and points.dim() == 3:
            n_designs = points.shape[0]
        buffer = self.param_buffer(params, n_designs)
        self.check_async(buffer.detach())
        if torch.is_grad_enabled() and (points.requires_grad or buffer.requires_grad):
            torch_ops.prefetch_backward(
                self.handle, points, buffer
            )  # the backward compiles while the forward does
        fields = torch.ops.torchcad_compiler.eval(points, buffer, self.handle)
        out = dict(zip(self.output_names, fields.unbind(0)))
        if self.tap_paths:
            out[TAPS] = fields[len(self.output_names) :]
        return out

    def check_async(self, buffer: Tensor) -> None:
        """Start the param checks of this buffer (raise the previous check's error, if any). No sync on CUDA.

        Args:
            buffer: [B, P] param buffer, detached.
        """
        if not self.check:
            return
        self._read_pending()
        self._start_check(buffer)
        if self._device != "cuda":  # no event: the check already ran
            self._read_pending()

    def check_now(self) -> None:
        """Wait for the last param check and raise its error, if any."""
        self._read_pending()

    def _start_check(self, buffer: Tensor) -> None:
        """Run the checks on the device and copy all(ok) to pinned host memory, without a sync."""
        ok = self.compiled.check_flags(buffer)
        self._all_ok.copy_(ok.all(), non_blocking=True)
        event = torch.cuda.Event() if self._device == "cuda" else None
        if event is not None:  # elsewhere (interpreter): the check already ran
            event.record()
        self._pending = (buffer, ok, event)

    def _read_pending(self) -> None:
        """Raise the eager error if the pending check failed.

        Waits only for the check itself: its event was recorded before the kernels that
        followed it, so this is almost always already done.
        """
        if self._pending is None:
            return
        buffer, ok, event = self._pending
        if event is not None:
            event.synchronize()
        self._pending = None
        if not bool(self._all_ok):
            self.compiled.raise_failed_check(buffer, ok)


def _fused_tape(compiled: CompiledProgram) -> Tape:
    """Fused tape of a templates program (program.compile_program of its tree), cut to its outputs.

    Args:
        compiled: Templates CompiledProgram (its tape has call instructions).

    Returns:
        Tape with the same outputs and param slots, without template calls.
    """
    fused = compile_program(
        compiled.prog, compiled.lowered_device, compiled.lowered_dtype
    )
    if fused.lowered.param_slots != compiled.lowered.param_slots:
        raise RuntimeError(
            "the fused program has other param slots than the templates program"
        )
    tape, names = (
        fused.lowered.tape,
        [name for name, _ in compiled.lowered.tape.outputs],
    )
    return (
        tape
        if [name for name, _ in tape.outputs] == names
        else keep_outputs(tape, names)
    )


class EagerField:
    """Fallback with the same call contract as CompiledField: eager TorchCAD."""

    def __init__(self, prog: CADProgram, taps: list[str] | None = None) -> None:
        """
        Args:
            prog: Program.
            taps: Named nodes to output (paths or unique names), or None.
        """
        self.prog = prog
        self.taps = taps

    def __call__(
        self, points: Tensor, n_designs: int | None = None, **params: Tensor
    ) -> dict[str, Tensor]:
        """Body name -> [B, N] field from eager TorchCAD, plus "taps" if requested (see CompiledField.__call__)."""
        if not self.taps:
            return body_outputs(self.prog, points, params)
        bodies, rec = eager_taps(self.prog, points, params)
        table = NodeTable(rec.nodes)
        return bodies | {
            TAPS: torch.stack([rec.values[table.resolve(t)] for t in self.taps])
        }


def compile(
    prog: CADProgram,
    device: str = "cuda",
    dtype: torch.dtype = torch.float32,
    check: bool = True,
    taps: list[str] | None = None,
) -> CompiledField | EagerField:
    """Compile a program to a differentiable function, or fall back to eager TorchCAD (with a warning).

    Args:
        prog: Program, loaded on device.
        device: Device of the program and the points. Only CUDA has a kernel; other devices run eager (warning).
        dtype: Point and param dtype.
        check: Run the param checks before each call.
        taps: Named nodes to output (paths or unique names, torchcad.compiler.taps), or None.

    Returns:
        callable(points [N, 3] or [B, N, 3], **params [B, K]) -> {body name: [B, N]} (with taps: also "taps": [n_taps, B, N]).
    """
    reason = problem(torch.device(device), dtype)
    if reason is not None:
        warnings.warn(
            f"torchcad.compiler: {reason}; using eager TorchCAD", stacklevel=2
        )
        return EagerField(prog, taps)
    try:
        compiled = compile_program(prog, device, dtype, taps)
    except NotImplementedError as e:
        warnings.warn(
            f"torchcad.compiler: cannot lower this program ({e}); using eager TorchCAD",
            stacklevel=2,
        )
        return EagerField(prog, taps)
    return CompiledField(compiled, check)
