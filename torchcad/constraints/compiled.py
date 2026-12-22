"""Face fields through compiled kernels (CUDA). Private to torchcad.constraints, used by face.Face.

A face evaluates its root's subtree at local points (face.py). Here that subtree is its own program: the YAML with
`output: <root name>`, traced once per tree (taps.node_program). Its tap paths are then the face's local paths, and
the kernel computes exactly the eager root(local). Each tap set the faces ask for is one kernel with only those
taps, as plain outputs (one block per output in the backward and double backward, see torch_ops).

The node table (which nodes are min, blend radii, per design with the graph to the params) is not here: the kernel
has trace-time values only, so face.py takes it from one eager walk.

Off CUDA, with TORCHCAD_BACKEND=eager, or for a root that does not compile, the face code walks the tree eager.
"""

import copy
import warnings

import torch
from torch import Tensor

from torchcad.compiler import taps
from torchcad.compiler.dispatch import (
    canonical_device,
    default_backend,
    raise_if_strict,
    tree_key,
    warn_fallback,
)
from torchcad.compiler.field import CompiledField
from torchcad.compiler.frontend.lower import Lowered
from torchcad.compiler.ir import Tape, keep_outputs
from torchcad.compiler.program import CompiledProgram, as_row, is_numeric
from torchcad.compiler.toolchain import problem
from torchcad.loader import OrphanShapeWarning
from torchcad.program import CADProgram


class Root:
    """The compiled node program of one root's subtree, and one taps-only kernel per tap set."""

    def __init__(self, prog: CADProgram, name: str, device: torch.device, dtype):
        config = copy.copy(prog.config)
        config["output"] = name
        config["bounds"] = {**config["bounds"], "batch_size": 1}
        params = {
            n: v[:1].detach() if is_numeric(v) and isinstance(v, Tensor) else v
            for n, v in prog.params.items()
        }
        with warnings.catch_warnings():
            # this internal program has one body as output: the other bodies are not orphans of the user's program
            warnings.simplefilter("ignore", OrphanShapeWarning)
            sub = CADProgram(
                config, params, yaml_path=prog._yaml_path, device=prog._device
            )
            sub._sub_programs = dict(prog._sub_programs)
            self.nodes = taps.node_program(sub, str(device), dtype)
        # numeric params that were Python values at trace time: the kernel has them as defaults
        self.trace_values = {
            n: v
            for n, v in prog.params.items()
            if is_numeric(v) and not isinstance(v, Tensor)
        }
        self.fields: dict[tuple[str, ...], CompiledField] = {}

    def field(self, paths: tuple[str, ...]) -> CompiledField:
        """The kernel of these taps: outputs named by path, in this order."""
        if paths not in self.fields:
            full = self.nodes.full
            tape = keep_outputs(full.lowered.tape, [taps.TAP_PREFIX + p for p in paths])
            # plain names, not "tap:": the blocked backward and double backward (torch_ops)
            tape = Tape(
                tape.instrs,
                tuple(zip(paths, (k for _, k in tape.outputs))),
                tape.n_params,
            )
            lowered = Lowered(tape, full.lowered.check_tape, full.lowered.param_slots)
            self.fields[paths] = CompiledField(
                CompiledProgram(
                    full.prog,
                    lowered,
                    full.defaults,
                    full.lowered_device,
                    full.lowered_dtype,
                    nodes=self.nodes.table,
                )
            )
        return self.fields[paths]

    def buffer(
        self, prog: CADProgram, field: CompiledField, designs: int, device, dtype
    ) -> Tensor:
        """The [B, P] param buffer of prog's values. Every tap set of the root has the same param slots."""
        rows = {}
        for name in field.param_names:
            value = prog.params[name]
            if isinstance(value, Tensor) or value != self.trace_values.get(name):
                row = as_row(value, device, dtype)
                rows[name] = row[:designs] if row.shape[0] > designs else row
        buffer = field.param_buffer(rows, designs)
        field.check_async(buffer.detach())
        return buffer


def wanted(local: Tensor) -> bool:
    """Whether face fields at these points run compiled: the compiled backend, and a device and dtype it has.

    Like CADProgram calls: TORCHCAD_BACKEND=compiled off CUDA warns once and runs eager.
    """
    if default_backend(local.device) != "compiled":
        return False
    reason = problem(local.device, local.dtype)
    if reason is not None:
        warn_fallback(reason)
        return False
    return True


def root(face, device: torch.device, dtype) -> Root | None:
    """The face's compiled Root, cached in prog._compiled (shared by with_params). None: it does not compile (one
    warning, or an error for a strict program)."""
    prog, name = face.prog, face.root.name
    key = ("face root", tree_key(prog), name, str(canonical_device(device)), dtype)
    if key not in prog._compiled:
        try:
            prog._compiled[key] = Root(prog, name, device, dtype)
        except (
            Exception
        ) as e:  # any trace or lowering failure: this root's faces run eager
            prog._compiled[key] = (
                f"cannot compile the faces of {name!r} ({type(e).__name__}: {e})"
            )
    found = prog._compiled[key]
    if isinstance(found, str):
        raise_if_strict(prog, found)
        warn_fallback(found)
        return None
    return found


def tap_values(
    face, local: Tensor, paths, cache: dict | None
) -> dict[str, Tensor] | None:
    """Tap values (B, N) of the face's root at local points (B, N, 3) or (1, N, 3), as the eager root(local).

    cache: face.py's face cache (None: not open). It keeps one param buffer per prog, root and B: the params do
    not change while it is open. Returns None if the root does not compile.
    """
    r = root(face, local.device, local.dtype)
    if r is None:
        return None
    paths = tuple(paths)
    if local.dim() == 3 and local.shape[0] > 1:
        designs, points = local.shape[0], local.contiguous()
    else:
        designs, points = face.root.batch_size or 1, local.reshape(-1, 3)
    field = r.field(paths)
    key = ("buffer", face.prog, id(r), designs)
    if cache is not None and key in cache:
        buffer = cache[key]
    else:
        buffer = r.buffer(face.prog, field, designs, local.device, local.dtype)
        if cache is not None:
            cache[key] = buffer
    fields = torch.ops.torchcad_compiler.eval(points, buffer, field.handle)
    return dict(zip(paths, fields.unbind(0)))
