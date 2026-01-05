"""Glue compile of a program: trace the tree with each templated leaf replaced by a call (CUDA only).

The trace is compile_program's trace (params as inputs, the op recorder, a subtree shared by bodies traced
once), but a costly named leaf does not run: it records torchcad_tpl::call(points, inputs) instead. With no
costly leaf (INLINE_MAX_COST = inf) the glue tape is the fused tape. The glue tape then holds the CSG ops, transforms and param math, plus one call per leaf.
Its kernels compile with -rdc=true and are linked with the template modules they call (runtime_cuda.LINKER).
"""

import re
from collections.abc import Callable

import torch
from torch import Tensor

from torchcad.compiler import torch_ops
from torchcad.compiler.backends.cuda import runtime as runtime_cuda
from torchcad.compiler.field import CompiledField
from torchcad.compiler.frontend import incremental
from torchcad.compiler.frontend.lower import lower_fn
from torchcad.compiler.kernels import blocked_vjp, blocks
from torchcad.compiler.program import (
    CompiledProgram,
    numeric_params,
    shared_body_outputs,
)
from torchcad.compiler.templates import ops, registry
from torchcad.core import Shape
from torchcad.program import CADProgram

# Every named leaf (a shape whose code holds no other Shape but its faces) is lowered as a template; costly ones are
# called (registry.INLINE_MAX_COST), cheap ones and all operations and transforms are traced into the glue.
_CALLED = re.compile(registry.PREFIX + "[0-9a-f]{16}")


def compile_program(
    prog: CADProgram, device: str = "cuda", dtype: torch.dtype = torch.float32
) -> CompiledProgram:
    """Lower a program to a glue tape with template calls (see module docstring).

    Args:
        prog: Program without imports (batch size 1).
        device: "cuda".
        dtype: Point and param dtype.

    Returns:
        CompiledProgram whose tape holds call instructions.
    """
    if torch.device(device).type != "cuda" or prog._sub_programs:
        raise NotImplementedError("templates: CUDA programs without imports only")

    def leaf_call(
        shape: Shape, points: Tensor, evaluate: Callable[[Shape, Tensor], Tensor]
    ) -> Tensor:
        found = registry.template_for(shape, points)
        if found is None or found[0].inline:
            return evaluate(shape, points)
        template, inputs = found
        return ops.call(points, inputs, template.name)

    defaults = numeric_params(prog, device, dtype)
    session = incremental.session_for(prog, "templates", device, dtype, defaults)
    lowered = lower_fn(
        lambda points, values: shared_body_outputs(prog, points, values, leaf_call),
        defaults,
        device,
        dtype,
        session=session,
    )
    return CompiledProgram(prog, lowered, defaults, device, dtype)


def compile(
    prog: CADProgram, device: str = "cuda", dtype: torch.dtype = torch.float32
) -> CompiledField:
    """Compiled field of a program through templates. Raises NotImplementedError where templates cannot be used.

    Args:
        prog: Program, loaded on device (batch size 1).
        device, dtype: As compile_program.

    Returns:
        CompiledField (call as fn(points, **params), gradients through autograd).
    """
    return CompiledField(compile_program(prog, device, dtype))


def _linker(source: str) -> Callable[[], list[bytes]] | None:
    """runtime_cuda.LINKER: for a kernel that calls templates, a function that returns their modules (waits for them)."""
    names = sorted(set(_CALLED.findall(source)))
    if not names:
        return None
    return lambda: [registry.module(name) for name in names]


runtime_cuda.LINKER = _linker


def clear_glue_caches() -> None:
    """Forget compiled glue kernels and glue tapes (benchmarks: a new tree with the template registry warm)."""
    runtime_cuda._cache.clear()
    runtime_cuda._split_tape.cache_clear()
    runtime_cuda.compile_prologue.cache_clear()
    blocks._compiled.clear()
    blocks.prepare.cache_clear()
    blocks.parts.cache_clear()
    blocks.pieces.cache_clear()
    blocks._kept.cache_clear()
    blocked_vjp._build.cache_clear()
    blocked_vjp.build_double.cache_clear()
    torch_ops._prefetched.clear()
    torch_ops._upgrades.clear()
    torch_ops._handles.clear()
    torch_ops.vjp_tape.cache_clear()
