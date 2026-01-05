"""Primitive templates: a leaf shape lowered once per signature, compiled once per process to relocatable code.

A template is the tape of one leaf with its float tensors as params (signature.walk). Its module holds
two device functions, compiled with NVRTC -rdc=true in a compile thread:

    __device__ __noinline__ scalar_t NAME(const scalar_t* points, const scalar_t* params);
    __device__ __noinline__ void NAME_vjp(const scalar_t* points, const scalar_t* params, scalar_t g, scalar_t* out);

points: the 3 coordinates of one point, params: the K input values; NAME_vjp writes d/d point (3) and
d/d params (K), seeded by g. The registry lives for the process (registry warm = no lowering, no NVRTC).
"""

import hashlib
from collections.abc import Hashable
from concurrent.futures import Future
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.cuda._utils import _nvrtc_compile
from torch.utils._python_dispatch import _disable_current_modes

from torchcad.compiler.ad import reverse
from torchcad.compiler.backends.cuda import emit as emit_cuda
from torchcad.compiler.backends.cuda import runtime as runtime_cuda
from torchcad.compiler.cache_limits import LRUCache
from torchcad.compiler.frontend import record
from torchcad.compiler.frontend.lower import N_TRACE, lower_fn
from torchcad.compiler.ir import Tape, keep_outputs
from torchcad.compiler.macros.loop import loops_in
from torchcad.compiler.passes import Split, cse, split_uniform, tape_cost
from torchcad.compiler.templates import signature
from torchcad.core import Shape, node_call_hook

PREFIX = "tk_tpl_"
INLINE_MAX_COST = 400  # a leaf whose forward costs less per point (passes.tape_cost) is traced into the glue, not called


@dataclass(frozen=True)
class Template:
    """One compiled primitive (see module docstring).

    Attributes:
        name: Function name, PREFIX + 16 hex digits.
        n_params: K, the number of input values (all input tensors, flattened in walk order).
        n_ext: Size of the forward's design-level part (NAME_pre fills it once per design, NAME_main reads
            it instead of the K inputs), 0 if the forward has none. n_ext_vjp: the same for the VJP.
        cost: Cost per point (passes.tape_cost) of forward, forward main part, VJP, VJP main part.
    """

    name: str
    n_params: int
    n_ext: int = 0
    n_ext_vjp: int = 0
    cost: tuple[int, ...] = (1, 1, 1, 1)

    @property
    def inline(self) -> bool:
        """Cheap leaf: traced into the glue (a call costs more than its body)."""
        return self.cost[0] < INLINE_MAX_COST


def _forget(_key: Hashable, template: object) -> None:
    """A template dropped from _by_signature (cache cap): drop its name entry and module too (rebuilt on next use)."""
    if isinstance(template, Template) and not any(
        t is not None and t.name == template.name for t in _by_signature.values()
    ):
        by_name.pop(template.name, None)
        _modules.pop(template.name, None)


_by_signature: dict[tuple, Template | None] = LRUCache(
    _forget
)  # None: this leaf cannot be a template (traced inline)
by_name: dict[str, Template] = {}
_modules: dict[str, Future] = {}  # name -> Future of the relocatable cubin


def template_for(shape: Shape, points: Tensor) -> tuple[Template, list[Tensor]] | None:
    """The template of a leaf at these points and its input tensors, or None if it has none.

    Builds the template on first use of its signature (lowering here, NVRTC in a compile thread).

    Args:
        shape: Named leaf shape.
        points: The points it is called with (in the trace: N_TRACE points).

    Returns:
        (template, input tensors), or None.
    """
    try:
        sig, inputs = signature.walk(shape, points.device, record.reads_inputs)
    except signature.NotALeaf:
        return None
    key = (
        sig,
        tuple(N_TRACE if s == N_TRACE else s for s in points.shape),
        points.dtype,
        str(points.device),
    )
    if key not in _by_signature:
        try:
            _by_signature[key] = _build(shape, points, inputs, key)
        except (
            NotImplementedError
        ):  # no lowering rule, a check inside the leaf, ...: trace it inline
            _by_signature[key] = None
    template = _by_signature[key]
    return None if template is None else (template, inputs)


def _build(shape: Shape, points: Tensor, inputs: list[Tensor], key: tuple) -> Template:
    """Lower the leaf with its inputs as params, start the module compile, register the template."""
    shape_at, dim = (
        tuple(points.shape),
        points.shape[-1],
    )  # leaf points: [..., N, D], D <= 3

    def leaf(pts: Tensor, values: dict[str, Tensor]) -> dict[str, Tensor]:
        # no op on 3D points of the same shape: a view that changes nothing records as aten.alias,
        # which the frontend lowers as detach (the gradient would stop)
        x = pts if dim == 3 else pts[:, :dim].contiguous()
        return {"f": shape._eval(x if tuple(x.shape) == shape_at else x.view(shape_at))}

    params = {f"t{i}": t for i, t in enumerate(inputs)}
    token = node_call_hook.set(None)  # the leaf's own named calls are not hooked
    try:
        with (
            _disable_current_modes()
        ):  # not recorded by the glue trace that asked for it
            lowered = lower_fn(leaf, params, str(points.device), points.dtype)
    finally:
        node_call_hook.reset(token)
    if lowered.check_tape is not None:
        raise NotImplementedError("param checks inside a leaf")
    n_params = sum(t.numel() for t in inputs)
    name = PREFIX + hashlib.sha1(repr(key).encode()).hexdigest()[:16]
    forward = cse(lowered.tape)
    grads = [f"grad_point{a}" for a in range(3)] + [
        f"grad_param{s}" for s in range(forward.n_params)
    ]
    backward = cse(keep_outputs(reverse(lowered.tape, "f", seed_local=0), grads))
    splits = _split(forward), _split(backward)
    costs = [
        c
        for t, s in zip((forward, backward), splits)
        for c in (tape_cost(t), tape_cost(s.main) if s else tape_cost(t))
    ]
    n_ext, n_ext_vjp = (s.n_ext if s else 0 for s in splits)
    template = Template(name, n_params, n_ext, n_ext_vjp, tuple(costs))
    by_name[name] = template
    if template.inline:
        return template  # never called: no module
    signatures = {
        "": "const scalar_t* points, const scalar_t* params",
        "_vjp": "const scalar_t* points, const scalar_t* params, scalar_t g, scalar_t* out",
    }
    for part, args in signatures.items():
        result = "scalar_t" if part == "" else "void"
        emit_cuda._functions[name + part] = f"__device__ {result} {name}{part}({args});"
        emit_cuda._functions[name + part + "_main"] = (
            f"__device__ {result} {name}{part}_main({args});"
        )
        emit_cuda._functions[name + part + "_pre"] = (
            f"__device__ void {name}{part}_pre(const scalar_t* params, scalar_t* ext, "
            "int first, int step);"
        )
    source = _module_source(template, forward, backward, *splits)
    _modules[name] = runtime_cuda.workers().submit(
        _compile_module, source, name, points.dtype, _capability(points.device)
    )
    return template


def _split(tape: Tape) -> Split | None:
    """Design-level part of a template function: passes.split_uniform with the runtime's cost model (move a value if
    recomputing it costs >= HOIST_MIN_COST, split only if the per-point part gets >= HOIST_MIN_SAVING cheaper).
    A template whose design-level part is small stays one function (no region, no second variant)."""
    return split_uniform(
        tape, runtime_cuda.HOIST_MIN_COST, runtime_cuda.HOIST_MIN_SAVING
    )


def _capability(device: torch.device) -> str:
    props = torch.cuda.get_device_properties(device)
    return f"{props.major}{props.minor}"


SCOPE = [
    "  const int pi = 0, b = 0, n_params = 0;  // emit_cuda reads points[3 * pi + a], params[b * n_params + s]",
    "  (void)pi; (void)b; (void)n_params;",
]


def _function(name: str, tape: Tape, n_params: int, vjp: bool) -> list[str]:
    """One device function: forward (returns f) or VJP (seed g, writes out[0..2 + K])."""
    if not vjp:
        return [
            f"__device__ __noinline__ scalar_t {name}(const scalar_t* points, const scalar_t* params) {{",
            *SCOPE,
            "  scalar_t result;",
            *emit_cuda.block(tape, {"f": "result"}),
            "  return result;",
            "}",
        ]
    grads = [name for name, _ in tape.outputs]
    lines = [
        (
            f"__device__ __noinline__ void {name}(const scalar_t* points, const scalar_t* params, scalar_t g, "
            "scalar_t* out) {"
        ),
        *SCOPE,
        "  scalar_t loc[1];",
        "  loc[0] = g;",
        *emit_cuda.block(tape, {g: f"out[{j}]" for j, g in enumerate(grads)}),
    ]
    return (
        lines
        + [f"  out[{3 + s}] = 0;" for s in range(len(grads) - 3, n_params)]
        + ["}"]
    )  # inputs the leaf never reads


def _pre_function(name: str, split: Split) -> list[str]:
    """NAME_pre(params, ext, first, step): the design-level part, ext = (params, uniform values, item tables) of one
    design. Called by every thread of a block (first = thread, step = threads): thread 0 computes the uniform values,
    then all threads fill the item tables, items strided."""
    return [
        f"__device__ __noinline__ void {name}(const scalar_t* params, scalar_t* ext, int first, int step) {{",
        f"  const int b = 0, n_params = {split.n_params};",
        "  (void)b;",
        "  if (first == 0) {",
        *emit_cuda.prologue_uniform_lines(split, "    "),
        "  }",
        "  __syncthreads();",
        *emit_cuda.prologue_table_lines(split, "  ", "first", "step"),
        "  __syncthreads();",
        "}",
    ]


def _module_source(
    template: Template,
    forward: Tape,
    backward: Tape,
    fsplit: Split | None,
    bsplit: Split | None,
) -> str:
    """CUDA source of the template's module (without the scalar_t typedef)."""
    name, k = template.name, template.n_params
    tapes = [forward, backward] + [
        t for s in (fsplit, bsplit) if s for t in (s.main, s.prologue)
    ]
    loops = [loop for t in tapes for loop in loops_in(t)] + [
        loop for s in (fsplit, bsplit) if s for loop in emit_cuda.prologue_loops(s)
    ]
    lines = emit_cuda.declare_tables(loops, emit_cuda.TABLE_STORAGE)
    lines += _function(name, forward, k, vjp=False) + _function(
        name + "_vjp", backward, k, vjp=True
    )
    for part, split, vjp in (("", fsplit, False), ("_vjp", bsplit, True)):
        if split is not None:
            lines += _pre_function(name + part + "_pre", split) + _function(
                name + part + "_main", split.main, k, vjp
            )
    lines.append(
        f'extern "C" __global__ void {name}_module() {{}}'
    )  # NVRTC wants one kernel name per program
    return emit_cuda.with_functions(emit_cuda.PRELUDE, "\n".join(lines) + "\n")


def _compile_module(
    source: str, name: str, dtype: torch.dtype, capability: str
) -> bytes:
    """NVRTC -rdc=true of a template module (compile thread): the relocatable cubin."""
    typedef = f"typedef {runtime_cuda._C_TYPES[dtype]} scalar_t;\n"
    cubin, _ = _nvrtc_compile(
        typedef + source,
        f"{name}_module",
        capability,
        None,
        ["--fmad=false", "-rdc=true"],
    )
    return cubin


def module(name: str) -> bytes:
    """Relocatable cubin of a template (waits for its compile)."""
    return _modules[name].result()
