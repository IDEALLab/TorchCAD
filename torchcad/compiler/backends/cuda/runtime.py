"""CUDA runtime: compile a tape with NVRTC (cached) and launch it.

The launch calls cuLaunchKernel through ctypes directly. torch's kernel wrapper
reopens libcuda on every call (~30 us host time); this module opens it once.

Compiles run in worker threads (NVRTC is thread-safe and torch calls it through ctypes, which
releases the GIL): start_compile starts one, compile_source waits for it and loads the module on
the calling thread. Several kernels (the parts of a blocked backward, the backward while the
forward compiles) then compile at the same time. The source, options and so the binary are the same
as with one compile at a time.
"""

import ctypes
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from functools import cache
from typing import Any, Protocol

import torch
from torch import Tensor
from torch.cuda._utils import _check_cuda, _cuda_load_module, _nvrtc_compile

from torchcad.compiler import schedule
from torchcad.compiler.backends.cuda import emit as emit_cuda
from torchcad.compiler.backends.cuda import link
from torchcad.compiler.cache_limits import LRUCache
from torchcad.compiler.ir import Tape
from torchcad.compiler.passes import Split, split_uniform
from torchcad.compiler.passes import cse as cse_pass
from torchcad.compiler.toolchain import cuda_problem, usable_cpus

BLOCK = 256
PROLOGUE_BLOCK = 64  # prologue kernel: threads per design (one block each); item tables are strided over them
# Cost model of the uniform prologue:
HOIST_MIN_COST = 8  # move a param-only value only if recomputing it per point costs >= this (passes.recompute_cost)
HOIST_MIN_SAVING = 0.05  # split a kernel only if the main kernel costs >= 5% less per point (passes.tape_cost)
HOIST_MIN_THREADS = (
    2**18
)  # below this many (point, design) threads, run the single kernel (prologue does not pay)
# Forward kernels whose scheduled tape has more live values than this (schedule.max_live) get at most this
# many registers per thread: 2 blocks of BLOCK threads per SM instead of 1. Measured on RTX 4090: bwb_analytical
# and stingray_uav forward -30% (with some spills); kernels below it keep the compiler's choice (a cap that
# does not bind still made bezier_pods 14% slower).
REGISTER_CAP = 128
# Not for a kernel that calls templates: their device functions are compiled on their own (-rdc), with the compiler's
# register choice, and nvJitLink rejects a capped kernel that calls a function using more registers than the cap
# (coldplate3d: glue capped at 128, a template at 255). A per-kernel cap cannot bind separately compiled callees.
_C_TYPES = {torch.float32: "float", torch.float64: "double"}


# launch_args: a tensor (passed as a pointer), a Python int, or a ctypes value (passed as it is)
LaunchArg = Tensor | int | ctypes._SimpleCData


class CudaKernel(Protocol):
    """A loaded kernel (torch.cuda._utils._CudaKernel): launches pass its CUfunction handle."""

    func: ctypes.c_void_p


_cache: dict[tuple, Any] = (
    LRUCache()
)  # kernel, kernels by name (compile_module), or the Future(s) of its compile(s) (cubin, kernel name, extra modules)
# source -> None, or a function that returns the relocatable modules of the device code it calls (set by templates).
LINKER: Callable[[str], Callable[[], list[bytes]] | None] | None = None


def load_kernels(cubin: bytes, names: list[str]) -> Mapping[str, CudaKernel]:
    """Load a module and return its kernels by name (torch returns a dict when names are given)."""
    _bind_context()
    kernels = _cuda_load_module(cubin, names)
    assert isinstance(kernels, dict), "kernel names given: torch returns a dict"
    return kernels


def _bind_context() -> None:
    """Make the current device's primary context current in this thread, if it has none.

    A thread that has not used CUDA yet has none, e.g. autograd's device thread when a backward is the first
    thing it runs: loading a module or launching there fails with "invalid device context".
    """
    current = ctypes.c_void_p()
    _libcuda().cuCtxGetCurrent(ctypes.byref(current))
    if not current.value:
        context = ctypes.c_void_p()
        _libcuda().cuDevicePrimaryCtxRetain(
            ctypes.byref(context), torch.cuda.current_device()
        )
        _libcuda().cuCtxSetCurrent(context)


@cache
def _libcuda() -> ctypes.CDLL:
    """CUDA driver library, opened on first use (so this module imports on machines without CUDA)."""
    return ctypes.CDLL("libcuda.so.1")


@cache
def workers() -> ThreadPoolExecutor:
    """Compile threads, one per CPU this process may use."""
    return ThreadPoolExecutor(
        max_workers=usable_cpus(), thread_name_prefix="torchcad-nvrtc"
    )


def start_compile(
    key: object, make_source: Callable[[], str], dtype: torch.dtype
) -> None:
    """Start compiling CUDA source in a worker thread, unless the kernel is cached or already started.

    Args: as compile_source. make_source runs in the worker.
    """
    cache_key = (key, dtype)
    if cache_key in _cache:
        return
    reason = cuda_problem()  # also points torch's NVRTC wrapper to the CUDA headers
    if reason is not None:
        raise RuntimeError(f"cannot compile CUDA kernels: {reason}")
    props = torch.cuda.get_device_properties(
        torch.cuda.current_device()
    )  # the device of this thread
    _cache[cache_key] = workers().submit(
        _nvrtc, make_source, dtype, f"{props.major}{props.minor}"
    )


def _nvrtc(
    make_source: Callable[[], str],
    dtype: torch.dtype,
    capability: str,
    kernel_name: str = emit_cuda.KERNEL_NAME,
    rdc: bool = False,
) -> tuple[bytes, str, Callable[[], list[bytes]] | None]:
    """NVRTC compile of the source (worker thread): (cubin, lowered name of kernel_name, extra modules or None).

    The cubin is relocatable (-rdc=true) if rdc is set or the source calls device code of other modules
    (LINKER); then it must be linked (link.link) with the extra modules before it loads.
    """
    source = f"typedef {_C_TYPES[dtype]} scalar_t;\n" + make_source()
    options = ["--fmad=false"]  # a * b + c rounds twice, like eager torch
    extra = LINKER(source) if LINKER is not None else None
    if extra is not None or rdc:
        options.append("-rdc=true")
    return (*_nvrtc_compile(source, kernel_name, capability, None, options), extra)


def _linked(cubin: bytes, extra: Callable[[], list[bytes]] | None) -> bytes:
    """A cubin with the extra modules it calls linked in (or the cubin itself if it calls none)."""
    return cubin if extra is None else link.link([cubin, *extra()])


def start_module(
    key: object,
    make_source: Callable[[], str],
    names: tuple[str, ...],
    dtype: torch.dtype,
) -> None:
    """Start compiling a module of several extern "C" kernels in a worker thread (see compile_module)."""
    cache_key = ("module", key, names, dtype)
    if cache_key in _cache:
        return
    reason = cuda_problem()
    if reason is not None:
        raise RuntimeError(f"cannot compile CUDA kernels: {reason}")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    _cache[cache_key] = workers().submit(
        _nvrtc, make_source, dtype, f"{props.major}{props.minor}", names[0]
    )


def compile_module(
    key: object,
    make_source: Callable[[], str],
    names: tuple[str, ...],
    dtype: torch.dtype,
) -> Mapping[str, CudaKernel]:
    """Compile one source with several extern "C" kernels, or return the cached kernels.

    Args:
        key: Hashable identity of the source; with names and dtype it is the cache key.
        make_source: Returns the source without the scalar_t typedef (called on a cache miss only).
        names: Kernel names (extern "C", so not mangled).
        dtype: torch.float32 or torch.float64.

    Returns:
        Kernel name -> kernel (for launch_args).
    """
    start_module(key, make_source, names, dtype)
    cache_key = ("module", key, names, dtype)
    kernels = _cache[cache_key]
    if isinstance(kernels, Future):
        try:
            cubin, _, linker = kernels.result()
        except BaseException:
            _cache.pop(cache_key, None)
            raise
        kernels = load_kernels(_linked(cubin, linker), list(names))
        _cache[cache_key] = kernels
    return kernels


def compile_source(
    key: object, make_source: Callable[[], str], dtype: torch.dtype
) -> CudaKernel:
    """Compile CUDA source to a kernel, or return the cached kernel (waits for a started compile).

    Args:
        key: Hashable program (a Tape or similar); with dtype and options it is the cache key.
        make_source: Returns the source without the scalar_t typedef (only called on a cache miss).
        dtype: torch.float32 or torch.float64.

    Returns:
        Kernel (torch's _CudaKernel), loaded on the calling thread's device.
    """
    start_compile(key, make_source, dtype)
    cache_key = (key, dtype)
    kernel = _cache[cache_key]
    if isinstance(kernel, Future):
        try:
            cubin, name, linker = kernel.result()
            cubin = _linked(cubin, linker)
        except BaseException:
            _cache.pop(cache_key, None)  # the next call compiles again
            raise
        kernel = load_kernels(cubin, [name])[name]
        _cache[cache_key] = kernel
    return kernel


def start_linked(
    key: object, make_sources: tuple[Callable[[], str], ...], dtype: torch.dtype
) -> None:
    """Start the compiles of a kernel made of several relocatable modules, one compile thread each (see compile_linked)."""
    cache_key = ("linked", key, dtype)
    if cache_key in _cache:
        return
    reason = cuda_problem()
    if reason is not None:
        raise RuntimeError(f"cannot compile CUDA kernels: {reason}")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    capability = f"{props.major}{props.minor}"
    _cache[cache_key] = tuple(
        workers().submit(_nvrtc, make, dtype, capability, name, True)
        for make, name in zip(
            make_sources,
            (
                emit_cuda.KERNEL_NAME,
                *(f"{_PART}{j}_module" for j in range(1, len(make_sources))),
            ),
        )
    )


_PART = "tk_part"  # emit: part j is the device function tk_part{j}; its module has a kernel tk_part{j}_module (NVRTC wants one)


def compile_linked(
    key: object, make_sources: tuple[Callable[[], str], ...], dtype: torch.dtype
) -> CudaKernel:
    """Compile a kernel from several modules (NVRTC -rdc=true, in parallel) and link them with nvJitLink.

    Module 0 holds the kernel KERNEL_NAME; modules 1.. hold the device functions it calls (part j: a kernel
    tk_part{j}_module, as NVRTC wants one per program). Modules that call templates get them linked in too.

    Args:
        key: Hashable identity of the sources; with dtype the cache key.
        make_sources: Source makers (without the scalar_t typedef), kernel module first; run in the workers.
        dtype: torch.float32 or torch.float64.

    Returns:
        Kernel, loaded on the calling thread's device.
    """
    start_linked(key, make_sources, dtype)
    cache_key = ("linked", key, dtype)
    kernel = _cache[cache_key]
    if isinstance(kernel, tuple):
        try:
            results = [future.result() for future in kernel]
            extra = {
                id(m): m for _, _, get in results if get is not None for m in get()
            }  # a template once
            cubin = link.link([cubin for cubin, _, _ in results] + list(extra.values()))
        except BaseException:
            _cache.pop(cache_key, None)
            raise
        name = results[0][1]
        kernel = load_kernels(cubin, [name])[name]
        _cache[cache_key] = kernel
    return kernel


def ready(key: object, dtype: torch.dtype, linked: bool = False) -> bool:
    """True if a compile (start_compile, or start_linked with linked=True) has finished: getting it does not wait."""
    entry = _cache.get(("linked", key, dtype) if linked else (key, dtype))
    if entry is None:
        return False
    if isinstance(entry, Future):
        return entry.done()
    return all(f.done() for f in entry) if isinstance(entry, tuple) else True


def prologue_ready(split: Split, dtype: torch.dtype) -> bool:
    """True if the prologue kernel of a split is compiled (start_prologue finished)."""
    return ready(_prologue_key(split), dtype)


def kernel_resources(kernel: CudaKernel) -> tuple[int, int]:
    """Registers and local memory (spill) bytes per thread of a compiled kernel.

    Args:
        kernel: From compile_source.

    Returns:
        (registers, local bytes).
    """
    value = ctypes.c_int()
    _check_cuda(
        _libcuda().cuFuncGetAttribute(ctypes.byref(value), 4, kernel.func)
    )  # CU_FUNC_ATTRIBUTE_NUM_REGS
    regs = value.value
    _check_cuda(
        _libcuda().cuFuncGetAttribute(ctypes.byref(value), 3, kernel.func)
    )  # CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES
    return regs, value.value


def compile_tape(tape: Tape, dtype: torch.dtype, cse: bool = True) -> CudaKernel:
    """Compile one tape (see compile_source).

    Args:
        tape: Tape to compile.
        dtype: See compile_source.
        cse: Merge equal instructions before codegen (passes.cse; same values, fewer instructions).

    Returns:
        Kernel from torch.cuda._compile_kernel.
    """
    return compile_source((tape, cse), lambda: forward_source(tape, cse), dtype)


def forward_source(tape: Tape, cse: bool = True, auto_cap: bool = True) -> str:
    """Source of a forward kernel: the tape after CSE in schedule order, registers capped if it keeps many values live.

    Args:
        tape: Tape to compile.
        cse: Merge equal instructions first (passes.cse).
        auto_cap: Cap the registers at REGISTER_CAP if schedule.max_live is above it (__maxnreg__).

    Returns:
        Source without the scalar_t typedef.
    """
    tape = schedule.schedule(cse_pass(tape) if cse else tape)
    calls = any(ins.op == "call" for ins in tape.instrs)  # templates (see REGISTER_CAP)
    cap = (
        REGISTER_CAP
        if auto_cap and not calls and schedule.max_live(tape) > REGISTER_CAP
        else None
    )
    return emit_cuda.emit(tape, cap)


def launch_buffer(
    kernel: CudaKernel,
    n_outputs: int,
    points: Tensor,
    params: Tensor,
    block: int = BLOCK,
    extra_inputs: tuple[Tensor, ...] = (),
    out: Tensor | None = None,
) -> Tensor:
    """Launch a compiled kernel: one thread per (point, design). Returns the raw output buffer.

    Args:
        kernel: From compile_source.
        n_outputs: Number of kernel outputs.
        points: [N, 3] CUDA points shared by all designs, or [B, N, 3] per design.
        params: [B, P] CUDA parameter buffer, same dtype as points.
        block: Threads per block.
        extra_inputs: CUDA tensors passed after n_params (see emit_cuda.header), made contiguous.
        out: Output buffer to write into (the parts of a block kernel share one), or None for a new one.

    Returns:
        [n_outputs, B, N] tensor.
    """
    points, params = points.contiguous(), params.contiguous()
    extra_inputs = tuple(t.contiguous() for t in extra_inputs)
    n_designs, n_points = params.shape[0], points.shape[-2]
    per_design = points.dim() == 3
    if per_design and points.shape[0] != n_designs:
        raise ValueError(
            f"points [B, N, 3] with B = {points.shape[0]}, params with B = {n_designs}"
        )
    if out is None:
        out = torch.empty(
            n_outputs, n_designs, n_points, dtype=points.dtype, device=points.device
        )
    args = (  # kernel signature: (points, params, out, n_points, n_params, *extra, per_design)
        ctypes.c_void_p(points.data_ptr()),
        ctypes.c_void_p(params.data_ptr()),
        ctypes.c_void_p(out.data_ptr()),
        ctypes.c_int(n_points),
        ctypes.c_int(params.shape[1]),
        *(ctypes.c_void_p(t.data_ptr()) for t in extra_inputs),
        ctypes.c_int(per_design),
    )
    _launch(
        kernel, ((n_points + block - 1) // block, n_designs), block, args, points.device
    )
    return out


def _launch(
    kernel: CudaKernel,
    grid: tuple[int, int],
    block: int,
    args: tuple,
    device: torch.device,
) -> None:
    """cuLaunchKernel on the current stream.

    Args:
        kernel: From compile_source.
        grid: Blocks along x and y.
        block: Threads per block (x only).
        args: ctypes values in kernel signature order (cuLaunchKernel takes pointers to them).
        device: CUDA device of the stream.
    """
    if (
        grid[0] == 0 or grid[1] == 0
    ):  # no points or no designs: nothing to run (CUDA rejects an empty grid)
        return
    _bind_context()
    arg_ptrs = (ctypes.c_void_p * len(args))(*[ctypes.addressof(a) for a in args])
    stream = ctypes.c_void_p(torch.cuda.current_stream(device).cuda_stream)
    _check_cuda(
        _libcuda().cuLaunchKernel(
            kernel.func, grid[0], grid[1], 1, block, 1, 1, 0, stream, arg_ptrs, None
        )
    )


def launch_args(
    kernel: CudaKernel, n_threads: int, args: Sequence[LaunchArg], block: int = BLOCK
) -> None:
    """Launch a hand-written kernel (not a tape): 1D grid, args in signature order.

    Args:
        kernel: From compile_source.
        n_threads: Threads to start (rounded up to whole blocks).
        args: CUDA tensors (passed as pointers; must be contiguous), Python ints (passed as int) and
            ctypes values (passed as they are, e.g. ctypes.c_float for a float parameter).
        block: Threads per block.
    """
    device = next(a.device for a in args if isinstance(a, Tensor))
    c_args = tuple(
        ctypes.c_void_p(a.data_ptr())
        if isinstance(a, Tensor)
        else a
        if isinstance(a, ctypes._SimpleCData)
        else ctypes.c_int(a)
        for a in args
    )
    _launch(
        kernel, (max(1, (n_threads + block - 1) // block), 1), block, c_args, device
    )


def launch(
    kernel: CudaKernel,
    output_names: list[str],
    points: Tensor,
    params: Tensor,
    block: int = BLOCK,
) -> dict[str, Tensor]:
    """Launch a compiled kernel (see launch_buffer).

    Args:
        kernel: From compile_source.
        output_names: Names of the kernel outputs, in order.
        points: [N, 3] CUDA points shared by all designs, or [B, N, 3] per design.
        params: [B, P] CUDA parameter buffer, same dtype as points.
        block: Threads per block.

    Returns:
        Output name -> [B, N] tensor.
    """
    out = launch_buffer(kernel, len(output_names), points, params, block)
    return {name: out[j] for j, name in enumerate(output_names)}


# ---- uniform prologue (passes.split_uniform) ----


def hoist_pays(points: Tensor, params: Tensor, split: Split | None = None) -> bool:
    """True if the prologue kernel pays for its launch.

    The prologue adds a fixed ~10-15 us (a second launch). Below HOIST_MIN_THREADS the main kernel
    is too short to win that back, unless the split has item tables: a hoisted loop body saves
    items x body cost per thread, which is more than the launch at any N. Both paths give the same bits.

    Args:
        points: [N, 3] or [B, N, 3] points.
        params: [B, P] param buffer.
        split: The split that would run (None: only the thread rule).

    Returns:
        N * B >= HOIST_MIN_THREADS, or the split has item tables.
    """
    return points.shape[-2] * params.shape[0] >= HOIST_MIN_THREADS or (
        split is not None and bool(split.tables or split.regions)
    )


def split_tape(tape: Tape, cse: bool = True) -> Split | None:
    """Prologue and main tape of a tape (cached), after passes.cse if cse is set.

    Only values that cost at least HOIST_MIN_COST to recompute move, and only if the main tape
    saves at least HOIST_MIN_SAVING of the per-point cost.

    Args:
        tape: Source tape.
        cse: Merge equal instructions first (equal param-only values then share one slot).

    Returns:
        passes.Split, or None if nothing moves.
    """
    return _split_tape(tape, cse, HOIST_MIN_COST, HOIST_MIN_SAVING)


@cache
def _split_tape(
    tape: Tape, cse: bool, min_cost: int, min_saving: float
) -> Split | None:
    """split_tape with all args positional, so split_tape(t) and split_tape(t, True) share one cache entry.

    functools.cache keys f(t) and f(t, True) apart. Two calls would give two equal Split objects,
    and compile_source would then compare their main tapes instruction by instruction on every
    call (measured: +0.63 ms per call on lidar fwd).
    """
    return split_uniform(cse_pass(tape) if cse else tape, min_cost, min_saving)


def _prologue_key(split: Split) -> tuple:
    return "prologue", split.prologue, split.n_params, split.tables, split.regions


def start_prologue(split: Split, dtype: torch.dtype) -> None:
    """Start compiling the prologue kernel of a split in a compile thread (see compile_prologue), so it compiles
    while the main kernel does."""
    start_compile(_prologue_key(split), lambda: emit_cuda.emit_prologue(split), dtype)


@cache
def compile_prologue(split: Split, dtype: torch.dtype) -> CudaKernel:
    """Compile the prologue kernel of a split, or return the cached one (see emit_cuda.emit_prologue).

    Cached per split as well: two splits can have equal prologues (e.g. a forward tape and its
    reverse), and a lookup in compile_source with an equal but not identical tape compares
    every instruction (~0.3 ms per call on lidar_module).
    """
    return compile_source(
        _prologue_key(split), lambda: emit_cuda.emit_prologue(split), dtype
    )


def uniform_params(split: Split, params: Tensor) -> Tensor:
    """Run the prologue: the param buffer of the main tapes (params, uniform values, item tables).

    Args:
        split: From split_tape or passes.split_uniform_blocks.
        params: [B, P] CUDA param buffer.

    Returns:
        [B, n_ext] tensor.
    """
    kernel = compile_prologue(split, params.dtype)
    params = params.contiguous()
    n_designs = params.shape[0]
    ext = torch.empty(n_designs, split.n_ext, dtype=params.dtype, device=params.device)
    args = (
        ctypes.c_void_p(params.data_ptr()),
        ctypes.c_void_p(ext.data_ptr()),
        ctypes.c_int(n_designs),
        ctypes.c_int(split.n_params),
    )
    if n_designs:
        _launch(
            kernel, (n_designs, 1), PROLOGUE_BLOCK, args, params.device
        )  # one block per design
    return ext


def run(
    tape: Tape,
    points: Tensor,
    params: Tensor,
    block: int = BLOCK,
    cse: bool = True,
    hoist: bool = True,
) -> dict[str, Tensor]:
    """Evaluate a tape on the GPU. Same contract as interp.run.

    Args:
        tape: Tape to run.
        points: [N, 3] CUDA points shared by all designs, or [B, N, 3] per design.
        params: [B, P] CUDA parameter buffer, same dtype as points.
        block: Threads per block.
        cse: Merge equal instructions before codegen.
        hoist: Compute costly param-only values once per design in a prologue kernel (passes.split_uniform),
            if the call is large enough (hoist_pays).

    Returns:
        Output name -> [B, N] tensor.
    """
    hoist = hoist and hoist_pays(points, params, split_tape(tape, cse))
    kernel, split = compile_hoisted(tape, points.dtype, cse, hoist)
    return launch(
        kernel,
        [name for name, _ in tape.outputs],
        points,
        main_params(split, params),
        block,
    )


def compile_hoisted(
    tape: Tape, dtype: torch.dtype, cse: bool = True, hoist: bool = True
) -> tuple[CudaKernel, Split | None]:
    """Compile the per-point kernel of a tape: its main tape if it has param-only values, else the tape.

    Args:
        tape: Tape to compile.
        dtype, cse, hoist: See run.

    Returns:
        (kernel, split). Launch the kernel with main_params(split, params).
    """
    split = split_tape(tape, cse) if hoist else None
    if split is None:
        return compile_tape(tape, dtype, cse), None
    start_prologue(split, dtype)  # compiles while this thread waits for the main kernel
    return compile_tape(split.main, dtype, cse=False), split  # merged by split_tape


def main_params(split: Split | None, params: Tensor) -> Tensor:
    """Param buffer for a main kernel: [B, P + U] from the prologue kernel, or params itself without a split."""
    return params if split is None else uniform_params(split, params)
