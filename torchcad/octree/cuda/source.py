"""CUDA sources of the octree mesher and their compiles.

A compiled field: two parts, linked with nvJitLink (backends/cuda/link.py) into one module per program:
- the mesher kernels (kernels.cuh, field_kernels.cuh and the DMC tables as __constant__ arrays): one relocatable
  (-rdc) compile per process and dtype, independent of the program. The field kernels call the field through
  the extern tk_slot_value / tk_slot_value_grad / tk_slot_bound, resolved at link time;
- the field of the program: each body's value, value_grad and bound function (IndexedProgram.relocatable_functions)
  in chunks (relocatable sources of about equal size) compiled in parallel in the compile threads
  (runtime_cuda.workers), and the tk_slot_* dispatch.
So an edit compiles only the field, in pieces at the same time.

Without nvJitLink (link_cuda.link_problem()) the mesher kernels and the whole field compile as one module
(no -rdc, no link; whole_source).
An eager field (buffer_kernels): the mesher kernels with buffer_kernels.cuh in place of field_kernels.cuh (the field
is evaluated by torch between kernels), one compile per process and dtype.
"""

import time
from collections.abc import Mapping
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path

import torch

from torchcad.compiler.backends.cuda import emit as emit_cuda
from torchcad.compiler.backends.cuda import link as link_cuda
from torchcad.compiler.backends.cuda import runtime as runtime_cuda
from torchcad.compiler.bounds.enclosure import ROUNDING
from torchcad.compiler.cache_limits import LRUCache
from torchcad.compiler.indexed import DeviceFunction, IndexedProgram
from torchcad.compiler.toolchain import cuda_problem, usable_cpus
from torchcad.octree import layout, reference

HERE = Path(__file__).parent
GENERIC_KERNELS = (
    "oct_init",
    "oct_children",
    "oct_compact",
    "oct_corner_keys",
    "oct_run_starts",
    "oct_unique",
    "oct_hash_insert",
    "oct_hash_used",
    "oct_hash_compact",
    "oct_hash_rank",
    "oct_hash_corner_of",
    "oct_cases",
    "oct_resolve",
    "oct_edge_mark",
    "oct_edge_list",
    "oct_vertex_count",
    "oct_place",
    "oct_quads",
    "oct_guard_mark",
    "oct_guard_apply",
    "oct_guard_cut",
    "oct_guard_rot",
    "oct_split",
    "oct_mark_used",
    "oct_pack_faces",
    "oct_pack_vertices",
    "oct_clipped",
)
FIELD_KERNELS = ("oct_keep", "oct_corner_values", "oct_hermite")
BUFFER_KERNELS = (
    "oct_keep_points",
    "oct_keep_values",
    "oct_corner_points",
    "oct_hermite_start",
    "oct_hermite_step",
    "oct_hermite_query",
    "oct_hermite_normal",
)
KINDS = ("value", "value_grad", "bound")
OPTIONS = ["--fmad=false"]  # as runtime_cuda: a * b + c rounds twice, like eager torch

# Compile options (defaults chosen by edit-to-mesh benchmarks; scripts/benchmark_octree.py measures the mesher):
CHUNKS: int | None = None  # field chunks per program (None: one per compile thread)
# Code blocks longer than CUT * (all blocks' instructions / chunks) are cut into subtree functions (None: never).
CUT: float | None = 1.0
MIN_CUT = 600  # instructions (about 0.15 s of compile)
# Cut every block above this many instructions instead (None: CUT): the limit does not depend on the rest of the
# program, so an edit keeps the segments of an edited body up to the edit, and REUSE finds them.
FIXED_CUT: int | None = None
REUSE: bool = False  # keep compiled chunks in the process: an edit compiles only the functions it changed
last_compile: dict[str, object] = {}  # timings of the last program link (benchmarks)

_DECLARATIONS = """
__device__ void tk_slot_value(int body, scalar_t x, scalar_t y, scalar_t z, const scalar_t* params, int b,
    int n_params, scalar_t* f);
__device__ void tk_slot_value_grad(int body, scalar_t x, scalar_t y, scalar_t z, const scalar_t* params, int b,
    int n_params, scalar_t* f, scalar_t* g);
__device__ void tk_slot_bound(int body, scalar_t x, scalar_t y, scalar_t z, const scalar_t* params, int b,
    int n_params, scalar_t r, scalar_t* f);
"""


def _array(name: str, values: list) -> str:
    """C __constant__ int array of nested lists."""
    shape, v = [], values
    while isinstance(v, list):
        shape.append(len(v))
        v = v[0]

    def flat(x: list | int) -> list[int]:
        return [y for item in x for y in flat(item)] if isinstance(x, list) else [x]

    dims = "".join(f"[{n}]" for n in shape)
    return f"__constant__ int {name}{dims} = {{{', '.join(str(int(x)) for x in flat(values))}}};"


def tables_source() -> str:
    """The tables of layout.tables() as C arrays."""
    t = {k: v.tolist() for k, v in layout.tables(torch.device("cpu")).items()}
    return (
        "\n".join(
            [
                _array("CORNER_OFFSETS", t["corner_offsets"]),
                _array("EDGE_CORNERS", t["edge_corners"]),
                _array("EDGE_AXIS", t["edge_axis"]),
                _array("EDGE_LOWER", t["edge_lower"]),
                _array("DUAL_POINTS", t["dual_points"]),
                _array("PROBLEMATIC", t["problematic"]),
                _array("EDGE_TO_SLOT", t["edge_to_slot"]),
                _array("QUAD_OFFSETS", t["quad_offsets"]),
                _array("QUAD_EDGES", t["quad_edges"]),
            ]
        )
        + "\n"
    )


def _literal(value: float) -> str:
    """C double literal with the same bits as the Python float."""
    return repr(float(value))


def constants_source() -> str:
    """The constants the kernels share with the Python stages, as #defines (one source of truth)."""
    return (
        "\n".join(
            [
                f"#define COORD_BITS {layout.COORD_BITS}",
                f"#define COORD_MASK {layout.COORD_MASK}LL",
                f"#define KEY_NONE {layout.KEY_NONE:#x}LL",
                f"#define KEEP_MARGIN {_literal(reference.KEEP_MARGIN)}",
                f"#define NORMAL_OFFSET {_literal(reference.NORMAL_OFFSET)}",
                f"#define FOLD_COS {_literal(reference.FOLD_COS)}",
                f"#define GUARD_ROUNDS {reference.GUARD_ROUNDS}",
                f"#define BOUND_ROUNDING {_literal(ROUNDING)}",
            ]
        )
        + "\n"
    )


def kernels_source(buffered: bool = False) -> str:
    """All mesher kernels (without the scalar_t typedef).

    Args:
        buffered: False: the field kernels call the field (only declared, linked per program); True: the
            buffer kernels (the field is evaluated outside, values come in buffers).
    """
    field = (
        (HERE / "buffer_kernels.cuh").read_text()
        if buffered
        else _DECLARATIONS + (HERE / "field_kernels.cuh").read_text()
    )
    return (
        emit_cuda.PRELUDE
        + constants_source()
        + tables_source()
        + (HERE / "kernels.cuh").read_text()
        + (HERE / "field_core.cuh").read_text()
        + field
    )


def whole_source(program: IndexedProgram) -> str:
    """All mesher kernels and the program's field functions in one source (without the scalar_t typedef)."""
    code = (
        constants_source()
        + tables_source()
        + (HERE / "kernels.cuh").read_text()
        + (HERE / "field_core.cuh").read_text()
        + program.device_functions(KINDS)
        + (HERE / "field_kernels.cuh").read_text()
    )
    return emit_cuda.with_functions(emit_cuda.PRELUDE, code)


def _whole_key(program: IndexedProgram) -> tuple:
    return ("octree_whole", program.tapes, program.options)


def _typedef(dtype: torch.dtype) -> str:
    return f"typedef {runtime_cuda._C_TYPES[dtype]} scalar_t;\n"


def _chunk_source(
    functions: list[DeviceFunction], n_params: int, dtype: torch.dtype
) -> str:
    """Relocatable source of some body functions (with the item tables and iterate bodies they use)."""
    callees = dict.fromkeys(c.declaration for f in functions for c in f.callees)
    code = (
        "\n".join(
            [
                f"#define TK_P {max(n_params, 1)}",
                *emit_cuda.table_declarations(*(t for f in functions for t in f.tapes)),
                *callees,
                *(line for f in functions for line in f.lines),
            ]
        )
        + "\n"
    )
    return _typedef(dtype) + emit_cuda.with_functions(emit_cuda.PRELUDE, code)


def _balanced(functions: list[DeviceFunction], n: int) -> list[list[DeviceFunction]]:
    """At most n groups of about equal size in C lines (longest first, each into the smallest group)."""
    groups: list[list[DeviceFunction]] = [[] for _ in range(n)]
    sizes = [0] * n
    for f in sorted(functions, key=lambda f: -len(f.lines)):
        k = sizes.index(min(sizes))
        groups[k].append(f)
        sizes[k] += len(f.lines)
    return [g for g in groups if g]


def _capability() -> str:
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    return f"{props.major}{props.minor}"


def _timed_compile(source: str, capability: str) -> tuple[bytes, float]:
    """Relocatable cubin of a source and its seconds (compile thread)."""
    t0 = time.perf_counter()
    return link_cuda.compile_relocatable(
        source, capability, OPTIONS
    ), time.perf_counter() - t0


@dataclass
class _Pending:
    """A program's field compile in flight."""

    chunks: list[Future]  # (image, seconds) per chunk (reused ones included)
    dispatch: Future  # (image, seconds) of the tk_slot_* dispatch
    source: str  # all field sources (runtime_cuda.LINKER finds the templates they call)
    emit_s: float
    n_compiled: int  # functions compiled for this program
    n_reused: int  # functions reused from earlier chunks (REUSE)
    limit: int | None = None  # instructions per function above which blocks were cut


_buffered: dict[
    tuple, Mapping[str, runtime_cuda.CudaKernel]
] = {}  # (dtype, capability) -> loaded kernels for eager fields
_kernels: dict[
    tuple, Future
] = {}  # (dtype, capability) -> (relocatable cubin of kernels_source(), seconds)
_programs: dict[tuple, Future | Mapping[str, runtime_cuda.CudaKernel]] = (
    LRUCache()
)  # (tapes, dtype) -> Future of _Pending, then the kernels
_reused: dict[tuple, tuple[Future, str]] = (
    LRUCache()
)  # REUSE: (function name, dtype) -> (chunk compile, its source)


def _start_field(
    program: IndexedProgram, dtype: torch.dtype, capability: str
) -> _Pending:
    """Emit the field functions and start their chunk compiles (runs in a compile thread, does not wait)."""
    t0 = time.perf_counter()
    n_chunks = CHUNKS or usable_cpus()
    sizes = program.part_sizes(KINDS)
    # no function much larger than a chunk's share; none cut below MIN_CUT (they compile fast anyway)
    limit = FIXED_CUT or (
        max(int(CUT * sum(sizes) / n_chunks), MIN_CUT) if CUT else None
    )
    functions, dispatch_source = program.relocatable_functions(
        KINDS, limit if limit and max(sizes) > limit else None
    )
    emit_s = time.perf_counter() - t0
    pool = runtime_cuda.workers()
    dispatch = pool.submit(
        _timed_compile,
        _typedef(dtype) + emit_cuda.with_functions(emit_cuda.PRELUDE, dispatch_source),
        capability,
    )  # first: small, and every link needs it
    known = {
        f.name: _reused[(f.name, dtype)]
        for f in functions
        if REUSE and (f.name, dtype) in _reused
    }
    todo = [f for f in functions if f.name not in known]
    old = list(
        dict.fromkeys(known.values())
    )  # each reused chunk once (with all its functions)
    chunks, sources = [future for future, _ in old], [source for _, source in old]
    for group in _balanced(todo, n_chunks):
        source = _chunk_source(group, program.n_params, dtype)
        future = pool.submit(_timed_compile, source, capability)
        chunks.append(future)
        sources.append(source)
        if REUSE:
            _reused.update({(f.name, dtype): (future, source) for f in group})
    return _Pending(
        chunks,
        dispatch,
        "\n".join(sources),
        emit_s,
        len(todo),
        len(known),
        limit if limit and max(sizes) > limit else None,
    )


def start_compiles(program: IndexedProgram, dtype: torch.dtype) -> None:
    """Start the mesher kernels' compile (once per process) and the program's field in the compile threads."""
    if link_cuda.link_problem() is not None:  # no nvJitLink: one module (whole_source)
        split = program.prepared[1]
        if split is not None:
            runtime_cuda.start_prologue(split, dtype)
        runtime_cuda.start_module(
            _whole_key(program),
            lambda: whole_source(program),
            GENERIC_KERNELS + FIELD_KERNELS,
            dtype,
        )
        return
    key = (program.tapes, program.options, dtype)
    capability = _capability()
    if key in _programs and (dtype, capability) in _kernels:
        return
    reason = cuda_problem()  # also points torch's NVRTC wrapper to the CUDA headers
    if reason is not None:
        raise RuntimeError(f"cannot compile CUDA kernels: {reason}")
    pool = runtime_cuda.workers()
    split = program.prepared[1]
    if (
        split is not None
    ):  # the prologue (IndexedField.ext) compiles before the chunks, not after them
        runtime_cuda.start_prologue(split, dtype)
    if (dtype, capability) not in _kernels:
        _kernels[(dtype, capability)] = pool.submit(
            _timed_compile, _typedef(dtype) + kernels_source(), capability
        )
    if key not in _programs:
        _programs[key] = pool.submit(_start_field, program, dtype, capability)


def kernels(
    program: IndexedProgram, dtype: torch.dtype
) -> Mapping[str, runtime_cuda.CudaKernel]:
    """All mesher kernels, linked with the program's field (once per program; waits for the started compiles).

    Args:
        program: Indexed program of the bodies.
        dtype: torch.float32 or torch.float64.

    Returns:
        Kernel name -> kernel (for launch_args).
    """
    start_compiles(program, dtype)
    if link_cuda.link_problem() is not None:
        return runtime_cuda.compile_module(
            _whole_key(program),
            lambda: whole_source(program),
            GENERIC_KERNELS + FIELD_KERNELS,
            dtype,
        )
    key = (program.tapes, program.options, dtype)
    entry = _programs[key]
    if not isinstance(entry, Future):
        return entry
    t0 = time.perf_counter()
    try:
        pending: _Pending = entry.result()
        kernel_image, kernel_s = _kernels[(dtype, _capability())].result()
        chunks = [f.result() for f in pending.chunks]
        dispatch, dispatch_s = pending.dispatch.result()
    except BaseException:
        _programs.pop(key, None)
        raise
    t1 = time.perf_counter()
    images = [kernel_image, *(image for image, _ in chunks), dispatch]
    extra = (
        runtime_cuda.LINKER(pending.source) if runtime_cuda.LINKER is not None else None
    )  # template modules
    image = link_cuda.link([*images, *(extra() if extra is not None else [])])
    t2 = time.perf_counter()
    loaded = runtime_cuda.load_kernels(image, list(GENERIC_KERNELS + FIELD_KERNELS))
    _programs[key] = loaded
    last_compile.clear()
    last_compile.update(
        emit_s=pending.emit_s,
        wait_s=t1 - t0,
        link_s=t2 - t1,
        load_s=time.perf_counter() - t2,
        kernels_s=kernel_s,
        chunks=len(chunks),
        compiled=pending.n_compiled,
        reused=pending.n_reused,
        chunk_s=[round(s, 3) for _, s in chunks],
        dispatch_s=dispatch_s,
        limit=pending.limit,
    )
    return loaded


def buffer_kernels(dtype: torch.dtype) -> Mapping[str, runtime_cuda.CudaKernel]:
    """The mesher kernels for an eager field (buffer_kernels.cuh): no field linked in, once per process and dtype.

    Args:
        dtype: torch.float32 or torch.float64.

    Returns:
        Kernel name -> kernel (for launch_args).
    """
    key = (dtype, _capability())
    if key not in _buffered:
        reason = cuda_problem()
        if reason is not None:
            raise RuntimeError(f"cannot compile CUDA kernels: {reason}")
        image, _ = _timed_compile(
            _typedef(dtype) + kernels_source(buffered=True), key[1]
        )
        _buffered[key] = runtime_cuda.load_kernels(
            link_cuda.link([image]), list(GENERIC_KERNELS + BUFFER_KERNELS)
        )
    return _buffered[key]
