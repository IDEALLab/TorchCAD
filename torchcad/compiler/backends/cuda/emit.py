"""CUDA emitter: prints one C line per tape instruction.

Kernel layout: one thread per (point, design). grid.y = number of designs.
Output buffer is [n_outputs, B, N]. Points are [N, 3] shared by all designs, or
[B, N, 3] per design (per_design = 1: the header moves the points pointer, and the
"gpoint" extra input's, to design b's rows). A kernel is a header, one or more code
blocks (one tape each, in its own C scope) and a footer.
"""

import hashlib
import math
import re
import struct
from pathlib import Path

from torchcad.compiler.ir import Instr, Tape
from torchcad.compiler.macros.loop import Loop, loops_in, table_name
from torchcad.compiler.ops import OPS
from torchcad.compiler.passes import Split
from torchcad.compiler.passes import cse as cse_pass

KERNEL_NAME = "tape_kernel"
PRELUDE = (Path(__file__).parent / "prelude.cuh").read_text()


def _literal(value: float) -> str:
    """Exact C literal. The cast rounds like torch.tensor(value, dtype=float32).
    inf and nan have no hex literal in C: they are written as their double bit pattern."""
    value = float(value)
    if math.isinf(value) or math.isnan(value):
        bits = struct.unpack("<Q", struct.pack("<d", value))[0]
        return f"(scalar_t)__longlong_as_double({bits:#x}ULL)"
    return f"(scalar_t)({value.hex()})"


def _expr(ins: Instr) -> str:
    """C expression for one instruction."""
    if ins.op == "point":
        return f"points[3 * pi + {ins.imm}]"
    if ins.op == "param":
        return f"params[b * n_params + {ins.imm}]"
    if ins.op == "local":
        return f"loc[{ins.imm}]"
    if ins.op == "const":
        return _literal(ins.imm)
    if ins.op == "winner":
        return f"(scalar_t)w{ins.args[0]}"
    if ins.op == "iter_out":
        return f"v{ins.args[0]}_o{ins.imm}"
    if ins.op == "table_at":
        loop, column = ins.imm
        return f"{table_name(loop)}[(int)v{ins.args[0]} * {loop.width} + {column}]"
    args = [f"v{a}" for a in ins.args]
    if ins.imm is not None:
        args.append(_literal(ins.imm))
    return f"{OPS[ins.op].c_fn}({', '.join(args)})"


def output_slot(j: int) -> str:
    """C lvalue of kernel output j for this thread's point pi (see header)."""
    return f"out[({j} * gridDim.y + b) * n_points + pi]"


def header(
    n_local: int = 0,
    extra_inputs: tuple[str, ...] = (),
    max_registers: int | None = None,
) -> list[str]:
    """Kernel signature, thread index, point index pi, design b's points, and the per-thread local array.

    Args:
        n_local: Size of the per-thread local array loc.
        extra_inputs: Names of extra const scalar_t* inputs, after n_params in the signature (then int per_design).
        max_registers: Registers per thread (__maxnreg__, as --maxrregcount for this kernel), or None (the
            compiler's choice). Set by runtime_cuda.forward_source for runtime_cuda.REGISTER_CAP.

    Returns:
        C lines.
    """
    extra = "".join(f", const scalar_t* {name}" for name in extra_inputs)
    bound = "" if max_registers is None else f"__maxnreg__({max_registers}) "
    lines = [
        f'extern "C" __global__ void {bound}{KERNEL_NAME}(',
        f"    const scalar_t* points, const scalar_t* params, scalar_t* out, int n_points, int n_params{extra},",
        "    int per_design) {",
        "  int i = blockIdx.x * blockDim.x + threadIdx.x;",
        "  int b = blockIdx.y;",
        "  if (i >= n_points) return;",
        "  int pi = i;",
        "  if (per_design) points += (size_t)b * n_points * 3;",
    ]
    if "gpoint" in extra_inputs:  # same layout as points
        lines.append("  if (per_design) gpoint += (size_t)b * n_points * 3;")
    if n_local:
        lines.append(f"  scalar_t loc[{n_local}];")
    return lines


def block(tape: Tape, targets: dict[str, str], indent: str = "  ") -> list[str]:
    """Code block that runs a tape in its own scope and assigns chosen outputs.

    Args:
        tape: Tape to run.
        targets: Output name -> C lvalue that receives it.
        indent: Indent of the braces.

    Returns:
        C lines.
    """
    lines = [indent + "{"]
    for k in range(len(tape.instrs)):
        lines += instr_lines(tape, k, indent + "  ")
    for name, k in tape.outputs:
        if name in targets:
            lines.append(f"{indent}  {targets[name]} = v{k};")
    lines.append(indent + "}")
    return lines


def instr_lines(tape: Tape, k: int, indent: str) -> list[str]:
    """C code for instruction k of a tape: one line, or a real for loop for loop / iterate / iterate_grad.

    Args:
        tape: Tape that holds the instruction.
        k: Instruction index.
        indent: Indent of the lines.

    Returns:
        C lines that define v{k} (and w{k} or v{k}_o{j} for loops).
    """
    ins = tape.instrs[k]
    c_lines = OPS[ins.op].c_lines
    if c_lines is not None:
        return c_lines(tape, k, indent)
    if ins.op == "loop":
        return _loop_lines(k, ins, indent)
    if ins.op in ("iterate", "iterate_grad"):
        from torchcad.compiler.macros import iterate  # iterate imports this module

        return iterate.c_lines(tape, k, indent)
    return [f"{indent}scalar_t v{k} = {_expr(ins)};"]


def _item_loop_open(
    loop: Loop,
    arg_values: list[str | None],
    indent: str,
    first: str = "0",
    step: str = "1",
) -> list[str]:
    """Opening lines of a real for loop over the items of a loop: local array, args, `for`, the item's columns.

    Local slots as in the loop body: args, table columns, then the per-design item columns
    (loop.n_hoisted > 0 in main tapes of passes.split_uniform: read from the param buffer).
    The indices are compile-time constants, so NVRTC keeps the array in registers.
    Close with _item_loop_close.

    Args:
        loop: The loop.
        arg_values: C expression per arg slot (None: not read, not set).
        indent: Indent of the lines.
        first, step: Items first, first + step, ... (the prologue strides items over threads).

    Returns:
        C lines; the item index is `it`.
    """
    n_in = loop.n_args + loop.width + loop.n_hoisted
    lines = [indent + "{", f"{indent}  scalar_t loc[{n_in}];"]
    lines += [
        f"{indent}  loc[{j}] = {value};"
        for j, value in enumerate(arg_values)
        if value is not None
    ]
    lines += [
        f"{indent}  #pragma unroll 1",
        f"{indent}  for (int it = {first}; it < {loop.n_items}; it += {step}) {{",
    ]
    lines += [
        f"{indent}    loc[{loop.n_args + c}] = {table_name(loop)}[it * {loop.width} + {c}];"
        for c in range(loop.width)
    ]
    first_hoisted = loop.n_args + loop.width
    lines += [
        f"{indent}    loc[{first_hoisted + c}] = params[b * n_params + {loop.hoisted_base} + it * {loop.n_hoisted} + {c}];"
        for c in range(loop.n_hoisted)
    ]
    return lines


def _item_loop_close(indent: str) -> list[str]:
    """Closing lines of _item_loop_open."""
    return [f"{indent}  }}", indent + "}"]


def _loop_lines(k: int, ins: Instr, indent: str) -> list[str]:
    """A real for loop for loop instruction k: value v{k}, winning item index w{k}.

    The body runs in its own scope (its v-names shadow the outer ones).
    """
    lines = [f"{indent}scalar_t v{k} = 0; int w{k} = 0;"]
    lines += _item_loop_open(ins.imm, [f"v{a}" for a in ins.args], indent)
    lines.append(f"{indent}    scalar_t f;")
    lines += block(ins.imm.body, {"f": "f"}, indent + "    ")
    # Same rule as tk_min_first(best, f): keep the best if it is NaN or <= f.
    lines.append(
        f"{indent}    if (it == 0 || !(v{k} != v{k} || v{k} <= f)) {{ v{k} = f; w{k} = it; }}"
    )
    return lines + _item_loop_close(indent)


def declare_tables(loops: list[Loop], qualifier: str) -> list[str]:
    """File-scope constant arrays for the item tables of these loops (each table once).

    Args:
        loops: Loops of one kernel.
        qualifier: Storage of the arrays (TABLE_STORAGE, or "__constant__").

    Returns:
        C lines.
    """
    lines = []
    for name, loop in {table_name(loop): loop for loop in loops}.items():
        values = ", ".join(_literal(v) for v in loop.table)
        lines.append(f"{qualifier} scalar_t {name}[{len(loop.table)}] = {{{values}}};")
    return lines


# Item tables live in global memory (read-only, cached), not in __constant__: every relocatable module keeps its own
# static copy, and nvJitLink caps the constant data of a linked program at 64 KB (stingray_uav with the 2D seed
# loops: 74 KB). All threads of a warp read the same item, so a load is one cached transaction either way.
TABLE_STORAGE = "static __device__ const"


def table_declarations(*tapes: Tape) -> list[str]:
    """File-scope arrays (TABLE_STORAGE) for the item tables of the loops of all tapes of one kernel (each table once)."""
    return declare_tables(
        [loop for tape in tapes for loop in loops_in(tape)], TABLE_STORAGE
    )


def kernel_source(lines: list[str]) -> str:
    """Prelude, the body functions the kernel calls, kernel body lines, closing brace."""
    return with_functions(PRELUDE, "\n".join(lines + ["}"]) + "\n")


# ---- iterate bodies as functions (all backends) ----
# An iterate body (forward step and its reverse) is emitted once per kernel as a function (TK_FN: noinline
# on CUDA and CPU) and called from every iterate with that body. Its constants are arguments, so bodies that
# differ only in their constants share one function. NVRTC then compiles each distinct body once, not once
# per loop (stingray_uav: 32 iterates, few distinct bodies). Same values as the inline block: the args are
# the same locals and the same rounded literals. Loop bodies (min over items) stay inline: they are small
# and run once per item, so a call per item costs runtime (measured +15 to +30% on the warm forward).

FUNCTION_PREFIX = "tk_fn_"
_FUNCTION_NAME = re.compile(
    r"tk_(?:fn|tpl)_[0-9a-f]{16}(?:_vjp)?(?:_main|_pre)?"
)  # body functions; template declarations (templates)
_INLINE_ONLY = {
    "loop",
    "iterate",
    "iterate_grad",
    "iter_out",
    "winner",
    "table_at",
}  # read names of the outer scope
_functions: dict[
    str, str
] = {}  # name -> definition, for every body emitted in this process


def body_lines(tape: Tape, targets: dict[str, str], indent: str) -> list[str]:
    """Code that runs an iterate body and assigns the targeted outputs: a call of its function (see above).

    A body with a nested loop or an item table read stays an inline block.

    Args:
        tape: Body tape (reads local slots and constants).
        targets: Output name -> C lvalue.
        indent: Indent of the lines.

    Returns:
        C lines; they read the caller's local array loc.
    """
    if any(ins.op in _INLINE_ONLY for ins in tape.instrs):
        return block(tape, targets, indent)
    slots = sorted({ins.imm for ins in tape.instrs if ins.op == "local"})
    outputs = [(name, k) for name, k in tape.outputs if name in targets]
    name = _body_function(tape, slots, [k for _, k in outputs])
    args = [f"loc[{s}]" for s in slots] + [
        _literal(ins.imm) for ins in tape.instrs if ins.op == "const"
    ]
    lines = [indent + "{", f"{indent}  {name}_r r = {name}({', '.join(args)});"]
    lines += [
        f"{indent}  {targets[out]} = r.o{j};" for j, (out, _) in enumerate(outputs)
    ]
    return lines + [indent + "}"]


def _body_function(tape: Tape, slots: list[int], outputs: list[int]) -> str:
    """Name of the function of a body (defined on first use): args l{slot} per local slot, then c{j} per constant."""
    params = [f"scalar_t l{s}" for s in slots]
    lines = []
    for k, ins in enumerate(tape.instrs):
        if ins.op == "local":
            expr = f"l{ins.imm}"
        elif ins.op == "const":
            expr = f"c{len(params) - len(slots)}"
            params.append(f"scalar_t {expr}")
        else:
            expr = _expr(ins)
        lines.append(f"  scalar_t v{k} = {expr};")
    fields = " ".join(f"scalar_t o{j};" for j in range(len(outputs)))
    stores = " ".join(f"r.o{j} = v{k};" for j, k in enumerate(outputs))
    text = "\n".join(
        [
            f"struct @_r {{ {fields} }};",
            f"TK_FN @_r @({', '.join(params)}) {{",
            *lines,
            f"  @_r r; {stores} return r;",
            "}",
        ]
    )
    name = FUNCTION_PREFIX + hashlib.sha1(text.encode()).hexdigest()[:16]
    _functions.setdefault(name, text.replace("@", name))
    return name


def with_functions(prelude: str, code: str) -> str:
    """Kernel source: prelude, then the definitions of the body functions that code calls, then code.

    Args:
        prelude: Backend prelude (defines TK_FN).
        code: Tables and kernel text.

    Returns:
        Source text.
    """
    names = sorted(set(_FUNCTION_NAME.findall(code)))
    return "\n".join([prelude, *(_functions[name] for name in names), code])


def emit(tape: Tape, max_registers: int | None = None) -> str:
    """CUDA source for a tape, without the scalar_t typedef.

    Args:
        tape: Tape to compile.
        max_registers: Registers per thread of the kernel (see header; runtime_cuda.REGISTER_CAP), or None.

    Returns:
        Prelude plus one __global__ kernel named KERNEL_NAME.
    """
    targets = {name: output_slot(j) for j, (name, _) in enumerate(tape.outputs)}
    return kernel_source(
        table_declarations(tape)
        + header(max_registers=max_registers)
        + block(tape, targets)
    )


# ---- prologue kernel (passes.Split): one row ext[b] per design ----


def prologue_loops(split: Split) -> list[Loop]:
    """Loops whose item tables a prologue kernel reads (prologue tape, item tables, fill bodies)."""
    return loops_in(split.prologue) + [
        loop for t in split.tables for loop in (t.loop, *loops_in(t.body))
    ]


def _ext(split: Split, slot: str | int) -> str:
    """C lvalue of slot `slot` in design b's row of the [B, n_ext] prologue output buffer ext."""
    return f"ext[b * {split.n_ext} + {slot}]"


def prologue_uniform_lines(split: Split, indent: str) -> list[str]:
    """Prologue part 1 for design b: copy the P params into ext[b], then compute the uniform values."""
    lines = [
        f"{indent}for (int s = 0; s < n_params; ++s) {_ext(split, 's')} = params[b * n_params + s];"
    ]
    targets = {
        name: _ext(split, split.n_params + j)
        for j, (name, _) in enumerate(split.prologue.outputs)
    }
    return lines + block(cse_pass(split.prologue), targets, indent)


def prologue_region_lines(split: Split, indent: str) -> list[str]:
    """Prologue part 1b for design b: fill the per-design regions (Op.region_lines), all threads of the design's block
    (after the uniform values and a barrier; a region's own item tables are strided over the threads)."""
    lines = []
    for r in split.regions:
        region_lines = OPS[r.op].region_lines
        assert region_lines is not None, f"{r.op} has a region but no region_lines"
        lines += region_lines(
            r, lambda slot: _ext(split, slot), f"&{_ext(split, r.base)}", indent
        )
    return lines


def prologue_table_lines(
    split: Split, indent: str, first: str = "0", step: str = "1"
) -> list[str]:
    """Prologue part 2 for design b: fill the item tables. Reads the args from ext[b], so it runs after part 1.

    Args:
        split: The split.
        indent: Indent of the lines.
        first, step: Items this thread fills (all: "0", "1"; strided over a thread group: thread index, group size).

    Returns:
        C lines.
    """
    lines = []
    for t in split.tables:
        args = [None if s is None else _ext(split, s) for s in t.args]
        lines += _item_loop_open(t.loop, args, indent, first, step)
        targets = {
            f"h{c}": _ext(split, f"{t.base} + it * {t.width} + {c}")
            for c in range(t.width)
        }
        lines += block(t.body, targets, indent + "    ") + _item_loop_close(indent)
    return lines


def emit_prologue(split: Split) -> str:
    """CUDA source of the prologue kernel of a split, without the scalar_t typedef.

    One thread block per design b (grid.x = B). Thread 0 copies the design's params and computes
    the uniform values; after a barrier all threads of the block fill the item tables (items
    strided over the threads). Result: ext[b] = (params[b], uniform values, item tables), the
    [B, n_ext] buffer that the main kernels read as their param buffer.

    Args:
        split: From passes.split_uniform or split_uniform_blocks.

    Returns:
        Prelude plus one __global__ kernel named KERNEL_NAME(params, ext, n_designs, n_params).
    """
    lines = [
        f'extern "C" __global__ void {KERNEL_NAME}(const scalar_t* params, scalar_t* ext, int n_designs, int n_params) {{',
        "  int b = blockIdx.x;",
        "  if (threadIdx.x == 0) {",
        *prologue_uniform_lines(split, "    "),
        "  }",
        "  __syncthreads();",
        *prologue_region_lines(split, "  "),
        *prologue_table_lines(split, "  ", "threadIdx.x", "blockDim.x"),
    ]
    return kernel_source(declare_tables(prologue_loops(split), "__constant__") + lines)
