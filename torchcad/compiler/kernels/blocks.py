"""Block kernels: one kernel = a few code blocks, each one tape in its own C scope.

Every gradient kernel that recomputes one body (or field) at a time is built here:
- blocked_vjp.build: one field per body, first order (backward of compiler.compile);
- blocked_vjp.build_double: one field per body, double backward (double backward of compiler.compile).

The kernel description (Kernel) is emitter-neutral. Storage is named by Slot ("loc" local array,
"out" output row, "seed" / "gpoint" extra inputs, constants); emit() turns it into CUDA
with the emitter's header, output slots and kernel_source. Two chain builders make the
per-body blocks: reverse_chain (first order) and double_chain (second order). In both, the point
and param adjoints of all blocks add up in one chain (ad.reverse / ad.vjp with point_adjoint_locals
and param_adjoint_locals), bodies run last first.

Kernel objects compare by identity (eq=False): the builders are cached, so a program gets one
object per kernel, and the kernel caches find it in O(1). Equal but not identical kernels just
compile twice.
"""

import itertools
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import cache, partial

import torch
from torch import Tensor

from torchcad.compiler.ad import reverse, vjp
from torchcad.compiler.backends.cuda import emit as emit_cuda
from torchcad.compiler.backends.cuda import link as link_cuda
from torchcad.compiler.backends.cuda import runtime as runtime_cuda
from torchcad.compiler.cache_limits import LRUCache
from torchcad.compiler.ir import Instr, Tape, keep_outputs
from torchcad.compiler.kernels import segments
from torchcad.compiler.passes import Split, split_uniform_blocks
from torchcad.compiler.passes import cse as cse_pass
from torchcad.compiler.toolchain import usable_cpus

# Slot = (kind, index): where a value lives in the kernel. See ref().
Slot = tuple[str, int]
ZERO: Slot = ("const", 0)  # +0
NEG_ZERO: Slot = (
    "const",
    1,
)  # -0: the exact identity of + (-0 + x = x for every x, also -0)
_CONSTS = ("0", "-(scalar_t)0")
POINT_GRADS = ("grad_point0", "grad_point1", "grad_point2")
Moves = tuple[tuple[Slot, Slot], ...]  # (destination, source) pairs


def loc(k: int) -> Slot:
    """Local slot k of the per-thread array."""
    return ("loc", k)


def out(j: int) -> Slot:
    """Output row j of this thread's (point, design)."""
    return ("out", j)


def seed(j: int) -> Slot:
    """Row j of the extra input "seed" [F, B, N] (same layout as out)."""
    return ("seed", j)


def gpoint(a: int) -> Slot:
    """Axis a of the extra input "gpoint" (shape of the points: [N, 3], or [B, N, 3], see emit_cuda.header)."""
    return ("gpoint", a)


def ref(slot: Slot, emitter) -> str:
    """C expression (an lvalue for loc and out) of a slot.

    Args:
        slot: Slot.
        emitter: emit_cuda.

    Returns:
        C expression.
    """
    kind, k = slot
    if kind == "loc":
        return f"loc[{k}]"
    if kind == "out":
        return emitter.output_slot(k)
    if kind == "seed":
        return emitter.output_slot(k).replace("out[", "seed[", 1)
    if kind == "gpoint":
        return f"gpoint[3 * pi + {k}]"
    return _CONSTS[k]


@dataclass(frozen=True)
class Block:
    """One code block: optional guard, loads, the tape in its own scope, stores.

    Attributes:
        tape: Tape; its outputs are exactly the targeted ones (block() keeps only those).
        targets: (output name, slot) pairs: the slot receives the output.
        guard: C condition; the block runs only where it holds. None: always.
        otherwise: Moves run where the guard does not hold.
        loads: Moves before the tape (inside the guard).
        stores: Moves after the tape (inside the guard).
        group: Blocks with one group id pass values in local slots (a segmented body): parts never split them.
            None: a group of its own.
    """

    tape: Tape
    targets: tuple[tuple[str, Slot], ...]
    guard: str | None = None
    otherwise: Moves = ()
    loads: Moves = ()
    stores: Moves = ()
    group: int | None = None


def block(
    tape: Tape,
    targets: dict[str, Slot],
    guard: str | None = None,
    otherwise: Moves = (),
    loads: Moves = (),
    stores: Moves = (),
) -> Block:
    """Block of a tape with only the targeted outputs (dead code removed). See Block."""
    return Block(
        _kept(tape, tuple(targets)),
        tuple(targets.items()),
        guard,
        otherwise,
        loads,
        stores,
    )


@cache
def _kept(tape: Tape, names: tuple[str, ...]) -> Tape:
    """keep_outputs, cached: kernels with equal blocks (two kernels with equal blocks) then share
    identical tape objects, and prepare's cache finds them by identity. Equal but not identical tapes would be
    compared instruction by instruction on every call (measured: +1.5 ms per call, assembly 1M)."""
    return keep_outputs(tape, list(names))


@dataclass(frozen=True, eq=False)
class Kernel:
    """Emitter-neutral block kernel: init moves, blocks in order, final moves.

    Attributes:
        blocks: Code blocks in kernel order.
        n_local: Size of the per-thread local array.
        n_out: Number of output rows.
        extra_inputs: Names of extra scalar_t inputs ("seed", "gpoint", "alive"), passed in this order.
        init: Moves before the first block.
        final: Moves after the last block.
        chained: The blocks pass state to later blocks only through the locals that `final` stores
            (and through output rows). Then the kernel can run as several part kernels in a row, each
            loading those locals from the rows the part before stored them in (see parts). Set by
            blocked_vjp.
    """

    blocks: tuple[Block, ...]
    n_local: int
    n_out: int
    extra_inputs: tuple[str, ...] = ()
    init: Moves = ()
    final: Moves = ()
    chained: bool = False

    @property
    def tapes(self) -> tuple[Tape, ...]:
        """Block tapes in kernel order."""
        return tuple(b.tape for b in self.blocks)


# ---- per-body tapes ----


def field_tapes(tape: Tape) -> tuple[Tape, ...]:
    """One tape per output of a multi-output tape, output renamed "f" (dead code removed).

    Args:
        tape: One output per body or field.

    Returns:
        Tapes with the single output "f", in output order.
    """
    kept = [keep_outputs(tape, [name]) for name, _ in tape.outputs]
    return tuple(Tape(t.instrs, (("f", t.outputs[0][1]),), t.n_params) for t in kept)


def params_read(tape: Tape) -> tuple[int, ...]:
    """Param slots a tape reads, in slot order."""
    return tuple(sorted({ins.imm for ins in tape.instrs if ins.op == "param"}))


def locals_as_params(
    tape: Tape, first_local: int, first_param: int, count: int
) -> Tape:
    """Read local slots first_local .. first_local + count - 1 as param slots first_param .. instead."""

    def moved(ins: Instr) -> Instr:
        if ins.op == "local" and first_local <= ins.imm < first_local + count:
            return Instr("param", (), first_param + ins.imm - first_local)
        return ins

    return Tape(
        tuple(moved(ins) for ins in tape.instrs),
        tape.outputs,
        max(tape.n_params, first_param + count),
    )


@cache
def body_double(
    body: Tape,
    seed_slot: int,
    w: int,
    points: tuple[int, ...],
    params: tuple[int, ...],
    u_param: int,
) -> tuple[Tape, tuple[int, ...]]:
    """Double backward tape of one body: the VJP of its first reverse, adjoints chained.

    The first reverse of output "f" is seeded by loc[seed_slot]. Its outputs (grad_point0..2,
    grad_param0..P-1) are seeded by w: loc[w..w+2] (gradient of d f / d point) and u: param slots
    u_param.. (gradient of d f / d params, per design, so read from the param buffer [params, u]).
    Cached: two kernels built from the same bodies share tape objects (fast kernel cache lookups).

    Args:
        body: Forward tape (output "f").
        seed_slot: Local slot of the first reverse's seed.
        w: First of the 3 local slots of w. Local slots w + 3 .. w + 2 + P are used as names only
            (moved to params), so the caller keeps them free.
        points: 3 local slots of the running d / d point.
        params: Local slot of the running d / d param, per param slot (at least body.n_params).
        u_param: Param slot of u_0.

    Returns:
        (tape, param slots this block adds to). Outputs grad_point0..2, grad_param{j}, grad_local{s}
        (d / d loc[s] for s < w; grad_local{seed_slot} is d / d seed).
    """
    names = [*POINT_GRADS, *(f"grad_param{j}" for j in range(body.n_params))]
    first = keep_outputs(reverse(body, "f", seed_local=seed_slot), names)
    double = vjp(
        first,
        w,
        point_adjoint_locals=points,
        param_adjoint_locals=dict(enumerate(params[: body.n_params])),
    )
    outputs = dict(double.outputs)
    # A param whose output is its running adjoint itself gets nothing from this block (not read,
    # or read only in compares): no target, the running adjoint stays.
    used = tuple(
        j
        for j in range(body.n_params)
        if double.instrs[outputs[f"grad_param{j}"]] != Instr("local", (), params[j])
    )
    return locals_as_params(double, w + 3, u_param, body.n_params), used


# ---- chain builders ----


def reverse_chain(
    bodies: Sequence[Tape],
    seeds: Sequence[int],
    points: tuple[int, ...],
    guards: Sequence[str | None],
    param_row: int | None = None,
    scratch: int = 0,
    segment_slot: int | None = None,
    segment_instrs: int = 0,
) -> list[Block]:
    """First-order blocks, last body first: body i recomputed and reversed, seeded by loc[seeds[i]].

    Point adjoints chain through the 3 local slots `points`. With param_row, param adjoints chain
    through the output rows param_row + slot: each block loads the rows of the params it reads into
    local slots scratch.., adds to them, and stores them back.

    Args:
        bodies: Forward tape per body (output "f").
        seeds: Local slot of each body's seed.
        points: 3 local slots of the running d / d point.
        guards: C condition per body (None: always run).
        param_row: First output row of d / d param, or None (no param gradients).
        scratch: First local slot for the params of one block (with param_row).
        segment_slot: First free local slot. With segment_instrs > 0, a body with more than segment_instrs
            instructions is reversed in segments (segments.segmented_reverse: same bits, several smaller blocks);
            their boundary values use local slots from here on (see n_local).
        segment_instrs: Instructions per segment (n_segments); 0: no segments.

    Returns:
        Blocks in kernel order.
    """
    blocks = []
    for i in reversed(range(len(bodies))):
        held: dict[int, int] = {}
        loads: tuple = ()
        stores: tuple = ()
        if param_row is not None:
            held = {slot: scratch + m for m, slot in enumerate(params_read(bodies[i]))}
            loads = tuple((loc(k), out(param_row + slot)) for slot, k in held.items())
            stores = tuple((out(param_row + slot), loc(k)) for slot, k in held.items())
        cuts = (
            segments.cut_points(bodies[i], n_segments(bodies[i], segment_instrs))
            if segment_slot is not None
            else []
        )
        if cuts and SEGMENT_RULE and not segments_pay(bodies[i], cuts):
            cuts = []
        if cuts and segment_slot is not None:
            seg = segments.segmented_reverse(
                bodies[i], cuts, seeds[i], points, held, segment_slot
            )
            group = [
                block(t, {name: loc(k) for name, k in targets.items()}, guards[i])
                for t, targets in seg.forward + seg.reverse
            ]
            group = [replace(blk, group=i) for blk in group]
            group[0] = replace(group[0], loads=loads)
            group[-1] = replace(group[-1], stores=stores)
            blocks += group
            continue
        tape = reverse(
            bodies[i],
            "f",
            seed_local=seeds[i],
            point_adjoint_locals=points,
            param_adjoint_locals=held,
        )
        targets = {name: loc(k) for name, k in zip(POINT_GRADS, points)}
        targets |= {f"grad_param{slot}": loc(k) for slot, k in held.items()}
        blocks.append(block(tape, targets, guards[i], loads=loads, stores=stores))
    return blocks


SEGMENT_INSTRS = 150  # 0: no segments (SEGMENT_RULE decides per body)


SEGMENT_RULE = True  # segment only where it pays (segments_pay)
SEGMENT_MAX_RATIO = 0.8  # segment if the estimated largest compile unit after the cut <= this x the whole reverse block
CALL_WEIGHT = 100  # compile weight of a template call site (call / call_vjp: an ABI call; fitted on stingray, ~100 statements)
REVERSE_FACTOR = 0.9  # a reverse block: recompute (1) + reverse (~0.9) of its forward code (lidar, stingray, bwb: 1.8-1.9)
# Per (template call in a segment) x (value crossing into it): a call's ~30 arguments come in as boundary values, live
# across the calls (stingray: 10 calls, 199 values in; its piece took 1.1 s vs 0.5 s for the whole VJP). Fitted on stingray.
CALL_CROSS_WEIGHT = 1.25


def _compile_weight(ins) -> int:
    return CALL_WEIGHT if ins.op in ("call", "call_vjp") else segments._code_size(ins)


def segments_pay(body: Tape, cuts: list[int]) -> bool:
    """Estimate from the cut points (no VJP build): does segmenting this body's reverse make its largest compile unit
    at least 1 / SEGMENT_MAX_RATIO times smaller?

    Weights: forward code per segment (template call sites CALL_WEIGHT each). Blocks of the segmented reverse:
    fwd 1 .. K-1 (one segment each), rev K .. 1 (recompute + reverse: (1 + REVERSE_FACTOR) x the segment); grouped into
    linked pieces as `pieces` groups them (about one compile thread's share each, at least one block). Unsegmented: one
    block of (1 + REVERSE_FACTOR) x the body. A segment holding many template calls (stingray: all 20 call sites in one
    piece, 1.1 s vs 0.5 s for the whole unsegmented VJP) does not pay: segments recompute their calls.
    """
    bounds = [0, *cuts, len(body.instrs)]
    seg = [
        sum(_compile_weight(ins) for ins in body.instrs[a:b])
        for a, b in itertools.pairwise(bounds)
    ]
    calls = [
        sum(ins.op == "call" for ins in body.instrs[a:b])
        for a, b in itertools.pairwise(bounds)
    ]
    cross = segments.crossing(body)
    entering = [0] + [
        cross[c] for c in cuts
    ]  # values a segment reads from earlier segments (boundary inputs)
    whole = (1 + REVERSE_FACTOR) * sum(seg)
    rev = [
        (1 + REVERSE_FACTOR) * w + CALL_CROSS_WEIGHT * n * e
        for w, n, e in zip(seg, calls, entering)
    ]
    sizes = seg[:-1] + rev[::-1]
    threads = usable_cpus()
    if not link_parts():
        return (
            max(sizes) <= SEGMENT_MAX_RATIO * whole
        )  # parts: about a block each at best
    share = max(MIN_PART_INSTRS, sum(sizes) / threads)
    n = max(1, min(len(sizes), threads, round(sum(sizes) / share)))
    cut = _balanced(sizes, n, range(1, len(sizes)))
    edges = [0, *cut, len(sizes)]
    largest = max(sum(sizes[a:b]) for a, b in itertools.pairwise(edges))
    return largest <= SEGMENT_MAX_RATIO * whole


def n_segments(body: Tape, segment_instrs: int) -> int:
    """Segments of a body's reverse: one per segment_instrs forward instructions, at most one per compile thread."""
    if segment_instrs <= 0:
        return 1
    return min(usable_cpus(), max(1, len(body.instrs) // segment_instrs))


def block_slots(blk: Block) -> tuple[set[int], set[int]]:
    """(local slots a block uses, local slots it writes): its tape's local reads, its guard, targets and moves."""
    moves = (*blk.loads, *blk.stores, *blk.otherwise)
    written = {
        slot[1]
        for slot in (*(t for _, t in blk.targets), *(dst for dst, _ in moves))
        if slot[0] == "loc"
    }
    used = written | {ins.imm for ins in blk.tape.instrs if ins.op == "local"}
    used |= {src[1] for _, src in moves if src[0] == "loc"}
    used |= {int(k) for k in re.findall(r"loc\[(\d+)\]", blk.guard or "")}
    return used, written


def n_local(blocks: Sequence[Block], at_least: int = 0) -> int:
    """Size of the local array the blocks need: 1 + the highest local slot they read or write (at least at_least)."""
    return max(
        at_least,
        max((k for blk in blocks for k in block_slots(blk)[0]), default=-1) + 1,
    )


def double_chain(
    bodies: Sequence[Tape],
    seeds: Sequence[int],
    w: int,
    points: tuple[int, ...],
    params: tuple[int, ...],
    u_param: int,
    guards: Sequence[str | None],
    seed_targets: Sequence[Slot],
) -> tuple[list[Block], Moves]:
    """Second-order blocks, last body first (body_double per body), and the moves that start their chains.

    Running adjoints start at -0, the exact identity of +: the full double backward tape's first
    contribution is not added to anything, so this keeps its sign of zero. A param that no block adds
    to starts (and stays) at +0, as the full tape's missing adjoint.

    Args:
        bodies: Forward tape per body (output "f").
        seeds: Local slot of each body's first-reverse seed.
        w, points, params, u_param: See body_double.
        guards: C condition per body (None: always run).
        seed_targets: Slot per body that receives d / d its seed.

    Returns:
        (blocks in kernel order, init moves of the point and param chains).
    """
    doubles = [
        body_double(t, s, w, points, params, u_param) for t, s in zip(bodies, seeds)
    ]
    added = {j for _, used in doubles for j in used}
    blocks = []
    for i in reversed(range(len(bodies))):
        tape, used = doubles[i]
        targets = {name: loc(k) for name, k in zip(POINT_GRADS, points)}
        targets |= {f"grad_param{j}": loc(params[j]) for j in used}
        targets[f"grad_local{seeds[i]}"] = seed_targets[i]
        blocks.append(block(tape, targets, guards[i]))
    init = tuple((loc(k), NEG_ZERO) for k in points)
    init += tuple(
        (loc(k), NEG_ZERO if j in added else ZERO) for j, k in enumerate(params)
    )
    return blocks, init


# ---- emission, compile, launch ----


@cache
def prepare(
    tapes: tuple[Tape, ...], cse: bool, hoist: bool
) -> tuple[tuple[Tape, ...], Split | None]:
    """Block tapes of one kernel after CSE, and their uniform split. Call with positional args only
    (functools.cache keys f(t, True, True) and f(t, cse=True, ...) apart).

    Args:
        tapes: Block tapes in kernel order.
        cse: Merge equal instructions inside each block (passes.cse). Blocks stay separate:
            sharing values across blocks would keep them live and undo the checkpointing.
        hoist: Move costly param-only values of all blocks into one prologue (passes.split_uniform_blocks,
            runtime_cuda.HOIST_MIN_COST, runtime_cuda.HOIST_MIN_SAVING).

    Returns:
        (block tapes, split). With a split, the block tapes are its main tapes.
    """
    tapes = tuple(cse_pass(t) if cse else t for t in tapes)
    split = (
        split_uniform_blocks(
            list(tapes), runtime_cuda.HOIST_MIN_COST, runtime_cuda.HOIST_MIN_SAVING
        )
        if hoist
        else None
    )
    return (split.mains if split else tapes), split


def split(kernel: Kernel, cse: bool = True, hoist: bool = True) -> Split | None:
    """Uniform split of a kernel's blocks (see prepare), or None."""
    return prepare(kernel.tapes, cse, hoist)[1]


def hoist_pays(kernel: Kernel, points: Tensor, params: Tensor) -> bool:
    """runtime_cuda.hoist_pays for this kernel's split (a split with item tables pays at any call size)."""
    return runtime_cuda.hoist_pays(points, params, split(kernel, True, True))


def _moves(moves: Moves, emitter, indent: str) -> list[str]:
    return [f"{indent}{ref(dst, emitter)} = {ref(src, emitter)};" for dst, src in moves]


def _block_lines(blk: Block, tape: Tape, emitter) -> list[str]:
    """C lines of one block (tape: its prepared tape)."""
    targets = {name: ref(slot, emitter) for name, slot in blk.targets}
    if blk.guard is None:
        return (
            _moves(blk.loads, emitter, "  ")
            + emitter.block(tape, targets)
            + _moves(blk.stores, emitter, "  ")
        )
    lines = [f"  if ({blk.guard}) {{"] + _moves(blk.loads, emitter, "    ")
    lines += emitter.block(tape, targets, indent="    ") + _moves(
        blk.stores, emitter, "    "
    )
    if blk.otherwise:
        lines += ["  } else {"] + _moves(blk.otherwise, emitter, "    ")
    return lines + ["  }"]


Part = tuple[int, int]  # blocks [first, stop) of a kernel
MIN_PART_INSTRS = 1000  # a part kernel holds at least this many block instructions (NVRTC has a fixed cost per compile)


def emit(
    kernel: Kernel,
    emitter,
    cse: bool = True,
    hoist: bool = True,
    part: Part | None = None,
) -> str:
    """Source of a block kernel, or of one part of it (see parts).

    Args:
        kernel: Kernel.
        emitter: emit_cuda (header, output_slot, block, kernel_source, table_declarations).
        cse, hoist: See prepare. Parts use the split of the whole kernel (one prologue for all parts).
        part: Blocks of a part, or None for all.

    Returns:
        Prelude plus the kernel (CUDA: without the scalar_t typedef).
    """
    first, stop = part or (0, len(kernel.blocks))
    tapes = prepare(kernel.tapes, cse, hoist)[0][first:stop]
    lines = emitter.table_declarations(*tapes) + emitter.header(
        n_local=kernel.n_local, extra_inputs=kernel.extra_inputs
    )
    lines += _moves(_part_init(kernel, first), emitter, "  ")
    for blk, tape in zip(kernel.blocks[first:stop], tapes):
        lines += _block_lines(blk, tape, emitter)
    lines += _moves(kernel.final, emitter, "  ")
    return emitter.kernel_source(lines)


def _part_init(kernel: Kernel, first: int) -> Moves:
    """Init moves of the part that starts at block `first`: the kernel's init for the first part; later parts
    load the chained locals from the rows the part before stored them in (kernel.final), and take the other
    local inits (seeds, inputs) unchanged. Stored and loaded values are exact, so the parts give the bits of
    the whole kernel."""
    if first == 0:
        return kernel.init
    chained = {local for _, local in kernel.final}
    loads = tuple((local, row) for row, local in kernel.final)
    return (
        tuple(
            (dst, src)
            for dst, src in kernel.init
            if dst[0] == "loc" and dst not in chained
        )
        + loads
    )


def _balanced(sizes: Sequence[float], n: int, allowed: Sequence[int]) -> list[int]:
    """Cut positions (block indices from `allowed`) closest to each k / n of the summed sizes."""
    done = list(itertools.accumulate(sizes))  # instructions in blocks 0 .. i
    if n < 2 or not allowed:
        return []
    return sorted(
        {
            min(allowed, key=lambda i: abs(done[i - 1] - done[-1] * k / n))
            for k in range(1, n)
        }
    )


def _sizes(kernel: Kernel, cse: bool, hoist: bool) -> list[int]:
    return [len(tape.instrs) for tape in prepare(kernel.tapes, cse, hoist)[0]]


@cache
def parts(kernel: Kernel, cse: bool, hoist: bool) -> tuple[Part, ...]:
    """Split a chained kernel into part kernels that compile in parallel (call with positional args only).

    Consecutive blocks, about equal in instructions, at most one part per compile thread and at least
    MIN_PART_INSTRS instructions per part, never inside a group (Block.group). A kernel that is not chained
    is one part.

    Args:
        kernel: Kernel.
        cse, hoist: See prepare.

    Returns:
        (first, stop) block ranges in kernel order.
    """
    n_blocks = len(kernel.blocks)
    sizes = _sizes(kernel, cse, hoist)
    n_parts = (
        min(n_blocks, usable_cpus(), max(1, sum(sizes) // MIN_PART_INSTRS))
        if kernel.chained
        else 1
    )
    allowed = [
        i
        for i in range(1, n_blocks)
        if kernel.blocks[i].group is None
        or kernel.blocks[i].group != kernel.blocks[i - 1].group
    ]
    bounds = [0, *_balanced(sizes, n_parts, allowed), n_blocks]
    return tuple(itertools.pairwise(bounds))


@cache
def pieces(kernel: Kernel, part: Part, cse: bool, hoist: bool) -> tuple[Part, ...]:
    """Block ranges of a part that compile as separate modules and link into one kernel (LINK_PARTS), or the
    part itself. A part gets pieces if it is bigger than a compile thread's share of the kernel (a kernel that
    is not chained, or a part that is one big group): at most one piece per that share.

    Args:
        kernel: Kernel.
        part: From parts.
        cse, hoist: See prepare.

    Returns:
        (first, stop) block ranges in kernel order; one range: a plain kernel.
    """
    first, stop = part
    if not link_parts() or stop - first < 2:
        return (part,)
    sizes = _sizes(kernel, cse, hoist)
    share = max(MIN_PART_INSTRS, sum(sizes) / usable_cpus())
    n = min(stop - first, usable_cpus(), round(sum(sizes[first:stop]) / share))
    bounds = [
        first,
        *(first + c for c in _balanced(sizes[first:stop], n, range(1, stop - first))),
        stop,
    ]
    return tuple(itertools.pairwise(bounds))


_compiled: dict[tuple, tuple[runtime_cuda.CudaKernel, ...]] = LRUCache()
LINK_PARTS = True  # parts as linked device functions


def link_parts() -> bool:
    """LINK_PARTS, and nvJitLink is there (link_cuda.link_problem)."""
    return LINK_PARTS and link_cuda.link_problem() is None


def _part_args(kernel: Kernel) -> tuple[str, str]:
    """(parameter list, argument list) of a part function: the kernel's inputs, thread indices, the local array."""
    extra = [f"const scalar_t* {name}" for name in kernel.extra_inputs]
    params = [
        "const scalar_t* points",
        "const scalar_t* params",
        "scalar_t* out",
        "int n_points",
        "int n_params",
        *extra,
        "int i",
        "int b",
        "int pi",
        "scalar_t* __restrict__ loc",
    ]  # loc aliases no input or output: kept in registers
    return ", ".join(params), ", ".join(p.split()[-1].lstrip("*") for p in params)


def emit_part_function(
    kernel: Kernel, cse: bool, hoist: bool, part: Part, j: int
) -> str:
    """CUDA source of part j as the device function tk_part{j} (relocatable module; see linked_sources)."""
    first, stop = part
    tapes = prepare(kernel.tapes, cse, hoist)[0][first:stop]
    params, _ = _part_args(kernel)
    params = params.replace(
        "scalar_t* __restrict__ loc", "scalar_t* __restrict__ loc_io"
    )
    # The part works on its own copy of the slots it uses (constant indices: kept in registers), read at entry and
    # written back at exit; the kernel's local array (local memory) is touched only there.
    slots = [block_slots(blk) for blk in kernel.blocks[first:stop]]
    used, written = (
        sorted(set().union(*(u for u, _ in slots))),
        sorted(set().union(*(w for _, w in slots))),
    )
    lines = emit_cuda.table_declarations(*tapes) + [
        f'extern "C" __device__ void {runtime_cuda._PART}{j}({params}) {{'
    ]
    lines += [f"  scalar_t loc[{kernel.n_local}];"] + [
        f"  loc[{k}] = loc_io[{k}];" for k in used
    ]
    for blk, tape in zip(kernel.blocks[first:stop], tapes):
        lines += _block_lines(blk, tape, emit_cuda)
    lines += [f"  loc_io[{k}] = loc[{k}];" for k in written]
    lines += ["}", f'extern "C" __global__ void {runtime_cuda._PART}{j}_module() {{}}']
    return emit_cuda.with_functions(emit_cuda.PRELUDE, "\n".join(lines) + "\n")


def emit_linked_kernel(kernel: Kernel, part: Part, n_pieces: int) -> str:
    """CUDA source of a part kernel that calls its piece functions tk_part1 .. in order (the part's init and the
    kernel's final moves around them, as emit with part)."""
    params, args = _part_args(kernel)
    lines = [
        f'extern "C" __device__ void {runtime_cuda._PART}{j}({params});'
        for j in range(1, n_pieces + 1)
    ]
    lines += emit_cuda.header(
        n_local=max(1, kernel.n_local), extra_inputs=kernel.extra_inputs
    )
    lines += _moves(_part_init(kernel, part[0]), emit_cuda, "  ")
    lines += [f"  {runtime_cuda._PART}{j}({args});" for j in range(1, n_pieces + 1)]
    lines += _moves(kernel.final, emit_cuda, "  ")
    return emit_cuda.kernel_source(lines)


def linked_sources(kernel: Kernel, part: Part, cse: bool, hoist: bool) -> tuple:
    """Source makers of a linked part kernel: the calling kernel, then one module per piece (runtime_cuda.compile_linked).

    Same blocks, same order, same local slots as the one-module part: the same bits. The pieces compile in
    parallel; each piece copies the slots it uses from the kernel's local array (local memory) and back.
    """
    ps = pieces(kernel, part, cse, hoist)
    makers: list[Callable[[], str]] = [
        lambda: emit_linked_kernel(kernel, part, len(ps))
    ]
    makers += [
        partial(emit_part_function, kernel, cse, hoist, piece, j)
        for j, piece in enumerate(ps, 1)
    ]
    return tuple(makers)


def _start_part(
    kernel: Kernel, part: Part, dtype: torch.dtype, cse: bool, hoist: bool
) -> None:
    """Start the CUDA compile of one part: one module (runtime_cuda.start_compile) or linked pieces
    (runtime_cuda.start_linked)."""
    key = ("blocks", kernel, part, cse, hoist)
    if len(pieces(kernel, part, cse, hoist)) > 1:
        runtime_cuda.start_linked(key, linked_sources(kernel, part, cse, hoist), dtype)
    else:
        runtime_cuda.start_compile(
            key, lambda: emit(kernel, emit_cuda, cse, hoist, part), dtype
        )


def _part_kernel(
    kernel: Kernel, part: Part, dtype: torch.dtype, cse: bool, hoist: bool
) -> runtime_cuda.CudaKernel:
    """The compiled kernel of one part (waits for its compile): runtime_cuda.compile_source or compile_linked."""
    key = ("blocks", kernel, part, cse, hoist)
    if len(pieces(kernel, part, cse, hoist)) > 1:
        return runtime_cuda.compile_linked(
            key, linked_sources(kernel, part, cse, hoist), dtype
        )
    return runtime_cuda.compile_source(
        key, lambda: emit(kernel, emit_cuda, cse, hoist, part), dtype
    )


def start_cuda(
    kernel: Kernel, dtype: torch.dtype, cse: bool = True, hoist: bool = True
) -> None:
    """Start the CUDA compiles of all parts of a kernel (and of its prologue) in the compile threads (returns at once)."""
    for part in parts(kernel, cse, hoist):
        _start_part(kernel, part, dtype, cse, hoist)
    s = split(kernel, cse, hoist) if hoist else None
    if s is not None:
        runtime_cuda.start_prologue(s, dtype)


def ready_cuda(
    kernel: Kernel, dtype: torch.dtype, cse: bool = True, hoist: bool = True
) -> bool:
    """True if every part of a kernel (and its prologue) is compiled: launch does not wait for a compile."""
    if (kernel, "cuda", dtype, cse, hoist) in _compiled:
        return True
    s = split(kernel, cse, hoist) if hoist else None
    return (s is None or runtime_cuda.prologue_ready(s, dtype)) and all(
        runtime_cuda.ready(
            ("blocks", kernel, part, cse, hoist),
            dtype,
            len(pieces(kernel, part, cse, hoist)) > 1,
        )
        for part in parts(kernel, cse, hoist)
    )


def compile_parts(
    kernel: Kernel,
    device: str,
    dtype: torch.dtype,
    cse: bool = True,
    hoist: bool = True,
) -> tuple[runtime_cuda.CudaKernel, ...]:
    """Compiled part kernels, cached. The parts (see parts) compile in parallel.

    Args:
        kernel: Kernel.
        device: "cuda" (the only compiled backend; CPU and MPS run eager).
        dtype: Kernel dtype.
        cse, hoist: See prepare.

    Returns:
        Compiled kernels in launch order, for runtime_cuda.launch_buffer.
    """
    _require_cuda(device)
    key = (kernel, device, dtype, cse, hoist)
    if key not in _compiled:
        start_cuda(kernel, dtype, cse, hoist)
        _compiled[key] = tuple(
            _part_kernel(kernel, part, dtype, cse, hoist)
            for part in parts(kernel, cse, hoist)
        )
    return _compiled[key]


def _require_cuda(device: str) -> None:
    """Raise ValueError for a device other than CUDA (block kernels are CUDA only)."""
    if device != "cuda":
        raise ValueError(
            f"block kernels run on CUDA only, got device {device!r} (CPU and MPS run eager TorchCAD)"
        )


def compile(
    kernel: Kernel,
    device: str,
    dtype: torch.dtype,
    cse: bool = True,
    hoist: bool = True,
) -> runtime_cuda.CudaKernel:
    """The whole kernel compiled as one (for kernels that are not chained: their only part). See compile_parts."""
    _require_cuda(device)
    return _part_kernel(kernel, (0, len(kernel.blocks)), dtype, cse, hoist)


def main_params(
    kernel: Kernel, params: Tensor, cse: bool = True, hoist: bool = True
) -> Tensor:
    """Param buffer of the kernel: params plus the uniform values (prologue kernel), or params without a split."""
    s = split(kernel, cse, hoist) if hoist else None
    return params if s is None else runtime_cuda.uniform_params(s, params)


def launch(
    kernel: Kernel,
    points: Tensor,
    params: Tensor,
    extra_inputs: tuple[Tensor, ...] = (),
    cse: bool = True,
    hoist: bool = True,
) -> Tensor:
    """Run a block kernel on the CUDA device of points, prologue first if it has a split.

    Args:
        kernel: Kernel.
        points: [N, 3] or [B, N, 3] points.
        params: [B, P] param buffer (the source params; main_params adds the uniform values).
        extra_inputs: Tensors in the order of kernel.extra_inputs.
        cse, hoist: See prepare. The caller decides if the prologue pays (hoist_pays).

    Returns:
        [kernel.n_out, B, N] output rows.
    """
    compiled = compile_parts(kernel, points.device.type, points.dtype, cse, hoist)
    main = main_params(kernel, params, cse, hoist)
    out = None
    for (
        part
    ) in compiled:  # in a row on one stream: each part reads what the one before stored
        out = runtime_cuda.launch_buffer(
            part, kernel.n_out, points, main, extra_inputs=extra_inputs, out=out
        )
    assert out is not None, "a kernel has at least one part"
    return out
