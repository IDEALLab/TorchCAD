"""Tape-to-tape passes that run on a finished tape, right before codegen.

They do not change any value: the new tape gives the same bits as the old one.
- cse: merge equal instructions.
- split_uniform: move values that depend on params only into a per-design prologue,
  and loop body values that depend on params and the item only into per-design item tables.
"""

from dataclasses import dataclass, replace

from torchcad.compiler.ir import Instr, Tape, keep_outputs
from torchcad.compiler.macros.loop import Loop
from torchcad.compiler.ops import INPUT_OPS, OPS, Imm


def _imm_key(imm: Imm) -> object:
    """Immediate as a dict key that keeps -0.0 and 0.0 apart (they compare equal in Python)."""
    return imm.hex() if isinstance(imm, float) else imm


def cse(tape: Tape) -> Tape:
    """Common subexpression elimination: merge instructions with the same op, args and immediate.

    Ops are pure, so two such instructions always give the same bits, and the
    merged tape gives the same values as the source tape. Run it after AD only:
    reverse() on a merged tape sums the adjoints of the merged uses before the
    backward rule ((g1 + g2) * b, not g1 * b + g2 * b), and the gradient bits
    would differ from eager autograd. Argument order is kept (no commutative
    matching), so add(a, b) and add(b, a) stay two instructions.

    Args:
        tape: Source tape.

    Returns:
        Tape with the first of each group of equal instructions; outputs keep
        their names and order.
    """
    seen: dict[tuple, int] = {}
    new_index: list[int] = []
    instrs: list[Instr] = []
    for ins in tape.instrs:
        merged = Instr(ins.op, tuple(new_index[a] for a in ins.args), ins.imm)
        key = (merged.op, merged.args, _imm_key(merged.imm))
        if key not in seen:
            seen[key] = len(instrs)
            instrs.append(merged)
        new_index.append(seen[key])
    out = Tape(
        tuple(instrs),
        tuple((name, new_index[k]) for name, k in tape.outputs),
        tape.n_params,
    )
    out.validate()
    return out


# ---- uniform split: param-only values once per design ----

CONST, UNIFORM, VARYING = 0, 1, 2  # what an instruction depends on (see dependence)


def dependence(tape: Tape, local_kinds: list[int] | None = None) -> list[int]:
    """Per instruction: CONST (consts only), UNIFORM (params, no point or local) or VARYING.

    A loop, winner or table_at takes the class of its args: a loop body reads only its
    args and the constant item table.

    Args:
        tape: Tape to classify.
        local_kinds: Class per local slot (for a loop body); None: every local is VARYING.

    Returns:
        Class per instruction.
    """
    kind: list[int] = []
    for ins in tape.instrs:
        if ins.op == "local" and local_kinds is not None:
            kind.append(local_kinds[ins.imm])
        elif ins.op in ("point", "local"):
            kind.append(VARYING)
        elif ins.op == "param":
            kind.append(UNIFORM)
        else:
            kind.append(max((kind[a] for a in ins.args), default=CONST))
    return kind


# Cost of one op per point, in rough SASS instructions. Ops not listed cost 1.
OP_COST = {
    "div": 10,
    "reciprocal": 10,
    "sqrt": 10,
    "exp": 20,
    "log": 20,
    "sin": 20,
    "cos": 20,
    "tan": 20,
    "atan2": 40,
    "pow": 40,
    "norm2": 10,
    "norm3": 10,
}
# Always moved: a loop is many body runs, and winner / table_at must stay next to their loop.
ALWAYS_MOVE = ("loop", "winner", "table_at")


def op_cost(ins: Instr) -> int:
    """Cost of one instruction per point: OP_COST; 0 for inputs; items x body cost for a loop; 20 per logsumexp arg."""
    if ins.op in INPUT_OPS:
        return 0
    cost = OPS[ins.op].cost
    if cost is not None:
        return cost(ins)
    if ins.op == "loop":
        return ins.imm.n_items * tape_cost(ins.imm.body)
    if ins.op.startswith("logsumexp"):
        return 20 * len(ins.args)
    return OP_COST.get(ins.op, 1)


def tape_cost(tape: Tape) -> int:
    """Cost of running a tape once (one point), the sum of op_cost."""
    return sum(op_cost(ins) for ins in tape.instrs)


def recompute_cost(tape: Tape, kind: list[int], cap: int) -> list[int]:
    """Per instruction: cost of recomputing it from params in the main kernel, capped at cap.

    Sum of op_cost over the param-only instructions it needs, as a tree (a value used twice
    counts twice). Params, consts and point-dependent instructions cost 0; ALWAYS_MOVE ops cost cap.
    """
    cost: list[int] = []
    for ins, k in zip(tape.instrs, kind):
        if k != UNIFORM:
            cost.append(0)
        elif ins.op in ALWAYS_MOVE:
            cost.append(cap)
        else:
            cost.append(min(cap, op_cost(ins) + sum(cost[a] for a in ins.args)))
    return cost


def _hoisted(tape: Tape, kind: list[int], min_cost: int) -> list[int]:
    """Param-only compute instructions that move to the prologue, in tape order.

    Candidates are the UNIFORM instructions that a VARYING instruction or an output reads.
    A candidate moves if its recompute cost is at least min_cost. Otherwise it stays in the
    main tape, and its own param-only args become candidates. Inputs (params, locals) never move.
    """
    cost = recompute_cost(tape, kind, min_cost)
    needed = {k for _, k in tape.outputs}
    for ins, k in zip(tape.instrs, kind):
        if k == VARYING:
            needed.update(ins.args)
    moved = []
    for k in reversed(range(len(tape.instrs))):
        if k not in needed or kind[k] != UNIFORM or tape.instrs[k].op in INPUT_OPS:
            continue
        if cost[k] >= min_cost:
            moved.append(k)
        else:
            needed.update(tape.instrs[k].args)
    return moved[::-1]


def _loop_hoisted(loop: Loop, arg_kinds: list[int], min_cost: int) -> list[int]:
    """Body instructions of a loop that move to a per-design item table, in body order.

    Same rule as _hoisted, with the item columns UNIFORM and each arg slot of its outer class:
    a body value moves if it depends on params or item columns but not on a point-dependent arg,
    a point-dependent body value (or the output) reads it, and recomputing it costs at least min_cost.

    Args:
        loop: The loop (instruction imm).
        arg_kinds: Class of each outer arg (dependence of the outer tape).
        min_cost: See split_uniform_blocks.

    Returns:
        Body instruction indices.
    """
    kind = dependence(loop.body, list(arg_kinds) + [UNIFORM] * loop.width)
    return _hoisted(loop.body, kind, min_cost)


def _loops_hoisted(tape: Tape, kind: list[int], min_cost: int) -> dict[int, list[int]]:
    """Per point-dependent loop instruction with body values to hoist: those body instructions (_loop_hoisted).

    Only loops of the tape itself; loops inside loop or iterate bodies are left as they are.
    """
    plans = {}
    for k, ins in enumerate(tape.instrs):
        if ins.op == "loop" and kind[k] == VARYING and not ins.imm.n_hoisted:
            hoisted = _loop_hoisted(ins.imm, [kind[a] for a in ins.args], min_cost)
            if hoisted:
                plans[k] = hoisted
    return plans


def _fill_body(loop: Loop, hoisted: list[int]) -> Tape:
    """The hoisted part of a loop body: same local slots, outputs "h0".."h{W-1}" (hoisted values in order)."""
    names = [f"h{c}" for c in range(len(hoisted))]
    return keep_outputs(
        Tape(loop.body.instrs, tuple(zip(names, hoisted)), loop.body.n_params), names
    )


def _main_loop(loop: Loop, hoisted: list[int], base: int) -> Loop:
    """The loop of a main tape: hoisted body value c becomes local slot n_args + width + c, read from
    the per-design item table at param slot base + item * len(hoisted) + c."""
    first = loop.n_args + loop.width
    slot = {k: first + c for c, k in enumerate(hoisted)}
    instrs = tuple(
        Instr("local", (), slot[k]) if k in slot else ins
        for k, ins in enumerate(loop.body.instrs)
    )
    body = keep_outputs(
        Tape(instrs, loop.body.outputs, loop.body.n_params),
        [name for name, _ in loop.body.outputs],
    )
    return replace(loop, body=body, n_hoisted=len(hoisted), hoisted_base=base)


def _args_read(body: Tape, n_args: int) -> set[int]:
    """Arg slots (local slots below n_args) that a loop body or fill body reads."""
    return {ins.imm for ins in body.instrs if ins.op == "local" and ins.imm < n_args}


@dataclass(frozen=True)
class ItemTable:
    """Per-design table of a loop's hoisted body values, filled by the prologue kernel.

    For item i and column c the prologue runs body (local slots: the loop's args, then the
    item's table row) and writes output "h{c}" to ext[b, base + i * width + c].

    Attributes:
        loop: Source loop (item table, n_args, width, n_items).
        body: Fill tape (see _fill_body).
        args: Per arg slot of the loop: ext slot that holds its value, None if body does not read it.
        base: ext slot of item 0, column 0.
    """

    loop: Loop
    body: Tape
    args: tuple[int | None, ...]
    base: int

    @property
    def width(self) -> int:
        """Columns per item (hoisted values)."""
        return len(self.body.outputs)

    @property
    def size(self) -> int:
        """Slots of the table: items x width."""
        return self.loop.n_items * self.width


@dataclass(frozen=True)
class Region:
    """Per-design region of one instruction (Op.region), filled by the prologue kernel.

    Attributes:
        op: Op of the instruction.
        imm: Its imm before the split.
        args: ext slot of each arg the region needs (Op.region's positions, in order).
        base: First ext slot of the region.
        size: Slots of the region.
    """

    op: str
    imm: object
    args: tuple[int, ...]
    base: int
    size: int


@dataclass(frozen=True)
class Split:
    """A kernel split into a per-design prologue and per-point main tapes.

    The prologue kernel fills ext[b] = (params, uniform values, item tables), a [B, n_ext] buffer
    that the main kernels read as their param buffer.

    Attributes:
        prologue: Reads params only (slots 0..n_params-1). Output "uniform{j}" is uniform value j (ext slot n_params + j).
        mains: One tape per source tape. They read param slots 0..n_params-1 as before, uniform
            values from slots n_params + j, and hoisted loop body values from the item tables.
        n_params: Width P of the source param buffer.
        tables: Per-design item tables of loops (after the uniform values).
    """

    prologue: Tape
    mains: tuple[Tape, ...]
    n_params: int
    tables: tuple[ItemTable, ...] = ()
    regions: tuple[Region, ...] = ()

    @property
    def main(self) -> Tape:
        """The main tape of a single-tape split (split_uniform)."""
        return self.mains[0]

    @property
    def n_uniform(self) -> int:
        """Number of uniform values (prologue outputs)."""
        return len(self.prologue.outputs)

    @property
    def n_ext(self) -> int:
        """Width of the main kernels' param buffer: params, uniform values, item tables."""
        return (
            self.n_params
            + self.n_uniform
            + sum(t.size for t in self.tables)
            + sum(r.size for r in self.regions)
        )


def split_uniform_blocks(
    tapes: list[Tape], min_cost: int = 1, min_saving: float = 0.0
) -> Split | None:
    """Move the param-only values of several tapes (code blocks of one kernel) into one prologue.

    A value is moved if it depends on params but not on the point or a local, and a
    point-dependent instruction or an output reads it. Values that depend on consts
    only stay (NVRTC folds them). The prologue keeps the source instructions and
    their order, so every value has the same bits as before.
    Loops: body values of a point-dependent loop that depend on params and the item only
    move into a per-design item table (_loop_hoisted); the outer args they read become
    prologue outputs too (if not a param or a moved value already).

    Args:
        tapes: Tapes that share one [B, P] param buffer.
        min_cost: Move a value only if recomputing it costs at least this much (recompute_cost);
            1 moves every param-only value.
        min_saving: Split only if the main tapes cost at least this fraction less per point than
            the source tapes (tape_cost); 0 splits whenever a value moves.

    Returns:
        Split, or None if there is nothing to move (no param-only value, no tape reads
        the point or a local, or the saving is below min_saving).
    """
    kinds = [dependence(t) for t in tapes]
    if not any(VARYING in kind for kind in kinds):
        return None
    moved = [_hoisted(t, kind, min_cost) for t, kind in zip(tapes, kinds)]
    loops = [_loops_hoisted(t, kind, min_cost) for t, kind in zip(tapes, kinds)]
    fills = [
        {k: _fill_body(t.instrs[k].imm, h) for k, h in lp.items()}
        for t, lp in zip(tapes, loops)
    ]
    regions = [_regions(t, kind) for t, kind in zip(tapes, kinds)]
    exported = []  # per tape: outer values a fill body or region reads that are not in ext yet (not a param, not moved)
    for t, fill, m, rp in zip(tapes, fills, moved, regions):
        read = {
            t.instrs[k].args[s]
            for k, body in fill.items()
            for s in _args_read(body, t.instrs[k].imm.n_args)
        }
        read |= {
            t.instrs[k].args[s] for k, (positions, _) in rp.items() for s in positions
        }
        exported.append(sorted(a for a in read - set(m) if t.instrs[a].op != "param"))
    if not any(moved) and not any(exported) and not any(loops) and not any(regions):
        return None
    n_params = max(t.n_params for t in tapes)
    prologue, uniform_index, ext_slots = _shared_prologue(
        tapes, moved, exported, n_params
    )
    tables: list[ItemTable] = []
    base = n_params + len(uniform_index)
    filled: list[Region] = []
    placed: dict[
        tuple, int
    ] = {}  # equal item table or region (same source, same arg slots) -> its base: filled once
    new_instrs: list[list[Instr]] = []
    for tape, m, lp, fill, rp, slots in zip(
        tapes, moved, loops, fills, regions, ext_slots
    ):
        moved_set = set(m)
        instrs = [
            Instr("param", (), slots[k]) if k in moved_set else ins
            for k, ins in enumerate(tape.instrs)
        ]
        ext_slot = dict(slots)  # value -> ext slot (moved and exported values, params)
        ext_slot |= {
            k: ins.imm for k, ins in enumerate(tape.instrs) if ins.op == "param"
        }
        for k, hoisted in lp.items():
            loop, args = tape.instrs[k].imm, tape.instrs[k].args
            read = _args_read(fill[k], loop.n_args)
            arg_slots = tuple(
                ext_slot[a] if s in read else None for s, a in enumerate(args)
            )
            key = ("loop", loop, tuple(hoisted), arg_slots)
            if key not in placed:
                placed[key] = base
                tables.append(ItemTable(loop, fill[k], arg_slots, base))
                base += tables[-1].size
            instrs[k] = Instr("loop", args, _main_loop(loop, hoisted, placed[key]))
        for k, (positions, size) in rp.items():
            ins = tape.instrs[k]
            region_slots = tuple(ext_slot[ins.args[s]] for s in positions)
            region_key = ("region", ins.op, _imm_key(ins.imm), region_slots)
            if region_key not in placed:
                placed[region_key] = base
                filled.append(Region(ins.op, ins.imm, region_slots, base, size))
                base += size
            instrs[k] = Instr(ins.op, ins.args, (ins.imm, placed[region_key]))
        new_instrs.append(instrs)
    n_ext = base
    mains = [
        keep_outputs(
            Tape(tuple(instrs), tape.outputs, n_ext), [name for name, _ in tape.outputs]
        )
        for tape, instrs in zip(tapes, new_instrs)
    ]
    if sum(map(tape_cost, mains)) > (1 - min_saving) * sum(map(tape_cost, tapes)):
        return None
    outputs = tuple(
        (f"uniform{j}", k)
        for k, j in sorted(uniform_index.items(), key=lambda item: item[1])
    )
    pro = Tape(tuple(prologue), outputs, n_params)
    pro.validate()
    return Split(pro, tuple(mains), n_params, tuple(tables), tuple(filled))


def _shared_prologue(
    tapes: list[Tape], moved: list[list[int]], exported: list[list[int]], n_params: int
) -> tuple[list[Instr], dict[int, int], list[dict[int, int]]]:
    """Prologue instructions of the moved and exported values of all tapes, each distinct value once.

    Equal instructions (same op, args and immediate, as in cse) are emitted once, and an equal value
    of several tapes gets one ext slot: blocks built from one body (value, gradient, bound) then read
    one copy of each param-only value. Ops are pure, so the shared value has the bits of every copy.

    Args:
        tapes: Source tapes.
        moved: Per tape: values that move (_hoisted).
        exported: Per tape: outer values that a loop fill body or a region reads (not params, not moved).
        n_params: Width P of the source param buffer.

    Returns:
        (prologue instructions, prologue instruction -> uniform index j (ext slot n_params + j),
        per tape: source value -> ext slot of each of its moved and exported values).
    """
    instrs: list[Instr] = []
    seen: dict[tuple, int] = {}
    uniform_index: dict[int, int] = {}
    slots: list[dict[int, int]] = []
    for tape, m, e in zip(tapes, moved, exported):
        names = [f"u{j}" for j in range(len(m) + len(e))]
        part = keep_outputs(
            Tape(tape.instrs, tuple(zip(names, m + e)), tape.n_params), names
        )
        new_index: list[int] = []
        for ins in part.instrs:
            merged = Instr(ins.op, tuple(new_index[a] for a in ins.args), ins.imm)
            key = (merged.op, merged.args, _imm_key(merged.imm))
            if key not in seen:
                seen[key] = len(instrs)
                instrs.append(merged)
            new_index.append(seen[key])
        tape_slots = {}
        for (_, k), source in zip(part.outputs, m + e):
            tape_slots[source] = n_params + uniform_index.setdefault(
                new_index[k], len(uniform_index)
            )
        slots.append(tape_slots)
    return instrs, uniform_index, slots


def _regions(tape: Tape, kind: list[int]) -> dict[int, tuple[tuple[int, ...], int]]:
    """Point-dependent instructions with a per-design region (Op.region) whose region args are all param-only."""
    plans = {}
    for k, ins in enumerate(tape.instrs):
        hook = OPS[ins.op].region
        plan = hook(ins) if hook is not None and kind[k] == VARYING else None
        if plan is not None and all(kind[ins.args[s]] != VARYING for s in plan[0]):
            plans[k] = plan
    return plans


def split_uniform(
    tape: Tape, min_cost: int = 1, min_saving: float = 0.0
) -> Split | None:
    """Split one tape into a per-design prologue and a per-point main tape (see split_uniform_blocks).

    Args:
        tape: Source tape.
        min_cost, min_saving: See split_uniform_blocks.

    Returns:
        Split with one main tape, or None if there is nothing to move.
    """
    return split_uniform_blocks([tape], min_cost, min_saving)
