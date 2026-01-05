"""Marked fixed-count loops (torchcad.utils.iteration.fixed_iterations): one traced step -> one iterate instruction.

While the compiler traces, a fixed_iterations loop records its step once, between the ops
torchcad::iterate_begin(carries) and torchcad::iterate_end(new carries, n_steps). lower_fn lowers the
step as usual, with one opaque placeholder per carry element (a local instruction, so no rule sees a
known value through it). At iterate_end the step's instructions are taken off the builder and become
the body of an iterate instruction (macros/iterate.py), built by iterate_detect.iterate_of from a
plan, without unrolling the trace.

If the step does not form a valid loop (a carry passed through unchanged, two carries with the same
initial value, ...), or rolling is off (iterate_detect.unrolled), the step is re-emitted n_steps
times instead: the tape the unrolled trace would give.
"""

import operator
from dataclasses import dataclass, field

import numpy as np
from torch.fx import Node

from torchcad.compiler.frontend import iterate_detect
from torchcad.compiler.ir import Instr, TapeBuilder
from torchcad.compiler.macros.iterate import emit_iterate
from torchcad.compiler.ops import INPUT_OPS

BEGIN_OP = "torchcad.iterate_begin.default"
END_OP = "torchcad.iterate_end.default"


def is_carry(node: Node) -> bool:
    """A carry taken from a marker's output list (getitem). It gets no view ids (lower._split_views): in the
    unrolled trace the step reads the carry value itself."""
    if node.target is not operator.getitem:
        return False
    source = node.args[0]
    return isinstance(source, Node) and str(source.target) in (BEGIN_OP, END_OP)


@dataclass
class Region:
    """A marked step being lowered.

    Attributes:
        first: Index of the step's first instruction in the builder.
        inits: Outer value of each carry element (flat, carry by carry).
        placeholders: Placeholder instruction of each carry element (same order).
        nodes: Graph nodes lowered inside the step.
    """

    first: int
    inits: list[int]
    placeholders: list[int]
    nodes: list[Node] = field(default_factory=list)


def begin(b: TapeBuilder, carries: list[np.ndarray]) -> tuple[Region, list[np.ndarray]]:
    """Start a region: a placeholder per carry element.

    Args:
        b: Builder.
        carries: Lowered carries (iterate_begin's arg).

    Returns:
        (region, lowered values of iterate_begin's outputs: the placeholders, shaped like the carries).
    """
    region = Region(len(b.instrs), [], [])
    out = []
    for carry in carries:
        values = np.empty(carry.shape, dtype=object)
        for pos in np.ndindex(carry.shape):
            region.inits.append(int(carry[pos]))
            # A unique negative slot: input ops are merged by value, and no rule reads a value through a local.
            region.placeholders.append(b.emit("local", imm=-1 - len(b.instrs)))
            values[pos] = region.placeholders[-1]
        out.append(values)
    return region, out


def end(
    b: TapeBuilder, region: Region, node: Node, outputs: list[np.ndarray], n_steps: int
) -> list[np.ndarray]:
    """Close a region: replace the step's instructions by an iterate (or by n_steps copies of the step).

    Args:
        b: Builder.
        region: From begin.
        node: The iterate_end node.
        outputs: Lowered new carries (iterate_end's first arg), shaped like the carries.
        n_steps: Number of steps.

    Returns:
        Lowered values of iterate_end's outputs: the carries after n_steps steps.
    """
    inside = set(region.nodes)
    for n in region.nodes:
        if any(user not in inside and user is not node for user in n.users):
            raise NotImplementedError(
                f"a value of a marked loop step is read after the loop (node {n.name})"
            )
        if n.op == "call_function" and str(n.target).startswith("torchcad.check"):
            raise NotImplementedError(
                f"param check inside a marked loop step (node {n.name})"
            )
    new = [int(k) for out in outputs for k in out.flat]
    if len(new) != len(region.inits):
        raise NotImplementedError("a marked loop step changes the shape of its carries")
    plan = _plan(b, region, new, n_steps) if iterate_detect.ENABLED else None
    if plan is None:
        last = _unroll(b, region, new, n_steps)
    else:
        last = _emit_loop(b, region, new, plan)
    flat = iter(last)
    return [
        np.array([next(flat) for _ in range(out.size)], dtype=object).reshape(out.shape)
        for out in outputs
    ]


def _compute(b: TapeBuilder, region: Region) -> list[int]:
    """Compute instructions of the step, in order (placeholders and other input ops left out)."""
    return [
        k for k in range(region.first, len(b.instrs)) if b.instrs[k].op not in INPUT_OPS
    ]


def _plan(
    b: TapeBuilder, region: Region, new: list[int], n_steps: int
) -> iterate_detect.Plan | None:
    """The step as an iterate_detect plan (start 0, period = the step), or None if it is no valid loop."""
    compute = _compute(b, region)
    position = {k: p for p, k in enumerate(compute)}
    if any(k not in position for k in new):
        return None  # a carry passed through
    carried = [position[k] for k in new]  # position of each carry's new value
    if len(set(carried)) != len(carried) or len(set(region.inits)) != len(region.inits):
        return None  # two carries with one new value, or with one initial value
    carry_of = dict(zip(region.placeholders, carried))
    slots: list[tuple[tuple[str, int], ...]] = []
    for k in compute:
        row: list[tuple[str, int]] = []
        for a in b.instrs[k].args:
            if a in carry_of:
                row.append(("carry", carry_of[a]))
            elif a in position:
                row.append(("internal", position[a]))
            else:
                row.append(("invariant", a))
        slots.append(tuple(row))
    invariants = {x for row in slots for kind, x in row if kind == "invariant"}
    if invariants & set(region.inits):
        return (
            None  # an outer value passed twice (iterate's reverse needs distinct args)
        )
    carries = tuple(sorted(carried))
    inits = tuple(region.inits[carried.index(c)] for c in carries)
    return iterate_detect.Plan(
        0, len(compute), n_steps, tuple(slots), carries, inits, carries
    )


def _emit_loop(
    b: TapeBuilder, region: Region, new: list[int], plan: iterate_detect.Plan
) -> list[int]:
    """Replace the step by an iterate instruction. Returns the outer value of each carry after the loop."""
    compute = _compute(b, region)
    try:
        it, invariants = iterate_detect.iterate_of(b.instrs, compute, plan)
    except ValueError:  # e.g. a carry the step never reads
        return _unroll(b, region, new, plan.steps)
    removed = b.truncate(region.first)
    # Points and params first emitted inside the step are emitted again outside it.
    invariants = [
        _emit_again(b, removed[x - region.first]) if x >= region.first else x
        for x in invariants
    ]
    outs = emit_iterate(b, it, list(plan.inits), invariants)
    position = {k: p for p, k in enumerate(compute)}
    return [outs[plan.carries.index(position[k])] for k in new]


def _unroll(b: TapeBuilder, region: Region, new: list[int], n_steps: int) -> list[int]:
    """Replace the step by n_steps copies of it. Returns the outer value of each carry after the last copy."""
    removed = b.truncate(region.first)
    carries = list(region.inits)
    for _ in range(n_steps):
        value = dict(zip(region.placeholders, carries))
        for k, ins in enumerate(removed, region.first):
            if k not in value:
                value[k] = b.emit(
                    ins.op, *(value.get(a, a) for a in ins.args), imm=ins.imm
                )
        carries = [value.get(k, k) for k in new]
    return carries


def _emit_again(b: TapeBuilder, ins: Instr) -> int:
    """An input op (point, param) of the step, emitted outside it."""
    return b.emit(ins.op, imm=ins.imm)
