"""Automatic loop detection in the frontend (macro-op step 2): aten.min.dim over repeated items -> loop instruction.

The frontend first lowers the min.dim input as usual: one tape value per item
(e.g. one capsule distance per cable segment). This module then "re-rolls" the
items: it walks the K expression trees (cones) of the item values in parallel.
Per position (role) in the tree, the K instructions are
- the same instruction for every item: a body arg (an outer value, e.g. a point
  coordinate), or a body const if it is a const,
- consts with different values: a table column (e.g. segment ends in baked mode),
- the same op with the same imm: part of the body, recurse into its args,
- anything else: the items do not repeat.
Items repeat in runs of consecutive items; each run of at least MIN_ITEMS items
becomes one loop, shorter runs stay unrolled. The runs are combined in item order
with min_first, which gives the same value and the same first-index winner as the
unrolled min_first chain (also with NaN).

The body keeps the op order of the first item, so it has the same instructions in
the same order as the unrolled tape (forward bits equal). The unrolled
instructions stay in the builder; lower_fn's keep_outputs removes them.

Params mode: an item value that depends on params (e.g. per-design cable
segment ends) is not a const, so its tree is walked further and becomes part of
the body: the body recomputes it per item and per thread from param args and
param-free consts (table columns). Items whose trees read different params
(e.g. another spline span) start a new run.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np
from torch.fx import Node

from torchcad.compiler.frontend import lower as frontend
from torchcad.compiler.ir import Instr, TapeBuilder, keep_outputs
from torchcad.compiler.macros.loop import Loop, emit_loop, inline

MIN_ITEMS = 8  # shorter runs of repeated items stay unrolled

Role = tuple[int, ...]  # one instruction per item of a run


@dataclass(frozen=True)
class _Rolled:
    """What roll() knows about a loop: its args and the body value of each role (for payloads)."""

    loop: Loop
    args: tuple[int, ...]
    body: TapeBuilder
    values: dict[Role, int]


# Builder -> loop instruction -> _Rolled (payload lookups by gather on the loop's winner).
_rolled: "WeakKeyDictionary[TapeBuilder, dict[int, _Rolled]]" = WeakKeyDictionary()


@contextmanager
def unrolled() -> Iterator[None]:
    """Turn loop detection off inside the with block (e.g. to benchmark the unrolled tape)."""
    global MIN_ITEMS
    saved, MIN_ITEMS = MIN_ITEMS, 1 << 62
    try:
        yield
    finally:
        MIN_ITEMS = saved


def min_dim(
    b: TapeBuilder, node: Node, x: np.ndarray, dim: int, keepdim: bool = False
) -> tuple[np.ndarray, np.ndarray | None]:
    """Rule for aten.min.dim: loops over repeated items, else the unrolled min_first chain.

    Args:
        b: Builder of the outer tape.
        node: The min.dim node (traced shapes).
        x: Lowered input.
        dim: Reduced dim (not the point dim).
        keepdim: Keep the reduced dim with size 1.

    Returns:
        (values, indices). indices holds `winner` values if every element is one loop, else None.
    """
    has_points = frontend.N_TRACE in frontend._traced_shape(node)
    if not has_points or x.shape[dim] < MIN_ITEMS:
        return frontend._reduce_first("min_first")(b, node, x, dim, keepdim)
    parts: list[Any] = frontend._parts(node, x, dim)  # object arrays of tape values
    values = np.empty(parts[0].shape, dtype=object)
    winners = np.empty(parts[0].shape, dtype=object)
    for e in np.ndindex(parts[0].shape):
        values[e], winners[e] = reduce_items(b, [part[e] for part in parts])
    if keepdim:
        values, winners = np.expand_dims(values, dim), np.expand_dims(winners, dim)
    return values, (winners if all(w is not None for w in winners.flat) else None)


def reduce_items(b: TapeBuilder, items: list[int]) -> tuple[int, int | None]:
    """min_first over item values in item order, with one loop per run of repeated items.

    Args:
        b: Builder that holds the item values.
        items: Tape value per item.

    Returns:
        (reduced value, winner value or None). The winner is set only if one loop covers all items.
    """
    value = None
    loops = []
    for start, end in runs(b.instrs, items):
        rolled = roll(b, items[start:end]) if end - start >= MIN_ITEMS else None
        if rolled is not None:
            loops.append(rolled)
            parts = [rolled]
        else:
            parts = items[start:end]
        for part in parts:
            value = part if value is None else b.emit("min_first", value, part)
    assert value is not None, "reduce_items needs at least one item"
    winner = b.emit("winner", value) if len(loops) == 1 and value == loops[0] else None
    return value, winner


def runs(instrs: list[Instr], items: list[int]) -> list[tuple[int, int]]:
    """Split items into runs [start, end) whose trees have the same structure as the run's first item."""
    found = []
    start = 0
    while start < len(items):
        end = start + 1
        while end < len(items) and same_structure(
            instrs, items[start], items[end], set()
        ):
            end += 1
        found.append((start, end))
        start = end
    return found


def same_structure(
    instrs: list[Instr], x: int, y: int, seen: set[tuple[int, int]]
) -> bool:
    """True if the trees of x and y can share one loop body (same rules as roll).

    Args:
        instrs: Tape instructions.
        x, y: Values to compare.
        seen: Pairs already found equal in structure (DAG memo).

    Returns:
        True if they match.
    """
    if x == y or (x, y) in seen:
        return True
    a, c = instrs[x], instrs[y]
    if a.op == "const" and c.op == "const":
        return True
    if not _same_op(a, c):
        return False
    seen.add((x, y))
    return all(same_structure(instrs, u, v, seen) for u, v in zip(a.args, c.args))


def _same_op(a: Instr, c: Instr) -> bool:
    """Same compute op with the same imm and arity (input ops only match if identical)."""
    return (
        a.op == c.op
        and a.imm == c.imm
        and len(a.args) == len(c.args)
        and a.op not in ("point", "param", "local", "const")
    )


@dataclass
class _Roles:
    """Roles of a run, classified (see module docstring)."""

    args: list[Role]
    columns: list[Role]
    consts: list[Role]
    ops: list[Role]


def _classify(instrs: list[Instr], root: Role) -> _Roles | None:
    """Walk the item trees from root; None if they do not repeat."""
    roles = _Roles([], [], [], [])
    seen: set[Role] = set()
    stack = [root]
    while stack:
        role = stack.pop()
        if role in seen:
            continue
        seen.add(role)
        first = instrs[role[0]]
        if all(k == role[0] for k in role):
            (roles.consts if first.op == "const" else roles.args).append(role)
        elif all(instrs[k].op == "const" for k in role):
            roles.columns.append(role)
        elif all(_same_op(first, instrs[k]) for k in role):
            roles.ops.append(role)
            stack += [
                tuple(instrs[k].args[a] for k in role) for a in range(len(first.args))
            ]
        else:
            return None
    for group in (roles.args, roles.columns, roles.ops):
        group.sort()  # first item's tape order: same op order as the unrolled tape
    return roles


def roll(b: TapeBuilder, items: list[int]) -> int | None:
    """Emit one loop for a run of repeated items.

    Args:
        b: Builder that holds the item values.
        items: Tape value per item of the run.

    Returns:
        Index of the loop instruction, or None if the items do not repeat or have no table column.
    """
    roles = _classify(b.instrs, tuple(items))
    if roles is None or not roles.columns:
        return None
    body = TapeBuilder()
    value: dict[Role, int] = {}
    for slot, role in enumerate(roles.args + roles.columns):
        value[role] = body.emit("local", imm=slot)
    for role in roles.consts:
        value[role] = body.const(b.instrs[role[0]].imm)
    for role in roles.ops:
        ins = b.instrs[role[0]]
        args = (
            value[tuple(b.instrs[k].args[a] for k in role)]
            for a in range(len(ins.args))
        )
        value[role] = body.emit(ins.op, *args, imm=ins.imm)
    body.output("f", value[tuple(items)])
    table = tuple(
        float(b.instrs[role[i]].imm)
        for i in range(len(items))
        for role in roles.columns
    )
    loop = Loop(body.build(), len(roles.args), len(roles.columns), table)
    loop.validate()
    loop_args = [role[0] for role in roles.args]
    k = emit_loop(b, loop, loop_args)
    _rolled.setdefault(b, {})[k] = _Rolled(loop, tuple(loop_args), body, value)
    return k


def payload(b: TapeBuilder, winner: int, options: list[int]) -> int | None:
    """Value of options[winner] when the options are the per-item values of one role of the winner's loop.

    Recomputes that role at the winning row: the body ops that give it, inlined with the
    row's table entries (table_at). Same ops in the same order, so the same bits as the
    unrolled value (e.g. the seed t_k of the argmin over CST curve samples).

    Args:
        b: Builder that holds the loop.
        winner: A winner instruction.
        options: One value per item, in item order.

    Returns:
        The payload value, or None if winner is not a loop winner or the options are no role of its body.
    """
    ins = b.instrs[winner]
    rolled = _rolled.get(b, {}).get(ins.args[0]) if ins.op == "winner" else None
    if rolled is None or tuple(options) not in rolled.values:
        return None
    body = TapeBuilder.from_tape(rolled.body.build())
    body.output("payload", rolled.values[tuple(options)])
    tape = keep_outputs(body.build(), ["payload"])
    columns = [
        b.emit("table_at", winner, imm=(rolled.loop, c))
        for c in range(rolled.loop.width)
    ]
    new = inline(b.emit, tape, list(rolled.args) + columns)
    return new[dict(tape.outputs)["payload"]]
