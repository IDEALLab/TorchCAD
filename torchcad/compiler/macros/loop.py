"""Loops over items (macro-op step 1): one tape instruction runs a body tape K times and reduces.

A loop instruction is Instr("loop", args, imm=Loop). The body is a normal Tape
with output "f". It reads only local slots and consts:
- slots 0 .. n_args-1: the loop's args (outer values, e.g. point coordinates, radius),
- slots n_args .. n_args+width-1: the columns of the current row of the item table.
The item table is a constant [K, width] array (per item, the same for every thread
and design). Params enter the body as args, so per-design values are computed
in the body, per thread (user decision 2026-11-02).
Codegen only (passes.split_uniform): body values that depend on params
and the item only are computed once per (design, item) by the prologue kernel into a
per-design item table in the param buffer. The main tape's loop then has n_hoisted > 0
and its body reads them from local slots n_args + width + c.

Reduce: "min_first" (hard min, the first index wins at ties, NaN counts as the min),
the same rule and order as an unrolled chain of min_first, so the value has the same bits.

Reverse AD is winner-only: the backward of a loop recomputes the body at the
winning row and inlines its reverse into the outer tape (no loop in the backward).
Deviation from eager: eager also backpropagates the losing items with a zero
adjoint. That adds exact zeros (no change), except (1) 0 * inf = NaN in a losing
item gives NaN in eager, a finite value here, and (2) the sign of a zero gradient
can differ when all terms are zero.

Forward mode is winner-only too: the tangent of a loop is the body's tangent at
the winning row (torch min(dim) forward AD gathers the tangent at the index, so
this matches eager, without the zero-adjoint caveats above).
"""

import hashlib
from dataclasses import dataclass
from functools import cache

import torch
from torch import Tensor

from torchcad.compiler import interp
from torchcad.compiler.ad import forward, reverse
from torchcad.compiler.ir import Instr, Tape, TapeBuilder, keep_outputs
from torchcad.compiler.ops import Emit

REDUCES = ("min_first",)


@dataclass(frozen=True)
class Loop:
    """A loop over K items: reduce over i of body(args, table row i).

    Attributes:
        body: Tape with output "f"; reads local slots (args, then item columns) and consts only.
        n_args: Number of args the loop instruction passes to the body.
        width: Number of table columns per item.
        table: K * width constants, row-major (row i = item i).
        reduce: Reduction over the items; only "min_first" for now.
        n_hoisted: Number of per-design item columns (0 = none). Item i, column c is read
            from the param buffer at slot hoisted_base + i * n_hoisted + c into local slot
            n_args + width + c. Only in main tapes of passes.split_uniform (no AD on them).
        hoisted_base: Param slot of item 0, column 0 of the per-design item table.
    """

    body: Tape
    n_args: int
    width: int
    table: tuple[float, ...]
    reduce: str = "min_first"
    n_hoisted: int = 0
    hoisted_base: int = 0

    @property
    def n_items(self) -> int:
        """Number of items K."""
        return len(self.table) // self.width

    def validate(self) -> None:
        """Raise ValueError if the loop is malformed."""
        if self.reduce not in REDUCES:
            raise ValueError(f"unknown reduce {self.reduce!r}")
        if self.width < 1 or len(self.table) % self.width or not self.table:
            raise ValueError(
                f"table of {len(self.table)} values does not split into rows of {self.width}"
            )
        if "f" not in dict(self.body.outputs):
            raise ValueError("loop body needs an output 'f'")
        for ins in self.body.instrs:
            if ins.op in ("point", "param"):
                raise ValueError(f"loop body reads {ins.op}: pass it as an arg")
            if (
                ins.op == "local"
                and not 0 <= ins.imm < self.n_args + self.width + self.n_hoisted
            ):
                raise ValueError(
                    f"loop body reads local slot {ins.imm} outside [0, {self.n_args + self.width + self.n_hoisted})"
                )


def make_loop(body: Tape, n_args: int, rows: Tensor) -> Loop:
    """Loop over the rows of a table.

    Args:
        body: Body tape (see Loop).
        n_args: Number of args.
        rows: [K, width] item table. Its values are kept exactly (as Python floats).

    Returns:
        Validated Loop.
    """
    loop = Loop(
        body, n_args, rows.shape[1], tuple(rows.detach().double().flatten().tolist())
    )
    loop.validate()
    return loop


def emit_loop(b: TapeBuilder, loop: Loop, args: list[int]) -> int:
    """Append a loop instruction.

    Args:
        b: Builder of the outer tape.
        loop: The loop.
        args: Outer values for the body's arg slots, in slot order.

    Returns:
        Index of the loop instruction (its value is the reduced body output).
    """
    if len(args) != loop.n_args:
        raise ValueError(f"loop takes {loop.n_args} args, got {len(args)}")
    return b.emit("loop", *args, imm=loop)


@cache
def table_name(loop: Loop) -> str:
    """C name of the loop's table. Content hash: equal tables share one array."""
    digest = hashlib.sha1(",".join(v.hex() for v in loop.table).encode()).hexdigest()
    return f"tk_table_{digest[:16]}"


def loops_in(tape: Tape) -> list[Loop]:
    """Loops used by a tape (loop and table_at instructions, also inside bodies), first use first."""
    found: dict[Loop, None] = {}
    for ins in tape.instrs:
        if ins.op == "loop":
            for inner in loops_in(ins.imm.body):
                found.setdefault(inner)
            found.setdefault(ins.imm)
        elif ins.op == "table_at":
            found.setdefault(ins.imm[0])
        elif ins.op in ("iterate", "iterate_grad"):
            for inner in loops_in(ins.imm.body):
                found.setdefault(inner)
    return list(found)


# ---- reference interpretation ----


def run(
    loop: Loop, args: list[Tensor], points: Tensor, params: Tensor
) -> tuple[Tensor, Tensor]:
    """Evaluate a loop with eager torch: one interpreter run of the body per item.

    Args:
        loop: The loop.
        args: Values of the loop's args (broadcastable to [B, N]).
        points: [N, 3] or [B, N, 3] points (sets N, device and dtype).
        params: [B, P] param buffer (sets B).

    Returns:
        (reduced value, index of the winning item as a float), both [B, N].
    """
    table = torch.tensor(loop.table, dtype=points.dtype, device=points.device).view(
        loop.n_items, loop.width
    )
    best = winner = None
    for i in range(loop.n_items):
        first = loop.hoisted_base + i * loop.n_hoisted
        hoisted = [
            params[:, first + c].unsqueeze(1) for c in range(loop.n_hoisted)
        ]  # [B, 1] each
        f = interp.run(
            loop.body, points, params, local=list(args) + list(table[i]) + hoisted
        )["f"]
        if best is None or winner is None:
            best, winner = f, torch.zeros_like(f)
            continue
        keep = best.isnan() | (best <= f)  # same rule as ops._min_first
        best = torch.where(keep, best, f)
        winner = torch.where(keep, winner, torch.full_like(winner, i))
    assert best is not None and winner is not None, "a loop has at least one item"
    return best, winner


def inline(emit: Emit, tape: Tape, inputs: list[int]) -> list[int]:
    """Copy a tape's instructions into another tape, local slot s replaced by inputs[s].

    Args:
        emit: Emit function of the target builder.
        tape: Tape to copy (e.g. a loop body or its reverse).
        inputs: Target value per local slot.

    Returns:
        Target index of each instruction of the tape.
    """
    new: list[int] = []
    for ins in tape.instrs:
        if ins.op == "local":
            new.append(inputs[ins.imm])
        else:
            new.append(emit(ins.op, *(new[a] for a in ins.args), imm=ins.imm))
    return new


# ---- reverse AD ----


@cache
def body_grad(loop: Loop) -> Tape:
    """Reverse of the body, seeded by local slot n_args + width. Outputs "grad_local{j}" for the args it reads."""
    if loop.n_hoisted:
        raise ValueError(
            "loop with a per-design item table (a main tape of passes.split_uniform) has no AD"
        )
    grad = reverse(loop.body, "f", seed_local=loop.n_args + loop.width)
    names = [
        name
        for name, _ in grad.outputs
        if name.startswith("grad_local") and int(name[10:]) < loop.n_args
    ]
    return keep_outputs(grad, names)


def vjp(
    emit: Emit, args: tuple[int, ...], loop: Loop, out: int, g: int
) -> tuple[int | None, ...]:
    """Backward of a loop, winner only: recompute the body at the winning row and inline its reverse.

    Args:
        emit: Emit function of the builder of the gradient tape.
        args: The loop's args.
        loop: The loop (instruction imm).
        out: The loop instruction.
        g: Adjoint of the loop's value.

    Returns:
        Adjoint per arg (None if the body does not read it).
    """
    grad = body_grad(loop)
    winner = emit("winner", out)
    items = [emit("table_at", winner, imm=(loop, c)) for c in range(loop.width)]
    new = inline(emit, grad, list(args) + items + [g])
    outputs = dict(grad.outputs)
    return tuple(
        new[outputs[f"grad_local{j}"]] if f"grad_local{j}" in outputs else None
        for j in range(loop.n_args)
    )


# ---- forward AD ----


@cache
def body_tangent(loop: Loop, has_tangent: tuple[bool, ...]) -> Tape:
    """Tangent of the body in one direction. Output "tangent0_f".

    Args:
        loop: The loop.
        has_tangent: Per arg: True if the arg has a tangent. The tangents of these args
            are read from local slots n_args + width + 0, 1, ... (in arg order).

    Returns:
        Body tangent tape.
    """
    with_tangent = [j for j in range(loop.n_args) if has_tangent[j]]
    first = loop.n_args + loop.width
    seed = {
        Instr("local", imm=j): Instr("local", imm=first + i)
        for i, j in enumerate(with_tangent)
    }
    return keep_outputs(forward(loop.body, [seed]), ["tangent0_f"])


def jvp(
    emit: Emit,
    args: tuple[int, ...],
    loop: Loop,
    out: int,
    tangents: tuple[int | None, ...],
) -> int | None:
    """Tangent of a loop, winner only: inline the body's tangent at the winning row.

    Args:
        emit: Emit function of the builder of the forward-mode tape.
        args: The loop's args.
        loop: The loop (instruction imm).
        out: The loop instruction.
        tangents: Tangent per arg (None = zero).

    Returns:
        Tangent of the loop's value.
    """
    tangent = body_tangent(loop, tuple(t is not None for t in tangents))
    winner = emit("winner", out)
    items = [emit("table_at", winner, imm=(loop, c)) for c in range(loop.width)]
    new = inline(
        emit, tangent, list(args) + items + [t for t in tangents if t is not None]
    )
    return new[dict(tangent.outputs)["tangent0_f"]]
