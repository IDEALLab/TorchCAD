"""Contraction ops with torch CUDA's fma order: dot{k} (one bmm output) and cross (one linalg_cross component).

Measured against eager torch (torch 2.14, CUDA 13, RTX 4090):
- bmm: cuBLAS sums sum_i a_i b_i as an fma chain in i order: acc = a_0 * b_0, then
  acc = fma(a_i, b_i, acc). fp64: for B = 1, and for batched calls (B >= 2) with M >= 64.
  fp32: for batched calls with M >= 64, and for large M with B = 1 (M = 1M). Batched calls
  with M < 64 sum in other orders; fp32 with B = 1 and M = 7 .. 20000 takes a kernel
  without fma (plain sum in order), M = 1 and M = 4099 other orders. So eager bits
  depend on the number of points; the tape copies the fma chain.
- The backward of bmm w.r.t. self (grad @ mat2^T, K = number of columns) is the same fma chain.
- linalg_cross: component c = fma(a[c+1], b[c+2], -(a[c+2] * b[c+1])), fp32 and fp64.
  Backward: grad_self = cross(other, grad), grad_other = cross(grad, self), same kernel.

Reverse rules: eager computes the backward of one bmm row (or one cross) as one
contraction over all its outputs, e.g. grad_a_i = fma chain over j of g_j * b_ij. A
scalar VJP per output instruction would add the 12 products with plain adds. So the
frontend emits the outputs of one row as a group (consecutive instructions with the same
op and the same row args), and the group's first instruction emits the backward for the
whole group (ad.reverse visits it last, when every output adjoint is final). The other
members do nothing. A missing output adjoint counts as +0 (eager's grad tensor holds zeros).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:  # ops.py imports this module
    from torchcad.compiler.ir import Tape
    from torchcad.compiler.ops import Emit

MAX_DOT = 16  # dot{k} ops exist for k = 2 .. MAX_DOT


# ---- emit helpers (frontend rules and reverse rules) ----


def emit_dot(emit: Emit, a: list[int], b: list[int]) -> int:
    """sum_i a_i b_i in cuBLAS order (one dot{k} instruction; a plain mul for k = 1).

    Args:
        emit: Emit function of a builder.
        a: Row values (bmm self).
        b: Column values (bmm mat2), same length.

    Returns:
        Index of the result instruction.
    """
    if len(a) != len(b) or not 1 <= len(a) <= MAX_DOT:
        raise NotImplementedError(
            f"dot over {len(a)} values (supported: 1 .. {MAX_DOT})"
        )
    return emit("mul", a[0], b[0]) if len(a) == 1 else emit(f"dot{len(a)}", *a, *b)


def emit_cross(emit: Emit, a: list[int], b: list[int]) -> list[int]:
    """The 3 components of cross(a, b), as one group of consecutive cross instructions.

    Args:
        emit: Emit function of a builder.
        a, b: 3 values each.

    Returns:
        Indices of the 3 component instructions.
    """
    return [emit("cross", *a, *b, imm=c) for c in range(3)]


# ---- torch references (interpreter) ----


def dot(*xs: Tensor) -> Tensor:
    """fma chain sum_i a_i b_i; xs = a_0 .. a_{k-1}, b_0 .. b_{k-1}. addcmul is one fused multiply-add on CUDA."""
    k = len(xs) // 2
    acc = xs[0] * xs[k]
    for i in range(1, k):
        acc = torch.addcmul(acc, xs[i], xs[k + i])
    return acc


def cross(*xs_and_c) -> Tensor:
    """Component c of torch.linalg.cross(a, b); xs = a_0, a_1, a_2, b_0, b_1, b_2, then c."""
    *xs, c = xs_and_c
    xs = torch.broadcast_tensors(*xs)
    return torch.linalg.cross(torch.stack(xs[:3], dim=-1), torch.stack(xs[3:], dim=-1))[
        ..., int(c)
    ]


# ---- groups ----


def _row_args(tape: Tape, k: int) -> tuple[int, ...]:
    """Args that all members of instruction k's group share: the row a (dot), all args (cross)."""
    ins = tape.instrs[k]
    return ins.args[: len(ins.args) // 2] if ins.op.startswith("dot") else ins.args


def _neighbour(tape: Tape, k: int, step: int) -> int | None:
    """Next compute instruction after (step 1) or before (step -1) k. Input ops in between are skipped:
    builders emit a new local or const right where it is first read (e.g. iterate bodies)."""
    from torchcad.compiler.ops import INPUT_OPS  # ops.py imports this module

    other = k + step
    while 0 <= other < len(tape.instrs) and tape.instrs[other].op in INPUT_OPS:
        other += step
    return other if 0 <= other < len(tape.instrs) else None


def _same_group(tape: Tape, k: int, other: int | None) -> bool:
    return (
        other is not None
        and tape.instrs[other].op == tape.instrs[k].op
        and _row_args(tape, other) == _row_args(tape, k)
    )


def group(tape: Tape, k: int) -> list[int] | None:
    """Members of instruction k's group if k is the group's first instruction, else None.

    A group is a run of compute instructions with the same op and the same row args
    (input ops in between do not break it).
    """
    if _same_group(tape, k, _neighbour(tape, k, -1)):
        return None
    members = [k]
    while (nxt := _neighbour(tape, members[-1], 1)) is not None and _same_group(
        tape, k, nxt
    ):
        members.append(nxt)
    return members


def _accumulate(emit: Emit, adjoint: dict[int, int], arg: int, grad: int) -> None:
    """adjoint[arg] += grad, as in ad.reverse."""
    adjoint[arg] = emit("add", adjoint[arg], grad) if arg in adjoint else grad


# ---- reverse rules (ad.reverse) ----


def reverse_dot(emit: Emit, tape: Tape, k: int, adjoint: dict[int, int]) -> None:
    """Backward of one bmm row (outputs j = group members): grad_b_ij = a_i g_j, grad_a_i = dot_j(g_j, b_ij).

    torch computes mat2's grad first (sorted names), so its instructions come first.
    """
    members = group(tape, k)
    if members is None or all(m not in adjoint for m in members):
        return
    zero = emit("const", imm=0.0)
    g = [adjoint.get(m, zero) for m in members]
    rows = len(tape.instrs[k].args) // 2
    a = tape.instrs[k].args[:rows]
    columns = [tape.instrs[m].args[rows:] for m in members]
    grad_b = [
        [emit("mul", a[i], g[j]) for i in range(rows)] for j in range(len(members))
    ]
    grad_a = [emit_dot(emit, g, [column[i] for column in columns]) for i in range(rows)]
    for j, column in enumerate(columns):
        for i in range(rows):
            _accumulate(emit, adjoint, column[i], grad_b[j][i])
    for i in range(rows):
        _accumulate(emit, adjoint, a[i], grad_a[i])


def reverse_cross(emit: Emit, tape: Tape, k: int, adjoint: dict[int, int]) -> None:
    """Backward of cross(a, b) (components = group members): grad_b = cross(g, a), grad_a = cross(b, g)."""
    members = group(tape, k)
    if members is None or all(m not in adjoint for m in members):
        return
    zero = emit("const", imm=0.0)
    g = [zero] * 3
    for m in members:
        g[int(tape.instrs[m].imm)] = adjoint.get(m, zero)
    a, b = list(tape.instrs[k].args[:3]), list(tape.instrs[k].args[3:])
    grad_b = emit_cross(emit, g, a)
    grad_a = emit_cross(emit, b, g)
    for i in range(3):
        _accumulate(emit, adjoint, b[i], grad_b[i])
    for i in range(3):
        _accumulate(emit, adjoint, a[i], grad_a[i])


# ---- tangent rules (ad.forward) ----


def _two_terms(emit: Emit, first: int | None, second: int | None) -> int | None:
    """first + second, a missing (zero) term skipped as in torch's ZeroTensor."""
    if first is None or second is None:
        return first if second is None else second
    return emit("add", first, second)


def _or_zero(emit: Emit, tangents) -> list[int]:
    """Tangents with a zero const emitted for each missing (None) one, in order."""
    return [emit("const", imm=0.0) if x is None else x for x in tangents]


def jvp_dot(emit, args, imm, out, t):
    # torch bmm: self_t.bmm(mat2_p) + self_p.bmm(mat2_t)
    k = len(args) // 2
    a, b, ta, tb = args[:k], args[k:], t[:k], t[k:]
    first = (
        None
        if all(x is None for x in ta)
        else emit_dot(emit, _or_zero(emit, ta), list(b))
    )
    second = (
        None
        if all(x is None for x in tb)
        else emit_dot(emit, list(a), _or_zero(emit, tb))
    )
    return _two_terms(emit, first, second)


def jvp_cross(emit, args, imm, out, t):
    # torch linalg_cross: cross(self_t, other_p) + cross(self_p, other_t)
    a, b, ta, tb = args[:3], args[3:], t[:3], t[3:]
    first = (
        None
        if all(x is None for x in ta)
        else emit("cross", *_or_zero(emit, ta), *b, imm=imm)
    )
    second = (
        None
        if all(x is None for x in tb)
        else emit("cross", *a, *_or_zero(emit, tb), imm=imm)
    )
    return _two_terms(emit, first, second)
