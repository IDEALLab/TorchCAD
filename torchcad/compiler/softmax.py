"""Softmax over the last dim: ops softmax{k} and softmax_grad{k}, with torch's per-device order.

- softmax{k}: args x_0..x_{k-1}, imm = output index j, value = softmax(x)_j.
- softmax_grad{k}: args y_0..y_{k-1} (softmax outputs), g_0..g_{k-1} (their adjoints), imm = j,
  value = d loss / d x_j (torch's _softmax_backward_data).
The C functions (CUDA prelude) copy torch's CUDA warp softmax (butterfly max and sum, division;
backward fma(-y, dot, g * y)).

The k outputs of one softmax are one group of consecutive instructions (as contract.cross): the first
member emits the backward of the whole group (ad.reverse visits it last, when every adjoint is final).
softmax_grad's own reverse rule (double backward) and the tangent rule use plain ops: parity, not bits.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor

from torchcad.compiler.contract import group

if TYPE_CHECKING:  # ops.py imports this module
    from torchcad.compiler.ir import Tape
    from torchcad.compiler.ops import Emit

MAX_SOFTMAX = 16  # softmax{k} ops exist for k = 2 .. MAX_SOFTMAX


def softmax(*xs_and_j) -> Tensor:
    """torch reference (interpreter): softmax over the stacked args, element j."""
    *xs, j = xs_and_j
    return torch.softmax(torch.stack(torch.broadcast_tensors(*xs), dim=-1), dim=-1)[
        ..., int(j)
    ]


def softmax_grad(*args) -> Tensor:
    """torch reference (interpreter): _softmax_backward_data(g, y) element j; args = y_0.., g_0.., j."""
    *xs, j = args
    k = len(xs) // 2
    stacked = torch.stack(torch.broadcast_tensors(*xs), dim=-1)
    y, g = stacked[..., :k].contiguous(), stacked[..., k:].contiguous()
    return torch._softmax_backward_data(g, y, -1, y.dtype)[..., int(j)]


def emit_softmax(emit: Emit, xs: list[int]) -> list[int]:
    """The k outputs of softmax(xs), as one group of consecutive instructions.

    Args:
        emit: Emit function of a builder.
        xs: k values.

    Returns:
        Instruction index per output.
    """
    if not 2 <= len(xs) <= MAX_SOFTMAX:
        raise NotImplementedError(
            f"softmax over {len(xs)} values (supported: 2 .. {MAX_SOFTMAX})"
        )
    return [emit(f"softmax{len(xs)}", *xs, imm=j) for j in range(len(xs))]


def _outputs(emit: Emit, tape: Tape, members: list[int]) -> list[int]:
    """Output y_j for every j: the group member, or a new instruction if DCE removed it."""
    ins = tape.instrs[members[0]]
    by_j = {int(tape.instrs[m].imm): m for m in members}
    return [
        by_j[j] if j in by_j else emit(ins.op, *ins.args, imm=j)
        for j in range(len(ins.args))
    ]


def _accumulate(emit: Emit, adjoint: dict[int, int], arg: int, grad: int) -> None:
    """adjoint[arg] += grad, as in ad.reverse."""
    adjoint[arg] = emit("add", adjoint[arg], grad) if arg in adjoint else grad


def reverse_softmax(emit: Emit, tape: Tape, k: int, adjoint: dict[int, int]) -> None:
    """Backward of one softmax group: grad_x_i = softmax_grad(y, g)_i."""
    members = group(tape, k)
    if members is None or all(m not in adjoint for m in members):
        return
    xs = tape.instrs[k].args
    ys = _outputs(emit, tape, members)
    zero = emit("const", imm=0.0)
    gs = [adjoint.get(y, zero) for y in ys]
    grads = [emit(f"softmax_grad{len(xs)}", *ys, *gs, imm=i) for i in range(len(xs))]
    for x, grad in zip(xs, grads):
        _accumulate(emit, adjoint, x, grad)


def _sum(emit: Emit, values: list[int]) -> int:
    out = values[0]
    for v in values[1:]:
        out = emit("add", out, v)
    return out


def reverse_softmax_grad(
    emit: Emit, tape: Tape, k: int, adjoint: dict[int, int]
) -> None:
    """Backward of one softmax_grad group (grad_j = y_j * (g_j - dot), dot = sum g_i y_i), plain ops.

    With adjoints a_j of grad_j and A = sum a_j y_j: d g_i = y_i * (a_i - A), d y_i = a_i * (g_i - dot) - A * g_i.
    """
    members = group(tape, k)
    if members is None or all(m not in adjoint for m in members):
        return
    args = tape.instrs[k].args
    n = len(args) // 2
    ys, gs = list(args[:n]), list(args[n:])
    zero = emit("const", imm=0.0)
    a = [zero] * n
    for m in members:
        a[int(tape.instrs[m].imm)] = adjoint.get(m, zero)
    big_a = _sum(emit, [emit("mul", a[i], ys[i]) for i in range(n)])
    dot = _sum(emit, [emit("mul", gs[i], ys[i]) for i in range(n)])
    for i in range(n):
        _accumulate(emit, adjoint, gs[i], emit("mul", ys[i], emit("sub", a[i], big_a)))
    for i in range(n):
        d_y = emit(
            "sub", emit("mul", a[i], emit("sub", gs[i], dot)), emit("mul", big_a, gs[i])
        )
        _accumulate(emit, adjoint, ys[i], d_y)


def jvp_softmax(emit, args, imm, out, t):
    # torch: result * (self_t - (result * self_t).sum(dim)); as softmax_grad with the tangents as seed.
    if all(x is None for x in t):
        return None
    zero = emit("const", imm=0.0)
    ys = [emit(f"softmax{len(args)}", *args, imm=j) for j in range(len(args))]
    return emit(
        f"softmax_grad{len(args)}", *ys, *[zero if x is None else x for x in t], imm=imm
    )
