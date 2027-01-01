"""Op table for the scalar tape.

One row per op. Each row names:
- the torch function the interpreter calls,
- the C function (in prelude.cuh) the CUDA emitter calls,
- the backward rule (VJP) that reverse-mode AD uses,
- the tangent rule (JVP) that forward-mode AD uses (JVPS, at the end of the file).

Forward functions must give the same bits as eager TorchCAD. Backward rules
copy the torch autograd formulas, in the same operation order (measured).

Emission order inside a backward rule matters for the double backward (reverse of
a gradient tape adds the contributions to one value in reverse emission order):
- torch computes the gradients of one node in sorted name order ("other" before
  "self", torchgen load_derivatives), so binary rules emit the second arg first;
- a broadcast arg (grad or result of a reduction) gets its contributions summed in
  torch's reduction order, so per-element rules emit the elements in the reverse
  of that order (see _vjp_norm, _vjp_logsumexp). Tangent rules copy torch's forward-AD formulas
(derivatives.yaml "result:" lines), so tapes match torch.func.jvp.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any

import torch
from torch import Tensor

from torchcad.compiler import contract, softmax
from torchcad.utils.norm import vector_length

# An instruction immediate. Its type depends on the op: an int axis, slot or index, a float
# constant or bound, a Loop or Iterate macro, or a tuple such as (Loop, column).
Imm = Any
# emit(op, *args, imm=None) -> index of the new instruction (TapeBuilder.emit).
Emit = Callable[..., int]
# vjp(emit, args, imm, out, g) -> one gradient instruction (or None for zero) per arg.
Vjp = Callable[[Emit, tuple[int, ...], Imm, int, int], tuple[int | None, ...]]
# jvp(emit, args, imm, out, tangents) -> tangent instruction of the result, or None for zero.
# tangents has one entry per arg; None = zero tangent (torch: undefined tangent / ZeroTensor).
Jvp = Callable[[Emit, tuple[int, ...], Imm, int, tuple[int | None, ...]], int | None]


@dataclass(frozen=True)
class Op:
    """One scalar tape op.

    Attributes:
        name: Op name used in Instr.op.
        arity: Number of tape arguments; -1 = any number (loop).
        torch_fn: Reference implementation for the interpreter. None for inputs.
            Ops with an immediate get it as the last argument.
        c_fn: Function name in prelude.cuh. None for inputs.
        vjp: Backward rule. None for inputs and for ops without a gradient.
        jvp: Tangent rule. None for inputs and for ops without one (forward mode raises).
            Set from JVPS at the end of this file.
        reverse_rule: Replaces vjp for ops with several outputs (iterate):
            reverse_rule(emit, tape, k, adjoint) reads the adjoints of instruction k's
            outputs and updates the adjoint dict of its args itself.
        c_lines: C code of the instruction, c_lines(tape, k, indent) -> lines (CUDA emitter), for ops
            that are more than one function call (templates: call, call_vjp). None: c_fn.
        cost: Cost per point for the uniform split's cost model (passes.op_cost), cost(ins); None: OP_COST.
        region: Per-design region of a point-dependent instruction (templates: a call's design-level part):
            region(ins) -> (arg positions it needs, ext size) or None. passes.split_uniform_blocks then
            reserves ext slots, the prologue fills them with region_lines(region, ext_of_slot), and the
            instruction's imm becomes (imm, base).
    """

    name: str
    arity: int
    torch_fn: Callable[..., Tensor] | None
    c_fn: str | None
    vjp: Vjp | None = None
    jvp: Jvp | None = None
    reverse_rule: Callable | None = None
    c_lines: Callable | None = None
    cost: Callable | None = None
    region: Callable | None = None
    region_lines: Callable | None = None


# ---- torch reference functions that are not plain torch calls ----


def _norm(*xs: Tensor) -> Tensor:
    """Same call as eager TorchCAD: the length over the last dim of [..., k]."""
    return vector_length(torch.stack(torch.broadcast_tensors(*xs), dim=-1))


def _logsumexp(*xs: Tensor) -> Tensor:
    """Same layout as eager smooth unions: torch.logsumexp over dim 0 of [k, ...]."""
    return torch.logsumexp(torch.stack(torch.broadcast_tensors(*xs), dim=0), dim=0)


def _max_first(a: Tensor, b: Tensor) -> Tensor:
    """Keep a unless b is strictly larger; NaN counts as the max. A chain gives max(dim)."""
    return torch.where(a.isnan() | (a >= b), a, b)


def _select(c: Tensor, a: Tensor, b: Tensor) -> Tensor:
    """a where c != 0, else b. c is a 0/1 flag (bool from a compare op, or a number); NaN counts as true, as in C."""
    return torch.where(c != 0, a, b)


def _min_first(a: Tensor, b: Tensor) -> Tensor:
    """Keep a unless b is strictly smaller; NaN counts as the min. A chain gives min(dim)."""
    return torch.where(a.isnan() | (a <= b), a, b)


# ---- backward rules ----


def _zero(emit: Emit) -> int:
    return emit("const", imm=0.0)


def _vjp_add(emit, args, imm, out, g):
    return g, g


def _vjp_sub(emit, args, imm, out, g):
    return g, emit("neg", g)


def _vjp_mul(emit, args, imm, out, g):
    # torch: grad * other, grad * self (other first, see module doc)
    a, b = args
    grad_b = emit("mul", g, a)
    return emit("mul", g, b), grad_b


def _vjp_div(emit, args, imm, out, g):
    # torch: grad / other, -grad * ((self / other) / other)
    a, b = args
    grad_b = emit("mul", emit("neg", g), emit("div", emit("div", a, b), b))
    return emit("div", g, b), grad_b


def _vjp_neg(emit, args, imm, out, g):
    return (emit("neg", g),)


def _vjp_abs(emit, args, imm, out, g):
    # torch: grad * self.sgn()
    return (emit("mul", g, emit("sign", args[0])),)


def _vjp_sign(emit, args, imm, out, g):
    # torch: sign and sgn (real) backward give zeros. Adding +0 keeps torch's sign of zero in sums.
    return (_zero(emit),)


def _vjp_minmax(loses: str) -> Vjp:
    """torch.minimum / maximum: where(a == b, g / 2, g), then 0 for the losing side.

    Args:
        loses: Compare op that is true when the first argument loses ("gt" for min, "lt" for max).
    """
    wins = {"gt": "lt", "lt": "gt"}[loses]

    def split(emit, a, b, g):
        # torch evaluates where(a == b, grad / 2, grad) once per formula
        return emit(
            "select", emit("eq", a, b), emit("div", g, emit("const", imm=2.0)), g
        )

    def vjp(emit, args, imm, out, g):
        a, b = args
        grad_b = emit("select", emit(wins, a, b), _zero(emit), split(emit, a, b, g))
        return emit(
            "select", emit(loses, a, b), _zero(emit), split(emit, a, b, g)
        ), grad_b

    return vjp


def _vjp_clamp(inside: str) -> Vjp:
    """torch.clamp with one bound: g strictly inside the bound, else 0 (also 0 at NaN).

    Args:
        inside: Compare op that is true strictly inside ("gt" for clamp_min, "lt" for clamp_max).
    """

    def vjp(emit, args, imm, out, g):
        return (
            emit(
                "select", emit(inside, args[0], emit("const", imm=imm)), g, _zero(emit)
            ),
        )

    return vjp


def _vjp_first(keeps: str) -> Vjp:
    """max_first / min_first: the kept value gets the full grad (torch max(dim) / min(dim) rule).

    Args:
        keeps: Compare op that is true when a is kept ("ge" for max_first, "le" for min_first).
    """

    def vjp(emit, args, imm, out, g):
        a, b = args
        a_kept = emit("or", emit("isnan", a), emit(keeps, a, b))
        return emit("select", a_kept, g, _zero(emit)), emit(
            "select", a_kept, _zero(emit), g
        )

    return vjp


def _vjp_floor(emit, args, imm, out, g):
    # torch: zeros_like(grad). No contribution is the same: a missing adjoint reads as 0.
    return (None,)


def _vjp_select(emit, args, imm, out, g):
    # torch.where: no grad for the condition; self: where(c, grad, 0), other: where(c, 0, grad).
    # "other" before "self" (sorted names, see module doc).
    c = args[0]
    grad_b = emit("select", c, _zero(emit), g)
    return None, emit("select", c, g, _zero(emit)), grad_b


def _vjp_cos(emit, args, imm, out, g):
    # torch: grad * -self.sin()
    return (emit("mul", g, emit("neg", emit("sin", args[0]))),)


def _vjp_sin(emit, args, imm, out, g):
    # torch: grad * self.cos()
    return (emit("mul", g, emit("cos", args[0])),)


def _vjp_tan(emit, args, imm, out, g):
    # torch: grad * (1 + result.pow(2))
    return (emit("mul", g, emit("add", emit("square", out), emit("const", imm=1.0))),)


def _vjp_square(emit, args, imm, out, g):
    # torch pow(x, 2): grad * (2 * x)
    return (emit("mul", g, emit("mul", emit("const", imm=2.0), args[0])),)


def _vjp_sqrt(emit, args, imm, out, g):
    # torch: grad / (2 * result)
    return (emit("div", g, emit("mul", emit("const", imm=2.0), out)),)


def _vjp_exp(emit, args, imm, out, g):
    # torch: grad * result
    return (emit("mul", g, out),)


def _vjp_log(emit, args, imm, out, g):
    # torch: grad / self
    return (emit("div", g, args[0]),)


def _vjp_reciprocal(emit, args, imm, out, g):
    # torch: -grad * (result * result)
    return (emit("mul", emit("neg", g), emit("mul", out, out)),)


def _vjp_atan2(emit, args, imm, out, g):
    # torch atan2_backward: recip = (self * self + other * other).reciprocal(), 0 where the sum is 0;
    # grad * other * recip, grad * -self * recip (the zero rule measured on CUDA and CPU, fp32 and fp64).
    a, b = args
    denom = emit("add", emit("mul", a, a), emit("mul", b, b))
    recip = emit(
        "select", emit("eq", denom, _zero(emit)), _zero(emit), emit("reciprocal", denom)
    )
    return emit("mul", emit("mul", g, b), recip), emit(
        "mul", emit("mul", g, emit("neg", a)), recip
    )


def _pow_backward_self(emit: Emit, g: int, x: int, e: int) -> int:
    """torch pow_backward_self: where(exponent == 0, 0, grad * (exponent * self.pow(exponent - 1)))."""
    zero = _zero(emit)
    power = emit("pow", x, emit("sub", e, emit("const", imm=1.0)))
    return emit(
        "select", emit("eq", e, zero), zero, emit("mul", g, emit("mul", e, power))
    )


def _pow_backward_exponent(emit: Emit, g: int, x: int, e: int, out: int) -> int:
    """torch pow_backward_exponent: grad * where(self == 0 & exponent >= 0, 0, result * self.log())."""
    zero = _zero(emit)
    at_zero = emit("and", emit("eq", x, zero), emit("ge", e, zero))
    return emit(
        "mul", g, emit("select", at_zero, zero, emit("mul", out, emit("log", x)))
    )


def _vjp_pow(emit, args, imm, out, g):
    # "exponent" before "self" (sorted names, see module doc)
    x, e = args
    d_e = _pow_backward_exponent(emit, g, x, e, out)
    return _pow_backward_self(emit, g, x, e), d_e


def _vjp_logsumexp(emit, args, imm, out, g):
    # torch: grad * (self - result).exp(). Elements emitted last first: the double backward
    # then sums the broadcast grad and result in torch's outer-dim order (exact for k <= 4).
    grads = {
        i: emit("mul", g, emit("exp", emit("sub", args[i], out)))
        for i in reversed(range(len(args)))
    }
    return tuple(grads[i] for i in range(len(args)))


def _vjp_loop(emit, args, imm, out, g):
    # Winner-only: loop inlines the reverse of the loop body at the winning item.
    from torchcad.compiler.macros.loop import vjp  # loop imports this module

    return vjp(emit, args, imm, out, g)


def _table_at(row: Tensor, imm: tuple) -> Tensor:
    """Loop table entry at a dynamic row: imm = (Loop, column)."""
    loop, column = imm
    table = torch.tensor(loop.table, dtype=row.dtype, device=row.device)
    return table[row.long() * loop.width + column]


def _vjp_norm(emit, args, imm, out, g):
    # torch: grad * (self / norm).masked_fill_(norm == 0, 0). The division is by 1 where norm == 0: then the
    # double backward gives 0 there, not 0 * NaN (as utils.norm.vector_length in eager).
    # Elements emitted in the reverse of torch's last-dim sum order ((0 + 2) + 1): 1, 2, 0.
    at_zero = emit("eq", out, _zero(emit))
    divisor = emit("select", at_zero, emit("const", imm=1.0), out)
    order = [1, 2, 0] if len(args) == 3 else [1, 0]
    grads = {
        i: emit(
            "mul",
            g,
            emit("select", at_zero, _zero(emit), emit("div", args[i], divisor)),
        )
        for i in order
    }
    return tuple(grads[i] for i in range(len(args)))


# ---- tangent rules (forward mode) ----


def _tangent(emit: Emit, t: int | None) -> int:
    """Tangent as an instruction: a missing (zero) tangent becomes +0."""
    return _zero(emit) if t is None else t


def _jvp_zero(emit, args, imm, out, t):
    # No tangent: compares, logical ops, sign, floor, winner, table_at (torch: bool output or zeros_like),
    # detach (torch.func.jvp: x.detach() has no tangent).
    return None


def _jvp_like_vjp(vjp: Vjp | None) -> Jvp:
    """One-arg ops whose torch forward formula is auto_element_wise: the VJP rule with grad = tangent."""
    assert vjp is not None, "the op has no VJP rule"

    def jvp(emit, args, imm, out, t):
        return vjp(emit, args, imm, out, t[0])[0]

    return jvp


def _jvp_add(emit, args, imm, out, t):
    # torch: self_t + other_t (a ZeroTensor term is skipped)
    ta, tb = t
    return tb if ta is None else ta if tb is None else emit("add", ta, tb)


def _jvp_sub(emit, args, imm, out, t):
    # torch: self_t - other_t
    ta, tb = t
    return emit("neg", tb) if ta is None else ta if tb is None else emit("sub", ta, tb)


def _jvp_mul(emit, args, imm, out, t):
    # torch: other_t * self_p + self_t * other_p
    (a, b), (ta, tb) = args, t
    terms = [
        emit("mul", tb, a) if tb is not None else None,
        emit("mul", ta, b) if ta is not None else None,
    ]
    terms = [x for x in terms if x is not None]
    return terms[0] if len(terms) == 1 else emit("add", *terms)


def _jvp_div(emit, args, imm, out, t):
    # torch: (self_t - other_t * result) / other_p
    (_, b), (ta, tb) = args, t
    if tb is None:
        return emit("div", ta, b)
    scaled = emit("mul", tb, out)
    top = emit("neg", scaled) if ta is None else emit("sub", ta, scaled)
    return emit("div", top, b)


def _half_sum(emit: Emit, ta: int | None, tb: int | None) -> int:
    """(ta + tb) / 2 at a tie. A ZeroTensor term is skipped (ZeroTensor + x = x), so -0 stays -0; two give +0 (in where)."""
    total = _jvp_add(emit, None, None, None, (ta, tb))
    return _zero(emit) if total is None else emit("div", total, emit("const", imm=2.0))


def _jvp_minmax(wins: str) -> Jvp:
    """torch.minimum / maximum: where(a == b, (self_t + other_t) / 2, where(a wins, self_t, other_t)).

    Args:
        wins: Compare op that is true when the first argument wins ("lt" for min, "gt" for max).
    """

    def jvp(emit, args, imm, out, t):
        a, b = args
        tie = _half_sum(emit, *t)
        ta, tb = (_tangent(emit, x) for x in t)
        return emit(
            "select", emit("eq", a, b), tie, emit("select", emit(wins, a, b), ta, tb)
        )

    return jvp


def _jvp_first(keeps: str) -> Jvp:
    """max_first / min_first: tangent of the kept value (torch max(dim): gather at the index).

    Args:
        keeps: Compare op that is true when a is kept ("ge" for max_first, "le" for min_first).
    """

    def jvp(emit, args, imm, out, t):
        a, b = args
        a_kept = emit("or", emit("isnan", a), emit(keeps, a, b))
        return emit("select", a_kept, _tangent(emit, t[0]), _tangent(emit, t[1]))

    return jvp


def _jvp_select(emit, args, imm, out, t):
    # torch.where: where(condition, self_t, other_t)
    return emit("select", args[0], _tangent(emit, t[1]), _tangent(emit, t[2]))


def _sum_last(emit: Emit, xs: list[int]) -> int:
    """Sum over a last dim of 2 or 3 like torch CUDA: 0 + (x0 + x2) + x1 (two accumulators).

    torch starts the sum at +0, so a sum of zeros is +0; the leading 0 + gives the same.
    """
    total = (
        emit("add", xs[0], xs[1])
        if len(xs) == 2
        else emit("add", emit("add", xs[0], xs[2]), xs[1])
    )
    return emit("add", _zero(emit), total)


def _sum_outer(emit: Emit, xs: list[int]) -> int:
    """Sum over an outer dim like torch CUDA: element i to accumulator i % 4, then the accumulators in order."""
    accs = []
    for j in range(min(4, len(xs))):
        acc = xs[j]
        for x in xs[j + 4 :: 4]:
            acc = emit("add", acc, x)
        accs.append(acc)
    total = accs[0]
    for acc in accs[1:]:
        total = emit("add", total, acc)
    return emit("add", _zero(emit), total)  # torch starts at +0 (see _sum_last)


def _jvp_norm(emit, args, imm, out, t):
    # torch norm_jvp (p = 2): sum(self_p * self_t) / norm, 0 where norm == 0. The division is by 1 there: then the
    # backward of the tangent is 0, not 0 * NaN (as utils.norm.vector_length in eager).
    dot = _sum_last(
        emit, [emit("mul", x, _tangent(emit, tx)) for x, tx in zip(args, t)]
    )
    at_zero = emit("eq", out, _zero(emit))
    divisor = emit("select", at_zero, emit("const", imm=1.0), out)
    return emit("select", at_zero, _zero(emit), emit("div", dot, divisor))


def _jvp_logsumexp(emit, args, imm, out, t):
    # torch logsumexp_jvp: e = exp(x - amax(x)); sum(e * self_t) / sum(e). amax lets NaN through.
    top = args[0]
    for x in args[1:]:
        top = emit("max", top, x)
    e = [emit("exp", emit("sub", x, top)) for x in args]
    weighted = [emit("mul", ex, _tangent(emit, tx)) for ex, tx in zip(e, t)]
    return emit("div", _sum_outer(emit, weighted), _sum_outer(emit, e))


def _jvp_loop(emit, args, imm, out, t):
    # Winner only: loop inlines the tangent of the loop body at the winning item.
    from torchcad.compiler.macros.loop import jvp  # loop imports this module

    return jvp(emit, args, imm, out, t)


def _jvp_atan2(emit, args, imm, out, t):
    # torch: (-self_p * other_t + other_p * self_t) / (self_p.pow(2) + other_p.pow(2)) (a ZeroTensor term is skipped)
    (a, b), (ta, tb) = args, t
    terms = [
        emit("mul", emit("neg", a), tb) if tb is not None else None,
        emit("mul", b, ta) if ta is not None else None,
    ]
    terms = [x for x in terms if x is not None]
    top = terms[0] if len(terms) == 1 else emit("add", *terms)
    return emit("div", top, emit("add", emit("square", a), emit("square", b)))


def _jvp_pow(emit, args, imm, out, t):
    # torch: pow_backward_self(self_t, ...) + pow_backward_exponent(exponent_t, ...).
    # A zero self_t gives +0 (where() turns the ZeroTensor into a real zero); a zero exponent_t term is skipped.
    (x, e), (tx, te) = args, t
    d_x = _zero(emit) if tx is None else _pow_backward_self(emit, tx, x, e)
    return (
        d_x
        if te is None
        else emit("add", d_x, _pow_backward_exponent(emit, te, x, e, out))
    )


def _jvp_clamp_tensor(emit, args, imm, out, t):
    # torch clamp_jvp, measured at ties, +-0 and NaN (the transpose of _vjp_clamp_tensor):
    # max_t if min > max; min_t if self < min; max_t if self > max; (self_t + min_t) / 2 if self == min < max;
    # (self_t + max_t) / 2 if self == max > min; else self_t.
    x, lo, hi = args
    at_lo, at_hi = _clamp_tensor_ties(emit, x, lo, hi)
    tie_lo, tie_hi = _half_sum(emit, t[0], t[1]), _half_sum(emit, t[0], t[2])
    tx, tlo, thi = (_tangent(emit, a) for a in t)
    inside = emit("select", at_lo, tie_lo, emit("select", at_hi, tie_hi, tx))
    inner = emit(
        "select", emit("lt", x, lo), tlo, emit("select", emit("gt", x, hi), thi, inside)
    )
    return emit("select", emit("gt", lo, hi), thi, inner)


def _jvp_missing(reason: str) -> Jvp:
    """Tangent rule that raises: forward mode is not supported for this op.

    Args:
        reason: Why, for the error message.
    """

    def jvp(emit, args, imm, out, t):
        raise NotImplementedError(f"forward mode: {reason}")

    return jvp


# ---- solver ops (cst_airfoil_2d and other closest-point solvers) ----


def _vjp_pow_scalar(emit, args, imm, out, g):
    # torch pow.Tensor_Scalar backward: 0 if e == 0, else grad * (e * x.pow(e - 1)) (also a Tensor_Scalar pow).
    if imm == 0:
        return (_zero(emit),)
    return (
        emit(
            "mul",
            g,
            emit(
                "mul",
                emit("const", imm=float(imm)),
                emit("pow_scalar", args[0], imm=float(imm) - 1.0),
            ),
        ),
    )


def _clamp_tensor(x: Tensor, lo: Tensor, hi: Tensor) -> Tensor:
    """torch.clamp with tensor bounds."""
    return torch.clamp(
        x,
        torch.as_tensor(lo, dtype=x.dtype, device=x.device),
        torch.as_tensor(hi, dtype=x.dtype, device=x.device),
    )


def _clamp_tensor_ties(emit: Emit, x: int, lo: int, hi: int) -> tuple[int, int]:
    """clamp.Tensor tie flags: (x == lo and lo < hi, x == hi and lo < hi)."""
    proper = emit("lt", lo, hi)
    return emit("and", emit("eq", x, lo), proper), emit(
        "and", emit("eq", x, hi), proper
    )


def _vjp_clamp_tensor(emit, args, imm, out, g):
    # torch 2.11 clamp.Tensor backward, measured at ties, +-0 and NaN (all edge combinations):
    #   x:  0 if x < lo or x > hi; g / 2 if lo < hi and x is lo or hi; else g (also for NaN x)
    #   lo: g if x < lo and lo <= hi; g / 2 if x == lo and lo < hi; else 0
    #   hi: g if (x > hi and lo <= hi) or lo > hi; g / 2 if x == hi and lo < hi; else 0
    x, lo, hi = args
    zero, half = _zero(emit), emit("div", g, emit("const", imm=2.0))
    ordered = emit("le", lo, hi)
    at_lo, at_hi = _clamp_tensor_ties(emit, x, lo, hi)
    outside = emit("or", emit("lt", x, lo), emit("gt", x, hi))
    gx = emit(
        "select", outside, zero, emit("select", emit("or", at_lo, at_hi), half, g)
    )
    glo = emit(
        "select",
        emit("and", emit("lt", x, lo), ordered),
        g,
        emit("select", at_lo, half, zero),
    )
    hi_wins = emit("or", emit("and", emit("gt", x, hi), ordered), emit("gt", lo, hi))
    ghi = emit("select", hi_wins, g, emit("select", at_hi, half, zero))
    return gx, glo, ghi


def _reverse_iterate(emit, tape, k, adjoint):
    from torchcad.compiler.macros.iterate import (
        reverse_rule,  # iterate imports this module
    )

    reverse_rule(emit, tape, k, adjoint)


# Inputs: the interpreter and the emitters handle these by name.
#   point: imm = axis (0, 1, 2)
#   param: imm = slot in the [B, P] parameter buffer
#   const: imm = value
#   local: imm = slot in a per-thread array that earlier code blocks of the same kernel fill
#          (block kernels: body values, adjoints, gradient accumulators)
INPUT_OPS = ("point", "param", "const", "local")

# Compare ops give 0/1 (bool in torch, scalar_t in C). They have no gradient.
# select(c, a, b) = torch.where(c, a, b); c is any 0/1 (or float: nonzero = true) value.
OPS: dict[str, Op] = {
    op.name: op
    for op in [
        Op("point", 0, None, None),
        Op("param", 0, None, None),
        Op("const", 0, None, None),
        Op("local", 0, None, None),
        Op("add", 2, torch.add, "tk_add", _vjp_add),
        Op("sub", 2, torch.sub, "tk_sub", _vjp_sub),
        Op("mul", 2, torch.mul, "tk_mul", _vjp_mul),
        Op("div", 2, torch.div, "tk_div", _vjp_div),
        Op("neg", 1, torch.neg, "tk_neg", _vjp_neg),
        Op("abs", 1, torch.abs, "tk_abs", _vjp_abs),
        Op("sign", 1, torch.sign, "tk_sign", _vjp_sign),
        Op("min", 2, torch.minimum, "tk_min", _vjp_minmax(loses="gt")),
        Op("max", 2, torch.maximum, "tk_max", _vjp_minmax(loses="lt")),
        Op(
            "clamp_min",
            1,
            lambda x, m: torch.clamp(x, min=m),
            "tk_clamp_min",
            _vjp_clamp(inside="gt"),
        ),
        Op(
            "clamp_max",
            1,
            lambda x, m: torch.clamp(x, max=m),
            "tk_clamp_max",
            _vjp_clamp(inside="lt"),
        ),
        Op("max_first", 2, _max_first, "tk_max_first", _vjp_first(keeps="ge")),
        Op("min_first", 2, _min_first, "tk_min_first", _vjp_first(keeps="le")),
        Op("floor", 1, torch.floor, "tk_floor", _vjp_floor),
        Op("cos", 1, torch.cos, "tk_cos", _vjp_cos),
        Op("sin", 1, torch.sin, "tk_sin", _vjp_sin),
        Op("tan", 1, torch.tan, "tk_tan", _vjp_tan),
        Op("exp", 1, torch.exp, "tk_exp", _vjp_exp),
        Op("square", 1, lambda x: torch.pow(x, 2), "tk_square", _vjp_square),
        Op("sqrt", 1, torch.sqrt, "tk_sqrt", _vjp_sqrt),
        Op("log", 1, torch.log, "tk_log", _vjp_log),
        Op("reciprocal", 1, torch.reciprocal, "tk_reciprocal", _vjp_reciprocal),
        Op("atan2", 2, torch.atan2, "tk_atan2", _vjp_atan2),
        Op("pow", 2, torch.pow, "tk_pow", _vjp_pow),
        # detach: value unchanged, no gradient (torch .detach(), traced by make_fx as aten.alias).
        Op("detach", 1, torch.Tensor.detach, "tk_detach"),
        # id: value unchanged, gradient passed on. The frontend puts it on views with several users, so their
        # adjoints are summed first, as in the view node's autograd input buffer (frontend._split_views).
        Op("id", 1, torch.clone, "tk_id", lambda emit, args, imm, out, g: (g,)),
        Op("norm2", 2, _norm, "tk_norm2", _vjp_norm),
        Op("norm3", 3, _norm, "tk_norm3", _vjp_norm),
        Op("eq", 2, torch.eq, "tk_eq"),
        Op("lt", 2, torch.lt, "tk_lt"),
        Op("gt", 2, torch.gt, "tk_gt"),
        Op("le", 2, torch.le, "tk_le"),
        Op("ge", 2, torch.ge, "tk_ge"),
        Op("isnan", 1, torch.isnan, "tk_isnan"),
        Op("not", 1, torch.logical_not, "tk_not"),
        Op("and", 2, torch.logical_and, "tk_and"),
        Op("or", 2, torch.logical_or, "tk_or"),
        Op("select", 3, _select, "tk_select", _vjp_select),
        # Loop ops (torchcad/compiler/macros/loop.py); the interpreter and the emitters handle loop and winner by name.
        #   loop: imm = Loop, args = the values the body reads (any number: arity -1), value = reduce over items.
        #   winner: arg = a loop, value = index of the winning item (exact integer).
        #   table_at: imm = (Loop, column), value = loop table entry at row = arg (no gradient).
        Op("loop", -1, None, None, _vjp_loop),
        Op("winner", 1, None, None),
        Op("table_at", 1, _table_at, None),
        # Solver ops. pow_scalar: pow.Tensor_Scalar, imm = exponent; torch's special cases (0, 1, 0.5, -0.5, -1, 2, 3, -2).
        Op("pow_scalar", 1, torch.pow, "tk_pow_scalar", _vjp_pow_scalar),
        Op("lgamma", 1, torch.lgamma, "tk_lgamma"),
        Op("clamp_tensor", 3, _clamp_tensor, "tk_clamp_tensor", _vjp_clamp_tensor),
        # Iterate ops (torchcad/compiler/macros/iterate.py); the interpreter and the emitters handle them by name.
        #   iterate: imm = Iterate, args = carry inits, then invariants. Its own value is not used.
        #   iterate_grad: imm = Iterate, args = (iterate, inputs, output adjoints, input adjoint inits).
        #   iter_out: arg = an iterate or iterate_grad instruction, imm = output index.
        Op("iterate", -1, None, None, reverse_rule=_reverse_iterate),
        Op("iterate_grad", -1, None, None),
        Op("iter_out", 1, None, None),
    ]
}
# logsumexp over k = 2..MAX_LOGSUMEXP values: one op per k (ops have a fixed arity).
MAX_LOGSUMEXP = 16
OPS |= {
    f"logsumexp{k}": Op(f"logsumexp{k}", k, _logsumexp, "tk_logsumexp", _vjp_logsumexp)
    for k in range(2, MAX_LOGSUMEXP + 1)
}
# Contractions in torch CUDA's fma order (torchcad/compiler/contract.py, with group reverse rules).
#   dot{k}: args a_0..a_{k-1}, b_0..b_{k-1}, value = one bmm output.  cross: args a, b (3 each), imm = component.
OPS |= {
    f"dot{k}": Op(
        f"dot{k}", 2 * k, contract.dot, "tk_dot", reverse_rule=contract.reverse_dot
    )
    for k in range(2, contract.MAX_DOT + 1)
}
OPS["cross"] = Op(
    "cross", 6, contract.cross, "tk_cross", reverse_rule=contract.reverse_cross
)
# Softmax over the last dim (torchcad/compiler/softmax.py): softmax{k} args x, imm = output index;
# softmax_grad{k} args y, g, imm = index. Both are groups with group reverse rules.
OPS |= {
    f"softmax{k}": Op(
        f"softmax{k}",
        k,
        softmax.softmax,
        "tk_softmax",
        reverse_rule=softmax.reverse_softmax,
    )
    for k in range(2, softmax.MAX_SOFTMAX + 1)
}
OPS |= {
    f"softmax_grad{k}": Op(
        f"softmax_grad{k}",
        2 * k,
        softmax.softmax_grad,
        "tk_softmax_grad",
        reverse_rule=softmax.reverse_softmax_grad,
    )
    for k in range(2, softmax.MAX_SOFTMAX + 1)
}

# Tangent rules per op. Every op except the inputs needs one (tests/test_forward.py checks).
JVPS: dict[str, Jvp] = {
    "add": _jvp_add,
    "sub": _jvp_sub,
    "mul": _jvp_mul,
    "div": _jvp_div,
    "min": _jvp_minmax(wins="lt"),
    "max": _jvp_minmax(wins="gt"),
    "max_first": _jvp_first(keeps="ge"),
    "min_first": _jvp_first(keeps="le"),
    "select": _jvp_select,
    "norm2": _jvp_norm,
    "norm3": _jvp_norm,
    "loop": _jvp_loop,
    "atan2": _jvp_atan2,
    "pow": _jvp_pow,
    "clamp_tensor": _jvp_clamp_tensor,
    "lgamma": _jvp_missing(
        "lgamma needs digamma (no tape op); the frontend lowers lgamma on constants only"
    ),
}
JVPS |= {
    name: _jvp_missing("no tangent rule through iterate loops")
    for name in ("iterate", "iterate_grad", "iter_out")
}
JVPS |= {
    name: _jvp_like_vjp(OPS[name].vjp)
    for name in (
        "neg",
        "abs",
        "clamp_min",
        "clamp_max",
        "cos",
        "sin",
        "tan",
        "exp",
        "square",
        "sqrt",
        "log",
        "reciprocal",
        "pow_scalar",
    )
}
JVPS |= {
    name: _jvp_zero
    for name in (
        "sign",
        "floor",
        "eq",
        "lt",
        "gt",
        "le",
        "ge",
        "isnan",
        "not",
        "and",
        "or",
        "winner",
        "table_at",
        "detach",
    )
}
JVPS |= {f"logsumexp{k}": _jvp_logsumexp for k in range(2, MAX_LOGSUMEXP + 1)}
JVPS["id"] = lambda emit, args, imm, out, t: t[0]
JVPS |= {f"dot{k}": contract.jvp_dot for k in range(2, contract.MAX_DOT + 1)} | {
    "cross": contract.jvp_cross
}
JVPS |= {f"softmax{k}": softmax.jvp_softmax for k in range(2, softmax.MAX_SOFTMAX + 1)}
JVPS |= {
    f"softmax_grad{k}": _jvp_missing("no tangent rule through a softmax backward")
    for k in range(2, softmax.MAX_SOFTMAX + 1)
}
for _name, _op in OPS.items():
    OPS[_name] = replace(_op, jvp=JVPS.get(_name))
