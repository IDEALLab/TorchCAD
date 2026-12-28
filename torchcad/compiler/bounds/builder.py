"""Enclosures of tape values on a box: per-op Lipschitz / interval rules (Keeter 2025 pseudo-intervals).

A value v has bound (v~, L) on a box with centre c and half-diagonal r if |v(p) - v~| <= L * r for
every p in the box (L = Lipschitz constant on the box when v~ = v(c); every rule is sound for any v~
with that property). BoundBuilder copies a tape and emits, per value, v~ and L as tape instructions.
The radius r is a runtime input (local slot 0: one tape for every box size, e.g. the levels of an
octree). Rounding is not part of the proof: callers add a margin.
An op without a rule gives L = +inf (the value is unbounded on the box: never pruned).
"""

from collections.abc import Callable

from torchcad.compiler.ir import Instr, Tape, TapeBuilder


class BoundBuilder:
    """Copies tapes into a TapeBuilder and emits, per value, a Lipschitz bound on the tile.

    L per value is an instruction index, or None for a value that does not depend on the
    point (exactly constant on every tile). The point coordinates (the tile centre) have L = 1.

    Attributes:
        b: Target builder (the bound tape).
        radius: Instruction with the tile half-diagonal r.
    """

    def __init__(self, b: TapeBuilder) -> None:
        """
        Args:
            b: Target builder. The half-diagonal r of the box is read at run time from local slot 0.
        """
        self.b = b
        self.radius = b.emit("local", imm=0)
        self.zero = b.const(0.0)
        self.one = b.const(1.0)
        self.inf = b.emit(
            "div", self.one, self.zero
        )  # +inf (a const literal "inf" is not valid C)
        self.minus_inf = b.emit("neg", self.inf)
        self.unbounded: set[str] = set()  # ops copied without a rule (their L is +inf)
        self._winners: dict[
            int, int
        ] = {}  # loop value instruction -> 1 if one item wins on the whole box
        self.arg_deps: list[
            frozenset[int]
        ] = []  # point axes of each arg of the instruction being copied
        self.arg_centred: list[
            bool
        ] = []  # per arg: (exact centre value, Lipschitz L), see copy
        self._ends: dict[
            tuple[int, int], tuple[int, int]
        ] = {}  # (value, L) of an interval -> its (lo, hi)

    def copy(
        self, tape: Tape, inputs: list[tuple[int, int | None]] | None = None
    ) -> tuple[list[int | None], list[int | None]]:
        """Copy a tape's instructions and emit the bound of each value.

        Args:
            tape: Forward tape (ops without rule give L = inf).
            inputs: (value, L) of each local slot the tape reads (loop bodies), or None.

        Returns:
            (value index, L index or None) per instruction of the tape (None for skipped ones).
        """
        needed = _needed(tape)
        self.b.n_params = max(self.b.n_params, tape.n_params)
        values: list[int | None] = []
        lips: list[int | None] = []
        deps: list[
            frozenset[int]
        ] = []  # point axes each value depends on (structurally)
        centred: list[
            bool
        ] = []  # value = exact value at the centre and L = Lipschitz constant on the box
        for k, ins in enumerate(tape.instrs):
            if ins.op == "point":
                deps.append(frozenset({ins.imm}))
            elif ins.op in ("local", "loop"):
                deps.append(ALL_AXES)
            else:
                deps.append(frozenset().union(*(deps[a] for a in ins.args)))
            self.arg_deps = [deps[a] for a in ins.args]
            self.arg_centred = [centred[a] for a in ins.args]
            interval_valued = (
                ins.op in ("local", "loop") or _base_op(ins.op) in MONOTONE
            )
            centred.append(not interval_valued and all(self.arg_centred))
            value: int | None
            if k not in needed:
                value, L = None, None
            elif ins.op == "local":
                assert inputs is not None, "a tape that reads local slots needs inputs"
                value, L = inputs[ins.imm]
            elif ins.op == "loop":
                value, L = self._loop(
                    ins, _copied(values, ins.args), [lips[a] for a in ins.args]
                )
            elif ins.op == "winner":
                loop_value = _copied(values, ins.args[:1])[0]
                value = self.b.emit("winner", loop_value)
                L = self.constant_if(self._winners[loop_value])
            else:
                value, L = self._copy_one(
                    ins, _copied(values, ins.args), [lips[a] for a in ins.args]
                )
            values.append(value)
            lips.append(L)
        return values, lips

    def _copy_one(
        self, ins: Instr, args: list[int], arg_lips: list[int | None]
    ) -> tuple[int, int | None]:
        """(value, L) of one copied instruction."""
        if ins.op == "point":
            return self.b.emit(ins.op, imm=ins.imm), self.one
        if ins.op in ("param", "const") or (
            ins.args and all(L is None for L in arg_lips)
        ):
            return self.b.emit(ins.op, *args, imm=ins.imm), None
        if _base_op(ins.op) in MONOTONE:
            # Nondecreasing in every arg: the result lies between the op on the lower ends and on the upper ends.
            lows = [self.low(v, L) for v, L in zip(args, arg_lips)]
            highs = [self.high(v, L) for v, L in zip(args, arg_lips)]
            if ins.op == "clamp_tensor" and arg_lips[0] is not None:
                # clamp(x, lo, hi) is bounded by lo and hi alone: x may be a value without a bound (L = inf or NaN)
                bounded = self.emit("lt", arg_lips[0], self.inf)
                lows[0] = self.emit("select", bounded, lows[0], self.minus_inf)
                highs[0] = self.emit("select", bounded, highs[0], self.inf)
            lo = self.b.emit(ins.op, *lows, imm=ins.imm)
            hi = self.b.emit(ins.op, *highs, imm=ins.imm)
            return self.interval(lo, hi)
        k = self.b.emit(ins.op, *args, imm=ins.imm)
        rule = RULES.get(_base_op(ins.op))
        if rule is None:
            self.unbounded.add(ins.op)
            return k, self.inf
        return k, rule(self, k, args, arg_lips, ins.imm)

    def _loop(
        self, ins: Instr, args: list[int], lips: list[int | None]
    ) -> tuple[int, int]:
        """Bound of a loop (min over items of body(args, item row)): the interval min of the item bounds.

        The value is the loop itself at the centre (so winner / table_at read the same item as the
        field). One item wins on the whole box if its upper end is below every other item's lower end.
        """
        loop = ins.imm
        if loop.n_hoisted:
            raise ValueError(
                "bounds need the unsplit tape (a loop with per-design item tables)"
            )
        k = self.b.emit("loop", *args, imm=loop)
        lows, highs = [], []
        out = dict(loop.body.outputs)["f"]
        for i in range(loop.n_items):
            row: list[tuple[int, int | None]] = [
                (self.b.const(v), None)
                for v in loop.table[i * loop.width : (i + 1) * loop.width]
            ]
            values, item_lips = self.copy(loop.body, inputs=list(zip(args, lips)) + row)
            value = values[out]
            assert value is not None, "the loop body output is needed"
            lows.append(self.low(value, item_lips[out]))
            highs.append(self.high(value, item_lips[out]))
        lo, hi = lows[0], highs[0]
        for a, b in zip(lows[1:], highs[1:]):
            lo, hi = self.emit("min", lo, a), self.emit("min", hi, b)
        # one item wins everywhere iff the best upper end is below the second-best lower end
        separated = self.one
        for i in range(loop.n_items):
            others = [lows[j] for j in range(loop.n_items) if j != i]
            if not others:
                break
            second = others[0]
            for o in others[1:]:
                second = self.emit("min", second, o)
            wins = self.emit("lt", highs[i], second)
            separated = wins if i == 0 else self.emit("or", separated, wins)
        self._winners[k] = separated
        # the value is the loop at the centre, inside [lo, hi] like every loop(p): |loop(p) - loop(c)| <= hi - lo
        return k, self.emit("div", self.emit("sub", hi, lo), self.radius)

    def interval(self, lo: int, hi: int) -> tuple[int, int]:
        """(value, L) of the interval [lo, hi]: value = midpoint, L * r = half-width.

        With INTERVAL_ENDS, low and high of this pair are lo and hi themselves (not value -+ L * r, the same
        interval up to rounding): a chain of interval ops (the min / max of a CSG tree) then costs two ops
        per op, and the midpoint and half-width are left only where a rule or the output reads them.
        """
        half = self.b.const(0.5)
        value = self.emit("mul", self.emit("add", lo, hi), half)
        L = self.emit(
            "div", self.emit("mul", self.emit("sub", hi, lo), half), self.radius
        )
        if INTERVAL_ENDS:
            self._ends[(value, L)] = (lo, hi)
        return value, L

    # helpers on (value, L) pairs
    def emit(self, op: str, *args: int) -> int:
        """Append an instruction."""
        return self.b.emit(op, *args)

    def lip(self, L: int | None) -> int:
        """L as an instruction (None -> 0)."""
        return self.zero if L is None else L

    def spread(self, L: int | None) -> int:
        """L * r: half-width of the pseudo-interval."""
        return self.zero if L is None else self.emit("mul", L, self.radius)

    def low(self, v: int, L: int | None) -> int:
        """Lower end of the pseudo-interval."""
        if L is None:
            return v
        ends = self._ends.get((v, L))
        return ends[0] if ends is not None else self.emit("sub", v, self.spread(L))

    def high(self, v: int, L: int | None) -> int:
        """Upper end of the pseudo-interval."""
        if L is None:
            return v
        ends = self._ends.get((v, L))
        return ends[1] if ends is not None else self.emit("add", v, self.spread(L))

    def abs_max(self, v: int, L: int | None) -> int:
        """Largest |value| on the tile."""
        return (
            self.emit("abs", v)
            if L is None
            else self.emit("add", self.emit("abs", v), self.spread(L))
        )

    def abs_min(self, v: int, L: int | None) -> int:
        """Smallest |value| on the tile (0 if the interval contains 0)."""
        if L is None:
            return self.emit("abs", v)
        return self.emit(
            "max",
            self.emit("max", self.low(v, L), self.emit("neg", self.high(v, L))),
            self.zero,
        )

    def add_lips(self, lips: list[int | None]) -> int | None:
        """Sum of bounds (None = 0)."""
        present = [L for L in lips if L is not None]
        if not present:
            return None
        out = present[0]
        for L in present[1:]:
            out = self.emit("add", out, L)
        return out

    def finite_if(self, condition: int, L: int) -> int:
        """L where condition holds on the tile, else inf."""
        return self.emit("select", condition, L, self.inf)

    def constant_if(self, condition: int) -> int:
        """L = 0 (value constant on the tile) where condition holds, else inf."""
        return self.emit("select", condition, self.zero, self.inf)

    def all_constant(self, lips: list[int | None]) -> int:
        """1 if every arg is constant on the tile (L == 0), else 0."""
        flags = [self.emit("eq", L, self.zero) for L in lips if L is not None]
        out = flags[0]
        for f in flags[1:]:
            out = self.emit("and", out, f)
        return out


# Rule(bb, out, args, arg_lips) -> L of the output. args = value instructions, arg_lips = their L (None = constant).
# At least one arg depends on the point when a rule is called. All rules hold for finite values.


ALL_AXES = frozenset({0, 1, 2})


def _disjoint(bb) -> bool:
    """True if the args of the current instruction depend on disjoint sets of point axes and each is a
    centre value with a Lipschitz L. Such an arg v changes by at most L * |projection of p - c on its
    axes|, so the args' changes are bounded by orthogonal components of p - c. (An interval-valued arg,
    e.g. a min / max, may differ from its value by L * r even where p - c has no component on its axes.)"""
    if not all(bb.arg_centred):
        return False
    seen: set[int] = set()
    for d in bb.arg_deps:
        if seen & d:
            return False
        seen |= d
    return True


def _sum_rule(bb, out, args, lips, imm=None):
    # Args on disjoint point axes have orthogonal gradients: |grad (a + b)| = sqrt(|grad a|^2 + |grad b|^2).
    if _disjoint(bb) and sum(L is not None for L in lips) > 1:
        return bb.emit(
            "sqrt",
            bb.add_lips([None if L is None else bb.emit("mul", L, L) for L in lips]),
        )
    return bb.add_lips(lips)


def _first_rule(bb, out, args, lips, imm=None):
    # neg, abs, clamp_min, clamp_max, cos, sin: |f'| <= 1 (clamp with a const bound: 1-Lipschitz).
    return lips[0]


def _mul_rule(bb, out, args, lips, imm=None):
    (a, b), (la, lb) = args, lips
    if la is None:
        return bb.emit("mul", bb.emit("abs", a), lb)
    if lb is None:
        return bb.emit("mul", bb.emit("abs", b), la)
    return bb.emit(
        "add",
        bb.emit("mul", bb.abs_max(a, la), lb),
        bb.emit("mul", bb.abs_max(b, lb), la),
    )


def _div_rule(bb, out, args, lips, imm=None):
    # d(a/b) = da / b - a db / b^2: L <= La / min|b| + Lb * max|a| / min|b|^2; inf if 0 can be in b.
    (a, b), (la, lb) = args, lips
    if lb is None:
        return bb.emit("div", la, bb.emit("abs", b))
    b_min = bb.abs_min(b, lb)
    term_b = bb.emit(
        "div", bb.emit("mul", lb, bb.abs_max(a, la)), bb.emit("mul", b_min, b_min)
    )
    L = term_b if la is None else bb.emit("add", bb.emit("div", la, b_min), term_b)
    return bb.finite_if(bb.emit("gt", b_min, bb.zero), L)


def _square_rule(bb, out, args, lips, imm=None):
    return bb.emit(
        "mul", bb.emit("mul", bb.b.const(2.0), bb.abs_max(args[0], lips[0])), lips[0]
    )


def _sqrt_rule(bb, out, args, lips, imm=None):
    low = bb.low(args[0], lips[0])
    L = bb.emit(
        "div",
        lips[0],
        bb.emit("mul", bb.b.const(2.0), bb.emit("sqrt", bb.emit("max", low, bb.zero))),
    )
    return bb.finite_if(bb.emit("gt", low, bb.zero), L)


def _norm_rule(bb, out, args, lips, imm=None):
    # |J^T x / |x|| <= ||J||_2 <= ||J||_F = sqrt(sum L_i^2). Args on disjoint point axes: the rows of J
    # have disjoint supports (orthogonal), so ||J||_2 = max row norm <= max L_i.
    if _disjoint(bb):
        present = [L for L in lips if L is not None]
        out_l = present[0]
        for L in present[1:]:
            out_l = bb.emit("max", out_l, L)
        return out_l
    squares = bb.add_lips([None if L is None else bb.emit("mul", L, L) for L in lips])
    return bb.emit("sqrt", squares)


def _exp_rule(bb, out, args, lips, imm=None):
    return bb.emit("mul", bb.emit("exp", bb.high(args[0], lips[0])), lips[0])


def _log_rule(bb, out, args, lips, imm=None):
    low = bb.low(args[0], lips[0])
    return bb.finite_if(bb.emit("gt", low, bb.zero), bb.emit("div", lips[0], low))


def _floor_rule(bb, out, args, lips, imm=None):
    # Constant on the tile if the whole interval lies in one integer step.
    a, la = args[0], lips[0]
    same = bb.emit(
        "eq", bb.emit("floor", bb.low(a, la)), bb.emit("floor", bb.high(a, la))
    )
    return bb.constant_if(same)


def _compare_rule(bb, out, args, lips, imm=None):
    # eq, lt, gt, le, ge: constant on the tile if the two intervals are disjoint.
    (a, b), (la, lb) = args, lips
    disjoint = bb.emit(
        "or",
        bb.emit("lt", bb.high(a, la), bb.low(b, lb)),
        bb.emit("lt", bb.high(b, lb), bb.low(a, la)),
    )
    return bb.constant_if(disjoint)


def _sign_rule(bb, out, args, lips, imm=None):
    a, la = args[0], lips[0]
    away_from_zero = bb.emit(
        "or",
        bb.emit("gt", bb.low(a, la), bb.zero),
        bb.emit("lt", bb.high(a, la), bb.zero),
    )
    return bb.constant_if(away_from_zero)


def _logic_rule(bb, out, args, lips, imm=None):
    # not, and, or, isnan, table_at: constant on the tile if every arg is.
    return bb.constant_if(bb.all_constant(lips))


def _select_rule(bb, out, args, lips, imm=None):
    # Uniform condition on the tile (L_c == 0): L of the taken side. Else inf.
    (c, _, _), (lc, la, lb) = args, lips
    taken = bb.emit("select", c, bb.lip(la), bb.lip(lb))
    return taken if lc is None else bb.finite_if(bb.emit("eq", lc, bb.zero), taken)


def _reciprocal_rule(bb, out, args, lips, imm=None):
    # |d(1/b)| = |db| / b^2: L <= Lb / min|b|^2; inf if 0 can be in b.
    b_min = bb.abs_min(args[0], lips[0])
    return bb.finite_if(
        bb.emit("gt", b_min, bb.zero),
        bb.emit("div", lips[0], bb.emit("mul", b_min, b_min)),
    )


def _tan_rule(bb, out, args, lips, imm=None):
    # tan' = 1 + tan^2, finite and monotone between poles: on [lo, hi] without a pole (same branch
    # floor((x + pi/2) / pi) at both ends) |tan'| <= 1 + max(tan(lo)^2, tan(hi)^2).
    lo, hi = bb.low(args[0], lips[0]), bb.high(args[0], lips[0])
    half_pi, pi = bb.b.const(1.5707963267948966), bb.b.const(3.141592653589793)
    branch = [
        bb.emit("floor", bb.emit("div", bb.emit("add", x, half_pi), pi))
        for x in (lo, hi)
    ]
    slope = bb.emit(
        "add",
        bb.one,
        bb.emit(
            "max",
            bb.emit("square", bb.emit("tan", lo)),
            bb.emit("square", bb.emit("tan", hi)),
        ),
    )
    return bb.finite_if(
        bb.emit("eq", branch[0], branch[1]), bb.emit("mul", slope, lips[0])
    )


def _power_slope(bb, x, lx, e):
    """Largest |d x^e / dx| = |e| x^(e-1) on the box for x > 0 (monotone in x: max at an end), or inf."""
    lo, hi = bb.low(x, lx), bb.high(x, lx)
    ends = [
        bb.emit("pow", bb.emit("max", end, bb.zero), bb.emit("sub", e, bb.one))
        for end in (lo, hi)
    ]
    slope = bb.emit("mul", bb.emit("abs", e), bb.emit("max", ends[0], ends[1]))
    # x >= 0 on the box and e >= 1 (x^(e-1) bounded at 0), or x > 0 on the box
    ok = bb.emit(
        "or",
        bb.emit("gt", lo, bb.zero),
        bb.emit("and", bb.emit("ge", lo, bb.zero), bb.emit("ge", e, bb.one)),
    )
    return bb.finite_if(ok, bb.emit("mul", slope, lx))


def _pow_rule(bb, out, args, lips, imm=None):
    # x^e with a constant exponent on the box; a varying exponent has no rule here (inf).
    (x, e), (lx, le) = args, lips
    if le is not None:
        bb.unbounded.add("pow (varying exponent)")
        return bb.inf
    return _power_slope(bb, x, lx, e)


def _pow_scalar_rule(bb, out, args, lips, imm=None):
    return _power_slope(bb, args[0], lips[0], bb.b.const(float(imm)))


def _lgamma_rule(bb, out, args, lips, imm=None):
    # lgamma' = digamma, increasing on x > 0, so max |digamma| on [lo, hi] is at an end, and
    # ln x - 1/x < digamma(x) < ln x for x > 0 gives |digamma(x)| <= |ln x| + 1/x. Inf if x <= 0 can occur.
    lo, hi = bb.low(args[0], lips[0]), bb.high(args[0], lips[0])
    ends = [
        bb.emit("add", bb.emit("abs", bb.emit("log", x)), bb.emit("reciprocal", x))
        for x in (lo, hi)
    ]
    return bb.finite_if(
        bb.emit("gt", lo, bb.zero),
        bb.emit("mul", bb.emit("max", ends[0], ends[1]), lips[0]),
    )


def _product_lip(bb, a, la, b, lb):
    """L of a * b (None if both are constant)."""
    if la is None and lb is None:
        return None
    return _mul_rule(bb, None, (a, b), (la, lb))


def _dot_rule(bb, out, args, lips, imm=None):
    # sum_i a_i b_i (fma chain: the same real value)
    k = len(args) // 2
    return bb.add_lips(
        [_product_lip(bb, args[i], lips[i], args[k + i], lips[k + i]) for i in range(k)]
    )


def _cross_rule(bb, out, args, lips, imm=None):
    # component c (imm): a_p b_q - a_q b_p with p = c + 1, q = c + 2 (mod 3)
    c = int(imm)
    p, q = (c + 1) % 3, (c + 2) % 3
    return bb.add_lips(
        [
            _product_lip(bb, args[p], lips[p], args[3 + q], lips[3 + q]),
            _product_lip(bb, args[q], lips[q], args[3 + p], lips[3 + p]),
        ]
    )


def _softmax_rule(bb, out, args, lips, imm=None):
    # y_j = softmax(x)_j: sum_i |dy_j / dx_i| = 2 y_j (1 - y_j) <= 1/2, so L <= max_i L_i / 2.
    present = [L for L in lips if L is not None]
    out_l = present[0]
    for L in present[1:]:
        out_l = bb.emit("max", out_l, L)
    return bb.emit("mul", out_l, bb.b.const(0.5))


def _atan2_rule(bb, out, args, lips, imm=None):
    # d atan2(a, b) = (b da - a db) / (a^2 + b^2): L <= (max|b| La + max|a| Lb) / min(a^2 + b^2); inf at the origin.
    (a, b), (la, lb) = args, lips
    a_min, b_min = bb.abs_min(a, la), bb.abs_min(b, lb)
    r2 = bb.emit("add", bb.emit("mul", a_min, a_min), bb.emit("mul", b_min, b_min))
    top = bb.add_lips(
        [
            None if la is None else bb.emit("mul", bb.abs_max(b, lb), la),
            None if lb is None else bb.emit("mul", bb.abs_max(a, la), lb),
        ]
    )
    return bb.finite_if(bb.emit("gt", r2, bb.zero), bb.emit("div", top, r2))


RULES: dict[str, Callable] = {
    "add": _sum_rule,
    "sub": _sum_rule,
    "neg": _first_rule,
    "id": _first_rule,  # identity at views (frontend, for torch's gradient sum order)
    "detach": _first_rule,  # same value
    "abs": _first_rule,
    "clamp_min": _first_rule,
    "clamp_max": _first_rule,
    "cos": _first_rule,
    "sin": _first_rule,
    "mul": _mul_rule,
    "div": _div_rule,
    "square": _square_rule,
    "sqrt": _sqrt_rule,
    "norm2": _norm_rule,
    "norm3": _norm_rule,
    "exp": _exp_rule,
    "log": _log_rule,
    "floor": _floor_rule,
    "eq": _compare_rule,
    "lt": _compare_rule,
    "gt": _compare_rule,
    "le": _compare_rule,
    "ge": _compare_rule,
    "sign": _sign_rule,
    "not": _logic_rule,
    "and": _logic_rule,
    "or": _logic_rule,
    "isnan": _logic_rule,
    "table_at": _logic_rule,
    "select": _select_rule,
    "reciprocal": _reciprocal_rule,
    "tan": _tan_rule,
    "pow": _pow_rule,
    "pow_scalar": _pow_scalar_rule,
    "lgamma": _lgamma_rule,
    "dot": _dot_rule,
    "cross": _cross_rule,
    "softmax": _softmax_rule,
    "atan2": _atan2_rule,
}
# loop, winner and local are handled by BoundBuilder.copy. No rule (L = inf): iterate, iter_out, iterate_grad,
# softmax_grad.

# Ops that are nondecreasing in every arg: bounded by intervals (BoundBuilder._copy_one), not by a rule.
# This is tighter than max(L_i) around the centre value: max(a, b) keeps the larger lower end.
MONOTONE = {"min", "max", "min_first", "max_first", "logsumexp", "clamp_tensor"}
# low / high of an interval pair (e.g. a min / max) are its own ends, not value -+ L * r (BoundBuilder.interval).
INTERVAL_ENDS = (
    False  # option: changes the bound bits (not the field), -20% bound code on lidar
)


def _base_op(op: str) -> str:
    """Op family: logsumexp{k} -> logsumexp, dot{k} -> dot, softmax{k} -> softmax (norm2 / norm3 keep their name)."""
    for family in ("logsumexp", "dot", "softmax"):
        if op.startswith(family) and op[len(family) :].isdigit():
            return family
    return op


def _copied(values: list[int | None], args: tuple[int, ...]) -> list[int]:
    """values[a] per arg. The args of a needed instruction are needed too, so they were copied (not None)."""
    out = []
    for a in args:
        value = values[a]
        assert value is not None, f"value {a} was skipped but is read"
        out.append(value)
    return out


def _needed(tape: Tape) -> set[int]:
    """Instructions the outputs need."""
    needed = {k for _, k in tape.outputs}
    for k in reversed(range(len(tape.instrs))):
        if k in needed:
            needed.update(tape.instrs[k].args)
    return needed
