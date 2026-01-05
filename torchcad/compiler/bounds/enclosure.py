"""Enclosure tape of a field: for a box (centre = the point inputs, half-diagonal r = local slot 0) the tape
outputs v and L with |f(p) - v| <= L * r for every p in the box (in exact arithmetic; add a rounding margin).

f has no zero in the box if |v| > L * r. One tape serves every box size (octree levels, tiles).
"""

from torchcad.compiler.bounds.builder import BoundBuilder
from torchcad.compiler.ir import Tape, TapeBuilder, keep_outputs
from torchcad.compiler.passes import cse

ROUNDING = 1e-5  # relative margin callers add to L * r (fp32 rounding of the field and of the bound)


def enclosure(tape: Tape) -> tuple[Tape, frozenset[str]]:
    """Enclosure tape of a single-output tape.

    Args:
        tape: Field tape (unsplit: a loop with per-design item tables has no bound), one output.

    Returns:
        (tape with outputs "v" and "L", ops copied without a rule). If the set is not empty, the tape
        returns L = +inf on every box (the body is not certified).
    """
    b = TapeBuilder()
    bb = BoundBuilder(b)
    values, lips = bb.copy(tape)
    out = tape.outputs[0][1]
    if (
        bb.unbounded
    ):  # an op without a rule: L = inf on (almost) every box; keep the kernel small
        trivial = TapeBuilder()
        trivial.emit("local", imm=0)
        trivial.output("v", trivial.const(0.0))
        trivial.output("L", trivial.emit("div", trivial.const(1.0), trivial.const(0.0)))
        return trivial.build(), frozenset(bb.unbounded)
    value = values[out]
    assert value is not None, "the output is needed"
    b.output("v", value)
    b.output("L", bb.lip(lips[out]))
    return keep_outputs(cse(b.build()), ["v", "L"]), frozenset(bb.unbounded)
