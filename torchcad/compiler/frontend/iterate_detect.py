"""Loop plans for marked fixed-count iterations (fixed_iterations): one step -> one iterate instruction.

iterate_region records a marked step once and builds its iterate instruction (torchcad/compiler/macros/iterate.py)
from a Plan: per position in the step and per arg, how the step reads it (Slot):
- the same position of the same step (internal),
- the same outer value (invariant; consts are copied into the body),
- the same position of the previous step, and step 0 an outer value (carry; the outer value is its init).
Values of the last step read after the loop become loop outputs.

The earlier search that re-rolled repeated blocks of any finished tape (tandem repeats of the unrolled tape) is
removed: loops the compiler should roll are marked (fixed_iterations: bezier surfaces, CST solvers); an unmarked
Python loop is unrolled on the tape. unrolled() turns rolling off (test oracle: rolled == unrolled bit for bit).
"""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass

from torchcad.compiler.ir import Instr, TapeBuilder
from torchcad.compiler.macros.iterate import Iterate

ENABLED = True

Slot = tuple[
    str, int
]  # ("internal", offset) | ("carry", offset) | ("invariant", outer value)


@contextmanager
def unrolled() -> Iterator[None]:
    """Turn loop rolling off inside the with block (marked steps are unrolled; to compare with the unrolled tape)."""
    global ENABLED
    saved, ENABLED = ENABLED, False
    try:
        yield
    finally:
        ENABLED = saved


@dataclass(frozen=True)
class Plan:
    """One rolled loop.

    Attributes:
        start: Position (in the compute sequence) of step 0's first instruction.
        period: Compute instructions per step.
        steps: Number of steps.
        slots: Per position in a step, per arg: how it is read (see Slot).
        carries: Positions whose value the next step reads, in carry order.
        inits: Outer value of each carry for step 0 (same order).
        outputs: Positions that become loop outputs: the carries, then values read after the loop.
    """

    start: int
    period: int
    steps: int
    slots: tuple[tuple[Slot, ...], ...]
    carries: tuple[int, ...]
    inits: tuple[int, ...]
    outputs: tuple[int, ...]

    @property
    def size(self) -> int:
        """Number of compute instructions the plan replaces."""
        return self.period * self.steps


def iterate_of(
    instrs: Sequence[Instr], compute: list[int], plan: Plan
) -> tuple[Iterate, list[int]]:
    """The loop of a plan and its invariants (outer values, slot order).

    Args:
        instrs: Instructions of the tape (or builder) that holds the plan's region.
        compute: Index in instrs of each compute position the plan refers to.
        plan: The plan.

    Returns:
        (loop, invariant values). Raises ValueError if the loop is malformed (Iterate.validate).
    """
    b = TapeBuilder()
    carry_slot = {o: c for c, o in enumerate(plan.carries)}
    invariants: list[int] = []
    values: list[int] = []
    for off, row in enumerate(plan.slots):
        ins = instrs[compute[plan.start + off]]
        args = []
        for kind, x in row:
            if kind == "internal":
                args.append(values[x])
            elif kind == "carry":
                args.append(b.emit("local", imm=carry_slot[x]))
            elif instrs[x].op == "const":
                args.append(b.const(instrs[x].imm))
            else:
                if x not in invariants:
                    invariants.append(x)
                args.append(
                    b.emit("local", imm=len(plan.carries) + invariants.index(x))
                )
        values.append(b.emit(ins.op, *args, imm=ins.imm))
    for j, off in enumerate(plan.outputs):
        b.output(f"o{j}", values[off])
    it = Iterate(
        b.build(), plan.steps, len(plan.carries), len(invariants), len(plan.outputs)
    )
    it.validate()
    return it, invariants
