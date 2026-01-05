"""Scalar tape IR: a flat list of instructions in SSA form.

Instruction k computes value k. Its args are indices of earlier instructions.
The tape knows nothing about torch tensors or devices.
"""

from dataclasses import dataclass

from torchcad.compiler.ops import INPUT_OPS, OPS, Imm


@dataclass(frozen=True)
class Instr:
    """One tape instruction.

    Attributes:
        op: Name of an op in ops.OPS.
        args: Indices of earlier instructions.
        imm: Immediate (axis, param slot, const value, clamp bound; a Loop for loop ops).
    """

    op: str
    args: tuple[int, ...] = ()
    imm: Imm = None


@dataclass(frozen=True)
class Tape:
    """A finished tape.

    Attributes:
        instrs: Instructions in evaluation order.
        outputs: (name, instruction index) per output.
        n_params: Width P of the [B, P] parameter buffer.
    """

    instrs: tuple[Instr, ...]
    outputs: tuple[tuple[str, int], ...]
    n_params: int

    def __hash__(self) -> int:
        """Hash once, then reuse it. runtime_cuda.run looks up its kernel cache by tape on every call,
        and hashing thousands of Instr dataclasses costs ~0.2 ms per lookup."""
        if "_hash" not in self.__dict__:
            object.__setattr__(
                self, "_hash", hash((self.instrs, self.outputs, self.n_params))
            )
        return self.__dict__["_hash"]

    def validate(self) -> None:
        """Raise ValueError if the tape is malformed."""
        for k, ins in enumerate(self.instrs):
            if ins.op not in OPS:
                raise ValueError(f"instr {k}: unknown op {ins.op!r}")
            if OPS[ins.op].arity >= 0 and len(ins.args) != OPS[ins.op].arity:
                raise ValueError(
                    f"instr {k}: {ins.op} takes {OPS[ins.op].arity} args, got {len(ins.args)}"
                )
            if any(not 0 <= a < k for a in ins.args):
                raise ValueError(
                    f"instr {k}: arg not an earlier instruction: {ins.args}"
                )
            if ins.op == "point" and ins.imm not in (0, 1, 2):
                raise ValueError(f"instr {k}: point axis must be 0, 1 or 2")
            if ins.op == "param" and not 0 <= ins.imm < self.n_params:
                raise ValueError(
                    f"instr {k}: param slot {ins.imm} outside [0, {self.n_params})"
                )
        for name, k in self.outputs:
            if not 0 <= k < len(self.instrs):
                raise ValueError(f"output {name!r}: bad instruction index {k}")


class TapeBuilder:
    """Appends instructions. Merges duplicate input ops (point, param, const) only.

    Compute ops are never merged. Eager autograd backpropagates each tensor
    element on its own, and sums at a value only the uses of that one value.
    If two equal computations shared one tape value, reverse() would sum their
    adjoints before the backward rule ((g1 + g2) * b instead of g1 * b + g2 * b)
    and the gradient bits would differ (seen on lidar_module, 1 ulp).
    passes.cse merges compute ops later, after AD, right before codegen.
    """

    def __init__(self) -> None:
        self.instrs: list[Instr] = []
        self.outputs: list[tuple[str, int]] = []
        self.n_params = 0
        self._seen: dict[Instr, int] = {}

    @classmethod
    def from_tape(cls, tape: Tape) -> "TapeBuilder":
        """Builder that starts with the instructions of a tape (no outputs)."""
        b = cls()
        for k, ins in enumerate(tape.instrs):
            b.instrs.append(ins)
            if ins.op in INPUT_OPS:
                b._seen.setdefault(ins, k)
        b.n_params = tape.n_params
        return b

    def emit(self, op: str, *args: int, imm: Imm = None) -> int:
        """Append an instruction. An input op identical to an earlier one returns that one.

        Args:
            op: Op name.
            *args: Indices of earlier instructions.
            imm: Immediate for input ops.

        Returns:
            Index of the instruction.
        """
        ins = Instr(op, tuple(args), imm)
        if op not in INPUT_OPS:
            self.instrs.append(ins)
            return len(self.instrs) - 1
        if ins not in self._seen:
            self._seen[ins] = len(self.instrs)
            self.instrs.append(ins)
        return self._seen[ins]

    def point(self, axis: int) -> int:
        """Point coordinate along axis 0, 1 or 2."""
        return self.emit("point", imm=axis)

    def param(self, slot: int) -> int:
        """Value from the parameter buffer at this slot."""
        self.n_params = max(self.n_params, slot + 1)
        return self.emit("param", imm=slot)

    def const(self, value: float) -> int:
        """Constant value."""
        return self.emit("const", imm=float(value))

    def truncate(self, length: int) -> list[Instr]:
        """Remove the instructions from index `length` on (frontend: a marked loop step re-emitted as a loop).

        Args:
            length: Number of instructions to keep. No output may refer to a removed one.

        Returns:
            The removed instructions, in order.
        """
        removed = self.instrs[length:]
        del self.instrs[length:]
        self._seen = {ins: k for ins, k in self._seen.items() if k < length}
        return removed

    def output(self, name: str, k: int) -> None:
        """Mark instruction k as a named output."""
        self.outputs.append((name, k))

    def build(self) -> Tape:
        """Freeze and validate the tape."""
        tape = Tape(tuple(self.instrs), tuple(self.outputs), self.n_params)
        tape.validate()
        return tape


def keep_outputs(tape: Tape, names: list[str]) -> Tape:
    """Tape with only the named outputs and the instructions they need (dead code removed).

    Args:
        tape: Source tape.
        names: Output names to keep, in this order.

    Returns:
        New tape; instructions keep their relative order.
    """
    outputs = dict(tape.outputs)
    needed = {outputs[name] for name in names}
    for k in reversed(range(len(tape.instrs))):
        if k in needed:
            needed.update(tape.instrs[k].args)
    new_index: dict[int, int] = {}
    instrs: list[Instr] = []
    for k, ins in enumerate(tape.instrs):
        if k in needed:
            new_index[k] = len(instrs)
            instrs.append(Instr(ins.op, tuple(new_index[a] for a in ins.args), ins.imm))
    kept = Tape(
        tuple(instrs),
        tuple((name, new_index[outputs[name]]) for name in names),
        tape.n_params,
    )
    kept.validate()
    return kept
