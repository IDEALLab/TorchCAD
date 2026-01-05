"""Fixed-count iteration (macro-op step 3): one tape instruction runs a body tape n times with carried state.

    x_0 = inits;  x_{s+1} = body(x_s, invariants)  for s = 0 .. n-1

Instructions (see ops.py):
- iterate(inits..., invariants..., imm=Iterate): runs the loop. Its own value is not used.
- iter_out(loop, imm=j): output j of the last step (outputs 0..C-1 are the carries).
- iterate_grad(loop, inputs..., output adjoints..., input adjoint inits..., imm=Iterate): reverse of the loop.
  iter_out(grad, imm=s) is then the adjoint of input s (carry inits, then invariants).

Body tape: local slots 0..C-1 = carries, C..C+I-1 = invariants; outputs "o0".."o{m-1}":
o_j (j < C) is carry j of the next step, the others are extra values of the last step that
the outer tape uses. The body reads no point or param (they are invariants).

Reverse (generic, step by step): the forward loop stores the input carries of every step
(per thread, n * C values; local memory in CUDA). iterate_grad runs the body's reverse
for s = n-1 .. 0. The reverse body continues three running adjoints, so the sums are
added in the same order as ad.reverse on the unrolled tape (same bits):
- output adjoints: from the outer tape at the last step, then the carry adjoints of step s+1,
- invariant adjoints: start at the outer tape's adjoint, the body adds its uses to it,
- carry-init adjoints: start at the outer tape's adjoint at step 0, at 0 on the other steps.
Deviation: a missing adjoint is passed as +0, so an exactly zero gradient can get the
other sign of zero than in eager (-0 + +0 = +0).
"""

from dataclasses import dataclass
from functools import cache

import torch
from torch import Tensor

from torchcad.compiler import interp
from torchcad.compiler.ad import reverse
from torchcad.compiler.ir import Instr, Tape, TapeBuilder, keep_outputs
from torchcad.compiler.ops import Emit


@dataclass(frozen=True)
class Iterate:
    """A loop with carried state, run a fixed number of times.

    Attributes:
        body: Step tape (see module docstring).
        n_steps: Number of steps n >= 1.
        n_carry: Number of carries C >= 1.
        n_inv: Number of invariants I.
        n_out: Number of body outputs m >= C.
    """

    body: Tape
    n_steps: int
    n_carry: int
    n_inv: int
    n_out: int

    @property
    def n_in(self) -> int:
        """Number of loop inputs C + I."""
        return self.n_carry + self.n_inv

    def validate(self) -> None:
        """Raise ValueError if the loop is malformed."""
        if self.n_steps < 1 or self.n_carry < 1 or self.n_out < self.n_carry:
            raise ValueError(
                f"bad iterate sizes: steps {self.n_steps}, carries {self.n_carry}, outputs {self.n_out}"
            )
        outputs = dict(self.body.outputs)
        out_instrs = [outputs[f"o{j}"] for j in range(self.n_out) if f"o{j}" in outputs]
        if len(set(out_instrs)) != self.n_out:
            raise ValueError("iterate body needs distinct outputs o0 .. o{m-1}")
        read = set()
        for ins in self.body.instrs:
            if ins.op in ("point", "param"):
                raise ValueError(
                    f"iterate body reads {ins.op}: pass it as an invariant"
                )
            if ins.op == "local":
                read.add(ins.imm)
        if read != set(range(self.n_in)):
            raise ValueError(
                f"iterate body must read each local slot 0 .. {self.n_in - 1} (reads {sorted(read)})"
            )
        if any(self.body.instrs[k].op == "local" for k in out_instrs):
            raise ValueError("iterate body output is an input slot")


def emit_iterate(
    b: TapeBuilder, it: Iterate, inits: list[int], invariants: list[int]
) -> list[int]:
    """Append an iterate instruction and one iter_out per output.

    Args:
        b: Builder of the outer tape.
        it: The loop.
        inits: Initial carry values (C).
        invariants: Invariant values (I).

    Returns:
        Outer value of each body output (m), from the last step.
    """
    if len(inits) != it.n_carry or len(invariants) != it.n_inv:
        raise ValueError(f"iterate takes {it.n_carry} inits and {it.n_inv} invariants")
    k = b.emit("iterate", *inits, *invariants, imm=it)
    return [b.emit("iter_out", k, imm=j) for j in range(it.n_out)]


@cache
def unroll(tape: Tape, only: frozenset[int] | None = None) -> Tape:
    """The tape with iterate loops written out step by step.

    Same values and outputs (rolled == unrolled bit for bit). The double backward is built on this tape:
    the reverse of a loop (iterate_grad) has no reverse rule of its own, so a second derivative through
    a rolled loop is not available.

    Args:
        tape: Forward tape (no iterate_grad).
        only: Indices of the iterate instructions to unroll (None: all); the others stay rolled.

    Returns:
        The tape itself if nothing is unrolled, else the new tape.
    """
    if not any(
        ins.op == "iterate" and (only is None or k in only)
        for k, ins in enumerate(tape.instrs)
    ):
        return tape
    b = TapeBuilder()
    new: dict[int, int] = {}
    outs_of: dict[int, list[int]] = {}
    for k, ins in enumerate(tape.instrs):
        if ins.op == "iterate" and (only is None or k in only):
            it: Iterate = ins.imm
            body = unroll(it.body)
            names = dict(body.outputs)
            state = [
                new[a] for a in ins.args
            ]  # carries, then invariants (local slots of the body)
            for _ in range(it.n_steps):
                step: dict[int, int] = {}
                for j, bins in enumerate(body.instrs):
                    if bins.op == "local":
                        step[j] = state[bins.imm]
                    else:
                        step[j] = b.emit(
                            bins.op, *(step[a] for a in bins.args), imm=bins.imm
                        )
                outs = [step[names[f"o{j}"]] for j in range(it.n_out)]
                state = outs[: it.n_carry] + state[it.n_carry :]
            outs_of[k] = outs
            new[k] = b.const(
                0.0
            )  # the iterate's own value is never read (only iter_out)
        elif ins.op == "iter_out" and ins.args[0] in outs_of:
            new[k] = outs_of[ins.args[0]][ins.imm]
        elif ins.op == "iterate_grad":
            raise ValueError("unroll takes a forward tape (it has an iterate_grad)")
        else:
            new[k] = b.emit(ins.op, *(new[a] for a in ins.args), imm=ins.imm)
    for name, k in tape.outputs:
        b.output(name, new[k])
    b.n_params = max(b.n_params, tape.n_params)
    return b.build()


@cache
def differentiated_loops(tape: Tape) -> frozenset[int]:
    """Iterate instructions of a forward tape that its VJP reverses (iterate_grad): the loops a gradient flows
    through. Loops behind detach (e.g. a Newton solve with the envelope gradient) have none."""
    b = TapeBuilder.from_tape(tape)
    s = None
    for j, (_, k) in enumerate(tape.outputs):
        term = b.emit("mul", b.emit("local", imm=j), k)
        s = term if s is None else b.emit("add", s, term)
    assert s is not None, "the tape has no outputs"
    b.output("_s", s)
    grad = reverse(b.build(), "_s")
    return frozenset(ins.args[0] for ins in grad.instrs if ins.op == "iterate_grad")


@cache
def body_grad(it: Iterate) -> Tape:
    """Reverse of one step.

    Local slots: 0..n_in-1 the step's inputs, n_in..n_in+m-1 the adjoints of the outputs,
    n_in+m..2*n_in+m-1 the running adjoints of the inputs. Outputs "grad_local{s}" for
    s < n_in: the new running adjoint of input s.
    """
    outputs = dict(it.body.outputs)
    seeds = {outputs[f"o{j}"]: it.n_in + j for j in range(it.n_out)}
    seeds |= {
        k: it.n_in + it.n_out + ins.imm
        for k, ins in enumerate(it.body.instrs)
        if ins.op == "local"
    }
    grad = reverse(it.body, None, seeds=seeds)
    return keep_outputs(grad, [f"grad_local{s}" for s in range(it.n_in)])


def reverse_rule(emit: Emit, tape: Tape, k: int, adjoint: dict[int, int]) -> None:
    """ad.reverse step for an iterate instruction: emit iterate_grad if an output has an adjoint.

    Args:
        emit: Emit function of the gradient tape builder.
        tape: Forward tape.
        k: Index of the iterate instruction.
        adjoint: Adjoint per forward value so far (updated in place for the loop's args).
    """
    ins = tape.instrs[k]
    it: Iterate = ins.imm
    if k in adjoint:
        raise ValueError(f"iterate {k}: its own value is used; use iter_out")
    users: dict[int, int] = {}
    for j, other in enumerate(tape.instrs[k + 1 :], k + 1):
        if other.op == "iter_out" and other.args[0] == k:
            if other.imm in users:
                raise ValueError(f"iterate {k}: output {other.imm} read twice")
            users[other.imm] = j
    seeds = [adjoint.get(users[j]) if j in users else None for j in range(it.n_out)]
    if all(s is None for s in seeds):
        return  # no adjoint reaches the loop (e.g. behind detach)
    if len(set(ins.args)) != len(ins.args):
        raise NotImplementedError(f"iterate {k}: an outer value is passed twice")
    zero = emit("const", imm=0.0)
    acc = [adjoint.get(a, zero) for a in ins.args]
    grad = emit(
        "iterate_grad",
        k,
        *ins.args,
        *[zero if s is None else s for s in seeds],
        *acc,
        imm=it,
    )
    for s, a in enumerate(ins.args):
        adjoint[a] = emit("iter_out", grad, imm=s)


# ---- reference interpretation ----


def interp_instr(
    k: int,
    ins: Instr,
    values: list[Tensor],
    multi: dict[int, tuple[list[Tensor], list[list[Tensor]] | None]],
    points: Tensor,
    params: Tensor,
) -> Tensor:
    """interp.run step for iterate, iterate_grad and iter_out.

    Args:
        k: Instruction index.
        ins: The instruction.
        values: Values of the earlier instructions.
        multi: Per iterate / iterate_grad instruction: (outputs, stored carries). Filled in place.
        points, params: As in interp.run.

    Returns:
        The instruction's value (a dummy 0 for iterate and iterate_grad).
    """
    if ins.op == "iter_out":
        return multi[ins.args[0]][0][ins.imm]
    it: Iterate = ins.imm
    zero = torch.zeros((), dtype=points.dtype, device=points.device)
    if ins.op == "iterate":
        carries = [values[a] for a in ins.args[: it.n_carry]]
        invariants = [values[a] for a in ins.args[it.n_carry :]]
        stored = []
        for _ in range(it.n_steps):
            stored.append(carries)
            out = interp.run(it.body, points, params, local=carries + invariants)
            outs = [out[f"o{j}"] for j in range(it.n_out)]
            carries = outs[: it.n_carry]
        multi[k] = (outs, stored)
        return zero
    stored_carries = multi[ins.args[0]][1]
    assert stored_carries is not None, (
        "iterate_grad reads the carries its iterate stored"
    )
    args = [values[a] for a in ins.args[1:]]
    inputs, seeds, acc = (
        args[: it.n_in],
        args[it.n_in : it.n_in + it.n_out],
        args[it.n_in + it.n_out :],
    )
    invariants, acc_carry, acc_inv = (
        inputs[it.n_carry :],
        acc[: it.n_carry],
        acc[it.n_carry :],
    )
    rev = body_grad(it)
    for step in reversed(range(it.n_steps)):
        carry_acc = acc_carry if step == 0 else [zero] * it.n_carry
        out = interp.run(
            rev,
            points,
            params,
            local=stored_carries[step] + invariants + seeds + carry_acc + acc_inv,
        )
        grads = [out[f"grad_local{s}"] for s in range(it.n_in)]
        acc_inv = grads[it.n_carry :]
        seeds = grads[: it.n_carry] + [zero] * (it.n_out - it.n_carry)
    multi[k] = (grads, None)
    return zero


# ---- C code (CUDA and C++) ----


def c_lines(tape: Tape, k: int, indent: str) -> list[str]:
    """C code for an iterate or iterate_grad instruction: a real for loop (#pragma unroll 1).

    emit_cuda uses it.

    Outputs go to v{k}_o{j}. A forward loop that an iterate_grad of the same tape reads
    stores its input carries per step in st{k}[step * C + c].

    Args:
        tape: Tape that holds the instruction (the outer code block).
        k: Instruction index.
        indent: Indent of the lines.

    Returns:
        C lines.
    """
    from torchcad.compiler.backends.cuda.emit import (
        body_lines,  # emit_cuda imports this module lazily
    )

    ins = tape.instrs[k]
    it: Iterate = ins.imm
    c_n, i_n, m_n, n_in = it.n_carry, it.n_inv, it.n_out, it.n_in
    if ins.op == "iterate":
        stored = any(
            other.op == "iterate_grad" and other.args[0] == k for other in tape.instrs
        )
        lines = [
            f"{indent}scalar_t v{k} = 0;",
            f"{indent}scalar_t "
            + ", ".join(f"v{k}_o{j} = 0" for j in range(m_n))
            + ";",
        ]
        if stored:
            lines.append(f"{indent}scalar_t st{k}[{it.n_steps * c_n}];")
        lines += [indent + "{", f"{indent}  scalar_t loc[{n_in}];"]
        lines += [f"{indent}  loc[{s}] = v{a};" for s, a in enumerate(ins.args)]
        lines += [
            f"{indent}  #pragma unroll 1",
            f"{indent}  for (int it = 0; it < {it.n_steps}; ++it) {{",
        ]
        if stored:
            lines += [
                f"{indent}    st{k}[it * {c_n} + {c}] = loc[{c}];" for c in range(c_n)
            ]
        lines += body_lines(
            it.body, {f"o{j}": f"v{k}_o{j}" for j in range(m_n)}, indent + "    "
        )
        lines += [f"{indent}    loc[{c}] = v{k}_o{c};" for c in range(c_n)]
        return lines + [f"{indent}  }}", indent + "}"]

    fwd, args = ins.args[0], ins.args[1:]
    invariants, seeds, acc = args[c_n:n_in], args[n_in : n_in + m_n], args[n_in + m_n :]
    seed_slot, acc_slot = n_in, n_in + m_n
    lines = [
        f"{indent}scalar_t v{k} = 0;",
        f"{indent}scalar_t " + ", ".join(f"v{k}_o{s} = 0" for s in range(n_in)) + ";",
    ]
    lines += [indent + "{", f"{indent}  scalar_t loc[{2 * n_in + m_n}];"]
    lines += [f"{indent}  loc[{c_n + i}] = v{a};" for i, a in enumerate(invariants)]
    lines += [f"{indent}  loc[{seed_slot + j}] = v{a};" for j, a in enumerate(seeds)]
    lines += [
        f"{indent}  loc[{acc_slot + c_n + i}] = v{a};" for i, a in enumerate(acc[c_n:])
    ]
    lines += [
        f"{indent}  #pragma unroll 1",
        f"{indent}  for (int it = {it.n_steps - 1}; it >= 0; --it) {{",
    ]
    lines += [f"{indent}    loc[{c}] = st{fwd}[it * {c_n} + {c}];" for c in range(c_n)]
    lines += [
        f"{indent}    loc[{acc_slot + c}] = it == 0 ? v{acc[c]} : (scalar_t)0;"
        for c in range(c_n)
    ]
    lines += body_lines(
        body_grad(it),
        {f"grad_local{s}": f"v{k}_o{s}" for s in range(n_in)},
        indent + "    ",
    )
    lines += [
        f"{indent}    loc[{acc_slot + c_n + i}] = v{k}_o{c_n + i};" for i in range(i_n)
    ]
    lines += [
        f"{indent}    loc[{seed_slot + j}] = {f'v{k}_o{j}' if j < c_n else '(scalar_t)0'};"
        for j in range(m_n)
    ]
    return lines + [f"{indent}  }}", indent + "}"]
