"""Instruction order of a forward tape that keeps few values live (fewer registers, fewer spills).

schedule() puts every value right before its first use: a depth-first walk from the outputs, args in
order (post-order). Ops are pure, so any order that keeps args before their users gives the same
values; with --fmad=false the kernel gives the same bits too. The CUDA runtime applies it to forward
kernels only (runtime_cuda.forward_source): on reverse tapes the backward part needs most forward
values anyway, and the measured kernels got slower (torchcad/compiler/README.md, Registers).

max_live() estimates the registers a tape needs: the most values live at one point of the order.
The CUDA runtime caps the registers of a forward kernel when this is high (runtime_cuda.REGISTER_CAP).

Loop and iterate instructions are units: their bodies keep their order.
"""

from torchcad.compiler.ir import Instr, Tape


def dfs_order(tape: Tape) -> list[int]:
    """Post-order of a depth-first walk from the outputs (in output order), args in order.

    Each value comes right before its first use. Instructions that no output needs go last, in
    tape order.

    Args:
        tape: Tape.

    Returns:
        Instruction indices, each once; args always before their users.
    """
    instrs = tape.instrs
    done = bytearray(len(instrs))
    order: list[int] = []
    for root in [k for _, k in tape.outputs] + list(range(len(instrs))):
        if done[root]:
            continue
        stack = [(root, False)]
        while stack:
            k, expanded = stack.pop()
            if done[k]:
                continue
            if expanded:
                done[k] = 1
                order.append(k)
                continue
            stack.append((k, True))
            stack.extend(
                (a, False) for a in reversed(instrs[k].args) if not done[a]
            )  # first arg on top
    return order


def schedule(tape: Tape) -> Tape:
    """The tape in dfs_order, instructions renumbered (same values, same output names and order).

    Args:
        tape: Tape.

    Returns:
        Reordered tape.
    """
    order = dfs_order(tape)
    new_index = [0] * len(order)
    for position, k in enumerate(order):
        new_index[k] = position
    instrs = tuple(
        Instr(ins.op, tuple(new_index[a] for a in ins.args), ins.imm)
        for ins in (tape.instrs[k] for k in order)
    )
    out = Tape(
        instrs, tuple((name, new_index[k]) for name, k in tape.outputs), tape.n_params
    )
    out.validate()
    return out


def max_live(tape: Tape) -> int:
    """Most values live at once in tape order: defined and still needed by a later instruction or an output.

    Constants do not count (they are literals in the kernel). A loop or iterate counts as one value.

    Args:
        tape: Tape.

    Returns:
        Number of values.
    """
    n = len(tape.instrs)
    last = [-1] * n
    for k, ins in enumerate(tape.instrs):
        for a in ins.args:
            last[a] = k
    for _, k in tape.outputs:
        last[k] = n
    change = [0] * (n + 2)
    for k, ins in enumerate(tape.instrs):
        if ins.op != "const" and last[k] > k:
            change[k] += 1
            change[last[k]] -= 1  # free after its last use
    live = best = 0
    for delta in change:
        live += delta
        best = max(best, live)
    return best
