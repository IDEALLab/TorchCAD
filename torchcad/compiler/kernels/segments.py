"""Segmented reverse: the backward of one big body as several code blocks with the same bits.

A body whose reverse is one big block compiles as one big function (NVRTC time grows faster than linear
in the block size; lidar_module: one 1.6 s block). Here the body's forward tape is cut into K consecutive
segments. A value of one segment that a later segment reads is a *boundary* value; it gets two local
slots: its value (B) and its running adjoint (A). The blocks, in kernel order:

    fwd 1 .. fwd K-1   segment s: recompute it from its boundary inputs, store its boundary values in B
    rev K .. rev 1     segment s: recompute it, run its reverse; adjoints of its own boundary values start
                       from A, adjoints of its boundary inputs are stored to A

Point and param adjoints chain through the caller's locals (as blocks.reverse_chain does across bodies).

Same bits as the reverse of the whole body (ad.reverse): every value is computed by the same ops from the
same inputs, and every adjoint is the same chain of adds in the same order. ad.reverse adds the
contributions to a value in reverse instruction order, the first one without a leading 0 + (adjoint =
grad). Here the contributions from later segments come first (those segments run first), and an A slot is
only read once a later segment reached it (ad.reverse's `reached`): a value no later segment reached starts
its chain fresh, as in the whole reverse.

Cuts never separate an instruction from the multi-output instruction it reads by name (iter_out of an
iterate, winner of a loop) or split a group of a grouped op (dot, cross, softmax: contract.group).
"""

import itertools
from dataclasses import dataclass

from torchcad.compiler.ad import reverse
from torchcad.compiler.ir import Tape, TapeBuilder
from torchcad.compiler.ops import INPUT_OPS, OPS

_NAMED_READS = (
    "iter_out",
    "winner",
)  # C code names its arg's scope (v{k}_o{j}, w{k}): same block as the arg


@dataclass(frozen=True)
class Segmented:
    """Blocks of a segmented reverse (see module docstring).

    Attributes:
        forward: (tape, {output name: local slot}) per forward block, in kernel order.
        reverse: (tape, {output name: local slot}) per reverse block, in kernel order. Outputs grad_point*
            and grad_param* are the chained point and param adjoints (as ad.reverse with adjoint locals).
        n_slots: Local slots used from first_slot on (2 per boundary value).
    """

    forward: tuple[tuple[Tape, dict[str, int]], ...]
    reverse: tuple[tuple[Tape, dict[str, int]], ...]
    n_slots: int


def _valid_cuts(tape: Tape) -> list[bool]:
    """valid[c]: the tape may be cut between instruction c - 1 and c (see module docstring)."""
    n = len(tape.instrs)
    valid = [True] * (n + 1)
    valid[0] = valid[n] = False
    last_compute: int | None = None
    for k, ins in enumerate(tape.instrs):
        if ins.op in _NAMED_READS:
            for c in range(ins.args[0] + 1, k + 1):
                valid[c] = False
        if ins.op in INPUT_OPS:
            continue
        if last_compute is not None:
            prev = tape.instrs[last_compute]
            if (
                prev.op == ins.op
                and OPS[ins.op].reverse_rule is not None
                and ins.op != "iterate"
            ):
                for c in range(
                    last_compute + 1, k + 1
                ):  # maybe one group: keep it together
                    valid[c] = False
        last_compute = k
    return valid


def _code_size(ins) -> int:
    """Code size of an instruction (what NVRTC time grows with): 1, plus its body for a loop or an iterate."""
    if ins.op in INPUT_OPS:
        return 0
    body = getattr(ins.imm, "body", None)
    return 1 + (len(body.instrs) if isinstance(body, Tape) else 0)


def crossing(tape: Tape) -> list[int]:
    """crossing[c]: compute values defined before c and read at or after c (what a cut at c makes boundary values)."""
    last: dict[int, int] = {}
    for k, ins in enumerate(tape.instrs):
        for a in ins.args:
            last[a] = k
    delta = [0] * (len(tape.instrs) + 2)
    for v, k in last.items():
        if tape.instrs[v].op not in INPUT_OPS:
            delta[v + 1] += 1
            delta[k + 1] -= 1
    return list(itertools.accumulate(delta))


def cut_points(tape: Tape, n_segments: int) -> list[int]:
    """Segment starts after the first: about equal code size per segment, each cut at the fewest crossing values
    within a quarter segment of its target.

    Args:
        tape: Body tape (output last).
        n_segments: Wanted number of segments.

    Returns:
        Sorted cut indices (fewer if there are not enough valid cuts).
    """
    valid = _valid_cuts(tape)
    done = list(itertools.accumulate(_code_size(ins) for ins in tape.instrs))
    candidates = [c for c in range(1, len(tape.instrs)) if valid[c]]
    if not candidates or n_segments < 2:
        return []
    total, cross = done[-1], crossing(tape)
    cuts = set()
    for j in range(1, n_segments):
        target, slack = total * j / n_segments, total / (4 * n_segments)
        near = [c for c in candidates if abs(done[c - 1] - target) <= slack]
        cuts.add(
            min(near, key=lambda c: (cross[c], abs(done[c - 1] - target)))
            if near
            else min(candidates, key=lambda c: abs(done[c - 1] - target))
        )
    return sorted(cuts)


def _segment(
    tape: Tape, lo: int, hi: int, value_slot: dict[int, int]
) -> tuple[TapeBuilder, dict[int, int]]:
    """Instructions lo .. hi - 1 as a new tape builder: earlier compute values read as local value_slot[k].

    Returns:
        (builder, source index -> builder index for lo .. hi - 1).
    """
    b = TapeBuilder()
    b.n_params = tape.n_params
    index: dict[int, int] = {}

    def arg(a: int) -> int:
        if a >= lo:
            return index[a]
        ins = tape.instrs[a]
        if ins.op == "param":
            return b.param(ins.imm)
        if ins.op in INPUT_OPS:
            return b.emit(ins.op, imm=ins.imm)
        return b.emit("local", imm=value_slot[a])

    for k in range(lo, hi):
        ins = tape.instrs[k]
        if ins.op == "param":
            index[k] = b.param(ins.imm)
        elif ins.op in INPUT_OPS:
            index[k] = b.emit(ins.op, imm=ins.imm)
        else:
            index[k] = b.emit(ins.op, *(arg(a) for a in ins.args), imm=ins.imm)
    return b, index


def segmented_reverse(
    body: Tape,
    cuts: list[int],
    seed_slot: int,
    points: tuple[int, ...],
    param_slots: dict[int, int],
    first_slot: int,
) -> Segmented:
    """Forward and reverse blocks of a body cut at `cuts` (see module docstring).

    Args:
        body: Forward tape with the single output "f" (its last instruction).
        cuts: From cut_points (non-empty).
        seed_slot: Local slot of the output's adjoint.
        points: 3 local slots of the running d / d point.
        param_slots: Param slot -> local slot of its running adjoint (params the body reads).
        first_slot: First free local slot (boundary values and adjoints go here).

    Returns:
        Segmented.
    """
    ((_, out),) = body.outputs
    bounds = [0, *cuts, len(body.instrs)]
    segment_of = [0] * len(body.instrs)
    for s, (lo, hi) in enumerate(itertools.pairwise(bounds)):
        segment_of[lo:hi] = [s] * (hi - lo)
    boundary = sorted(
        {
            a
            for k, ins in enumerate(body.instrs)
            for a in ins.args
            if segment_of[a] < segment_of[k] and body.instrs[a].op not in INPUT_OPS
        }
    )
    value_slot = {v: first_slot + 2 * j for j, v in enumerate(boundary)}
    adjoint_slot = {v: first_slot + 2 * j + 1 for j, v in enumerate(boundary)}
    n_seg = len(bounds) - 1

    forward = []
    for s in range(n_seg - 1):
        lo, hi = bounds[s], bounds[s + 1]
        b, index = _segment(body, lo, hi, value_slot)
        mine = [v for v in boundary if lo <= v < hi]
        for v in mine:
            b.output(f"b{v}", index[v])
        forward.append((b.build(), {f"b{v}": value_slot[v] for v in mine}))

    reached: set[int] = set()  # boundary values whose A slot holds a running adjoint
    rev = []
    for s in reversed(range(n_seg)):
        lo, hi = bounds[s], bounds[s + 1]
        b, index = _segment(body, lo, hi, value_slot)
        last = s == n_seg - 1
        if last:
            b.output("f", index[out])
        seeds = {
            index[v]: adjoint_slot[v] for v in boundary if lo <= v < hi and v in reached
        }
        if not last and not seeds:
            continue  # no adjoint reaches this segment
        tape = b.build()
        local_at = {
            ins.imm: k for k, ins in enumerate(tape.instrs) if ins.op == "local"
        }
        # inputs that later segments reached: their chain continues here
        seeds |= {
            local_at[value_slot[v]]: adjoint_slot[v]
            for v in reached
            if value_slot[v] in local_at
        }
        read = sorted(
            {ins.imm for ins in tape.instrs if ins.op == "param"} & param_slots.keys()
        )
        hits: set[int] = set()
        grad = reverse(
            tape,
            "f" if last else None,
            seed_local=seed_slot if last else None,
            point_adjoint_locals=points,
            param_adjoint_locals={p: param_slots[p] for p in read},
            seeds=seeds or None,
            reached=hits,
        )
        targets = {f"grad_point{a}": points[a] for a in range(3)}
        targets |= {f"grad_param{p}": param_slots[p] for p in read}
        inputs = {v: slot for v, slot in value_slot.items() if v < lo and slot in hits}
        targets |= {f"grad_local{slot}": adjoint_slot[v] for v, slot in inputs.items()}
        reached.update(inputs)
        rev.append((grad, targets))
    return Segmented(tuple(forward), tuple(rev), 2 * len(boundary))
