"""Cut a long tape into consecutive segments, each its own device function (for separate parallel compiles,
octree/cuda/source.py): no function is much larger than a limit, so one large function does not hold up the
compile. The values a later segment reads are passed through the caller's local array (loc): each segment
reads its inputs from loc and writes the values that later code needs into loc. Same instructions in the
same order, so the same values (the bits do not change); the cost is the stores and loads of those values.

Boundaries: about every limit instructions, at the position with the fewest values live across it, and never
between a loop and the iter_out / winner reads of its results (or an iterate and its iterate_grad).
"""

from torchcad.compiler.ir import Instr, Tape

WINDOW = (
    0.25  # a boundary is chosen in the last WINDOW * limit instructions of a segment
)


def _boundaries(tape: Tape, limit: int) -> list[int]:
    """Segment starts after 0 (positions p: instructions < p and >= p go to different segments)."""
    n = len(tape.instrs)
    last_use = list(range(n))
    for k, ins in enumerate(tape.instrs):
        for a in ins.args:
            last_use[a] = k
    for _, k in tape.outputs:
        last_use[k] = n
    live = [0] * (n + 1)  # live[p]: values defined before p, used at or after p
    for k in range(n):
        if last_use[k] > k:
            live[k + 1] += 1
            live[last_use[k] + 1 if last_use[k] < n else n] -= 1
    for p in range(1, n + 1):
        live[p] += live[p - 1]
    blocked: set[int] = (
        set()
    )  # a loop's results are read through its C names: keep reads and loop together
    for k, ins in enumerate(tape.instrs):
        if ins.op in (
            "iter_out",
            "winner",
            "iterate_grad",
        ):  # args[0]: the loop or forward iterate
            blocked.update(range(ins.args[0] + 1, k + 1))
    cuts, start = [], 0
    while n - start > limit:
        window = [
            p
            for p in range(start + int((1 - WINDOW) * limit), start + limit + 1)
            if p not in blocked
        ]
        if not window:
            break
        p = min(window, key=lambda p: (live[p], -p))
        cuts.append(p)
        start = p
    return cuts


def split(tape: Tape, limit: int, first_slot: int) -> tuple[list[Tape], Tape, int]:
    """Segments of about limit instructions.

    Args:
        tape: Tape (may read local slot 0, the seed).
        limit: Largest segment, in instructions.
        first_slot: First free slot of the caller's loc array.

    Returns:
        (segments but the last: tapes whose outputs "s<slot>" go to loc[slot]; the last segment, with the tape's
        outputs; the next free slot).
    """
    starts = [0, *_boundaries(tape, limit)]
    if len(starts) == 1:
        return [], tape, first_slot
    n = len(tape.instrs)
    ends = [*starts[1:], n]
    segment_of = [0] * n
    for j, (s, e) in enumerate(zip(starts, ends)):
        segment_of[s:e] = [j] * (e - s)
    crossing: dict[int, int] = {}  # instruction -> loc slot of its value
    for k, ins in enumerate(tape.instrs):
        for a in ins.args:
            if segment_of[a] != segment_of[k] and a not in crossing:
                crossing[a] = first_slot + len(crossing)
    for _, k in tape.outputs:
        if segment_of[k] != len(starts) - 1 and k not in crossing:
            crossing[k] = first_slot + len(crossing)
    tapes = []
    for j, (s, e) in enumerate(zip(starts, ends)):
        index: dict[int, int] = {}
        instrs: list[Instr] = []
        for k in range(s, e):
            for a in tape.instrs[k].args:
                if a < s and a not in index:
                    index[a] = len(instrs)
                    instrs.append(Instr("local", (), crossing[a]))
            index[k] = len(instrs)
            ins = tape.instrs[k]
            instrs.append(Instr(ins.op, tuple(index[a] for a in ins.args), ins.imm))
        if j < len(starts) - 1:
            outputs = tuple(
                (f"s{crossing[k]}", index[k]) for k in range(s, e) if k in crossing
            )
        else:
            for _, k in tape.outputs:
                if k < s and k not in index:
                    index[k] = len(instrs)
                    instrs.append(Instr("local", (), crossing[k]))
            outputs = tuple((name, index[k]) for name, k in tape.outputs)
        segment = Tape(tuple(instrs), outputs, tape.n_params)
        segment.validate()
        tapes.append(segment)
    return tapes[:-1], tapes[-1], first_slot + len(crossing)
