"""AD as tape-to-tape transforms: reverse mode, weighted reverse (VJP), forward mode.

reverse / vjp: the new tape holds the forward instructions, then the backward
instructions. Backward rules come from ops.OPS (one per op). The backward
instructions are normal tape ops, so vjp(vjp(tape)) is the double backward.

forward: each instruction is followed by its tangents (one per direction).
Tangent rules come from ops.OPS too.
"""

from torchcad.compiler.ir import Instr, Tape, TapeBuilder, keep_outputs
from torchcad.compiler.ops import INPUT_OPS, OPS

# Forward-mode seed: input instruction -> input instruction that holds its tangent.
# Inputs not in the seed have a zero tangent.
Seed = dict[Instr, Instr]


def reverse(
    tape: Tape,
    output: str | None,
    seed_local: int | None = None,
    point_adjoint_locals: tuple[int, ...] | None = None,
    param_adjoint_locals: dict[int, int] | None = None,
    seeds: dict[int, int] | None = None,
    reached: set[int] | None = None,
) -> Tape:
    """Tape that also computes the gradient of one output.

    For each (point, design) the new tape gives d output / d point (3 values),
    d output / d param (one value per slot: a Jacobian row) and d output / d local.

    Args:
        tape: Forward tape.
        output: Name of the output to differentiate.
        seed_local: If set, the output's adjoint is this local slot, not 1.
        point_adjoint_locals: If set, the adjoint of point axis a starts from local slot
            point_adjoint_locals[a] (the running gradient of earlier blocks), so contributions
            add up in one chain across blocks (blocks).
        param_adjoint_locals: If set, param slot -> local slot: the adjoint of that param starts
            from the local, as point_adjoint_locals. A listed param the tape does not read gets
            the local itself as its gradient (the running sum passes through).
        seeds: Instruction index -> local slot that holds its starting adjoint (several
            outputs at once, or a running sum that continues; used by iterate).
            With output None, only these seeds start the backward pass.
        reached: If given, the local slots whose adjoint the backward pass reached are added to it
            (the others get a constant 0 as grad_local; kernels.segments chains only reached ones).

    Returns:
        Tape with outputs: the forward outputs, "grad_point{a}" for a in 0..2,
        "grad_param{k}" for k in 0..P-1, and "grad_local{s}" per local slot read by the tape.
    """
    b = TapeBuilder.from_tape(tape)
    adjoint = {}
    if output is not None:
        adjoint[dict(tape.outputs)[output]] = (
            b.const(1.0) if seed_local is None else b.emit("local", imm=seed_local)
        )
    for k, slot in (seeds or {}).items():
        if k in adjoint:
            raise ValueError(f"instruction {k} seeded twice")
        adjoint[k] = b.emit("local", imm=slot)
    if point_adjoint_locals is not None:
        for a, slot in enumerate(point_adjoint_locals):
            adjoint[b.point(a)] = b.emit("local", imm=slot)
    for param_slot, slot in (param_adjoint_locals or {}).items():
        adjoint[b.param(param_slot)] = b.emit("local", imm=slot)

    # Walk the forward tape backwards. Contributions to one value are added in this order.
    for k in reversed(range(len(tape.instrs))):
        ins = tape.instrs[k]
        reverse_rule = OPS[ins.op].reverse_rule
        if reverse_rule is not None:
            reverse_rule(b.emit, tape, k, adjoint)
            continue
        vjp = OPS[ins.op].vjp
        if (
            k in adjoint
            and ins.op == "iter_out"
            and tape.instrs[ins.args[0]].op == "iterate_grad"
        ):
            # no reverse rule for the reverse of a loop: dropping this adjoint would give a wrong second
            # derivative; callers unroll the loops first (macros.iterate.unroll)
            raise NotImplementedError(
                "reverse through iterate_grad: unroll the iterate loops first"
            )
        if k not in adjoint or vjp is None:
            continue
        for arg, grad in zip(ins.args, vjp(b.emit, ins.args, ins.imm, k, adjoint[k])):
            if grad is None:
                continue
            adjoint[arg] = b.emit("add", adjoint[arg], grad) if arg in adjoint else grad

    for name, k in tape.outputs:
        b.output(name, k)
    zero = b.const(0.0)
    for a in range(3):
        b.output(f"grad_point{a}", adjoint.get(b.point(a), zero))
    for slot in range(tape.n_params):
        b.output(f"grad_param{slot}", adjoint.get(b.param(slot), zero))
    for k, ins in enumerate(tape.instrs):
        if ins.op == "local":
            b.output(f"grad_local{ins.imm}", adjoint.get(k, zero))
            if reached is not None and k in adjoint:
                reached.add(ins.imm)
    return b.build()


def vjp(
    tape: Tape,
    first_seed: int = 0,
    point_adjoint_locals: tuple[int, ...] | None = None,
    param_adjoint_locals: dict[int, int] | None = None,
) -> Tape:
    """Gradient tape for any incoming gradient of the outputs (one VJP per (point, design)).

    Adds s = sum_j local_{first_seed + j} * output_j and reverses s. The adjoint of output_j
    is then 1 * local = local exactly, so the backward chain is the one eager autograd runs
    with grad_outputs = the seed. The result is a normal tape: vjp(vjp(tape), n) is the
    double backward.

    Args:
        tape: Forward tape. May read local slots below first_seed.
        first_seed: First local slot of the seed (one slot per output, in output order).
        point_adjoint_locals, param_adjoint_locals: As in reverse (same meaning): the point and
            param adjoints start from these local slots, so per-block VJPs add up in one chain
            (blocks.body_double).

    Returns:
        Tape with outputs grad_point0..2, grad_param0..P-1 and grad_local{s} for s < first_seed.
    """
    b = TapeBuilder.from_tape(tape)
    total = None
    for j, (_, k) in enumerate(tape.outputs):
        term = b.emit("mul", b.emit("local", imm=first_seed + j), k)
        total = term if total is None else b.emit("add", total, term)
    assert total is not None, "the tape has no outputs"
    b.output("vjp_total", total)
    grad = reverse(
        b.build(),
        "vjp_total",
        point_adjoint_locals=point_adjoint_locals,
        param_adjoint_locals=param_adjoint_locals,
    )
    names = [f"grad_point{a}" for a in range(3)] + [
        f"grad_param{k}" for k in range(tape.n_params)
    ]
    names += [f"grad_local{s}" for s in range(first_seed)]
    outputs = dict(grad.outputs)
    full = TapeBuilder.from_tape(grad)
    zero = full.const(0.0)
    for name in names:
        full.output(
            name, outputs.get(name, zero)
        )  # a slot the tape does not read has zero gradient
    return keep_outputs(full.build(), names)


def _emit_input(b: TapeBuilder, ins: Instr) -> int:
    """Append an input instruction (param slots also widen the param buffer)."""
    return b.param(ins.imm) if ins.op == "param" else b.emit(ins.op, imm=ins.imm)


def forward(tape: Tape, seeds: list[Seed]) -> Tape:
    """Tape that also computes tangents (forward mode), one per seed (direction).

    Each instruction is followed by its tangent in every direction. A zero tangent
    is not computed (torch: undefined tangent), so instructions that do not depend
    on a seeded input cost nothing extra.

    Args:
        tape: Forward tape.
        seeds: One Seed per direction.

    Returns:
        Tape with outputs: the forward outputs, then "tangent{d}_{name}" per direction d and output.

    Raises:
        NotImplementedError: An op with a nonzero input tangent has no tangent rule.
    """
    b = TapeBuilder.from_tape(tape)
    tangents: list[dict[int, int]] = [{} for _ in seeds]
    for k, ins in enumerate(tape.instrs):
        for seed, tangent in zip(seeds, tangents):
            if ins.op in INPUT_OPS:
                if ins in seed:
                    tangent[k] = _emit_input(b, seed[ins])
                continue
            arg_tangents = tuple(tangent.get(a) for a in ins.args)
            if all(t is None for t in arg_tangents):
                continue
            rule = OPS[ins.op].jvp
            if rule is None:
                raise NotImplementedError(f"no tangent rule for op {ins.op!r}")
            t = rule(b.emit, ins.args, ins.imm, k, arg_tangents)
            if t is not None:
                tangent[k] = t
    for name, k in tape.outputs:
        b.output(name, k)
    zero = b.const(0.0)
    for d, tangent in enumerate(tangents):
        for name, k in tape.outputs:
            b.output(f"tangent{d}_{name}", tangent.get(k, zero))
    return b.build()


def point_seeds() -> list[Seed]:
    """Three directions: d / d point axis 0, 1, 2. forward(tape, point_seeds()) gives the field gradient."""
    return [{Instr("point", imm=a): Instr("const", imm=1.0)} for a in range(3)]
