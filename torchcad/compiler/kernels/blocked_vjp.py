"""Blocked VJP and blocked double backward: the backward kernels of compiler.compile, one code block per field.

First order (build): inputs points, params and seed [F, B, N] (the incoming gradient of each field);
outputs [3 + P, B, N]: d/d point axis 0..2, then d/d param slot 0..P-1 (as torch_ops.vjp_tape).
Fields run last first. Block j runs only where seed_j != 0: it recomputes field j and runs
its reverse, seeded by seed_j. Point adjoints chain through 3 local accumulators, param
adjoints through the output rows (loaded before and stored after each block), so every
gradient adds up in one chain, as ad.reverse on the sum of all fields does.

Double backward (build_double, the backward of torchcad_compiler::eval_vjp): inputs seed [F, B, N] (v),
gpoint [N, 3] (w) and the param buffer [params, u] (u = gradient of grad_params, [B, P]);
outputs [3 + P + F, B, N]: d / d point, d / d params, d / d seed_j. Block j recomputes field j,
its first reverse (seed v_j) and the second reverse of both (seeds w, u). Point and param adjoints
chain in local slots. No skip: d / d v_j is needed even where v_j = 0.

Both kernels are built from the shared chain builders of blocks (CUDA, emit_cuda).

Why: the full VJP keeps the forward values of all fields live until their backward use;
here one field is live at a time, and (first order) fields with a zero seed are skipped (with a
loss on a min over bodies, autograd seeds only the winning body at each point).

Deviations from the full VJP tape (first order): a skipped field adds no 0 * inf = NaN; the first
contribution is 0 + g, not g (sign of an all-zero gradient); a value that two fields share
gets its backward rule per field (g1 * b + g2 * b), not on the summed adjoint ((g1 + g2) * b).
The last one is real in params mode: bodies share param-derived values (lidar: housing z_min,
z_max feed housing and lid). Then param rows can differ by ~1 ulp where two or more of these
fields have a nonzero seed at the same point (lidar, all seeds nonzero: 0.17% of the row values,
5 of 117 param rows). Point rows and seeds with one nonzero field per point: bit-identical.

Deviations from the full double backward tape (vjp(vjp(tape))): parity, not bits. The point and
param adjoints add up field by field (last first), the full tape interleaves the fields in tape
order; shared param-derived values as above.
"""

from functools import cache

from torchcad.compiler.compile_env import paused_gc
from torchcad.compiler.ir import Tape
from torchcad.compiler.kernels import blocks
from torchcad.compiler.kernels.blocks import Kernel, loc, out


def build(tape: Tape, segment_instrs: int | None = None) -> Kernel:
    """Blocked VJP kernel of a forward tape (one block per output, or per segment of a big output). Slots:
    0..F-1 seeds, F..F+2 point gradients, F+3.. param gradients of the current block (scratch), then the
    boundary values of segmented bodies.

    Args:
        tape: Forward tape, one output per field.
        segment_instrs: Instructions per segment of a body's reverse (blocks.reverse_chain); 0: none;
            None: blocks.SEGMENT_INSTRS. Segmented or not, the kernel gives the same bits.

    Returns:
        blocks.Kernel (cached per tape and segment_instrs; the unsegmented one if no body is big enough).
        Extra input: seed [F, B, N].
    """
    kernel = _build(
        tape, blocks.SEGMENT_INSTRS if segment_instrs is None else segment_instrs
    )
    return kernel if len(kernel.blocks) > len(tape.outputs) else _build(tape, 0)


@cache
@paused_gc()
def _build(tape: Tape, segment_instrs: int) -> Kernel:
    """build with the segment size resolved."""
    fields = blocks.field_tapes(tape)
    n_fields, n_params = len(fields), tape.n_params
    points = (n_fields, n_fields + 1, n_fields + 2)
    guards = [f"loc[{j}] != 0" for j in range(n_fields)]
    n_scratch = max((len(blocks.params_read(t)) for t in fields), default=0)
    chain = blocks.reverse_chain(
        fields,
        range(n_fields),
        points,
        guards,
        param_row=3,
        scratch=n_fields + 3,
        segment_slot=n_fields + 3 + n_scratch,
        segment_instrs=segment_instrs,
    )
    init = tuple((loc(j), blocks.seed(j)) for j in range(n_fields))
    init += tuple((loc(k), blocks.ZERO) for k in points) + tuple(
        (out(3 + s), blocks.ZERO) for s in range(n_params)
    )
    final = tuple((out(a), loc(k)) for a, k in enumerate(points))
    # chained: a segmented body's blocks pass values in local slots, but they form one group (parts never split it)
    return Kernel(
        tuple(chain),
        blocks.n_local(chain, n_fields + 3 + n_scratch),
        3 + n_params,
        ("seed",),
        init,
        final,
        chained=True,
    )


@cache
@paused_gc()
def build_double(tape: Tape) -> Kernel:
    """Blocked double backward kernel of a forward tape (one block per output, no skip).

    Slots (F fields, P params): 0..F-1 seeds v, F..F+2 w, F+3..F+2+P names of u (read as params
    P..2P-1), then 3 running d / d point, then P running d / d param.

    Args:
        tape: Forward tape, one output per field.

    Returns:
        blocks.Kernel (cached per tape). Extra inputs: seed [F, B, N] (v), gpoint [N, 3] (w);
        param buffer [params, u] ([B, 2P]). Outputs [3 + P + F, B, N].
    """
    fields = blocks.field_tapes(tape)
    n_fields, n_params = len(fields), tape.n_params
    w = n_fields
    points = tuple(w + 3 + n_params + a for a in range(3))
    params = tuple(points[2] + 1 + j for j in range(n_params))
    chain, chain_init = blocks.double_chain(
        fields,
        range(n_fields),
        w,
        points,
        params,
        n_params,
        [None] * n_fields,
        [out(3 + n_params + j) for j in range(n_fields)],
    )
    init = tuple((loc(j), blocks.seed(j)) for j in range(n_fields))
    init += tuple((loc(w + a), blocks.gpoint(a)) for a in range(3)) + chain_init
    final = tuple((out(a), loc(k)) for a, k in enumerate(points)) + tuple(
        (out(3 + j), loc(k)) for j, k in enumerate(params)
    )
    return Kernel(
        tuple(chain),
        points[2] + 1 + n_params,
        3 + n_params + n_fields,
        ("seed", "gpoint"),
        init,
        final,
        chained=True,
    )
