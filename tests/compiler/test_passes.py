"""Tape passes: same values (bit for bit) as the source tape (cse: fewer instructions; split_uniform: param-only values once per design)."""

import pytest
import torch
from capsule_loop import N_ARGS, RADIUS, capsule_body, make_cable, segment_rows
from slice_tree import N_PARAMS, build_tape, make_inputs

from torchcad.compiler import interp
from torchcad.compiler.ad import reverse
from torchcad.compiler.backends.cuda import runtime as runtime_cuda
from torchcad.compiler.ir import Instr, Tape, TapeBuilder
from torchcad.compiler.macros.loop import emit_loop, make_loop
from torchcad.compiler.passes import (
    CONST,
    UNIFORM,
    VARYING,
    Split,
    cse,
    dependence,
    recompute_cost,
    split_uniform,
    split_uniform_blocks,
    tape_cost,
)


def test_cse_merges_duplicates_and_keeps_outputs() -> None:
    b = TapeBuilder()
    x, y = b.point(0), b.point(1)
    s1 = b.emit("add", x, y)
    s2 = b.emit("add", x, y)  # same as s1
    s3 = b.emit("add", y, x)  # other arg order: kept (no commutative matching)
    b.output("a", b.emit("mul", s1, s3))
    b.output("b", b.emit("mul", s2, s3))  # same as "a" once s2 -> s1
    tape = cse(b.build())
    assert [ins.op for ins in tape.instrs] == ["point", "point", "add", "add", "mul"]
    assert tape.outputs == (("a", 4), ("b", 4))


def test_cse_keeps_signed_zero_consts_apart() -> None:
    """-0.0 == 0.0 in Python, but the bits differ (and min(-0, +0) depends on them)."""
    tape = Tape(
        (Instr("const", (), 0.0), Instr("const", (), -0.0), Instr("const", (), 0.0)),
        (("plus", 0), ("minus", 1), ("plus_again", 2)),
        0,
    )
    merged = cse(tape)
    assert [str(ins.imm) for ins in merged.instrs] == ["0.0", "-0.0"]
    assert merged.outputs == (("plus", 0), ("minus", 1), ("plus_again", 0))


def test_cse_reverse_tape_same_bits() -> None:
    """CSE after AD: every output of the slice-tree gradient tape keeps its bits."""
    params, points = make_inputs("cpu", torch.float64)
    tape = reverse(build_tape(), "field")
    merged = cse(tape)
    print(
        f"\nslice tree grad tape: {len(tape.instrs)} -> {len(merged.instrs)} instructions"
    )
    assert len(merged.instrs) < len(tape.instrs)
    assert [name for name, _ in merged.outputs] == [name for name, _ in tape.outputs]
    assert cse(merged) == merged
    ref, out = interp.run(tape, points, params), interp.run(merged, points, params)
    assert all(torch.equal(ref[name], out[name]) for name in ref)


# ---- split_uniform: param-only values once per design ----

needs_cuda = pytest.mark.cuda


def run_split(
    split: Split, points: torch.Tensor, params: torch.Tensor
) -> dict[str, torch.Tensor]:
    """Interpreter run of a split: the prologue on one dummy point (uniform values, then the item
    tables, item by item), then the main tape."""
    uniform = interp.run(split.prologue, points[:1], params)  # name -> [B, 1]
    ext = torch.cat(
        [params] + [uniform[name] for name, _ in split.prologue.outputs], dim=1
    )
    for t in split.tables:
        assert t.base == ext.shape[1]
        rows = torch.tensor(
            t.loop.table, dtype=params.dtype, device=params.device
        ).view(t.loop.n_items, t.loop.width)
        args = [None if s is None else ext[:, s : s + 1] for s in t.args]
        columns = []
        for row in rows:
            out = interp.run(t.body, points[:1], params, local=args + list(row))
            columns += [out[f"h{c}"] for c in range(t.width)]
        ext = torch.cat([ext] + columns, dim=1)
    assert ext.shape[1] == split.n_ext
    return interp.run(split.main, points, ext)


def param_loop_tape() -> Tape:
    """A point-dependent loop whose body has costly param-and-item-only values (hoisted into an item table).

    Item i (table: angle a_i) is a ball of radius 0.5 at (cos(p0 * a_i) * p1, sin(p0 * a_i) * p1, p2).
    Body args: point x, y, z, then p0, p1, p2. The centers depend on params and the item only.
    """
    body = TapeBuilder()
    x, y, z, p0, p1, p2, angle = (body.emit("local", imm=s) for s in range(7))
    turn = body.emit("mul", p0, angle)
    cx = body.emit("mul", body.emit("cos", turn), p1)
    cy = body.emit("mul", body.emit("sin", turn), p1)
    dist = body.emit(
        "norm3",
        body.emit("sub", x, cx),
        body.emit("sub", y, cy),
        body.emit("sub", z, p2),
    )
    body.output("f", body.emit("sub", dist, body.const(0.5)))
    loop = make_loop(
        body.build(), 6, torch.linspace(0.0, 6.0, 24, dtype=torch.float64).unsqueeze(1)
    )
    b = TapeBuilder()
    f = emit_loop(
        b, loop, [b.point(a) for a in range(3)] + [b.param(s) for s in range(3)]
    )
    b.output("f", b.emit("add", f, b.emit("mul", b.emit("winner", f), b.const(1e-3))))
    return b.build()


def param_loop_inputs(
    dtype: torch.dtype, device: str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor]:
    """3 designs (p0 in [0.5, 1.5], p1 in [1, 3], p2 in [-1, 1]) and random points in [-4, 4]^3."""
    g = torch.Generator().manual_seed(0)
    params = torch.rand(3, 3, generator=g, dtype=torch.float64) * torch.tensor(
        [1.0, 2.0, 2.0]
    ) + torch.tensor([0.5, 1.0, -1.0])
    points = torch.rand(1000, 3, generator=g, dtype=torch.float64) * 8 - 4
    return params.to(device, dtype), points.to(device, dtype)


def test_loop_body_hoisted_into_item_table() -> None:
    """The ball centers (cos, sin of param x item) move into a per-design item table; the main body
    keeps the point math and reads 2 columns per item."""
    tape = param_loop_tape()
    split = split_uniform(
        tape, runtime_cuda.HOIST_MIN_COST, runtime_cuda.HOIST_MIN_SAVING
    )
    assert split is not None and len(split.tables) == 1
    table = split.tables[0]
    assert (
        table.width == 2
        and table.size == 48
        and table.base == split.n_params + split.n_uniform == 3
    )
    assert table.args == (
        None,
        None,
        None,
        0,
        1,
        None,
    )  # p0, p1 from the param slots; p2 not read by the fill
    loop = next(ins.imm for ins in split.main.instrs if ins.op == "loop")
    assert (loop.n_hoisted, loop.hoisted_base) == (2, 3)
    assert not {"cos", "sin"} & {ins.op for ins in loop.body.instrs}
    assert split.n_ext == 3 + 48 and split.main.n_params == split.n_ext
    assert tape_cost(split.main) < 0.3 * tape_cost(tape)


def uniform_loop_tape() -> Tape:
    """Point field plus a loop whose args are params only (distance of a param point to a cable).

    The loop, its winner and table_at (in the reverse) are param-only, so the split moves them.
    """
    cable = make_cable(16, "cpu", torch.float64)
    b = TapeBuilder()
    loop = make_loop(capsule_body(), N_ARGS, segment_rows(cable))
    to_cable = emit_loop(b, loop, [b.param(a) for a in range(3)] + [b.const(RADIUS)])
    dist = b.emit("norm3", *(b.emit("sub", b.point(a), b.param(a)) for a in range(3)))
    b.output(
        "f", b.emit("add", b.emit("mul", dist, to_cable), b.emit("winner", to_cable))
    )
    return b.build()


def uniform_inputs(
    dtype: torch.dtype, device: str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor]:
    """3 designs (param points near the cable) and random points."""
    g = torch.Generator().manual_seed(0)
    params = torch.rand(3, 3, generator=g, dtype=torch.float64) * torch.tensor(
        [100.0, 20.0, 10.0]
    )
    points = torch.rand(1000, 3, generator=g, dtype=torch.float64) * 4 - 2
    return params.to(device, dtype), points.to(device, dtype)


def test_dependence_classes() -> None:
    b = TapeBuilder()
    c = b.emit("cos", b.const(1.0))
    s = b.emit("sin", b.param(0))
    x = b.emit("mul", b.point(0), s)
    b.output("y", b.emit("add", x, c))
    tape = b.build()
    kind = dependence(tape)
    assert [kind[k] for k in (c, s, x)] == [CONST, UNIFORM, VARYING]


def test_split_moves_param_only_values() -> None:
    """The main tape keeps no param-only compute instruction; const-only ones stay (NVRTC folds them)."""
    tape = reverse(build_tape(), "field")
    split = split_uniform(tape)
    assert split is not None and split.n_uniform > 0
    main, kind = split.main, dependence(split.main)
    assert all(
        ins.op in ("param", "const")
        for ins, k in zip(main.instrs, kind)
        if k == UNIFORM
    )
    assert all(ins.op not in ("point", "local") for ins in split.prologue.instrs)
    assert [name for name, _ in main.outputs] == [name for name, _ in tape.outputs]
    print(
        f"\nslice tree grad: {len(tape.instrs)} instr -> prologue {len(split.prologue.instrs)} + main {len(main.instrs)}"
    )


def test_min_cost_keeps_cheap_values_in_main() -> None:
    """A cheap param-only value (one mul) stays in the main tape; a costly one (sin) moves.

    The cheap value's own param-only args become candidates: here a param and a sin, so the sin moves.
    """
    b = TapeBuilder()
    p0, p1, x = b.param(0), b.param(1), b.point(0)
    cheap = b.emit("mul", p0, b.const(2.0))  # cost 1
    costly = b.emit("sin", p1)  # cost 20
    mixed = b.emit("mul", costly, p0)  # cost 21
    b.output("f", b.emit("add", b.emit("mul", x, cheap), b.emit("mul", x, mixed)))
    tape = b.build()
    assert [
        recompute_cost(tape, dependence(tape), 8)[k] for k in (cheap, costly, mixed)
    ] == [1, 8, 8]
    split = split_uniform(tape)
    # min_cost 1: both read values move
    assert split is not None and split.n_uniform == 2
    split = split_uniform(tape, min_cost=8)
    assert split is not None and split.n_uniform == 1  # mixed only; cheap stays
    assert [ins.op for ins in split.prologue.instrs] == ["param", "param", "sin", "mul"]
    assert "sin" not in [ins.op for ins in split.main.instrs]
    assert (
        tape_cost(tape) == 25 and tape_cost(split.main) == 4
    )  # 3 mul + add left; sin and one mul moved
    assert split_uniform(tape, min_cost=8, min_saving=0.8) is not None  # saves 84%
    assert split_uniform(tape, min_cost=8, min_saving=0.9) is None
    split = split_uniform(
        Tape(tape.instrs, (("f", tape.outputs[0][1]), ("c", cheap)), tape.n_params),
        min_cost=2,
    )
    # an output that is cheap also stays
    assert split is not None and split.n_uniform == 1
    params = torch.rand(3, 2, dtype=torch.float64)
    points = torch.rand(10, 3, dtype=torch.float64)
    split = split_uniform(tape, min_cost=8)
    assert split is not None
    ref, out = interp.run(tape, points, params), run_split(split, points, params)
    assert torch.equal(ref["f"], out["f"])


def test_split_none_without_params_or_points() -> None:
    b = TapeBuilder()
    b.output("y", b.emit("sin", b.point(0)))
    assert split_uniform(b.build()) is None  # no params
    b = TapeBuilder()
    b.output("ok", b.emit("gt", b.param(0), b.const(0.0)))
    assert (
        split_uniform(b.build()) is None
    )  # param-only tape (e.g. a check tape): nothing per point


TAPES = pytest.mark.parametrize(
    "make_tape",
    [
        build_tape,
        lambda: reverse(build_tape(), "field"),
        uniform_loop_tape,
        lambda: reverse(uniform_loop_tape(), "f"),
        param_loop_tape,
        lambda: reverse(param_loop_tape(), "f"),
    ],
    ids=["fwd", "grad", "loop fwd", "loop grad", "item table fwd", "item table grad"],
)


def inputs_for(
    tape: Tape, dtype: torch.dtype, device: str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor]:
    """(params, points) for one of the TAPES."""
    if tape.n_params == N_PARAMS:
        return make_inputs(device, dtype)
    if any(ins.op == "loop" and ins.imm.n_args == 6 for ins in tape.instrs):
        return param_loop_inputs(dtype, device)
    return uniform_inputs(dtype, device)


def splits(tape: Tape) -> list[Split]:
    """Splits of a tape with every param-only value moved (min_cost 1) and with the runtime rule.

    The slice tree has only cheap param-only values: under the runtime rule nothing moves (None, left out).
    """
    out = [
        split_uniform(tape),
        split_uniform(tape, runtime_cuda.HOIST_MIN_COST, runtime_cuda.HOIST_MIN_SAVING),
    ]
    assert out[0] is not None
    return [s for s in out if s is not None]


@TAPES
def test_split_same_bits_interp(make_tape) -> None:
    """Prologue + main gives the bits of the source tape (interpreter, fp64)."""
    tape = make_tape()
    params, points = inputs_for(tape, torch.float64)
    ref = interp.run(tape, points, params)
    for split in splits(tape):
        out = run_split(split, points, params)
        assert all(torch.equal(ref[name], out[name]) for name in ref)


@needs_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@TAPES
def test_hoist_same_bits_cuda(
    make_tape, dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Prologue + main kernel vs the single kernel vs the interpreter: same bits."""
    tape = make_tape()
    params, points = inputs_for(tape, dtype, "cuda")
    ref = interp.run(tape, points, params)
    plain = runtime_cuda.run(tape, points, params, hoist=False)
    assert all(torch.equal(ref[name], plain[name]) for name in ref)
    for split in splits(cse(tape)):
        kernel = runtime_cuda.compile_tape(split.main, dtype, cse=False)
        out = runtime_cuda.launch(
            kernel, list(ref), points, runtime_cuda.uniform_params(split, params)
        )
        assert all(torch.equal(ref[name], out[name]) for name in ref)
    monkeypatch.setattr(
        runtime_cuda, "HOIST_MIN_THREADS", 0
    )  # small test call: use the prologue in runtime_cuda.run
    hoisted = runtime_cuda.run(tape, points, params)
    assert all(torch.equal(ref[name], hoisted[name]) for name in ref)


def test_hoist_pays_only_for_large_calls() -> None:
    """Small calls run the single kernel; the threshold is N * B threads. A split with item tables always pays."""
    params = torch.zeros(1, 2)
    assert not runtime_cuda.hoist_pays(torch.zeros(1000, 3), params)
    assert not runtime_cuda.hoist_pays(
        torch.zeros(1000, 3), params, split_uniform(uniform_loop_tape())
    )
    assert runtime_cuda.hoist_pays(
        torch.zeros(1000, 3), params, split_uniform(param_loop_tape())
    )
    assert runtime_cuda.hoist_pays(
        torch.zeros(runtime_cuda.HOIST_MIN_THREADS, 3), params
    )
    assert runtime_cuda.hoist_pays(
        torch.zeros(runtime_cuda.HOIST_MIN_THREADS // 16, 3), torch.zeros(16, 2)
    )


def test_split_tape_one_cache_entry() -> None:
    """split_tape(t) and split_tape(t, True) return the same Split object (else every kernel lookup
    compares two equal main tapes instruction by instruction)."""
    tape = uniform_loop_tape()
    assert (
        runtime_cuda.split_tape(tape)
        is runtime_cuda.split_tape(tape, True)
        is runtime_cuda.split_tape(tape, cse=True)
    )


def test_blocks_share_equal_param_only_values() -> None:
    """Two blocks that read the same costly param-only value: it runs once in the prologue and both read one slot."""
    tapes = []
    for scale in (2.0, 3.0):
        b = TapeBuilder()
        shared = b.emit("mul", b.emit("sin", b.param(1)), b.param(0))
        b.output("f", b.emit("mul", b.emit("mul", b.point(0), shared), b.const(scale)))
        tapes.append(b.build())
    split = split_uniform_blocks(tapes, min_cost=8)
    assert split is not None and split.n_uniform == 1
    assert sorted(ins.op for ins in split.prologue.instrs) == [
        "mul",
        "param",
        "param",
        "sin",
    ]  # once, not per block
    reads = [
        {ins.imm for ins in main.instrs if ins.op == "param"} for main in split.mains
    ]
    assert reads[0] == reads[1] == {split.n_params}
    params = torch.rand(3, 2, dtype=torch.float64)
    points = torch.rand(10, 3, dtype=torch.float64)
    uniform = interp.run(split.prologue, points[:1], params)
    ext = torch.cat(
        [params] + [uniform[name] for name, _ in split.prologue.outputs], dim=1
    )
    for tape, main in zip(tapes, split.mains):
        assert torch.equal(
            interp.run(tape, points, params)["f"], interp.run(main, points, ext)["f"]
        )
