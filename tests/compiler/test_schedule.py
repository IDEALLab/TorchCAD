"""schedule: forward tapes in an order that keeps few values live, same values bit for bit."""

import pytest
import torch
from slice_tree import build_tape, make_inputs
from test_passes import param_loop_inputs, param_loop_tape

from torchcad.compiler import interp
from torchcad.compiler.ad import reverse
from torchcad.compiler.backends.cuda import emit as emit_cuda
from torchcad.compiler.backends.cuda import runtime as runtime_cuda
from torchcad.compiler.ir import Tape, TapeBuilder
from torchcad.compiler.passes import cse
from torchcad.compiler.schedule import dfs_order, max_live, schedule

needs_cuda = pytest.mark.cuda


def wide_then_narrow() -> Tape:
    """Two products of 3 values each, all 6 values computed first (tape order keeps 6 live, DFS order 4)."""
    b = TapeBuilder()
    x = b.point(0)
    values = [b.emit("mul", x, b.const(float(i + 2))) for i in range(6)]
    first = b.emit("mul", b.emit("mul", values[0], values[1]), values[2])
    second = b.emit("mul", b.emit("mul", values[3], values[4]), values[5])
    b.output("f", b.emit("add", first, second))
    return b.build()


def wide_outputs(n: int) -> Tape:
    """n outputs that are all different values: all n live until the end."""
    b = TapeBuilder()
    x = b.point(0)
    for i in range(n):
        b.output(f"o{i}", b.emit("mul", x, b.const(float(i + 1))))
    return b.build()


def check_topological(tape: Tape, order: list[int]) -> None:
    assert sorted(order) == list(range(len(tape.instrs)))
    position = {k: p for p, k in enumerate(order)}
    for k, ins in enumerate(tape.instrs):
        assert all(position[a] < position[k] for a in ins.args)


@pytest.mark.parametrize(
    "make_tape",
    [
        build_tape,
        lambda: reverse(build_tape(), "field"),
        param_loop_tape,
        wide_then_narrow,
    ],
)
def test_order_is_topological_permutation(make_tape) -> None:
    tape = make_tape()
    check_topological(tape, dfs_order(tape))


def test_dfs_order_defines_values_next_to_use() -> None:
    tape = wide_then_narrow()
    assert max_live(tape) == 6  # the 6 values (x is free once the last one is computed)
    assert (
        max_live(schedule(tape)) == 4
    )  # x, the first product, and two values of the second


def test_max_live_counts_outputs_to_the_end() -> None:
    assert max_live(wide_outputs(5)) == 5
    assert max_live(schedule(wide_outputs(5))) == 5


def test_schedule_keeps_outputs_and_bits_slice_tree() -> None:
    params, points = make_inputs("cpu", torch.float64)
    for tape in (build_tape(), cse(reverse(build_tape(), "field"))):
        ordered = schedule(tape)
        assert [name for name, _ in ordered.outputs] == [
            name for name, _ in tape.outputs
        ]
        assert len(ordered.instrs) == len(tape.instrs)
        ref, out = interp.run(tape, points, params), interp.run(ordered, points, params)
        assert all(torch.equal(ref[name], out[name]) for name in ref)


def test_schedule_keeps_bits_loop_and_winner() -> None:
    params, points = param_loop_inputs(torch.float64)
    tape = param_loop_tape()
    ordered = schedule(tape)
    ref, out = interp.run(tape, points, params), interp.run(ordered, points, params)
    assert all(torch.equal(ref[name], out[name]) for name in ref)


def test_forward_source_caps_registers_only_when_many_values_live() -> None:
    narrow = runtime_cuda.forward_source(wide_outputs(10))
    wide = runtime_cuda.forward_source(wide_outputs(runtime_cuda.REGISTER_CAP + 10))
    explicit = runtime_cuda.forward_source(
        wide_outputs(runtime_cuda.REGISTER_CAP + 10), auto_cap=False
    )
    assert "__maxnreg__" not in narrow and "__maxnreg__" not in explicit
    assert f"__maxnreg__({runtime_cuda.REGISTER_CAP})" in wide


@needs_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "make_tape", [build_tape, lambda: cse(reverse(build_tape(), "field"))]
)
def test_scheduled_kernel_same_bits_cuda(make_tape, dtype: torch.dtype) -> None:
    """Kernel in tape order (emit_cuda.emit) and in schedule order (forward_source): same bits."""
    tape = make_tape()
    params, points = make_inputs("cuda", dtype)
    plain = runtime_cuda.compile_source(
        ("plain", tape), lambda: emit_cuda.emit(tape), dtype
    )
    ordered = runtime_cuda.compile_tape(tape, dtype, cse=False)
    names = [name for name, _ in tape.outputs]
    ref = runtime_cuda.launch(plain, names, points, params)
    out = runtime_cuda.launch(ordered, names, points, params)
    assert all(torch.equal(ref[name], out[name]) for name in names)


@needs_cuda
def test_register_cap_compiles_and_binds() -> None:
    tape = wide_outputs(runtime_cuda.REGISTER_CAP + 60)
    kernel = runtime_cuda.compile_tape(tape, torch.float32)
    regs, _ = runtime_cuda.kernel_resources(kernel)
    assert regs <= runtime_cuda.REGISTER_CAP
    points = torch.rand(1000, 3, device="cuda")
    out = runtime_cuda.launch(
        kernel,
        [name for name, _ in tape.outputs],
        points,
        torch.zeros(1, 0, device="cuda"),
    )
    assert torch.equal(out["o3"][0], points[:, 0] * 4.0)


def cross_tape() -> Tape:
    """The 3 components of cross(point, params[0:3])."""
    b = TapeBuilder()
    point, param = [b.point(a) for a in range(3)], [b.param(s) for s in range(3)]
    for c in range(3):
        b.output(f"c{c}", b.emit("cross", *point, *param, imm=float(c)))
    return b.build()


@needs_cuda
def test_cross_keeps_no_local_array() -> None:
    """tk_cross gives torch's bits and needs no local memory. (The old array version also folds in a kernel
    this small; in stingray_uav's VJP it did not, and NVVM gave its stack slot to a live iterate carry store.)"""
    tape = cross_tape()
    kernel = runtime_cuda.compile_tape(tape, torch.float32)
    assert runtime_cuda.kernel_resources(kernel)[1] == 0
    points, params = (
        torch.randn(1000, 3, device="cuda"),
        torch.randn(1, 3, device="cuda"),
    )
    out = runtime_cuda.launch(
        kernel, [name for name, _ in tape.outputs], points, params
    )
    ref = torch.linalg.cross(points, params.expand(1000, 3), dim=1)
    assert all(torch.equal(out[f"c{c}"][0], ref[:, c]) for c in range(3))
