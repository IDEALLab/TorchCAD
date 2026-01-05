"""Iterate bodies as functions (emit_cuda.body_lines): one function per distinct body text.

Two iterate loops whose bodies differ only in a constant share one function (the constant is an
argument); the CUDA kernel gives the interpreter's values.
"""

import pytest
import torch

from torchcad.compiler import interp
from torchcad.compiler.backends.cuda import emit as emit_cuda
from torchcad.compiler.backends.cuda import runtime as runtime_cuda
from torchcad.compiler.ir import Tape, TapeBuilder
from torchcad.compiler.macros.iterate import Iterate, emit_iterate

needs_cuda = pytest.mark.cuda


def damped_step(factor: float) -> Iterate:
    """x <- x * factor + y (y invariant), 3 steps."""
    b = TapeBuilder()
    x, y = b.emit("local", imm=0), b.emit("local", imm=1)
    b.output("o0", b.emit("add", b.emit("mul", x, b.const(factor)), y))
    return Iterate(b.build(), 3, 1, 1, 1)


def two_loops() -> Tape:
    """Field = loop(factor 0.5) + loop(factor 0.25), both started at point x with invariant point y."""
    b = TapeBuilder()
    px, py = b.point(0), b.point(1)
    first = emit_iterate(b, damped_step(0.5), [px], [py])[0]
    second = emit_iterate(b, damped_step(0.25), [b.emit("id", px)], [py])[0]
    b.output("f", b.emit("add", first, second))
    return b.build()


def test_bodies_equal_up_to_constants_share_one_function() -> None:
    source = emit_cuda.emit(two_loops())
    names = set(emit_cuda._FUNCTION_NAME.findall(source))
    assert len(names) == 1
    (name,) = names
    assert source.count(f"{name}(") == 3  # the definition and two calls
    assert (
        "0x1.0000000000000p-1" in source and "0x1.0000000000000p-2" in source
    )  # constants passed at the calls


@needs_cuda
def test_body_functions_give_interpreter_values() -> None:
    device = "cuda"
    tape = two_loops()
    points = torch.rand(
        1000, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(0)
    ).to(device)
    params = torch.zeros(2, 0, dtype=torch.float64, device=device)
    out = runtime_cuda.run(tape, points, params)["f"]
    ref = interp.run(tape, points, params)["f"]
    assert torch.equal(out, ref.expand_as(out))
