"""CUDA constants: inf and nan have no C hex literal, so the emitter writes their bit pattern."""

import math

import pytest
import torch

from torchcad.compiler.backends.cuda import emit as emit_cuda
from torchcad.compiler.backends.cuda import runtime as runtime_cuda
from torchcad.compiler.ir import Tape, TapeBuilder

needs_cuda = pytest.mark.cuda


def test_finite_literal_is_hex() -> None:
    assert emit_cuda._literal(1.5) == "(scalar_t)(0x1.8000000000000p+0)"


@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan])
def test_inf_and_nan_literals_are_bit_patterns(value: float) -> None:
    literal = emit_cuda._literal(value)
    assert "__longlong_as_double" in literal
    assert "inf" not in literal and "nan" not in literal


def min_with_inf() -> Tape:
    """Field = min(x, +inf) + max(y, -inf): x + y wherever the constants are right."""
    b = TapeBuilder()
    px, py = b.point(0), b.point(1)
    low = b.emit("min", px, b.const(math.inf))
    high = b.emit("max", py, b.const(-math.inf))
    b.output("f", b.emit("add", low, high))
    return b.build()


@needs_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_kernel_with_inf_constant_compiles_and_runs(dtype: torch.dtype) -> None:
    points = torch.randn(
        64, 3, dtype=dtype, generator=torch.Generator().manual_seed(0)
    ).to("cuda")
    params = torch.zeros(1, 0, dtype=dtype, device="cuda")
    out = runtime_cuda.run(min_with_inf(), points, params)["f"]
    torch.testing.assert_close(out[0], points[:, 0] + points[:, 1])
