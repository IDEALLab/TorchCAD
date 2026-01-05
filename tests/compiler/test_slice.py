"""Thin vertical slice: eager TorchCAD vs tape interpreter vs CUDA kernel (forward values)."""

import pytest
import torch
from slice_tree import build_tape, diff_report, eager_field, make_inputs

from torchcad.compiler import interp
from torchcad.compiler.backends.cuda import runtime as runtime_cuda

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)]
DTYPES = [torch.float32, torch.float64]
needs_cuda = pytest.mark.cuda


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
def test_interp_matches_eager_bitwise(device: str, dtype: torch.dtype) -> None:
    """The interpreter uses the same torch calls as eager, so the bits must match."""
    params, points = make_inputs(device, dtype)
    ref = eager_field(params, points)
    out = interp.run(build_tape(), points, params)["field"]
    print("\n" + diff_report(f"eager vs interp [{device}, {dtype}]", ref, out))
    assert torch.equal(ref, out)


@needs_cuda
@pytest.mark.parametrize("dtype", DTYPES)
def test_cuda_kernel_vs_interp(dtype: torch.dtype) -> None:
    """Kernel vs interpreter: bit-identical."""
    params, points = make_inputs("cuda", dtype)
    tape = build_tape()
    ref = interp.run(tape, points, params)["field"]
    out = runtime_cuda.run(tape, points, params)["field"]
    print("\n" + diff_report(f"interp vs cuda [{dtype}]", ref, out))
    assert torch.equal(ref, out)
