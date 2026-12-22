"""softmax and tan (needed by bezier_halfplane and cst_wing): kernels vs eager torch, and stingray_uav end to end.

Per-op tests: one design per row, the k softmax inputs (or the tan input) are params, so no sum over
points or designs is involved: forward and gradient must have the same bits as eager autograd.
"""

from pathlib import Path

import pytest
import torch

from torchcad.compiler import interp
from torchcad.compiler.ad import reverse
from torchcad.compiler.backends.cuda import runtime as runtime_cuda
from torchcad.compiler.ir import Tape, TapeBuilder
from torchcad.compiler.program import compile_program, numeric_params
from torchcad.compiler.softmax import emit_softmax
from torchcad.program import CADProgram

STINGRAY = Path(__file__).parents[2] / "tests/programs/aero/yaml/stingray_uav.yaml"
RUNS = {"cuda": runtime_cuda.run}
DEVICES = [pytest.param("cuda", marks=pytest.mark.cuda)]
CASES = [pytest.param("cuda", k, marks=pytest.mark.cuda) for k in [3, 8, 16]]


def softmax_tape(k: int, j: int) -> Tape:
    """y = softmax(param0 .. param{k-1})_j."""
    b = TapeBuilder()
    ys = emit_softmax(b.emit, [b.param(i) for i in range(k)])
    b.output("y", ys[j])
    return b.build()


def run_rows(run, tape: Tape, params: torch.Tensor) -> dict[str, torch.Tensor]:
    """Run with one dummy point; outputs [C]."""
    point = torch.zeros(1, 3, dtype=params.dtype, device=params.device)
    return {name: v[:, 0] for name, v in run(tape, point, params).items()}


def inputs(k: int, device: str, dtype: torch.dtype) -> torch.Tensor:
    """[C, k]: random rows (scale 5), plus rows with ties and a row of equal values."""
    g = torch.Generator().manual_seed(k)
    x = torch.randn(4099, k, generator=g, dtype=torch.float64) * 5
    x[:50, 1] = x[:50, 0]
    x[50] = 1.0
    return x.to(device=device, dtype=dtype)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(("device", "k"), CASES)
def test_softmax_matches_eager(device: str, k: int, dtype: torch.dtype) -> None:
    """Forward and gradient of every output: kernel and interpreter == eager torch, bit for bit."""
    x = inputs(k, device, dtype).requires_grad_(True)
    y = torch.softmax(x, dim=-1)
    for j in range(k):
        (grad,) = torch.autograd.grad(y[:, j].sum(), x, retain_graph=True)
        tape = reverse(softmax_tape(k, j), "y")
        for label, run in (("interp", interp.run), ("kernel", RUNS[device])):
            out = run_rows(run, tape, x.detach())
            assert torch.equal(out["y"], y[:, j].detach()), f"{label} forward j={j}"
            got = torch.stack([out[f"grad_param{i}"] for i in range(k)], dim=1)
            assert torch.equal(got, grad), (
                f"{label} grad j={j}: {int((got != grad).sum())} differ"
            )


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("device", DEVICES)
def test_tan_matches_eager(device: str, dtype: torch.dtype) -> None:
    """tan forward and gradient: kernel == eager torch, bit for bit."""
    x = (
        torch.rand(
            4099, 1, generator=torch.Generator().manual_seed(1), dtype=torch.float64
        )
        * 3
        - 1.5
    )
    x = x.to(device=device, dtype=dtype).requires_grad_(True)
    y = torch.tan(x)
    (grad,) = torch.autograd.grad(y.sum(), x)
    b = TapeBuilder()
    b.output("y", b.emit("tan", b.param(0)))
    out = run_rows(RUNS[device], reverse(b.build(), "y"), x.detach())
    assert torch.equal(out["y"], y[:, 0].detach())
    assert torch.equal(out["grad_param0"], grad[:, 0])


@pytest.mark.parametrize("device", DEVICES)
def test_stingray_compiles(device: str) -> None:
    """stingray_uav (cst_wing: tan, bezier_halfplane: softmax) lowers and matches eager with tensor params.

    Reference = eager with the numeric params as tensors (as the kernel sees them): with Python numbers,
    eager evaluates derived YAML expressions in float64 Python math (1-ulp differences in fp32).
    Bodies without a bezier_surface: bit-identical. The fuselage (bezier_surface): parity; eager's own
    fp32 bmm order depends on the number of points (cuBLAS kernel choice), and the Gauss-Newton solve
    amplifies it where it has not converged.
    """
    prog = CADProgram.load_from_yaml(STINGRAY, device=device)
    compile_program(
        prog, device, torch.float32
    )  # raises NotImplementedError if an op has no rule
    lo, hi = torch.tensor(prog.xyz_min), torch.tensor(prog.xyz_max)
    points = (
        lo
        + (hi - lo) * torch.rand(20_000, 3, generator=torch.Generator().manual_seed(0))
    ).to(device)
    compiled = prog(points, backend="compiled")
    eager = prog.with_params(**numeric_params(prog, device, torch.float32))(
        points, backend="eager"
    )
    assert isinstance(compiled, dict) and isinstance(eager, dict)
    for name in eager:
        diff = (compiled[name] - eager[name]).abs()
        print(
            f"\nstingray {device} {name}: max |compiled - eager| = {diff.max().item():.3g}, "
            f"{int((diff > 0).sum())} of {diff.numel()} differ",
            end="",
        )
        if name == "aircraft":
            assert (diff > 1e-4).float().mean() < 0.01
        else:
            assert torch.equal(compiled[name], eager[name])
