"""Reverse-mode AD: tape gradients vs eager autograd, bit for bit.

Eager autograd sums param gradients over all points. To get one Jacobian row
per point from eager, each point m gets its own design (row m of an [M, P]
buffer), we evaluate the [M, M] field and backprop only its diagonal. Every
other entry gets a zero gradient, so the sums over points add only zeros.
"""

import pytest
import torch
from slice_tree import (
    BOX_CENTER,
    BOX_SIZE,
    N_DESIGNS,
    OFFSET,
    SPHERE_CENTER,
    build_tape,
    diff_report,
    eager_field,
    make_inputs,
)
from torch import Tensor

from torchcad.compiler import interp
from torchcad.compiler.ad import reverse
from torchcad.compiler.backends.cuda import runtime as runtime_cuda

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)]
DTYPES = [torch.float32, torch.float64]
needs_cuda = pytest.mark.cuda
N_POINTS = 512


def ad_inputs(device: str, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    """[M, P] params (design m % B for point m) and [M, 3] points with edge cases.

    Edge points: sphere centers (norm = 0), box centers, and points on a box face (clamp bound).
    """
    params, points = make_inputs("cpu", torch.float64)
    params = params[torch.arange(N_POINTS) % N_DESIGNS].clone()
    points = points[:N_POINTS].clone()
    b = N_DESIGNS
    points[0:b] = (
        params[0:b, SPHERE_CENTER : SPHERE_CENTER + 3]
        + params[0:b, OFFSET : OFFSET + 3]
    )
    points[b : 2 * b] = params[b : 2 * b, BOX_CENTER : BOX_CENTER + 3]
    points[2 * b : 3 * b] = params[2 * b : 3 * b, BOX_CENTER : BOX_CENTER + 3]
    points[2 * b : 3 * b, 0] += params[2 * b : 3 * b, BOX_SIZE] / 2
    return params.to(device, dtype), points.to(device, dtype)


def eager_grads(params: Tensor, points: Tensor) -> dict[str, Tensor]:
    """Per point: field, d field / d point [M, 3], d field / d params [M, P]."""
    params = params.clone().requires_grad_(True)
    points = points.clone().requires_grad_(True)
    field = eager_field(params, points).diagonal()
    field.sum().backward()
    return {
        "field": field.detach(),
        "grad_point": points.grad,
        "grad_param": params.grad,
    }


def tape_grads(run, params: Tensor, points: Tensor) -> dict[str, Tensor]:
    """Same as eager_grads, from the reverse tape. run = interp.run or runtime_cuda.run."""
    tape = reverse(build_tape(), "field")
    out = {name: value.diagonal() for name, value in run(tape, points, params).items()}
    return {
        "field": out["field"],
        "grad_point": torch.stack([out[f"grad_point{a}"] for a in range(3)], dim=-1),
        "grad_param": torch.stack(
            [out[f"grad_param{k}"] for k in range(tape.n_params)], dim=-1
        ),
    }


def compare(label: str, ref: dict[str, Tensor], out: dict[str, Tensor]) -> bool:
    """Print a diff line per quantity; True if all are bit-identical."""
    same = True
    for name, value in ref.items():
        print("\n" + diff_report(f"{label} {name}", value, out[name]), end="")
        same = same and torch.equal(value, out[name])
    return same


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
def test_interp_grads_match_eager(device: str, dtype: torch.dtype) -> None:
    params, points = ad_inputs(device, dtype)
    ref = eager_grads(params, points)
    out = tape_grads(interp.run, params, points)
    assert compare(f"eager vs interp [{device}, {dtype}]", ref, out)


@needs_cuda
@pytest.mark.parametrize("dtype", DTYPES)
def test_cuda_grads_match_eager(dtype: torch.dtype) -> None:
    params, points = ad_inputs("cuda", dtype)
    ref = eager_grads(params, points)
    out = tape_grads(runtime_cuda.run, params, points)
    assert compare(f"eager vs cuda [{dtype}]", ref, out)
