"""Same inputs -> same bits across repeated calls.

The kernels have no float atomics and no cross-thread reductions: one thread per (design, point).
The sums over points and designs run in torch (deterministic).
"""

from functools import reduce

import pytest
import torch
from oracle import load_program
from test_frontend import bounded_points

from torchcad import compiler
from torchcad.compiler.program import numeric_params

needs_cuda = pytest.mark.cuda


def repeated_cuda_runs() -> list[list[torch.Tensor]]:
    """Forward, autograd gradients and double backward, 4 calls on loft_basic."""
    prog = load_program("loft_basic.yaml", "cuda", torch.float32)
    fn = compiler.compile(prog)
    points = bounded_points(prog, "cuda", torch.float32)[:4096]
    runs = []
    for _ in range(4):
        leaves = {
            k: v.clone().requires_grad_(True)
            for k, v in numeric_params(prog, "cuda", torch.float32).items()
        }
        pts = points.clone().requires_grad_(True)
        field = reduce(torch.minimum, list(fn(pts, None, **leaves).values()))
        grads = torch.autograd.grad(
            (field**2).sum(), [pts, *leaves.values()], create_graph=True
        )
        total = sum(g.sum() for g in grads)
        assert isinstance(total, torch.Tensor)
        second = torch.autograd.grad(total, [pts, *leaves.values()])
        runs.append([field.detach(), *[g.detach() for g in grads], *second])
    return runs


@needs_cuda
def test_cuda_repeated_calls_bit_identical() -> None:
    """Repeated calls give the same bits."""
    runs = repeated_cuda_runs()
    for later in runs[1:]:
        assert all(torch.equal(a, b) for a, b in zip(runs[0], later))
