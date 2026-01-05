"""vmap rules of the torchcad_compiler ops: batched backward (is_grads_batched=True) vs one backward per row.

CUDA only. Shared points [N, 3] and per-design points [B, N, 3], B = 1 and 4, float64.
"""

import pytest
import torch
from fixture_files import FIXTURES
from test_program import perturbed
from torch import Tensor

from torchcad import compiler
from torchcad.program import CADProgram

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
DTYPE = torch.float64
N_POINTS = 6


def setup(designs: int, per_design: bool) -> tuple[int, Tensor, Tensor]:
    """(handle, points, params buffer) of taps_small.yaml on CUDA, both requiring grad."""
    prog = CADProgram.load_from_yaml(FIXTURES / "taps_small.yaml", device="cuda")
    field = compiler.compile(prog, "cuda", DTYPE)
    assert isinstance(field, compiler.CompiledField)
    values = perturbed(field.compiled.defaults, designs, scale=0.05)
    params = field.compiled.param_buffer(values).detach().requires_grad_(True)
    g = torch.Generator().manual_seed(1)
    shape = (designs, N_POINTS, 3) if per_design else (N_POINTS, 3)
    points = (torch.rand(*shape, generator=g, dtype=DTYPE) * 2 - 1).cuda()
    return field.handle, points.requires_grad_(True), params


def batched_and_looped(
    out: Tensor, inputs: tuple[Tensor, ...]
) -> tuple[list[Tensor], list[Tensor]]:
    """d out / d inputs per row of out: one batched backward, and one backward per row."""
    rows = out.numel()
    basis = torch.eye(rows, dtype=out.dtype, device=out.device).reshape(
        rows, *out.shape
    )
    batched = torch.autograd.grad(
        out, inputs, basis, retain_graph=True, is_grads_batched=True
    )
    looped = [
        torch.stack(parts)
        for parts in zip(
            *(
                torch.autograd.grad(out, inputs, basis[k], retain_graph=True)
                for k in range(rows)
            )
        )
    ]
    return list(batched), looped


CASES = [(1, False), (4, False), (1, True), (4, True)]


@needs_cuda
@pytest.mark.parametrize("designs,per_design", CASES)
def test_eval_vmap(designs: int, per_design: bool) -> None:
    handle, points, params = setup(designs, per_design)
    stacked = torch.stack([params, params * 1.01, params * 0.99]).detach()
    run = torch.ops.torchcad_compiler.eval
    batched = torch.vmap(lambda q: run(points.detach(), q, handle))(stacked)
    looped = torch.stack([run(points.detach(), q, handle) for q in stacked])
    assert torch.equal(batched, looped)


@needs_cuda
@pytest.mark.parametrize("designs,per_design", CASES)
def test_first_order_batched(designs: int, per_design: bool) -> None:
    """The Jacobian of the fields (eval_vjp under vmap)."""
    handle, points, params = setup(designs, per_design)
    fields = torch.ops.torchcad_compiler.eval(points, params, handle)
    batched, looped = batched_and_looped(fields, (points, params))
    for b, ref in zip(batched, looped):
        torch.testing.assert_close(b, ref, rtol=1e-13, atol=1e-15)


@needs_cuda
@pytest.mark.parametrize("designs,per_design", CASES)
def test_second_order_batched(designs: int, per_design: bool) -> None:
    """The Jacobian of the point gradient (eval_vjp_vjp under vmap), as for a normal's slope in the params."""
    handle, points, params = setup(designs, per_design)
    fields = torch.ops.torchcad_compiler.eval(points, params, handle)
    (gradient,) = torch.autograd.grad(fields.sum(), points, create_graph=True)
    batched, looped = batched_and_looped(gradient, (points, params))
    for b, ref in zip(batched, looped):
        torch.testing.assert_close(b, ref, rtol=1e-13, atol=1e-15)
    assert any(b.abs().max() > 0 for b in batched)  # the slope reaches the params
