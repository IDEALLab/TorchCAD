"""Field gradients by autograd, shared by the constraint searches, ray casting and the GUI solve."""

import torch
from torch import Tensor


def value_and_gradient(fn, x: Tensor) -> tuple[Tensor, Tensor]:
    """fn(x) and its gradient in the points x (B, N, 3), both detached. Also under no_grad: searches need it."""
    with torch.enable_grad():
        x = x.detach().requires_grad_(True)
        value = fn(x)
        # a batched fn at shared points: each design needs its own copy to differentiate
        if value.shape != x.shape[:-1]:
            x = x.detach().expand(*value.shape, 3).requires_grad_(True)
            value = fn(x)
        # a constant (the margin of a face that is its body's whole surface): slope 0
        if not value.requires_grad:
            return value.detach(), torch.zeros_like(x)
        (gradient,) = torch.autograd.grad(value.sum(), x)
    return value.detach(), gradient


def value_and_gradient_graph(fn, x: Tensor) -> tuple[Tensor, Tensor]:
    """fn(x) and its gradient in the points x, both with the graph kept (create_graph), also the graph of x."""
    with torch.enable_grad():
        if not x.requires_grad:
            x = x.detach().requires_grad_(True)
        value = fn(x)
        (gradient,) = torch.autograd.grad(value.sum(), x, create_graph=True)
    return value, gradient


def batched_jacobian(y: Tensor, x: Tensor) -> Tensor:
    """d y / d x, (B, m, n) for y (B, m) and x (B, n), in one batched backward pass; 0 where y does not read x.

    Row b of y must read row b of x only. Keeps the graph of y (retain_graph).
    """
    m = y.shape[-1]
    basis = torch.eye(m, dtype=y.dtype, device=y.device)[:, None, :].expand(m, *y.shape)
    (rows,) = torch.autograd.grad(
        y, x, basis, retain_graph=True, allow_unused=True, is_grads_batched=True
    )
    if rows is None:
        rows = torch.zeros(m, *x.shape, dtype=x.dtype, device=x.device)
    return rows.movedim(0, -2)
