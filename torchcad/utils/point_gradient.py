"""Gradient of a field in its points, inside an op: exact, differentiable again, and compiled in forward mode.

Eager, point_gradient is one autograd call. The compiler cannot trace autograd: while it traces (inside
iteration.marked_iterations()), the field runs once between two marker ops instead:

    torchcad::grad_begin(points) -> points          (a copy)
    ... the field ...
    torchcad::grad_end(points, value) -> gradient   (zeros: the trace only needs the shape)

The compiler (compiler/frontend/gradient_region.py) replaces the pair by the tangents of the ops between them.

A field with a fixed_iterations loop has no tangent rule. The caller must not use point_gradient for it:
iteration.watch_iterations() tells.
"""

from collections.abc import Callable

import torch
from torch import Tensor

from torchcad.utils.custom_ops import without_dynamo_guard
from torchcad.utils.iteration import is_marking


@torch.library.custom_op("torchcad::grad_begin", mutates_args=())
def grad_begin(points: Tensor) -> Tensor:
    """Marker before the field: a copy of the points."""
    return points.clone()


@grad_begin.register_fake
def grad_begin_fake(points: Tensor) -> Tensor:
    return torch.empty_like(points)


without_dynamo_guard(grad_begin)


@torch.library.custom_op("torchcad::grad_end", mutates_args=())
def grad_end(points: Tensor, value: Tensor) -> Tensor:
    """Marker after the field: stands for d value / d points."""
    return torch.zeros_like(points)


@grad_end.register_fake
def grad_end_fake(points: Tensor, value: Tensor) -> Tensor:
    return torch.empty_like(points)


without_dynamo_guard(grad_end)


def point_gradient(
    field: Callable[[Tensor], Tensor], points: Tensor, keep_graph: bool
) -> tuple[Tensor, Tensor]:
    """A field and its gradient in the points. Does not work under torch.inference_mode.

    Args:
        field: [B, N, 3] -> [B, N]. No fixed_iterations loop inside.
        points: [B, N, 3] points, one row per design (points shared by several designs must be expanded:
            their gradients would be added up).
        keep_graph: The results can be differentiated in the points and in what the field reads.

    Returns:
        (value [B, N], gradient [B, N, 3]).
    """
    if is_marking():
        points = grad_begin(points)
        value = field(points)
        return value, grad_end(points, value)
    with torch.enable_grad():
        if keep_graph:
            points = points.clone()
        else:
            points = points.detach()
        if not points.requires_grad:
            points.requires_grad_()
        value = field(points)
        (gradient,) = torch.autograd.grad(value.sum(), points, create_graph=keep_graph)
    return (value if keep_graph else value.detach()), gradient
