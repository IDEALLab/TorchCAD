"""vector_length (torchcad.utils.norm): torch.norm with derivatives that are finite at length 0.

Run with: python -m pytest tests/utils/test_norm.py -v
"""

import pytest
import torch
from torch import Tensor

from torchcad.stdlib import box, circle, rectangle, sphere
from torchcad.utils.norm import vector_length

DTYPE = torch.float64


def _second(length, vectors: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Value, gradient and the gradient of the summed gradient of a length function."""
    vectors = vectors.clone().requires_grad_()
    value = length(vectors)
    (gradient,) = torch.autograd.grad(value.sum(), vectors, create_graph=True)
    (second,) = torch.autograd.grad(gradient.sum(), vectors)
    return value.detach(), gradient.detach(), second


def test_equals_torch_norm_away_from_zero() -> None:
    """Value and gradient are the same numbers, the second derivative is the same up to rounding."""
    g = torch.Generator().manual_seed(0)
    vectors = torch.rand(2, 50, 3, generator=g, dtype=DTYPE) - 0.5
    ours = _second(vector_length, vectors)
    torchs = _second(lambda v: torch.norm(v, dim=-1), vectors)
    assert torch.equal(ours[0], torchs[0]) and torch.equal(ours[1], torchs[1])
    torch.testing.assert_close(ours[2], torchs[2], rtol=1e-12, atol=1e-12)


def test_derivatives_are_zero_at_length_zero() -> None:
    """torch.norm has a NaN second derivative there, and it reaches the other vectors' params through a sum. A vector
    of tiny numbers has the length 0 too."""
    vectors = torch.tensor(
        [[0.0, 0.0, 0.0], [1e-200, 0.0, 0.0], [0.3, 0.0, 0.4]], dtype=DTYPE
    )
    value, gradient, second = _second(vector_length, vectors)
    assert value.tolist() == [0.0, 0.0, 0.5]
    assert not gradient[:2].any() and not second[:2].any()
    assert second.isfinite().all()
    assert _second(lambda v: torch.norm(v, dim=-1), vectors)[2][:2].isnan().all()


def _one(*values: float) -> Tensor:
    return torch.tensor([list(values)], dtype=DTYPE)


SHAPES = {
    "circle axis": (
        lambda: circle(radius=_one(0.3), center=_one(0.0, 0.0), plane="xy"),
        [0.0, 0.0, 0.2],
    ),
    "sphere center": (
        lambda: sphere(radius=_one(0.3), center=_one(0.0, 0.0, 0.0)),
        [0.0, 0.0, 0.0],
    ),
    "inside a box": (
        lambda: box(size=_one(1.0, 1.0, 1.0), center=_one(0.0, 0.0, 0.0)),
        [0.1, 0.2, 0.0],
    ),
    "inside a rectangle": (
        lambda: rectangle(size=_one(1.0, 1.0), center=_one(0.0, 0.0), plane="xy"),
        [0.1, 0.2, 0.0],
    ),
}


@pytest.mark.parametrize("name", SHAPES)
def test_second_derivative_of_a_primitive_is_finite(name: str) -> None:
    """Where the distance is the length of a zero vector."""
    make, point = SHAPES[name]
    shape = make()
    points = torch.tensor([[point, [0.37, 0.21, 0.13]]], dtype=DTYPE)
    _, gradient, second = _second(shape, points)
    assert gradient.isfinite().all() and second.isfinite().all()
