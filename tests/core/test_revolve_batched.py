"""Revolve with batched angles [B, 1]: each design uses its own angle."""

import pytest
import torch
from torch import Tensor
from torch.fx.experimental.proxy_tensor import make_fx

from torchcad.stdlib.operations.revolve import revolve
from torchcad.stdlib.primitives import rectangle

PARTIAL = ([0.0, 30.0, 90.0], [90.0, 210.0, 45.0])  # small, large, negative span
FULL = ([0.0, 360.0, 10.0], [360.0, 0.0, 370.0])
MIXED = ([0.0, 0.0, 30.0], [360.0, 90.0, 270.0])  # full, small, large


def _profile(batch: int):
    return rectangle(
        size=torch.tensor([[1.0, 0.6]]).repeat(batch, 1),
        center=torch.tensor([[1.0, 0.0]]).repeat(batch, 1),
        plane="xy",
    )


def _points(batch: int) -> Tensor:
    generator = torch.Generator().manual_seed(0)
    return torch.rand(batch, 256, 3, generator=generator) * 4 - 2


def _angles(values: list[float]) -> Tensor:
    return torch.tensor(values).unsqueeze(1)


def _grad(angle: Tensor) -> Tensor:
    """Angle gradient; None (full revolve never touches the angle) counts as zero."""
    return torch.zeros_like(angle) if angle.grad is None else angle.grad


def _backward(field: Tensor, weights: Tensor) -> None:
    """Backward through field; a full revolve does not depend on the angles (no graph)."""
    if field.requires_grad:
        (field * weights).sum().backward()


@pytest.mark.parametrize(
    "case", [PARTIAL, FULL, MIXED], ids=["partial", "full", "mixed"]
)
def test_batched_matches_per_design_loop(case: tuple[list[float], list[float]]) -> None:
    starts, ends = case
    batch = len(starts)
    points = _points(batch)

    start = _angles(starts).requires_grad_()
    end = _angles(ends).requires_grad_()
    field = revolve(_profile(batch), axis="y", start_angle=start, end_angle=end)(points)
    weights = torch.rand(field.shape, generator=torch.Generator().manual_seed(1))
    _backward(field, weights)

    for design in range(batch):
        start_one = _angles([starts[design]]).requires_grad_()
        end_one = _angles([ends[design]]).requires_grad_()
        field_one = revolve(
            _profile(1), axis="y", start_angle=start_one, end_angle=end_one
        )(points[design : design + 1])
        _backward(field_one, weights[design : design + 1])
        assert torch.equal(field[design : design + 1], field_one)
        assert torch.equal(_grad(start)[design], _grad(start_one)[0])
        assert torch.equal(_grad(end)[design], _grad(end_one)[0])


def test_batched_angle_gradient_is_nonzero() -> None:
    start = _angles(PARTIAL[0]).requires_grad_()
    end = _angles(PARTIAL[1]).requires_grad_()
    field = revolve(_profile(3), axis="y", start_angle=start, end_angle=end)(_points(3))
    field.sum().backward()
    assert end.grad is not None and torch.all(end.grad != 0)


@pytest.mark.parametrize("case", [PARTIAL, MIXED], ids=["partial", "mixed"])
def test_batched_make_fx_trace(case: tuple[list[float], list[float]]) -> None:
    starts, ends = case
    shape = revolve(
        _profile(3), axis="y", start_angle=_angles(starts), end_angle=_angles(ends)
    )
    points = _points(3)
    graph = make_fx(lambda p: shape(p))(points)
    other = _points(3) * 0.5
    assert torch.equal(graph(other), shape(other))


def test_zero_span_in_one_design_raises() -> None:
    with pytest.raises(ValueError, match="start_angle != end_angle"):
        revolve(
            _profile(2),
            axis="y",
            start_angle=_angles([0.0, 30.0]),
            end_angle=_angles([90.0, 30.0]),
        )


def test_angle_batch_must_match_shape_batch() -> None:
    with pytest.raises(ValueError, match="batch size"):
        revolve(
            _profile(2),
            axis="y",
            start_angle=_angles([0.0] * 3),
            end_angle=_angles([90.0] * 3),
        )
