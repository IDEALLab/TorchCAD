"""Traceable param checks (torchcad.utils.checks) and value-independent workplane rotation.

Both let a tracer (make_fx) record a tree with its params as graph inputs:
a check becomes a torchcad::check op instead of a Python branch on a tensor value.
"""

import pytest
import torch
from torch import Tensor
from torch.fx.experimental.proxy_tensor import make_fx

from torchcad.core import Shape
from torchcad.stdlib.operations.loft import loft
from torchcad.stdlib.primitives import circle
from torchcad.stdlib.workplane import Workplane
from torchcad.utils.checks import check


def test_check_passes() -> None:
    check(torch.tensor([True, True]), "never raised")


def test_check_fails_with_values_in_message() -> None:
    with pytest.raises(ValueError, match=r"^bad: \[1.0, 2.0\]$"):
        check(torch.tensor([True, False]), "bad: {}", [torch.tensor([1.0, 2.0])])


def _loft(min_t: Tensor, max_t: Tensor) -> Shape:
    """Loft between two unit circles along z."""
    profile = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )
    return loft(profile, profile, axis="z", min=min_t, max=max_t)


def test_loft_message_unchanged() -> None:
    with pytest.raises(ValueError) as error:
        _loft(torch.tensor([[1.0]]), torch.tensor([[1.0]]))
    assert str(error.value) == (
        "loft() requires min != max. Got min=1.0, max=1.0. "
        "Note: min can be greater than max to reverse the loft direction."
    )


def test_loft_traces_with_params_as_inputs() -> None:
    """make_fx records the check; the traced graph evaluates and checks new param values."""

    def field(points: Tensor, min_t: Tensor, max_t: Tensor) -> Tensor:
        return _loft(min_t, max_t)(points)

    points = torch.rand(64, 3) * 4 - 2
    graph = make_fx(field)(points, torch.tensor([[-1.0]]), torch.tensor([[1.0]]))
    assert any(
        node.target == torch.ops.torchcad.check.default for node in graph.graph.nodes
    )

    new_min, new_max = torch.tensor([[-2.0]]), torch.tensor([[0.5]])
    assert torch.equal(graph(points, new_min, new_max), field(points, new_min, new_max))
    with pytest.raises(ValueError, match="requires min != max"):
        graph(points, torch.tensor([[1.0]]), torch.tensor([[1.0]]))


def test_rotation_zero_with_axis_is_identity() -> None:
    """rotate = 0 with rotate_axis now rotates by the identity: same bits as no rotation."""
    plain = Workplane.from_base("xz")
    zero = Workplane.from_base("xz", rotate=torch.zeros(1, 1), rotate_axis="x")
    assert torch.equal(plain.u, zero.u)
    assert torch.equal(plain.v, zero.v)


def test_rotation_has_gradient_at_zero() -> None:
    """The rotation is kept at rotate = 0, so an optimizer sees d plane / d rotate there."""
    rotate = torch.zeros(1, 1, requires_grad=True)
    plane = Workplane.from_base("xz", rotate=rotate, rotate_axis="x")
    plane.v.sum().backward()
    assert rotate.grad is not None and rotate.grad.abs().item() > 0
