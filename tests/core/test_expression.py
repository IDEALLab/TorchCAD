"""Span expressions of cst_wing (torchcad.expression.parse_span_expression): values, params, errors.

Trigonometry in degrees and smoothstep: tests/aero/test_cst_wing.py. `^` gradients: test_param_expressions.py.
"""

import math

import pytest
import torch

from torchcad.expression import parse_span_expression


def value(expression: str, eta: float = 0.25, **params) -> float:
    """The expression at one eta."""
    tensors = {name: torch.tensor([[v]]) for name, v in params.items()}
    return parse_span_expression(expression, tensors)(torch.tensor([[eta]])).item()


@pytest.mark.parametrize(
    "expression,expected",
    [
        ("1 + eta * 2", 1.5),
        ("(1 + eta) * 2", 2.5),
        ("-eta / 2", -0.125),
        ("eta^2", 0.0625),
        ("eta^0.5", 0.5),
        ("sqrt(eta)", 0.5),
        ("abs(eta - 1)", 0.75),
        ("cos(eta * 720)", -1.0),
        ("tan(eta * 180)", 1.0),
        ("atan(4 * eta)", 45.0),
        ("atan2(eta, eta)", 45.0),
        ("tanh(eta)", math.tanh(0.25)),
        ("sigmoid(eta - 0.25)", 0.5),
        ("clamp(eta, 0.5, 1)", 0.5),
        ("min(eta, 0.5, 0.1)", 0.1),
        ("max(eta, 0.5, 0.1)", 0.5),
        ("softmin(eta, 2, 100)", 0.25),
        ("softmax(eta, 2, 100)", 2.0),
        ("softabs(eta - 2.25, 100)", 1.99),
        ("$root * (1 - $taper * eta)", 1.75),
    ],
)
def test_value(expression, expected):
    params = {"root": 2.0, "taper": 0.5} if "$" in expression else {}
    assert value(expression, **params) == pytest.approx(expected, abs=1e-4)


def test_batched_param():
    provider = parse_span_expression("$c * eta", {"c": torch.tensor([[1.0], [2.0]])})
    got = provider(torch.tensor([[0.5, 1.0]]).expand(2, -1))
    assert torch.equal(got, torch.tensor([[0.5, 1.0], [1.0, 2.0]]))


@pytest.mark.parametrize(
    "expression,error",
    [
        ("eta +", "Syntax error"),
        ("eta - $missing", "Unknown parameter"),
        ("log(eta)", "Unsupported function"),
        ("eta + w", "Unknown variable"),
        ("eta + x", "Unknown variable"),
        ("sqrt(eta, 2)", "takes 1 argument"),
    ],
)
def test_error(expression, error):
    with pytest.raises(ValueError, match=error):
        value(expression)
