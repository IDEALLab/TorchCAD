"""Tests for parameter expression evaluation in substitute_params()."""

import pytest
import torch
import yaml

from torchcad.expression import parse_span_expression
from torchcad.loader import _eval_param_expr, substitute_params

# ---------------------------------------------------------------------------
# Basic expression evaluation
# ---------------------------------------------------------------------------


class TestSimpleSubstitution:
    """Existing $param behavior is preserved."""

    def test_simple_substitution_unchanged(self):
        """Simple $param still returns the value directly."""
        result = substitute_params("$radius", {"radius": 1.5})
        assert result == 1.5

    def test_simple_substitution_in_list(self):
        """Simple $param in a list still works."""
        result = substitute_params(["$x", "$y"], {"x": 1.0, "y": 2.0})
        assert result == [1.0, 2.0]


class TestArithmeticExpressions:
    """Expression evaluation with $param references."""

    def test_add_sub_expr(self):
        params = {"a": 1.0, "b": 3.0}
        assert _eval_param_expr("$a + $b", params) == 4.0
        assert _eval_param_expr("$a - $b", params) == -2.0

    def test_mul_div_expr(self):
        params = {"a": 6.0, "b": 3.0}
        assert _eval_param_expr("$a * $b", params) == 18.0
        assert _eval_param_expr("$a / $b", params) == 2.0

    def test_pure_literal_expr(self):
        """Expression with no params, just math."""
        # Goes through _eval_param_expr because substitute_params
        # only routes to it when $ is present — test _eval_param_expr directly
        result = _eval_param_expr("3/2", {})
        assert result == 1.5

    def test_parens_and_precedence(self):
        params = {"a": 1.0, "b": 2.0, "c": 3.0}
        result = _eval_param_expr("($a + $b) * $c", params)
        assert result == 9.0

    def test_power_with_caret(self):
        params = {"a": 3.0}
        result = _eval_param_expr("$a^2", params)
        assert result == 9.0

    def test_power_with_double_star(self):
        params = {"a": 2.0}
        result = _eval_param_expr("$a**3", params)
        assert result == 8.0

    def test_unary_minus(self):
        params = {"a": 5.0}
        result = _eval_param_expr("-$a", params)
        assert result == -5.0

    def test_complex_expression(self):
        """Expression like the fuselage YAML needs."""
        params = {"ps1_b": 4.0, "ps2_b": 2.0, "ps2_x": 0.5}
        result = _eval_param_expr("($ps1_b+$ps2_b)/2 - $ps2_x", params)
        assert result == pytest.approx(2.5)  # (4+2)/2 - 0.5 = 2.5


class TestMathFunctions:
    """Trig, sqrt, abs, and pi constant."""

    def test_sin(self):
        result = _eval_param_expr("sin($a)", {"a": 90.0})
        assert result == pytest.approx(1.0)

    def test_cos(self):
        result = _eval_param_expr("cos($a)", {"a": 0.0})
        assert result == pytest.approx(1.0)

    def test_tan(self):
        result = _eval_param_expr("tan($a)", {"a": 45.0})
        assert result == pytest.approx(1.0)

    def test_sqrt(self):
        result = _eval_param_expr("sqrt($a)", {"a": 9.0})
        assert result == pytest.approx(3.0)

    def test_abs(self):
        result = _eval_param_expr("abs($a)", {"a": -5.0})
        assert result == pytest.approx(5.0)

    def test_pi_constant(self):
        import math

        result = _eval_param_expr("pi", {})
        assert result == pytest.approx(math.pi)

    def test_pi_in_expression(self):
        """pi is still available as a constant (3.14159...)."""
        import math

        result = _eval_param_expr("pi", {})
        assert result == pytest.approx(math.pi)

    def test_pi_with_param(self):
        import math

        result = _eval_param_expr("$angle * pi / 180", {"angle": 90.0})
        assert result == pytest.approx(math.pi / 2)

    def test_sin_30_degrees(self):
        result = _eval_param_expr("sin(30)", {})
        assert result == pytest.approx(0.5)

    def test_cos_60_degrees(self):
        result = _eval_param_expr("cos(60)", {})
        assert result == pytest.approx(0.5)

    def test_nested_function(self):
        """sqrt(abs($x))"""
        result = _eval_param_expr("sqrt(abs($x))", {"x": -16.0})
        assert result == pytest.approx(4.0)

    def test_unknown_function_rejected(self):
        with pytest.raises(ValueError, match="not allowed"):
            _eval_param_expr("log($a)", {"a": 1.0})

    def test_sin_tensor(self):
        """sin works on batched tensors (degrees)."""
        a = torch.tensor([[0.0], [90.0], [180.0]])
        result = _eval_param_expr("sin($a)", {"a": a})
        assert isinstance(result, torch.Tensor)
        expected = torch.tensor([[0.0], [1.0], [0.0]])
        assert torch.allclose(result, expected, atol=1e-6)

    def test_cos_tensor(self):
        a = torch.tensor([[0.0], [180.0]])
        result = _eval_param_expr("cos($a)", {"a": a})
        assert isinstance(result, torch.Tensor)
        assert torch.allclose(result, torch.tensor([[1.0], [-1.0]]), atol=1e-5)

    def test_sqrt_tensor(self):
        a = torch.tensor([[4.0], [9.0], [16.0]])
        result = _eval_param_expr("sqrt($a)", {"a": a})
        expected = torch.tensor([[2.0], [3.0], [4.0]])
        assert torch.allclose(result, expected)

    def test_abs_tensor(self):
        a = torch.tensor([[-3.0], [0.0], [5.0]])
        result = _eval_param_expr("abs($a)", {"a": a})
        expected = torch.tensor([[3.0], [0.0], [5.0]])
        assert torch.allclose(result, expected)

    def test_pi_substitute_params(self):
        """'pi' alone through substitute_params resolves to math.pi."""
        import math

        result = substitute_params("pi", {})
        assert result == pytest.approx(math.pi)

    def test_sin_45_substitute_params(self):
        """'sin(45)' through substitute_params."""
        import math

        result = substitute_params("sin(45)", {})
        assert result == pytest.approx(math.sqrt(2) / 2)


class TestSubstituteParamsExpressions:
    """Test expression evaluation through substitute_params()."""

    def test_substitute_in_list(self):
        params = {"a": 1.0, "b": 5.0}
        result = substitute_params(["$a + 1", 3, "$b"], params)
        assert result[0] == pytest.approx(2.0)
        assert result[1] == 3
        assert result[2] == 5.0

    def test_substitute_expr_in_dict(self):
        params = {"w": 4.0, "h": 2.0}
        result = substitute_params({"area": "$w * $h"}, params)
        assert result["area"] == pytest.approx(8.0)

    def test_substitute_nested(self):
        params = {"r": 2.0}
        result = substitute_params({"size": ["$r * 2", "$r", "$r"]}, params)
        assert result["size"] == [pytest.approx(4.0), 2.0, 2.0]

    def test_pure_numeric_expr_in_list(self):
        """YAML parses '3/2' as a string — substitute_params evaluates it."""
        result = substitute_params(["3/2", 0], {})
        assert result[0] == pytest.approx(1.5)
        assert result[1] == 0

    def test_plain_string_not_evaluated(self):
        """Regular strings without $ or math operators stay as strings."""
        result = substitute_params("hello", {})
        assert result == "hello"

    def test_string_with_letters_not_evaluated(self):
        """String 'xy' should not be evaluated as math."""
        result = substitute_params("xy", {})
        assert result == "xy"


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


class TestExpressionErrors:
    """Error cases for expression evaluation."""

    def test_unknown_param_raises(self):
        with pytest.raises(ValueError, match="Unknown parameter.*nonexistent"):
            _eval_param_expr("$nonexistent + 1", {"a": 1.0})

    def test_unknown_param_in_substitute(self):
        """Unknown $param in expression raises through substitute_params."""
        with pytest.raises(ValueError, match="Unknown parameter"):
            substitute_params("$x + $missing", {"x": 1.0})

    def test_unsafe_ast_rejected_import(self):
        with pytest.raises(ValueError):
            _eval_param_expr("__import__('os')", {})

    def test_unsafe_ast_rejected_call(self):
        with pytest.raises(ValueError, match="not allowed"):
            _eval_param_expr("eval($a)", {"a": -1.0})

    def test_unsafe_ast_rejected_attribute(self):
        with pytest.raises(ValueError):
            _eval_param_expr("$a.__class__", {"a": 1.0})

    def test_invalid_syntax_raises(self):
        with pytest.raises(ValueError, match="Invalid expression syntax"):
            _eval_param_expr("$a +", {"a": 1.0})


class TestParseCache:
    """The parse of an expression string is cached; values and errors stay per call."""

    def test_same_expression_new_params(self):
        assert _eval_param_expr("($a + 1) * 2", {"a": 1.0}) == 4.0
        assert _eval_param_expr("($a + 1) * 2", {"a": 2.0}) == 6.0

    @pytest.mark.parametrize(
        ("expr", "params"),
        [
            ("$missing + 1", {"a": 1.0}),
            ("$a +", {"a": 1.0}),
            ("eval($a)", {"a": 1.0}),
            ("$a.__class__", {"a": 1.0}),
            ("foo + $a", {"a": 1.0}),
        ],
    )
    def test_errors_repeat(self, expr, params):
        """A second call raises the same error as the first (an error is never cached away)."""
        messages = []
        for _ in range(2):
            with pytest.raises(ValueError) as info:
                _eval_param_expr(expr, params)
            messages.append(str(info.value))
        assert messages[0] == messages[1]

    def test_unknown_param_checked_before_parse(self):
        """An unknown $param is reported even when the expression is also malformed."""
        with pytest.raises(ValueError, match="Unknown parameter"):
            _eval_param_expr("$missing +", {"a": 1.0})


# ---------------------------------------------------------------------------
# Tensor support (batched with_params)
# ---------------------------------------------------------------------------


class TestTensorExpressions:
    """Expression evaluation with tensor parameters (batched mode)."""

    def test_tensor_params(self):
        a = torch.tensor([[1.0], [2.0], [3.0]])  # [3, 1]
        b = torch.tensor([[10.0], [20.0], [30.0]])  # [3, 1]
        result = _eval_param_expr("$a + $b", {"a": a, "b": b})
        assert isinstance(result, torch.Tensor)
        expected = torch.tensor([[11.0], [22.0], [33.0]])
        assert torch.allclose(result, expected)

    def test_mixed_tensor_scalar(self):
        """Tensor param mixed with literal scalar."""
        a = torch.tensor([[2.0], [4.0]])  # [2, 1]
        result = _eval_param_expr("$a * 2 + 1", {"a": a})
        assert isinstance(result, torch.Tensor)
        expected = torch.tensor([[5.0], [9.0]])
        assert torch.allclose(result, expected)

    def test_tensor_division(self):
        a = torch.tensor([[6.0], [9.0]])
        result = _eval_param_expr("$a / 3", {"a": a})
        expected = torch.tensor([[2.0], [3.0]])
        assert torch.allclose(result, expected)

    def test_tensor_power(self):
        a = torch.tensor([[2.0], [3.0]])
        result = _eval_param_expr("$a^2", {"a": a})
        expected = torch.tensor([[4.0], [9.0]])
        assert torch.allclose(result, expected)


# ---------------------------------------------------------------------------
# Curves and workplanes substitution
# ---------------------------------------------------------------------------


class TestCurvesWorkplanesSubstitution:
    """Verify substitute_params works on curve/workplane dicts."""

    def test_curves_substitution(self):
        """Control points with $param references get substituted."""
        curve_def = {
            "control_points": [["$x0", 0], [-1, "$h"], [1, "$h"], ["$x1", 0]],
            "workplane": "side_wp",
            "color": "blue",
        }
        params = {"x0": -2.0, "x1": 2.0, "h": 1.2}
        result = substitute_params(curve_def, params)
        assert result["control_points"] == [[-2.0, 0], [-1, 1.2], [1, 1.2], [2.0, 0]]

    def test_workplane_substitution(self):
        """Workplane offset with $param gets substituted."""
        wp_def = {"base": "xz", "offset": "$wp_offset"}
        params = {"wp_offset": 0.5}
        result = substitute_params(wp_def, params)
        assert result["offset"] == 0.5

    def test_curves_expression_substitution(self):
        """Control points with expressions get evaluated."""
        curve_def = {
            "control_points": [["$x - 1", 0], [-1, "$h"], [1, "$h"], ["$x + 1", 0]],
            "workplane": "side_wp",
        }
        params = {"x": 0.0, "h": 1.0}
        result = substitute_params(curve_def, params)
        assert result["control_points"][0][0] == pytest.approx(-1.0)
        assert result["control_points"][3][0] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# Integration: CADProgram with expression params
# ---------------------------------------------------------------------------


class TestCADProgramExpressionIntegration:
    """End-to-end tests through CADProgram with expression params."""

    @pytest.fixture
    def expr_yaml(self, tmp_path):
        """Create a YAML file that uses expression params."""
        config = {
            "name": "expr_test",
            "bounds": {
                "x": [-5.0, 5.0],
                "y": [-5.0, 5.0],
                "z": [-5.0, 5.0],
                "resolution": 32,
                "batch_size": 1,
            },
            "params": {
                "w": 2.0,
                "h": 1.0,
                "d": 1.0,
            },
            "shapes": {
                "my_box": {
                    "type": "box",
                    "size": ["$w", "$h", "$d"],
                    "center": ["$w / 2", 0, 0],
                }
            },
            "output": "my_box",
        }
        path = tmp_path / "expr_test.yaml"
        with open(path, "w") as f:
            yaml.dump(config, f)
        return path

    def test_expression_params_load(self, expr_yaml):
        """CADProgram with expression params loads and evaluates."""
        from torchcad import CADProgram

        prog = CADProgram.load_from_yaml(str(expr_yaml))
        # Evaluate at a point — should not crash
        pts = torch.tensor([[1.0, 0.0, 0.0]])
        result = prog(pts)
        assert result.shape == (1, 1)  # [B=1, N=1]

    def test_expression_params_batched(self, expr_yaml):
        """Batched with_params works with expression params."""
        from torchcad import CADProgram

        prog = CADProgram.load_from_yaml(str(expr_yaml))
        # Override w with batched tensor [3, 1]
        w_batch = torch.tensor([[1.0], [2.0], [3.0]])
        prog_b = prog.with_params(w=w_batch)

        pts = torch.tensor([[0.0, 0.0, 0.0]])  # origin
        result = prog_b(pts)
        # Should produce [3, 1] output (3 batch members, 1 point)
        assert result.shape == (3, 1)


class TestPowGradientSafety:
    """`base ** exp` must keep a finite gradient at base == 0 (`_safe_pow`).

    Regression for the wing-root NaN: span functions evaluate `eta ** $texp`
    with a differentiable exponent, and `eta == 0` at the root. torch.pow's
    backward w.r.t. the exponent is `base**exp * log(base)` = NaN at base=0,
    which poisoned the whole SDF gradient -> singular PAL projector Gram matrix.
    """

    def test_pow_grad_finite_at_eta_zero(self):
        texp = torch.tensor([[2.0]], requires_grad=True)  # [B, K] diff exponent
        provider = parse_span_expression("1 - 0.7 * eta**$texp", {"texp": texp})
        eta = torch.tensor([[0.0, 0.5, 1.0]])  # includes the root eta == 0
        out = provider(eta)
        out.sum().backward()
        assert torch.isfinite(out).all()
        assert texp.grad is not None and torch.isfinite(texp.grad).all()

    def test_pow_forward_exact_with_zero_base(self):
        """Guard must not change the forward value: 0**2=0, 0.5**2=0.25, 2**2=4."""
        p = torch.tensor([[2.0]])
        provider = parse_span_expression("eta**$p", {"p": p})
        out = provider(torch.tensor([[0.0, 0.5, 2.0]]))
        assert torch.allclose(out, torch.tensor([[0.0, 0.25, 4.0]]))

    def test_pow_grad_wrt_base_finite_at_zero(self):
        """Fractional exponent: d/dbase base**exp = exp*base**(exp-1) -> inf at 0."""
        eta = torch.tensor([[0.0, 0.25, 1.0]], requires_grad=True)
        provider = parse_span_expression("eta**0.5", {})
        provider(eta).sum().backward()
        assert eta.grad is not None and torch.isfinite(eta.grad).all()
