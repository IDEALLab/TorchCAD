"""
Comprehensive tests for formula primitives (formula3d and formula2d).

Tests cover:
1. Success cases - Core functionality
2. Success cases - 2D formulas
3. Error cases - Validation
4. Batching support
5. Integration tests
6. Special cases
"""

import sys
from pathlib import Path

import pytest
import torch

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from torchcad import CADProgram
from torchcad.stdlib import formula2d, formula3d, sphere, union

# =============================================================================
# Success Cases - Core Functionality
# =============================================================================


def test_formula3d_simple():
    """Test simple expression with single variable."""
    print("Testing simple expression...")
    s = formula3d(expression="x - $radius", radius=torch.tensor([[1.0]]))

    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
        ]
    )

    sdf = s(points)

    assert torch.isclose(sdf[0, 0], torch.tensor(-1.0), atol=1e-5), (
        f"Expected -1.0, got {sdf[0, 0]}"
    )
    assert torch.isclose(sdf[0, 1], torch.tensor(0.0), atol=1e-5), (
        f"Expected 0.0, got {sdf[0, 1]}"
    )
    assert torch.isclose(sdf[0, 2], torch.tensor(1.0), atol=1e-5), (
        f"Expected 1.0, got {sdf[0, 2]}"
    )
    print("Simple expression works")


def test_formula3d_sphere():
    """Test formula3d creates correct sphere SDF."""
    print("Testing sphere formula...")
    s = formula3d(expression="sqrt(x*x + y*y + z*z) - $r", r=torch.tensor([[1.0]]))

    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],  # Inside
            [1.0, 0.0, 0.0],  # Surface
            [2.0, 0.0, 0.0],  # Outside
        ]
    )

    sdf = s(points)

    assert torch.isclose(sdf[0, 0], torch.tensor(-1.0), atol=1e-5), (
        f"Center should be -1.0, got {sdf[0, 0]}"
    )
    assert torch.isclose(sdf[0, 1], torch.tensor(0.0), atol=1e-5), (
        f"Surface should be 0.0, got {sdf[0, 1]}"
    )
    assert torch.isclose(sdf[0, 2], torch.tensor(1.0), atol=1e-5), (
        f"Outside should be 1.0, got {sdf[0, 2]}"
    )
    print("Sphere formula works")


def test_all_operators():
    """Test all supported operators."""
    print("Testing all operators...")

    # Addition
    s1 = formula3d(expression="x + $offset", offset=torch.tensor([[1.0]]))
    assert torch.isclose(
        s1(torch.tensor([[0.0, 0, 0]]))[0, 0], torch.tensor(1.0), atol=1e-5
    )

    # Subtraction
    s2 = formula3d(expression="x - $offset", offset=torch.tensor([[1.0]]))
    assert torch.isclose(
        s2(torch.tensor([[2.0, 0, 0]]))[0, 0], torch.tensor(1.0), atol=1e-5
    )

    # Multiplication
    s3 = formula3d(expression="x * $scale", scale=torch.tensor([[2.0]]))
    assert torch.isclose(
        s3(torch.tensor([[3.0, 0, 0]]))[0, 0], torch.tensor(6.0), atol=1e-5
    )

    # Division
    s4 = formula3d(expression="x / $scale", scale=torch.tensor([[2.0]]))
    assert torch.isclose(
        s4(torch.tensor([[4.0, 0, 0]]))[0, 0], torch.tensor(2.0), atol=1e-5
    )

    # Unary minus
    s5 = formula3d(expression="-x + $offset", offset=torch.tensor([[1.0]]))
    assert torch.isclose(
        s5(torch.tensor([[2.0, 0, 0]]))[0, 0], torch.tensor(-1.0), atol=1e-5
    )

    # sqrt
    s6 = formula3d(expression="sqrt(x*x) - $r", r=torch.tensor([[1.0]]))
    assert torch.isclose(
        s6(torch.tensor([[2.0, 0, 0]]))[0, 0], torch.tensor(1.0), atol=1e-5
    )

    print("All operators work")


def test_operator_precedence():
    """Test operator precedence."""
    print("Testing operator precedence...")

    # x + y * z should be x + (y * z)
    s1 = formula3d(expression="x + y * $factor", factor=torch.tensor([[2.0]]))
    result1 = s1(torch.tensor([[1.0, 3.0, 0.0]]))
    expected1 = 1.0 + 3.0 * 2.0  # = 7.0
    assert torch.isclose(result1[0, 0], torch.tensor(expected1), atol=1e-5)

    # (x + y) * z should evaluate correctly with parens
    s2 = formula3d(expression="(x + y) * $factor", factor=torch.tensor([[2.0]]))
    result2 = s2(torch.tensor([[1.0, 3.0, 0.0]]))
    expected2 = (1.0 + 3.0) * 2.0  # = 8.0
    assert torch.isclose(result2[0, 0], torch.tensor(expected2), atol=1e-5)

    print("Operator precedence works")


def test_numeric_constants():
    """Test numeric constants in expressions."""
    print("Testing numeric constants...")

    s = formula3d(expression="x - 2.0")
    result = s(torch.tensor([[3.0, 0, 0]]))
    assert torch.isclose(result[0, 0], torch.tensor(1.0), atol=1e-5)

    s2 = formula3d(expression="x * 3 + 1")
    result2 = s2(torch.tensor([[2.0, 0, 0]]))
    assert torch.isclose(result2[0, 0], torch.tensor(7.0), atol=1e-5)

    print("Numeric constants work")


def test_multiple_parameters():
    """Test expressions with multiple parameters."""
    print("Testing multiple parameters...")

    s = formula3d(
        expression="sqrt(x*x + y*y) - $r + $offset",
        r=torch.tensor([[1.0]]),
        offset=torch.tensor([[0.5]]),
    )
    result = s(torch.tensor([[1.0, 0.0, 0.0]]))
    expected = 0.0 + 0.5  # Distance to circle is 0, plus offset
    assert torch.isclose(result[0, 0], torch.tensor(expected), atol=1e-5)

    print("Multiple parameters work")


def test_complex_torus():
    """Test complex torus formula."""
    print("Testing torus formula...")

    major = 2.0
    minor = 0.5
    s = formula3d(
        expression="sqrt((sqrt(x*x + y*y) - $major) * (sqrt(x*x + y*y) - $major) + z*z) - $minor",
        major=torch.tensor([[major]]),
        minor=torch.tensor([[minor]]),
    )

    # Point on torus surface (major radius in XY, no Z)
    test_point = torch.tensor([[major, 0.0, minor]])
    result = s(test_point)
    # Should be close to 0 (on surface)
    assert torch.abs(result[0, 0]) < 0.1, (
        f"Torus surface point should be near 0, got {result[0, 0]}"
    )

    print("Complex torus formula works")


# =============================================================================
# Success Cases - 2D Formulas
# =============================================================================


def test_formula2d_circle_xy():
    """Test formula2d in XY plane."""
    print("Testing 2D circle in XY plane...")

    c = formula2d(
        expression="sqrt(x*x + y*y) - $r", plane="xy", r=torch.tensor([[1.0]])
    )

    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],  # Inside
            [1.0, 0.0, 0.0],  # Surface
            [2.0, 0.0, 0.0],  # Outside
            [0.0, 0.0, 5.0],  # Inside but at different z (should be same as first)
        ]
    )

    sdf = c(points)

    assert torch.isclose(sdf[0, 0], torch.tensor(-1.0), atol=1e-5)
    assert torch.isclose(sdf[0, 1], torch.tensor(0.0), atol=1e-5)
    assert torch.isclose(sdf[0, 2], torch.tensor(1.0), atol=1e-5)
    # Z coordinate should be ignored for 2D shape
    assert torch.isclose(sdf[0, 3], sdf[0, 0], atol=1e-5), (
        "Z coordinate should be ignored"
    )

    print("2D circle in XY works")


def test_formula2d_different_planes():
    """Test formula2d in different planes."""
    print("Testing 2D formulas in different planes...")

    # XZ plane
    c_xz = formula2d(
        expression="sqrt(x*x + z*z) - $r", plane="xz", r=torch.tensor([[1.0]])
    )
    assert c_xz.plane == "xz"

    # YZ plane
    c_yz = formula2d(
        expression="sqrt(y*y + z*z) - $r", plane="yz", r=torch.tensor([[1.0]])
    )
    assert c_yz.plane == "yz"

    print("Different planes work")


# =============================================================================
# Error Cases - Validation
# =============================================================================


def test_error_syntax():
    """Test syntax error handling."""
    print("Testing syntax errors...")

    try:
        formula3d(expression="x +", radius=torch.tensor([[1.0]]))
        assert False, "Should have raised ValueError for syntax error"
    except ValueError as e:
        assert "Syntax error" in str(e)
        print(f"  Caught syntax error: {e}")


def test_error_unknown_parameter():
    """Test unknown parameter error."""
    print("Testing unknown parameter...")

    try:
        formula3d(expression="x - $radiuss", radius=torch.tensor([[1.0]]))
        assert False, "Should have raised ValueError for unknown parameter"
    except ValueError as e:
        assert "Unknown parameter" in str(e)
        assert "radiuss" in str(e)
        print(f"  Caught unknown parameter: {e}")


def test_error_unknown_function():
    """Test unknown function error."""
    print("Testing unknown function...")

    try:
        formula3d(
            expression="log(x)", radius=torch.tensor([[1.0]])
        )  # log is not supported
        assert False, "Should have raised ValueError for unknown function"
    except ValueError as e:
        assert "Unsupported function" in str(e) or "log" in str(e)
        print(f"  Caught unknown function: {e}")


def test_error_unknown_variable():
    """Test unknown variable error."""
    print("Testing unknown variable...")

    try:
        formula3d(expression="x + w", radius=torch.tensor([[1.0]]))
        assert False, "Should have raised ValueError for unknown variable"
    except ValueError as e:
        assert "Unknown variable" in str(e) or "w" in str(e)
        print(f"  Caught unknown variable: {e}")


def test_error_out_of_plane_variable():
    """Test out-of-plane variable error for 2D."""
    print("Testing out-of-plane variable...")

    try:
        formula2d(
            expression="sqrt(x*x + z*z) - $r", plane="xy", r=torch.tensor([[1.0]])
        )
        assert False, "Should have raised ValueError for out-of-plane variable"
    except ValueError as e:
        assert "not allowed" in str(e) or "z" in str(e)
        print(f"  Caught out-of-plane variable: {e}")


def test_error_invalid_plane():
    """Test invalid plane error."""
    print("Testing invalid plane...")

    try:
        formula2d(expression="x - $r", plane="ab", r=torch.tensor([[1.0]]))
        assert False, "Should have raised ValueError for invalid plane"
    except ValueError as e:
        assert "plane" in str(e).lower()
        print(f"  Caught invalid plane: {e}")


def test_error_empty_expression():
    """Test empty expression error."""
    print("Testing empty expression...")

    try:
        formula3d(expression="", radius=torch.tensor([[1.0]]))
        assert False, "Should have raised ValueError for empty expression"
    except ValueError as e:
        assert "empty" in str(e).lower()
        print(f"  Caught empty expression: {e}")


# =============================================================================
# Batching Support
# =============================================================================


def test_batched_parameter():
    """Test batched parameter support."""
    print("Testing batched parameters...")

    radii = torch.linspace(0.5, 2.0, 5).unsqueeze(1)  # [5, 1]
    s = formula3d(expression="sqrt(x*x + y*y + z*z) - $r", r=radii)

    assert s.batch_size == 5, f"Expected batch_size=5, got {s.batch_size}"

    points = torch.tensor([[1.0, 0.0, 0.0]])
    sdf = s(points)

    assert sdf.shape == (5, 1), f"Expected shape [5, 1], got {sdf.shape}"

    # Each row should correspond to different radius
    # For point at distance 1.0 from origin:
    # r=0.5: dist = 1.0 - 0.5 = 0.5
    # r=2.0: dist = 1.0 - 2.0 = -1.0
    assert sdf[0, 0] > 0, "First batch (smallest radius) should be positive"
    assert sdf[4, 0] < 0, "Last batch (largest radius) should be negative"

    print("Batched parameters work")


def test_compare_with_sphere_primitive():
    """Test formula matches sphere primitive."""
    print("Testing formula vs sphere primitive...")

    s_formula = formula3d(
        expression="sqrt(x*x + y*y + z*z) - $r", r=torch.tensor([[1.5]])
    )
    s_sphere = sphere(
        radius=torch.tensor([[1.5]]), center=torch.tensor([[0.0, 0.0, 0.0]])
    )

    points = torch.rand(20, 3) * 4 - 2  # Random points in [-2, 2]^3

    sdf_formula = s_formula(points)
    sdf_sphere = s_sphere(points)

    assert torch.allclose(sdf_formula, sdf_sphere, atol=1e-5), (
        "Formula should match sphere primitive"
    )
    print("Formula matches sphere primitive")


# =============================================================================
# Integration Tests
# =============================================================================


def test_yaml_loading():
    """Test loading formula from YAML."""
    print("Testing YAML loading...")

    prog = CADProgram.load_from_yaml("examples/core/yaml/formula_sphere.yaml")
    assert prog is not None

    points = torch.rand(10, 3) * 2 - 1
    sdf = prog(points)
    assert sdf.shape[1] == 10

    print("YAML loading works")


@pytest.mark.slow
def test_mesh_extraction():
    """Test mesh extraction from formula shape."""
    print("Testing mesh extraction...")

    prog = CADProgram.load_from_yaml("examples/core/yaml/formula_sphere.yaml")
    mesh = prog.mesh(mesher="skimage")

    assert mesh.vertices is not None
    assert mesh.faces is not None
    assert len(mesh.vertices) > 0
    assert len(mesh.faces) > 0

    print(
        f"Mesh extraction works (vertices: {len(mesh.vertices)}, faces: {len(mesh.faces)})"
    )


def test_boolean_with_formula():
    """Test boolean operations with formula shapes."""
    print("Testing boolean operations...")

    s1 = formula3d(expression="sqrt(x*x + y*y + z*z) - $r", r=torch.tensor([[1.0]]))
    s2 = sphere(radius=torch.tensor([[0.8]]), center=torch.tensor([[0.5, 0.0, 0.0]]))

    u = union(s1, s2)

    points = torch.tensor([[0.0, 0.0, 0.0]])
    sdf = u(points)

    assert sdf.shape == (1, 1)
    assert sdf[0, 0] < 0, "Union should be inside at origin"

    print("Boolean operations work")


# =============================================================================
# Special Cases
# =============================================================================


def test_division_by_zero():
    """Test division by zero handling."""
    print("Testing division by zero...")

    s = formula3d(expression="$val / x", val=torch.tensor([[1.0]]))
    points = torch.tensor([[0.0, 0, 0], [1.0, 0, 0]])
    sdf = s(points)

    # PyTorch should return inf/nan
    assert torch.isinf(sdf[0, 0]) or torch.isnan(sdf[0, 0])
    assert torch.isfinite(sdf[0, 1])

    print("Division by zero returns inf/nan (expected)")


def test_negative_sqrt():
    """Test sqrt of negative number."""
    print("Testing negative sqrt...")

    s = formula3d(expression="sqrt(x)")
    points = torch.tensor([[-1.0, 0, 0]])
    sdf = s(points)

    # PyTorch should return nan
    assert torch.isnan(sdf[0, 0])

    print("Negative sqrt returns nan (expected)")


def test_no_parameters():
    """Test expression with no parameters."""
    print("Testing expression with no parameters...")

    s = formula3d(expression="x + y + z")
    assert s.batch_size == 1

    points = torch.tensor([[1.0, 2.0, 3.0]])
    sdf = s(points)

    assert torch.isclose(sdf[0, 0], torch.tensor(6.0), atol=1e-5)

    print("Expression with no parameters works")


def test_parameter_with_zero_value():
    """Test parameter with value zero."""
    print("Testing parameter with zero value...")

    s = formula3d(expression="x - $offset", offset=torch.tensor([[0.0]]))
    points = torch.tensor([[5.0, 0, 0]])
    sdf = s(points)

    assert torch.isclose(sdf[0, 0], torch.tensor(5.0), atol=1e-5)

    print("Parameter with zero value works")


# =============================================================================
# Extended Operations Tests (Phase 3.5)
# =============================================================================


def test_power_operator():
    """Test power operator (^)."""
    print("Testing power operator...")

    # x^2
    s1 = formula3d(expression="x^2 - $val", val=torch.tensor([[4.0]]))
    result1 = s1(torch.tensor([[2.0, 0, 0]]))
    assert torch.isclose(result1[0, 0], torch.tensor(0.0), atol=1e-5), (
        f"x^2: expected 0, got {result1[0, 0]}"
    )

    # x^0.5 (equivalent to sqrt)
    s2 = formula3d(expression="x^0.5 - $val", val=torch.tensor([[2.0]]))
    result2 = s2(torch.tensor([[4.0, 0, 0]]))
    assert torch.isclose(result2[0, 0], torch.tensor(0.0), atol=1e-5), (
        f"x^0.5: expected 0, got {result2[0, 0]}"
    )

    # x^3
    s3 = formula3d(expression="x^3")
    result3 = s3(torch.tensor([[2.0, 0, 0]]))
    assert torch.isclose(result3[0, 0], torch.tensor(8.0), atol=1e-5), (
        f"x^3: expected 8, got {result3[0, 0]}"
    )

    print("Power operator works")


def test_trigonometry():
    """Test trigonometric functions (uses degrees)."""
    print("Testing trigonometry...")

    # sin(90) = 1
    s1 = formula3d(expression="sin(x)")
    result1 = s1(torch.tensor([[90.0, 0, 0]]))
    assert torch.isclose(result1[0, 0], torch.tensor(1.0), atol=1e-5), (
        f"sin(90): expected 1, got {result1[0, 0]}"
    )

    # cos(0) = 1
    s2 = formula3d(expression="cos(x)")
    result2 = s2(torch.tensor([[0.0, 0, 0]]))
    assert torch.isclose(result2[0, 0], torch.tensor(1.0), atol=1e-5), (
        f"cos(0): expected 1, got {result2[0, 0]}"
    )

    # tan(45) = 1
    s3 = formula3d(expression="tan(x)")
    result3 = s3(torch.tensor([[45.0, 0, 0]]))
    assert torch.isclose(result3[0, 0], torch.tensor(1.0), atol=1e-4), (
        f"tan(45): expected 1, got {result3[0, 0]}"
    )

    # atan2(1, 1) = 45
    s4 = formula3d(expression="atan2(y, x)")
    result4 = s4(torch.tensor([[1.0, 1.0, 0]]))
    assert torch.isclose(result4[0, 0], torch.tensor(45.0), atol=1e-5), (
        f"atan2(1, 1): expected 45, got {result4[0, 0]}"
    )

    print("Trigonometry works (degrees)")


def test_tanh():
    """tanh takes a plain value (no degree conversion), unlike sin/cos/tan."""
    import math

    # tanh(0) = 0, tanh(1) = 0.7615941...
    s = formula3d(expression="tanh(x)")
    result0 = s(torch.tensor([[0.0, 0, 0]]))
    assert torch.isclose(result0[0, 0], torch.tensor(0.0), atol=1e-6), (
        f"tanh(0): expected 0, got {result0[0, 0]}"
    )
    result1 = s(torch.tensor([[1.0, 0, 0]]))
    assert torch.isclose(result1[0, 0], torch.tensor(math.tanh(1.0)), atol=1e-5), (
        f"tanh(1): expected {math.tanh(1.0)}, got {result1[0, 0]}"
    )

    print("tanh works (plain value)")


def test_sigmoid():
    """sigmoid takes a plain value (no degree conversion)."""
    # sigmoid(0) = 0.5, sigmoid(large) -> 1
    s = formula3d(expression="sigmoid(x)")
    result0 = s(torch.tensor([[0.0, 0, 0]]))
    assert torch.isclose(result0[0, 0], torch.tensor(0.5), atol=1e-6), (
        f"sigmoid(0): expected 0.5, got {result0[0, 0]}"
    )
    result_hi = s(torch.tensor([[10.0, 0, 0]]))
    assert result_hi[0, 0] > 0.9999, f"sigmoid(10): expected ~1, got {result_hi[0, 0]}"

    print("sigmoid works (plain value)")


def test_interpolation_helpers():
    """clamp, lerp, and smoothstep are vectorized and differentiable."""
    points = torch.tensor(
        [[-1.0, 0.0, 0.0], [0.25, 0.0, 0.0], [2.0, 0.0, 0.0]],
        requires_grad=True,
    )

    clamped = formula3d(expression="clamp(x, 0, 1)")(points)
    assert torch.allclose(clamped[0], torch.tensor([0.0, 0.25, 1.0]))

    blended = formula3d(expression="lerp(2, 6, clamp(x, 0, 1))")(points)
    assert torch.allclose(blended[0], torch.tensor([2.0, 3.0, 6.0]))

    eased = formula3d(expression="smoothstep(0, 1, x)")(points)
    assert torch.allclose(eased[0], torch.tensor([0.0, 0.15625, 1.0]))
    eased.sum().backward()
    assert torch.isfinite(points.grad).all()


def test_min_max():
    """Test min/max functions."""
    print("Testing min/max...")

    # min(a, b)
    s1 = formula3d(expression="min(x, y)")
    result1 = s1(torch.tensor([[2.0, 3.0, 0]]))
    assert torch.isclose(result1[0, 0], torch.tensor(2.0), atol=1e-5), (
        f"min: expected 2, got {result1[0, 0]}"
    )

    # max(a, b)
    s2 = formula3d(expression="max(x, y)")
    result2 = s2(torch.tensor([[2.0, 3.0, 0]]))
    assert torch.isclose(result2[0, 0], torch.tensor(3.0), atol=1e-5), (
        f"max: expected 3, got {result2[0, 0]}"
    )

    # min with 3 arguments
    s3 = formula3d(expression="min(x, y, z)")
    result3 = s3(torch.tensor([[5.0, 3.0, 4.0]]))
    assert torch.isclose(result3[0, 0], torch.tensor(3.0), atol=1e-5), (
        f"min(3 args): expected 3, got {result3[0, 0]}"
    )

    print("Min/max work")


def test_soft_operations():
    """Test smooth min/max/abs functions."""
    print("Testing soft operations...")

    # softmin(a, b, k) - should be close to min for large k
    s1 = formula3d(expression="softmin(x, y, 100.0)")
    result1 = s1(torch.tensor([[2.0, 5.0, 0]]))
    assert torch.abs(result1[0, 0] - 2.0) < 0.1, (
        f"softmin: expected ~2, got {result1[0, 0]}"
    )

    # softmax(a, b, k) - should be close to max for large k
    s2 = formula3d(expression="softmax(x, y, 100.0)")
    result2 = s2(torch.tensor([[2.0, 5.0, 0]]))
    assert torch.abs(result2[0, 0] - 5.0) < 0.1, (
        f"softmax: expected ~5, got {result2[0, 0]}"
    )

    # softabs(x, k) - should be close to abs for large k
    s3 = formula3d(expression="softabs(x, 100.0)")
    result3 = s3(torch.tensor([[-2.0, 0, 0]]))
    assert torch.abs(result3[0, 0] - 2.0) < 0.1, (
        f"softabs: expected ~2, got {result3[0, 0]}"
    )

    # Test differentiability at x=0 (main advantage over abs)
    x = torch.tensor([[0.0, 0, 0]], requires_grad=True)
    s4 = formula3d(expression="softabs(x, 10.0)")
    result4 = s4(x)
    result4.sum().backward()
    assert not torch.isnan(x.grad[0, 0]), "softabs gradient at 0 should not be nan"

    print("Soft operations work")


def test_abs_function():
    """Test absolute value function."""
    print("Testing abs...")

    # abs(negative)
    s1 = formula3d(expression="abs(x) - $val", val=torch.tensor([[2.0]]))
    result1 = s1(torch.tensor([[-2.0, 0, 0]]))
    assert torch.isclose(result1[0, 0], torch.tensor(0.0), atol=1e-5), (
        f"abs: expected 0, got {result1[0, 0]}"
    )

    # abs(positive)
    result2 = s1(torch.tensor([[2.0, 0, 0]]))
    assert torch.isclose(result2[0, 0], torch.tensor(0.0), atol=1e-5), (
        f"abs: expected 0, got {result2[0, 0]}"
    )

    print("Abs works")


def test_combined_operations():
    """Test combining multiple new operations."""
    print("Testing combined operations...")

    # Complex expression with power, trig, and min
    expr = "sqrt(x^2 + y^2) * cos(atan2(y, x)) + min(z, 0.5)"
    s = formula3d(expression=expr)

    points = torch.tensor([[1.0, 1.0, 0.3]])
    result = s(points)

    # Just verify it evaluates without error
    assert torch.isfinite(result[0, 0]), (
        "Combined operations should produce finite result"
    )

    print("Combined operations work")


# =============================================================================
# Main Test Runner
# =============================================================================


def run_all_tests():
    """Run all tests and report results."""
    print("=" * 70)
    print("FORMULA PRIMITIVES TEST SUITE")
    print("=" * 70)

    tests = [
        # Success cases - Core functionality
        ("Simple Expression", test_formula3d_simple),
        ("Sphere Formula", test_formula3d_sphere),
        ("All Operators", test_all_operators),
        ("Operator Precedence", test_operator_precedence),
        ("Numeric Constants", test_numeric_constants),
        ("Multiple Parameters", test_multiple_parameters),
        ("Complex Torus", test_complex_torus),
        # Success cases - 2D
        ("2D Circle XY", test_formula2d_circle_xy),
        ("2D Different Planes", test_formula2d_different_planes),
        # Error cases
        ("Error: Syntax", test_error_syntax),
        ("Error: Unknown Parameter", test_error_unknown_parameter),
        ("Error: Unknown Function", test_error_unknown_function),
        ("Error: Unknown Variable", test_error_unknown_variable),
        ("Error: Out-of-Plane Variable", test_error_out_of_plane_variable),
        ("Error: Invalid Plane", test_error_invalid_plane),
        ("Error: Empty Expression", test_error_empty_expression),
        # Batching
        ("Batched Parameters", test_batched_parameter),
        ("Compare with Sphere", test_compare_with_sphere_primitive),
        # Integration
        ("YAML Loading", test_yaml_loading),
        ("Mesh Extraction", test_mesh_extraction),
        ("Boolean Operations", test_boolean_with_formula),
        # Special cases
        ("Division by Zero", test_division_by_zero),
        ("Negative Sqrt", test_negative_sqrt),
        ("No Parameters", test_no_parameters),
        ("Zero Parameter Value", test_parameter_with_zero_value),
        # Extended operations (Phase 3.5)
        ("Power Operator", test_power_operator),
        ("Trigonometry", test_trigonometry),
        ("Min/Max", test_min_max),
        ("Soft Operations", test_soft_operations),
        ("Abs Function", test_abs_function),
        ("Combined Operations", test_combined_operations),
    ]

    passed = 0
    failed = 0

    for name, test_fn in tests:
        print(f"\n[{name}]")
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"  FAILED: {e}")
            import traceback

            traceback.print_exc()
            failed += 1

    print("\n" + "=" * 70)
    print(f"RESULTS: {passed} passed, {failed} failed out of {len(tests)} tests")
    print("=" * 70)

    return failed == 0


if __name__ == "__main__":
    success = run_all_tests()
    sys.exit(0 if success else 1)
