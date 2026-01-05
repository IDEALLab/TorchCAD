"""Tests for structural_properties — cross-section properties from SDF shapes."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import math

from torchcad import CADProgram
from torchcad.measure.structural import SectionProperties, structural_properties

# Common test parameters
BASE_RES = 8
LEVELS = 6  # effective 256x256


def _make_shape(
    shapes_yaml: dict,
    output: str = "result",
    bounds_range: float = 2.0,
    batch_size: int = 1,
):
    """Build a Shape object for testing."""
    config = {
        "bounds": {
            "x": [-bounds_range, bounds_range],
            "y": [-bounds_range, bounds_range],
            "z": [-bounds_range, bounds_range],
            "resolution": 16,
            "batch_size": batch_size,
        },
        "shapes": shapes_yaml,
        "output": output,
    }
    prog = CADProgram(config, {})
    prog._build_shapes()
    return prog._shape


def _bounds(r: float = 2.0):
    return (-r, -r, -r), (r, r, r)


# ============================================================================
# Rectangle (box cross-section)
# ============================================================================


def test_rectangle_area():
    """Box [2, 4, 1] sliced along y → A = 2 * 1 = 2.0."""
    shape = _make_shape(
        {"result": {"type": "box", "size": [2, 4, 1], "center": [0, 0, 0]}}
    )
    props = structural_properties(
        shape, "y", [0.0], *_bounds(), base_res=BASE_RES, levels=LEVELS
    )
    assert abs(props.A[0, 0].item() - 2.0) < 0.05


def test_rectangle_centroid():
    """Centered box → centroid at (0, 0)."""
    shape = _make_shape(
        {"result": {"type": "box", "size": [2, 4, 1], "center": [0, 0, 0]}}
    )
    props = structural_properties(
        shape, "y", [0.0], *_bounds(), base_res=BASE_RES, levels=LEVELS
    )
    assert abs(props.u_cg[0, 0].item()) < 0.05
    assert abs(props.v_cg[0, 0].item()) < 0.05


def test_rectangle_moments():
    """Box w=2, h=1: I_uu = wh³/12 = 2/12, I_vv = hw³/12 = 8/12."""
    shape = _make_shape(
        {"result": {"type": "box", "size": [2, 4, 1], "center": [0, 0, 0]}}
    )
    props = structural_properties(
        shape, "y", [0.0], *_bounds(), base_res=BASE_RES, levels=LEVELS
    )
    # axis='y' → u=x (width=2), v=z (height=1)
    I_uu_exact = 2.0 * 1.0**3 / 12  # 0.1667
    I_vv_exact = 1.0 * 2.0**3 / 12  # 0.6667
    assert abs(props.I_uu[0, 0].item() - I_uu_exact) < 0.02, (
        f"I_uu: expected {I_uu_exact:.4f}, got {props.I_uu[0, 0].item():.4f}"
    )
    assert abs(props.I_vv[0, 0].item() - I_vv_exact) < 0.02, (
        f"I_vv: expected {I_vv_exact:.4f}, got {props.I_vv[0, 0].item():.4f}"
    )


def test_rectangle_product_of_inertia():
    """Symmetric rectangle → I_uv = 0."""
    shape = _make_shape(
        {"result": {"type": "box", "size": [2, 4, 1], "center": [0, 0, 0]}}
    )
    props = structural_properties(
        shape, "y", [0.0], *_bounds(), base_res=BASE_RES, levels=LEVELS
    )
    assert abs(props.I_uv[0, 0].item()) < 0.01


def test_rectangle_q_max():
    """Box w=2, h=1: Q_u_max = w*h²/8 = 2*1/8 = 0.25."""
    shape = _make_shape(
        {"result": {"type": "box", "size": [2, 4, 1], "center": [0, 0, 0]}}
    )
    props = structural_properties(
        shape, "y", [0.0], *_bounds(), base_res=BASE_RES, levels=LEVELS
    )
    Q_exact = 2.0 * 1.0**2 / 8  # 0.25
    assert abs(props.Q_u_max[0, 0].item() - Q_exact) < 0.03, (
        f"Q_u_max: expected {Q_exact:.4f}, got {props.Q_u_max[0, 0].item():.4f}"
    )


# ============================================================================
# Circle (sphere cross-section)
# ============================================================================


def test_circle_area():
    """Sphere r=1 at y=0 → A = π."""
    shape = _make_shape(
        {"result": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}}
    )
    props = structural_properties(
        shape, "y", [0.0], *_bounds(), base_res=BASE_RES, levels=LEVELS
    )
    assert abs(props.A[0, 0].item() - math.pi) < 0.05


def test_circle_moments():
    """Circle r=1: I_uu = I_vv = πr⁴/4."""
    shape = _make_shape(
        {"result": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}}
    )
    props = structural_properties(
        shape, "y", [0.0], *_bounds(), base_res=BASE_RES, levels=LEVELS
    )
    I_exact = math.pi / 4  # 0.7854
    assert abs(props.I_uu[0, 0].item() - I_exact) < 0.03, (
        f"I_uu: expected {I_exact:.4f}, got {props.I_uu[0, 0].item():.4f}"
    )
    assert abs(props.I_vv[0, 0].item() - I_exact) < 0.03, (
        f"I_vv: expected {I_exact:.4f}, got {props.I_vv[0, 0].item():.4f}"
    )


def test_circle_symmetry():
    """Circle: I_uu should equal I_vv (circular symmetry)."""
    shape = _make_shape(
        {"result": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}}
    )
    props = structural_properties(
        shape, "y", [0.0], *_bounds(), base_res=BASE_RES, levels=LEVELS
    )
    diff = abs(props.I_uu[0, 0].item() - props.I_vv[0, 0].item())
    assert diff < 0.02, f"I_uu and I_vv should be equal, diff = {diff:.6f}"


def test_circle_q_max():
    """Circle r=1: Q_max = 2r³/3."""
    shape = _make_shape(
        {"result": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}}
    )
    props = structural_properties(
        shape, "y", [0.0], *_bounds(), base_res=BASE_RES, levels=LEVELS
    )
    Q_exact = 2.0 / 3.0  # 0.6667
    assert abs(props.Q_u_max[0, 0].item() - Q_exact) < 0.05, (
        f"Q_u_max: expected {Q_exact:.4f}, got {props.Q_u_max[0, 0].item():.4f}"
    )


def test_circle_product_of_inertia():
    """Circle: I_uv = 0 (symmetric)."""
    shape = _make_shape(
        {"result": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}}
    )
    props = structural_properties(
        shape, "y", [0.0], *_bounds(), base_res=BASE_RES, levels=LEVELS
    )
    assert abs(props.I_uv[0, 0].item()) < 0.01


# ============================================================================
# Ellipse (scaled sphere)
# ============================================================================


def test_ellipse_moments():
    """Sphere scaled [2, 1, 0.5]: semi-axes a=2 (u), b=0.5 (v).
    I_uu = πab³/4, I_vv = πba³/4."""
    shape = _make_shape(
        {
            "base": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "result": {"type": "scale", "shape": "base", "factor": [2, 1, 0.5]},
        },
        bounds_range=3.0,
    )
    props = structural_properties(
        shape, "y", [0.0], *_bounds(3.0), base_res=BASE_RES, levels=LEVELS
    )
    a, b = 2.0, 0.5
    I_uu_exact = math.pi * a * b**3 / 4  # about u, using v distances
    I_vv_exact = math.pi * b * a**3 / 4  # about v, using u distances
    assert abs(props.I_uu[0, 0].item() - I_uu_exact) < 0.02, (
        f"I_uu: expected {I_uu_exact:.4f}, got {props.I_uu[0, 0].item():.4f}"
    )
    assert abs(props.I_vv[0, 0].item() - I_vv_exact) < 0.1, (
        f"I_vv: expected {I_vv_exact:.4f}, got {props.I_vv[0, 0].item():.4f}"
    )


# ============================================================================
# Off-center box (centroid test)
# ============================================================================


def test_off_center_centroid():
    """Box centered at (0.5, 0.3) in the slice plane."""
    shape = _make_shape(
        {"result": {"type": "box", "size": [1, 4, 1], "center": [0.5, 0, 0.3]}}
    )
    props = structural_properties(
        shape, "y", [0.0], *_bounds(), base_res=BASE_RES, levels=LEVELS
    )
    # axis='y' → u=x, v=z. Center is at (u=0.5, v=0.3)
    assert abs(props.u_cg[0, 0].item() - 0.5) < 0.05, (
        f"u_cg: expected 0.5, got {props.u_cg[0, 0].item():.4f}"
    )
    assert abs(props.v_cg[0, 0].item() - 0.3) < 0.05, (
        f"v_cg: expected 0.3, got {props.v_cg[0, 0].item():.4f}"
    )


def test_off_center_moments_invariant():
    """I about centroid should not depend on position (translation invariant)."""
    # Centered box
    shape_c = _make_shape(
        {"result": {"type": "box", "size": [1, 4, 1], "center": [0, 0, 0]}}
    )
    props_c = structural_properties(
        shape_c, "y", [0.0], *_bounds(), base_res=BASE_RES, levels=LEVELS
    )
    # Off-center box
    shape_o = _make_shape(
        {"result": {"type": "box", "size": [1, 4, 1], "center": [0.5, 0, 0.3]}}
    )
    props_o = structural_properties(
        shape_o, "y", [0.0], *_bounds(), base_res=BASE_RES, levels=LEVELS
    )
    # Centroidal I should be the same
    assert abs(props_c.I_uu[0, 0].item() - props_o.I_uu[0, 0].item()) < 0.02
    assert abs(props_c.I_vv[0, 0].item() - props_o.I_vv[0, 0].item()) < 0.02


# ============================================================================
# Hollow box (difference)
# ============================================================================


def test_hollow_box_moments():
    """difference(box[2,4,1], box[1,4,0.5]): I_uu = (WH³ - wh³)/12."""
    shape = _make_shape(
        {
            "outer": {"type": "box", "size": [2, 4, 1], "center": [0, 0, 0]},
            "inner": {"type": "box", "size": [1, 4, 0.5], "center": [0, 0, 0]},
            "result": {"type": "difference", "shapes": ["outer", "inner"]},
        }
    )
    props = structural_properties(
        shape, "y", [0.0], *_bounds(), base_res=BASE_RES, levels=LEVELS
    )
    # axis='y' → u=x (W=2, w=1), v=z (H=1, h=0.5)
    A_exact = 2.0 * 1.0 - 1.0 * 0.5
    I_uu_exact = (2.0 * 1.0**3 - 1.0 * 0.5**3) / 12
    I_vv_exact = (1.0 * 2.0**3 - 0.5 * 1.0**3) / 12
    assert abs(props.A[0, 0].item() - A_exact) < 0.1
    assert abs(props.I_uu[0, 0].item() - I_uu_exact) < 0.02, (
        f"I_uu: expected {I_uu_exact:.4f}, got {props.I_uu[0, 0].item():.4f}"
    )
    assert abs(props.I_vv[0, 0].item() - I_vv_exact) < 0.05, (
        f"I_vv: expected {I_vv_exact:.4f}, got {props.I_vv[0, 0].item():.4f}"
    )


# ============================================================================
# Annulus (hollow circle)
# ============================================================================


def test_annulus_moments():
    """difference(sphere(R=1), sphere(r=0.5)): I = π(R⁴-r⁴)/4."""
    shape = _make_shape(
        {
            "outer": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "inner": {"type": "sphere", "radius": 0.5, "center": [0, 0, 0]},
            "result": {"type": "difference", "shapes": ["outer", "inner"]},
        }
    )
    props = structural_properties(
        shape, "y", [0.0], *_bounds(), base_res=BASE_RES, levels=LEVELS
    )
    A_exact = math.pi * (1.0**2 - 0.5**2)
    I_exact = math.pi * (1.0**4 - 0.5**4) / 4
    assert abs(props.A[0, 0].item() - A_exact) < 0.1
    assert abs(props.I_uu[0, 0].item() - I_exact) < 0.05, (
        f"I_uu: expected {I_exact:.4f}, got {props.I_uu[0, 0].item():.4f}"
    )


# ============================================================================
# Station outside shape
# ============================================================================


def test_station_outside():
    """Sphere r=1 at y=2 → everything zero."""
    shape = _make_shape(
        {"result": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}},
        bounds_range=3.0,
    )
    props = structural_properties(
        shape, "y", [2.0], *_bounds(3.0), base_res=BASE_RES, levels=4
    )
    assert props.A[0, 0].item() < 0.01
    assert abs(props.I_uu[0, 0].item()) < 0.001
    assert abs(props.I_vv[0, 0].item()) < 0.001


# ============================================================================
# Multiple stations
# ============================================================================


def test_multiple_stations():
    """Sphere r=1: area at y=0 should be π, at y=0.5 should be π*0.75."""
    shape = _make_shape(
        {"result": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}}
    )
    props = structural_properties(
        shape, "y", [0.0, 0.5], *_bounds(), base_res=BASE_RES, levels=LEVELS
    )
    assert props.A.shape == (1, 2)
    assert abs(props.A[0, 0].item() - math.pi) < 0.05
    assert abs(props.A[0, 1].item() - math.pi * 0.75) < 0.1


# ============================================================================
# Principal moments
# ============================================================================


def test_principal_moments_rectangle():
    """Rectangle: principal moments equal I_uu, I_vv (already aligned)."""
    shape = _make_shape(
        {"result": {"type": "box", "size": [2, 4, 1], "center": [0, 0, 0]}}
    )
    props = structural_properties(
        shape, "y", [0.0], *_bounds(), base_res=BASE_RES, levels=LEVELS
    )
    I_uu = props.I_uu[0, 0].item()
    I_vv = props.I_vv[0, 0].item()
    I_1 = props.I_1[0, 0].item()
    I_2 = props.I_2[0, 0].item()
    assert abs(I_1 - max(I_uu, I_vv)) < 0.02
    assert abs(I_2 - min(I_uu, I_vv)) < 0.02


def test_principal_angle_symmetric():
    """Symmetric rectangle: principal angle should be ~0 or ~π/2."""
    shape = _make_shape(
        {"result": {"type": "box", "size": [2, 4, 1], "center": [0, 0, 0]}}
    )
    props = structural_properties(
        shape, "y", [0.0], *_bounds(), base_res=BASE_RES, levels=LEVELS
    )
    theta = props.theta_p[0, 0].item()
    # Should be near 0 or ±π/2
    assert abs(theta) < 0.1 or abs(abs(theta) - math.pi / 2) < 0.1


# ============================================================================
# Radii of gyration
# ============================================================================


def test_radii_of_gyration():
    """Rectangle w=2, h=1: r_u = h/√12, r_v = w/√12."""
    shape = _make_shape(
        {"result": {"type": "box", "size": [2, 4, 1], "center": [0, 0, 0]}}
    )
    props = structural_properties(
        shape, "y", [0.0], *_bounds(), base_res=BASE_RES, levels=LEVELS
    )
    r_u_exact = 1.0 / math.sqrt(12)  # 0.2887
    r_v_exact = 2.0 / math.sqrt(12)  # 0.5774
    assert abs(props.r_u[0, 0].item() - r_u_exact) < 0.02
    assert abs(props.r_v[0, 0].item() - r_v_exact) < 0.02


# ============================================================================
# Return type and shapes
# ============================================================================


def test_return_type():
    """Should return SectionProperties dataclass."""
    shape = _make_shape(
        {"result": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}}
    )
    props = structural_properties(shape, "y", [0.0], *_bounds(), base_res=4, levels=3)
    assert isinstance(props, SectionProperties)
    assert props.axis == "y"
    assert props.axis_u == "x"
    assert props.axis_v == "z"
    assert props.stations.shape == (1,)


def test_tensor_shapes():
    """All tensor fields should be [B, S]."""
    shape = _make_shape(
        {"result": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}}
    )
    props = structural_properties(
        shape, "y", [0.0, 0.5, -0.5], *_bounds(), base_res=4, levels=3
    )
    for name in [
        "A",
        "u_cg",
        "v_cg",
        "I_uu",
        "I_vv",
        "I_uv",
        "I_1",
        "I_2",
        "theta_p",
        "r_u",
        "r_v",
        "Q_u_max",
        "Q_v_max",
    ]:
        t = getattr(props, name)
        assert t.shape == (1, 3), f"{name} shape: expected (1, 3), got {t.shape}"


# ============================================================================
# J is None when torsion not requested
# ============================================================================


def test_j_none_by_default():
    """J should be None when compute_torsion=False (default)."""
    shape = _make_shape(
        {"result": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}}
    )
    props = structural_properties(shape, "y", [0.0], *_bounds(), base_res=4, levels=3)
    assert props.J is None


def test_j_not_differentiable():
    """J should be detached — backprop must raise RuntimeError."""
    shape = _make_shape(
        {"result": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}}
    )
    props = structural_properties(
        shape,
        "y",
        [0.0],
        *_bounds(),
        base_res=4,
        levels=3,
        compute_torsion=True,
    )
    assert props.J is not None
    assert not props.J.requires_grad, "J should not require grad"
    # Attempting to set requires_grad and backprop should fail
    # because J is a leaf tensor (detached)
    loss = props.J.sum()
    assert loss.grad_fn is None, "J should have no grad_fn (detached)"


# ============================================================================
# Torsion constant — circle (exact: J = πr⁴/2)
# ============================================================================


@pytest.mark.slow
def test_torsion_circle():
    """Circle r=1: J = πr⁴/2 = π/2 ≈ 1.5708."""
    shape = _make_shape(
        {"result": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}}
    )
    props = structural_properties(
        shape,
        "y",
        [0.0],
        *_bounds(),
        base_res=8,
        levels=6,
        compute_torsion=True,
    )
    J_exact = math.pi / 2  # 1.5708
    assert props.J is not None
    assert abs(props.J[0, 0].item() - J_exact) / J_exact < 0.05, (
        f"J: expected {J_exact:.4f}, got {props.J[0, 0].item():.4f}"
    )


# ============================================================================
# Torsion constant — square (tabulated: J = 0.1406 * s⁴)
# ============================================================================


@pytest.mark.slow
def test_torsion_square():
    """Square side=1: J ≈ 0.1406."""
    shape = _make_shape(
        {"result": {"type": "box", "size": [1, 4, 1], "center": [0, 0, 0]}}
    )
    # axis='y' → cross-section is 1×1 square
    props = structural_properties(
        shape,
        "y",
        [0.0],
        *_bounds(),
        base_res=8,
        levels=6,
        compute_torsion=True,
    )
    J_exact = 0.1406  # tabulated for square with side=1
    assert props.J is not None
    assert abs(props.J[0, 0].item() - J_exact) / J_exact < 0.1, (
        f"J: expected {J_exact:.4f}, got {props.J[0, 0].item():.4f}"
    )


# ============================================================================
# Torsion — circle J equals polar moment (only shape where this holds)
# ============================================================================


@pytest.mark.slow
def test_torsion_circle_equals_polar():
    """For a circle, J = I_uu + I_vv = polar moment of area."""
    shape = _make_shape(
        {"result": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}}
    )
    props = structural_properties(
        shape,
        "y",
        [0.0],
        *_bounds(),
        base_res=8,
        levels=6,
        compute_torsion=True,
    )
    J_polar = props.I_uu[0, 0].item() + props.I_vv[0, 0].item()
    assert props.J is not None
    J = props.J[0, 0].item()
    assert abs(J - J_polar) / J_polar < 0.05, (
        f"Circle J ({J:.4f}) should ≈ I_polar ({J_polar:.4f})"
    )


# ============================================================================
# Torsion — rectangle J < polar moment (always true for non-circular)
# ============================================================================


@pytest.mark.slow
def test_torsion_less_than_polar():
    """For non-circular sections, J < I_uu + I_vv."""
    shape = _make_shape(
        {"result": {"type": "box", "size": [2, 4, 1], "center": [0, 0, 0]}}
    )
    props = structural_properties(
        shape,
        "y",
        [0.0],
        *_bounds(),
        base_res=8,
        levels=6,
        compute_torsion=True,
    )
    J_polar = props.I_uu[0, 0].item() + props.I_vv[0, 0].item()
    assert props.J is not None
    J = props.J[0, 0].item()
    assert J < J_polar, f"J ({J:.4f}) should be < I_polar ({J_polar:.4f})"


# ============================================================================
# Torsion — thin rectangle (open profile, J ≈ wh³/3)
# ============================================================================


@pytest.mark.slow
def test_torsion_thin_strip():
    """Thin rectangle w=2, h=0.2: J ≈ wh³/3 = 2*0.008/3 ≈ 0.00533."""
    shape = _make_shape(
        {"result": {"type": "box", "size": [2, 4, 0.2], "center": [0, 0, 0]}},
        bounds_range=2.0,
    )
    # axis='y' → cross-section is w=2 (x), h=0.2 (z)
    props = structural_properties(
        shape,
        "y",
        [0.0],
        *_bounds(),
        base_res=8,
        levels=7,
        compute_torsion=True,
    )
    # For thin strip (w >> h): J ≈ wh³/3
    J_approx = 2.0 * 0.2**3 / 3  # 0.00533
    assert props.J is not None
    J = props.J[0, 0].item()
    # Thin-strip formula is approximate; allow 20% tolerance
    assert abs(J - J_approx) / J_approx < 0.20, (
        f"J: expected ~{J_approx:.5f}, got {J:.5f}"
    )


# ============================================================================
# Torsion — thin-walled open L-profile
# ============================================================================


@pytest.mark.slow
def test_torsion_l_profile():
    """L-shaped profile (union of two thin strips).
    For thin-walled open sections: J ≈ (1/3) Σ b_i * t_i³.
    L = two legs: each b=1, t=0.15 → J ≈ 2 * (1/3) * 1 * 0.15³ = 0.00225.
    """
    shape = _make_shape(
        {
            # Vertical leg: thin in x, tall in z
            "vleg": {"type": "box", "size": [0.15, 4, 1], "center": [0, 0, 0.5]},
            # Horizontal leg: wide in x, thin in z
            "hleg": {"type": "box", "size": [1, 4, 0.15], "center": [0.5, 0, 0]},
            "result": {"type": "union", "shapes": ["vleg", "hleg"]},
        },
        bounds_range=2.0,
    )
    props = structural_properties(
        shape,
        "y",
        [0.0],
        *_bounds(),
        base_res=8,
        levels=7,
        compute_torsion=True,
    )
    # Thin-walled open formula: J = (1/3) Σ b_i t_i³
    J_approx = (1 / 3) * (1.0 * 0.15**3 + 1.0 * 0.15**3)  # 0.00225
    assert props.J is not None
    J = props.J[0, 0].item()
    # L-profile J should be much smaller than polar moment
    J_polar = props.I_uu[0, 0].item() + props.I_vv[0, 0].item()
    assert J < J_polar * 0.1, (
        f"L-profile J ({J:.5f}) should be << I_polar ({J_polar:.4f})"
    )
    # Check against thin-walled formula (loose tolerance due to finite thickness + overlap)
    assert abs(J - J_approx) / J_approx < 0.5, (
        f"J: expected ~{J_approx:.5f}, got {J:.5f}"
    )


if __name__ == "__main__":
    import time

    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t0 = time.perf_counter()
        t()
        dt = time.perf_counter() - t0
        print(f"  {t.__name__}: PASSED ({dt:.2f}s)")
    print(f"\nAll {len(tests)} tests passed!")
