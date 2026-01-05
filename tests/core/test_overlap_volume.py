"""Tests for sdf_overlap_volume() — hierarchical SDF overlap computation."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import math

import torch

from torchcad import CADProgram
from torchcad.measure.overlap import OverlapIntegralResult


def _make_prog(shapes_yaml: dict, output="result", bounds_range=2.0) -> CADProgram:
    """Build a CADProgram with tight bounds for SDF overlap tests."""
    config = {
        "bounds": {
            "x": [-bounds_range, bounds_range],
            "y": [-bounds_range, bounds_range],
            "z": [-bounds_range, bounds_range],
            "resolution": 16,
            "batch_size": 1,
        },
        "shapes": shapes_yaml,
        "output": output,
    }
    params = config.get("params", {})
    return CADProgram(config, params)


# ============================================================================
# Sphere-sphere overlap (lens formula)
# ============================================================================


def _sphere_lens_volume(r1: float, r2: float, d: float) -> float:
    """Analytical overlap volume of two spheres (lens formula).

    Args:
        r1: Radius of sphere 1
        r2: Radius of sphere 2
        d: Distance between centers

    Returns:
        Overlap volume
    """
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        # One sphere fully inside the other
        return (4 / 3) * math.pi * min(r1, r2) ** 3
    return (
        math.pi
        * (r1 + r2 - d) ** 2
        * (d**2 + 2 * d * (r1 + r2) - 3 * (r1 - r2) ** 2)
        / (12 * d)
    )


class TestSphereSphere:
    """Sphere-sphere overlap against analytical lens formula."""

    def test_equal_spheres_d1(self):
        """Equal spheres r=1, d=1.0: V = 5*pi/12."""
        shapes = {
            "a": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "b": {"type": "sphere", "radius": 1.0, "center": [1, 0, 0]},
            "result": {"type": "union", "shapes": ["a", "b"]},
        }
        prog = _make_prog(shapes)
        result = prog.overlap_volume("a", "b", base_res=8, levels=5)
        expected = _sphere_lens_volume(1.0, 1.0, 1.0)
        assert torch.isclose(result.value, torch.tensor([expected]), rtol=0.02), (
            f"Got {result.value.item():.4f}, expected {expected:.4f}"
        )

    def test_equal_spheres_d05(self):
        """Equal spheres r=1, d=0.5: V = 3.2725."""
        shapes = {
            "a": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "b": {"type": "sphere", "radius": 1.0, "center": [0.5, 0, 0]},
            "result": {"type": "union", "shapes": ["a", "b"]},
        }
        prog = _make_prog(shapes)
        result = prog.overlap_volume("a", "b", base_res=8, levels=5)
        expected = _sphere_lens_volume(1.0, 1.0, 0.5)
        assert torch.isclose(result.value, torch.tensor([expected]), rtol=0.02), (
            f"Got {result.value.item():.4f}, expected {expected:.4f}"
        )

    def test_concentric_spheres(self):
        """Concentric spheres: overlap = smaller sphere volume."""
        shapes = {
            "a": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "b": {"type": "sphere", "radius": 0.5, "center": [0, 0, 0]},
            "result": {"type": "union", "shapes": ["a", "b"]},
        }
        prog = _make_prog(shapes)
        result = prog.overlap_volume("a", "b", base_res=8, levels=5)
        expected = (4 / 3) * math.pi * 0.5**3
        assert torch.isclose(result.value, torch.tensor([expected]), rtol=0.02), (
            f"Got {result.value.item():.4f}, expected {expected:.4f}"
        )

    def test_no_overlap(self):
        """Spheres far apart: volume ~ 0."""
        shapes = {
            "a": {"type": "sphere", "radius": 0.5, "center": [-1.5, 0, 0]},
            "b": {"type": "sphere", "radius": 0.5, "center": [1.5, 0, 0]},
            "result": {"type": "union", "shapes": ["a", "b"]},
        }
        prog = _make_prog(shapes, bounds_range=3.0)
        result = prog.overlap_volume("a", "b", base_res=8, levels=4)
        assert result.value.item() < 1e-3


# ============================================================================
# Sphere inside box
# ============================================================================


class TestSphereInBox:
    """Sphere fully inside box: overlap = sphere volume."""

    def test_sphere_inside_box(self):
        shapes = {
            "a": {"type": "box", "size": [4, 4, 4], "center": [0, 0, 0]},
            "b": {"type": "sphere", "radius": 0.5, "center": [0, 0, 0]},
            "result": {"type": "union", "shapes": ["a", "b"]},
        }
        prog = _make_prog(shapes, bounds_range=3.0)
        result = prog.overlap_volume("a", "b", base_res=8, levels=5)
        expected = (4 / 3) * math.pi * 0.5**3
        assert torch.isclose(result.value, torch.tensor([expected]), rtol=0.02), (
            f"Got {result.value.item():.4f}, expected {expected:.4f}"
        )


# ============================================================================
# Box-box via SDF path (non-AABB)
# ============================================================================


class TestBoxBoxSDF:
    """Box-box overlap via SDF path (rotated, so no AABB fast path)."""

    def test_half_overlap_via_translate(self):
        """Translated box overlaps half of another: exact half volume."""
        # Force SDF path by using scale (not pure translate+box)
        shapes = {
            "raw": {"type": "box", "size": [2, 2, 2], "center": [0, 0, 0]},
            "a": {"type": "scale", "shape": "raw", "factor": [1, 1, 1]},
            "b": {"type": "box", "size": [2, 2, 2], "center": [1, 0, 0]},
            "result": {"type": "union", "shapes": ["a", "b"]},
        }
        prog = _make_prog(shapes, bounds_range=3.0)
        result = prog.overlap_volume("a", "b", base_res=8, levels=5)
        # Overlap: [0,1] x [-1,1] x [-1,1] = 4.0
        # Wider tolerance: box SDF has rounded corners
        assert torch.isclose(result.value, torch.tensor([4.0]), rtol=0.05), (
            f"Got {result.value.item():.4f}, expected 4.0"
        )


# ============================================================================
# Batched
# ============================================================================


class TestBatched:
    """Batched overlap volume with B > 1."""

    def test_batched_varying_overlap(self):
        """Per-element volumes differ correctly for varying offsets."""
        config = {
            "bounds": {
                "x": [-3.0, 3.0],
                "y": [-2.0, 2.0],
                "z": [-2.0, 2.0],
                "resolution": 16,
                "batch_size": 1,
            },
            "params": {"cx": 0.0},
            "shapes": {
                "a": {"type": "sphere", "radius": 1.0, "center": ["$cx", 0, 0]},
                "b": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
                "result": {"type": "union", "shapes": ["a", "b"]},
            },
            "output": "result",
        }
        prog = CADProgram(config, config["params"])
        # B=3: cx = [0, 0.5, 3] (full overlap, partial, no overlap)
        prog2 = prog.with_params(cx=torch.tensor([[0.0], [0.5], [3.0]]))
        result = prog2.overlap_volume("a", "b", base_res=8, levels=5)
        assert result.value.shape == (3,)

        # cx=0: full overlap = sphere volume
        expected_full = (4 / 3) * math.pi
        assert torch.isclose(result.value[0], torch.tensor(expected_full), rtol=0.03)

        # cx=0.5: partial overlap (lens formula)
        expected_partial = _sphere_lens_volume(1.0, 1.0, 0.5)
        assert torch.isclose(result.value[1], torch.tensor(expected_partial), rtol=0.03)

        # cx=3: no overlap
        assert result.value[2].item() < 1e-3


# ============================================================================
# Convergence
# ============================================================================


class TestConvergence:
    """More refinement levels -> better accuracy and less uncertainty."""

    def test_uncertainty_decreases(self):
        """Uncertainty decreases with more levels."""
        shapes = {
            "a": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "b": {"type": "sphere", "radius": 1.0, "center": [0.5, 0, 0]},
            "result": {"type": "union", "shapes": ["a", "b"]},
        }
        prog = _make_prog(shapes)
        uncertainties = []
        for lvl in range(2, 6):
            result = prog.overlap_volume("a", "b", base_res=8, levels=lvl)
            uncertainties.append(result.uncertainty.item())

        # Uncertainty should be monotonically decreasing
        for i in range(len(uncertainties) - 1):
            assert uncertainties[i] >= uncertainties[i + 1], (
                f"Uncertainty increased: level {i + 2}={uncertainties[i]:.6f} "
                f"-> level {i + 3}={uncertainties[i + 1]:.6f}"
            )

    def test_volume_stabilizes(self):
        """Volume change between levels should be less than uncertainty."""
        shapes = {
            "a": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "b": {"type": "sphere", "radius": 1.0, "center": [0.5, 0, 0]},
            "result": {"type": "union", "shapes": ["a", "b"]},
        }
        prog = _make_prog(shapes)
        prev_result = prog.overlap_volume("a", "b", base_res=8, levels=2)
        for lvl in range(3, 6):
            curr_result = prog.overlap_volume("a", "b", base_res=8, levels=lvl)
            volume_change = abs(curr_result.value.item() - prev_result.value.item())
            # Volume change should be bounded by previous uncertainty
            assert volume_change <= prev_result.uncertainty.item() + 1e-6, (
                f"Level {lvl}: volume change {volume_change:.6f} > "
                f"uncertainty {prev_result.uncertainty.item():.6f}"
            )
            prev_result = curr_result


# ============================================================================
# Differentiability (SDF path)
# ============================================================================


class TestDifferentiability:
    """Gradient flow through SDF overlap volume."""

    def test_gradient_exists(self):
        """result.value.backward() produces non-zero gradients."""
        config = {
            "bounds": {
                "x": [-3.0, 3.0],
                "y": [-2.0, 2.0],
                "z": [-2.0, 2.0],
                "resolution": 16,
                "batch_size": 1,
            },
            "params": {"cx": 0.5},
            "shapes": {
                "a": {"type": "sphere", "radius": 1.0, "center": ["$cx", 0, 0]},
                "b": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
                "result": {"type": "union", "shapes": ["a", "b"]},
            },
            "output": "result",
        }
        prog = CADProgram(config, config["params"])
        cx = torch.tensor([[0.5]], requires_grad=True)
        prog2 = prog.with_params(cx=cx)
        result = prog2.overlap_volume("a", "b", base_res=8, levels=4)
        grad = torch.autograd.grad(result.value, cx)[0]
        # Moving sphere A rightward decreases overlap -> negative gradient
        assert grad.item() < 0, f"Expected negative gradient, got {grad.item()}"

    def test_gradient_finite_difference(self):
        """Autograd gradient matches finite difference."""
        config = {
            "bounds": {
                "x": [-3.0, 3.0],
                "y": [-2.0, 2.0],
                "z": [-2.0, 2.0],
                "resolution": 16,
                "batch_size": 1,
            },
            "params": {"cx": 0.5},
            "shapes": {
                "a": {"type": "sphere", "radius": 1.0, "center": ["$cx", 0, 0]},
                "b": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
                "result": {"type": "union", "shapes": ["a", "b"]},
            },
            "output": "result",
        }
        prog = CADProgram(config, config["params"])

        # Autograd gradient
        cx = torch.tensor([[0.5]], requires_grad=True)
        prog2 = prog.with_params(cx=cx)
        result = prog2.overlap_volume("a", "b", base_res=8, levels=5)
        grad_auto = torch.autograd.grad(result.value, cx)[0].item()

        # Finite difference
        delta = 0.01
        cx_plus = torch.tensor([[0.5 + delta]])
        cx_minus = torch.tensor([[0.5 - delta]])
        vol_plus = (
            prog.with_params(cx=cx_plus)
            .overlap_volume("a", "b", base_res=8, levels=5)
            .value.item()
        )
        vol_minus = (
            prog.with_params(cx=cx_minus)
            .overlap_volume("a", "b", base_res=8, levels=5)
            .value.item()
        )
        grad_fd = (vol_plus - vol_minus) / (2 * delta)

        # Allow generous tolerance — sigmoid gradient is approximate
        assert abs(grad_auto - grad_fd) < abs(grad_fd) * 0.5 + 0.1, (
            f"Autograd: {grad_auto:.4f}, FD: {grad_fd:.4f}"
        )


# ============================================================================
# Epsilon sensitivity
# ============================================================================


class TestEpsilon:
    """Smaller epsilon -> closer to hard counting."""

    def test_smaller_epsilon_closer_to_analytical(self):
        """Decreasing epsilon converges toward analytical volume."""
        shapes = {
            "a": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "b": {"type": "sphere", "radius": 1.0, "center": [1, 0, 0]},
            "result": {"type": "union", "shapes": ["a", "b"]},
        }
        prog = _make_prog(shapes)
        expected = _sphere_lens_volume(1.0, 1.0, 1.0)

        errors = []
        for eps in [0.1, 0.01, 0.001]:
            result = prog.overlap_volume("a", "b", base_res=8, levels=5, epsilon=eps)
            errors.append(abs(result.value.item() - expected))

        # Errors should generally decrease (allow some noise)
        assert errors[-1] < errors[0], (
            f"Epsilon sweep errors: {errors} — expected decreasing trend"
        )


# ============================================================================
# Empty domain
# ============================================================================


class TestEmptyDomain:
    """No shapes in bounds -> volume ~ 0."""

    def test_shapes_outside_bounds(self):
        """Shapes placed outside evaluation domain."""
        config = {
            "bounds": {
                "x": [-1.0, 1.0],
                "y": [-1.0, 1.0],
                "z": [-1.0, 1.0],
                "resolution": 16,
                "batch_size": 1,
            },
            "shapes": {
                "a": {"type": "sphere", "radius": 0.5, "center": [5, 0, 0]},
                "b": {"type": "sphere", "radius": 0.5, "center": [5, 0, 0]},
                "result": {"type": "union", "shapes": ["a", "b"]},
            },
            "output": "result",
        }
        prog = CADProgram(config, config.get("params", {}))
        result = prog.overlap_volume("a", "b", base_res=8, levels=3)
        assert result.value.item() < 1e-3
        assert result.uncertainty.item() < 1e-3


# ============================================================================
# OverlapIntegralResult structure
# ============================================================================


class TestOverlapResult:
    """Verify OverlapIntegralResult dataclass structure."""

    def test_fields(self):
        shapes = {
            "a": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "b": {"type": "sphere", "radius": 1.0, "center": [0.5, 0, 0]},
            "result": {"type": "union", "shapes": ["a", "b"]},
        }
        prog = _make_prog(shapes)
        result = prog.overlap_volume("a", "b")
        assert isinstance(result, OverlapIntegralResult)
        assert isinstance(result.value, torch.Tensor)
        assert isinstance(result.uncertainty, torch.Tensor)
        assert result.value.shape == (1,)
        assert result.uncertainty.shape == (1,)

    def test_aabb_zero_uncertainty(self):
        """AABB fast path returns zero uncertainty."""
        shapes = {
            "a": {"type": "box", "size": [2, 2, 2], "center": [0, 0, 0]},
            "b": {"type": "box", "size": [2, 2, 2], "center": [1, 0, 0]},
            "result": {"type": "union", "shapes": ["a", "b"]},
        }
        prog = _make_prog(shapes)
        result = prog.overlap_volume("a", "b")
        assert torch.isclose(result.uncertainty, torch.tensor([0.0]), atol=1e-7)


# ============================================================================
# Lipschitz > 1
# ============================================================================


class TestLipschitz:
    """Larger Lipschitz constant -> larger uncertainty."""

    def test_larger_lipschitz_larger_uncertainty(self):
        shapes = {
            "a": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "b": {"type": "sphere", "radius": 1.0, "center": [0.5, 0, 0]},
            "result": {"type": "union", "shapes": ["a", "b"]},
        }
        prog = _make_prog(shapes)
        result_1 = prog.overlap_volume("a", "b", base_res=8, levels=4, lipschitz=1.0)
        result_2 = prog.overlap_volume("a", "b", base_res=8, levels=4, lipschitz=2.0)
        # Larger Lipschitz -> more cells classified as mixed -> larger uncertainty
        assert result_2.uncertainty.item() >= result_1.uncertainty.item()
