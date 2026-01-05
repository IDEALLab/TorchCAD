"""Tests for sdf_intersection_min() — damped-Newton deepest-intersection-SDF search."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pytest
import torch

from torchcad import CADProgram
from torchcad.measure.intersection import (
    IntersectionResult,
    sdf_intersection_min,
)
from torchcad.stdlib import box, sphere


def _sphere(center=(0.0, 0.0, 0.0), radius=1.0, batch=1):
    return sphere(
        radius=torch.tensor([[radius]] * batch),
        center=torch.tensor([list(center)] * batch),
    )


def _box(size=(1.0, 1.0, 1.0), center=(0.0, 0.0, 0.0), batch=1):
    return box(
        size=torch.tensor([list(size)] * batch),
        center=torch.tensor([list(center)] * batch),
    )


# Standard bounds enclosing the unit-sphere test cases.
_BMIN_SPHERE = torch.tensor([-1.5, -1.5, -1.5])
_BMAX_SPHERE = torch.tensor([3.0, 1.5, 1.5])


# ============================================================================
# Sphere-sphere: argmin at midpoint, value = d/2 - 1
# ============================================================================


class TestSphereSphereOverlap:
    """Two unit spheres on x-axis — x* sits at midpoint, value tracks d/2 - 1.

    Smooth-max is bias-corrected: exact at ties; slight under-estimate elsewhere.
    """

    def test_distance_1_4_penetration(self):
        a = _sphere(center=(0.0, 0.0, 0.0))
        b = _sphere(center=(1.4, 0.0, 0.0))
        res = sdf_intersection_min(a, b, _BMIN_SPHERE, _BMAX_SPHERE, mode="hard")

        assert torch.allclose(res.point, torch.tensor([[0.7, 0.0, 0.0]]), atol=1e-2)
        assert torch.isclose(res.value, torch.tensor([-0.3]), atol=5e-3)
        assert res.converged.all()

    def test_distance_2_4_clear(self):
        a = _sphere(center=(0.0, 0.0, 0.0))
        b = _sphere(center=(2.4, 0.0, 0.0))
        res = sdf_intersection_min(
            a,
            b,
            torch.tensor([-1.5, -1.5, -1.5]),
            torch.tensor([4.0, 1.5, 1.5]),
            mode="hard",
        )

        assert torch.allclose(res.point, torch.tensor([[1.2, 0.0, 0.0]]), atol=1e-2)
        assert torch.isclose(res.value, torch.tensor([0.2]), atol=5e-3)
        assert res.converged.all()

    def test_just_touching(self):
        a = _sphere(center=(0.0, 0.0, 0.0))
        b = _sphere(center=(2.0, 0.0, 0.0))
        res = sdf_intersection_min(
            a,
            b,
            torch.tensor([-1.5, -1.5, -1.5]),
            torch.tensor([3.5, 1.5, 1.5]),
            mode="hard",
        )

        assert torch.allclose(res.point, torch.tensor([[1.0, 0.0, 0.0]]), atol=1e-2)
        assert torch.isclose(res.value, torch.tensor([0.0]), atol=5e-3)


# ============================================================================
# Box-box overlap
# ============================================================================


class TestBoxBox:
    """Two axis-aligned boxes: analytic penetration along the offset axis."""

    def test_unit_boxes_x_overlap(self):
        # Box A: x ∈ [-0.5, 0.5]. Box B shifted by 0.7 along x: x ∈ [0.2, 1.2].
        # Overlap slab: x ∈ [0.2, 0.5]. SDF_A(x*) = SDF_B(x*) for x* = 0.35,
        # both = -0.15.
        a = _box(size=(1.0, 1.0, 1.0), center=(0.0, 0.0, 0.0))
        b = _box(size=(1.0, 1.0, 1.0), center=(0.7, 0.0, 0.0))
        res = sdf_intersection_min(
            a,
            b,
            torch.tensor([-1.5, -1.5, -1.5]),
            torch.tensor([2.0, 1.5, 1.5]),
            mode="hard",
        )

        assert torch.isclose(res.value, torch.tensor([-0.15]), atol=1e-2)
        # x* should sit on the SDF_A = SDF_B locus (the midplane x = 0.35).
        assert abs(res.point[0, 0].item() - 0.35) < 2e-2


# ============================================================================
# Gradient flow through shape parameters (envelope theorem)
# ============================================================================


class TestGradientFlow:
    """Outer gradient through ``value`` reaches shape_a / shape_b params."""

    def test_grad_through_sphere_radius(self):
        radius_a = torch.tensor([[1.0]], requires_grad=True)
        a = sphere(radius=radius_a, center=torch.tensor([[0.0, 0.0, 0.0]]))
        b = _sphere(center=(1.4, 0.0, 0.0))

        res = sdf_intersection_min(a, b, _BMIN_SPHERE, _BMAX_SPHERE, mode="hard")
        res.value.sum().backward()

        assert radius_a.grad is not None
        # Decrease in value when r_a grows — sign must be negative.
        assert radius_a.grad.item() < 0
        # At the kink the smooth-max blends both branches via sigmoid weights;
        # at the symmetric tie weights are 0.5/0.5, so ∂value/∂r_a ≈ -0.5.
        assert 0.3 < radius_a.grad.abs().item() < 0.7

    def test_grad_through_sphere_center(self):
        center_b = torch.tensor([[1.4, 0.0, 0.0]], requires_grad=True)
        a = _sphere(center=(0.0, 0.0, 0.0))
        b = sphere(radius=torch.tensor([[1.0]]), center=center_b)

        res = sdf_intersection_min(a, b, _BMIN_SPHERE, _BMAX_SPHERE, mode="hard")
        res.value.sum().backward()

        assert center_b.grad is not None
        # Pushing B further along +x reduces overlap → value should INCREASE
        # (less negative). So ∂value/∂center_b_x > 0.
        assert center_b.grad[0, 0].item() > 0


# ============================================================================
# Batched independence
# ============================================================================


class TestBatched:
    """Two independent sphere pairs converge to their own minima in one call."""

    def test_two_pairs_independent(self):
        # Batch 0: spheres at 0 and 1.4   →  value = -0.3, x* = (0.7, 0, 0)
        # Batch 1: spheres at 0 and 2.4   →  value = +0.2, x* = (1.2, 0, 0)
        a = sphere(
            radius=torch.tensor([[1.0], [1.0]]),
            center=torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        )
        b = sphere(
            radius=torch.tensor([[1.0], [1.0]]),
            center=torch.tensor([[1.4, 0.0, 0.0], [2.4, 0.0, 0.0]]),
        )

        res = sdf_intersection_min(
            a,
            b,
            torch.tensor([-1.5, -1.5, -1.5]),
            torch.tensor([4.0, 1.5, 1.5]),
            mode="hard",
        )

        assert res.point.shape == (2, 3)
        assert res.value.shape == (2,)
        assert torch.isclose(res.value[0], torch.tensor(-0.3), atol=5e-3)
        assert torch.isclose(res.value[1], torch.tensor(0.2), atol=5e-3)
        assert res.converged.all()


# ============================================================================
# Robustness: warm-start + restart-grid catches singular-init failures
# ============================================================================


class TestRobustness:
    """The 27-pt restart grid should recover from singular inits."""

    def test_x_init_at_singular_center_still_finds_min(self):
        # An x_init at sphere A's center (0,0,0) is singular for ∇SDF_A, but
        # the restart grid spans the whole bounds so other inits find the
        # real x*.
        a = _sphere(center=(0.0, 0.0, 0.0))
        b = _sphere(center=(1.4, 0.0, 0.0))
        res = sdf_intersection_min(
            a,
            b,
            _BMIN_SPHERE,
            _BMAX_SPHERE,
            mode="hard",
            x_init=torch.tensor([[0.0, 0.0, 0.0]]),  # ← right at the singularity
        )
        assert torch.isclose(res.value, torch.tensor([-0.3]), atol=5e-3)
        assert res.converged.all()


# ============================================================================
# Validation
# ============================================================================


class TestValidation:
    def test_wrong_bounds_shape_raises(self):
        a = _sphere()
        b = _sphere(center=(2.0, 0.0, 0.0))
        with pytest.raises(ValueError, match=r"bounds_min/bounds_max"):
            sdf_intersection_min(
                a, b, torch.tensor([-1.0, -1.0]), _BMAX_SPHERE, mode="hard"
            )

    def test_grid_size_below_one_raises(self):
        a = _sphere()
        b = _sphere(center=(2.0, 0.0, 0.0))
        with pytest.raises(ValueError, match=r"grid_size"):
            sdf_intersection_min(
                a, b, _BMIN_SPHERE, _BMAX_SPHERE, mode="hard", grid_size=0
            )

    def test_wrong_x_init_shape_raises(self):
        a = _sphere()
        b = _sphere(center=(2.0, 0.0, 0.0))
        with pytest.raises(ValueError, match=r"x_init"):
            sdf_intersection_min(
                a,
                b,
                _BMIN_SPHERE,
                _BMAX_SPHERE,
                mode="hard",
                x_init=torch.tensor([[0.5, 0.0]]),
            )


# ============================================================================
# CADProgram wrapper
# ============================================================================


class TestCADProgramWrapper:
    """``prog.intersection_min`` resolves named shapes and uses program bounds."""

    def test_named_shapes_default_bounds(self):
        config = {
            "bounds": {
                "x": [-1.5, 3.0],
                "y": [-1.5, 1.5],
                "z": [-1.5, 1.5],
                "resolution": 16,
                "batch_size": 1,
            },
            "shapes": {
                "a": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
                "b": {"type": "sphere", "radius": 1.0, "center": [1.4, 0, 0]},
                "result": {"type": "union", "shapes": ["a", "b"]},
            },
            "output": "result",
        }
        prog = CADProgram(config, {})
        res = prog.intersection_min("a", "b", mode="hard")

        assert isinstance(res, IntersectionResult)
        assert torch.isclose(res.value, torch.tensor([-0.3]), atol=5e-3)
        assert res.converged.all()


# ============================================================================
# Reduction modes: hard / soft / hybrid
# ============================================================================


class TestReductionModes:
    """``mode`` is required; hybrid forward == hard, soft is optimistic-biased."""

    _BMIN = torch.tensor([-1.5, -1.5, -1.5])
    _BMAX = torch.tensor([2.0, 1.5, 1.5])

    def _overlapping_boxes(self):
        a = _box(size=(1.0, 1.0, 1.0), center=(0.0, 0.0, 0.0))
        b = _box(size=(1.0, 1.0, 1.0), center=(0.7, 0.0, 0.0))
        return a, b

    def test_missing_mode_raises(self):
        a, b = self._overlapping_boxes()
        with pytest.raises(ValueError, match=r"mode"):
            sdf_intersection_min(a, b, self._BMIN, self._BMAX)

    def test_invalid_mode_raises(self):
        a, b = self._overlapping_boxes()
        with pytest.raises(ValueError, match=r"mode"):
            sdf_intersection_min(a, b, self._BMIN, self._BMAX, mode="bogus")

    def test_hybrid_value_equals_hard(self):
        # Straight-through: the forward value must be exactly the hard depth.
        a, b = self._overlapping_boxes()
        hard = sdf_intersection_min(a, b, self._BMIN, self._BMAX, mode="hard")
        hybrid = sdf_intersection_min(a, b, self._BMIN, self._BMAX, mode="hybrid")
        assert torch.allclose(hybrid.value, hard.value, atol=1e-5)

    def test_soft_is_optimistic(self):
        # Soft blend over restarts >= the true (hard) depth -> under-reports
        # penetration (value is less negative). Never deeper than hard.
        a, b = self._overlapping_boxes()
        hard = sdf_intersection_min(a, b, self._BMIN, self._BMAX, mode="hard")
        soft = sdf_intersection_min(
            a, b, self._BMIN, self._BMAX, mode="soft", softmin_beta=50.0
        )
        assert (soft.value >= hard.value - 1e-5).all()

    def test_hybrid_grad_flows_to_params(self):
        radius_a = torch.tensor([[1.0]], requires_grad=True)
        a = sphere(radius=radius_a, center=torch.tensor([[0.0, 0.0, 0.0]]))
        b = _sphere(center=(1.4, 0.0, 0.0))
        res = sdf_intersection_min(a, b, _BMIN_SPHERE, _BMAX_SPHERE, mode="hybrid")
        res.value.sum().backward()
        assert radius_a.grad is not None and radius_a.grad.item() < 0


class TestPerBatchBounds:
    """[B, 3] bounds give each design its own search box (vs a shared [3] box)."""

    def test_per_batch_matches_shared_when_equal(self):
        # A [B,3] box repeated across the batch must match the shared [3] result.
        B = 3
        a = _box(size=(1.0, 1.0, 1.0), center=(0.0, 0.0, 0.0), batch=B)
        b = _box(size=(1.0, 1.0, 1.0), center=(0.7, 0.0, 0.0), batch=B)
        bmin = torch.tensor([-1.5, -1.5, -1.5])
        bmax = torch.tensor([1.5 + 0.7, 1.5, 1.5])
        shared = sdf_intersection_min(a, b, bmin, bmax, mode="hard")
        batched = sdf_intersection_min(
            a,
            b,
            bmin.expand(B, 3).contiguous(),
            bmax.expand(B, 3).contiguous(),
            mode="hard",
        )
        assert torch.allclose(batched.value, shared.value, atol=1e-5)

    def test_per_batch_distinct_boxes(self):
        # Two designs, two different pairs; each needs its own enclosing box.
        a = box(
            size=torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]),
            center=torch.tensor([[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]]),
        )
        b = box(
            size=torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]),
            center=torch.tensor([[0.7, 0.0, 0.0], [10.7, 0.0, 0.0]]),
        )
        bmin = torch.tensor([[-1.5, -1.5, -1.5], [8.5, -1.5, -1.5]])
        bmax = torch.tensor([[1.5, 1.5, 1.5], [11.5, 1.5, 1.5]])
        res = sdf_intersection_min(a, b, bmin, bmax, mode="hard")
        # Both pairs overlap by the same amount (identical geometry, just shifted).
        assert res.value.shape == (2,)
        assert torch.allclose(res.value[0], res.value[1], atol=1e-4)
        assert (res.value < 0).all()

    def test_wrong_batch_bounds_raises(self):
        a = _box(batch=2)
        b = _box(center=(0.7, 0.0, 0.0), batch=2)
        bmin = torch.tensor([[-1.5, -1.5, -1.5]] * 3)  # B=3 != shapes' B=2
        bmax = torch.tensor([[1.5, 1.5, 1.5]] * 3)
        with pytest.raises(ValueError, match=r"batch"):
            sdf_intersection_min(a, b, bmin, bmax, mode="hard")
