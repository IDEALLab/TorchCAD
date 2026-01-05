"""Tests for sdf_intersection_min_along_path() — path-swept worst-case overlap."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pytest
import torch

from torchcad import CADProgram
from torchcad.measure.intersection import (
    IntersectionPathResult,
    SequenceIntersectionResult,
    sdf_intersection_min_along_path,
    sdf_intersection_min_along_sequence,
)
from torchcad.stdlib import sphere
from torchcad.transform.paths import CubicBezierPath, LinearPath


def _sphere(center=(0.0, 0.0, 0.0), radius=1.0, batch=1):
    return sphere(
        radius=torch.tensor([[radius]] * batch),
        center=torch.tensor([list(center)] * batch),
    )


# Standard bounds enclosing the path workspace.
_BMIN = torch.tensor([-2.0, -2.0, -2.0])
_BMAX = torch.tensor([5.0, 2.0, 2.0])


# ============================================================================
# Sphere swept by linear path passing through a static sphere.
# Worst-t = midpoint of overlap → analytic.
# ============================================================================


class TestLinearPathSphereSphere:
    """Move sphere B along +x past static sphere A: deepest overlap mid-pass."""

    def test_path_crosses_static_sphere(self):
        # A: unit sphere at origin. B: unit sphere placed at x=-3 at t=0,
        # translated by [+6, 0, 0] over t ∈ [0, 1]. At t=0.5, B is at origin
        # → deepest possible overlap, value = -1.0 (centers coincide).
        a = _sphere(center=(0.0, 0.0, 0.0))
        b_at_t0 = _sphere(center=(-3.0, 0.0, 0.0))
        path = LinearPath(translate_by=torch.tensor([[6.0, 0.0, 0.0]]))

        res = sdf_intersection_min_along_path(
            a, b_at_t0, path, _BMIN, _BMAX, mode="hard"
        )

        assert isinstance(res, IntersectionPathResult)
        # Deepest overlap when centers coincide.
        assert torch.isclose(res.value, torch.tensor([-1.0]), atol=2e-2)
        # Worst-t at 0.5 (B's center at origin).
        assert torch.isclose(res.t, torch.tensor([0.5]), atol=2e-2)
        # x* on the SDF_A = SDF_B locus → at the coincident center.
        assert torch.allclose(res.point, torch.tensor([[0.0, 0.0, 0.0]]), atol=2e-2)
        assert res.converged.all()

    def test_path_clears_static_sphere(self):
        # A at origin, B at (-3, 3, 0), translates by (+6, 0, 0). Closest pass
        # is at t=0.5 with B at (0, 3, 0): center-to-center distance = 3, gap
        # = 3 - 2 = 1, value ≈ +0.5 (half the gap, bias-corrected).
        a = _sphere(center=(0.0, 0.0, 0.0))
        b_at_t0 = _sphere(center=(-3.0, 3.0, 0.0))
        path = LinearPath(translate_by=torch.tensor([[6.0, 0.0, 0.0]]))

        bmin = torch.tensor([-1.5, -1.5, -1.5])
        bmax = torch.tensor([4.5, 4.5, 1.5])
        res = sdf_intersection_min_along_path(a, b_at_t0, path, bmin, bmax, mode="hard")

        assert torch.isclose(res.value, torch.tensor([0.5]), atol=2e-2)
        assert torch.isclose(res.t, torch.tensor([0.5]), atol=5e-2)
        assert res.converged.all()


# ============================================================================
# Boundary case: worst-t at an endpoint of [0, 1].
# ============================================================================


class TestBoundaryWorstT:
    """Worst-t at t=0 (start) and at t=1 (end) — trust-region cap must
    cleanly land on the boundary."""

    def test_worst_t_at_start(self):
        # A at origin. B starts coincident at t=0 and moves to (+5, 0, 0) by
        # t=1. Deepest overlap is at t=0 with value = -1.0.
        a = _sphere(center=(0.0, 0.0, 0.0))
        b_at_t0 = _sphere(center=(0.0, 0.0, 0.0))
        path = LinearPath(translate_by=torch.tensor([[5.0, 0.0, 0.0]]))

        res = sdf_intersection_min_along_path(
            a, b_at_t0, path, _BMIN, _BMAX, mode="hard"
        )

        assert torch.isclose(res.value, torch.tensor([-1.0]), atol=2e-2)
        assert torch.isclose(res.t, torch.tensor([0.0]), atol=2e-2)
        assert res.converged.all()

    def test_worst_t_at_end(self):
        # B starts at (-5, 0, 0), translates by (+5, 0, 0). At t=1 it sits at
        # the origin → coincident with A. Worst-t = 1.0, value = -1.0.
        a = _sphere(center=(0.0, 0.0, 0.0))
        b_at_t0 = _sphere(center=(-5.0, 0.0, 0.0))
        path = LinearPath(translate_by=torch.tensor([[5.0, 0.0, 0.0]]))

        bmin = torch.tensor([-2.0, -1.5, -1.5])
        bmax = torch.tensor([1.5, 1.5, 1.5])
        res = sdf_intersection_min_along_path(a, b_at_t0, path, bmin, bmax, mode="hard")

        assert torch.isclose(res.value, torch.tensor([-1.0]), atol=2e-2)
        assert torch.isclose(res.t, torch.tensor([1.0]), atol=2e-2)
        assert res.converged.all()


# ============================================================================
# Bezier path
# ============================================================================


class TestBezierPath:
    """A curved Bezier path that arcs near, but not through, a static sphere."""

    def test_bezier_curves_around_obstacle(self):
        # A at origin. B starts at origin, arcs around: control points pull
        # it up + over, ending at (4, 0, 0). The curve's closest approach to
        # origin is at t=0 (starts coincident → deepest overlap there).
        a = _sphere(center=(0.0, 0.0, 0.0))
        b_at_t0 = _sphere(center=(0.0, 0.0, 0.0))
        path = CubicBezierPath(
            p1=torch.tensor([[1.0, 0.0, 3.0]]),
            p2=torch.tensor([[3.0, 0.0, 3.0]]),
            p3=torch.tensor([[4.0, 0.0, 0.0]]),
        )
        bmin = torch.tensor([-1.5, -1.5, -1.5])
        bmax = torch.tensor([5.0, 1.5, 4.5])

        res = sdf_intersection_min_along_path(a, b_at_t0, path, bmin, bmax, mode="hard")

        # Starts coincident → deepest overlap at t=0, value = -1.0.
        assert torch.isclose(res.value, torch.tensor([-1.0]), atol=5e-2)
        assert torch.isclose(res.t, torch.tensor([0.0]), atol=5e-2)
        assert res.converged.all()


# ============================================================================
# Gradient flow through shape params at the worst-case (envelope theorem in 4D)
# ============================================================================


class TestGradientFlow:
    def test_grad_through_static_sphere_radius(self):
        # Crossing path. Worst-case is centers-coincident at t=0.5; smooth-max
        # at the tie blends both shapes equally → ∂value/∂r_A ≈ -0.5.
        radius_a = torch.tensor([[1.0]], requires_grad=True)
        a = sphere(radius=radius_a, center=torch.tensor([[0.0, 0.0, 0.0]]))
        b_at_t0 = _sphere(center=(-3.0, 0.0, 0.0))
        path = LinearPath(translate_by=torch.tensor([[6.0, 0.0, 0.0]]))

        res = sdf_intersection_min_along_path(
            a, b_at_t0, path, _BMIN, _BMAX, mode="hard"
        )
        res.value.sum().backward()

        assert radius_a.grad is not None
        assert radius_a.grad.item() < 0  # bigger A → more overlap → lower value
        assert 0.3 < radius_a.grad.abs().item() < 0.7

    def test_grad_through_path_translation(self):
        # Path translation magnitude — pushing the moving body further along
        # +x doesn't change the deepest overlap (it still passes through
        # origin somewhere in the middle), so we instead test a clear case
        # where lengthening the path increases the closest-approach gap.
        translate_by = torch.tensor([[6.0, 0.0, 0.0]], requires_grad=True)
        a = _sphere(center=(0.0, 0.0, 0.0))
        # B at y=3 → never intersects A, gap ≈ 1.0 at t=0.5.
        b_at_t0 = sphere(
            radius=torch.tensor([[1.0]]),
            center=torch.tensor([[-3.0, 3.0, 0.0]]),
        )
        path = LinearPath(translate_by=translate_by)
        bmin = torch.tensor([-1.5, -1.5, -1.5])
        bmax = torch.tensor([4.5, 4.5, 1.5])

        res = sdf_intersection_min_along_path(a, b_at_t0, path, bmin, bmax, mode="hard")
        res.value.sum().backward()
        assert translate_by.grad is not None
        # At t≈0.5 the moving sphere is directly above A; rate of change of
        # value w.r.t. translate_by[0] is small (perpendicular geometry), but
        # gradient should at least be defined and finite.
        assert torch.isfinite(translate_by.grad).all()


# ============================================================================
# Batched independence
# ============================================================================


class TestBatched:
    def test_two_pairs_independent(self):
        # Batch 0: crossing → value = -1.0, t = 0.5
        # Batch 1: parallel pass at y=3 → value ≈ +0.5, t = 0.5
        a = sphere(
            radius=torch.tensor([[1.0], [1.0]]),
            center=torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        )
        b = sphere(
            radius=torch.tensor([[1.0], [1.0]]),
            center=torch.tensor([[-3.0, 0.0, 0.0], [-3.0, 3.0, 0.0]]),
        )
        path = LinearPath(translate_by=torch.tensor([[6.0, 0.0, 0.0], [6.0, 0.0, 0.0]]))
        bmin = torch.tensor([-1.5, -1.5, -1.5])
        bmax = torch.tensor([4.5, 4.5, 1.5])

        res = sdf_intersection_min_along_path(a, b, path, bmin, bmax, mode="hard")

        assert res.point.shape == (2, 3)
        assert res.t.shape == (2,)
        assert res.value.shape == (2,)
        assert torch.isclose(res.value[0], torch.tensor(-1.0), atol=3e-2)
        assert torch.isclose(res.value[1], torch.tensor(0.5), atol=3e-2)
        assert res.converged.all()


# ============================================================================
# Path with rotation
# ============================================================================


class TestPathWithRotation:
    def test_translate_plus_rotate(self):
        # B's initial center is offset along x. Path translates B AND rotates
        # it 180° about z. The translation along x is small enough that
        # B's local frame undergoes a nontrivial inverse rotation; verify
        # we still find an overlap and the result is sensible.
        a = _sphere(center=(0.0, 0.0, 0.0))
        b_at_t0 = _sphere(center=(0.0, 0.0, 0.0))
        path = LinearPath(
            translate_by=torch.tensor([[3.0, 0.0, 0.0]]),
            rotate_by_axis="z",
            rotate_by_angle=torch.tensor([[180.0]]),
        )
        res = sdf_intersection_min_along_path(
            a, b_at_t0, path, _BMIN, _BMAX, mode="hard"
        )

        # Starts coincident → worst overlap at t=0.
        assert torch.isclose(res.value, torch.tensor([-1.0]), atol=5e-2)
        assert torch.isclose(res.t, torch.tensor([0.0]), atol=5e-2)
        assert res.converged.all()


# ============================================================================
# Validation
# ============================================================================


class TestValidation:
    def test_wrong_bounds_shape_raises(self):
        a = _sphere()
        b = _sphere(center=(-3.0, 0.0, 0.0))
        path = LinearPath(translate_by=torch.tensor([[6.0, 0.0, 0.0]]))
        with pytest.raises(ValueError, match=r"bounds_min/bounds_max"):
            sdf_intersection_min_along_path(
                a, b, path, torch.tensor([-1.0, -1.0]), _BMAX, mode="hard"
            )

    def test_grid_size_below_one_raises(self):
        a = _sphere()
        b = _sphere(center=(-3.0, 0.0, 0.0))
        path = LinearPath(translate_by=torch.tensor([[6.0, 0.0, 0.0]]))
        with pytest.raises(ValueError, match=r"grid_size"):
            sdf_intersection_min_along_path(
                a, b, path, _BMIN, _BMAX, mode="hard", grid_size=0
            )

    def test_n_t_inits_below_one_raises(self):
        a = _sphere()
        b = _sphere(center=(-3.0, 0.0, 0.0))
        path = LinearPath(translate_by=torch.tensor([[6.0, 0.0, 0.0]]))
        with pytest.raises(ValueError, match=r"n_t_inits"):
            sdf_intersection_min_along_path(
                a, b, path, _BMIN, _BMAX, mode="hard", n_t_inits=0
            )

    def test_non_increasing_t_bounds_raises(self):
        a = _sphere()
        b = _sphere(center=(-3.0, 0.0, 0.0))
        path = LinearPath(translate_by=torch.tensor([[6.0, 0.0, 0.0]]))
        with pytest.raises(ValueError, match=r"t_bounds"):
            sdf_intersection_min_along_path(
                a, b, path, _BMIN, _BMAX, mode="hard", t_bounds=(0.5, 0.5)
            )


# ============================================================================
# CADProgram wrapper
# ============================================================================


class TestCADProgramWrapper:
    def test_named_shapes_and_path(self):
        config = {
            "bounds": {
                "x": [-2.0, 5.0],
                "y": [-2.0, 2.0],
                "z": [-2.0, 2.0],
                "resolution": 16,
                "batch_size": 1,
            },
            "shapes": {
                "static": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
                "moving": {"type": "sphere", "radius": 1.0, "center": [-3, 0, 0]},
            },
            "paths": {
                "sweep": {
                    "type": "linear",
                    "shape": "moving",
                    "translate_by": [6.0, 0.0, 0.0],
                }
            },
            "output": ["static", "moving"],
        }
        prog = CADProgram(config, {})
        res = prog.intersection_min_along_path("static", "moving", "sweep", mode="hard")

        assert isinstance(res, IntersectionPathResult)
        assert torch.isclose(res.value, torch.tensor([-1.0]), atol=3e-2)
        assert torch.isclose(res.t, torch.tensor([0.5]), atol=3e-2)
        assert res.converged.all()


# ============================================================================
# Vectorized sequence solve (one swept body vs several posed statics)
# ============================================================================


class TestSequenceSolve:
    def test_vectorized_matches_per_static_loop(self):
        # One swept sphere checked against two statics: the batched sequence
        # solve must equal looping the pairwise solver, element for element.
        active = _sphere(center=(0.0, 0.0, 0.0))
        path = LinearPath(translate_by=torch.tensor([[2.0, 0.0, 0.0]]))
        close = _sphere(center=(0.5, 0.0, 0.0))  # overlaps the sweep
        far = _sphere(center=(2.5, 2.5, 0.0))  # clears it

        loop = [
            sdf_intersection_min_along_path(s, active, path, _BMIN, _BMAX, mode="hard")
            for s in (close, far)
        ]
        vec = sdf_intersection_min_along_sequence(
            active, path, [close, far], _BMIN, _BMAX, mode="hard"
        )

        assert vec.value.shape == (2,) and vec.point.shape == (2, 3)
        for i in range(2):
            assert torch.isclose(vec.value[i], loop[i].value[0], atol=1e-5)
            assert torch.isclose(vec.t[i], loop[i].t[0], atol=1e-5)

    def test_earlier_step_posed_at_t1(self):
        # Two paths in declaration order: 'early_path' then 'extract'. When
        # 'extract' is the active step, 'early' must be held at its OWN t=1
        # (already removed), which moves it from [6,0,3] (clear of the sweep)
        # to [0,0,3] (dead in the +z sweep corridor → deep overlap).
        config = {
            "bounds": {
                "x": [-2.0, 7.0],
                "y": [-2.0, 2.0],
                "z": [-2.0, 7.0],
                "resolution": 16,
                "batch_size": 1,
            },
            "shapes": {
                "mover": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
                "early": {"type": "sphere", "radius": 1.0, "center": [6, 0, 3]},
            },
            "paths": {
                "early_path": {
                    "type": "linear",
                    "shape": "early",
                    "translate_by": [-6.0, 0.0, 0.0],
                },
                "extract": {
                    "type": "linear",
                    "shape": "mover",
                    "translate_by": [0.0, 0.0, 6.0],
                },
            },
            "output": ["mover", "early"],
        }
        prog = CADProgram(config, {})

        res = prog.intersection_min_along_sequence("extract", mode="hard")
        assert isinstance(res, SequenceIntersectionResult)
        assert res.bodies == ["early"]  # only other body; posed at its t=1
        body, value, t_star, _point = res.worst()
        assert body == "early"
        # 'early' lifted to [0,0,3]; the mover's center coincides at t≈0.5.
        assert value < -0.9  # deep overlap
        assert abs(t_star - 0.5) < 3e-2

        # Sanity: at the PLACED pose (naive pairwise, no sequence posing) 'early'
        # sits at [6,0,3], far from the x=0 sweep — clear, positive value.
        naive = prog.intersection_min_along_path(
            "early", "mover", "extract", mode="hard"
        )
        assert float(naive.value[0]) > 0.0
