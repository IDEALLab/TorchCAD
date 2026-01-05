"""Tests for audit item 4: local mesh bounds from the part's pose.

`_local_part_moments_for` used to mesh a LOCAL massive part directly over
the program's raw world bounds, interpreted as if they were already the
part's own local-frame bounds. A part posed far from the origin (its own
local geometry sits near the origin; a `translate` ancestor moves it into
the program's world bounds) would then mesh an EMPTY region and crash with
a bare `IndexError` inside `mesh_moments`. Fixed via
`torchcad.program._local_bounds_for_part`: local bounds are now the AABB of
the 8 world-bound corners mapped through the part's INVERSE resolved affine
(detached -- discretization params, not a gradient path).
"""

import math

import pytest
import torch

from torchcad import CADProgram


def _config(shapes, output, bounds):
    return {
        "name": "local_bounds_test",
        "bounds": {**bounds, "resolution": 32, "batch_size": 1},
        "shapes": shapes,
        "output": output,
    }


class TestLocalBoundsFromPose:
    def test_far_posed_part_meshes_correctly(self):
        """Exact audit repro: r=0.5 sphere at the local origin, translated
        to [100, 100, 100], with program bounds [99, 101]^3 (a tight world
        box around the POSED position, nothing like the part's own local
        bounds near the origin)."""
        shapes = {
            "base": {
                "type": "sphere",
                "radius": 0.5,
                "center": [0.0, 0.0, 0.0],
                "density": 1000.0,
            },
            "moved": {
                "type": "translate",
                "shape": "base",
                "offset": [100.0, 100.0, 100.0],
            },
        }
        bounds = {"x": [99.0, 101.0], "y": [99.0, 101.0], "z": [99.0, 101.0]}
        prog = CADProgram(_config(shapes, "moved", bounds), {})
        report = prog.mass_properties(mesher="sparse-dmc")

        expected_volume = 4.0 / 3.0 * math.pi * 0.5**3
        expected_mass = expected_volume * 1000.0
        assert report.total_mass.item() == pytest.approx(expected_mass, rel=0.05)
        assert torch.allclose(
            report.total_cg, torch.tensor([[100.0, 100.0, 100.0]]), atol=0.05
        )

    def test_far_posed_part_with_rotation_and_scale_meshes_correctly(self):
        """A more general pose chain (scale then rotate then translate)
        still resolves correct local bounds via the inverse affine."""
        shapes = {
            "base": {
                "type": "sphere",
                "radius": 1.0,
                "center": [0.0, 0.0, 0.0],
                "density": 500.0,
            },
            "scaled": {"type": "scale", "shape": "base", "factor": [2.0, 1.0, 1.0]},
            "rotated": {
                "type": "rotate",
                "shape": "scaled",
                "axis": "z",
                "angle": 30.0,
            },
            "moved": {
                "type": "translate",
                "shape": "rotated",
                "offset": [50.0, -30.0, 10.0],
            },
        }
        bounds = {"x": [45.0, 55.0], "y": [-35.0, -25.0], "z": [5.0, 15.0]}
        prog = CADProgram(_config(shapes, "moved", bounds), {})
        report = prog.mass_properties(mesher="sparse-dmc", resolution=64)

        base_volume = 4.0 / 3.0 * math.pi
        expected_mass = base_volume * 2.0 * 500.0  # |det scale| = 2
        assert report.total_mass.item() == pytest.approx(expected_mass, rel=0.05)
        assert torch.allclose(
            report.total_cg, torch.tensor([[50.0, -30.0, 10.0]]), atol=0.2
        )

    def test_genuinely_out_of_bounds_part_raises_actionable_error(self):
        """A part whose local geometry never reaches the mapped-back local
        bounds (even after un-posing) -- an actionable ValueError, not a
        bare IndexError from mesh_moments."""
        shapes = {
            "base": {
                "type": "sphere",
                "radius": 0.5,
                "center": [0.0, 0.0, 0.0],
                "density": 1000.0,
            },
            "moved": {
                "type": "translate",
                "shape": "base",
                "offset": [100.0, 100.0, 100.0],
            },
        }
        # Program bounds around the origin, NOT around the posed position --
        # un-posing them maps far away from where 'base' actually is.
        bounds = {"x": [-2.0, 2.0], "y": [-2.0, 2.0], "z": [-2.0, 2.0]}
        prog = CADProgram(_config(shapes, "moved", bounds), {})
        with pytest.raises(ValueError, match="meshed to an EMPTY surface"):
            prog.mass_properties(mesher="sparse-dmc")

    def test_local_part_at_origin_unaffected_identity_fast_path(self):
        """A part with no wrapping transform (identity affine) keeps using
        the program's raw world bounds directly -- unaffected by this fix."""
        shapes = {
            "base": {
                "type": "sphere",
                "radius": 1.0,
                "center": [0.0, 0.0, 0.0],
                "density": 1000.0,
            }
        }
        bounds = {"x": [-3.0, 3.0], "y": [-3.0, 3.0], "z": [-3.0, 3.0]}
        prog = CADProgram(_config(shapes, "base", bounds), {})
        report = prog.mass_properties(mesher="sparse-dmc", resolution=64)

        expected_mass = 4.0 / 3.0 * math.pi * 1000.0
        assert report.total_mass.item() == pytest.approx(expected_mass, rel=0.03)


# ─── TestCacheBoundsInvalidation ─────────────────────────────────────────────
# Audit item 1: the LOCAL-frame moments cache (`_mass_moments_cache`,
# `torchcad/program.py`) used to key purely on (name, resolution, backend),
# but the LOCAL mesh bounds a part is meshed over are derived from its pose
# (this file's fix, above). Confirmed repro: measure at pose 0 (mass
# cached), mutate the full-tensor pose param IN PLACE so the part is posed
# outside the program's world bounds, measure again -> the stale cache
# silently returned the pre-mutation mass instead of re-meshing (or raising
# the SAME actionable empty-mesh error a fresh `CADProgram` at that pose
# raises). Fixed via a bbox-containment cache-validity check (see
# `_bounds_contain` in `_local_part_moments_for`): a cache hit is honored
# only if the cached mesh's own vertex extent still lies inside the
# CURRENTLY-derived local bounds window -- a pose mutation that keeps the
# part comfortably inside that window (the common case, e.g. a small
# pose-optimization step) still hits the cache; one that moves the part
# outside it does not.


def _counted_get_mesh(monkeypatch):
    """Monkeypatch Shape.get_mesh to count real mesh builds."""
    from torchcad.core import Shape

    calls = {"n": 0}
    orig_get_mesh = Shape.get_mesh

    def counted(self, *a, **kw):
        calls["n"] += 1
        return orig_get_mesh(self, *a, **kw)

    monkeypatch.setattr(Shape, "get_mesh", counted)
    return calls


class TestCacheBoundsInvalidation:
    def test_inplace_mutation_out_of_bounds_raises_same_error_as_fresh_instance(
        self, monkeypatch
    ):
        # `dx` is a WHOLE-tensor param ("$dx", not embedded in a list) so its
        # object identity survives substitute_params -- translate()'s
        # closures reference `dx` itself, an in-place mutation is visible on
        # the next call (same pattern as test_mass_datum_chain.py).
        dx = torch.zeros(1, 3)
        shapes = {
            "base": {
                "type": "sphere",
                "radius": 0.5,
                "center": [0.0, 0.0, 0.0],
                "density": 1000.0,
            },
            "moved": {"type": "translate", "shape": "base", "offset": "$dx"},
        }
        bounds = {"x": [-2.0, 2.0], "y": [-2.0, 2.0], "z": [-2.0, 2.0]}
        prog = CADProgram(_config(shapes, "moved", bounds), {"dx": dx})

        # Pose 0 (identity affine): mass measured and cached.
        report1 = prog.mass_properties(mesher="sparse-dmc")
        assert report1.total_mass.item() > 0

        # Mutate the pose param IN PLACE to move the part far outside the
        # program's world bounds.
        with torch.no_grad():
            dx[:] = torch.tensor([[100.0, 100.0, 100.0]])

        with pytest.raises(ValueError, match="meshed to an EMPTY surface"):
            prog.mass_properties(mesher="sparse-dmc")

        # A FRESH instance built directly at the same (mutated) pose raises
        # the identical error -- confirms the SAME instance's second call
        # above is not silently returning stale cached mass.
        fresh_shapes = {
            "base": {
                "type": "sphere",
                "radius": 0.5,
                "center": [0.0, 0.0, 0.0],
                "density": 1000.0,
            },
            "moved": {
                "type": "translate",
                "shape": "base",
                "offset": [100.0, 100.0, 100.0],
            },
        }
        fresh_prog = CADProgram(_config(fresh_shapes, "moved", bounds), {})
        with pytest.raises(ValueError, match="meshed to an EMPTY surface"):
            fresh_prog.mass_properties(mesher="sparse-dmc")

    def test_inplace_mutation_within_bounds_reuses_cache(self, monkeypatch):
        calls = _counted_get_mesh(monkeypatch)

        dx = torch.zeros(1, 3)
        shapes = {
            "base": {
                "type": "sphere",
                "radius": 0.3,
                "center": [0.0, 0.0, 0.0],
                "density": 1000.0,
            },
            "moved": {"type": "translate", "shape": "base", "offset": "$dx"},
        }
        bounds = {"x": [-4.0, 4.0], "y": [-4.0, 4.0], "z": [-4.0, 4.0]}
        prog = CADProgram(_config(shapes, "moved", bounds), {"dx": dx})

        report1 = prog.mass_properties(mesher="sparse-dmc", resolution=32)
        mass1 = report1.total_mass.item()
        assert calls["n"] == 1

        # A modest move that keeps the part comfortably inside the meshing
        # window derived from the +-4 world bounds.
        with torch.no_grad():
            dx[:] = torch.tensor([[0.5, 0.3, -0.2]])

        report2 = prog.mass_properties(mesher="sparse-dmc", resolution=32)
        assert calls["n"] == 1, "pose mutation within bounds should hit the cache"
        assert report2.total_mass.item() == pytest.approx(mass1, rel=1e-6)
        assert torch.allclose(
            report2.total_cg, torch.tensor([[0.5, 0.3, -0.2]]), atol=0.05
        )
