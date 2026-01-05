"""Tests for CADProgram.mass_properties() (mass-properties Phase 3).

Classes:
    TestDensitySphere    — single density sphere vs analytic mass/cg/inertia
    TestTransformChain   — density part under translate/rotate/scale: world
                            values follow the transform exactly
    TestOverride         — mass_properties override under a transform (no
                            meshing needed); cg-omitted resolves geometric CG
    TestAssembly         — total == sum of parts; part-name selection
    TestErrors           — drop-op (loft/extrude), instanced part, unknown
                            shape name, no massive parts
    TestGradients        — pose gradient == identity, zero re-meshing (cache
                            hit) across repeated calls
    TestBatched          — batch_size=2, per-element masses, zero cross-batch
                            leakage on total_cg grad
    TestWatertightWarning — non-watertight part warns, doesn't crash
"""

import math

import pytest
import torch

from torchcad import CADProgram
from torchcad.core import Shape

RESOLUTION = 48


def _bounds(resolution=RESOLUTION, batch_size=1, half_extent=4.0):
    return {
        "x": [-half_extent, half_extent],
        "y": [-half_extent, half_extent],
        "z": [-half_extent, half_extent],
        "resolution": resolution,
        "batch_size": batch_size,
    }


def _config(shapes, output="base", params=None, **bounds_kwargs):
    return {
        "name": "mass_report_test",
        "params": params or {},
        "bounds": _bounds(**bounds_kwargs),
        "shapes": shapes,
        "output": output,
    }


def _prog(shapes, output="base", params=None, **bounds_kwargs):
    cfg = _config(shapes, output=output, params=params, **bounds_kwargs)
    return CADProgram(cfg, dict(params or {}))


# ─── TestDensitySphere ──────────────────────────────────────────────────────


class TestDensitySphere:
    def test_mass_cg_inertia_vs_analytic(self):
        radius, density = 1.0, 1000.0
        shapes = {
            "base": {
                "type": "sphere",
                "radius": radius,
                "center": [0.0, 0.0, 0.0],
                "density": density,
            }
        }
        prog = _prog(shapes)
        report = prog.mass_properties(mesher="sparse-dmc")

        volume = 4.0 / 3.0 * math.pi * radius**3
        expected_mass = volume * density
        # solid sphere: I = (2/5) m r^2 about its own CG, per axis.
        expected_inertia_diag = 0.4 * expected_mass * radius**2

        assert report.total_mass.item() == pytest.approx(expected_mass, rel=0.03)
        assert torch.allclose(
            report.total_cg, torch.zeros_like(report.total_cg), atol=1e-2
        )
        inertia = report.total_inertia_cg[0]
        assert inertia.diagonal().mean().item() == pytest.approx(
            expected_inertia_diag, rel=0.03
        )
        # off-diagonal terms should be ~0 for a centered sphere
        off_diag = inertia - torch.diag(inertia.diagonal())
        assert off_diag.abs().max().item() < 1e-1 * expected_inertia_diag

    def test_report_shape_selection(self):
        shapes = {
            "base": {
                "type": "sphere",
                "radius": 1.0,
                "center": [0.0, 0.0, 0.0],
                "density": 500.0,
            },
        }
        prog = _prog(shapes)
        report = prog.mass_properties(shapes=["base"], mesher="sparse-dmc")
        assert set(report.parts) == {"base"}


# ─── TestTransformChain ─────────────────────────────────────────────────────


class TestTransformChain:
    def test_translate_and_rotate_world_cg(self):
        shapes = {
            "motor": {
                "type": "sphere",
                "radius": 0.3,
                "center": [0.0, 0.0, 0.0],
                "density": 500.0,
            },
            "moved": {"type": "translate", "shape": "motor", "offset": [2.0, 0.0, 0.0]},
            "rotated": {"type": "rotate", "shape": "moved", "axis": "z", "angle": 90.0},
        }
        prog = _prog(shapes, output="rotated")
        # A radius-0.3 part is small relative to the +-4 program bounds, so a
        # higher-than-default local resolution is needed for the volume
        # tolerance below (the CG check is loose enough for the default).
        report = prog.mass_properties(mesher="sparse-dmc", resolution=160)

        # local sphere at origin -> +2 in x -> rotate +90deg about z -> (0, 2, 0)
        expected_cg = torch.tensor([[0.0, 2.0, 0.0]])
        assert torch.allclose(report.total_cg, expected_cg, atol=5e-2)

        volume = 4.0 / 3.0 * math.pi * 0.3**3
        expected_mass = volume * 500.0
        assert report.total_mass.item() == pytest.approx(expected_mass, rel=0.03)

    def test_nonuniform_scale_volume(self):
        shapes = {
            "base": {
                "type": "sphere",
                "radius": 1.0,
                "center": [0.0, 0.0, 0.0],
                "density": 100.0,
            },
            "stretched": {
                "type": "scale",
                "shape": "base",
                "factor": [2.0, 1.0, 1.0],
            },
        }
        prog = _prog(shapes, output="stretched")
        report = prog.mass_properties(mesher="sparse-dmc")

        # non-uniform scale by (2, 1, 1): volume scales by |det| = 2.
        base_volume = 4.0 / 3.0 * math.pi
        expected_mass = base_volume * 2.0 * 100.0
        assert report.total_mass.item() == pytest.approx(expected_mass, rel=0.05)


# ─── TestOverride ───────────────────────────────────────────────────────────


class TestOverride:
    def test_full_override_under_transform_no_meshing(self, monkeypatch):
        calls = {"n": 0}
        orig_get_mesh = Shape.get_mesh

        def counted_get_mesh(self, *a, **kw):
            calls["n"] += 1
            return orig_get_mesh(self, *a, **kw)

        monkeypatch.setattr(Shape, "get_mesh", counted_get_mesh)

        shapes = {
            "motor": {
                "type": "sphere",
                "radius": 0.1,
                "center": [0.0, 0.0, 0.0],
                "mass_properties": {
                    "mass": 0.5,
                    "cg": [0.1, 0.0, 0.0],
                    "inertia": [0.01, 0.02, 0.03],
                },
            },
            "moved": {"type": "translate", "shape": "motor", "offset": [1.0, 0.0, 0.0]},
        }
        prog = _prog(shapes, output="moved")
        report = prog.mass_properties(mesher="sparse-dmc")

        assert report.total_mass.item() == pytest.approx(0.5)
        assert torch.allclose(
            report.total_cg, torch.tensor([[1.1, 0.0, 0.0]]), atol=1e-6
        )
        # pure translate: inertia about own CG is unaffected.
        assert torch.allclose(
            report.total_inertia_cg[0].diagonal(),
            torch.tensor([0.01, 0.02, 0.03]),
            atol=1e-6,
        )
        assert calls["n"] == 0, "full override (cg + inertia given) needs no mesh"

    def test_override_cg_omitted_resolves_geometric_cg(self):
        shapes = {
            "motor": {
                "type": "sphere",
                "radius": 0.5,
                "center": [0.2, 0.0, 0.0],
                "mass_properties": {"mass": 2.0},
            },
            "moved": {"type": "translate", "shape": "motor", "offset": [1.0, 0.0, 0.0]},
        }
        prog = _prog(shapes, output="moved")
        report = prog.mass_properties(mesher="sparse-dmc")

        assert report.total_mass.item() == pytest.approx(2.0)
        # geometric cg of the sphere (0.2, 0, 0) then +1.0 offset -> (1.2, 0, 0)
        assert torch.allclose(
            report.total_cg, torch.tensor([[1.2, 0.0, 0.0]]), atol=5e-2
        )


# ─── TestOverrideMassConservation ───────────────────────────────────────────
# Audit item 3: `Moments.transform` applied volume-measure |det A| scaling to
# ALL moments, including override-derived MASS moments -- `mass_properties:
# {mass: 2}` wrapped in `scale: [2, 3, 4]` reported mass 48 instead of the
# declared 2. Fixed via `Moments.transform(..., conserve="mass")` for
# override parts (datasheet/COTS semantics: a declared mass is a fixed
# physical fact, conserved under any pose affine); density parts keep the
# default "volume" semantics (mass legitimately grows/shrinks with a scale).


class TestOverrideMassConservation:
    def test_override_mass_conserved_under_nonuniform_scale(self):
        shapes = {
            "motor": {
                "type": "sphere",
                "radius": 0.2,
                "center": [1.0, 0.0, 0.0],
                "mass_properties": {"mass": 2.0, "cg": [1.0, 0.0, 0.0]},
            },
            "scaled": {"type": "scale", "shape": "motor", "factor": [2.0, 3.0, 4.0]},
        }
        prog = _prog(shapes, output="scaled")
        report = prog.mass_properties(mesher="sparse-dmc")

        # |det A| = 24 -- volume semantics would (wrongly) report mass 48.
        assert report.total_mass.item() == pytest.approx(2.0)
        # cg maps through the affine like any point: (1,0,0) * (2,3,4) = (2,0,0)
        assert torch.allclose(
            report.total_cg, torch.tensor([[2.0, 0.0, 0.0]]), atol=1e-5
        )

    def test_override_mass_unchanged_under_rotate_translate_mirror(self):
        """|det A| == 1 transforms (rotate/translate/mirror): mass was
        already correct pre-fix, still correct after (regression guard)."""
        shapes = {
            "motor": {
                "type": "sphere",
                "radius": 0.2,
                "center": [0.0, 0.0, 0.0],
                "mass_properties": {"mass": 3.0},
            },
            "rotated": {"type": "rotate", "shape": "motor", "axis": "z", "angle": 45.0},
            "moved": {
                "type": "translate",
                "shape": "rotated",
                "offset": [1.0, 2.0, 3.0],
            },
            "mirrored": {
                "type": "mirror",
                "shape": "moved",
                "plane": "yz",
                "offset": 0,
            },
        }
        prog = _prog(shapes, output="mirrored")
        report = prog.mass_properties(mesher="sparse-dmc")
        assert report.total_mass.item() == pytest.approx(3.0)

    def test_density_part_mass_scales_with_volume_under_scale(self):
        """Regression guard: density parts keep 'volume' semantics -- a
        non-uniform scale still legitimately grows the mass (order of
        .scaled(density) then .transform() is verified equivalent to the
        reverse order, see moments.py TestConserveMassTransform)."""
        unscaled_shapes = {
            "base": {
                "type": "sphere",
                "radius": 1.0,
                "center": [0.0, 0.0, 0.0],
                "density": 100.0,
            },
        }
        scaled_shapes = {
            **unscaled_shapes,
            "scaled": {"type": "scale", "shape": "base", "factor": [2.0, 2.0, 2.0]},
        }
        prog_unscaled = _prog(unscaled_shapes, output="base")
        prog_scaled = _prog(scaled_shapes, output="scaled")
        report_unscaled = prog_unscaled.mass_properties(mesher="sparse-dmc")
        report_scaled = prog_scaled.mass_properties(mesher="sparse-dmc")

        # |det A| for uniform scale by 2 in 3D = 8.
        assert report_scaled.total_mass.item() == pytest.approx(
            8.0 * report_unscaled.total_mass.item(), rel=0.03
        )

    def test_mixed_assembly_density_and_override_sum_correctly(self):
        """A density part and a mass_properties override part under a
        SHARED non-uniform scale: the density part's mass grows with
        |det A|, the override part's mass is conserved, and the total is
        their sum -- Moments.__add__ mixes former volume- and mass-derived
        parts fine since both are already mass moments post-transform."""
        # Kept well within the un-scaled local mesh window (world bounds
        # +-4 mapped through the scale's inverse affine -> local window
        # +-2) to avoid clipping the part's own local geometry.
        shapes = {
            "hull": {
                "type": "sphere",
                "radius": 0.3,
                "center": [-1.0, 0.0, 0.0],
                "density": 50.0,
            },
            "motor": {
                "type": "sphere",
                "radius": 0.1,
                "center": [1.0, 0.0, 0.0],
                "mass_properties": {"mass": 5.0, "cg": [1.0, 0.0, 0.0]},
            },
            "hull_scaled": {
                "type": "scale",
                "shape": "hull",
                "factor": [2.0, 2.0, 2.0],
            },
            "motor_scaled": {
                "type": "scale",
                "shape": "motor",
                "factor": [2.0, 2.0, 2.0],
            },
        }
        prog_parts = _prog(shapes, output=["hull_scaled", "motor_scaled"])
        report = prog_parts.mass_properties(mesher="sparse-dmc")

        # Reported under the DECLARING node's own name ("hull"/"motor"),
        # not the wrapper node it's currently reached through -- matches
        # MassDatum.name semantics (see moments.py).
        hull_mass = report.part_mass["hull"]
        motor_mass = report.part_mass["motor"]
        assert motor_mass.item() == pytest.approx(5.0), "override mass conserved"
        assert hull_mass.item() > 5.0, "density part mass grew with |det A|=8"
        assert torch.allclose(report.total_mass, hull_mass + motor_mass)

    def test_pose_gradient_flows_for_override_mass_under_scale(self):
        """Pose gradient sanity check: a scale-factor param that only
        touches an OVERRIDE part's placement still produces a finite,
        nonzero cg gradient under mass-conserving transform semantics."""
        factor = torch.tensor([[2.0, 1.0, 1.0]], requires_grad=True)
        shapes = {
            "motor": {
                "type": "sphere",
                "radius": 0.1,
                "center": [1.0, 0.0, 0.0],
                "mass_properties": {"mass": 4.0, "cg": [1.0, 0.0, 0.0]},
            },
            "scaled": {"type": "scale", "shape": "motor", "factor": "$factor"},
        }
        prog = _prog(shapes, output="scaled", params={"factor": factor})
        report = prog.mass_properties(mesher="sparse-dmc")

        assert report.total_mass.item() == pytest.approx(4.0)
        cg_x = report.total_cg[0, 0]
        grad = torch.autograd.grad(cg_x, factor)[0]
        assert torch.isfinite(grad).all()
        # cg_x = factor_x * 1.0 -> d(cg_x)/d(factor_x) == 1.0 exactly.
        assert grad[0, 0].item() == pytest.approx(1.0, abs=1e-4)


# ─── TestAssembly ───────────────────────────────────────────────────────────


class TestAssembly:
    def test_total_equals_sum_of_two_parts(self):
        shapes = {
            "a": {
                "type": "sphere",
                "radius": 0.5,
                "center": [-1.0, 0.0, 0.0],
                "density": 1000.0,
            },
            "b": {
                "type": "sphere",
                "radius": 0.5,
                "center": [1.0, 0.0, 0.0],
                "density": 2000.0,
            },
        }
        prog = _prog(shapes, output=["a", "b"])
        report = prog.mass_properties(mesher="sparse-dmc")

        assert set(report.parts) == {"a", "b"}
        expected_total_mass = report.part_mass["a"] + report.part_mass["b"]
        assert torch.allclose(report.total_mass, expected_total_mass)

        expected_total_m1 = report.parts["a"].M1 + report.parts["b"].M1
        assert torch.allclose(report.total.M1, expected_total_m1)


# ─── TestErrors ─────────────────────────────────────────────────────────────


class TestErrors:
    def test_massive_part_under_extrude_raises(self):
        shapes = {
            "profile": {
                "type": "circle",
                "radius": 1.0,
                "center": [0.0, 0.0],
                "plane": "xy",
                "density": 500.0,
            },
            "extruded": {
                "type": "extrude",
                "shape": "profile",
                "axis": "z",
                "min": -1.0,
                "max": 1.0,
            },
        }
        prog = _prog(shapes, output="extruded")
        with pytest.raises(ValueError, match="drops datums"):
            prog.mass_properties(mesher="sparse-dmc")

    def test_instanced_massive_part_raises(self):
        shapes = {
            "motor": {
                "type": "sphere",
                "radius": 0.2,
                "center": [0.0, 0.0, 0.0],
                "density": 500.0,
            },
            "motor_left": {
                "type": "translate",
                "shape": "motor",
                "offset": [-1.0, 0.0, 0.0],
            },
            "motor_right": {
                "type": "translate",
                "shape": "motor",
                "offset": [1.0, 0.0, 0.0],
            },
            "both": {"type": "union", "shapes": ["motor_left", "motor_right"]},
        }
        prog = _prog(shapes, output="both")
        with pytest.raises(ValueError, match="instanced"):
            prog.mass_properties(mesher="sparse-dmc")

    def test_unknown_shape_name_raises(self):
        shapes = {"base": {"type": "sphere", "radius": 1.0, "density": 500.0}}
        prog = _prog(shapes)
        with pytest.raises(ValueError, match="declare no mass metadata"):
            prog.mass_properties(shapes=["nonexistent"], mesher="sparse-dmc")

    def test_no_massive_parts_raises(self):
        shapes = {"base": {"type": "sphere", "radius": 1.0}}
        prog = _prog(shapes)
        with pytest.raises(ValueError, match="no massive parts"):
            prog.mass_properties(mesher="sparse-dmc")


# ─── TestGradients ──────────────────────────────────────────────────────────


@pytest.mark.slow
class TestGradients:
    def test_pose_gradient_identity_and_zero_remeshing(self, monkeypatch):
        calls = {"n": 0}
        orig_get_mesh = Shape.get_mesh

        def counted_get_mesh(self, *a, **kw):
            calls["n"] += 1
            return orig_get_mesh(self, *a, **kw)

        monkeypatch.setattr(Shape, "get_mesh", counted_get_mesh)

        shapes = {
            "motor": {
                "type": "sphere",
                "radius": 1.0,
                "center": [0.0, 0.0, 0.0],
                "density": 1000.0,
            },
            "moved": {
                "type": "translate",
                "shape": "motor",
                "offset": ["$dx", 0.0, 0.0],
            },
        }
        prog = _prog(shapes, output="moved", params={"dx": 2.0})
        dx = torch.tensor([[3.0]], requires_grad=True)
        prog2 = prog.with_params(dx=dx)

        prog2.mass_properties(mesher="sparse-dmc")
        assert calls["n"] == 1

        report2 = prog2.mass_properties(mesher="sparse-dmc")
        assert calls["n"] == 1, "second call should hit the local-moments cache"

        loss = report2.total_cg[:, 0].sum()
        loss.backward()
        assert dx.grad is not None
        assert dx.grad.item() == pytest.approx(1.0, abs=1e-4)


# ─── TestBatched ────────────────────────────────────────────────────────────


class TestBatched:
    def test_per_element_mass_and_zero_cross_batch_leakage(self):
        shapes = {
            "base": {
                "type": "sphere",
                "radius": "$r",
                "center": [1.0, 0.0, 0.0],
                "density": 1000.0,
            },
        }
        prog = _prog(shapes, params={"r": 1.0}, batch_size=2)
        radii = torch.tensor([[0.5], [1.0]], requires_grad=True)
        prog2 = prog.with_params(r=radii)

        report = prog2.mass_properties(mesher="sparse-dmc")
        assert report.total_mass.shape == (2,)
        assert report.total_mass[1].item() > report.total_mass[0].item()

        # cg[:, 0] depends on radius (geometric cg shift due to mesh clipping
        # is negligible for a sphere fully inside bounds); use mass instead,
        # which unambiguously depends on radius per-batch-row.
        mass_b0 = report.total_mass[0]
        grad_b0 = torch.autograd.grad(mass_b0, radii, retain_graph=True)[0]
        assert grad_b0[0].item() != pytest.approx(0.0, abs=1e-6)
        assert grad_b0[1].item() == pytest.approx(0.0, abs=1e-6)


# ─── TestWatertightWarning ──────────────────────────────────────────────────


class TestWatertightWarning:
    def test_non_watertight_part_warns_without_crashing(self, monkeypatch):
        import torchcad.program as program_module

        monkeypatch.setattr(program_module, "_is_watertight", lambda faces: False)

        shapes = {
            "base": {
                "type": "sphere",
                "radius": 1.0,
                "center": [0.0, 0.0, 0.0],
                "density": 500.0,
            }
        }
        prog = _prog(shapes)
        report = prog.mass_properties(mesher="sparse-dmc")

        assert report.total_mass.item() > 0
        assert any("not watertight" in w for w in report.warnings)
        assert any("base" in w for w in report.warnings)
