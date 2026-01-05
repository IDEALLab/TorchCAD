"""Tests for audit item 5: validation tightening.

(a) density/material combined with mass_properties: on one node -> ValueError,
    both at YAML load/validate time (loader._validate_mass_metadata) and as a
    Python-API/resolve-path safety net (CADProgram.mass_properties()).
(b) Double-count guard (USER DECISION: hard error) -- a massive node whose
    config subtree (its `shape`/`shapes` refs, recursively, including `ns.x`
    refs into imports) contains another massive node.

Classes:
    TestOverrideDensityConflict -- item 5(a): YAML validate + Python API.
    TestDoubleCountGuard        -- item 5(b): union+child, disjoint siblings
                                    (fine), massive parent over a massive
                                    import.
"""

from pathlib import Path

import pytest

from torchcad import CADProgram
from torchcad.loader import validate_shapes


def _bounds(resolution=32, batch_size=1, half_extent=3.0):
    return {
        "x": [-half_extent, half_extent],
        "y": [-half_extent, half_extent],
        "z": [-half_extent, half_extent],
        "resolution": resolution,
        "batch_size": batch_size,
    }


def _config(shapes, output, **bounds_kwargs):
    return {
        "name": "mass_validation_test",
        "bounds": _bounds(**bounds_kwargs),
        "shapes": shapes,
        "output": output,
    }


# ─── TestOverrideDensityConflict (item 5a) ────────────────────────────────────


class TestOverrideDensityConflict:
    def test_yaml_validate_shapes_rejects_density_plus_override(self):
        shapes = {
            "base": {
                "type": "sphere",
                "radius": 1.0,
                "density": 100.0,
                "mass_properties": {"mass": 0.5},
            }
        }
        with pytest.raises(
            ValueError, match="replaces density-based measurement|REPLACES"
        ):
            validate_shapes(_config(shapes, output="base"))

    def test_yaml_validate_shapes_rejects_material_plus_override(self):
        shapes = {
            "base": {
                "type": "sphere",
                "radius": 1.0,
                "material": "steel",
                "mass_properties": {"mass": 0.5},
            }
        }
        with pytest.raises(ValueError, match="REPLACES"):
            validate_shapes(_config(shapes, output="base"))

    def test_cadprogram_construction_rejects_conflict(self):
        # CADProgram.__init__ -> validate_config -> validate_shapes always
        # runs, so the conflict is caught before mass_properties() is even
        # reachable -- exercising the YAML-validation path AND confirming
        # the Python API (direct CADProgram(config, params) construction,
        # no YAML file) is not a bypass.
        shapes = {
            "base": {
                "type": "sphere",
                "radius": 1.0,
                "density": 100.0,
                "mass_properties": {"mass": 0.5},
            }
        }
        with pytest.raises(ValueError, match="REPLACES"):
            CADProgram(_config(shapes, output="base"), {})

    def test_mass_properties_safety_net_rejects_conflict_bypassing_validate(self):
        # Defense-in-depth: mutate config['shapes'] in place AFTER
        # construction (bypassing validate_shapes, which only runs once at
        # __init__) to simulate a caller that skipped validation.
        shapes = {"base": {"type": "sphere", "radius": 1.0, "density": 100.0}}
        prog = CADProgram(_config(shapes, output="base"), {})
        prog.config["shapes"]["base"]["mass_properties"] = {"mass": 0.5}
        with pytest.raises(ValueError, match="REPLACES"):
            prog.mass_properties(mesher="sparse-dmc")


# ─── TestDoubleCountGuard (item 5b) ────────────────────────────────────────────


class TestDoubleCountGuard:
    def test_union_and_child_both_dense_raises(self):
        shapes = {
            "motor": {
                "type": "sphere",
                "radius": 0.3,
                "center": [0.0, 0.0, 0.0],
                "density": 1000.0,
            },
            "esc": {
                "type": "sphere",
                "radius": 0.2,
                "center": [1.0, 0.0, 0.0],
                "density": 500.0,
            },
            "both": {"type": "union", "shapes": ["motor", "esc"], "density": 800.0},
        }
        prog = CADProgram(_config(shapes, output="both"), {})
        with pytest.raises(ValueError, match="double-counts"):
            prog.mass_properties(mesher="sparse-dmc")

    def test_disjoint_siblings_both_dense_is_fine(self):
        shapes = {
            "a": {
                "type": "sphere",
                "radius": 0.3,
                "center": [-2.0, 0.0, 0.0],
                "density": 1000.0,
            },
            "b": {
                "type": "sphere",
                "radius": 0.3,
                "center": [2.0, 0.0, 0.0],
                "density": 500.0,
            },
        }
        prog = CADProgram(_config(shapes, output=["a", "b"]), {})
        report = prog.mass_properties(mesher="sparse-dmc")
        assert set(report.parts) == {"a", "b"}
        assert report.total_mass.item() > 0

    def test_massive_parent_over_massive_import_raises(self, tmp_path: Path):
        sub_yaml = tmp_path / "motor.yaml"
        sub_yaml.write_text(
            """\
name: sub
bounds:
  x: [-2.0, 2.0]
  y: [-2.0, 2.0]
  z: [-2.0, 2.0]
  resolution: 32
  batch_size: 1
shapes:
  body:
    type: sphere
    radius: 0.3
    center: [0.0, 0.0, 0.0]
    density: 1000.0
output: body
"""
        )
        main_yaml = tmp_path / "main.yaml"
        main_yaml.write_text(
            """\
name: main
import:
  mot: motor.yaml
bounds:
  x: [-5.0, 5.0]
  y: [-5.0, 5.0]
  z: [-5.0, 5.0]
  resolution: 32
  batch_size: 1
shapes:
  wrapped:
    type: translate
    shape: mot.body
    offset: [1.0, 0.0, 0.0]
    density: 1200.0
output: wrapped
"""
        )
        prog = CADProgram.load_from_yaml(main_yaml)
        with pytest.raises(ValueError, match="double-counts"):
            prog.mass_properties(mesher="sparse-dmc")


def test_orphan_massive_shape_is_ignored():
    """A shape that output does not reach is skipped, density or not."""
    shapes = {
        "part": {
            "type": "sphere",
            "radius": 1.0,
            "center": [0, 0, 0],
            "density": 100.0,
        },
        "orphan": {
            "type": "sphere",
            "radius": 0.5,
            "center": [0, 0, 0],
            "density": 100.0,
        },
    }
    with pytest.warns(UserWarning, match="Orphan"):
        prog = CADProgram(_config(shapes, output="part"), {})
    report = prog.mass_properties()
    assert set(report.parts) == {"part"}
