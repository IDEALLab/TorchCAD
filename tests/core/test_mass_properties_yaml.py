"""
Tests for the `density:` / `material:` / `mass_properties:` per-shape YAML
keys (mass-properties Phase 2: YAML schema + loader).

Follows the `color:` precedent (see test_output_colors_render.py):
- validate_shapes() enforces schema/allowed-keys + explicit checks.
- CADProgram exposes config-level resolution as properties
  (shape_densities / mass_property_overrides), keyed by shape node name
  (NOT just output body names, since overrides can sit anywhere in the
  graph -- unlike color, which is only resolved for output bodies).
- _build_single_shape attaches `.density` / `.mass_override` to the built
  Shape object at the node where they're declared (own local frame).
"""

import os
import sys
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pytest
import torch

from torchcad import CADProgram
from torchcad.loader import validate_shapes
from torchcad.measure.moments import MassOverride


def _bounds():
    return {
        "x": [-2.0, 2.0],
        "y": [-2.0, 2.0],
        "z": [-2.0, 2.0],
        "resolution": 32,
        "batch_size": 1,
    }


def _config(shapes, output="base"):
    return {
        "name": "mass_properties_test",
        "bounds": _bounds(),
        "shapes": shapes,
        "output": output,
    }


# --- validation ---------------------------------------------------------


def test_density_key_accepted():
    shapes = {"base": {"type": "sphere", "radius": 1.0, "density": 2700.0}}
    validate_shapes(_config(shapes))  # should not raise


def test_material_key_accepted():
    shapes = {"base": {"type": "sphere", "radius": 1.0, "material": "steel"}}
    validate_shapes(_config(shapes))  # should not raise


def test_density_and_material_mutually_exclusive():
    shapes = {
        "base": {
            "type": "sphere",
            "radius": 1.0,
            "density": 100.0,
            "material": "steel",
        }
    }
    with pytest.raises(ValueError, match="mutually exclusive"):
        validate_shapes(_config(shapes))


def test_negative_density_rejected():
    shapes = {"base": {"type": "sphere", "radius": 1.0, "density": -1.0}}
    with pytest.raises(ValueError, match="must be > 0"):
        validate_shapes(_config(shapes))


def test_unknown_material_rejected():
    shapes = {"base": {"type": "sphere", "radius": 1.0, "material": "unobtainium"}}
    with pytest.raises(ValueError, match="Unknown material"):
        validate_shapes(_config(shapes))


def test_mass_properties_full_block_accepted():
    shapes = {
        "base": {
            "type": "sphere",
            "radius": 1.0,
            "mass_properties": {
                "mass": 0.5,
                "cg": [0.1, 0.0, 0.0],
                "inertia": [0.01, 0.01, 0.01],
            },
        }
    }
    validate_shapes(_config(shapes))  # should not raise


def test_mass_properties_mass_only_accepted():
    shapes = {
        "base": {"type": "sphere", "radius": 1.0, "mass_properties": {"mass": 0.5}}
    }
    validate_shapes(_config(shapes))  # should not raise


def test_mass_properties_unknown_subkey_rejected():
    shapes = {
        "base": {
            "type": "sphere",
            "radius": 1.0,
            "mass_properties": {"mass": 0.5, "bogus": 1},
        }
    }
    with pytest.raises(ValueError, match="unknown key"):
        validate_shapes(_config(shapes))


def test_mass_properties_3x3_inertia_accepted():
    shapes = {
        "base": {
            "type": "sphere",
            "radius": 1.0,
            "mass_properties": {
                "mass": 1.0,
                "inertia": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            },
        }
    }
    validate_shapes(_config(shapes))  # should not raise


def test_mass_properties_asymmetric_3x3_inertia_rejected():
    shapes = {
        "base": {
            "type": "sphere",
            "radius": 1.0,
            "mass_properties": {
                "mass": 1.0,
                "inertia": [[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            },
        }
    }
    with pytest.raises(ValueError, match="symmetric"):
        validate_shapes(_config(shapes))


def test_mass_metadata_valid_on_any_shape_node_not_just_output():
    # 'motor' is a nested node reached only through 'moved' (translate); the
    # metadata must still validate, same as it would on an output body.
    shapes = {
        "motor": {
            "type": "sphere",
            "radius": 0.1,
            "density": -5.0,  # invalid
        },
        "moved": {"type": "translate", "shape": "motor", "offset": [1.0, 0.0, 0.0]},
    }
    with pytest.raises(ValueError, match="must be > 0"):
        validate_shapes(_config(shapes, output="moved"))


# --- CADProgram resolution -----------------------------------------------


def test_shape_densities_property():
    shapes = {
        "a": {"type": "sphere", "radius": 1.0, "density": 100.0},
        "b": {"type": "sphere", "radius": 1.0, "material": "pla"},
        "c": {"type": "sphere", "radius": 1.0},
    }
    prog = CADProgram(_config(shapes, output=["a", "b", "c"]), {})
    densities = prog.shape_densities
    assert densities["a"] == 100.0
    assert densities["b"] == pytest.approx(1240.0)
    assert "c" not in densities


def test_mass_property_overrides_keyed_by_node_not_output_name():
    # 'motor' declares the override but is only reachable via 'moved'; the
    # dict must be keyed by the declaring node name 'motor', not 'moved'.
    shapes = {
        "motor": {
            "type": "sphere",
            "radius": 0.1,
            "mass_properties": {"mass": 0.05, "cg": [0.0, 0.0, 0.0]},
        },
        "moved": {"type": "translate", "shape": "motor", "offset": [1.0, 0.0, 0.0]},
    }
    prog = CADProgram(_config(shapes, output="moved"), {})
    overrides = prog.mass_property_overrides
    assert "motor" in overrides
    assert "moved" not in overrides
    override = overrides["motor"]
    assert isinstance(override, MassOverride)
    assert torch.allclose(override.mass, torch.tensor([0.05]))


def test_mass_property_overrides_empty_when_none_declared():
    shapes = {"base": {"type": "sphere", "radius": 1.0}}
    prog = CADProgram(_config(shapes), {})
    assert prog.mass_property_overrides == {}


# --- Shape attribute attachment (own local frame) -------------------------


def test_shape_density_attribute_on_declaring_node():
    shapes = {
        "base": {
            "type": "sphere",
            "radius": 1.0,
            "center": [0.0, 0.0, 0.0],
            "density": 500.0,
        }
    }
    prog = CADProgram(_config(shapes), {})
    shape = prog._build_single_shape("base", shapes)
    assert shape.density == 500.0
    assert shape.mass_override is None


def test_shape_mass_override_attribute_on_declaring_node():
    shapes = {
        "motor": {
            "type": "sphere",
            "radius": 0.1,
            "center": [0.0, 0.0, 0.0],
            "mass_properties": {"mass": 0.05},
        }
    }
    prog = CADProgram(_config(shapes, output="motor"), {})
    shape = prog._build_single_shape("motor", shapes)
    assert shape.mass_override is not None
    assert torch.allclose(shape.mass_override.mass, torch.tensor([0.05]))


def test_shape_metadata_does_not_ride_through_transform_wrapper():
    """A transform op builds a NEW Shape object; density/override attach only
    to the declaring node, not to the wrapper built on top of it (see the
    frame-recoverability note in torchcad.measure.moments).

    density and mass_properties are on SEPARATE nodes here (audit item 5a:
    combining both on ONE node is now a hard error -- see
    test_density_and_mass_properties_mutually_exclusive)."""
    shapes = {
        "motor": {
            "type": "sphere",
            "radius": 0.1,
            "center": [0.0, 0.0, 0.0],
            "density": 500.0,
        },
        "moved": {"type": "translate", "shape": "motor", "offset": [1.0, 0.0, 0.0]},
        "battery": {
            "type": "sphere",
            "radius": 0.1,
            "center": [0.0, 0.0, 0.0],
            "mass_properties": {"mass": 0.05},
        },
        "battery_moved": {
            "type": "translate",
            "shape": "battery",
            "offset": [1.0, 0.0, 0.0],
        },
    }
    prog = CADProgram(_config(shapes, output=["moved", "battery_moved"]), {})
    wrapper = prog._build_single_shape("moved", shapes)
    assert wrapper.density is None
    assert wrapper.mass_override is None
    leaf = prog._build_single_shape("motor", shapes)
    assert leaf.density == 500.0

    battery_wrapper = prog._build_single_shape("battery_moved", shapes)
    assert battery_wrapper.mass_override is None
    battery_leaf = prog._build_single_shape("battery", shapes)
    assert battery_leaf.mass_override is not None


def test_density_and_mass_properties_mutually_exclusive():
    """audit item 5a: combining density/material with mass_properties on the
    SAME node is a hard error (the override REPLACES density-based
    measurement)."""
    shapes = {
        "motor": {
            "type": "sphere",
            "radius": 0.1,
            "center": [0.0, 0.0, 0.0],
            "density": 500.0,
            "mass_properties": {"mass": 0.05},
        }
    }
    with pytest.raises(ValueError, match="REPLACES"):
        CADProgram(_config(shapes, output="motor"), {})


# --- geometry unaffected: density/material/mass_properties never reach the
#     shape factory as spurious kwargs -----------------------------------


def test_mesh_builds_with_density_and_material_present():
    shapes = {
        "a": {
            "type": "sphere",
            "radius": 1.0,
            "center": [0.0, 0.0, 0.0],
            "density": 500.0,
        },
        "b": {
            "type": "box",
            "size": [1.0, 1.0, 1.0],
            "center": [2.5, 0.0, 0.0],
            "material": "pla",
        },
        "c": {
            "type": "sphere",
            "radius": 0.3,
            "center": [-1.5, 1.0, 0.0],
            "mass_properties": {"mass": 0.02},
        },
    }
    prog = CADProgram(_config(shapes, output=["a", "b", "c"]), {})
    result = prog.mesh(mesher="octree")
    assert "a" in result and "b" in result and "c" in result


def test_example_yaml_style_assembly_loads():
    shapes = {
        "wing": {
            "type": "box",
            "size": [2.0, 0.2, 0.5],
            "center": [0.0, 0.0, 0.0],
            "material": "cfrp",
        },
        "motor": {
            "type": "sphere",
            "radius": 0.05,
            "mass_properties": {
                "mass": 0.08,
                "cg": [0.0, 0.0, 0.01],
                "inertia": [1e-6, 1e-6, 1.5e-6],
            },
        },
        "motor_mount": {
            "type": "translate",
            "shape": "motor",
            "offset": [0.9, 0.0, 0.0],
        },
    }
    prog = CADProgram(_config(shapes, output=["wing", "motor_mount"]), {})
    assert prog.shape_densities["wing"] == pytest.approx(1600.0)
    assert "motor" in prog.mass_property_overrides


# --- example YAML (mass-properties Phase 5) --------------------------------

EXAMPLE_YAML = (
    Path(__file__).resolve().parents[2]
    / "tests"
    / "programs"
    / "core"
    / "yaml"
    / "mass_properties.yaml"
)


def test_example_mass_properties_yaml_runs():
    prog = CADProgram.load_from_yaml(EXAMPLE_YAML)
    report = prog.mass_properties(mesher="sparse-dmc", resolution=48)
    assert set(report.parts) == {"fuselage", "payload", "motor"}
    assert report.total_mass.item() > 0
    assert report.warnings == []


def test_example_mass_properties_yaml_cg_shifts_with_pose_param():
    prog = CADProgram.load_from_yaml(EXAMPLE_YAML)
    report_a = prog.with_params(motor_x=0.2).mass_properties(
        mesher="sparse-dmc", resolution=48
    )
    report_b = prog.with_params(motor_x=1.3).mass_properties(
        mesher="sparse-dmc", resolution=48
    )
    cg_a = report_a.total_cg[0, 0].item()
    cg_b = report_b.total_cg[0, 0].item()
    assert cg_a != pytest.approx(cg_b)
    assert cg_b > cg_a
