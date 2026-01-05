"""Tests for assembly YAML import feature."""

import warnings
from pathlib import Path

import pytest
import torch

from torchcad.loader import (
    OrphanShapeWarning,
    load_yaml,
    validate_imports,
    validate_shapes,
)
from torchcad.program import CADProgram

FIXTURES = Path(__file__).parent / "fixtures"


# ── validate_imports ──────────────────────────────────────────────


class TestValidateImports:
    """Tests for validate_imports() in loader.py."""

    def test_no_import_section(self):
        """Config without import section passes validation."""
        config = {"bounds": _bounds(), "shapes": {}, "output": "x"}
        validate_imports(config)  # should not raise

    def test_valid_short_form(self):
        config = {"import": {"sph": "sphere.yaml", "box": "box.yaml"}}
        validate_imports(config)

    def test_valid_long_form(self):
        config = {
            "import": {
                "sph": {"file": "sphere.yaml", "params": {"r": 1.0}},
            }
        }
        validate_imports(config)

    def test_mixed_forms(self):
        config = {
            "import": {
                "sph": "sphere.yaml",
                "box": {"file": "box.yaml", "params": {"size": 2.0}},
            }
        }
        validate_imports(config)

    def test_import_not_dict_raises(self):
        config = {"import": ["sphere.yaml"]}
        with pytest.raises(TypeError, match="must be a dict"):
            validate_imports(config)

    def test_namespace_with_dot_raises(self):
        config = {"import": {"a.b": "sphere.yaml"}}
        with pytest.raises(ValueError, match="valid identifier without dots"):
            validate_imports(config)

    def test_namespace_not_identifier_raises(self):
        config = {"import": {"123bad": "sphere.yaml"}}
        with pytest.raises(ValueError, match="valid identifier without dots"):
            validate_imports(config)

    def test_dict_form_missing_file_raises(self):
        config = {"import": {"sph": {"params": {"r": 1.0}}}}
        with pytest.raises(ValueError, match="missing required 'file' key"):
            validate_imports(config)

    def test_invalid_spec_type_raises(self):
        config = {"import": {"sph": 42}}
        with pytest.raises(TypeError, match="must be a file path string or a dict"):
            validate_imports(config)


# ── validate_shapes with imports ──────────────────────────────────


class TestValidateShapesWithImports:
    """Tests that validate_shapes handles dot-notation refs from imports."""

    def test_dot_ref_in_shape(self):
        """shape: ns.name should pass when ns is in import."""
        config = {
            "import": {"sph": "sphere.yaml"},
            "bounds": _bounds(),
            "shapes": {
                "moved": {
                    "type": "translate",
                    "shape": "sph.ball",
                    "offset": [1, 0, 0],
                }
            },
            "output": "moved",
        }
        validate_shapes(config)  # should not raise

    def test_dot_ref_in_shapes_list(self):
        """shapes: [ns.a, ns.b] should pass when ns is in import."""
        config = {
            "import": {"a": "a.yaml", "b": "b.yaml"},
            "bounds": _bounds(),
            "shapes": {
                "combo": {
                    "type": "union",
                    "shapes": ["a.shape1", "b.shape2"],
                }
            },
            "output": "combo",
        }
        validate_shapes(config)

    def test_dot_ref_without_import_fails(self):
        """shape: ns.name should fail when ns is NOT in import."""
        config = {
            "bounds": _bounds(),
            "shapes": {
                "moved": {
                    "type": "translate",
                    "shape": "unknown.ball",
                    "offset": [1, 0, 0],
                }
            },
            "output": "moved",
        }
        with pytest.raises(ValueError, match="not found in shapes"):
            validate_shapes(config)

    def test_dict_output_validation(self):
        """Dict output form should pass validation."""
        config = {
            "import": {"sph": "sphere.yaml"},
            "bounds": _bounds(),
            "shapes": {},
            "output": {"my_sphere": "sph.ball"},
        }
        validate_shapes(config)

    def test_orphan_detection_with_imports(self):
        """Shapes used only by imported refs should not be orphans."""
        config = {
            "import": {"sph": "sphere.yaml"},
            "bounds": _bounds(),
            "shapes": {
                "local_box": {
                    "type": "box",
                    "size": [1, 1, 1],
                    "center": [0, 0, 0],
                },
                "combo": {
                    "type": "union",
                    "shapes": ["local_box", "sph.ball"],
                },
            },
            "output": "combo",
        }
        with warnings.catch_warnings():
            warnings.simplefilter("error", OrphanShapeWarning)
            validate_shapes(config)

    def test_true_orphan_still_caught(self):
        """Shapes not reachable from output should still be reported."""
        config = {
            "import": {"sph": "sphere.yaml"},
            "bounds": _bounds(),
            "shapes": {
                "orphan": {
                    "type": "sphere",
                    "radius": 1.0,
                    "center": [0, 0, 0],
                },
            },
            "output": "sph.ball",
        }
        with pytest.warns(OrphanShapeWarning, match="Orphan"):
            validate_shapes(config)


# ── CADProgram assembly loading ───────────────────────────────────


class TestAssemblyLoading:
    """Tests for loading assembly YAMLs via CADProgram."""

    def test_basic_assembly_list_output(self):
        """Import two files, list output."""
        prog = CADProgram.load_from_yaml(FIXTURES / "assembly_basic.yaml")
        assert prog.is_multi_body
        assert set(prog.body_names) == {"sph.ball", "box.cube"}

    def test_basic_assembly_builds_shapes(self):
        """Imported shapes can be built and evaluated."""
        prog = CADProgram.load_from_yaml(FIXTURES / "assembly_basic.yaml")
        prog._build_shapes()
        assert prog._shapes is not None
        assert "sph.ball" in prog._shapes
        assert "box.cube" in prog._shapes

    def test_dict_output(self):
        """Dict output gives clean export names."""
        prog = CADProgram.load_from_yaml(FIXTURES / "assembly_dict_output.yaml")
        assert prog.is_multi_body
        assert set(prog.body_names) == {"my_sphere", "my_box"}
        prog._build_shapes()
        assert "my_sphere" in prog._shapes
        assert "my_box" in prog._shapes

    def test_single_output(self):
        """Single string output with imported shape."""
        prog = CADProgram.load_from_yaml(FIXTURES / "assembly_single_output.yaml")
        assert not prog.is_multi_body
        prog._build_shapes()
        assert prog._shape is not None

    def test_assembly_with_local_ops(self):
        """Assembly can do operations on imported shapes."""
        prog = CADProgram.load_from_yaml(FIXTURES / "assembly_with_ops.yaml")
        prog._build_shapes()
        assert "result" in prog._shapes

    def test_multi_output_import(self):
        """Import a multi-output file, access all exported shapes."""
        prog = CADProgram.load_from_yaml(FIXTURES / "assembly_multi_import.yaml")
        prog._build_shapes()
        assert "parts.small_sphere" in prog._shapes
        assert "parts.big_box" in prog._shapes
        assert "parts.combined" in prog._shapes

    def test_param_override(self):
        """Long-form import with param overrides."""
        prog = CADProgram.load_from_yaml(FIXTURES / "assembly_param_override.yaml")
        prog._build_shapes()
        assert prog._shape is not None
        # The shape should have radius=2.0 (overridden from default 1.0)
        # Evaluate at a point at distance 1.5 from origin — should be inside (< 0)
        pts = torch.tensor([[[1.5, 0.0, 0.0]]])  # [1, 1, 3]
        sdf = prog._shape(pts)
        assert sdf.item() < 0, "Point at r=1.5 should be inside sphere of radius 2"


# ── SDF evaluation ────────────────────────────────────────────────


class TestAssemblySDF:
    """Tests that imported shapes produce correct SDF values."""

    def test_imported_sphere_sdf(self):
        """Imported sphere SDF matches standalone sphere."""
        # Load via assembly
        prog = CADProgram.load_from_yaml(FIXTURES / "assembly_single_output.yaml")
        prog._build_shapes()

        # Load standalone
        standalone = CADProgram.load_from_yaml(FIXTURES / "sub_sphere.yaml")
        standalone._build_shapes()

        # Compare SDF at same point
        pts = torch.tensor([[[0.5, 0.3, 0.1]]])  # [1, 1, 3]
        sdf_assembly = prog._shape(pts)
        sdf_standalone = standalone._shape(pts)
        assert torch.allclose(sdf_assembly, sdf_standalone, atol=1e-6)

    def test_dict_output_sdf_matches(self):
        """Dict output shapes have correct SDF."""
        prog = CADProgram.load_from_yaml(FIXTURES / "assembly_dict_output.yaml")
        prog._build_shapes()

        # Sphere at origin: SDF(0,0,0) should be -radius = -1.0
        pts = torch.tensor([[[0.0, 0.0, 0.0]]])
        sdf = prog._shapes["my_sphere"](pts)
        assert abs(sdf.item() - (-1.0)) < 1e-5

    def test_assembly_with_ops_sdf(self):
        """Translated imported shape has correct SDF."""
        prog = CADProgram.load_from_yaml(FIXTURES / "assembly_with_ops.yaml")
        prog._build_shapes()

        # The combo is union of (sphere translated to [2,0,0]) and box at origin
        # Point at [2,0,0] should be inside the translated sphere
        pts = torch.tensor([[[2.0, 0.0, 0.0]]])
        sdf = prog._shapes["result"](pts)
        assert sdf.item() < 0


# ── Batch size propagation ────────────────────────────────────────


class TestAssemblyBatchSize:
    """Tests that batch_size propagates from assembly to sub-programs."""

    def test_batch_size_overrides_subprogram(self):
        """Assembly batch_size=4 should work even though sub has batch_size=1."""
        config = load_yaml(FIXTURES / "assembly_basic.yaml")
        config["bounds"]["batch_size"] = 4
        params = config.get("params", {})
        prog = CADProgram(config, params, yaml_path=FIXTURES / "assembly_basic.yaml")
        prog._build_shapes()
        assert prog._shapes is not None

        # Evaluate with batch of 4
        pts = torch.randn(4, 10, 3)
        for name, shape in prog._shapes.items():
            sdf = shape(pts)
            assert sdf.shape == (4, 10), f"{name}: expected (4,10), got {sdf.shape}"


# ── Error cases ───────────────────────────────────────────────────


class TestAssemblyErrors:
    """Tests for assembly error handling."""

    def test_missing_file_raises(self):
        """Import referencing nonexistent file raises clear error."""
        config = {
            "import": {"sph": "nonexistent.yaml"},
            "bounds": _bounds(),
            "shapes": {},
            "output": "sph.ball",
        }
        prog = CADProgram(config, {}, yaml_path=FIXTURES / "dummy.yaml")
        with pytest.raises(ValueError, match="not found"):
            prog._build_shapes()

    def test_bad_ref_raises(self):
        """Referencing nonexistent shape from import raises error."""
        prog = CADProgram.load_from_yaml(FIXTURES / "assembly_single_output.yaml")
        # Manually modify output to bad ref
        prog.config["output"] = "sph.nonexistent"
        prog._shape = None
        prog._shapes = None
        with pytest.raises(ValueError, match="not found"):
            prog._build_shapes()


# ── Assembly bindings (auto-hoisted) ──────────────────────────────


class TestAssemblyBindings:
    """Tests for auto-hoisted bindings in assemblies."""

    def test_hoisted_bindings_visible(self):
        """Assembly retains sub-programs after build, enabling with_bindings."""
        prog = CADProgram.load_from_yaml(FIXTURES / "assembly_bindings.yaml")
        prog._build_shapes()
        assert "sph" in prog._sub_programs
        # Sub-program should have the sphere_ctrl binding
        sub_bindings = prog._sub_programs["sph"].config.get("bindings", {})
        assert "sphere_ctrl" in sub_bindings

    def test_with_bindings_changes_sdf(self):
        """SDF changes when binding tensor changes radius."""
        prog = CADProgram.load_from_yaml(FIXTURES / "assembly_bindings.yaml")
        prog._build_shapes()

        # Default: radius=1.0, center=[0,0,0]
        pts = torch.tensor([[[1.5, 0.0, 0.0]]])  # [1, 1, 3]
        sdf_default = prog._shape(pts)
        assert sdf_default.item() > 0, "r=1.5 outside sphere of radius 1"

        # Override: radius=2.0
        ctrl = torch.tensor([[2.0, 0.0]])  # [1, 2]: radius=2.0, cx=0.0
        prog2 = prog.with_bindings(**{"sph.sphere_ctrl": ctrl})
        prog2._build_shapes()
        sdf_big = prog2._shape(pts)
        assert sdf_big.item() < 0, "r=1.5 inside sphere of radius 2"

    def test_with_bindings_batched(self):
        """B>1 tensors propagate correctly through assembly bindings."""
        prog = CADProgram.load_from_yaml(FIXTURES / "assembly_bindings.yaml")
        prog._build_shapes()

        # B=4: different radii
        ctrl = torch.tensor(
            [
                [0.5, 0.0],
                [1.0, 0.0],
                [1.5, 0.0],
                [2.0, 0.0],
            ]
        )  # [4, 2]
        prog2 = prog.with_bindings(**{"sph.sphere_ctrl": ctrl})
        prog2._build_shapes()

        pts = torch.tensor([[[0.8, 0.0, 0.0]]]).expand(4, 1, 3)  # [4, 1, 3]
        sdf = prog2._shape(pts)
        assert sdf.shape == (4, 1)
        # r=0.5: outside (>0), r=1.0: inside (<0), r=1.5: inside, r=2.0: inside
        assert sdf[0, 0].item() > 0
        assert sdf[1, 0].item() < 0

    def test_with_bindings_unknown_ns_raises(self):
        """Error on unknown namespace in binding name."""
        prog = CADProgram.load_from_yaml(FIXTURES / "assembly_bindings.yaml")
        prog._build_shapes()

        ctrl = torch.tensor([[1.0, 0.0]])
        with pytest.raises(KeyError, match="not declared in YAML"):
            prog.with_bindings(**{"bad_ns.sphere_ctrl": ctrl})

    def test_with_bindings_unknown_binding_raises(self):
        """Error on unknown binding name within valid namespace."""
        prog = CADProgram.load_from_yaml(FIXTURES / "assembly_bindings.yaml")
        prog._build_shapes()

        ctrl = torch.tensor([[1.0, 0.0]])
        with pytest.raises(KeyError, match="not declared in YAML"):
            prog.with_bindings(**{"sph.nonexistent": ctrl})

    def test_with_params_namespaced(self):
        """assembly.with_params(sph.radius=2.0) propagates to sub-program."""
        prog = CADProgram.load_from_yaml(FIXTURES / "assembly_bindings.yaml")
        prog._build_shapes()

        prog2 = prog.with_params(**{"sph.radius": 2.0})
        prog2._build_shapes()

        pts = torch.tensor([[[1.5, 0.0, 0.0]]])
        sdf = prog2._shape(pts)
        assert sdf.item() < 0, "r=1.5 inside sphere of radius 2"

    def test_standalone_still_works(self):
        """sub_sphere_bindings.yaml works independently (not just in assembly)."""
        prog = CADProgram.load_from_yaml(FIXTURES / "sub_sphere_bindings.yaml")
        ctrl = torch.tensor([[2.0, 0.0]])
        prog2 = prog.with_bindings(sphere_ctrl=ctrl)
        prog2._build_shapes()

        pts = torch.tensor([[[1.5, 0.0, 0.0]]])
        sdf = prog2._shape(pts)
        assert sdf.item() < 0, "r=1.5 inside sphere of radius 2"

    def test_multiple_ns_bindings(self):
        """Two imports with bindings, both updated in one call."""
        # Build assembly with two sphere imports
        config = {
            "name": "multi_ns",
            "import": {
                "a": "sub_sphere_bindings.yaml",
                "b": "sub_sphere_bindings.yaml",
            },
            "bounds": _bounds(),
            "output": {"sphere_a": "a.ball", "sphere_b": "b.ball"},
        }
        prog = CADProgram(config, {}, yaml_path=FIXTURES / "dummy.yaml")
        prog._build_shapes()

        # Update both namespaces
        ctrl_a = torch.tensor([[2.0, 0.0]])
        ctrl_b = torch.tensor([[0.5, 0.0]])
        prog2 = prog.with_bindings(**{"a.sphere_ctrl": ctrl_a, "b.sphere_ctrl": ctrl_b})
        prog2._build_shapes()

        pts = torch.tensor([[[1.5, 0.0, 0.0]]])
        sdf_a = prog2._shapes["sphere_a"](pts)
        sdf_b = prog2._shapes["sphere_b"](pts)
        assert sdf_a.item() < 0, "r=1.5 inside sphere_a of radius 2"
        assert sdf_b.item() > 0, "r=1.5 outside sphere_b of radius 0.5"


# ── Helpers ───────────────────────────────────────────────────────


def _bounds() -> dict:
    return {
        "x": [-3.0, 3.0],
        "y": [-3.0, 3.0],
        "z": [-3.0, 3.0],
        "resolution": 32,
        "batch_size": 1,
    }
