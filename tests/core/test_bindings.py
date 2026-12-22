"""Tests for YAML bindings: _extract_binding_params, _eval_binding_derived,
_validate_bindings, and CADProgram.with_bindings().
"""

from pathlib import Path

import pytest
import torch

from torchcad.loader import (
    _eval_binding_derived,
    _extract_binding_params,
    _validate_bindings,
    validate_shapes,
)
from torchcad.program import CADProgram

YAML_PATH = (
    Path(__file__).resolve().parents[2]
    / "tests"
    / "programs"
    / "core"
    / "yaml"
    / "bindings_test.yaml"
)


# ---------------------------------------------------------------------------
# Helper to build a minimal valid config with bindings
# ---------------------------------------------------------------------------


def _cfg(bindings=None, params=None, shapes=None, output="s"):
    """Build a minimal config dict with optional bindings."""
    cfg = {
        "bounds": {
            "x": [-3, 3],
            "y": [-3, 3],
            "z": [-3, 3],
            "resolution": 64,
            "batch_size": 1,
        },
        "params": params or {},
        "shapes": shapes
        or {
            "s": {"type": "sphere", "radius": "$r", "center": [0, 0, 0]},
        },
        "output": output,
    }
    if bindings is not None:
        cfg["bindings"] = bindings
    return cfg


# ---------------------------------------------------------------------------
# 1. Load + validate
# ---------------------------------------------------------------------------


class TestLoadAndValidate:
    def test_yaml_loads_with_bindings(self):
        """YAML with bindings loads, bound params extracted into prog.params."""
        prog = CADProgram.load_from_yaml(YAML_PATH)
        assert "width" in prog.params
        assert "height" in prog.params
        assert "depth" in prog.params
        assert prog.params["width"] == 2.0
        assert prog.params["height"] == 1.5
        assert prog.params["depth"] == 1.0

    def test_binding_defaults_include_derived(self):
        """Derived params are auto-computed from scalar defaults at load."""
        prog = CADProgram.load_from_yaml(YAML_PATH)
        assert prog.params["half_width"] == pytest.approx(1.0)  # 2.0 / 2
        assert prog.params["aspect"] == pytest.approx(0.75)  # 1.5 / 2.0

    def test_unbound_param_preserved(self):
        """Params not in bindings remain in prog.params."""
        prog = CADProgram.load_from_yaml(YAML_PATH)
        assert "unbound_z" in prog.params
        assert prog.params["unbound_z"] == 0.0


# ---------------------------------------------------------------------------
# 2-4. with_bindings basic / derived / batched
# ---------------------------------------------------------------------------


class TestWithBindings:
    def test_basic_column_mapping(self):
        """Tensor columns map to correct params."""
        prog = CADProgram.load_from_yaml(YAML_PATH)
        z = torch.tensor([[4.0, 3.0, 2.0]])  # [1, 3]
        prog2 = prog.with_bindings(test_vae=z)
        # Width=4, Height=3, Depth=2
        assert isinstance(prog2.params["width"], torch.Tensor)
        assert prog2.params["width"].item() == pytest.approx(4.0)
        assert prog2.params["height"].item() == pytest.approx(3.0)
        assert prog2.params["depth"].item() == pytest.approx(2.0)

    def test_derived_computed(self):
        """Derived expressions computed correctly from tensor values."""
        prog = CADProgram.load_from_yaml(YAML_PATH)
        z = torch.tensor([[6.0, 3.0, 1.0]])  # [1, 3]
        prog2 = prog.with_bindings(test_vae=z)
        assert prog2.params["half_width"].item() == pytest.approx(3.0)  # 6/2
        assert prog2.params["aspect"].item() == pytest.approx(0.5)  # 3/6

    def test_batched(self):
        """[B, K] tensor -> batched CADProgram with correct batch_size."""
        prog = CADProgram.load_from_yaml(YAML_PATH)
        B = 4
        z = torch.rand(B, 3) + 0.5  # avoid zero sizes
        prog2 = prog.with_bindings(test_vae=z)
        assert prog2.batch_size == B
        # Verify shape builds and evaluates with batched params
        prog2._build_shapes()
        pts = torch.zeros(1, 3)
        sdf = prog2._shape(pts)
        assert sdf.shape[0] == B


# ---------------------------------------------------------------------------
# 5-6. Standalone viz / derived defaults on load
# ---------------------------------------------------------------------------


class TestStandaloneDefaults:
    def test_standalone_viz_works(self):
        """No with_bindings() call -> defaults + derived work for SDF eval."""
        prog = CADProgram.load_from_yaml(YAML_PATH)
        prog._build_shapes()
        pts = torch.zeros(1, 3)
        sdf = prog._shape(pts)
        assert sdf.shape == (1, 1)  # batch_size=1

    def test_derived_defaults_on_load(self):
        """Derived params auto-computed from scalar defaults at load time."""
        prog = CADProgram.load_from_yaml(YAML_PATH)
        assert prog.params["half_width"] == pytest.approx(1.0)
        assert prog.params["aspect"] == pytest.approx(0.75)


# ---------------------------------------------------------------------------
# 7. Partial bindings
# ---------------------------------------------------------------------------


class TestPartialBindings:
    def test_partial_binding_uses_defaults(self):
        """Config with two bindings: only one provided, other uses defaults."""
        cfg = _cfg(
            bindings={
                "bind_a": {
                    "shape": ["B", 2],
                    "map": {0: {"r": 1.0}, 1: {"cx": 0.0}},
                },
                "bind_b": {
                    "shape": ["B", 1],
                    "map": {0: {"cy": 0.5}},
                },
            },
            shapes={
                "s": {"type": "sphere", "radius": "$r", "center": ["$cx", "$cy", 0]},
            },
        )
        prog = CADProgram(
            cfg,
            {
                **_extract_binding_params(cfg),
                **dict(_eval_binding_derived(cfg, _extract_binding_params(cfg))),
            },
        )
        # Only provide bind_a
        z = torch.tensor([[2.0, 1.0]])
        prog2 = prog.with_bindings(bind_a=z)
        assert prog2.params["r"].item() == pytest.approx(2.0)
        assert prog2.params["cx"].item() == pytest.approx(1.0)
        # cy should still be 0.5 (default from bind_b)
        assert prog2.params["cy"] == 0.5


# ---------------------------------------------------------------------------
# 8-9. Error cases
# ---------------------------------------------------------------------------


class TestErrors:
    def test_shape_mismatch_raises(self):
        """Wrong tensor shape raises ValueError."""
        prog = CADProgram.load_from_yaml(YAML_PATH)
        z = torch.tensor([[1.0, 2.0]])  # [1, 2] but expects [B, 3]
        with pytest.raises(ValueError, match=r"expects shape \[B, 3\]"):
            prog.with_bindings(test_vae=z)

    def test_wrong_ndim_raises(self):
        """1-D tensor raises ValueError."""
        prog = CADProgram.load_from_yaml(YAML_PATH)
        z = torch.tensor([1.0, 2.0, 3.0])  # 1-D
        with pytest.raises(ValueError, match=r"expects shape \[B, 3\]"):
            prog.with_bindings(test_vae=z)

    def test_undeclared_binding_raises(self):
        """Passing tensor name not in YAML raises KeyError."""
        prog = CADProgram.load_from_yaml(YAML_PATH)
        z = torch.tensor([[1.0, 2.0, 3.0]])
        with pytest.raises(KeyError, match="not_a_binding"):
            prog.with_bindings(not_a_binding=z)


# ---------------------------------------------------------------------------
# 10. Validation errors
# ---------------------------------------------------------------------------


class TestValidation:
    def test_missing_shape_field(self):
        cfg = _cfg(bindings={"b": {"map": {0: {"r": 1.0}}}})
        with pytest.raises(ValueError, match="missing required 'shape'"):
            _validate_bindings(cfg)

    def test_bad_shape_format(self):
        cfg = _cfg(bindings={"b": {"shape": [3], "map": {0: {"r": 1.0}}}})
        with pytest.raises(ValueError, match="shape must be"):
            _validate_bindings(cfg)

    def test_shape_not_B_prefix(self):
        cfg = _cfg(bindings={"b": {"shape": ["X", 3], "map": {0: {"r": 1.0}}}})
        with pytest.raises(ValueError, match="shape must be"):
            _validate_bindings(cfg)

    def test_column_out_of_range(self):
        cfg = _cfg(bindings={"b": {"shape": ["B", 2], "map": {5: {"r": 1.0}}}})
        with pytest.raises(ValueError, match="out of range"):
            _validate_bindings(cfg)

    def test_bad_map_entry_format(self):
        cfg = _cfg(bindings={"b": {"shape": ["B", 2], "map": {0: "bad"}}})
        with pytest.raises(ValueError, match="single-entry dict"):
            _validate_bindings(cfg)

    def test_multi_key_map_entry(self):
        cfg = _cfg(bindings={"b": {"shape": ["B", 2], "map": {0: {"a": 1, "b": 2}}}})
        with pytest.raises(ValueError, match="single-entry dict"):
            _validate_bindings(cfg)

    def test_derived_not_string(self):
        cfg = _cfg(
            bindings={
                "b": {
                    "shape": ["B", 1],
                    "map": {0: {"r": 1.0}},
                    "derived": {"d": 42},
                }
            }
        )
        with pytest.raises(TypeError, match="string expression"):
            _validate_bindings(cfg)

    def test_duplicate_param_map_derived(self):
        cfg = _cfg(
            bindings={
                "b": {
                    "shape": ["B", 1],
                    "map": {0: {"r": 1.0}},
                    "derived": {"r": "$r * 2"},
                }
            }
        )
        with pytest.raises(ValueError, match="duplicate param 'r'"):
            _validate_bindings(cfg)

    def test_overlap_with_top_params(self):
        cfg = _cfg(
            params={"r": 1.0},
            bindings={"b": {"shape": ["B", 1], "map": {0: {"r": 2.0}}}},
            shapes={"s": {"type": "sphere", "radius": "$r", "center": [0, 0, 0]}},
        )
        with pytest.raises(ValueError, match="also appear in top-level"):
            _validate_bindings(cfg)


# ---------------------------------------------------------------------------
# 11. Derived ordering
# ---------------------------------------------------------------------------


class TestDerivedOrdering:
    def test_derived_references_earlier_derived(self):
        """Derived B references derived A (evaluated in order)."""
        cfg = _cfg(
            bindings={
                "b": {
                    "shape": ["B", 1],
                    "map": {0: {"r": 2.0}},
                    "derived": {
                        "double_r": "$r * 2",
                        "quad_r": "$double_r * 2",
                    },
                },
            },
            shapes={
                "s": {"type": "sphere", "radius": "$quad_r", "center": [0, 0, 0]},
            },
        )
        params = _extract_binding_params(cfg)
        params = _eval_binding_derived(cfg, params)
        assert params["double_r"] == pytest.approx(4.0)
        assert params["quad_r"] == pytest.approx(8.0)

    def test_derived_ordering_with_tensors(self):
        """Derived chaining works with tensor values too."""
        cfg = _cfg(
            bindings={
                "b": {
                    "shape": ["B", 1],
                    "map": {0: {"r": 2.0}},
                    "derived": {
                        "double_r": "$r * 2",
                        "quad_r": "$double_r * 2",
                    },
                },
            },
            shapes={
                "s": {"type": "sphere", "radius": "$quad_r", "center": [0, 0, 0]},
            },
        )
        params = _extract_binding_params(cfg)
        params = _eval_binding_derived(cfg, params)
        prog = CADProgram(cfg, params)
        z = torch.tensor([[3.0]])  # r=3
        prog2 = prog.with_bindings(b=z)
        assert prog2.params["double_r"].item() == pytest.approx(6.0)
        assert prog2.params["quad_r"].item() == pytest.approx(12.0)


# ---------------------------------------------------------------------------
# 12. Orphan params
# ---------------------------------------------------------------------------


class TestOrphanParams:
    def test_binding_derived_param_not_flagged_as_orphan(self):
        """Param only used in derived expression should not be flagged."""
        cfg = _cfg(
            bindings={
                "b": {
                    "shape": ["B", 1],
                    "map": {0: {"r": 1.0}},
                    "derived": {"diameter": "$r * 2"},
                },
            },
            shapes={
                "s": {"type": "sphere", "radius": "$diameter", "center": [0, 0, 0]},
            },
        )
        # Should not raise
        validate_shapes(cfg)

    def test_binding_map_param_not_flagged_as_orphan(self):
        """Map param referenced only in shapes should not be flagged."""
        cfg = _cfg(
            bindings={
                "b": {
                    "shape": ["B", 1],
                    "map": {0: {"r": 1.0}},
                },
            },
            shapes={
                "s": {"type": "sphere", "radius": "$r", "center": [0, 0, 0]},
            },
        )
        validate_shapes(cfg)


# ---------------------------------------------------------------------------
# 13. Vector range bindings
# ---------------------------------------------------------------------------


class TestRangeBindings:
    def test_range_extraction(self):
        """Range key '0:3' extracts [B, 3] slice from tensor."""
        cfg = _cfg(
            bindings={
                "b": {
                    "shape": ["B", 6],
                    "map": {
                        "0:3": {"size": [1.0, 1.0, 1.0]},
                        "3:6": {"pos": [0.0, 0.0, 0.0]},
                    },
                },
            },
            shapes={
                "s": {"type": "box", "size": "$size", "center": "$pos"},
            },
        )
        params = _extract_binding_params(cfg)
        params = _eval_binding_derived(cfg, params)
        prog = CADProgram(cfg, params)
        z = torch.tensor([[2.0, 3.0, 4.0, 0.1, 0.2, 0.3]])  # [1, 6]
        prog2 = prog.with_bindings(b=z)
        assert prog2.params["size"].shape == (1, 3)
        assert prog2.params["pos"].shape == (1, 3)
        assert torch.allclose(prog2.params["size"], torch.tensor([[2.0, 3.0, 4.0]]))
        assert torch.allclose(prog2.params["pos"], torch.tensor([[0.1, 0.2, 0.3]]))

    def test_range_defaults(self):
        """Range binding defaults are extracted as lists."""
        cfg = _cfg(
            bindings={
                "b": {
                    "shape": ["B", 3],
                    "map": {"0:3": {"size": [0.5, 0.3, 0.3]}},
                },
            },
            shapes={
                "s": {"type": "box", "size": "$size", "center": [0, 0, 0]},
            },
        )
        params = _extract_binding_params(cfg)
        assert params["size"] == [0.5, 0.3, 0.3]

    def test_range_batched(self):
        """Range bindings work with batched tensors."""
        cfg = _cfg(
            bindings={
                "b": {
                    "shape": ["B", 3],
                    "map": {"0:3": {"size": [1.0, 1.0, 1.0]}},
                },
            },
            shapes={
                "s": {"type": "box", "size": "$size", "center": [0, 0, 0]},
            },
        )
        params = _extract_binding_params(cfg)
        params = _eval_binding_derived(cfg, params)
        prog = CADProgram(cfg, params)
        B = 4
        z = torch.rand(B, 3) + 0.5
        prog2 = prog.with_bindings(b=z)
        assert prog2.params["size"].shape == (B, 3)
        assert prog2.batch_size == B

    def test_mixed_scalar_and_range(self):
        """Scalar and range entries coexist in the same binding map."""
        cfg = _cfg(
            bindings={
                "b": {
                    "shape": ["B", 4],
                    "map": {
                        0: {"r": 1.0},
                        "1:4": {"center": [0.0, 0.0, 0.0]},
                    },
                },
            },
            shapes={
                "s": {"type": "sphere", "radius": "$r", "center": "$center"},
            },
        )
        params = _extract_binding_params(cfg)
        params = _eval_binding_derived(cfg, params)
        prog = CADProgram(cfg, params)
        z = torch.tensor([[2.5, 1.0, 2.0, 3.0]])
        prog2 = prog.with_bindings(b=z)
        assert prog2.params["r"].item() == pytest.approx(2.5)
        assert prog2.params["center"].shape == (1, 3)
        assert torch.allclose(prog2.params["center"], torch.tensor([[1.0, 2.0, 3.0]]))

    def test_range_standalone_defaults_build(self):
        """Range defaults build shapes without with_bindings()."""
        cfg = _cfg(
            bindings={
                "b": {
                    "shape": ["B", 3],
                    "map": {"0:3": {"size": [2.0, 1.5, 1.0]}},
                },
            },
            shapes={
                "s": {"type": "box", "size": "$size", "center": [0, 0, 0]},
            },
        )
        params = _extract_binding_params(cfg)
        params = _eval_binding_derived(cfg, params)
        prog = CADProgram(cfg, params)
        prog._build_shapes()
        pts = torch.zeros(1, 3)
        sdf = prog._shape(pts)
        assert sdf.shape == (1, 1)

    def test_range_roundtrip_sdf(self):
        """Full round-trip: range binding -> with_bindings -> SDF eval."""
        cfg = _cfg(
            bindings={
                "b": {
                    "shape": ["B", 6],
                    "map": {
                        "0:3": {"size": [1.0, 1.0, 1.0]},
                        "3:6": {"pos": [0.0, 0.0, 0.0]},
                    },
                },
            },
            shapes={
                "s": {"type": "box", "size": "$size", "center": "$pos"},
            },
        )
        params = _extract_binding_params(cfg)
        params = _eval_binding_derived(cfg, params)
        prog = CADProgram(cfg, params)
        z = torch.tensor([[2.0, 2.0, 2.0, 0.0, 0.0, 0.0]])
        prog2 = prog.with_bindings(b=z)
        prog2._build_shapes()
        # Point at origin should be inside a 2x2x2 box centered at origin
        pts = torch.zeros(1, 3)
        sdf = prog2._shape(pts)
        assert sdf.item() < 0  # inside


# ---------------------------------------------------------------------------
# 14. Range binding validation errors
# ---------------------------------------------------------------------------


class TestRangeValidation:
    def test_range_out_of_bounds(self):
        """Range exceeding column count raises ValueError."""
        cfg = _cfg(
            bindings={
                "b": {
                    "shape": ["B", 3],
                    "map": {"0:5": {"x": [1, 2, 3, 4, 5]}},
                }
            }
        )
        with pytest.raises(ValueError, match="out of range"):
            _validate_bindings(cfg)

    def test_range_start_ge_end(self):
        """Range where start >= end raises ValueError."""
        cfg = _cfg(
            bindings={
                "b": {
                    "shape": ["B", 3],
                    "map": {"2:1": {"x": [1.0]}},
                }
            }
        )
        with pytest.raises(ValueError, match="out of range"):
            _validate_bindings(cfg)

    def test_range_default_wrong_length(self):
        """Default list length doesn't match range width."""
        cfg = _cfg(
            bindings={
                "b": {
                    "shape": ["B", 6],
                    "map": {"0:3": {"x": [1.0, 2.0]}},  # len 2 != 3
                }
            }
        )
        with pytest.raises(ValueError, match="doesn't match range width"):
            _validate_bindings(cfg)

    def test_range_default_not_list(self):
        """Range binding with scalar default raises ValueError."""
        cfg = _cfg(
            bindings={
                "b": {
                    "shape": ["B", 3],
                    "map": {"0:3": {"x": 1.0}},
                }
            }
        )
        with pytest.raises(ValueError, match="must be a list"):
            _validate_bindings(cfg)

    def test_range_overlap_with_scalar(self):
        """Range overlapping a scalar column index raises ValueError."""
        cfg = _cfg(
            bindings={
                "b": {
                    "shape": ["B", 4],
                    "map": {
                        1: {"r": 1.0},
                        "0:3": {"v": [1.0, 2.0, 3.0]},
                    },
                }
            }
        )
        with pytest.raises(ValueError, match="overlaps"):
            _validate_bindings(cfg)

    def test_range_overlap_with_range(self):
        """Two overlapping ranges raise ValueError."""
        cfg = _cfg(
            bindings={
                "b": {
                    "shape": ["B", 6],
                    "map": {
                        "0:4": {"a": [1.0, 2.0, 3.0, 4.0]},
                        "2:6": {"b": [1.0, 2.0, 3.0, 4.0]},
                    },
                }
            }
        )
        with pytest.raises(ValueError, match="overlaps"):
            _validate_bindings(cfg)

    def test_valid_range_passes_validation(self):
        """Well-formed range bindings pass validation."""
        cfg = _cfg(
            bindings={
                "b": {
                    "shape": ["B", 6],
                    "map": {
                        "0:3": {"size": [1.0, 1.0, 1.0]},
                        "3:6": {"pos": [0.0, 0.0, 0.0]},
                    },
                },
            },
            shapes={
                "s": {"type": "box", "size": "$size", "center": "$pos"},
            },
        )
        _validate_bindings(cfg)

    def test_mixed_scalar_range_passes_validation(self):
        """Mixed scalar + range entries with no overlap pass validation."""
        cfg = _cfg(
            bindings={
                "b": {
                    "shape": ["B", 4],
                    "map": {
                        0: {"r": 1.0},
                        "1:4": {"center": [0.0, 0.0, 0.0]},
                    },
                },
            },
            shapes={
                "s": {"type": "sphere", "radius": "$r", "center": "$center"},
            },
        )
        _validate_bindings(cfg)
