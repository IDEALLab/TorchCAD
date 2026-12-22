"""Tests for validate_shapes() config validation."""

import warnings
from pathlib import Path

import pytest
import torch

from torchcad.loader import OrphanShapeWarning, load_yaml, validate_shapes
from torchcad.program import CADProgram

# ---------------------------------------------------------------------------
# Per-node schema tests
# ---------------------------------------------------------------------------


def test_reject_translate_with_angle():
    """translate with 'angle' key is rejected."""
    config = {
        "shapes": {
            "s": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "t": {"type": "translate", "shape": "s", "offset": [1, 0, 0], "angle": 45},
        },
        "output": "t",
    }
    with pytest.raises(ValueError, match="unexpected key.*angle"):
        validate_shapes(config)


def test_reject_sphere_with_offset():
    """sphere with 'offset' key is rejected."""
    config = {
        "shapes": {
            "s": {
                "type": "sphere",
                "radius": 1.0,
                "center": [0, 0, 0],
                "offset": [1, 0, 0],
            }
        },
        "output": "s",
    }
    with pytest.raises(ValueError, match="unexpected key.*offset"):
        validate_shapes(config)


def test_reject_rotate_with_offset():
    """rotate with 'offset' key is rejected."""
    config = {
        "shapes": {
            "s": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "r": {
                "type": "rotate",
                "shape": "s",
                "axis": "z",
                "angle": 45,
                "offset": [1, 0, 0],
            },
        },
        "output": "r",
    }
    with pytest.raises(ValueError, match="unexpected key.*offset"):
        validate_shapes(config)


def test_reject_union_with_k():
    """non-smooth union with 'k' key is rejected."""
    config = {
        "shapes": {
            "a": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "b": {"type": "sphere", "radius": 1.0, "center": [1, 0, 0]},
            "u": {"type": "union", "shapes": ["a", "b"], "k": 5.0},
        },
        "output": "u",
    }
    with pytest.raises(ValueError, match="unexpected key.*k"):
        validate_shapes(config)


def test_accept_valid_translate():
    """Valid translate config passes."""
    config = {
        "shapes": {
            "s": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "t": {"type": "translate", "shape": "s", "offset": [1, 0, 0]},
        },
        "output": "t",
    }
    validate_shapes(config)  # Should not raise


def test_accept_valid_blend_union():
    """Valid blend_union config passes."""
    config = {
        "shapes": {
            "a": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "b": {"type": "sphere", "radius": 1.0, "center": [1, 0, 0]},
            "su": {
                "type": "blend_union",
                "kind": "exp",
                "shapes": ["a", "b"],
                "k": 5.0,
            },
        },
        "output": "su",
    }
    validate_shapes(config)  # Should not raise


# ---------------------------------------------------------------------------
# Structural child tests
# ---------------------------------------------------------------------------


def test_reject_translate_missing_shape():
    """translate without 'shape' key is rejected."""
    config = {
        "shapes": {"t": {"type": "translate", "offset": [1, 0, 0]}},
        "output": "t",
    }
    with pytest.raises(ValueError, match="requires 'shape'"):
        validate_shapes(config)


def test_reject_union_one_child():
    """union with only 1 child is rejected."""
    config = {
        "shapes": {
            "a": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "u": {"type": "union", "shapes": ["a"]},
        },
        "output": "u",
    }
    with pytest.raises(ValueError, match="requires at least 2"):
        validate_shapes(config)


def test_reject_shape_ref_to_nonexistent():
    """Reference to nonexistent shape is rejected."""
    config = {
        "shapes": {
            "t": {"type": "translate", "shape": "ghost", "offset": [1, 0, 0]},
        },
        "output": "t",
    }
    with pytest.raises(ValueError, match="ghost.*not found"):
        validate_shapes(config)


# ---------------------------------------------------------------------------
# Orphan shape tests
# ---------------------------------------------------------------------------


def test_reject_orphan_shape():
    """Shape defined but not reachable from output only warns."""
    config = {
        "shapes": {
            "used": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "orphan": {"type": "box", "size": [1, 1, 1], "center": [0, 0, 0]},
        },
        "output": "used",
    }
    with pytest.warns(OrphanShapeWarning, match="[Oo]rphan.*orphan"):
        validate_shapes(config)


def test_orphan_shape_program_loads_and_evaluates():
    """A program with an orphan shape loads, warns and evaluates the output."""
    config = {
        "bounds": {
            "x": [-2, 2],
            "y": [-2, 2],
            "z": [-2, 2],
            "resolution": 16,
            "batch_size": 1,
        },
        "shapes": {
            "used": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "orphan": {"type": "box", "size": [1, 1, 1], "center": [0, 0, 0]},
        },
        "output": "used",
    }
    with pytest.warns(OrphanShapeWarning, match="orphan"):
        prog = CADProgram(config, {})
    sdf = prog(torch.zeros(1, 3))
    assert torch.allclose(sdf, torch.tensor([[-1.0]]), atol=1e-5)


def test_accept_all_shapes_reachable():
    """All shapes used transitively passes."""
    config = {
        "shapes": {
            "a": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "b": {"type": "box", "size": [1, 1, 1], "center": [0, 0, 0]},
            "u": {"type": "union", "shapes": ["a", "b"]},
        },
        "output": "u",
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error", OrphanShapeWarning)
        validate_shapes(config)


# ---------------------------------------------------------------------------
# Skip-validation tests
# ---------------------------------------------------------------------------


def test_skip_validation_for_neural():
    """neural3d shapes skip schema check."""
    config = {
        "shapes": {"n": {"type": "neural3d", "path": "./model", "custom_param": 5}},
        "output": "n",
    }
    validate_shapes(config)  # Should not raise


# ---------------------------------------------------------------------------
# Orphan params (defined but never referenced)
# ---------------------------------------------------------------------------


def test_reject_orphan_params():
    """All params that no shape references are named in the error."""
    config = {
        "params": {"used": 1.0, "a": 2.0, "b": 3.0},
        "shapes": {"s": {"type": "sphere", "radius": "$used", "center": [0, 0, 0]}},
        "output": "s",
    }
    with pytest.raises(ValueError, match="defined but never referenced: 'a', 'b'"):
        validate_shapes(config)


def test_param_used_multiple_times_ok():
    """A param used in several shapes is not an orphan."""
    config = {
        "params": {"r": 1.0},
        "shapes": {
            "s1": {"type": "sphere", "radius": "$r", "center": [0, 0, 0]},
            "s2": {"type": "sphere", "radius": "$r", "center": [2, 0, 0]},
            "u": {"type": "union", "shapes": ["s1", "s2"]},
        },
        "output": "u",
    }
    validate_shapes(config)  # Should not raise


def test_param_used_only_in_path_ok():
    """A param referenced only in the paths: section is not an orphan."""
    config = {
        "params": {"pz": 0.5},
        "shapes": {"s": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}},
        "paths": {
            "lift": {
                "type": "bezier",
                "shape": "s",
                "p1": [0, 0, "$pz"],
                "p2": [0, 0, 0.3],
                "p3": [0, 0, 0.6],
            }
        },
        "output": "s",
    }
    validate_shapes(config)  # Should not raise


# ---------------------------------------------------------------------------
# Regression: all test programs and examples pass validation
# ---------------------------------------------------------------------------

_ROOT = Path(__file__).parents[2]
_ALL_YAMLS = [
    path
    for folder in ("tests/programs", "examples")
    for path in sorted((_ROOT / folder).rglob("*.yaml"))
]


@pytest.mark.parametrize("yaml_path", _ALL_YAMLS, ids=lambda p: p.name)
def test_existing_yaml_passes_validation(yaml_path):
    """All test programs and examples must pass validate_shapes."""
    config = load_yaml(yaml_path)
    validate_shapes(config)  # Should not raise
