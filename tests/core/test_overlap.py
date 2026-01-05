"""Tests for CADProgram.overlap_volume() — AABB fast path and SDF fallback."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import math

import pytest
import torch

from torchcad import CADProgram


def _make_prog(shapes_yaml: dict, output="result") -> CADProgram:
    """Build a CADProgram from an inline config dict."""
    config = {
        "bounds": {
            "x": [-5.0, 5.0],
            "y": [-5.0, 5.0],
            "z": [-5.0, 5.0],
            "resolution": 16,
            "batch_size": 1,
        },
        "shapes": shapes_yaml,
        "output": output,
    }
    params = config.get("params", {})
    return CADProgram(config, params)


# ============================================================================
# AABB overlap — basic cases
# ============================================================================


class TestAABBOverlap:
    """Core AABB overlap tests (fast path)."""

    def test_no_overlap(self):
        """Two separated boxes -> 0.0."""
        shapes = {
            "a": {"type": "box", "size": [1, 1, 1], "center": [-2, 0, 0]},
            "b": {"type": "box", "size": [1, 1, 1], "center": [2, 0, 0]},
            "result": {"type": "union", "shapes": ["a", "b"]},
        }
        prog = _make_prog(shapes)
        result = prog.overlap_volume("a", "b")
        assert result.value.shape == (1,)
        assert torch.isclose(result.value, torch.tensor([0.0]), atol=1e-7)
        assert torch.isclose(result.uncertainty, torch.tensor([0.0]), atol=1e-7)

    def test_full_containment(self):
        """Small box inside big box -> small box volume."""
        shapes = {
            "big": {"type": "box", "size": [4, 4, 4], "center": [0, 0, 0]},
            "small": {"type": "box", "size": [1, 1, 1], "center": [0, 0, 0]},
            "result": {"type": "union", "shapes": ["big", "small"]},
        }
        prog = _make_prog(shapes)
        result = prog.overlap_volume("big", "small")
        assert torch.isclose(result.value, torch.tensor([1.0]), atol=1e-6)
        assert torch.isclose(result.uncertainty, torch.tensor([0.0]), atol=1e-7)

    def test_partial_overlap(self):
        """Boxes overlap in a known region."""
        # Box A: center (0,0,0) size (2,2,2) -> [-1,1] x [-1,1] x [-1,1]
        # Box B: center (1,0,0) size (2,2,2) -> [0,2] x [-1,1] x [-1,1]
        # Intersection: [0,1] x [-1,1] x [-1,1] = 1 * 2 * 2 = 4
        shapes = {
            "a": {"type": "box", "size": [2, 2, 2], "center": [0, 0, 0]},
            "b": {"type": "box", "size": [2, 2, 2], "center": [1, 0, 0]},
            "result": {"type": "union", "shapes": ["a", "b"]},
        }
        prog = _make_prog(shapes)
        result = prog.overlap_volume("a", "b")
        assert torch.isclose(result.value, torch.tensor([4.0]), atol=1e-6)

    def test_touching_faces(self):
        """Boxes share a face -> zero volume."""
        shapes = {
            "a": {"type": "box", "size": [2, 2, 2], "center": [0, 0, 0]},
            "b": {"type": "box", "size": [2, 2, 2], "center": [2, 0, 0]},
            "result": {"type": "union", "shapes": ["a", "b"]},
        }
        prog = _make_prog(shapes)
        result = prog.overlap_volume("a", "b")
        assert torch.isclose(result.value, torch.tensor([0.0]), atol=1e-7)

    def test_box_sharp(self):
        """box_sharp type also uses AABB fast path."""
        shapes = {
            "a": {"type": "box_sharp", "size": [2, 2, 2], "center": [0, 0, 0]},
            "b": {"type": "box_sharp", "size": [2, 2, 2], "center": [1, 0, 0]},
            "result": {"type": "union", "shapes": ["a", "b"]},
        }
        prog = _make_prog(shapes)
        result = prog.overlap_volume("a", "b")
        assert torch.isclose(result.value, torch.tensor([4.0]), atol=1e-6)


# ============================================================================
# Translated boxes
# ============================================================================


class TestTranslatedBoxes:
    """Boxes wrapped in translate should still use AABB fast path."""

    def test_translated_box(self):
        """Box wrapped in translate is still axis-aligned."""
        shapes = {
            "raw_a": {"type": "box", "size": [2, 2, 2], "center": [0, 0, 0]},
            "a": {"type": "translate", "shape": "raw_a", "offset": [0.5, 0, 0]},
            "b": {"type": "box", "size": [2, 2, 2], "center": [0, 0, 0]},
            "result": {"type": "union", "shapes": ["a", "b"]},
        }
        prog = _make_prog(shapes)
        result = prog.overlap_volume("a", "b")
        # A: [-0.5, 1.5] x [-1,1] x [-1,1]
        # B: [-1, 1] x [-1,1] x [-1,1]
        # Intersection: [-0.5, 1] x [-1,1] x [-1,1] = 1.5 * 2 * 2 = 6.0
        assert torch.isclose(result.value, torch.tensor([6.0]), atol=1e-5)

    def test_double_translate(self):
        """Nested translates accumulate offset."""
        shapes = {
            "raw": {"type": "box", "size": [1, 1, 1], "center": [0, 0, 0]},
            "t1": {"type": "translate", "shape": "raw", "offset": [1, 0, 0]},
            "t2": {"type": "translate", "shape": "t1", "offset": [1, 0, 0]},
            "other": {"type": "box", "size": [1, 1, 1], "center": [0, 0, 0]},
            "result": {"type": "union", "shapes": ["t2", "other"]},
        }
        prog = _make_prog(shapes)
        result = prog.overlap_volume("t2", "other")
        assert torch.isclose(result.value, torch.tensor([0.0]), atol=1e-7)


# ============================================================================
# Batched + differentiable (AABB path)
# ============================================================================


class TestBatchedAndDifferentiable:
    """Batched and autograd tests via AABB fast path."""

    def test_batched(self):
        """B > 1 via with_params on parameterized box."""
        config = {
            "bounds": {
                "x": [-5.0, 5.0],
                "y": [-5.0, 5.0],
                "z": [-5.0, 5.0],
                "resolution": 16,
                "batch_size": 1,
            },
            "params": {"cx": 0.0},
            "shapes": {
                "a": {"type": "box", "size": [2, 2, 2], "center": ["$cx", 0, 0]},
                "b": {"type": "box", "size": [2, 2, 2], "center": [0, 0, 0]},
                "result": {"type": "union", "shapes": ["a", "b"]},
            },
            "output": "result",
        }
        prog = CADProgram(config, config["params"])
        prog2 = prog.with_params(cx=torch.tensor([[-3.0], [0.0], [0.5]]))
        result = prog2.overlap_volume("a", "b")
        assert result.value.shape == (3,)
        # cx=-3 -> no overlap
        assert torch.isclose(result.value[0], torch.tensor(0.0), atol=1e-7)
        # cx=0 -> full overlap = 8.0
        assert torch.isclose(result.value[1], torch.tensor(8.0), atol=1e-5)
        # cx=0.5 -> 6.0
        assert torch.isclose(result.value[2], torch.tensor(6.0), atol=1e-5)

    def test_differentiable(self):
        """torch.autograd.grad through AABB overlap succeeds."""
        config = {
            "bounds": {
                "x": [-5.0, 5.0],
                "y": [-5.0, 5.0],
                "z": [-5.0, 5.0],
                "resolution": 16,
                "batch_size": 1,
            },
            "params": {"cx": 0.5},
            "shapes": {
                "a": {"type": "box", "size": [2, 2, 2], "center": ["$cx", 0, 0]},
                "b": {"type": "box", "size": [2, 2, 2], "center": [0, 0, 0]},
                "result": {"type": "union", "shapes": ["a", "b"]},
            },
            "output": "result",
        }
        prog = CADProgram(config, config["params"])
        cx = torch.tensor([[0.5]], requires_grad=True)
        prog2 = prog.with_params(cx=cx)
        result = prog2.overlap_volume("a", "b")
        grad = torch.autograd.grad(result.value, cx)[0]
        # Moving cx rightward (positive) decreases overlap -> negative gradient
        assert grad.item() < 0


# ============================================================================
# SDF fallback — shapes that aren't unrotated boxes
# ============================================================================


class TestSDFPath:
    """Non-box shapes now work via SDF hierarchical evaluation."""

    def test_sphere_pair(self):
        """Two equal spheres: SDF path matches lens formula."""
        shapes = {
            "a": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "b": {"type": "sphere", "radius": 1.0, "center": [1, 0, 0]},
            "result": {"type": "union", "shapes": ["a", "b"]},
        }
        prog = _make_prog(shapes)
        result = prog.overlap_volume("a", "b", base_res=8, levels=5)
        # Lens formula: V = pi*(r1+r2-d)^2*(d^2+2d(r1+r2)-3(r1-r2)^2) / (12d)
        # r1=r2=1, d=1: V = pi*1^2*(1+4-0)/12 = 5*pi/12 = 1.3090
        expected = 5 * math.pi / 12
        assert result.value.shape == (1,)
        assert torch.isclose(result.value, torch.tensor([expected]), rtol=0.02), (
            f"Got {result.value.item():.4f}, expected {expected:.4f}"
        )

    def test_rotated_box(self):
        """Rotated box overlap now works via SDF path."""
        shapes = {
            "raw": {"type": "box", "size": [1, 1, 1], "center": [0, 0, 0]},
            "a": {"type": "rotate", "shape": "raw", "axis": "z", "angle": 45},
            "b": {"type": "box", "size": [1, 1, 1], "center": [0.5, 0, 0]},
            "result": {"type": "union", "shapes": ["a", "b"]},
        }
        prog = _make_prog(shapes)
        result = prog.overlap_volume("a", "b", base_res=8, levels=5)
        # Overlap should be positive but less than either box volume (1.0)
        assert result.value.item() > 0
        assert result.value.item() < 1.0

    def test_union_shape(self):
        """Union shape overlap works via SDF path."""
        shapes = {
            "a": {"type": "box", "size": [1, 1, 1], "center": [0, 0, 0]},
            "b": {"type": "box", "size": [1, 1, 1], "center": [1, 0, 0]},
            "result": {"type": "union", "shapes": ["a", "b"]},
        }
        prog = _make_prog(shapes)
        # Overlap a single box with the union (which includes it)
        # Use tight bounds for better accuracy with small shapes
        tight_bounds = {"x": [-1.5, 2.0], "y": [-1.5, 1.5], "z": [-1.5, 1.5]}
        result = prog.overlap_volume(
            "a", "result", bounds=tight_bounds, base_res=8, levels=5
        )
        # Union contains all of box A, so overlap ~ volume of A = 1.0
        # Wider tolerance: box SDF has rounded corners + union seam
        assert torch.isclose(result.value, torch.tensor([1.0]), rtol=0.05)

    def test_mixed_box_sphere(self):
        """Box-sphere overlap works via SDF path."""
        shapes = {
            "a": {"type": "box", "size": [1, 1, 1], "center": [0, 0, 0]},
            "b": {"type": "sphere", "radius": 1.0, "center": [0.5, 0, 0]},
            "result": {"type": "union", "shapes": ["a", "b"]},
        }
        prog = _make_prog(shapes)
        result = prog.overlap_volume("a", "b", base_res=8, levels=5)
        # Overlap should be positive
        assert result.value.item() > 0


# ============================================================================
# Error handling
# ============================================================================


class TestErrors:
    """ValueError for unknown shape names."""

    def test_unknown_shape_name(self):
        shapes = {
            "a": {"type": "box", "size": [1, 1, 1], "center": [0, 0, 0]},
            "b": {"type": "box", "size": [1, 1, 1], "center": [1, 0, 0]},
            "result": {"type": "union", "shapes": ["a", "b"]},
        }
        prog = _make_prog(shapes)
        with pytest.raises(ValueError, match="not found"):
            prog.overlap_volume("a", "nonexistent")
