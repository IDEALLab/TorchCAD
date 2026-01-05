"""
Tests for strict batching utility functions.

Tests validate_tensor(), get_batch_size(), tensorify_shape_def(), and validate_batch_sizes().

Run with: python tests/test_utils_batched.py
"""

import sys
from pathlib import Path

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pytest
import torch

from torchcad.utils import (
    get_batch_size,
    tensorify_shape_def,
    validate_batch_sizes,
    validate_tensor,
)


class TestValidateTensor:
    """Test validate_tensor() function - strict validation, NO conversion."""

    def test_valid_tensor_passes(self):
        """Valid [B, K] tensor passes through unchanged."""
        x = torch.tensor([[1.0, 2.0, 3.0]])
        result = validate_tensor(x, vec_size=3, name="center")
        assert result is x  # Same object
        assert result.shape == (1, 3)

    def test_valid_batched_tensor_passes(self):
        """Valid [B, K] tensor with B > 1 passes through."""
        x = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        result = validate_tensor(x, vec_size=3, name="center")
        assert result is x
        assert result.shape == (2, 3)

    def test_valid_scalar_tensor_passes(self):
        """Valid [B, 1] scalar tensor passes through."""
        x = torch.tensor([[1.0]])
        result = validate_tensor(x, vec_size=1, name="radius")
        assert result is x
        assert result.shape == (1, 1)

    def test_rejects_python_float(self):
        """Python float raises TypeError."""
        with pytest.raises(TypeError, match="must be a Tensor"):
            validate_tensor(1.0, vec_size=1, name="radius")

    def test_rejects_python_list(self):
        """Python list raises TypeError."""
        with pytest.raises(TypeError, match="must be a Tensor"):
            validate_tensor([1, 2, 3], vec_size=3, name="center")

    def test_rejects_python_tuple(self):
        """Python tuple raises TypeError."""
        with pytest.raises(TypeError, match="must be a Tensor"):
            validate_tensor((1, 2, 3), vec_size=3, name="center")

    def test_rejects_1d_tensor(self):
        """1D tensor raises ValueError."""
        x = torch.tensor([1.0, 2.0, 3.0])  # [3] not [1, 3]
        with pytest.raises(ValueError, match="must be \\[B, 3\\] format"):
            validate_tensor(x, vec_size=3, name="center")

    def test_rejects_3d_tensor(self):
        """3D tensor raises ValueError."""
        x = torch.tensor([[[1.0, 2.0, 3.0]]])  # [1, 1, 3]
        with pytest.raises(ValueError, match="must be \\[B, 3\\] format"):
            validate_tensor(x, vec_size=3, name="center")

    def test_rejects_wrong_vec_size(self):
        """Tensor with wrong K dimension raises ValueError."""
        x = torch.tensor([[1.0, 2.0]])  # [1, 2] not [1, 3]
        with pytest.raises(ValueError, match="must have K=3"):
            validate_tensor(x, vec_size=3, name="center")

    def test_rejects_scalar_tensor(self):
        """0D scalar tensor raises ValueError."""
        x = torch.tensor(1.0)  # []
        with pytest.raises(ValueError, match="must be \\[B, 1\\] format"):
            validate_tensor(x, vec_size=1, name="radius")

    def test_error_includes_name(self):
        """Error message includes parameter name."""
        with pytest.raises(TypeError, match="my_param must be a Tensor"):
            validate_tensor(1.0, vec_size=1, name="my_param")


class TestGetBatchSize:
    """Test get_batch_size() function - strict batch matching."""

    def test_single_tensor(self):
        """Single tensor returns its batch size."""
        t = torch.tensor([[1.0, 2.0, 3.0]])
        assert get_batch_size(t) == 1

    def test_single_tensor_batched(self):
        """Single batched tensor returns B."""
        t = torch.tensor([[1.0], [2.0], [3.0]])
        assert get_batch_size(t) == 3

    def test_multiple_tensors_same_batch(self):
        """Multiple tensors with same batch size."""
        t1 = torch.tensor([[1.0]])
        t2 = torch.tensor([[1.0, 2.0, 3.0]])
        assert get_batch_size(t1, t2) == 1

    def test_multiple_tensors_batched(self):
        """Multiple batched tensors with matching sizes."""
        t1 = torch.tensor([[1.0], [2.0]])
        t2 = torch.tensor([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
        assert get_batch_size(t1, t2) == 2

    def test_shape_object(self):
        """Shape object returns its batch_size."""
        from torchcad.core import Shape

        def sdf_fn(p):
            return torch.zeros(3, p.shape[0])

        shape = Shape(sdf_fn, batch_size=3)
        assert get_batch_size(shape) == 3

    def test_mixed_tensor_and_shape(self):
        """Mix of tensors and shapes with matching batch sizes."""
        from torchcad.core import Shape

        def sdf_fn(p):
            return torch.zeros(2, p.shape[0])

        shape = Shape(sdf_fn, batch_size=2)
        tensor = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
        assert get_batch_size(tensor, shape) == 2

    def test_mismatch_raises(self):
        """Mismatched batch sizes raise ValueError."""
        t1 = torch.tensor([[1.0]])  # B=1
        t2 = torch.tensor([[1.0], [2.0]])  # B=2
        with pytest.raises(ValueError, match="Batch size mismatch"):
            get_batch_size(t1, t2)

    def test_mismatch_with_names(self):
        """Mismatch error includes parameter names."""
        t1 = torch.tensor([[1.0]])  # B=1
        t2 = torch.tensor([[1.0], [2.0]])  # B=2
        with pytest.raises(ValueError, match="radius=1.*center=2"):
            get_batch_size(t1, t2, names=["radius", "center"])

    def test_no_broadcasting(self):
        """B=1 does NOT broadcast to B=N (strict matching)."""
        t1 = torch.tensor([[1.0]])  # B=1
        t2 = torch.tensor([[1.0], [2.0], [3.0]])  # B=3
        with pytest.raises(ValueError, match="Batch size mismatch"):
            get_batch_size(t1, t2)

    def test_no_items_raises(self):
        """No items provided raises ValueError."""
        with pytest.raises(ValueError, match="No items provided"):
            get_batch_size()

    def test_shape_none_batch_size_raises(self):
        """Shape with batch_size=None raises ValueError."""
        from torchcad.core import Shape

        def sdf_fn(p):
            return torch.zeros(p.shape[0])

        shape = Shape(sdf_fn, batch_size=None)
        with pytest.raises(ValueError, match="batch_size=None"):
            get_batch_size(shape)


class TestTensorifyShapeDef:
    """Test tensorify_shape_def() - YAML conversion to tensors."""

    def test_scalar_to_tensor(self):
        """Scalar converts to [B, 1] tensor."""
        shape_def = {"type": "sphere", "radius": 1.0}
        result = tensorify_shape_def(shape_def, batch_size=1)
        assert isinstance(result["radius"], torch.Tensor)
        assert result["radius"].shape == (1, 1)
        assert result["radius"][0, 0].item() == 1.0

    def test_list_to_tensor(self):
        """List converts to [B, K] tensor."""
        shape_def = {"type": "sphere", "center": [1, 2, 3]}
        result = tensorify_shape_def(shape_def, batch_size=1)
        assert isinstance(result["center"], torch.Tensor)
        assert result["center"].shape == (1, 3)
        assert torch.allclose(result["center"], torch.tensor([[1.0, 2.0, 3.0]]))

    def test_batch_size_expansion(self):
        """Scalar expands to batch_size > 1."""
        shape_def = {"type": "sphere", "radius": 1.0}
        result = tensorify_shape_def(shape_def, batch_size=5)
        assert result["radius"].shape == (5, 1)
        assert torch.all(result["radius"] == 1.0)

    def test_list_batch_expansion(self):
        """List expands to batch_size > 1."""
        shape_def = {"type": "sphere", "center": [1, 2, 3]}
        result = tensorify_shape_def(shape_def, batch_size=3)
        assert result["center"].shape == (3, 3)
        # All rows should be [1, 2, 3]
        expected = torch.tensor([[1.0, 2.0, 3.0], [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]])
        assert torch.allclose(result["center"], expected)

    def test_tensor_passes_through(self):
        """Existing tensor passes through unchanged."""
        t = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
        shape_def = {"type": "sphere", "center": t}
        result = tensorify_shape_def(shape_def, batch_size=2)
        assert result["center"] is t

    def test_string_passes_through(self):
        """String values pass through unchanged."""
        shape_def = {"type": "box", "axis": "z", "plane": "xy"}
        result = tensorify_shape_def(shape_def, batch_size=1)
        assert result["axis"] == "z"
        assert result["plane"] == "xy"

    def test_special_keys_preserved(self):
        """Special keys (type, shape, shapes) pass through."""
        shape_def = {"type": "union", "shapes": ["a", "b"]}
        result = tensorify_shape_def(shape_def, batch_size=1)
        assert result["type"] == "union"
        assert result["shapes"] == ["a", "b"]

    def test_nested_not_converted(self):
        """Nested dicts are not converted (left as-is)."""
        shape_def = {"type": "test", "nested": {"a": 1, "b": 2}}
        result = tensorify_shape_def(shape_def, batch_size=1)
        assert result["nested"] == {"a": 1, "b": 2}


class TestValidateBatchSizes:
    """Test validate_batch_sizes() for boolean operations."""

    def test_single_shape(self):
        """Single shape returns its batch_size."""
        from torchcad.core import Shape

        def sdf_fn(p):
            return torch.zeros(1, p.shape[0])

        shape = Shape(sdf_fn, batch_size=1)
        batch_size = validate_batch_sizes([shape], "test_op")
        assert batch_size == 1

    def test_multiple_shapes_same_batch(self):
        """Multiple shapes with same batch_size."""
        from torchcad.core import Shape

        def sdf_fn(p):
            return torch.zeros(2, p.shape[0])

        shape1 = Shape(sdf_fn, batch_size=2)
        shape2 = Shape(sdf_fn, batch_size=2)
        batch_size = validate_batch_sizes([shape1, shape2], "test_op")
        assert batch_size == 2

    def test_shape_none_raises(self):
        """Shape with batch_size=None raises error."""
        from torchcad.core import Shape

        def sdf_fn(p):
            return torch.zeros(p.shape[0])

        shape = Shape(sdf_fn, batch_size=None)
        with pytest.raises(ValueError, match="batch_size=None"):
            validate_batch_sizes([shape], "test_op")

    def test_mismatch_raises(self):
        """Mismatched batch sizes raise error."""
        from torchcad.core import Shape

        def sdf_fn1(p):
            return torch.zeros(1, p.shape[0])

        def sdf_fn2(p):
            return torch.zeros(2, p.shape[0])

        shape1 = Shape(sdf_fn1, batch_size=1)
        shape2 = Shape(sdf_fn2, batch_size=2)
        with pytest.raises(ValueError, match="same batch size"):
            validate_batch_sizes([shape1, shape2], "test_op")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
