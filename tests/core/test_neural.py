"""
Tests for neural SDF primitives.

These tests verify that neural3d and neural2d primitives work correctly,
including loading, evaluation, gradient flow, and CSG integration.
"""

import shutil
import tempfile
import warnings
from pathlib import Path

import pytest
import torch

import torchcad.stdlib.operations as ops
from torchcad.core import Shape
from torchcad.program import CADProgram
from torchcad.stdlib.neural_primitives import (
    _get_device,
    _inference_module_cache,
    _load_inference_module,
    neural2d,
    neural3d,
)
from torchcad.stdlib.operations import union

# =============================================================================
# Test Fixtures
# =============================================================================


@pytest.fixture
def examples_dir():
    """Return the path to the examples directory."""
    return Path(__file__).parent.parent.parent / "tests" / "programs" / "core"


@pytest.fixture
def neural_shape_dir(examples_dir):
    """Return the path to the neural3d_sphere example directory."""
    return examples_dir / "neural3d_sphere"


@pytest.fixture
def mock_2d_model_dir():
    """Create a temporary directory with a mock 2D neural model."""
    tmpdir = tempfile.mkdtemp()

    inference_code = """
import torch
import torch.nn as nn

METADATA = {
    "name": "mock_neural_circle",
    "version": "1.0.0",
    "dim": 2,
    "bounds": {
        "x": [-2.0, 2.0],
        "y": [-2.0, 2.0],
    },
    "input": {
        "points": {
            "shape": "[B, N, 2]",
            "range": [-2.0, 2.0],
        }
    },
    "output": {
        "sdf": {"shape": "[B, N]"}
    },
    "conditioning": {
        "radius": {
            "dim": 1,
            "required": True,
            "description": "Circle radius",
        }
    },
}

class MockCircleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, points, radius):
        return torch.norm(points, dim=-1) - radius + self.dummy * 0

_model = None

def load_model(device):
    global _model
    if _model is None:
        _model = MockCircleNet()
    _model = _model.to(device)
    _model.eval()
    return _model, METADATA

def forward(model, points, conditioning):
    radius = conditioning["radius"]
    B, N, _ = points.shape
    radius_expanded = radius.expand(B, N)
    return model(points, radius_expanded)
"""

    with open(Path(tmpdir) / "inference.py", "w") as f:
        f.write(inference_code)

    yield Path(tmpdir)

    # Cleanup
    shutil.rmtree(tmpdir)


@pytest.fixture(autouse=True)
def reset_csg_warning():
    """Reset the CSG warning flag before each test."""
    ops._neural_csg_warned = False
    yield
    ops._neural_csg_warned = False


@pytest.fixture(autouse=True)
def reset_inference_module_cache():
    """Keep inference module cache isolated across tests."""
    _inference_module_cache.clear()
    yield
    _inference_module_cache.clear()


# =============================================================================
# Device Selection Tests
# =============================================================================


class TestDeviceSelection:
    """Tests for automatic device selection."""

    def test_get_device_returns_valid_device(self):
        """Test that _get_device returns a valid torch device."""
        device = _get_device()
        assert isinstance(device, torch.device)
        assert device.type in ("cpu", "cuda", "mps")


# =============================================================================
# Neural3D Tests
# =============================================================================


class TestNeural3D:
    """Tests for neural3d primitive."""

    def test_basic_load_and_eval(self, neural_shape_dir):
        """Test loading a 3D neural model and evaluating at points."""
        shape = neural3d(
            path=".",
            batch_size=1,
            yaml_dir=neural_shape_dir,
            device=torch.device("cpu"),
            latent=torch.tensor([[0.0]]),  # Latent in [-1, 1]
        )

        assert isinstance(shape, Shape)
        assert shape.batch_size == 1
        assert shape.plane is None
        assert shape.is_neural is True

        # Evaluate at origin - should be negative (inside sphere)
        points = torch.zeros(1, 3)
        sdf = shape(points)
        assert sdf.shape == (1, 1)
        assert sdf[0, 0] < 0, f"Expected negative SDF at origin, got {sdf[0, 0]}"

    def test_sdf_values_correct(self, neural_shape_dir):
        """Test that SDF values have correct signs for known points."""
        shape = neural3d(
            path=".",
            batch_size=1,
            yaml_dir=neural_shape_dir,
            device=torch.device("cpu"),
            latent=torch.tensor([[0.0]]),  # Latent in [-1, 1]
        )

        # Test at several points
        points = torch.tensor(
            [
                [0.0, 0.0, 0.0],  # Origin: should be negative (inside)
                [1.5, 0.0, 0.0],  # Far outside bounds: should be positive
            ]
        )
        sdf = shape(points)

        assert sdf.shape == (1, 2)
        assert sdf[0, 0] < 0, "Origin should be inside (negative SDF)"
        assert sdf[0, 1] > 0, "Far point should be outside (positive SDF)"

    def test_batched_conditioning(self, neural_shape_dir):
        """Test with batched conditioning (multiple latent values)."""
        # Latent values in [-1, 1]: smaller latent = smaller sphere
        latents = torch.tensor([[-0.5], [0.0], [0.5]])  # [3, 1]

        shape = neural3d(
            path=".",
            batch_size=3,
            yaml_dir=neural_shape_dir,
            device=torch.device("cpu"),
            latent=latents,
        )

        assert shape.batch_size == 3

        # Evaluate at origin
        points = torch.zeros(1, 3)
        sdf = shape(points)

        assert sdf.shape == (3, 1)
        # All should be negative at origin (inside sphere)
        assert (sdf < 0).all(), f"Expected all negative at origin, got {sdf}"
        # Larger latent = larger sphere = more negative at origin
        assert sdf[0, 0] > sdf[2, 0], "Larger latent should give more negative SDF"

    def test_gradient_flow(self, neural_shape_dir):
        """Test that gradients flow through the neural SDF."""
        shape = neural3d(
            path=".",
            batch_size=1,
            yaml_dir=neural_shape_dir,
            device=torch.device("cpu"),
            latent=torch.tensor([[0.0]]),  # Latent in [-1, 1]
        )

        points = torch.randn(10, 3, requires_grad=True)
        sdf = shape(points)
        loss = sdf.sum()
        loss.backward()

        assert points.grad is not None
        assert not torch.all(points.grad == 0)

    def test_repr_shows_neural(self, neural_shape_dir):
        """Test that Shape repr shows neural=True."""
        shape = neural3d(
            path=".",
            batch_size=1,
            yaml_dir=neural_shape_dir,
            device=torch.device("cpu"),
            latent=torch.tensor([[0.0]]),  # Latent in [-1, 1]
        )

        repr_str = repr(shape)
        assert "neural=True" in repr_str


# =============================================================================
# Neural2D Tests
# =============================================================================


class TestNeural2D:
    """Tests for neural2d primitive."""

    def test_basic_load_and_eval(self, mock_2d_model_dir):
        """Test loading a 2D neural model and evaluating."""
        shape = neural2d(
            path=".",
            plane="xy",
            batch_size=1,
            yaml_dir=mock_2d_model_dir,
            device=torch.device("cpu"),
            radius=torch.tensor([[1.0]]),
        )

        assert isinstance(shape, Shape)
        assert shape.batch_size == 1
        assert shape.plane == "xy"
        assert shape.is_neural is True

        # Evaluate - 3D point, but only xy used
        points = torch.tensor([[0.0, 0.0, 5.0]])  # z ignored
        sdf = shape(points)
        assert sdf.shape == (1, 1)
        assert torch.isclose(sdf[0, 0], torch.tensor(-1.0), atol=1e-5)

    def test_plane_coordinate_extraction(self, mock_2d_model_dir):
        """Test that correct plane coordinates are extracted."""
        shape = neural2d(
            path=".",
            plane="xy",
            batch_size=1,
            yaml_dir=mock_2d_model_dir,
            device=torch.device("cpu"),
            radius=torch.tensor([[1.0]]),
        )

        # Point at (1, 0, 999) - z is ignored
        points = torch.tensor([[1.0, 0.0, 999.0]])
        sdf = shape(points)
        # Distance from origin in xy plane is 1.0, radius is 1.0, so SDF = 0
        assert torch.isclose(sdf[0, 0], torch.tensor(0.0), atol=1e-5)

    def test_invalid_plane(self, mock_2d_model_dir):
        """Test error on invalid plane."""
        with pytest.raises(ValueError, match="invalid plane"):
            neural2d(
                path=".",
                plane="abc",  # Invalid
                batch_size=1,
                yaml_dir=mock_2d_model_dir,
                device=torch.device("cpu"),
                radius=torch.tensor([[1.0]]),
            )


# =============================================================================
# Validation Error Tests
# =============================================================================


class TestValidationErrors:
    """Tests for validation error messages."""

    def test_missing_inference_py(self, tmp_path):
        """Test error when inference.py is missing."""
        with pytest.raises(FileNotFoundError, match="inference.py"):
            neural3d(
                path=".",
                batch_size=1,
                yaml_dir=tmp_path,
                device=torch.device("cpu"),
            )

    def test_missing_required_conditioning(self, neural_shape_dir):
        """Test error when required conditioning is missing."""
        with pytest.raises(ValueError, match="Missing required conditioning"):
            neural3d(
                path=".",
                batch_size=1,
                yaml_dir=neural_shape_dir,
                device=torch.device("cpu"),
                # radius not provided
            )

    def test_wrong_conditioning_dim(self, neural_shape_dir):
        """Test error when conditioning has wrong dimension."""
        with pytest.raises(ValueError, match="dimension mismatch"):
            neural3d(
                path=".",
                batch_size=1,
                yaml_dir=neural_shape_dir,
                device=torch.device("cpu"),
                latent=torch.tensor([[1.0, 2.0]]),  # Wrong: dim=2 instead of 1
            )

    def test_conditioning_batch_mismatch(self, neural_shape_dir):
        """Test error when conditioning batch size doesn't match."""
        with pytest.raises(ValueError, match="batch size mismatch"):
            neural3d(
                path=".",
                batch_size=5,
                yaml_dir=neural_shape_dir,
                device=torch.device("cpu"),
                latent=torch.tensor([[1.0], [2.0], [3.0]]),  # B=3 but expected B=5
            )


class TestInferenceModuleCaching:
    """Tests for inference.py module reuse."""

    def test_load_inference_module_reuses_cached_module(self, mock_2d_model_dir):
        """Loading the same inference.py twice should return the same module."""
        inference_path = mock_2d_model_dir / "inference.py"

        module_a = _load_inference_module(inference_path)
        module_a._cache_marker = object()

        module_b = _load_inference_module(inference_path)

        assert module_b is module_a
        assert module_b._cache_marker is module_a._cache_marker


# =============================================================================
# CSG Warning Tests
# =============================================================================


class TestCSGWarning:
    """Tests for CSG warning with neural shapes."""

    @pytest.fixture(autouse=True)
    def _reset_neural_csg_warning(self):
        import torchcad.stdlib.operations.warning as _warn_mod

        _warn_mod._neural_csg_warned = False

    def test_union_warning(self, neural_shape_dir):
        """Test that union with neural shape emits warning."""
        from torchcad.stdlib.primitives import sphere

        neural_shape = neural3d(
            path=".",
            batch_size=1,
            yaml_dir=neural_shape_dir,
            device=torch.device("cpu"),
            latent=torch.tensor([[0.0]]),  # Latent in [-1, 1]
        )

        regular_shape = sphere(
            radius=torch.tensor([[0.5]]),
            center=torch.tensor([[2.0, 0.0, 0.0]]),
        )

        with pytest.warns(UserWarning, match="neural SDF"):
            union(neural_shape, regular_shape)

    def test_warning_once_only(self, neural_shape_dir):
        """Test that CSG warning only fires once per session."""
        from torchcad.stdlib.primitives import sphere

        neural_shape = neural3d(
            path=".",
            batch_size=1,
            yaml_dir=neural_shape_dir,
            device=torch.device("cpu"),
            latent=torch.tensor([[0.0]]),  # Latent in [-1, 1]
        )

        regular_shape = sphere(
            radius=torch.tensor([[0.5]]),
            center=torch.tensor([[2.0, 0.0, 0.0]]),
        )

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            # First union - should warn
            union(neural_shape, regular_shape)
            # Second union - should NOT warn again
            union(neural_shape, regular_shape)

            # Should only have one warning
            neural_warnings = [x for x in w if "neural SDF" in str(x.message)]
            assert len(neural_warnings) == 1


# =============================================================================
# YAML Integration Tests
# =============================================================================


class TestYAMLIntegration:
    """Test neural primitives via YAML loading with real SIREN model."""

    def test_neural3d_yaml(self, examples_dir):
        """Test loading neural3d from YAML with real SIREN model."""
        yaml_path = examples_dir / "neural3d_sphere" / "neural_sphere.yaml"

        prog = CADProgram.load_from_yaml(yaml_path)

        assert prog is not None
        assert prog.batch_size == 1

        # Evaluate at origin
        points = torch.zeros(1, 3)
        sdf = prog(points)

        assert sdf.shape == (1, 1)
        # Real SIREN model: SDF at origin should be negative (inside sphere)
        # Default latent is 0.0 (medium sphere)
        assert sdf[0, 0] < 0, f"Expected negative SDF at origin, got {sdf[0, 0]}"

    def test_yaml_with_batched_params(self, examples_dir):
        """Test neural shape with batched parameters via with_params."""
        yaml_path = examples_dir / "neural3d_sphere" / "neural_sphere.yaml"

        prog = CADProgram.load_from_yaml(yaml_path)

        # Create batch of 5 spheres with different latent values (must be in [-1, 1])
        latents = torch.linspace(-0.8, 0.8, 5).unsqueeze(1)  # [5, 1]
        prog_batch = prog.with_params(sphere_latent=latents)

        assert prog_batch.batch_size == 5

        # Evaluate at origin
        points = torch.zeros(1, 3)
        sdf = prog_batch(points)

        assert sdf.shape == (5, 1)
        # All spheres should have negative SDF at origin (inside)
        assert (sdf < 0).all(), f"Expected all negative SDF at origin, got {sdf}"
        # Larger latent (closer to 1) should mean larger sphere, so more negative SDF at origin
        # Check that SDF decreases (more negative) as latent increases
        assert sdf[0, 0] > sdf[-1, 0], (
            "Larger latent should give more negative SDF at origin"
        )


# =============================================================================
# Main
# =============================================================================

if __name__ == "__main__":
    pytest.main([__file__, "-v"])
