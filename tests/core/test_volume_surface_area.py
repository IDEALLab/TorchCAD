"""
Tests for volume and surface area computation.

Volume computation:
- Supports skimage and sparse-dmc backends (surface mesh divergence theorem)

Surface area computation:
- Supports skimage and sparse-dmc backends
"""

import os
import sys
from pathlib import Path

# Enable MPS fallback for torch.unique on Apple Silicon
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pytest
import torch

from torchcad import CADProgram

# ============================================================================
# Test Single Body - Analytical Validation
# ============================================================================


@pytest.mark.slow
def test_sphere_volume_skimage():
    """Test sphere volume with skimage backend against analytical formula: V = (4/3)πr³"""
    prog = CADProgram.load_from_yaml("examples/core/yaml/sphere.yaml")

    # Sphere with r=1: V = 4.189
    mesh = prog.mesh(mesher="skimage")
    volume = prog.compute_volume(mesh)

    expected = torch.tensor((4 / 3) * torch.pi * (1.0**3))
    assert torch.isclose(volume, expected, rtol=0.05), (
        f"Expected {expected}, got {volume}"
    )


@pytest.mark.slow
def test_sphere_surface_area():
    """Test sphere surface area against analytical formula: A = 4πr²"""
    prog = CADProgram.load_from_yaml("examples/core/yaml/sphere.yaml")

    # Sphere with r=1: A = 12.566
    mesh = prog.mesh(mesher="skimage")
    area = prog.compute_surface_area(mesh)

    expected = torch.tensor(4 * torch.pi * (1.0**2))
    assert torch.isclose(area, expected, rtol=0.05), f"Expected {expected}, got {area}"


@pytest.mark.slow
def test_box_volume_skimage():
    """Test box volume with skimage backend against analytical formula: V = w*h*d"""
    prog = CADProgram.load_from_yaml("examples/core/yaml/box.yaml")

    # Box with size [2, 2, 2]: V = 8
    mesh = prog.mesh(mesher="skimage")
    volume = prog.compute_volume(mesh)

    expected = torch.tensor(8.0)
    assert torch.isclose(volume, expected, rtol=0.05), (
        f"Expected {expected}, got {volume}"
    )


@pytest.mark.slow
def test_box_surface_area():
    """Test box surface area against analytical formula: A = 2(wh + wd + hd)"""
    prog = CADProgram.load_from_yaml("examples/core/yaml/box.yaml")

    # Box with size [2, 2, 2]: A = 24
    mesh = prog.mesh(mesher="skimage")
    area = prog.compute_surface_area(mesh)

    expected = torch.tensor(24.0)
    assert torch.isclose(area, expected, rtol=0.05), f"Expected {expected}, got {area}"


# ============================================================================
# Test Multi-Body
# ============================================================================


@pytest.mark.slow
def test_multi_body_surface_area():
    """Test surface area computation for multi-body assemblies."""
    prog = CADProgram.load_from_yaml("examples/core/yaml/box_and_sphere.yaml")

    meshes = prog.mesh(mesher="skimage")
    areas = prog.compute_surface_area(meshes)

    assert isinstance(areas, dict)
    assert "bracket" in areas or "box" in areas  # Name might vary
    assert "bolt" in areas or "sphere" in areas

    # Basic sanity checks
    for area in areas.values():
        assert area > 0


# ============================================================================
# Test Batched Parameters
# ============================================================================


@pytest.mark.slow
def test_batched_volume_skimage():
    """Test volume computation with batched parameters using skimage."""
    prog = CADProgram.load_from_yaml("examples/core/yaml/sphere.yaml")

    # 5 spheres with different radii (all fit within bounds [-2, 2])
    radii = torch.tensor([0.5, 0.8, 1.1, 1.4, 1.7]).unsqueeze(1)  # [5, 1]
    prog_batch = prog.with_params(radius=radii)

    meshes = prog_batch.mesh(mesher="skimage")
    volumes = prog_batch.compute_volume(meshes)

    # Should return tensor with shape [5]
    assert isinstance(volumes, torch.Tensor)
    assert volumes.shape == (5,)

    # Volumes should increase monotonically (V ∝ r³)
    assert torch.all(volumes[1:] > volumes[:-1])

    # Check against analytical formula for one radius (radii[1] = 0.8)
    expected_vol = torch.tensor((4 / 3) * torch.pi * (0.8**3))
    assert torch.isclose(volumes[1], expected_vol, rtol=0.05)


@pytest.mark.slow
def test_batched_surface_area():
    """Test surface area computation with batched parameters."""
    prog = CADProgram.load_from_yaml("examples/core/yaml/sphere.yaml")

    # 5 spheres with different radii (all fit within bounds [-2, 2])
    radii = torch.tensor([0.5, 0.8, 1.1, 1.4, 1.7]).unsqueeze(1)  # [5, 1]
    prog_batch = prog.with_params(radius=radii)

    meshes = prog_batch.mesh(mesher="skimage")
    areas = prog_batch.compute_surface_area(meshes)

    assert isinstance(areas, torch.Tensor)
    assert areas.shape == (5,)

    # Areas should increase monotonically (A ∝ r²)
    assert torch.all(areas[1:] > areas[:-1])


# ============================================================================
# Test Error Handling
# ============================================================================


@pytest.mark.slow
def test_error_2d_shape_volume():
    """Test that computing volume for 2D shapes raises clear error."""
    prog = CADProgram.load_from_yaml("examples/core/yaml/circle.yaml")

    mesh = prog.mesh(mesher="skimage")

    with pytest.raises(ValueError, match="Cannot compute volume for 2D shape"):
        prog.compute_volume(mesh)


@pytest.mark.slow
def test_error_2d_shape_surface_area():
    """Test that computing surface area for 2D shapes raises clear error."""
    prog = CADProgram.load_from_yaml("examples/core/yaml/circle.yaml")

    mesh = prog.mesh(mesher="skimage")

    with pytest.raises(ValueError, match="Cannot compute surface area for 2D shape"):
        prog.compute_surface_area(mesh)


# ============================================================================
# Test Differentiability
# ============================================================================


@pytest.mark.slow
def test_surface_area_differentiability():
    """Test that surface area computation is differentiable w.r.t. mesh vertices."""
    prog = CADProgram.load_from_yaml("examples/core/yaml/sphere.yaml")

    mesh = prog.mesh(mesher="skimage")

    # Enable gradients on vertices
    mesh.vertices[0].requires_grad_(True)

    area = prog.compute_surface_area(mesh)
    area.backward()

    assert mesh.vertices[0].grad is not None
    assert torch.any(mesh.vertices[0].grad != 0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
