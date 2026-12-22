"""
Tests for mesh quality metrics: flux and watertightness checking.

Flux is a differentiable proxy for watertightness - a closed mesh has flux ~0.
is_watertight() is a discrete check that verifies every edge has exactly 2 faces.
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
# Test Flux - Watertight Meshes (flux should be ~0)
# ============================================================================


@pytest.mark.slow
def test_sphere_flux_near_zero():
    """Watertight sphere mesh should have flux ~0."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/sphere.yaml")
    mesh = prog.mesh(mesher="octree")

    area, flux = prog.compute_surface_area(mesh, return_flux=True)

    assert area > 0, "Area should be positive"
    # Flux should be very small relative to area squared (normalized check)
    relative_flux = flux / (area**2)
    assert relative_flux < 1e-4, (
        f"Relative flux {relative_flux} too large for watertight mesh"
    )


@pytest.mark.slow
def test_box_flux_near_zero():
    """Watertight box mesh should have flux ~0."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/box.yaml")
    mesh = prog.mesh(mesher="octree")

    area, flux = prog.compute_surface_area(mesh, return_flux=True)

    assert area > 0
    relative_flux = flux / (area**2)
    assert relative_flux < 1e-4, (
        f"Relative flux {relative_flux} too large for watertight mesh"
    )


# ============================================================================
# Test Flux - Non-Watertight Meshes (flux should be > 0)
# ============================================================================


@pytest.mark.slow
def test_clipped_sphere_has_nonzero_flux():
    """Asymmetrically clipped sphere should have non-zero flux.

    Note: Symmetric clipping can have zero flux due to cancellation,
    so we use an off-center sphere.
    """
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/sphere.yaml")

    # Move sphere to edge of bounds for asymmetric clipping
    prog = prog.with_params(
        radius=torch.tensor([[1.0]]), center_x=torch.tensor([[1.5]])
    )
    mesh = prog.mesh(mesher="octree")

    area, flux = prog.compute_surface_area(mesh, return_flux=True)

    # Flux should be significantly non-zero for asymmetrically clipped mesh
    relative_flux = flux / (area**2)
    assert relative_flux > 1e-6, (
        f"Expected non-zero flux for clipped mesh, got {relative_flux}"
    )


@pytest.mark.slow
def test_asymmetric_clip_has_nonzero_flux():
    """Asymmetrically clipped sphere should have non-zero flux.

    Note: Symmetric clipping can have zero flux due to cancellation.
    This test uses an off-center sphere to create asymmetric clipping.
    """
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/sphere.yaml")

    # Move sphere center so it's clipped asymmetrically by bounds [-2, 2]
    # Sphere at (1.5, 0, 0) with radius=1 will be clipped on one side
    prog = prog.with_params(
        radius=torch.tensor([[1.5]]), center_x=torch.tensor([[1.5]])
    )
    mesh = prog.mesh(mesher="octree")

    from torchcad.measure.metrics import _compute_surface_area_and_flux_from_mesh

    area, flux = _compute_surface_area_and_flux_from_mesh(
        mesh.vertices[0], mesh.faces[0]
    )

    relative_flux = flux / (area**2)
    assert relative_flux > 1e-6, (
        f"Expected non-zero flux for asymmetrically clipped mesh, got {relative_flux}"
    )


# ============================================================================
# Test is_watertight() - Discrete Check
# ============================================================================


@pytest.mark.slow
def test_sphere_is_watertight():
    """Properly meshed sphere should be watertight."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/sphere.yaml")
    mesh = prog.mesh(mesher="octree")

    assert prog.is_watertight(mesh) is True


@pytest.mark.slow
def test_box_is_watertight():
    """Properly meshed box should be watertight."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/box.yaml")
    mesh = prog.mesh(mesher="octree")

    assert prog.is_watertight(mesh) is True


@pytest.mark.slow
def test_clipped_sphere_not_watertight():
    """Sphere clipped by meshing bounds should not be watertight."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/sphere.yaml")

    # Make sphere radius=3 but keep bounds at [-2, 2], clipping the sphere
    prog = prog.with_params(radius=torch.tensor([[3.0]]))
    mesh = prog.mesh(mesher="octree")

    assert prog.is_watertight(mesh) is False


@pytest.mark.slow
def test_large_sphere_clipped_not_watertight():
    """Sphere larger than bounds should not be watertight."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/sphere.yaml")

    # Make sphere radius=3 but bounds are [-2, 2]
    prog = prog.with_params(radius=torch.tensor([[3.0]]))
    mesh = prog.mesh(mesher="octree")

    assert prog.is_watertight(mesh) is False


# ============================================================================
# Test return_flux=False (backwards compatibility)
# ============================================================================


@pytest.mark.slow
def test_return_flux_false_returns_scalar():
    """With return_flux=False, compute_surface_area returns just area."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/sphere.yaml")
    mesh = prog.mesh(mesher="octree")

    result = prog.compute_surface_area(mesh, return_flux=False)

    assert isinstance(result, torch.Tensor)
    assert result.ndim == 0, "Should return scalar tensor"


@pytest.mark.slow
def test_return_flux_true_returns_tuple():
    """With return_flux=True, compute_surface_area returns (area, flux) tuple."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/sphere.yaml")
    mesh = prog.mesh(mesher="octree")

    result = prog.compute_surface_area(mesh, return_flux=True)

    assert isinstance(result, tuple)
    assert len(result) == 2
    area, flux = result
    assert isinstance(area, torch.Tensor)
    assert isinstance(flux, torch.Tensor)


# ============================================================================
# Test Flux Differentiability
# ============================================================================


@pytest.mark.slow
def test_flux_gradient_flows():
    """Flux should be differentiable w.r.t. vertex positions."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/sphere.yaml")
    mesh = prog.mesh(mesher="octree")

    # Enable gradients on vertices
    mesh.vertices[0].requires_grad = True

    _area, flux = prog.compute_surface_area(mesh, return_flux=True)
    flux.backward()

    assert mesh.vertices[0].grad is not None
    assert torch.any(mesh.vertices[0].grad != 0)


# ============================================================================
# Test Batched Operations
# ============================================================================


@pytest.mark.slow
def test_batched_flux():
    """Flux computation should work with batched parameters."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/sphere.yaml")

    # Note: with_params requires [B, K] shape tensors
    radii = torch.tensor([[0.5], [0.8], [1.0]])
    prog_batch = prog.with_params(radius=radii)

    meshes = prog_batch.mesh(mesher="octree")
    areas, fluxes = prog_batch.compute_surface_area(meshes, return_flux=True)

    assert areas.shape == (3,)
    assert fluxes.shape == (3,)

    # All should be watertight with low flux
    for i in range(3):
        relative_flux = fluxes[i] / (areas[i] ** 2)
        assert relative_flux < 1e-4


@pytest.mark.slow
def test_batched_is_watertight():
    """is_watertight should work with batched parameters."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/sphere.yaml")

    radii = torch.tensor([[0.5], [0.8], [1.0]])
    prog_batch = prog.with_params(radius=radii)

    meshes = prog_batch.mesh(mesher="octree")
    results = prog_batch.is_watertight(meshes)

    assert isinstance(results, list)
    assert len(results) == 3
    assert all(r is True for r in results)


# ============================================================================
# Test Multi-Body Operations
# ============================================================================


@pytest.mark.slow
def test_multi_body_flux():
    """Flux computation should work with multi-body assemblies."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/box_and_sphere.yaml")

    meshes = prog.mesh(mesher="octree")
    areas, fluxes = prog.compute_surface_area(meshes, return_flux=True)

    assert isinstance(areas, dict)
    assert isinstance(fluxes, dict)
    assert set(areas.keys()) == set(fluxes.keys())

    for name in areas:
        relative_flux = fluxes[name] / (areas[name] ** 2)
        assert relative_flux < 1e-4, f"Body '{name}' has high flux"


@pytest.mark.slow
def test_multi_body_is_watertight():
    """is_watertight should work with multi-body assemblies."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/box_and_sphere.yaml")

    meshes = prog.mesh(mesher="octree")
    results = prog.is_watertight(meshes)

    assert isinstance(results, dict)
    for name, is_closed in results.items():
        assert is_closed is True, f"Body '{name}' should be watertight"


# ============================================================================
# Test Helper Function Directly
# ============================================================================


def test_is_watertight_helper_closed_mesh():
    """_is_watertight helper should return True for closed mesh."""
    from torchcad.measure.metrics import _is_watertight

    # Simple tetrahedron (4 triangular faces, watertight)
    faces = torch.tensor([[0, 1, 2], [0, 2, 3], [0, 3, 1], [1, 3, 2]])

    assert _is_watertight(faces) is True


def test_is_watertight_helper_open_mesh():
    """_is_watertight helper should return False for open mesh."""
    from torchcad.measure.metrics import _is_watertight

    # Single triangle (open mesh - all edges have count=1)
    faces = torch.tensor([[0, 1, 2]])

    assert _is_watertight(faces) is False


def test_is_watertight_helper_two_triangles_open():
    """Two triangles sharing one edge is still open."""
    from torchcad.measure.metrics import _is_watertight

    # Two triangles sharing edge 0-1
    faces = torch.tensor(
        [
            [0, 1, 2],
            [1, 0, 3],  # shares edge with first triangle
        ]
    )

    assert _is_watertight(faces) is False


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
