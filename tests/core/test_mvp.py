"""
TorchCAD MVP Tests

Run with: python -m pytest tests/ -v
Or directly: python tests/test_mvp.py
"""

import os
import sys
from pathlib import Path

import pytest

# Enable MPS fallback for torch.unique on Apple Silicon
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import torch
import torch.testing

from torchcad import CADProgram


def test_import():
    """Test that CADProgram can be imported."""
    assert CADProgram is not None


def test_load_sphere_yaml():
    """Test loading sphere.yaml."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/sphere.yaml")
    assert prog is not None
    assert "simple_sphere" in repr(prog)
    assert "my_sphere" in repr(prog)


def test_load_box_yaml():
    """Test loading box.yaml."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/box.yaml")
    assert prog is not None
    assert "simple_box" in repr(prog)
    assert "my_box" in repr(prog)


def test_sphere_sdf_values():
    """Test sphere SDF returns correct signed distances."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/sphere.yaml")

    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],  # Origin (inside, radius=1)
            [1.0, 0.0, 0.0],  # On surface
            [2.0, 0.0, 0.0],  # Outside
        ]
    )

    sdf_values = prog(points)

    # NEW: Always-batched output [1, N]
    assert sdf_values.shape == (1, 3)
    assert torch.isclose(sdf_values[0, 0], torch.tensor(-1.0), atol=1e-5)  # Inside
    assert torch.isclose(sdf_values[0, 1], torch.tensor(0.0), atol=1e-5)  # Surface
    assert torch.isclose(sdf_values[0, 2], torch.tensor(1.0), atol=1e-5)  # Outside


def test_box_sdf_values():
    """Test box SDF returns correct signed distances."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/box.yaml")

    # Box is 2x2x2 centered at origin, so half-size is 1
    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],  # Origin (inside)
            [1.0, 0.0, 0.0],  # On surface (face)
            [2.0, 0.0, 0.0],  # Outside (1 unit from face)
        ]
    )

    sdf_values = prog(points)

    # NEW: Always-batched output [1, N]
    assert sdf_values.shape == (1, 3)
    assert sdf_values[0, 0] < 0  # Inside
    assert torch.isclose(sdf_values[0, 1], torch.tensor(0.0), atol=1e-5)  # Surface
    assert torch.isclose(sdf_values[0, 2], torch.tensor(1.0), atol=1e-5)  # Outside


@pytest.mark.slow
def test_sphere_mesh_extraction():
    """Test mesh extraction from sphere."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/sphere.yaml")

    result = prog.mesh(mesher="octree")

    # NEW: MeshResult with lists
    assert result.batch_size == 1
    verts = result.vertices[0]  # First (and only) batch element
    faces = result.faces[0]

    assert verts.shape[1] == 3  # [V, 3]
    assert faces.shape[1] == 3  # [F, 3]
    assert verts.shape[0] > 0  # Has vertices
    assert faces.shape[0] > 0  # Has faces


@pytest.mark.slow
def test_box_mesh_extraction():
    """Test mesh extraction from box."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/box.yaml")

    result = prog.mesh(mesher="octree")

    # NEW: MeshResult with lists
    assert result.batch_size == 1
    verts = result.vertices[0]  # First (and only) batch element
    faces = result.faces[0]

    assert verts.shape[1] == 3  # [V, 3]
    assert faces.shape[1] == 3  # [F, 3]
    assert verts.shape[0] > 0  # Has vertices
    assert faces.shape[0] > 0  # Has faces


def test_batched_params_sdf():
    """Test batched parameter evaluation."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/sphere.yaml")

    # 5 spheres with different radii
    # NEW: Must use .unsqueeze(1) for scalar parameters [5, 1]
    radii = torch.linspace(0.5, 1.5, 5).unsqueeze(1)
    prog_batch = prog.with_params(radius=radii)

    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],  # Origin
            [1.0, 0.0, 0.0],  # Distance 1 from origin
            [2.0, 0.0, 0.0],  # Distance 2 from origin
        ]
    )

    sdf_values = prog_batch(points)

    # Should be [B, N] = [5, 3]
    assert sdf_values.shape == (5, 3)

    # At origin, SDF = -radius
    assert torch.isclose(sdf_values[0, 0], torch.tensor(-0.5), atol=1e-5)  # radius=0.5
    assert torch.isclose(sdf_values[4, 0], torch.tensor(-1.5), atol=1e-5)  # radius=1.5


@pytest.mark.slow
def test_batched_mesh_extraction():
    """Test batched mesh extraction."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/sphere.yaml")

    # 5 spheres with different radii
    # NEW: Must use .unsqueeze(1) for scalar parameters [5, 1]
    radii = torch.linspace(0.5, 1.5, 5).unsqueeze(1)
    prog_batch = prog.with_params(radius=radii)

    result = prog_batch.mesh(mesher="octree")

    # NEW: Single MeshResult with batch_size=5
    assert result.batch_size == 5

    for i in range(result.batch_size):
        verts = result.vertices[i]
        faces = result.faces[i]
        assert verts.shape[1] == 3, f"Mesh {i} verts should be [V, 3]"
        assert faces.shape[1] == 3, f"Mesh {i} faces should be [F, 3]"
        assert verts.shape[0] > 0, f"Mesh {i} should have vertices"
        assert faces.shape[0] > 0, f"Mesh {i} should have faces"


def test_with_params_creates_new_instance():
    """Test that with_params returns a new CADProgram, not mutating original."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/sphere.yaml")
    original_radius = prog.params["radius"]

    prog2 = prog.with_params(radius=5.0)

    assert prog.params["radius"] == original_radius  # Original unchanged
    assert prog2.params["radius"] == 5.0  # New has override


# ============================================================
# Multi-body output tests
# ============================================================


def test_load_multi_body_yaml():
    """Test loading multi-body box_and_sphere.yaml."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/box_and_sphere.yaml")
    assert prog is not None
    assert "simple_assembly" in repr(prog)
    assert prog.is_multi_body
    assert prog.body_names == ["box", "sphere"]


def test_single_body_not_multi():
    """Test that single-body programs are not multi-body."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/sphere.yaml")
    assert not prog.is_multi_body
    assert prog.body_names == ["my_sphere"]


def test_multi_body_sdf_values():
    """Test multi-body SDF returns dict of tensors."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/box_and_sphere.yaml")

    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],  # Inside box, near sphere
            [0.1, 0.0, 0.0],  # At sphere center
        ]
    )

    sdf_values = prog(points)

    # Should return dict keyed by body name
    assert isinstance(sdf_values, dict)
    assert "box" in sdf_values
    assert "sphere" in sdf_values

    # Each value should be [B, N] tensor
    assert sdf_values["box"].shape == (1, 2)
    assert sdf_values["sphere"].shape == (1, 2)

    # Point at origin is inside box (negative SDF)
    assert sdf_values["box"][0, 0] < 0

    # Point at sphere center is inside sphere (negative SDF)
    assert sdf_values["sphere"][0, 1] < 0


@pytest.mark.slow
def test_multi_body_mesh_extraction():
    """Test multi-body mesh returns dict of (verts, faces)."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/box_and_sphere.yaml")

    meshes = prog.mesh(mesher="octree")

    # Should return dict keyed by body name
    assert isinstance(meshes, dict)
    assert "box" in meshes
    assert "sphere" in meshes

    # Each value should be (verts_list, faces_list) tuple
    for name in ["box", "sphere"]:
        verts_list, faces_list = meshes[name]
        assert isinstance(verts_list, list), f"{name} verts should be list"
        assert isinstance(faces_list, list), f"{name} faces should be list"
        assert len(verts_list) == 1, f"{name} should have 1 batch element"
        verts = verts_list[0]
        faces = faces_list[0]
        assert verts.shape[1] == 3, f"{name} verts should be [V, 3]"
        assert faces.shape[1] == 3, f"{name} faces should be [F, 3]"
        assert verts.shape[0] > 0, f"{name} should have vertices"
        assert faces.shape[0] > 0, f"{name} should have faces"


@pytest.mark.slow
def test_single_body_backwards_compatible():
    """Test that single-body programs still return tensor/tuple directly."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/sphere.yaml")

    # SDF should return tensor, not dict
    points = torch.tensor([[0.0, 0.0, 0.0]])
    sdf_values = prog(points)
    assert isinstance(sdf_values, torch.Tensor)
    assert sdf_values.shape == (1, 1)

    # Mesh should return tuple, not dict (list of tensors for batched architecture)
    verts, faces = prog.mesh(mesher="octree")
    assert isinstance(verts, list)
    assert isinstance(faces, list)
    assert len(verts) == 1  # Single batch
    assert isinstance(verts[0], torch.Tensor)
    assert isinstance(faces[0], torch.Tensor)


# ============================================================
# Boolean operations tests
# ============================================================


def test_union_two_spheres():
    """Test union of two overlapping spheres."""
    from torchcad.stdlib import sphere, union

    s1 = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0, 0.0]]))
    s2 = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[1.5, 0.0, 0.0]]))
    combined = union(s1, s2)

    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],  # Inside s1, outside s2
            [1.5, 0.0, 0.0],  # Outside s1, inside s2
            [0.75, 0.0, 0.0],  # In the overlap region
            [3.0, 0.0, 0.0],  # Outside both
        ]
    )

    sdf = combined(points)

    # NEW: Always-batched output [1, N]
    assert sdf.shape == (1, 4)
    assert sdf[0, 0] < 0, "Point inside s1 should be negative"
    assert sdf[0, 1] < 0, "Point inside s2 should be negative"
    assert sdf[0, 2] < 0, "Point in overlap should be negative"
    assert sdf[0, 3] > 0, "Point outside both should be positive"


def test_intersection_sphere_box():
    """Test intersection of sphere and box."""
    from torchcad.stdlib import box, intersection, sphere

    s = sphere(radius=torch.tensor([[1.5]]), center=torch.tensor([[0.0, 0.0, 0.0]]))
    b = box(
        size=torch.tensor([[2.0, 2.0, 2.0]]), center=torch.tensor([[0.0, 0.0, 0.0]])
    )
    combined = intersection(s, b)

    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],  # Inside both
            [0.9, 0.9, 0.9],  # Inside box, outside sphere (corner)
        ]
    )

    sdf = combined(points)

    assert sdf.shape == (1, 2)
    assert sdf[0, 0] < 0, "Point inside both should be negative"
    # Point at corner is inside box but outside sphere
    assert sdf[0, 1] > 0, "Point inside box but outside sphere should be positive"


def test_difference_cube_minus_sphere():
    """Test difference: cube with spherical hole."""
    from torchcad.stdlib import box, difference, sphere

    cube = box(
        size=torch.tensor([[2.0, 2.0, 2.0]]), center=torch.tensor([[0.0, 0.0, 0.0]])
    )
    hole = sphere(radius=torch.tensor([[0.5]]), center=torch.tensor([[0.0, 0.0, 0.0]]))
    hollow = difference(cube, hole)

    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],  # Inside hole (should be outside result)
            [0.8, 0.0, 0.0],  # Inside cube, outside hole
            [1.5, 0.0, 0.0],  # Outside cube
        ]
    )

    sdf = hollow(points)

    assert sdf.shape == (1, 3)
    assert sdf[0, 0] > 0, "Point inside subtracted hole should be positive"
    assert sdf[0, 1] < 0, "Point inside cube but outside hole should be negative"
    assert sdf[0, 2] > 0, "Point outside cube should be positive"


def test_union_nary():
    """Test n-ary union with 3+ shapes."""
    from torchcad.stdlib import sphere, union

    s1 = sphere(radius=torch.tensor([[0.5]]), center=torch.tensor([[-1.0, 0.0, 0.0]]))
    s2 = sphere(radius=torch.tensor([[0.5]]), center=torch.tensor([[0.0, 0.0, 0.0]]))
    s3 = sphere(radius=torch.tensor([[0.5]]), center=torch.tensor([[1.0, 0.0, 0.0]]))
    combined = union(s1, s2, s3)

    points = torch.tensor(
        [
            [-1.0, 0.0, 0.0],  # Inside s1
            [0.0, 0.0, 0.0],  # Inside s2
            [1.0, 0.0, 0.0],  # Inside s3
            [2.0, 0.0, 0.0],  # Outside all
        ]
    )

    sdf = combined(points)

    assert sdf.shape == (1, 4)
    assert sdf[0, 0] < 0
    assert sdf[0, 1] < 0
    assert sdf[0, 2] < 0
    assert sdf[0, 3] > 0


def test_difference_nary():
    """Test n-ary difference (multiple holes)."""
    from torchcad.stdlib import box, difference, sphere

    cube = box(
        size=torch.tensor([[3.0, 3.0, 3.0]]), center=torch.tensor([[0.0, 0.0, 0.0]])
    )
    hole1 = sphere(
        radius=torch.tensor([[0.3]]), center=torch.tensor([[-0.5, 0.0, 0.0]])
    )
    hole2 = sphere(radius=torch.tensor([[0.3]]), center=torch.tensor([[0.5, 0.0, 0.0]]))
    swiss_cheese = difference(cube, hole1, hole2)

    points = torch.tensor(
        [
            [-0.5, 0.0, 0.0],  # Inside hole1
            [0.5, 0.0, 0.0],  # Inside hole2
            [0.0, 0.0, 0.0],  # Between holes (inside cube, outside holes)
        ]
    )

    sdf = swiss_cheese(points)

    assert sdf.shape == (1, 3)
    assert sdf[0, 0] > 0, "Point inside hole1 should be positive"
    assert sdf[0, 1] > 0, "Point inside hole2 should be positive"
    assert sdf[0, 2] < 0, "Point between holes should be negative"


def test_boolean_batch_size_error():
    """Test that incompatible batch sizes raise error with helpful message."""
    from torchcad.stdlib import sphere, union

    # Batched with 5 items - all params must have same batch size
    s1 = sphere(
        radius=torch.linspace(0.5, 1.5, 5).unsqueeze(1), center=torch.zeros(5, 3)
    )
    # Batched with 3 items (incompatible)
    s2 = sphere(
        radius=torch.linspace(0.5, 1.5, 3).unsqueeze(1), center=torch.zeros(3, 3)
    )

    try:
        union(s1, s2)
        assert False, "Should have raised ValueError for incompatible batch sizes"
    except ValueError as e:
        assert "batch size" in str(e).lower()
        assert "shape 1" in str(e).lower()  # Error mentions which shape
        assert "shape 2" in str(e).lower()


def test_boolean_mixed_batch_unbatch_error():
    """Test that mixing batched and unbatched shapes raises error."""
    from torchcad.stdlib import sphere, union

    # Unbatched sphere (batch size 1)
    s1 = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0, 0.0]]))
    # Batched sphere with 4 items - all params must have same batch size
    s2 = sphere(
        radius=torch.tensor([[0.5], [0.6], [0.7], [0.8]]),
        center=torch.tensor(
            [[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]
        ),
    )

    try:
        union(s1, s2)
        assert False, "Should have raised ValueError for mixed batch/unbatch"
    except ValueError as e:
        assert "batch size" in str(e).lower()


def test_boolean_requires_minimum_shapes():
    """Test that operations require minimum number of shapes."""
    from torchcad.stdlib import difference, intersection, sphere, union

    s = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0, 0.0]]))

    # Union requires 2+
    try:
        union(s)
        assert False, "union with 1 shape should raise"
    except ValueError:
        pass

    # Intersection requires 2+
    try:
        intersection(s)
        assert False, "intersection with 1 shape should raise"
    except ValueError:
        pass

    # Difference requires base + at least 1 to subtract
    try:
        difference(s)
        assert False, "difference with only base should raise"
    except ValueError:
        pass


def test_union_yaml():
    """Test union operation from YAML."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/union.yaml")

    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],  # Inside first sphere
            [0.8, 0.0, 0.0],  # Inside second sphere (offset by 0.8)
            [3.0, 0.0, 0.0],  # Outside both
        ]
    )

    sdf = prog(points)
    assert sdf.shape == (1, 3)
    assert sdf[0, 0] < 0, "Inside first sphere"
    assert sdf[0, 1] < 0, "Inside union region"
    assert sdf[0, 2] > 0, "Outside both"


def test_difference_yaml():
    """Test difference operation from YAML."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/difference.yaml")

    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],  # Inside hole (should be positive)
            [0.95, 0.0, 0.0],  # Inside cube, outside hole
        ]
    )

    sdf = prog(points)
    assert sdf.shape == (1, 2)
    assert sdf[0, 0] > 0, "Point inside hole should be positive (outside result)"
    assert sdf[0, 1] < 0, "Point in cube wall should be negative (inside result)"


def test_intersection_yaml():
    """Test intersection operation from YAML."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/intersection.yaml")

    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],  # Origin (inside both)
            [0.95, 0.95, 0.95],  # Corner of cube (outside sphere with r=1.3)
        ]
    )

    sdf = prog(points)
    assert sdf.shape == (1, 2)
    assert sdf[0, 0] < 0, "Origin should be inside intersection"


def test_nested_boolean_operations():
    """Test nested boolean operations (union of differences, etc.)."""
    from torchcad.stdlib import box, difference, sphere, union

    # Create two hollow cubes and union them
    cube1 = box(
        size=torch.tensor([[2.0, 2.0, 2.0]]), center=torch.tensor([[-1.5, 0.0, 0.0]])
    )
    hole1 = sphere(
        radius=torch.tensor([[0.5]]), center=torch.tensor([[-1.5, 0.0, 0.0]])
    )
    hollow1 = difference(cube1, hole1)

    cube2 = box(
        size=torch.tensor([[2.0, 2.0, 2.0]]), center=torch.tensor([[1.5, 0.0, 0.0]])
    )
    hole2 = sphere(radius=torch.tensor([[0.5]]), center=torch.tensor([[1.5, 0.0, 0.0]]))
    hollow2 = difference(cube2, hole2)

    combined = union(hollow1, hollow2)

    points = torch.tensor(
        [
            [-1.5, 0.0, 0.0],  # Inside hole1 (outside result)
            [1.5, 0.0, 0.0],  # Inside hole2 (outside result)
            [-1.5, 0.9, 0.0],  # Inside cube1 wall
            [1.5, 0.9, 0.0],  # Inside cube2 wall
        ]
    )

    sdf = combined(points)

    assert sdf[0, 0] > 0, "Point in hole1 should be outside"
    assert sdf[0, 1] > 0, "Point in hole2 should be outside"
    assert sdf[0, 2] < 0, "Point in cube1 wall should be inside"
    assert sdf[0, 3] < 0, "Point in cube2 wall should be inside"


@pytest.mark.slow
def test_boolean_mesh_extraction():
    """Test that boolean operations can produce valid meshes."""
    from torchcad.stdlib import box, difference, sphere

    cube = box(
        size=torch.tensor([[2.0, 2.0, 2.0]]), center=torch.tensor([[0.0, 0.0, 0.0]])
    )
    hole = sphere(radius=torch.tensor([[0.5]]), center=torch.tensor([[0.0, 0.0, 0.0]]))
    hollow = difference(cube, hole)

    verts_list, faces_list = hollow.get_mesh(
        xyz_min=(-1.5, -1.5, -1.5),
        xyz_max=(1.5, 1.5, 1.5),
        resolution=32,
        mesher="octree",
    )

    assert isinstance(verts_list, list)
    assert isinstance(faces_list, list)
    verts = verts_list[0]
    faces = faces_list[0]
    assert verts.shape[1] == 3
    assert faces.shape[1] == 3
    assert verts.shape[0] > 0
    assert faces.shape[0] > 0


# ============================================================
# 2D Primitives and Extrude tests
# ============================================================


def test_circle_sdf():
    """Test circle SDF in XY plane."""
    from torchcad.stdlib import circle

    c = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )

    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],  # Center (inside)
            [1.0, 0.0, 0.0],  # On surface
            [2.0, 0.0, 0.0],  # Outside
            [0.0, 0.0, 5.0],  # Same XY, different Z (should be same distance)
        ]
    )

    sdf = c(points)

    assert sdf.shape == (1, 4)
    assert torch.isclose(sdf[0, 0], torch.tensor(-1.0), atol=1e-5)  # Inside
    assert torch.isclose(sdf[0, 1], torch.tensor(0.0), atol=1e-5)  # Surface
    assert torch.isclose(sdf[0, 2], torch.tensor(1.0), atol=1e-5)  # Outside
    # Z should not affect distance for XY plane circle
    assert torch.isclose(sdf[0, 3], torch.tensor(-1.0), atol=1e-5)


def test_circle_different_planes():
    """Test circle in different planes."""
    from torchcad.stdlib import circle

    # Circle in XZ plane
    c_xz = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xz"
    )

    points = torch.tensor(
        [
            [0.5, 0.0, 0.0],  # In XZ plane, inside circle
            [0.0, 5.0, 0.0],  # Different Y, same XZ - should still be inside
        ]
    )

    sdf = c_xz(points)
    assert sdf[0, 0] < 0  # Inside
    assert sdf[0, 1] < 0  # Still inside (Y doesn't matter)


def test_circle_requires_plane():
    """Test that circle requires plane parameter."""
    from torchcad.stdlib import circle

    try:
        circle(
            radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane=None
        )
        assert False, "Should have raised ValueError for missing plane"
    except ValueError as e:
        assert "plane" in str(e).lower()


def test_rectangle_centered_mode():
    """Test rectangle with centered mode."""
    from torchcad.stdlib import rectangle

    r = rectangle(
        size=torch.tensor([[2.0, 4.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )

    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],  # Center (inside)
            [1.0, 0.0, 0.0],  # On X edge
            [0.0, 2.0, 0.0],  # On Y edge
            [2.0, 0.0, 0.0],  # Outside
        ]
    )

    sdf = r(points)

    assert sdf.shape == (1, 4)
    assert sdf[0, 0] < 0  # Inside
    assert torch.isclose(sdf[0, 1], torch.tensor(0.0), atol=1e-5)  # On edge
    assert torch.isclose(sdf[0, 2], torch.tensor(0.0), atol=1e-5)  # On edge
    assert sdf[0, 3] > 0  # Outside


def test_rectangle_corner_mode():
    """Test rectangle with corner mode (min/max)."""
    from torchcad.stdlib import rectangle

    r = rectangle(
        min=torch.tensor([[0.0, 0.0]]), max=torch.tensor([[2.0, 4.0]]), plane="xy"
    )

    points = torch.tensor(
        [
            [1.0, 2.0, 0.0],  # Center of rectangle (inside)
            [0.0, 0.0, 0.0],  # On corner
            [3.0, 2.0, 0.0],  # Outside
        ]
    )

    sdf = r(points)

    assert sdf.shape == (1, 3)
    assert sdf[0, 0] < 0  # Inside
    assert sdf[0, 2] > 0  # Outside


def test_rectangle_requires_plane():
    """Test that rectangle requires plane parameter."""
    from torchcad.stdlib import rectangle

    try:
        rectangle(size=torch.tensor([[2.0, 2.0]]), plane=None)
        assert False, "Should have raised ValueError for missing plane"
    except ValueError as e:
        assert "plane" in str(e).lower()


def test_rectangle_mode_conflict():
    """Test that conflicting modes raise error."""
    from torchcad.stdlib import rectangle

    try:
        rectangle(
            min=torch.tensor([[0.0, 0.0]]),
            max=torch.tensor([[2.0, 2.0]]),
            size=torch.tensor([[2.0, 2.0]]),
            plane="xy",
        )
        assert False, "Should have raised ValueError for conflicting modes"
    except ValueError as e:
        assert "conflict" in str(e).lower()


def test_rectangle_sharp_vs_exact():
    """Test that rectangle_sharp has different distance at corners."""
    from torchcad.stdlib import rectangle, rectangle_sharp

    r_exact = rectangle(size=torch.tensor([[2.0, 2.0]]), plane="xy")
    r_sharp = rectangle_sharp(size=torch.tensor([[2.0, 2.0]]), plane="xy")

    # Point at diagonal from corner
    corner_point = torch.tensor([[1.5, 1.5, 0.0]])

    sdf_exact = r_exact(corner_point)
    sdf_sharp = r_sharp(corner_point)

    # Both should be positive (outside)
    assert sdf_exact[0, 0] > 0
    assert sdf_sharp[0, 0] > 0

    # Sharp (Chebyshev) should give different distance than exact (Euclidean)
    # At 45 degree diagonal, Euclidean is sqrt(2)*d, Chebyshev is d
    assert not torch.isclose(sdf_exact[0, 0], sdf_sharp[0, 0], atol=0.1)


def test_box_corner_mode():
    """Test box with corner mode (min/max)."""
    from torchcad.stdlib import box

    b = box(min=torch.tensor([[0.0, 0.0, 0.0]]), max=torch.tensor([[2.0, 3.0, 4.0]]))

    points = torch.tensor(
        [
            [1.0, 1.5, 2.0],  # Center of box (inside)
            [0.0, 0.0, 0.0],  # On corner
            [3.0, 1.5, 2.0],  # Outside
        ]
    )

    sdf = b(points)

    assert sdf.shape == (1, 3)
    assert sdf[0, 0] < 0  # Inside
    assert sdf[0, 2] > 0  # Outside


def test_box_sharp_vs_exact():
    """Test that box_sharp has different distance at corners."""
    from torchcad.stdlib import box, box_sharp

    b_exact = box(size=torch.tensor([[2.0, 2.0, 2.0]]))
    b_sharp = box_sharp(size=torch.tensor([[2.0, 2.0, 2.0]]))

    # Point at diagonal from corner
    corner_point = torch.tensor([[1.5, 1.5, 1.5]])

    sdf_exact = b_exact(corner_point)
    sdf_sharp = b_sharp(corner_point)

    # Both should be positive (outside)
    assert sdf_exact[0, 0] > 0
    assert sdf_sharp[0, 0] > 0

    # Sharp (Chebyshev) should give different distance than exact (Euclidean)
    assert not torch.isclose(sdf_exact[0, 0], sdf_sharp[0, 0], atol=0.1)


def test_extrude_cylinder():
    """Test extruding a circle to create a cylinder."""
    from torchcad.stdlib import circle, extrude

    c = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )
    cylinder = extrude(
        c, axis="z", min=torch.tensor([[0.0]]), max=torch.tensor([[2.0]])
    )

    points = torch.tensor(
        [
            [0.0, 0.0, 1.0],  # Inside cylinder
            [0.0, 0.0, 0.0],  # On bottom face
            [0.0, 0.0, 2.0],  # On top face
            [1.0, 0.0, 1.0],  # On side surface
            [0.0, 0.0, 3.0],  # Above cylinder
            [2.0, 0.0, 1.0],  # Outside side
        ]
    )

    sdf = cylinder(points)

    assert sdf.shape == (1, 6)
    assert sdf[0, 0] < 0  # Inside
    assert torch.isclose(sdf[0, 1], torch.tensor(0.0), atol=1e-5)  # Bottom face
    assert torch.isclose(sdf[0, 2], torch.tensor(0.0), atol=1e-5)  # Top face
    assert torch.isclose(sdf[0, 3], torch.tensor(0.0), atol=1e-5)  # Side
    assert sdf[0, 4] > 0  # Above
    assert sdf[0, 5] > 0  # Outside side


def test_extrude_requires_axis():
    """Test that extrude requires axis parameter."""
    from torchcad.stdlib import circle, extrude

    c = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )

    try:
        extrude(c, axis=None, min=torch.tensor([[0.0]]), max=torch.tensor([[1.0]]))
        assert False, "Should have raised ValueError for missing axis"
    except ValueError as e:
        assert "axis" in str(e).lower()


def test_extrude_different_axes():
    """Test extrude along different axes."""
    from torchcad.stdlib import circle, extrude

    # Circle in YZ plane, extrude along X
    c_yz = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="yz"
    )
    cyl_x = extrude(
        c_yz, axis="x", min=torch.tensor([[0.0]]), max=torch.tensor([[2.0]])
    )

    points = torch.tensor(
        [
            [
                1.0,
                0.0,
                0.0,
            ],  # Inside cylinder (center of X extent, center of YZ circle)
            [3.0, 0.0, 0.0],  # Outside X bounds
        ]
    )

    sdf = cyl_x(points)
    assert sdf[0, 0] < 0  # Inside
    assert sdf[0, 1] > 0  # Outside


def test_circle_yaml():
    """Test loading circle from YAML."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/circle.yaml")

    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],  # Center
            [1.0, 0.0, 0.0],  # On surface
        ]
    )

    sdf = prog(points)
    assert sdf.shape == (1, 2)
    assert sdf[0, 0] < 0  # Inside


def test_rectangle_yaml():
    """Test loading rectangle from YAML."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/rectangle.yaml")

    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],  # Center
            [2.0, 0.0, 0.0],  # Outside
        ]
    )

    sdf = prog(points)
    assert sdf.shape == (1, 2)
    assert sdf[0, 0] < 0  # Inside


def test_cylinder_yaml():
    """Test loading cylinder (circle + extrude) from YAML."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/cylinder.yaml")

    points = torch.tensor(
        [
            [0.0, 0.0, 1.0],  # Inside
            [0.0, 0.0, 3.0],  # Above (outside)
        ]
    )

    sdf = prog(points)
    assert sdf.shape == (1, 2)
    assert sdf[0, 0] < 0  # Inside
    assert sdf[0, 1] > 0  # Outside


@pytest.mark.slow
def test_cylinder_mesh_extraction():
    """Test mesh extraction from cylinder."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/cylinder.yaml")

    verts_list, faces_list = prog.mesh(mesher="octree")

    assert isinstance(verts_list, list)
    assert isinstance(faces_list, list)
    verts = verts_list[0]
    faces = faces_list[0]
    assert verts.shape[1] == 3
    assert faces.shape[1] == 3
    assert verts.shape[0] > 0
    assert faces.shape[0] > 0


# ============================================================
# Transform operations tests
# ============================================================


def test_translate_moves_shape():
    """Test that translate moves a shape by the offset."""
    from torchcad.stdlib import sphere, translate

    s = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0, 0.0]]))
    moved = translate(s, offset=torch.tensor([[2.0, 0.0, 0.0]]))

    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],  # Was center, now outside
            [2.0, 0.0, 0.0],  # New center (on surface)
            [3.0, 0.0, 0.0],  # On surface (radius 1 from new center)
        ]
    )

    sdf = moved(points)

    assert sdf.shape == (1, 3)
    assert sdf[0, 0] > 0, "Original center should now be outside"
    assert torch.isclose(sdf[0, 1], torch.tensor(-1.0), atol=1e-5), (
        "New center should be inside (sdf=-1)"
    )
    assert torch.isclose(sdf[0, 2], torch.tensor(0.0), atol=1e-5), (
        "Should be on surface"
    )


def test_rotate_z_90_degrees():
    """Test rotation around Z axis by 90 degrees."""
    from torchcad.stdlib import box, rotate

    # Box elongated along X: size [3, 1, 1]
    b = box(size=torch.tensor([[3.0, 1.0, 1.0]]))
    rotated = rotate(b, axis="z", angle=torch.tensor([[90.0]]))  # degrees

    points = torch.tensor(
        [
            [
                0.0,
                1.4,
                0.0,
            ],  # Was outside (Y), now should be inside (elongated in Y after rotate)
            [1.4, 0.0, 0.0],  # Was inside (X), now should be outside
        ]
    )

    sdf = rotated(points)

    assert sdf.shape == (1, 2)
    assert sdf[0, 0] < 0, "Point along Y should now be inside (rotated box)"
    assert sdf[0, 1] > 0, "Point along X should now be outside (rotated box)"


def test_rotate_vector_matches_axis_angle():
    """rotation_vector along a coordinate axis = axis + angle (both in degrees)."""
    from torchcad.stdlib import box, rotate

    b = box(size=torch.tensor([[3.0, 1.0, 0.5]], dtype=torch.float64))
    points = torch.randn(1, 200, 3, dtype=torch.float64)
    for axis, vector in (
        ("x", [37.0, 0, 0]),
        ("y", [0, -80.0, 0]),
        ("z", [0, 0, 123.0]),
    ):
        by_axis = rotate(
            b, axis=axis, angle=torch.tensor([[sum(vector)]], dtype=torch.float64)
        )
        by_vector = rotate(
            b, rotation_vector=torch.tensor([vector], dtype=torch.float64)
        )
        torch.testing.assert_close(
            by_vector(points), by_axis(points), rtol=0, atol=1e-14
        )


def test_rotate_vector_general_axis():
    """A general rotation_vector = the matrix exponential of its skew matrix (in radians)."""
    from torchcad.stdlib import box, rotate

    b = box(size=torch.tensor([[3.0, 1.0, 0.5]], dtype=torch.float64))
    vector = torch.tensor([[30.0, -50.0, 70.0]], dtype=torch.float64)
    wx, wy, wz = (vector[0] * torch.pi / 180).tolist()
    skew = torch.tensor([[0, -wz, wy], [wz, 0, -wx], [-wy, wx, 0]], dtype=torch.float64)
    rotation = torch.linalg.matrix_exp(skew)
    points = torch.randn(1, 200, 3, dtype=torch.float64)
    expected = b(points @ rotation)  # each point turned by R^T, the inverse rotation
    torch.testing.assert_close(
        rotate(b, rotation_vector=vector)(points), expected, rtol=0, atol=1e-14
    )


def test_rotate_vector_zero_and_gradients():
    """The zero vector is the identity with finite gradients; gradcheck at a normal and a tiny angle."""
    from torchcad.stdlib import box, rotate

    b = box(size=torch.tensor([[3.0, 1.0, 0.5]], dtype=torch.float64))
    points = torch.randn(1, 20, 3, dtype=torch.float64)
    zero = torch.zeros(1, 3, dtype=torch.float64, requires_grad=True)
    values = rotate(b, rotation_vector=zero)(points)
    assert torch.equal(values, b(points))
    (gradient,) = torch.autograd.grad(values.sum(), zero)
    assert torch.isfinite(gradient).all()
    for start in ([[20.0, 10.0, -5.0]], [[1e-9, 0.0, 0.0]]):
        vector = torch.tensor(start, dtype=torch.float64, requires_grad=True)
        assert torch.autograd.gradcheck(
            lambda v: rotate(b, rotation_vector=v)(points), (vector,)
        )


def test_rotate_vector_mixed_dtypes_and_shared_points():
    """float32 params with float64 points, and batched params with points shared by all designs."""
    from torchcad.stdlib import box, rotate

    b = box(size=torch.tensor([[3.0, 1.0, 0.5]]).expand(2, 3))
    vectors = torch.tensor([[30.0, -50.0, 70.0], [0.0, 0.0, 45.0]])
    shared = torch.randn(1, 20, 3, dtype=torch.float64)
    values = rotate(b, rotation_vector=vectors)(shared)
    assert values.shape == (2, 20) and values.dtype == torch.float64
    single = box(size=torch.tensor([[3.0, 1.0, 0.5]]))
    for i in range(2):
        one = rotate(single, rotation_vector=vectors[i : i + 1])(shared.float())
        torch.testing.assert_close(values[i : i + 1].float(), one, rtol=0, atol=1e-6)


def test_rotate_vector_errors():
    """Both forms, neither form, and a 2D shape raise."""
    from torchcad.stdlib import circle, rotate, sphere

    s = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0, 0.0]]))
    with pytest.raises(ValueError, match="Give one"):
        rotate(
            s,
            axis="z",
            angle=torch.tensor([[1.0]]),
            rotation_vector=torch.tensor([[0.0, 0.0, 1.0]]),
        )
    with pytest.raises(ValueError, match="needs axis"):
        rotate(s)
    c = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )
    with pytest.raises(ValueError, match="3D shape"):
        rotate(c, rotation_vector=torch.tensor([[0.0, 0.0, 1.0]]))


def test_rotate_invalid_axis():
    """Test that invalid axis raises error."""
    from torchcad.stdlib import rotate, sphere

    s = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0, 0.0]]))

    try:
        rotate(s, axis="w", angle=torch.tensor([[0.0]]))
        assert False, "Should have raised ValueError for invalid axis"
    except ValueError as e:
        assert "axis" in str(e).lower()


def test_mirror_yz_reflects_shape():
    """Test that mirror across YZ plane reflects shape."""
    from torchcad.stdlib import mirror, sphere, translate

    # Sphere at [2, 0, 0]
    s = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0, 0.0]]))
    s_at_2 = translate(s, offset=torch.tensor([[2.0, 0.0, 0.0]]))

    # Mirror across YZ plane (x=0)
    reflected = mirror(s_at_2, plane="yz", offset=torch.tensor([[0.0]]))

    points = torch.tensor(
        [
            [
                -2.0,
                0.0,
                0.0,
            ],  # Should be inside reflected sphere (center of reflection)
            [
                2.0,
                0.0,
                0.0,
            ],  # Should be OUTSIDE (original position, but we only have reflection)
            [-1.0, 0.0, 0.0],  # On surface of reflected sphere
        ]
    )

    sdf = reflected(points)

    assert sdf.shape == (1, 3)
    assert sdf[0, 0] < 0, "Center of reflected sphere should be inside"
    assert sdf[0, 1] > 0, "Original position should be outside (mirror only reflects)"
    assert torch.isclose(sdf[0, 2], torch.tensor(0.0), atol=1e-5), (
        "Should be on surface"
    )


def test_mirror_with_offset():
    """Test mirror with non-zero offset."""
    from torchcad.stdlib import mirror, sphere, translate

    # Sphere at [3, 0, 0]
    s = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0, 0.0]]))
    s_at_3 = translate(s, offset=torch.tensor([[3.0, 0.0, 0.0]]))

    # Mirror across x=1 plane
    # Reflection: x' = 2*1 - 3 = -1
    reflected = mirror(s_at_3, plane="yz", offset=torch.tensor([[1.0]]))

    points = torch.tensor(
        [
            [-1.0, 0.0, 0.0],  # Center of reflected sphere
            [0.0, 0.0, 0.0],  # On surface of reflected sphere (radius 1 from -1)
        ]
    )

    sdf = reflected(points)

    assert sdf.shape == (1, 2)
    assert torch.isclose(sdf[0, 0], torch.tensor(-1.0), atol=1e-5), (
        "Should be at center"
    )
    assert torch.isclose(sdf[0, 1], torch.tensor(0.0), atol=1e-5), (
        "Should be on surface"
    )


def test_mirror_invalid_plane():
    """Test that invalid plane raises error."""
    from torchcad.stdlib import mirror, sphere

    s = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0, 0.0]]))

    try:
        mirror(s, plane="ab", offset=torch.tensor([[0.0]]))
        assert False, "Should have raised ValueError for invalid plane"
    except ValueError as e:
        assert "plane" in str(e).lower()


def test_translate_yaml():
    """Test loading translate from YAML."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/translate.yaml")

    points = torch.tensor(
        [
            [2.0, 0.0, 0.0],  # At offset (inside)
            [0.0, 0.0, 0.0],  # At origin (outside)
        ]
    )

    sdf = prog(points)
    assert sdf.shape == (1, 2)
    assert sdf[0, 0] < 0, "Should be inside at offset"
    assert sdf[0, 1] > 0, "Should be outside at origin"


def test_rotate_yaml():
    """Test loading rotate from YAML."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/rotate.yaml")

    # Just verify it loads and can be evaluated
    points = torch.tensor([[0.0, 0.0, 0.0]])
    sdf = prog(points)
    assert sdf.shape == (1, 1)


def test_mirror_yaml():
    """Test loading mirror from YAML (multi-body output)."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/mirror.yaml")

    assert prog.is_multi_body
    assert prog.body_names == ["half_sphere", "reflected"]

    points = torch.tensor(
        [
            [1.0, 0.0, 0.0],  # Inside half_sphere
            [-1.0, 0.0, 0.0],  # Inside reflected
        ]
    )

    sdf = prog(points)
    assert isinstance(sdf, dict)
    assert "half_sphere" in sdf
    assert "reflected" in sdf
    assert sdf["half_sphere"][0, 0] < 0, "Should be inside half_sphere"
    assert sdf["reflected"][0, 1] < 0, "Should be inside reflected"


def test_mirror_merged_yaml():
    """Test loading merged mirror from YAML."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/mirror_merged.yaml")

    assert not prog.is_multi_body

    points = torch.tensor(
        [
            [1.0, 0.0, 0.0],  # Inside original
            [-1.0, 0.0, 0.0],  # Inside reflected
            [0.0, 0.0, 0.0],  # Between them (outside both individual spheres)
        ]
    )

    sdf = prog(points)
    assert sdf.shape == (1, 3)
    assert sdf[0, 0] < 0, "Should be inside merged (original part)"
    assert sdf[0, 1] < 0, "Should be inside merged (reflected part)"
    assert sdf[0, 2] > 0, "Should be outside (gap between spheres)"


@pytest.mark.slow
def test_transform_mesh_extraction():
    """Test that transforms produce valid meshes."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/translate.yaml")

    verts_list, faces_list = prog.mesh(mesher="octree")

    assert isinstance(verts_list, list)
    assert isinstance(faces_list, list)
    verts = verts_list[0]
    faces = faces_list[0]
    assert verts.shape[1] == 3
    assert faces.shape[1] == 3
    assert verts.shape[0] > 0
    assert faces.shape[0] > 0


# ============================================================
# Smooth Boolean Operations tests
# ============================================================


def test_blend_union_basic():
    """Test blend_union creates rounded blend between shapes."""
    from torchcad.stdlib import blend_union, sphere, union

    s1 = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0, 0.0]]))
    s2 = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[1.5, 0.0, 0.0]]))

    hard = union(s1, s2)
    smooth = blend_union(s1, s2, kind="exp", k=5.0)

    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],  # Inside s1
            [1.5, 0.0, 0.0],  # Inside s2
            [0.75, 0.0, 0.0],  # Midpoint between centers
            [3.0, 0.0, 0.0],  # Outside both
        ]
    )

    sdf_hard = hard(points)
    sdf_smooth = smooth(points)

    # Both should agree on inside/outside
    assert sdf_smooth[0, 0] < 0, "Inside s1"
    assert sdf_smooth[0, 1] < 0, "Inside s2"
    assert sdf_smooth[0, 2] < 0, "In blend region"
    assert sdf_smooth[0, 3] > 0, "Outside both"

    # Smooth should be <= hard min (smooth min is always <= hard min)
    assert torch.all(sdf_smooth <= sdf_hard + 1e-5), "Smooth min <= hard min"


def test_blend_union_k_affects_blend():
    """Test that k parameter affects blend amount."""
    from torchcad.stdlib import blend_union, sphere

    s1 = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0, 0.0]]))
    s2 = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[1.5, 0.0, 0.0]]))

    # Lower k = more blending
    smooth_low_k = blend_union(s1, s2, kind="exp", k=2.0)
    # Higher k = less blending (closer to hard min)
    smooth_high_k = blend_union(s1, s2, kind="exp", k=50.0)

    # Point at midpoint between spheres
    midpoint = torch.tensor([[0.75, 0.0, 0.0]])

    sdf_low = smooth_low_k(midpoint)
    sdf_high = smooth_high_k(midpoint)

    # Lower k should give more negative (more "inside") value due to blend
    assert sdf_low[0, 0] < sdf_high[0, 0], "Lower k should give more blending"


def test_blend_union_nary():
    """Test blend_union with 3+ shapes."""
    from torchcad.stdlib import blend_union, sphere

    s1 = sphere(radius=torch.tensor([[0.5]]), center=torch.tensor([[-1.0, 0.0, 0.0]]))
    s2 = sphere(radius=torch.tensor([[0.5]]), center=torch.tensor([[0.0, 0.0, 0.0]]))
    s3 = sphere(radius=torch.tensor([[0.5]]), center=torch.tensor([[1.0, 0.0, 0.0]]))

    combined = blend_union(s1, s2, s3, kind="exp", k=5.0)

    points = torch.tensor(
        [
            [-1.0, 0.0, 0.0],  # Inside s1
            [0.0, 0.0, 0.0],  # Inside s2
            [1.0, 0.0, 0.0],  # Inside s3
            [2.0, 0.0, 0.0],  # Outside all
        ]
    )

    sdf = combined(points)

    assert sdf[0, 0] < 0
    assert sdf[0, 1] < 0
    assert sdf[0, 2] < 0
    assert sdf[0, 3] > 0


def test_smooth_intersection_basic():
    """Test smooth_intersection creates rounded corners."""
    from torchcad.stdlib import box, smooth_intersection, sphere

    s = sphere(radius=torch.tensor([[1.5]]), center=torch.tensor([[0.0, 0.0, 0.0]]))
    b = box(
        size=torch.tensor([[2.0, 2.0, 2.0]]), center=torch.tensor([[0.0, 0.0, 0.0]])
    )

    combined = smooth_intersection(s, b, k=10.0)

    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],  # Inside both (center)
            [0.9, 0.9, 0.9],  # Corner region
        ]
    )

    sdf = combined(points)

    assert sdf[0, 0] < 0, "Center should be inside"
    # Corner point: inside box but should be outside intersection
    # (sphere radius 1.5, corner distance from origin = sqrt(3)*0.9 ~ 1.56)
    assert sdf[0, 1] > 0, "Corner should be outside (sphere clips it)"


def test_smooth_difference_basic():
    """Test smooth_difference creates rounded hole edges."""
    from torchcad.stdlib import box, difference, smooth_difference, sphere

    cube = box(
        size=torch.tensor([[2.0, 2.0, 2.0]]), center=torch.tensor([[0.0, 0.0, 0.0]])
    )
    hole = sphere(radius=torch.tensor([[0.5]]), center=torch.tensor([[0.0, 0.0, 0.0]]))

    hard = difference(cube, hole)
    smooth = smooth_difference(cube, hole, k=8.0)

    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],  # Inside hole (outside result)
            [0.8, 0.0, 0.0],  # Inside cube, outside hole
            [1.5, 0.0, 0.0],  # Outside cube
        ]
    )

    hard(points)
    sdf_smooth = smooth(points)

    # Both should agree on inside/outside qualitatively
    assert sdf_smooth[0, 0] > 0, "Inside hole should be outside result"
    assert sdf_smooth[0, 1] < 0, "Inside cube wall should be inside result"
    assert sdf_smooth[0, 2] > 0, "Outside cube should be positive"


def test_smooth_difference_nary():
    """Test smooth_difference with multiple subtractions."""
    from torchcad.stdlib import box, smooth_difference, sphere

    cube = box(
        size=torch.tensor([[3.0, 3.0, 3.0]]), center=torch.tensor([[0.0, 0.0, 0.0]])
    )
    hole1 = sphere(
        radius=torch.tensor([[0.3]]), center=torch.tensor([[-0.5, 0.0, 0.0]])
    )
    hole2 = sphere(radius=torch.tensor([[0.3]]), center=torch.tensor([[0.5, 0.0, 0.0]]))

    swiss_cheese = smooth_difference(cube, hole1, hole2, k=5.0)

    points = torch.tensor(
        [
            [-0.5, 0.0, 0.0],  # Inside hole1
            [0.5, 0.0, 0.0],  # Inside hole2
            [0.0, 0.0, 0.0],  # Between holes
        ]
    )

    sdf = swiss_cheese(points)

    assert sdf[0, 0] > 0, "Inside hole1 should be positive"
    assert sdf[0, 1] > 0, "Inside hole2 should be positive"
    assert sdf[0, 2] < 0, "Between holes should be negative"


def test_inverse_shape():
    """Test inverse flips inside/outside."""
    from torchcad.stdlib import inverse, sphere

    s = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0, 0.0]]))
    s_inv = inverse(s)

    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],  # Inside original (outside inverted)
            [2.0, 0.0, 0.0],  # Outside original (inside inverted)
        ]
    )

    sdf_orig = s(points)
    sdf_inv = s_inv(points)

    # Inverted should be negation
    assert torch.allclose(sdf_inv, -sdf_orig)

    assert sdf_inv[0, 0] > 0, "Origin should be outside inverted sphere"
    assert sdf_inv[0, 1] < 0, "Point outside sphere should be inside inverted"


def test_blend_union_requires_k():
    """Test that blend_union requires k parameter."""
    from torchcad.stdlib import blend_union, sphere

    s1 = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0, 0.0]]))
    s2 = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0, 0.0]]))

    try:
        blend_union(s1, s2, kind="exp")  # Missing k
        assert False, "Should have raised ValueError for missing k"
    except ValueError:
        pass  # Expected


def test_blend_union_requires_positive_k():
    """Test that blend_union requires positive k."""
    from torchcad.stdlib import blend_union, sphere

    s1 = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0, 0.0]]))
    s2 = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0, 0.0]]))

    try:
        blend_union(s1, s2, kind="exp", k=-1.0)
        assert False, "Should have raised ValueError for negative k"
    except ValueError as e:
        assert "k > 0" in str(e)

    try:
        blend_union(s1, s2, kind="exp", k=0.0)
        assert False, "Should have raised ValueError for zero k"
    except ValueError as e:
        assert "k > 0" in str(e)


def test_blend_union_yaml():
    """Test blend_union from YAML."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/blend_union.yaml")

    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],  # Inside first sphere
            [3.0, 0.0, 0.0],  # Outside both
        ]
    )

    sdf = prog(points)
    assert sdf.shape == (1, 2)
    assert sdf[0, 0] < 0, "Inside sphere"
    assert sdf[0, 1] > 0, "Outside both"


def test_smooth_intersection_yaml():
    """Test smooth_intersection from YAML."""
    prog = CADProgram.load_from_yaml(
        "tests/programs/core/yaml/smooth_intersection.yaml"
    )

    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],  # Center (inside both)
        ]
    )

    sdf = prog(points)
    assert sdf.shape == (1, 1)
    assert sdf[0, 0] < 0, "Center should be inside"


def test_smooth_difference_yaml():
    """Test smooth_difference from YAML."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/smooth_difference.yaml")

    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],  # Inside hole
            [0.9, 0.0, 0.0],  # Inside cube wall
        ]
    )

    sdf = prog(points)
    assert sdf.shape == (1, 2)
    assert sdf[0, 0] > 0, "Inside hole should be positive"
    assert sdf[0, 1] < 0, "Inside wall should be negative"


def test_blend_union_yaml_missing_k():
    """Test that YAML blend_union without k raises clear error."""
    import os
    import tempfile

    # Create a temporary YAML without k - note batch_size is required
    yaml_content = """
name: "test"
bounds:
  x: [-2.0, 2.0]
  y: [-2.0, 2.0]
  z: [-2.0, 2.0]
  resolution: 32
  batch_size: 1
shapes:
  s1:
    type: sphere
    radius: 1.0
    center: [0, 0, 0]
  s2:
    type: sphere
    radius: 1.0
    center: [1, 0, 0]
  combined:
    type: blend_union
    kind: exp
    shapes: [s1, s2]
output: combined
"""

    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
        f.write(yaml_content)
        temp_path = f.name

    try:
        prog = CADProgram.load_from_yaml(temp_path)
        # Trigger shape building by calling the program
        prog(torch.tensor([[0.0, 0.0, 0.0]]))
        assert False, "Should have raised ValueError for missing k"
    except ValueError as e:
        assert "k" in str(e).lower()
    finally:
        os.unlink(temp_path)


@pytest.mark.slow
def test_smooth_boolean_mesh_extraction():
    """Test that smooth booleans produce valid meshes."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/blend_union.yaml")

    verts_list, faces_list = prog.mesh(mesher="octree")

    assert isinstance(verts_list, list)
    assert isinstance(faces_list, list)
    verts = verts_list[0]
    faces = faces_list[0]
    assert verts.shape[1] == 3
    assert faces.shape[1] == 3
    assert verts.shape[0] > 0
    assert faces.shape[0] > 0


def test_blend_union_gradient():
    """Test that blend_union has continuous gradients."""
    from torchcad.stdlib import blend_union, sphere

    s1 = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0, 0.0]]))
    s2 = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[1.5, 0.0, 0.0]]))
    blended = blend_union(s1, s2, kind="exp", k=5.0)

    # Point at boundary region
    points = torch.tensor([[0.75, 0.0, 0.0]], requires_grad=True)

    sdf = blended(points)
    sdf.backward()

    # Should have valid gradients
    assert points.grad is not None
    assert not torch.isnan(points.grad).any()
    assert not torch.isinf(points.grad).any()


# ============================================================
# Revolve operation tests
# ============================================================


def test_revolve_circle_creates_torus():
    """Test that revolving a circle around Y axis creates a torus."""
    from torchcad.stdlib import circle, revolve

    # Circle at x=2 in XY plane (minor radius 0.5)
    c = circle(
        radius=torch.tensor([[0.5]]), center=torch.tensor([[2.0, 0.0]]), plane="xy"
    )
    torus = revolve(
        c,
        axis="y",
        start_angle=torch.tensor([[0.0]]),
        end_angle=torch.tensor([[360.0]]),
    )

    points = torch.tensor(
        [
            [2.0, 0.0, 0.0],  # On the circle center = inside torus
            [2.5, 0.0, 0.0],  # On outer surface of torus
            [1.5, 0.0, 0.0],  # On inner surface of torus
            [0.0, 0.0, 0.0],  # At origin (inside hole of torus)
            [0.0, 0.0, 2.0],  # On the other side (z=2), inside torus
        ]
    )

    sdf = torus(points)

    assert sdf.shape == (1, 5)
    assert sdf[0, 0] < 0, "Circle center should be inside torus"
    assert torch.isclose(sdf[0, 1], torch.tensor(0.0), atol=0.1), (
        "Should be on outer surface"
    )
    assert torch.isclose(sdf[0, 2], torch.tensor(0.0), atol=0.1), (
        "Should be on inner surface"
    )
    assert sdf[0, 3] > 0, "Origin should be outside (torus hole)"
    assert sdf[0, 4] < 0, "Point at z=2 should be inside torus"


def test_revolve_full_360():
    """Test that 0→360 creates a full revolution."""
    import math

    from torchcad.stdlib import circle, revolve

    c = circle(
        radius=torch.tensor([[0.5]]), center=torch.tensor([[2.0, 0.0]]), plane="xy"
    )
    torus = revolve(
        c,
        axis="y",
        start_angle=torch.tensor([[0.0]]),
        end_angle=torch.tensor([[360.0]]),
    )

    # Check points all around
    angles = [0, 90, 180, 270]
    for angle in angles:
        rad = angle * math.pi / 180
        x = 2 * math.cos(rad)
        z = 2 * math.sin(rad)
        point = torch.tensor([[float(x), 0.0, float(z)]])
        sdf = torus(point)
        assert sdf[0, 0] < 0, f"Point at {angle}° should be inside torus"


def test_revolve_partial_angle():
    """Test partial revolution (90°) with end caps."""
    import math

    from torchcad.stdlib import circle, revolve

    c = circle(
        radius=torch.tensor([[0.5]]), center=torch.tensor([[2.0, 0.0]]), plane="xy"
    )
    quarter = revolve(
        c, axis="y", start_angle=torch.tensor([[0.0]]), end_angle=torch.tensor([[90.0]])
    )

    # Use points slightly inside the angular range (not exactly on boundaries)
    # Angle 45° is clearly inside [0°, 90°]
    cos45 = math.cos(math.radians(45))
    sin45 = math.sin(math.radians(45))

    points = torch.tensor(
        [
            [2.0 * cos45, 0.0, 2.0 * sin45],  # At angle=45°, inside
            [-2.0, 0.0, 0.0],  # At angle=180°, OUTSIDE
            [0.0, 0.0, -2.0],  # At angle=270°, OUTSIDE
            [2.0 * cos45, 0.0, -2.0 * sin45],  # At angle=-45° (315°), OUTSIDE
        ]
    )

    sdf = quarter(points)

    assert sdf.shape == (1, 4)
    assert sdf[0, 0] < 0, "Point at 45° should be inside quarter torus"
    assert sdf[0, 1] > 0, "Point at 180° should be outside quarter torus"
    assert sdf[0, 2] > 0, "Point at 270° should be outside quarter torus"
    assert sdf[0, 3] > 0, "Point at 315° should be outside quarter torus"


def test_revolve_invalid_axis_raises():
    """Test that invalid axis raises error."""
    from torchcad.stdlib import circle, revolve

    c = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[2.0, 0.0]]), plane="xy"
    )

    try:
        revolve(
            c,
            axis="w",
            start_angle=torch.tensor([[0.0]]),
            end_angle=torch.tensor([[360.0]]),
        )
        assert False, "Should have raised ValueError for invalid axis"
    except ValueError as e:
        assert "axis" in str(e).lower()


def test_revolve_zero_angle_raises():
    """Test that zero-degree revolution (start ≈ end) raises error."""
    from torchcad.stdlib import circle, revolve

    c = circle(
        radius=torch.tensor([[0.5]]), center=torch.tensor([[2.0, 0.0]]), plane="xy"
    )

    # Any case where |start - end| < 1e-6 should raise
    test_cases = [
        (0, 0),
        (360, 360),
        (45, 45),
        (123.456, 123.456),
    ]

    for start, end in test_cases:
        try:
            revolve(
                c,
                axis="y",
                start_angle=torch.tensor([[float(start)]]),
                end_angle=torch.tensor([[float(end)]]),
            )
            assert False, f"Should have raised ValueError for {start}→{end}"
        except ValueError as e:
            # Check for the key message content
            assert "start_angle != end_angle" in str(e) or "0 degree revolution" in str(
                e
            )

    # But 0→360 should work (full revolution)
    torus = revolve(
        c,
        axis="y",
        start_angle=torch.tensor([[0.0]]),
        end_angle=torch.tensor([[360.0]]),
    )
    assert torus is not None

    # And 360→0 should also work (full revolution in opposite direction)
    torus2 = revolve(
        c,
        axis="y",
        start_angle=torch.tensor([[360.0]]),
        end_angle=torch.tensor([[0.0]]),
    )
    assert torus2 is not None


def test_revolve_invalid_plane_raises():
    """Test that incompatible plane/axis raises clear error."""
    from torchcad.stdlib import circle, revolve

    # Circle in YZ plane cannot be revolved around Y (plane must contain axis)
    c_yz = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="yz"
    )

    try:
        # YZ plane doesn't contain 'z', so this should fail
        # Wait - YZ does contain 'z'. Let me check the valid combos:
        # axis=z -> valid planes are xz, yz. So yz IS valid for z.
        # Let me try with axis=x and plane=yz (yz doesn't contain 'x')
        revolve(
            c_yz,
            axis="x",
            start_angle=torch.tensor([[0.0]]),
            end_angle=torch.tensor([[360.0]]),
        )
        assert False, "Should have raised ValueError for incompatible plane"
    except ValueError as e:
        assert "plane" in str(e).lower()


def test_revolve_requires_2d_shape():
    """Test that revolve requires a 2D shape with plane attribute."""
    from torchcad.stdlib import revolve, sphere

    s = sphere(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0, 0.0]])
    )  # 3D shape, no plane

    try:
        revolve(
            s,
            axis="y",
            start_angle=torch.tensor([[0.0]]),
            end_angle=torch.tensor([[360.0]]),
        )
        assert False, "Should have raised ValueError for 3D shape"
    except ValueError as e:
        assert "plane" in str(e).lower() or "2d" in str(e).lower()


def test_revolve_different_axes():
    """Test revolve around different axes."""
    from torchcad.stdlib import circle, revolve

    # Around X: circle in XY plane
    c_xy = circle(
        radius=torch.tensor([[0.5]]), center=torch.tensor([[0.0, 2.0]]), plane="xy"
    )
    torus_x = revolve(
        c_xy,
        axis="x",
        start_angle=torch.tensor([[0.0]]),
        end_angle=torch.tensor([[360.0]]),
    )

    # Point at (0, 2, 0) should be inside (circle center)
    point = torch.tensor([[0.0, 2.0, 0.0]])
    sdf = torus_x(point)
    assert sdf[0, 0] < 0, "Circle center should be inside when revolved around X"

    # Around Z: circle in XZ plane
    c_xz = circle(
        radius=torch.tensor([[0.5]]), center=torch.tensor([[2.0, 0.0]]), plane="xz"
    )
    torus_z = revolve(
        c_xz,
        axis="z",
        start_angle=torch.tensor([[0.0]]),
        end_angle=torch.tensor([[360.0]]),
    )

    # Point at (2, 0, 0) should be inside
    point = torch.tensor([[2.0, 0.0, 0.0]])
    sdf = torus_z(point)
    assert sdf[0, 0] < 0, "Circle center should be inside when revolved around Z"


def test_revolve_preserves_batch_size():
    """Test that revolve preserves the input shape's batch size."""
    from torchcad.stdlib import circle, revolve

    # Batched circle with different radii - all params must have same batch size
    radii = torch.tensor([[0.3], [0.4], [0.5]])
    centers = torch.tensor([[2.0, 0.0], [2.0, 0.0], [2.0, 0.0]])  # Match batch size
    c = circle(radius=radii, center=centers, plane="xy")

    assert c.batch_size == 3

    torus = revolve(
        c,
        axis="y",
        start_angle=torch.tensor([[0.0]]),
        end_angle=torch.tensor([[360.0]]),
    )
    assert torus.batch_size == 3


def test_revolve_yaml_complex():
    """Test loading complex revolve example from YAML."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/revolve_complex.yaml")

    # Just verify it loads and can be evaluated
    points = torch.tensor([[2.0, 0.0, 0.0]])
    sdf = prog(points)
    assert sdf.shape == (1, 1)


def test_revolve_yaml_crossing():
    """Test loading crossing axis example from YAML."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/revolve_crossing.yaml")

    # Just verify it loads and can be evaluated
    points = torch.tensor([[0.0, 1.0, 0.0]])
    sdf = prog(points)
    assert sdf.shape == (1, 1)


def test_revolve_mesh_extraction():
    """Test that revolve produces valid meshes."""
    from torchcad.stdlib import circle, revolve

    c = circle(
        radius=torch.tensor([[0.5]]), center=torch.tensor([[2.0, 0.0]]), plane="xy"
    )
    torus = revolve(
        c,
        axis="y",
        start_angle=torch.tensor([[0.0]]),
        end_angle=torch.tensor([[360.0]]),
    )

    verts_list, faces_list = torus.get_mesh(
        xyz_min=(-3, -1, -3), xyz_max=(3, 1, 3), resolution=32, mesher="octree"
    )

    assert isinstance(verts_list, list)
    assert isinstance(faces_list, list)
    verts = verts_list[0]
    faces = faces_list[0]
    assert verts.shape[1] == 3
    assert faces.shape[1] == 3
    assert verts.shape[0] > 0
    assert faces.shape[0] > 0


def test_revolve_gradient():
    """Test that revolve has valid gradients."""
    from torchcad.stdlib import circle, revolve

    c = circle(
        radius=torch.tensor([[0.5]]), center=torch.tensor([[2.0, 0.0]]), plane="xy"
    )
    torus = revolve(
        c,
        axis="y",
        start_angle=torch.tensor([[0.0]]),
        end_angle=torch.tensor([[360.0]]),
    )

    points = torch.tensor([[2.0, 0.0, 0.0]], requires_grad=True)

    sdf = torus(points)
    sdf.backward()

    assert points.grad is not None
    assert not torch.isnan(points.grad).any()
    assert not torch.isinf(points.grad).any()


# ============================================================
# Shell operation tests
# ============================================================


def assert_sdf_close(actual: torch.Tensor, expected: float, msg: str) -> None:
    torch.testing.assert_close(
        actual,
        torch.full_like(actual, expected),
        msg=f"{msg}\n\nActual sdf: {actual}",
    )


def test_inward_shell_yield_correct_sdf():
    """Test shell with inward mode hollows out a box preservin the outer dimensions."""
    from torchcad.stdlib import ShellMode, box, shell

    b = box(size=torch.tensor([[2.0, 2.0, 2.0]]))
    s = shell(b, 0.5, mode=ShellMode.Inward)

    original_surface = torch.tensor(
        [[1.0, 1.0, 1.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 1.0]]
    )
    assert_sdf_close(
        s(original_surface),
        0.0,
        "Original surface should be part of the surface of the shell",
    )
    inner_surface = torch.tensor([[0.5, 0.5, 0.5], [0.5, 0.0, 0.0], [-0.5, 0.0, 1.0]])
    assert_sdf_close(
        s(inner_surface),
        0.0,
        "Inner surface should be part of the surface of the shell",
    )
    interior_points = torch.tensor(
        [[0.75, 0.75, 0.75], [0.75, 0.0, 0.0], [-0.75, 0.0, 0.75]]
    )
    assert_sdf_close(
        s(interior_points), -0.25, "Interior points should have sdf(p) = -0.25"
    )

    exterior_points = torch.tensor(
        [
            [1.0, 1.25, 1.0],
            [1.25, 0.0, 0.0],
            [-1.25, 0.0, 1.0],
            [0.25, 0.25, 0.25],
            [0.25, 0.0, 0.0],
            [-0.25, 0.0, 0.25],
        ]
    )
    assert_sdf_close(
        s(exterior_points), 0.25, "Exterior points should have sdf(p) = 0.25"
    )


def test_outward_shell_yield_correct_sdf():
    """Test shell with inward mode hollows out a box preservin the outer dimensions."""
    from torchcad.stdlib import ShellMode, box, shell

    b = box(size=torch.tensor([[2.0, 2.0, 2.0]]))
    s = shell(b, 0.5, mode=ShellMode.Outward)

    original_surface = torch.tensor(
        [[1.0, 1.0, 1.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 1.0]]
    )
    assert_sdf_close(
        s(original_surface),
        0.0,
        "Original surface should be part of the surface of the shell",
    )
    outer_surface = torch.tensor([[1.5, 1.0, 1.0], [1.5, 0.0, 0.0], [-1.5, 0.0, 1.0]])
    assert_sdf_close(
        s(outer_surface),
        0.0,
        "Outer surface should be part of the surface of the shell",
    )
    interior_points = torch.tensor(
        [[1.25, 1.0, 1.0], [1.25, 0.0, 0.0], [-1.0, 0.0, 1.25]]
    )
    assert_sdf_close(
        s(interior_points), -0.25, "Interior points should have sdf(p) = -0.25"
    )

    exterior_points = torch.tensor(
        [
            [1.0, 1.75, 1.0],
            [1.75, 0.0, 0.0],
            [-1.75, 0.0, 1.0],
            [0.75, 0.75, 0.75],
            [0.75, 0.0, 0.0],
            [-0.75, 0.0, 0.75],
        ]
    )
    assert_sdf_close(
        s(exterior_points), 0.25, "Exterior points should have sdf(p) = 0.25"
    )


def test_symmetric_shell_yield_correct_sdf():
    """Test shell with inward mode hollows out a box preservin the outer dimensions."""
    from torchcad.stdlib import ShellMode, box, shell

    b = box(size=torch.tensor([[2.0, 2.0, 2.0]]))
    s = shell(b, 0.5, mode=ShellMode.Symmetric)

    original_surface = torch.tensor(
        [[1.0, 1.0, 1.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 1.0]]
    )
    assert_sdf_close(
        s(original_surface),
        -0.25,
        "Original surface should be at sdf(p) = -0.25",
    )
    outer_surface = torch.tensor(
        [[1.25, 1.0, 1.0], [1.25, 0.0, 0.0], [-1.25, 0.0, 1.0]]
    )
    assert_sdf_close(
        s(outer_surface),
        0.0,
        "Outer surface should be part of the surface of the shell",
    )
    inner_surface = torch.tensor(
        [[0.75, 0.75, 0.75], [0.75, 0.0, 0.0], [-0.75, 0.0, 0.75]]
    )
    assert_sdf_close(
        s(inner_surface),
        0.0,
        "Inner surface should be part of the surface of the shell",
    )

    exterior_points = torch.tensor(
        [
            [1.0, 1.5, 1.0],
            [1.5, 0.0, 0.0],
            [-1.5, 0.0, 1.0],
            [0.5, 0.5, 0.5],
            [0.5, 0.0, 0.0],
            [-0.5, 0.0, 0.5],
        ]
    )
    assert_sdf_close(
        s(exterior_points), 0.25, "Exterior points should have sdf(p) = 0.25"
    )


def test_inward_shell_yield_correct_sdf_2d():
    """Test shell with inward mode hollows out a rectangle preservin the outer dimensions."""
    from torchcad.stdlib import ShellMode, rectangle, shell

    b = rectangle(size=torch.tensor([[2.0, 2.0]]), plane="xy")
    s = shell(b, 0.5, mode=ShellMode.Inward)

    original_surface = torch.tensor([[1.0, 1.0], [1.0, 0.0], [-1.0, 0.0]])
    assert_sdf_close(
        s(original_surface),
        0.0,
        "Original surface should be part of the surface of the shell",
    )
    inner_surface = torch.tensor([[0.5, 0.5], [0.5, 0.0], [-0.5, 1.0]])
    assert_sdf_close(
        s(inner_surface),
        0.0,
        "Inner surface should be part of the surface of the shell",
    )
    interior_points = torch.tensor([[0.75, 0.75], [0.75, 0.0], [-0.75, 0.75]])
    assert_sdf_close(
        s(interior_points), -0.25, "Interior points should have sdf(p) = -0.25"
    )

    exterior_points = torch.tensor(
        [
            [1.0, 1.25],
            [1.25, 0.0],
            [-1.25, 1.0],
            [0.25, 0.25],
            [0.25, 0.0],
            [-0.25, 0.25],
        ]
    )
    assert_sdf_close(
        s(exterior_points), 0.25, "Exterior points should have sdf(p) = 0.25"
    )


def test_outward_shell_yield_correct_sdf_2d():
    """Test shell with inward mode hollows out a box preservin the outer dimensions."""
    from torchcad.stdlib import ShellMode, rectangle, shell

    b = rectangle(size=torch.tensor([[2.0, 2.0]]), plane="xy")
    s = shell(b, 0.5, mode=ShellMode.Outward)

    original_surface = torch.tensor([[1.0, 1.0], [1.0, 0.0], [-1.0, 1.0]])
    assert_sdf_close(
        s(original_surface),
        0.0,
        "Original surface should be part of the surface of the shell",
    )
    outer_surface = torch.tensor([[1.5, 1.0], [1.5, 0.0], [-1.5, 1.0]])
    assert_sdf_close(
        s(outer_surface),
        0.0,
        "Outer surface should be part of the surface of the shell",
    )
    interior_points = torch.tensor([[1.25, 1.0], [1.25, 0.0], [-1.0, 1.25]])
    assert_sdf_close(
        s(interior_points), -0.25, "Interior points should have sdf(p) = -0.25"
    )

    exterior_points = torch.tensor(
        [
            [1.0, 1.75],
            [1.75, 0.0],
            [-1.75, 1.0],
            [0.75, 0.75],
            [0.75, 0.0],
            [-0.75, 0.75],
        ]
    )
    assert_sdf_close(
        s(exterior_points), 0.25, "Exterior points should have sdf(p) = 0.25"
    )


def test_symmetric_shell_yield_correct_sdf_2d():
    """Test shell with inward mode hollows out a box preservin the outer dimensions."""
    from torchcad.stdlib import ShellMode, rectangle, shell

    b = rectangle(size=torch.tensor([[2.0, 2.0]]), plane="xy")
    s = shell(b, 0.5, mode=ShellMode.Symmetric)

    original_surface = torch.tensor([[1.0, 1.0], [1.0, 0.0], [-1.0, 1.0]])
    assert_sdf_close(
        s(original_surface),
        -0.25,
        "Original surface should be at sdf(p) = -0.25",
    )
    outer_surface = torch.tensor([[1.25, 1.0], [1.25, 0.0], [-1.25, 1.0]])
    assert_sdf_close(
        s(outer_surface),
        0.0,
        "Outer surface should be part of the surface of the shell",
    )
    inner_surface = torch.tensor([[0.75, 0.75], [0.75, 0.0], [-0.75, 0.75]])
    assert_sdf_close(
        s(inner_surface),
        0.0,
        "Inner surface should be part of the surface of the shell",
    )

    exterior_points = torch.tensor(
        [
            [1.0, 1.5],
            [1.5, 0.0],
            [-1.5, 1.0],
            [0.5, 0.5],
            [0.5, 0.0],
            [-0.5, 0.5],
        ]
    )
    assert_sdf_close(
        s(exterior_points), 0.25, "Exterior points should have sdf(p) = 0.25"
    )


# =============================================================================
# 2D Validation Tests
# =============================================================================


def test_rotate_2d_invalid_axis():
    """Test that rotating 2D shape around non-perpendicular axis raises error."""
    from torchcad.stdlib import circle, rotate

    c = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )

    # XY plane should only allow rotation around Z
    try:
        rotate(c, axis="x", angle=torch.tensor([[45.0]]))
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "Cannot rotate XY-plane shape around X axis" in str(e)

    try:
        rotate(c, axis="y", angle=torch.tensor([[45.0]]))
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "Cannot rotate XY-plane shape around Y axis" in str(e)

    # This should work (Z is perpendicular to XY)
    rotated = rotate(c, axis="z", angle=torch.tensor([[45.0]]))
    assert rotated is not None


def test_rotate_batched_angles():
    """Test B=3 box rotated by [0, 45, 90] degrees around z."""
    from torchcad.stdlib import box, rotate

    # B=3 box (same size repeated)
    b = box(size=torch.tensor([[3.0, 1.0, 1.0], [3.0, 1.0, 1.0], [3.0, 1.0, 1.0]]))
    angles = torch.tensor([[0.0], [45.0], [90.0]])
    rotated = rotate(b, axis="z", angle=angles)

    assert rotated.batch_size == 3

    # Point at (1.4, 0, 0): inside unrotated box (half-size X=1.5), outside 90deg rotated box
    points = torch.tensor(
        [
            [1.4, 0.0, 0.0],
            [0.0, 1.4, 0.0],
        ]
    )

    sdf = rotated(points)
    assert sdf.shape == (3, 2)

    # Batch 0 (0 degrees): point (1.4,0,0) inside, point (0,1.4,0) outside
    assert sdf[0, 0] < 0, "Batch 0: (1.4,0,0) should be inside unrotated box"
    assert sdf[0, 1] > 0, "Batch 0: (0,1.4,0) should be outside unrotated box"

    # Batch 2 (90 degrees): box now elongated along Y, so (1.4,0,0) outside, (0,1.4,0) inside
    assert sdf[2, 0] > 0, "Batch 2: (1.4,0,0) should be outside 90deg rotated box"
    assert sdf[2, 1] < 0, "Batch 2: (0,1.4,0) should be inside 90deg rotated box"


def test_rotate_batched_angle_with_unbatched_shape():
    """Test B=1 shape + B=4 angle raises ValueError (strict batching)."""
    from torchcad.stdlib import rotate, sphere

    s = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0, 0.0]]))
    angles = torch.tensor([[0.0], [30.0], [60.0], [90.0]])

    try:
        rotate(s, axis="z", angle=angles)
        assert False, "Should have raised ValueError for batch size mismatch"
    except ValueError as e:
        assert "batch size" in str(e).lower()


def test_rotate_batched_shape_with_batched_angle():
    """Test B=3 shape (via batched params) + B=3 angle produces [3, N]."""
    from torchcad.stdlib import rotate, sphere

    # B=3 sphere with different radii
    radii = torch.tensor([[0.5], [1.0], [1.5]])
    centers = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    s = sphere(radius=radii, center=centers)

    angles = torch.tensor([[0.0], [45.0], [90.0]])
    rotated = rotate(s, axis="z", angle=angles)

    assert rotated.batch_size == 3

    points = torch.tensor([[0.0, 0.0, 0.0]])
    sdf = rotated(points)
    assert sdf.shape == (3, 1)

    # At origin, SDF equals -radius for each batch
    assert torch.isclose(sdf[0, 0], torch.tensor(-0.5), atol=1e-5)
    assert torch.isclose(sdf[1, 0], torch.tensor(-1.0), atol=1e-5)
    assert torch.isclose(sdf[2, 0], torch.tensor(-1.5), atol=1e-5)


def test_rotate_batched_mismatch():
    """Test B=2 shape + B=3 angle raises ValueError."""
    from torchcad.stdlib import rotate, sphere

    radii = torch.tensor([[0.5], [1.0]])
    centers = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    s = sphere(radius=radii, center=centers)

    angles = torch.tensor([[0.0], [45.0], [90.0]])

    try:
        rotate(s, axis="z", angle=angles)
        assert False, "Should have raised ValueError for batch size mismatch"
    except ValueError as e:
        assert "batch size" in str(e).lower()


def test_rotate_batched_axes_x_y():
    """Test B>1 rotation works for all three axes."""
    from torchcad.stdlib import box, rotate

    # B=2 box
    b = box(size=torch.tensor([[2.0, 1.0, 3.0], [2.0, 1.0, 3.0]]))
    angles = torch.tensor([[0.0], [90.0]])

    for test_axis in ["x", "y", "z"]:
        rotated = rotate(b, axis=test_axis, angle=angles)
        assert rotated.batch_size == 2

        points = torch.tensor([[0.0, 0.0, 0.0]])
        sdf = rotated(points)
        assert sdf.shape == (2, 1), f"Failed for axis={test_axis}"
        # Origin is inside for both batch elements (it's the center)
        assert sdf[0, 0] < 0, f"Origin should be inside for axis={test_axis}, batch 0"
        assert sdf[1, 0] < 0, f"Origin should be inside for axis={test_axis}, batch 1"


def test_translate_2d_invalid_offset():
    """Test that translating 2D shape out of plane raises error."""
    from torchcad.stdlib import circle, translate

    c = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )

    # XY plane should not allow Z translation
    try:
        translate(c, offset=torch.tensor([[0.0, 0.0, 1.0]]))
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "Cannot translate XY-plane shape in Z direction" in str(e)

    # These should work (in-plane translations)
    moved = translate(c, offset=torch.tensor([[1.0, 2.0, 0.0]]))
    assert moved is not None


def test_union_2d_different_planes():
    """Test that union of 2D shapes in different planes raises error."""
    from torchcad.stdlib import circle, union

    c_xy = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )
    c_xz = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xz"
    )

    try:
        union(c_xy, c_xz)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "cannot combine 2D shapes in different planes" in str(e)


def test_boolean_2d_same_plane_ok():
    """Test that boolean ops on 2D shapes in same plane work."""
    from torchcad.stdlib import circle, difference, intersection, rectangle, union

    c = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )
    r = rectangle(
        size=torch.tensor([[2.0, 2.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )

    # All should work
    u = union(c, r)
    assert u.plane == "xy"

    i = intersection(c, r)
    assert i.plane == "xy"

    d = difference(r, c)
    assert d.plane == "xy"


def test_blend_union_2d_different_planes():
    """Test that blend_union of 2D shapes in different planes raises error."""
    from torchcad.stdlib import blend_union, circle

    c_xy = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )
    c_yz = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="yz"
    )

    try:
        blend_union(c_xy, c_yz, kind="exp", k=5.0)
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "cannot combine 2D shapes in different planes" in str(e)


# =============================================================================
# Scale Transform Tests
# =============================================================================


def test_scale_uniform():
    """Test that uniform scale changes surface distance."""
    from torchcad.stdlib import scale, sphere

    s = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0, 0.0]]))
    scaled = scale(s, factor=torch.tensor([[2.0]]))

    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],  # Center (inside)
            [2.0, 0.0, 0.0],  # On surface of scaled sphere
            [1.5, 0.0, 0.0],  # Inside scaled sphere
            [3.0, 0.0, 0.0],  # Outside scaled sphere
        ]
    )

    sdf = scaled(points)
    assert sdf.shape == (1, 4)
    assert sdf[0, 0] < 0, "Center should be inside"
    assert torch.isclose(sdf[0, 1], torch.tensor(0.0), atol=1e-4), (
        "Should be on surface at r=2"
    )
    assert sdf[0, 2] < 0, "Should be inside at r=1.5"
    assert sdf[0, 3] > 0, "Should be outside at r=3"


def test_scale_nonuniform():
    """Test non-uniform scaling creates ellipsoid."""
    from torchcad.stdlib import scale, sphere

    s = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0, 0.0]]))
    ellipsoid = scale(s, factor=torch.tensor([[2.0, 1.0, 1.0]]))

    points = torch.tensor(
        [
            [1.5, 0.0, 0.0],  # Inside along X (stretched by 2)
            [0.0, 1.5, 0.0],  # Outside along Y (not stretched)
            [0.0, 0.0, 0.5],  # Inside along Z (not stretched)
        ]
    )

    sdf = ellipsoid(points)
    assert sdf.shape == (1, 3)
    assert sdf[0, 0] < 0, "Point at x=1.5 should be inside (X stretched by 2)"
    assert sdf[0, 1] > 0, "Point at y=1.5 should be outside (Y not stretched)"
    assert sdf[0, 2] < 0, "Point at z=0.5 should be inside"


def test_scale_yaml():
    """Test loading non-uniform scale from YAML."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/scale.yaml")

    points = torch.tensor(
        [
            [1.5, 0.0, 0.0],  # Inside stretched sphere (X stretched by 2)
            [0.0, 1.5, 0.0],  # Outside (Y not stretched)
            [0.0, 0.0, 0.0],  # Center (inside)
        ]
    )

    sdf = prog(points)
    assert sdf.shape == (1, 3)
    assert sdf[0, 0] < 0, "Should be inside along stretched X"
    assert sdf[0, 1] > 0, "Should be outside along unstretched Y"
    assert sdf[0, 2] < 0, "Center should be inside"


def test_scale_uniform_yaml():
    """Test loading uniform scale from YAML."""
    prog = CADProgram.load_from_yaml("tests/programs/core/yaml/scale_uniform.yaml")

    # Box [1,1,1] scaled 3x → half-size 1.5 in each axis
    points = torch.tensor(
        [
            [0.0, 0.0, 0.0],  # Center (inside)
            [1.4, 0.0, 0.0],  # Inside (within 1.5)
            [1.6, 0.0, 0.0],  # Outside (beyond 1.5)
        ]
    )

    sdf = prog(points)
    assert sdf.shape == (1, 3)
    assert sdf[0, 0] < 0, "Center should be inside"
    assert sdf[0, 1] < 0, "Point at 1.4 should be inside scaled box"
    assert sdf[0, 2] > 0, "Point at 1.6 should be outside scaled box"


def test_scale_invalid_zero_factor():
    """Test that zero factor raises error."""
    from torchcad.stdlib import scale, sphere

    s = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0, 0.0]]))

    try:
        scale(s, factor=torch.tensor([[0.0, 1.0, 1.0]]))
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "must be > 0" in str(e)


def test_scale_2d_invalid():
    """Test that scaling 2D shape with perpendicular factor != 1 raises error."""
    from torchcad.stdlib import circle, scale

    c = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )

    # XY plane should not allow Z scaling
    try:
        scale(c, factor=torch.tensor([[1.0, 1.0, 2.0]]))
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "Cannot scale XY-plane shape in Z direction" in str(e)


def test_scale_2d_valid():
    """Test that scaling 2D shape with in-plane factors works."""
    from torchcad.stdlib import circle, scale

    c = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )

    # In-plane scaling with Z=1.0 should work
    scaled = scale(c, factor=torch.tensor([[2.0, 3.0, 1.0]]))
    assert scaled is not None
    assert scaled.plane == "xy"


def run_all_tests():
    """Run all tests and print results."""
    tests = [
        ("Import", test_import),
        ("Load sphere.yaml", test_load_sphere_yaml),
        ("Load box.yaml", test_load_box_yaml),
        ("Sphere SDF values", test_sphere_sdf_values),
        ("Box SDF values", test_box_sdf_values),
        ("Sphere mesh extraction", test_sphere_mesh_extraction),
        ("Box mesh extraction", test_box_mesh_extraction),
        ("Batched params SDF", test_batched_params_sdf),
        ("Batched mesh extraction", test_batched_mesh_extraction),
        ("with_params creates new instance", test_with_params_creates_new_instance),
        # Multi-body tests
        ("Load multi-body yaml", test_load_multi_body_yaml),
        ("Single body not multi", test_single_body_not_multi),
        ("Multi-body SDF values", test_multi_body_sdf_values),
        ("Multi-body mesh extraction", test_multi_body_mesh_extraction),
        ("Single body backwards compatible", test_single_body_backwards_compatible),
        # Boolean operations tests
        ("Union two spheres", test_union_two_spheres),
        ("Intersection sphere box", test_intersection_sphere_box),
        ("Difference cube minus sphere", test_difference_cube_minus_sphere),
        ("Union n-ary", test_union_nary),
        ("Difference n-ary", test_difference_nary),
        ("Boolean batch size error", test_boolean_batch_size_error),
        ("Boolean mixed batch/unbatch error", test_boolean_mixed_batch_unbatch_error),
        ("Boolean requires minimum shapes", test_boolean_requires_minimum_shapes),
        ("Union YAML", test_union_yaml),
        ("Difference YAML", test_difference_yaml),
        ("Intersection YAML", test_intersection_yaml),
        ("Nested boolean operations", test_nested_boolean_operations),
        ("Boolean mesh extraction", test_boolean_mesh_extraction),
        # 2D Primitives and Extrude tests
        ("Circle SDF", test_circle_sdf),
        ("Circle different planes", test_circle_different_planes),
        ("Circle requires plane", test_circle_requires_plane),
        ("Rectangle centered mode", test_rectangle_centered_mode),
        ("Rectangle corner mode", test_rectangle_corner_mode),
        ("Rectangle requires plane", test_rectangle_requires_plane),
        ("Rectangle mode conflict", test_rectangle_mode_conflict),
        ("Rectangle sharp vs exact", test_rectangle_sharp_vs_exact),
        ("Box corner mode", test_box_corner_mode),
        ("Box sharp vs exact", test_box_sharp_vs_exact),
        ("Extrude cylinder", test_extrude_cylinder),
        ("Extrude requires axis", test_extrude_requires_axis),
        ("Extrude different axes", test_extrude_different_axes),
        ("Circle YAML", test_circle_yaml),
        ("Rectangle YAML", test_rectangle_yaml),
        ("Cylinder YAML", test_cylinder_yaml),
        ("Cylinder mesh extraction", test_cylinder_mesh_extraction),
        # Transform operations tests
        ("Translate moves shape", test_translate_moves_shape),
        ("Rotate Z 90 degrees", test_rotate_z_90_degrees),
        ("Rotate invalid axis", test_rotate_invalid_axis),
        ("Mirror YZ reflects shape", test_mirror_yz_reflects_shape),
        ("Mirror with offset", test_mirror_with_offset),
        ("Mirror invalid plane", test_mirror_invalid_plane),
        ("Translate YAML", test_translate_yaml),
        ("Rotate YAML", test_rotate_yaml),
        ("Mirror YAML", test_mirror_yaml),
        ("Mirror merged YAML", test_mirror_merged_yaml),
        ("Transform mesh extraction", test_transform_mesh_extraction),
        # Smooth boolean operations tests
        ("Smooth union basic", test_blend_union_basic),
        ("Smooth union k affects blend", test_blend_union_k_affects_blend),
        ("Smooth union n-ary", test_blend_union_nary),
        ("Smooth intersection basic", test_smooth_intersection_basic),
        ("Smooth difference basic", test_smooth_difference_basic),
        ("Smooth difference n-ary", test_smooth_difference_nary),
        ("Inverse shape", test_inverse_shape),
        ("Smooth union requires k", test_blend_union_requires_k),
        ("Smooth union requires positive k", test_blend_union_requires_positive_k),
        ("Smooth union YAML", test_blend_union_yaml),
        ("Smooth intersection YAML", test_smooth_intersection_yaml),
        ("Smooth difference YAML", test_smooth_difference_yaml),
        ("Smooth union YAML missing k", test_blend_union_yaml_missing_k),
        ("Smooth boolean mesh extraction", test_smooth_boolean_mesh_extraction),
        ("Smooth union gradient", test_blend_union_gradient),
        # Revolve operation tests
        ("Revolve circle creates torus", test_revolve_circle_creates_torus),
        ("Revolve full 360", test_revolve_full_360),
        ("Revolve partial angle", test_revolve_partial_angle),
        ("Revolve invalid axis raises", test_revolve_invalid_axis_raises),
        ("Revolve zero angle raises", test_revolve_zero_angle_raises),
        ("Revolve invalid plane raises", test_revolve_invalid_plane_raises),
        ("Revolve requires 2D shape", test_revolve_requires_2d_shape),
        ("Revolve different axes", test_revolve_different_axes),
        ("Revolve preserves batch size", test_revolve_preserves_batch_size),
        ("Revolve YAML complex", test_revolve_yaml_complex),
        ("Revolve YAML crossing", test_revolve_yaml_crossing),
        ("Revolve mesh extraction", test_revolve_mesh_extraction),
        ("Revolve gradient", test_revolve_gradient),
        # 2D Validation Tests
        ("Rotate 2D invalid axis", test_rotate_2d_invalid_axis),
        ("Rotate batched angles", test_rotate_batched_angles),
        (
            "Rotate batched angle unbatched shape",
            test_rotate_batched_angle_with_unbatched_shape,
        ),
        (
            "Rotate batched shape and angle",
            test_rotate_batched_shape_with_batched_angle,
        ),
        ("Rotate batched mismatch", test_rotate_batched_mismatch),
        ("Rotate batched all axes", test_rotate_batched_axes_x_y),
        ("Translate 2D invalid offset", test_translate_2d_invalid_offset),
        ("Union 2D different planes", test_union_2d_different_planes),
        ("Boolean 2D same plane ok", test_boolean_2d_same_plane_ok),
        ("Smooth union 2D different planes", test_blend_union_2d_different_planes),
        # Scale Transform Tests
        ("Scale uniform", test_scale_uniform),
        ("Scale non-uniform", test_scale_nonuniform),
        ("Scale YAML", test_scale_yaml),
        ("Scale uniform YAML", test_scale_uniform_yaml),
        ("Scale invalid zero factor", test_scale_invalid_zero_factor),
        ("Scale 2D invalid", test_scale_2d_invalid),
        ("Scale 2D valid", test_scale_2d_valid),
    ]

    passed = 0
    failed = 0

    for name, test_fn in tests:
        try:
            test_fn()
            print(f"  PASS: {name}")
            passed += 1
        except Exception as e:
            print(f"  FAIL: {name}")
            print(f"        {e}")
            failed += 1

    print()
    print(f"Results: {passed} passed, {failed} failed")
    return failed == 0


if __name__ == "__main__":
    # Change to project root for relative paths
    import os

    os.chdir(Path(__file__).parent.parent.parent)

    print("TorchCAD MVP Tests")
    print("=" * 40)
    print()

    success = run_all_tests()
    sys.exit(0 if success else 1)


def test_program_device():
    """CADProgram.device: device= if given, else the first tensor param's, else the CPU."""
    config = {
        "bounds": {
            "x": [-1, 1],
            "y": [-1, 1],
            "z": [-1, 1],
            "resolution": 16,
            "batch_size": 1,
        },
        "params": {"r": 0.5},
        "shapes": {"ball": {"type": "sphere", "radius": "$r", "center": [0, 0, 0]}},
        "output": "ball",
    }
    assert CADProgram(config, {}).device == torch.device("cpu")
    assert CADProgram(config, {}, device="cpu").device == torch.device("cpu")
    meta = {"r": torch.tensor([[0.5]], device="meta")}
    assert CADProgram(config, meta).device == torch.device("meta")
    pinned = CADProgram(config, {})
    pinned.device = "meta"
    assert pinned.device == torch.device("meta")
