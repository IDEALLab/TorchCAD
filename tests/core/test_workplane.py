"""
Tests for Workplane dataclass and YAML integration.

Tests cover:
1. from_base() for all base planes (xy, xz, yz)
2. Offset shifts origin along normal
3. Rotation tilts the plane
4. Rotation axis validation (must be in-plane)
5. Rotation requires axis when angle != 0
6. project() for axis-aligned planes
7. project() for offset planes
8. project() for rotated planes
9. Batch dimension
10. Orthonormality of u/v
11. Normal = u x v property
12. YAML loading
13. YAML missing base error
14. YAML default color
"""

import math
import sys
from pathlib import Path

import torch

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from torchcad import CADProgram
from torchcad.stdlib.workplane import Workplane

# =============================================================================
# from_base() — axis-aligned planes
# =============================================================================


def test_from_base_xy():
    """XY plane: u=[1,0,0], v=[0,1,0], normal=[0,0,1], origin=[0,0,0]."""
    wp = Workplane.from_base("xy")
    assert torch.allclose(wp.u[0], torch.tensor([1.0, 0.0, 0.0]))
    assert torch.allclose(wp.v[0], torch.tensor([0.0, 1.0, 0.0]))
    assert torch.allclose(wp.normal[0], torch.tensor([0.0, 0.0, 1.0]))
    assert torch.allclose(wp.origin[0], torch.tensor([0.0, 0.0, 0.0]))


def test_from_base_xz():
    """XZ plane: u=[1,0,0], v=[0,0,1], normal=[0,1,0], origin=[0,0,0]."""
    wp = Workplane.from_base("xz")
    assert torch.allclose(wp.u[0], torch.tensor([1.0, 0.0, 0.0]))
    assert torch.allclose(wp.v[0], torch.tensor([0.0, 0.0, 1.0]))
    # normal = u x v = [1,0,0] x [0,0,1] = [0*1 - 0*0, 0*0 - 1*1, 1*0 - 0*0] = [0,-1,0]
    # But PLANE_AXES['xz'] = (0, 2, 1) so normal axis is y
    # u x v = [0, -1, 0] — the cross product direction depends on ordering
    # We just check normal is along y-axis
    n = wp.normal[0]
    assert abs(n[0].item()) < 1e-6
    assert abs(n[2].item()) < 1e-6
    assert abs(abs(n[1].item()) - 1.0) < 1e-6
    assert torch.allclose(wp.origin[0], torch.tensor([0.0, 0.0, 0.0]))


def test_from_base_yz():
    """YZ plane: u=[0,1,0], v=[0,0,1], normal along x."""
    wp = Workplane.from_base("yz")
    assert torch.allclose(wp.u[0], torch.tensor([0.0, 1.0, 0.0]))
    assert torch.allclose(wp.v[0], torch.tensor([0.0, 0.0, 1.0]))
    n = wp.normal[0]
    assert abs(n[1].item()) < 1e-6
    assert abs(n[2].item()) < 1e-6
    assert abs(abs(n[0].item()) - 1.0) < 1e-6
    assert torch.allclose(wp.origin[0], torch.tensor([0.0, 0.0, 0.0]))


# =============================================================================
# Offset
# =============================================================================


def test_offset():
    """XZ plane with offset=2.0 shifts origin along normal (y-axis)."""
    wp = Workplane.from_base("xz", offset=2.0)
    # Normal to xz is y, so origin should be [0, 2, 0]
    assert torch.allclose(wp.origin[0], torch.tensor([0.0, 2.0, 0.0]))


def test_offset_xy():
    """XY plane with offset=1.5 shifts origin along z-axis."""
    wp = Workplane.from_base("xy", offset=1.5)
    assert torch.allclose(wp.origin[0], torch.tensor([0.0, 0.0, 1.5]))


# =============================================================================
# Rotation
# =============================================================================


def test_rotation():
    """XZ plane rotated 45 degrees around x: u unchanged, v tilted 45 from z toward y."""
    wp = Workplane.from_base("xz", rotate=45, rotate_axis="x")

    # u should still be along x (rotation around x doesn't change x)
    assert torch.allclose(wp.u[0], torch.tensor([1.0, 0.0, 0.0]), atol=1e-6)

    # v was [0, 0, 1], rotated 45 around x -> [0, -sin(45), cos(45)] = [0, -0.707, 0.707]
    expected_v = torch.tensor(
        [0.0, -math.sin(math.radians(45)), math.cos(math.radians(45))]
    )
    assert torch.allclose(wp.v[0], expected_v, atol=1e-6)


def test_rotation_90():
    """XY plane rotated 90 degrees around x: v tilts from y to z."""
    wp = Workplane.from_base("xy", rotate=90, rotate_axis="x")

    # u = [1,0,0], rotated 90 around x -> still [1,0,0]
    assert torch.allclose(wp.u[0], torch.tensor([1.0, 0.0, 0.0]), atol=1e-6)

    # v = [0,1,0], rotated 90 around x -> [0, 0, 1]
    assert torch.allclose(wp.v[0], torch.tensor([0.0, 0.0, 1.0]), atol=1e-6)


# =============================================================================
# Rotation axis validation
# =============================================================================


def test_rotation_axis_validation():
    """Rotating XZ plane around y (the normal) should raise."""
    try:
        Workplane.from_base("xz", rotate=30, rotate_axis="y")
        assert False, "Should raise ValueError"
    except ValueError as e:
        assert "normal" in str(e).lower() or "y" in str(e)


def test_rotation_requires_axis():
    """rotate=30 with rotate_axis=None should raise."""
    try:
        Workplane.from_base("xz", rotate=30, rotate_axis=None)
        assert False, "Should raise ValueError"
    except ValueError as e:
        assert "rotate_axis" in str(e)


def test_rotation_zero_no_axis_needed():
    """rotate=0 with rotate_axis=None should be fine (no rotation)."""
    wp = Workplane.from_base("xy", rotate=0.0, rotate_axis=None)
    assert torch.allclose(wp.u[0], torch.tensor([1.0, 0.0, 0.0]))


# =============================================================================
# project()
# =============================================================================


def test_project_axis_aligned():
    """Known 3D points projected onto xy plane -> expected 2D coords."""
    wp = Workplane.from_base("xy")
    pts = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  # (2, 3)
    result = wp.project(pts)  # (1, 2, 2)

    assert result.shape == (1, 2, 2)
    # On xy plane, u=x, v=y, so projection is just (x, y)
    assert torch.allclose(result[0, 0], torch.tensor([1.0, 2.0]))
    assert torch.allclose(result[0, 1], torch.tensor([4.0, 5.0]))


def test_project_xz():
    """Points projected onto xz plane -> (x, z) coords."""
    wp = Workplane.from_base("xz")
    pts = torch.tensor([[1.0, 2.0, 3.0]])
    result = wp.project(pts)

    assert result.shape == (1, 1, 2)
    assert torch.allclose(result[0, 0], torch.tensor([1.0, 3.0]))


def test_project_yz():
    """Points projected onto yz plane -> (y, z) coords."""
    wp = Workplane.from_base("yz")
    pts = torch.tensor([[1.0, 2.0, 3.0]])
    result = wp.project(pts)

    assert result.shape == (1, 1, 2)
    assert torch.allclose(result[0, 0], torch.tensor([2.0, 3.0]))


def test_project_offset_plane():
    """Points projected onto offset plane give same u/v as non-offset."""
    wp_no_offset = Workplane.from_base("xy")
    wp_offset = Workplane.from_base("xy", offset=5.0)

    # Point at (1, 2, 5) — on the offset plane
    pts = torch.tensor([[1.0, 2.0, 5.0]])

    result_no_offset = wp_no_offset.project(pts)
    result_offset = wp_offset.project(pts)

    # Both should give (1, 2) in u/v since u=x, v=y
    assert torch.allclose(result_no_offset[0, 0], torch.tensor([1.0, 2.0]))
    assert torch.allclose(result_offset[0, 0], torch.tensor([1.0, 2.0]))


def test_project_rotated_plane():
    """Points projected onto rotated plane give correct coords."""
    # XY plane rotated 90 around x: u stays [1,0,0], v becomes [0,0,1]
    wp = Workplane.from_base("xy", rotate=90, rotate_axis="x")

    pts = torch.tensor([[3.0, 0.0, 7.0]])
    result = wp.project(pts)

    # u = [1,0,0], v = [0,0,1]
    # u_coord = dot([3,0,7], [1,0,0]) = 3
    # v_coord = dot([3,0,7], [0,0,1]) = 7
    assert torch.allclose(result[0, 0], torch.tensor([3.0, 7.0]), atol=1e-6)


def test_project_batched_points():
    """project() with (B, N, 3) input returns (B, N, 2)."""
    wp = Workplane.from_base("xy")
    pts = torch.rand(1, 10, 3)
    result = wp.project(pts)
    assert result.shape == (1, 10, 2)


# =============================================================================
# Batch dimension
# =============================================================================


def test_batch_dimension():
    """batch_size=3 produces origin/u/v of shape [3, 3]."""
    wp = Workplane.from_base("xy", offset=torch.zeros(3, 1))
    assert wp.origin.shape == (3, 3)
    assert wp.u.shape == (3, 3)
    assert wp.v.shape == (3, 3)
    assert wp.batch_size == 3

    # project returns [3, N, 2]
    pts = torch.rand(5, 3)  # (N, 3)
    result = wp.project(pts)
    assert result.shape == (3, 5, 2)


# =============================================================================
# Orthonormality
# =============================================================================


def test_orthonormality():
    """u dot v = 0, |u| = 1, |v| = 1 for all base+rotate combos."""
    test_cases = [
        ("xy", 0, None),
        ("xz", 0, None),
        ("yz", 0, None),
        ("xy", 30, "x"),
        ("xy", 45, "y"),
        ("xz", 60, "x"),
        ("xz", 15, "z"),
        ("yz", 90, "y"),
        ("yz", -45, "z"),
    ]
    for base, rotate, rotate_axis in test_cases:
        wp = Workplane.from_base(base, rotate=rotate, rotate_axis=rotate_axis)
        u, v = wp.u[0], wp.v[0]
        # Orthogonality
        dot = torch.dot(u, v)
        assert abs(dot.item()) < 1e-6, (
            f"u dot v = {dot.item()} for base={base}, rotate={rotate}"
        )
        # Unit length
        assert abs(u.norm().item() - 1.0) < 1e-6, f"|u| = {u.norm().item()}"
        assert abs(v.norm().item() - 1.0) < 1e-6, f"|v| = {v.norm().item()}"


# =============================================================================
# Normal property
# =============================================================================


def test_normal_property():
    """normal = u x v for all base planes."""
    for base in ["xy", "xz", "yz"]:
        wp = Workplane.from_base(base)
        expected = torch.linalg.cross(wp.u[0], wp.v[0])
        assert torch.allclose(wp.normal[0], expected, atol=1e-6)


def test_normal_rotated():
    """normal = u x v for rotated planes."""
    wp = Workplane.from_base("xz", rotate=45, rotate_axis="x")
    expected = torch.linalg.cross(wp.u[0], wp.v[0])
    assert torch.allclose(wp.normal[0], expected, atol=1e-6)


# =============================================================================
# YAML integration
# =============================================================================


def _make_yaml_with_workplanes(wp_section: str) -> str:
    """Helper to create a minimal YAML string with workplanes."""
    return f"""
name: "wp_test"

bounds:
  x: [-3.0, 3.0]
  y: [-3.0, 3.0]
  z: [-3.0, 3.0]
  resolution: 32
  batch_size: 1

shapes:
  placeholder:
    type: box
    size: [1, 1, 1]
    center: [0, 0, 0]

{wp_section}

output: placeholder
"""


def test_yaml_loading():
    """Parse workplanes from YAML, verify Workplane objects created."""
    import os
    import tempfile

    yaml_str = _make_yaml_with_workplanes("""
workplanes:
  my_wp:
    base: xz
    offset: 1.0
    color: green
""")
    with tempfile.NamedTemporaryFile(suffix=".yaml", mode="w", delete=False) as f:
        f.write(yaml_str)
        f.flush()
        path = f.name

    try:
        prog = CADProgram.load_from_yaml(path)
        wps = prog._build_workplanes()
        assert "my_wp" in wps
        wp, color = wps["my_wp"]
        assert isinstance(wp, Workplane)
        assert color == "green"
        assert torch.allclose(wp.origin[0], torch.tensor([0.0, 1.0, 0.0]))
    finally:
        os.unlink(path)


def test_yaml_missing_base():
    """Missing base field raises clear error."""
    import os
    import tempfile

    yaml_str = _make_yaml_with_workplanes("""
workplanes:
  bad_wp:
    offset: 1.0
""")
    with tempfile.NamedTemporaryFile(suffix=".yaml", mode="w", delete=False) as f:
        f.write(yaml_str)
        f.flush()
        path = f.name

    try:
        prog = CADProgram.load_from_yaml(path)
        try:
            prog._build_workplanes()
            assert False, "Should raise ValueError"
        except ValueError as e:
            assert "base" in str(e).lower()
    finally:
        os.unlink(path)


def test_yaml_default_color():
    """No color specified defaults to 'yellow'."""
    import os
    import tempfile

    yaml_str = _make_yaml_with_workplanes("""
workplanes:
  default_color_wp:
    base: xy
""")
    with tempfile.NamedTemporaryFile(suffix=".yaml", mode="w", delete=False) as f:
        f.write(yaml_str)
        f.flush()
        path = f.name

    try:
        prog = CADProgram.load_from_yaml(path)
        wps = prog._build_workplanes()
        _, color = wps["default_color_wp"]
        assert color == "yellow"
    finally:
        os.unlink(path)


# =============================================================================
# Invalid base
# =============================================================================


def test_invalid_base():
    """Invalid base plane raises clear error."""
    try:
        Workplane.from_base("ab")
        assert False, "Should raise ValueError"
    except ValueError as e:
        assert "xy" in str(e) or "xz" in str(e)


# =============================================================================
# Run all tests
# =============================================================================

if __name__ == "__main__":
    import inspect

    test_functions = [
        obj
        for name, obj in sorted(globals().items())
        if name.startswith("test_") and inspect.isfunction(obj)
    ]

    passed = 0
    failed = 0
    for test_fn in test_functions:
        try:
            test_fn()
            print(f"  PASS  {test_fn.__name__}")
            passed += 1
        except Exception as e:
            print(f"  FAIL  {test_fn.__name__}: {e}")
            failed += 1

    print(f"\n{passed} passed, {failed} failed out of {passed + failed} tests")
    if failed > 0:
        sys.exit(1)
