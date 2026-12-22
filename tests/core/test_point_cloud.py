"""
Tests for differentiable surface point clouds (torchcad/pointcloud).

    on-surface, density per area and per orientation, grads of faces / creases / normals,
    field call count, batching, grid size (resolution | spacing), program API, export.
"""

import math
from pathlib import Path

import numpy as np
import pytest
import torch

from torchcad import CADProgram, PointCloudResult
from torchcad.export import save_point_cloud
from torchcad.mesh import grid_resolution_and_spacing, sdf_to_point_cloud

BOUNDS = ((-1.3, -1.3, -1.3), (1.3, 1.3, 1.3))
EXAMPLES = Path(__file__).resolve().parents[2] / "tests" / "programs" / "core" / "yaml"


def seeded(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def sample(field, resolution=64, uniform=True, seed=0, bounds=BOUNDS, snap_steps=3):
    """3 snap cycles reach float32 precision, so the tests can check exact geometry."""
    return sdf_to_point_cloud(
        field,
        *bounds,
        resolution,
        None,
        batch_size=None,
        snap_steps=snap_steps,
        uniform=uniform,
        generator=seeded(seed),
    )


def rows(points: torch.Tensor) -> int:
    return points.shape[0] if points.dim() == 3 else 1


def box_field(half: torch.Tensor):
    def field(points: torch.Tensor) -> torch.Tensor:
        q = points.abs() - half
        m = q.amax(
            dim=-1
        )  # a where, not outside + inside: that sum has slope 0 on the surface
        return torch.where(m > 0, q.clamp(min=0).norm(dim=-1), m).reshape(
            rows(points), -1
        )

    return field


def test_points_on_sphere_with_outward_normals():
    cloud = sample(lambda x: (x.norm(dim=-1) - 1.0).reshape(rows(x), -1))
    points, normals = cloud.points[0], cloud.normals[0]
    assert (points.norm(dim=1) - 1).abs().max() < 1e-4
    assert torch.allclose(normals, points / points.norm(dim=1, keepdim=True), atol=1e-3)


def test_sphere_density_is_one_point_per_cell_area():
    cloud = sample(lambda x: (x.norm(dim=-1) - 1.0).reshape(rows(x), -1))
    expected = 4 * math.pi / cloud.spacing**2
    assert cloud.points[0].shape[0] == pytest.approx(expected, rel=0.05)


@pytest.mark.parametrize(
    "direction", [(1, 0, 0), (1, 1, 0), (1, 1, 1), (0.3, 0.8, 0.5)]
)
def test_uniform_density_for_all_plane_orientations(direction):
    """|n|_1 subsampling: points per area are 1 / h^2 for every orientation."""
    normal = torch.tensor(direction, dtype=torch.float32)
    normal = normal / normal.norm()
    radius = 0.6
    counts = []
    for seed in range(3):
        with pytest.warns(UserWarning, match="mesh bounds"):
            cloud = sample(
                lambda x: (x @ normal + 0.0123).reshape(rows(x), -1), seed=seed
            )
        points = cloud.points[0]
        in_plane = points - (points @ normal)[:, None] * normal
        counts.append((in_plane.norm(dim=1) < radius).sum().item())
    density = sum(counts) / 3 / (math.pi * radius**2 / cloud.spacing**2)
    assert density == pytest.approx(1.0, abs=0.05)


def test_radius_gradient_is_one_per_point():
    """d|x|/dr = 1 for every point of a sphere."""
    r = torch.tensor(1.0, requires_grad=True)
    cloud = sample(lambda x: (x.norm(dim=-1) - r).reshape(rows(x), -1))
    cloud.points[0].norm(dim=1).sum().backward()
    assert r.grad.item() == pytest.approx(cloud.points[0].shape[0], rel=1e-4)


def test_translation_gradient_is_normal_projection():
    """d(sum x)/dc = sum n n^T e_x, which is about N / 3 on a uniform sphere."""
    center = torch.zeros(3, requires_grad=True)
    cloud = sample(lambda x: ((x - center).norm(dim=-1) - 1.0).reshape(rows(x), -1))
    cloud.points[0][:, 0].sum().backward()
    normals = cloud.normals[0].detach()
    expected = (normals[:, :1] * normals).sum(dim=0)
    assert torch.allclose(center.grad, expected, rtol=1e-3, atol=0.5)


def test_box_face_points_follow_the_face():
    """Points on the +x face (also next to its edges) move with the face: d x / d a = 1."""
    a = torch.tensor(0.61, requires_grad=True)
    field = box_field(torch.stack([a, torch.tensor(0.47), torch.tensor(0.33)]))
    cloud = sample(field, resolution=128)
    points = cloud.points[0]
    on_face = (points.detach()[:, 0] - 0.61).abs() < 1e-4
    (points[:, 0] * (points.detach()[:, 0] > 0)).sum().backward()
    assert a.grad.item() == pytest.approx(on_face.sum().item(), rel=1e-3)


def test_one_snap_cycle_stays_within_half_a_cell():
    """1 cycle (trilinear move + probe): rough but bounded, most points close to the surface."""
    cloud = sample(lambda x: (x.norm(dim=-1) - 1.0).reshape(rows(x), -1), snap_steps=1)
    residual = (cloud.points[0].norm(dim=1) - 1).abs() / cloud.spacing
    assert residual.max() <= 3**0.5 / 2
    assert residual.median() < 0.05
    assert cloud.points[0].shape[0] == pytest.approx(
        4 * math.pi / cloud.spacing**2, rel=0.05
    )


def test_snap_steps_must_be_positive():
    with pytest.raises(ValueError, match="at least 1"):
        sample(lambda x: (x.norm(dim=-1) - 1.0).reshape(rows(x), -1), snap_steps=0)


def test_first_per_cell_keeps_one_point_per_cell():
    from torchcad.pointcloud.core import _first_per_cell

    points = torch.tensor([[[0.1, 0.1, 0.1], [0.2, 0.3, 0.1], [1.5, 0.1, 0.1]]])
    mask = torch.tensor([[True, True, True]])
    first = _first_per_cell(points, mask, (0.0, 0.0, 0.0), 1.0)
    assert first.tolist() == [[True, False, True]]


def test_normal_gradient_of_rotating_plane():
    """n = (cos t, sin t, 0): d(sum n_x)/dt = -N sin t."""
    t = torch.tensor(0.4, requires_grad=True)
    normal = torch.stack([t.cos(), t.sin(), torch.tensor(0.0)])
    with pytest.warns(UserWarning, match="mesh bounds"):
        cloud = sample(lambda x: (x @ normal - 0.05).reshape(rows(x), -1))
    cloud.normals[0][:, 0].sum().backward()
    count = cloud.normals[0].shape[0]
    assert t.grad.item() == pytest.approx(-count * math.sin(0.4), rel=1e-3)


def test_normal_gradient_costs_no_extra_field_calls():
    """create_graph on the probe gradient: the same field calls with and without grad."""
    r = torch.tensor(1.0, requires_grad=True)
    calls = []

    def field(points):
        calls.append(points.shape)
        return (points.norm(dim=-1) - r).reshape(rows(points), -1)

    with torch.no_grad():
        sample(field)
    without_grad = len(calls)
    calls.clear()
    sample(field)
    assert len(calls) == without_grad


def test_no_grad_without_parameters():
    cloud = sample(lambda x: (x.norm(dim=-1) - 1.0).reshape(rows(x), -1))
    assert not cloud.points[0].requires_grad
    assert not cloud.normals[0].requires_grad


def test_batch_rows_match_single_rows_and_grads():
    radii = torch.tensor([1.0, 0.5], requires_grad=True)
    cloud = sdf_to_point_cloud(
        lambda x: x.norm(dim=-1) - radii[:, None],
        *BOUNDS,
        64,
        None,
        batch_size=2,
        snap_steps=3,
        uniform=False,
    )
    for b, radius in enumerate([1.0, 0.5]):
        alone = sample(
            lambda x, radius=radius: (x.norm(dim=-1) - radius).reshape(rows(x), -1),
            uniform=False,
        )
        assert cloud.points[b].shape == alone.points[0].shape
        assert (cloud.points[b].detach().norm(dim=1) - radius).abs().max() < 1e-4
    (cloud.points[0].norm(dim=1).sum() + cloud.points[1].norm(dim=1).sum()).backward()
    expected = torch.tensor([cloud.points[0].shape[0], cloud.points[1].shape[0]])
    assert torch.allclose(radii.grad, expected.float(), rtol=1e-4)


def test_grid_resolution_and_spacing():
    box = ((0.0, 0.0, 0.0), (2.0, 1.0, 1.0))
    assert grid_resolution_and_spacing(*box, 100, None) == (128, 2.0 / 128)
    assert grid_resolution_and_spacing(*box, None, 0.1) == (32, 0.1)
    with pytest.raises(ValueError, match="exactly one"):
        grid_resolution_and_spacing(*box, 64, 0.1)
    with pytest.raises(ValueError, match="exactly one"):
        grid_resolution_and_spacing(*box, None, None)


def test_spacing_sets_density():
    def field(x):
        return (x.norm(dim=-1) - 1.0).reshape(rows(x), -1)

    cloud = sdf_to_point_cloud(field, *BOUNDS, None, 0.05, generator=seeded())
    assert cloud.spacing == 0.05
    assert cloud.points[0].shape[0] == pytest.approx(4 * math.pi / 0.05**2, rel=0.05)


def test_program_point_cloud_defaults_to_yaml_resolution():
    prog = CADProgram.load_from_yaml(EXAMPLES / "sphere.yaml")
    prog.resolution = 32
    cloud = prog.point_cloud(generator=seeded())
    assert isinstance(cloud, PointCloudResult)
    assert cloud.spacing == pytest.approx(4.0 / 32)
    with pytest.raises(ValueError, match="at most one"):
        prog.point_cloud(resolution=32, spacing=0.1)


def test_program_point_cloud_gradient():
    radius = torch.tensor([[1.0]], requires_grad=True)
    prog = CADProgram.load_from_yaml(EXAMPLES / "sphere.yaml").with_params(
        radius=radius
    )
    cloud = prog.point_cloud(resolution=32, generator=seeded())
    cloud.points[0].norm(dim=1).sum().backward()
    assert radius.grad.item() == pytest.approx(cloud.points[0].shape[0], rel=1e-3)


def test_program_multi_body_returns_dict():
    prog = CADProgram.load_from_yaml(EXAMPLES / "multi_body_three.yaml")
    clouds = prog.point_cloud(resolution=32, generator=seeded())
    assert isinstance(clouds, dict) and len(clouds) == 3
    assert all(c.points[0].shape[0] > 0 for c in clouds.values())


def test_program_mesh_and_volume_mesh_accept_both_knobs():
    prog = CADProgram.load_from_yaml(EXAMPLES / "sphere.yaml")
    prog.resolution = 16
    by_spacing = prog.mesh(mesher="sparse-dmc", spacing=0.25)
    assert by_spacing.resolution == 16
    assert prog.volume_mesh().spacing == pytest.approx(4.0 / 16)
    assert prog.volume_mesh(resolution=16).spacing == pytest.approx(4.0 / 16)


@pytest.mark.parametrize("suffix", [".ply", ".npz"])
def test_save_point_cloud(tmp_path, suffix):
    points, normals = torch.randn(10, 3), torch.randn(10, 3)
    path = tmp_path / f"cloud{suffix}"
    save_point_cloud(points, normals, str(path))
    if suffix == ".npz":
        data = np.load(path)
        assert np.allclose(data["points"], points.numpy())
        return
    raw = path.read_bytes()
    body = raw[raw.index(b"end_header\n") + len(b"end_header\n") :]
    table = np.frombuffer(body, dtype="<f4").reshape(10, 6)
    assert np.allclose(table[:, :3], points.numpy())
    assert np.allclose(table[:, 3:], normals.numpy())
