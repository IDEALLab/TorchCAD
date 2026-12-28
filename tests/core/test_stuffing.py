"""Tests for isosurface stuffing (torchcad.stuffing) and the volume mesh API."""

import math
from pathlib import Path

import pytest
import torch

from torchcad import CADProgram, VolumeMeshResult
from torchcad.stuffing import dihedral_angles, stuff

BOUNDS = ((-1.3, -1.3, -1.3), (1.3, 1.3, 1.3))
EXAMPLES = Path(__file__).resolve().parents[2] / "tests" / "programs" / "core" / "yaml"


def sphere(points: torch.Tensor) -> torch.Tensor:
    return (points.norm(dim=1) - 1.0)[None]


def box(points: torch.Tensor) -> torch.Tensor:
    q = points.abs() - torch.tensor([0.7, 0.5, 0.3], device=points.device)
    return (q.clamp_min(0).norm(dim=1) + q.amax(dim=1).clamp_max(0))[None]


def faces_of(tets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Unique triangle faces and how many tets share each."""
    faces = (
        tets[:, [[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]]]
        .reshape(-1, 3)
        .sort(dim=1)
        .values
    )
    return torch.unique(faces, dim=0, return_counts=True)


def volume(nodes: torch.Tensor, tets: torch.Tensor) -> torch.Tensor:
    p = nodes[tets].double()
    return torch.linalg.det(p[:, 1:] - p[:, :1]) / 6


def stuff_one(field, xyz_min, xyz_max, spacing):
    nodes, tets = stuff(field, xyz_min, xyz_max, spacing)
    return nodes[0], tets[0]


def test_sphere_volume_converges():
    errors = []
    for spacing in (2.6 / 16, 2.6 / 32, 2.6 / 64):
        nodes, tets = stuff_one(sphere, *BOUNDS, spacing)
        errors.append(abs(volume(nodes, tets).sum().item() - 4 / 3 * math.pi))
    assert errors[2] < errors[1] < errors[0]
    assert errors[2] < 0.01


def test_positive_volumes_and_bounded_angles():
    for field in (sphere, box):
        nodes, tets = stuff_one(field, *BOUNDS, 2.6 / 32)
        assert volume(nodes, tets).min() > 0
        angles = dihedral_angles(nodes, tets)
        assert angles.min() > 10.0 and angles.max() < 165.0


def test_conforming_and_closed_boundary():
    _nodes, tets = stuff_one(sphere, *BOUNDS, 2.6 / 32)
    faces, counts = faces_of(tets)
    assert counts.max() == 2
    boundary = faces[counts == 1]
    edges = boundary[:, [[0, 1], [1, 2], [0, 2]]].reshape(-1, 2)
    _, edge_counts = torch.unique(edges, dim=0, return_counts=True)
    assert torch.all(edge_counts == 2)  # closed, manifold surface


def test_boundary_nodes_on_zero_set():
    nodes, tets = stuff_one(box, *BOUNDS, 2.6 / 32)
    faces, counts = faces_of(tets)
    on_boundary = faces[counts == 1].unique()
    assert box(nodes[on_boundary]).abs().max() < 1e-5


def test_lattice_aligned_box_is_exact():
    """Box faces on lattice planes: the mesh is the box itself, from a non-cubic bounding box."""
    nodes, tets = stuff_one(box, (-0.8, -0.6, -0.4), (0.8, 0.6, 0.4), 0.1)
    assert abs(volume(nodes, tets).sum().item() - 0.84) < 1e-4


def test_one_mesh_per_batch_element():
    radii = torch.tensor([1.0, 0.5])

    def spheres(points: torch.Tensor) -> torch.Tensor:
        return points.norm(dim=1)[None] - radii[:, None]

    nodes, tets = stuff(spheres, *BOUNDS, 2.6 / 32)
    assert len(nodes) == len(tets) == 2
    volumes = [volume(n, t).sum().item() for n, t in zip(nodes, tets)]
    assert volumes[0] == pytest.approx(4 / 3 * math.pi, rel=0.02)
    assert volumes[1] == pytest.approx(4 / 3 * math.pi / 8, rel=0.05)


def test_warns_when_shape_reaches_the_box():
    with pytest.warns(UserWarning, match="lattice box"):
        stuff(sphere, (-0.5, -0.5, -0.5), (1.3, 1.3, 1.3), 0.1)


def test_program_volume_mesh_single_body():
    prog = CADProgram.load_from_yaml(EXAMPLES / "sphere.yaml")
    mesh = prog.volume_mesh(spacing=0.1)
    assert isinstance(mesh, VolumeMeshResult)
    assert mesh.batch_size == 1 and mesh.backend == "stuffing"
    nodes, tets = mesh.nodes[0], mesh.tets[0]
    assert volume(nodes, tets).sum().item() == pytest.approx(4 / 3 * math.pi, rel=0.01)


def test_program_volume_mesh_multi_body():
    prog = CADProgram.load_from_yaml(EXAMPLES / "multi_body_three.yaml")
    meshes = prog.volume_mesh(spacing=0.1)
    assert isinstance(meshes, dict) and len(meshes) == 3
    for mesh in meshes.values():
        assert mesh.tets[0].shape[0] > 0


def test_volume_gradient_matches_sphere_area():
    """dV/dr = 4 pi r^2 through the surface nodes."""
    r = torch.tensor(1.0, requires_grad=True)
    nodes, tets = stuff_one(
        lambda x: (x.norm(dim=-1) - r).reshape(1, -1), *BOUNDS, 2.6 / 32
    )
    volume(nodes, tets).sum().backward()
    assert r.grad.item() == pytest.approx(4 * math.pi, rel=0.005)


def test_volume_gradient_per_batch_element():
    radii = torch.tensor([1.0, 0.5], requires_grad=True)
    nodes, tets = stuff(lambda x: x.norm(dim=-1) - radii[:, None], *BOUNDS, 2.6 / 32)
    (volume(nodes[0], tets[0]).sum() + volume(nodes[1], tets[1]).sum()).backward()
    expected = torch.tensor([4 * math.pi, math.pi])
    assert torch.allclose(radii.grad, expected, rtol=0.02)


def test_no_grad_without_parameters():
    nodes, _ = stuff_one(sphere, *BOUNDS, 2.6 / 16)
    assert not nodes.requires_grad


def test_program_volume_mesh_gradient():
    radius = torch.tensor([[1.0]], requires_grad=True)
    prog = CADProgram.load_from_yaml(EXAMPLES / "sphere.yaml").with_params(
        radius=radius
    )
    mesh = prog.volume_mesh(spacing=0.1)
    volume(mesh.nodes[0], mesh.tets[0]).sum().backward()
    assert radius.grad.item() == pytest.approx(4 * math.pi, rel=0.01)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs MPS")
def test_mps_matches_cpu():
    r = torch.tensor(1.0, device="mps", requires_grad=True)
    nodes, tets = stuff(
        lambda x: (x.norm(dim=-1) - r).reshape(1, -1),
        *BOUNDS,
        2.6 / 32,
        device=torch.device("mps"),
    )
    _cpu_nodes, cpu_tets = stuff_one(sphere, *BOUNDS, 2.6 / 32)
    assert tets[0].shape == cpu_tets.shape
    p = nodes[0][tets[0]]
    e1, e2, e3 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]
    (e1 * torch.linalg.cross(e2, e3)).sum(dim=1).div(6).sum().backward()
    assert r.grad.item() == pytest.approx(4 * math.pi, rel=0.005)


def test_batch_matches_single_meshes():
    """Rows share one lattice but must mesh as if alone."""
    radii = torch.tensor([1.0, 0.4])
    centers = torch.tensor([[0.0, 0.0, 0.0], [-0.5, 0.4, 0.0]])

    def spheres(points: torch.Tensor) -> torch.Tensor:
        return (points[None] - centers[:, None]).norm(dim=2) - radii[:, None]

    nodes, tets = stuff(spheres, *BOUNDS, 2.6 / 32)
    for b in range(2):
        alone_nodes, alone_tets = stuff_one(
            lambda x, b=b: spheres(x)[b : b + 1], *BOUNDS, 2.6 / 32
        )
        assert tets[b].shape == alone_tets.shape
        assert volume(nodes[b], tets[b]).sum().item() == pytest.approx(
            volume(alone_nodes, alone_tets).sum().item(), rel=1e-6
        )


def test_chunked_field_calls_give_the_same_mesh(monkeypatch):
    from torchcad.utils import memory

    nodes, tets = stuff(sphere, *BOUNDS, 2.6 / 16)
    monkeypatch.setattr(memory, "SMALL_ITEMS", 64)
    monkeypatch.setattr(memory, "free_bytes", lambda device: 200_000)  # many chunks
    chunked_nodes, chunked_tets = stuff(sphere, *BOUNDS, 2.6 / 16)
    assert torch.equal(tets[0], chunked_tets[0])
    assert torch.allclose(nodes[0], chunked_nodes[0])


def box_field(half: torch.Tensor):
    """Box field for [N, 3] or [1, N, 3] points -> [1, N]."""

    def field(points: torch.Tensor) -> torch.Tensor:
        q = points.abs() - half
        return (q.clamp_min(0).norm(dim=-1) + q.amax(dim=-1).clamp_max(0)).reshape(
            1, -1
        )

    return field


def test_volume_gradient_box_edges():
    """dV/da = 8 b c needs the edge velocity: edge nodes must follow both faces."""
    a = torch.tensor(0.71, requires_grad=True)
    half = torch.stack([a, torch.tensor(0.53), torch.tensor(0.37)])
    nodes, tets = stuff_one(box_field(half), *BOUNDS, 2.6 / 32)
    volume(nodes, tets).sum().backward()
    assert a.grad.item() == pytest.approx(8 * 0.53 * 0.37, rel=0.005)


def test_volume_gradient_concave_corner():
    """Cube minus a cube at its corner: 3 concave edges and a reflex corner, dV/ds = -3 s^2."""
    s = torch.tensor(0.3, requires_grad=True)
    outer, notch = box_field(torch.tensor(0.8)), box_field(s)
    nodes, tets = stuff_one(
        lambda x: torch.maximum(outer(x), -notch(x - 0.8)), *BOUNDS, 2.6 / 32
    )
    volume(nodes, tets).sum().backward()
    assert s.grad.item() == pytest.approx(-3 * 0.3**2, rel=0.03)


def test_batched_gradient_matches_single_rows():
    """One paired field call for all rows gives the same grads as each row alone."""
    a = torch.tensor([0.71, 0.55], requires_grad=True)

    def boxes(points: torch.Tensor) -> torch.Tensor:
        half = torch.stack(
            [a, torch.full_like(a, 0.53), torch.full_like(a, 0.37)], dim=1
        )  # [2, 3]
        if points.dim() == 2:
            points = points[None]
        q = points.abs() - half[:, None, :]
        return q.clamp_min(0).norm(dim=-1) + q.amax(dim=-1).clamp_max(0)

    nodes, tets = stuff(boxes, *BOUNDS, 2.6 / 32)
    (volume(nodes[0], tets[0]).sum() + volume(nodes[1], tets[1]).sum()).backward()
    expected = torch.full((2,), 8 * 0.53 * 0.37)
    assert torch.allclose(a.grad, expected, rtol=0.01)


@pytest.mark.parametrize("requires_grad", [False, True])
def test_float64_params(requires_grad):
    config = {
        "params": {"r": 1.0},
        "shapes": {"ball": {"type": "sphere", "radius": "$r", "center": [0, 0, 0]}},
        "output": "ball",
        "bounds": {
            "x": [-1.5, 1.5],
            "y": [-1.5, 1.5],
            "z": [-1.5, 1.5],
            "resolution": 16,
            "batch_size": 1,
        },
    }
    volumes, grads = [], []
    for dtype in (torch.float32, torch.float64):
        r = torch.tensor([[1.0]], dtype=dtype, requires_grad=requires_grad)
        program = CADProgram(config, config["params"]).with_params(r=r)
        mesh = program.volume_mesh(resolution=16)
        p = mesh.nodes[0][mesh.tets[0]]
        edges = p[:, 1:] - p[:, :1]
        volumes.append(torch.linalg.det(edges).sum() / 6)
        if requires_grad:
            grads.append(torch.autograd.grad(volumes[-1], r)[0].float())
    assert torch.allclose(volumes[0], volumes[1], rtol=1e-5)
    if requires_grad:
        assert torch.allclose(grads[0], grads[1], rtol=1e-3)
