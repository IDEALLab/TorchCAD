"""Eager fields on the CUDA octree pipeline (buffer kernels, field evaluated by torch between the kernels) vs the
torch reference on the same eager field."""

from pathlib import Path

import pytest
import torch
from meshcheck import is_closed_manifold

from torchcad.mesh import sdf_to_mesh
from torchcad.octree import Grid, api, reference
from torchcad.octree.cuda import pipeline
from torchcad.octree.fields import EagerSlotField
from torchcad.program import CADProgram

pytestmark = pytest.mark.cuda
ROOT = Path(__file__).parents[2]
MULTI = ROOT / "tests" / "programs" / "core" / "yaml" / "multi_body_three.yaml"
LIDAR = ROOT / "tests" / "programs" / "core" / "yaml" / "lidar_module.yaml"
CUDA = torch.device("cuda")


def sphere(p: torch.Tensor) -> torch.Tensor:
    return (p.norm(dim=-1) - 0.7).reshape(1, -1)


def box(p: torch.Tensor) -> torch.Tensor:
    q = p.abs() - torch.tensor([0.5, 0.35, 0.2], device=p.device)
    return (q.clamp(min=0).norm(dim=-1) + q.max(-1).values.clamp(max=0)).reshape(1, -1)


def two_spheres(p: torch.Tensor) -> torch.Tensor:
    """Plain callable with B = 2: [N, 3] -> [2, N]."""
    return p.norm(dim=-1)[None] - torch.tensor([[0.5], [0.8]], device=p.device)


def program_field(path: Path, batched: bool) -> tuple[EagerSlotField, tuple, tuple]:
    prog = CADProgram.load_from_yaml(path, device="cuda")
    if batched:
        prog = prog.with_params(
            sphere_radius=torch.tensor([[0.8], [0.6]], device="cuda"),
            box_size=torch.tensor([[1.2], [0.9]], device="cuda"),
        )
    names = prog.body_names if prog.is_multi_body else [None]
    designs = [prog.get_shape(n).batch_size or 1 for n in names]
    return (
        EagerSlotField([prog.get_shape(n) for n in names], designs, CUDA),
        prog.xyz_min,
        prog.xyz_max,
    )


def case(name: str) -> tuple[EagerSlotField, tuple, tuple]:
    if name == "multi_batched":
        return program_field(MULTI, True)
    if name == "lidar":
        return program_field(LIDAR, False)
    fn, b = {"sphere": (sphere, 1), "box": (box, 1), "two_spheres": (two_spheres, 2)}[
        name
    ]
    return EagerSlotField([fn], [b], CUDA), (-1.0,) * 3, (1.0,) * 3


@pytest.mark.parametrize("surface", ["dmc", "dc"])
@pytest.mark.parametrize(
    "name", ["sphere", "box", "two_spheres", "multi_batched", "lidar"]
)
def test_hybrid_matches_reference(name: str, surface: str) -> None:
    """Same cells, corners, edges, crossings (bit for bit) and faces; dmc vertices bit for bit, dc vertices up to the
    QEF solver's rounding (CUDA Jacobi vs torch eigh), normals up to the norm's rounding."""
    field, lo, hi = case(name)
    grid = Grid(lo, hi, 64, field.slot_body.shape[0])
    h = max(b - a for a, b in zip(lo, hi)) / 64
    gpu = pipeline.extract(field, grid, surface, 1.1)
    ref = reference.extract(field, grid, surface, 1.1, device=CUDA)
    assert torch.equal(gpu.hermite.crossing, ref.hermite.crossing)
    assert torch.equal(gpu.hermite.slot, ref.hermite.slot)
    assert torch.allclose(gpu.hermite.normal, ref.hermite.normal, atol=1e-6, rtol=0)
    assert torch.equal(gpu.vertex_offsets.cpu(), ref.vertex_offsets.cpu())
    assert torch.equal(gpu.faces, ref.faces)
    assert torch.equal(gpu.vertex_edges, ref.vertex_edges)
    assert gpu.missing.tolist() == ref.missing.tolist()
    assert torch.equal(gpu.clipped.cpu(), ref.clipped.cpu())
    if surface == "dmc":
        assert torch.equal(gpu.vertices, ref.vertices)
    else:
        assert torch.allclose(gpu.vertices, ref.vertices, atol=1e-4 * h, rtol=0)


def test_hybrid_holes_match_reference() -> None:
    """A far too small L: the same pruned cells, so the same hole counts as the reference."""
    field, lo, hi = case("multi_batched")
    grid = Grid(lo, hi, 64, field.slot_body.shape[0])
    gpu = pipeline.extract(field, grid, "dmc", 0.2)
    ref = reference.extract(field, grid, "dmc", 0.2, device=CUDA)
    assert (
        gpu.missing.tolist() == ref.missing.tolist() and sum(gpu.missing.tolist()) > 0
    )


def test_eager_field_needs_lipschitz() -> None:
    field, lo, hi = case("sphere")
    with pytest.raises(ValueError, match="no enclosure"):
        pipeline.extract(field, Grid(lo, hi, 32, 1), "dc", None)


def test_per_design_shape_eval_and_chunks_match_union_eval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A batched Shape is evaluated once on [B, N, 3] (each design its own points): same values as evaluating all
    designs at all points and keeping each point's row; chunked calls give the same values."""
    field, _, _ = case("multi_batched")
    assert any(field.per_design)
    n = 5000
    points = torch.rand(n, 3, device=CUDA) * 4 - 2
    slot = torch.randint(0, field.slot_body.shape[0], (n,), device=CUDA)
    union = EagerSlotField(field.shapes, field.designs, CUDA)
    union.per_design = [False] * len(field.shapes)
    want = union.value(points, slot)
    assert torch.allclose(field.value(points, slot), want, atol=1e-6, rtol=0)
    value, (v1, g1) = field.value(points, slot), field.value_grad(points, slot)
    from torchcad.utils import memory

    monkeypatch.setattr(memory, "SMALL_ITEMS", 64)
    monkeypatch.setattr(memory, "free_bytes", lambda device: 200_000)  # many chunks
    assert torch.equal(field.value(points, slot), value)
    v, g = field.value_grad(points, slot)
    assert torch.equal(v, v1) and torch.allclose(g, g1, atol=1e-6, rtol=0)


def test_sdf_to_mesh_on_cuda_runs_the_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    """An SDF callable on CUDA does not go through the torch reference; the mesh is closed; a second call reuses
    the learned pruning state of the callable."""

    def no_reference(*args, **kwargs):
        raise AssertionError("torch reference used on CUDA")

    monkeypatch.setattr(reference, "extract", no_reference)
    api._learned.clear()
    mesh = sdf_to_mesh(box, (-1, -1, -1), (1, 1, 1), 64, device=CUDA)
    assert mesh.backend == "octree" and is_closed_manifold(
        mesh.vertices[0], mesh.faces[0]
    )
    assert len(api._learned) == 1
    again = sdf_to_mesh(box, (-1, -1, -1), (1, 1, 1), 64, device=CUDA)
    assert torch.equal(again.faces[0], mesh.faces[0])
    assert len(api._learned) == 1
