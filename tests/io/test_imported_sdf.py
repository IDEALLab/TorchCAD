"""Reader-primitive tests: imported_sdf accuracy, batching, gradients, YAML, MC.

Bakes simple analytic solids (sphere/box) with the Phase-1 baker, loads them
through imported_sdf, and checks the query against the closed-form SDF. This is
where the field-accuracy thresholds live (the baker tests only check shape).
"""

import shutil

import pytest
import torch

pytest.importorskip("trimesh")
pytest.importorskip("point_cloud_utils")
import trimesh

from torchcad.io.sdf_import import bake_sdf_asset
from torchcad.program import CADProgram
from torchcad.stdlib.imported import imported_sdf_lookup


def _bake_sphere(tmp_path, radius=1.0, quality="normal", **ov):
    src = trimesh.creation.icosphere(subdivisions=4, radius=radius)
    p = tmp_path / "sphere.stl"
    src.export(str(p))
    bake_sdf_asset(p, tmp_path / "sphere.safetensors", quality=quality, **ov)
    return tmp_path / "sphere.safetensors"


@pytest.fixture(scope="module")
def baked_sphere(tmp_path_factory):
    """The radius-1, normal-quality sphere, baked once for the module."""
    return _bake_sphere(tmp_path_factory.mktemp("bake"))


@pytest.fixture
def sphere(baked_sphere, tmp_path):
    """A copy of the baked sphere in this test's tmp_path."""
    path = tmp_path / "sphere.safetensors"
    shutil.copy(baked_sphere, path)
    return path


def _load(asset_path, batch_size=1):
    return imported_sdf_lookup(
        asset=asset_path.name,
        batch_size=batch_size,
        yaml_dir=asset_path.parent,
        device=torch.device("cpu"),
    )


@pytest.mark.slow
def test_near_surface_accuracy_vs_analytic_sphere(sphere):
    shape = _load(sphere)

    # Points just off the sphere surface (within the fine band).
    torch.manual_seed(0)
    dirs = torch.randn(4000, 3)
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)
    offsets = torch.empty(4000, 1).uniform_(-0.05, 0.05)
    pts = dirs * (1.0 + offsets)  # radius ~ [0.95, 1.05]

    sdf = shape(pts)[0]  # [N]
    analytic = pts.norm(dim=-1) - 1.0
    err = (sdf - analytic).abs()
    assert err.mean() < 5e-3, f"mean err {err.mean():.2e}"
    assert torch.quantile(err, 0.95) < 1e-2, f"p95 err {torch.quantile(err, 0.95):.2e}"


@pytest.mark.slow
def test_sign_negative_inside(sphere):
    shape = _load(sphere)
    inside = shape(torch.zeros(1, 3))[0, 0]
    assert inside < 0
    assert abs(inside - (-1.0)) < 0.05  # center distance ~ -radius


@pytest.mark.slow
def test_gradient_is_unit_near_surface(sphere):
    shape = _load(sphere)
    field = shape.imported_field

    dirs = torch.randn(512, 3)
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)
    pts = (dirs * 1.02).clone().requires_grad_(True)  # just outside surface
    d = field.query(pts)
    d.sum().backward()
    gnorm = pts.grad.norm(dim=-1)
    assert gnorm.min() > 0.7 and gnorm.max() < 1.3, (
        f"|grad| range [{gnorm.min():.2f}, {gnorm.max():.2f}] — should be ~1"
    )


@pytest.mark.slow
def test_box_extended_far_field(sphere):
    """Outside the baked cube the SDF must keep growing (no plateau) with ~unit
    gradient, so optimization far away still has signal."""
    shape = _load(sphere)
    field = shape.imported_field

    # Along +x, well past the padded cube (hi.x = 1.1).
    xs = torch.tensor([2.0, 5.0, 10.0])
    pts = torch.stack([xs, torch.zeros(3), torch.zeros(3)], dim=-1).requires_grad_(True)
    d = field.query(pts)
    # Monotonic increasing, roughly distance-to-surface (~ x - 1).
    assert torch.all(d[1:] > d[:-1])
    assert (d - (xs - 1.0)).abs().max() < 0.2
    d.sum().backward()
    assert pts.grad.norm(dim=-1).min() > 0.7


@pytest.mark.slow
def test_batched_contract(sphere):
    shape = _load(sphere, batch_size=3)
    pts = torch.randn(3, 100, 3)  # [B, N, 3] with distinct rows per batch
    out = shape(pts)
    assert out.shape == (3, 100)
    # Unbatched [N,3] via __call__ expands to the shape's batch.
    out1 = shape(torch.randn(100, 3))
    assert out1.shape == (3, 100)


@pytest.mark.slow
def test_yaml_load_and_evaluate(sphere, tmp_path):
    yaml_text = """
bounds:
  x: [-1.5, 1.5]
  y: [-1.5, 1.5]
  z: [-1.5, 1.5]
  resolution: 32
  batch_size: 1
shapes:
  ball:
    type: imported_sdf_lookup
    asset: ./sphere.safetensors
output: ball
"""
    (tmp_path / "prog.yaml").write_text(yaml_text)
    prog = CADProgram.load_from_yaml(tmp_path / "prog.yaml")
    assert prog.batch_size == 1
    sdf = prog(torch.zeros(1, 3))
    assert sdf.shape == (1, 1)
    assert sdf[0, 0] < 0  # origin inside


@pytest.mark.slow
def test_absolute_asset_path(sphere, tmp_path):
    # An absolute asset path must load regardless of yaml_dir (the GUI's bake
    # picker hands back absolute paths). Regression for "asset not found" when
    # an absolute/~ path was naively joined onto yaml_dir.
    shape = imported_sdf_lookup(
        asset=str(sphere.resolve()),  # absolute; yaml_dir is irrelevant
        batch_size=1,
        yaml_dir=tmp_path / "some" / "other" / "dir",
        device=torch.device("cpu"),
    )
    assert shape(torch.zeros(1, 3))[0, 0] < 0  # origin inside


@pytest.mark.slow
def test_tilde_asset_path(sphere, tmp_path, monkeypatch):
    # "~" must expand to the home dir, not be joined literally onto yaml_dir.
    monkeypatch.setenv("HOME", str(tmp_path))  # so ~ -> tmp_path
    shape = imported_sdf_lookup(
        asset="~/sphere.safetensors",
        batch_size=1,
        yaml_dir=tmp_path / "unrelated",
        device=torch.device("cpu"),
    )
    assert shape(torch.zeros(1, 3))[0, 0] < 0
    assert sphere.exists()


@pytest.mark.slow
def test_yaml_compose_with_translate(sphere, tmp_path):
    """imported_sdf has no placement params — placement is via translate/scale."""
    yaml_text = """
bounds:
  x: [-1.0, 5.0]
  y: [-1.5, 1.5]
  z: [-1.5, 1.5]
  resolution: 32
  batch_size: 1
shapes:
  ball:
    type: imported_sdf_lookup
    asset: ./sphere.safetensors
  moved:
    type: translate
    shape: ball
    offset: [3.0, 0.0, 0.0]
output: moved
"""
    (tmp_path / "prog.yaml").write_text(yaml_text)
    prog = CADProgram.load_from_yaml(tmp_path / "prog.yaml")
    # Center of the moved sphere is now at x=3.
    assert prog(torch.tensor([[3.0, 0.0, 0.0]]))[0, 0] < 0
    assert prog(torch.tensor([[0.0, 0.0, 0.0]]))[0, 0] > 0  # origin now outside


@pytest.mark.slow
def test_marching_cubes_reconstructs_sphere(sphere):
    shape = _load(sphere)
    result = shape.get_mesh(
        xyz_min=(-1.3, -1.3, -1.3),
        xyz_max=(1.3, 1.3, 1.3),
        resolution=64,
        mesher="skimage",
    )
    verts = result.vertices[0]
    assert verts.shape[0] > 100
    r = verts.norm(dim=-1)
    assert abs(r.mean().item() - 1.0) < 0.05  # reconstructed radius ~ 1
    assert r.std().item() < 0.05  # round, not lumpy


@pytest.mark.slow
def test_learnable_field_is_trainable(sphere):
    shape = imported_sdf_lookup(
        asset="sphere.safetensors",
        batch_size=1,
        yaml_dir=sphere.parent,
        device=torch.device("cpu"),
        learnable=True,
    )
    field = shape.imported_field
    params = field.parameters()
    assert len(params) == 2 and all(p.requires_grad for p in params)
    loss = shape(torch.randn(50, 3)).sum()
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in params)


@pytest.mark.slow
def test_fine_quality_tighter(tmp_path):
    _bake_sphere(tmp_path, radius=1.0, quality="fine")
    shape = _load(tmp_path / "sphere.safetensors")
    dirs = torch.randn(4000, 3)
    dirs = dirs / dirs.norm(dim=-1, keepdim=True)
    pts = dirs * (1.0 + torch.empty(4000, 1).uniform_(-0.03, 0.03))
    err = (shape(pts)[0] - (pts.norm(dim=-1) - 1.0)).abs()
    assert torch.quantile(err, 0.95) < 2e-3
