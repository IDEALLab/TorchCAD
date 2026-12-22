"""Meshing, volume meshing and point clouds through the compiler (dispatch.body_shape) vs eager.

Same mesher (sparse-dmc, stuffing, point cloud sampler); only the field evaluation differs. Checked:
equal vertex / face (node / tet, point) counts per body and design, and a small symmetric Hausdorff
distance (the compiled field may differ from eager by rounding, which moves vertices a little).
"""

import warnings
from pathlib import Path

import pytest
import torch
from fixture_files import FIXTURES
from torch import Tensor

from torchcad.compiler import dispatch
from torchcad.mesh import MeshResult
from torchcad.program import CADProgram

EXAMPLES = Path(__file__).parents[2] / "tests" / "programs" / "core" / "yaml"
DEVICES = [pytest.param("cuda", marks=pytest.mark.cuda)]
PROGRAMS = {
    "single": FIXTURES / "taps_small.yaml",
    "multi": EXAMPLES / "multi_body_three.yaml",
}
RESOLUTION = 48
HAUSDORFF = 1e-3  # times the cell size


@pytest.fixture(autouse=True)
def _compiled_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests check the compiled backend (CUDA only): TORCHCAD_BACKEND=compiled."""
    monkeypatch.setenv(dispatch.BACKEND_ENV, "compiled")


def load(path: Path, device: str) -> CADProgram:
    return CADProgram.load_from_yaml(path, device=device)


def by_body(result: MeshResult | dict[str, MeshResult]) -> dict[str, MeshResult]:
    """Single-body result -> {"": result}; multi-body dict as is."""
    return result if isinstance(result, dict) else {"": result}


def hausdorff(a: Tensor, b: Tensor, chunk: int = 4096) -> float:
    """Symmetric Hausdorff distance between two point sets [N, 3] and [M, 3]."""

    def one_way(x: Tensor, y: Tensor) -> float:
        return max(
            torch.cdist(x[i : i + chunk].double(), y.double())
            .min(dim=1)
            .values.max()
            .item()
            for i in range(0, len(x), chunk)
        )

    if len(a) == 0 or len(b) == 0:
        return 0.0 if len(a) == len(b) else float("inf")
    return max(one_way(a, b), one_way(b, a))


def cell_size(prog: CADProgram) -> float:
    return max(hi - lo for lo, hi in zip(prog.xyz_min, prog.xyz_max)) / RESOLUTION


def compare(
    compiled: list[Tensor], eager: list[Tensor], tol: float, label: str
) -> None:
    """Equal counts per design and Hausdorff distance below tol."""
    assert len(compiled) == len(eager), label
    for b, (c, e) in enumerate(zip(compiled, eager)):
        assert c.shape == e.shape, (
            f"{label} design {b}: {tuple(c.shape)} vs {tuple(e.shape)}"
        )
        if c.dtype.is_floating_point:
            distance = hausdorff(c.detach(), e.detach())
            assert distance <= tol, (
                f"{label} design {b}: Hausdorff {distance:.3g} > {tol:.3g}"
            )


def assert_compiled(prog: CADProgram) -> None:
    """The program went through the compiler (not the eager fallback)."""
    entries = list(prog._compiled.values())
    assert entries and all(entry.field is not None for entry in entries)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("program", PROGRAMS)
def test_mesh_compiled_matches_eager(device: str, program: str) -> None:
    """sparse-dmc mesh: compiled field == eager field in counts, vertices within a small Hausdorff distance."""
    prog = load(PROGRAMS[program], device)
    compiled = by_body(
        prog.mesh(mesher="sparse-dmc", resolution=RESOLUTION, bodies="all")
    )
    assert_compiled(prog)
    eager = by_body(
        prog.mesh(
            mesher="sparse-dmc", resolution=RESOLUTION, bodies="all", backend="eager"
        )
    )
    assert compiled.keys() == eager.keys()
    for name in compiled:
        compare(compiled[name].faces, eager[name].faces, 0.0, f"{program} {name} faces")
        compare(
            compiled[name].vertices,
            eager[name].vertices,
            HAUSDORFF * cell_size(prog),
            f"{program} {name}",
        )


@pytest.mark.parametrize("device", DEVICES)
def test_volume_mesh_compiled_matches_eager(device: str) -> None:
    """Stuffing tet mesh: same counts, nodes within a small Hausdorff distance."""
    prog = load(PROGRAMS["multi"], device)
    compiled = prog.volume_mesh(resolution=RESOLUTION)
    eager = prog.volume_mesh(resolution=RESOLUTION, backend="eager")
    for name in compiled:
        compare(compiled[name].tets, eager[name].tets, 0.0, f"{name} tets")
        compare(
            compiled[name].nodes, eager[name].nodes, HAUSDORFF * cell_size(prog), name
        )


@pytest.mark.parametrize("device", DEVICES)
def test_point_cloud_compiled_matches_eager(device: str) -> None:
    """Point cloud (snapped with the field gradient): same counts, points within a small Hausdorff distance."""
    prog = load(PROGRAMS["single"], device)
    compiled = prog.point_cloud(resolution=RESOLUTION, uniform=False)
    eager = prog.point_cloud(resolution=RESOLUTION, uniform=False, backend="eager")
    compare(compiled.points, eager.points, HAUSDORFF * cell_size(prog), "points")


# sparse-dmc vertex gradients with B > 1 evaluate eager by design (docs/content/compiler.md, "What runs compiled")
@pytest.mark.filterwarnings("ignore:torchcad.compiler:UserWarning")
@pytest.mark.parametrize("device", DEVICES)
def test_mesh_volume_gradient_matches_eager(device: str) -> None:
    """d volume / d param through a compiled mesh == through an eager mesh (batched param, B = 2)."""
    prog = load(PROGRAMS["single"], device)
    grads = {}
    for backend in ("compiled", "eager"):
        radius = torch.tensor([[0.6], [0.7]], device=device, requires_grad=True)
        batched = prog.with_params(r_a=radius)
        volume = batched.compute_volume(
            batched.mesh(mesher="sparse-dmc", resolution=RESOLUTION, backend=backend)
        )
        assert isinstance(volume, Tensor)
        (grads[backend],) = torch.autograd.grad(volume.sum(), radius)
    torch.testing.assert_close(grads["compiled"], grads["eager"], rtol=1e-4, atol=1e-6)


@pytest.mark.parametrize("device", DEVICES)
def test_one_body_kernel_equals_program(device: str) -> None:
    """evaluate_body (the tape cut down to one body) gives the bits of prog(points)[name]; one kernel per body."""
    prog = load(PROGRAMS["multi"], device)
    points = (
        torch.rand(3000, 3, generator=torch.Generator().manual_seed(0)) * 4 - 2
    ).to(device)
    every = prog(points)
    assert isinstance(every, dict)
    for name in prog.body_names:
        assert torch.equal(dispatch.evaluate_body(prog, name, points), every[name])
    (entry,) = prog._compiled.values()
    assert sorted(entry.body_fields) == sorted(prog.body_names)


@pytest.mark.parametrize("device", DEVICES)
def test_eager_backend_uses_eager_shapes(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """TORCHCAD_BACKEND=eager and backend="eager": the mesher gets the eager shape, nothing compiles."""
    prog = load(PROGRAMS["multi"], device)
    assert dispatch.body_shape(prog, "box_body", "eager") is prog.get_shape("box_body")
    monkeypatch.setenv(dispatch.BACKEND_ENV, "eager")
    assert dispatch.body_shape(prog, "box_body") is prog.get_shape("box_body")
    prog.mesh(mesher="sparse-dmc", resolution=16)
    assert not prog._compiled


@pytest.mark.parametrize("device", DEVICES)
def test_batched_point_cloud_runs_compiled(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """B > 1 point clouds query [B, N, 3] points: compiled (per-design points), no fallback warning."""
    monkeypatch.setattr(dispatch, "_warned", set())
    prog = load(PROGRAMS["single"], device).with_params(
        r_a=torch.tensor([[0.6], [0.7]], device=device)
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compiled = prog.point_cloud(resolution=RESOLUTION, uniform=False)
    messages = [str(w.message) for w in caught if "torchcad.compiler" in str(w.message)]
    assert messages == []
    eager = prog.point_cloud(resolution=RESOLUTION, uniform=False, backend="eager")
    compare(
        compiled.points, eager.points, HAUSDORFF * cell_size(prog), "batched points"
    )


@pytest.mark.cuda
def test_lidar_mesh_compiled_matches_eager() -> None:
    """lidar_module (18 bodies, lofts and surfaces), CUDA fp32: sparse-dmc meshes per body."""
    prog = load(FIXTURES / "lidar_module.yaml", "cuda")
    compiled = prog.mesh(mesher="sparse-dmc", resolution=RESOLUTION, bodies="all")
    assert_compiled(prog)
    eager = prog.mesh(
        mesher="sparse-dmc", resolution=RESOLUTION, bodies="all", backend="eager"
    )
    for name in compiled:
        compare(compiled[name].faces, eager[name].faces, 0.0, f"lidar {name} faces")
        compare(
            compiled[name].vertices,
            eager[name].vertices,
            HAUSDORFF * cell_size(prog),
            f"lidar {name}",
        )
