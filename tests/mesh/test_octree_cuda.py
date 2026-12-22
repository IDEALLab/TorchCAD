"""CUDA octree pipeline vs the torch reference, both on the same compiled indexed field (same field bits)."""

from collections.abc import Sequence
from pathlib import Path

import pytest
import torch
from meshcheck import topology

from torchcad.compiler import dispatch
from torchcad.compiler.indexed import IndexedField
from torchcad.octree import Grid, reference
from torchcad.octree.cuda import pipeline
from torchcad.program import CADProgram

pytestmark = pytest.mark.cuda
ROOT = Path(__file__).parents[2]
MULTI = ROOT / "tests" / "programs" / "core" / "yaml" / "multi_body_three.yaml"
LIDAR = ROOT / "tests" / "programs" / "core" / "yaml" / "lidar_module.yaml"


def program(path: Path, batched: bool) -> CADProgram:
    prog = CADProgram.load_from_yaml(path, device="cuda")
    if batched:
        prog = prog.with_params(
            sphere_radius=torch.tensor([[0.8], [0.6]], device="cuda"),
            box_size=torch.tensor([[1.2], [0.9]], device="cuda"),
        )
    return prog


def indexed(prog: CADProgram, names: Sequence[str | None]) -> IndexedField:
    field = dispatch.indexed_field(prog, list(names))
    assert field is not None
    return field


def same(gpu, ref, h: float) -> None:
    """Same topology and slot offsets; positions and Hermite data equal up to rounding."""
    assert torch.equal(gpu.vertex_offsets.cpu(), ref.vertex_offsets.cpu())
    assert torch.equal(gpu.face_offsets.cpu(), ref.face_offsets.cpu())
    assert torch.equal(gpu.faces, ref.faces)
    assert torch.equal(gpu.vertex_edges, ref.vertex_edges)
    assert torch.equal(gpu.hermite.slot, ref.hermite.slot)
    assert torch.equal(gpu.clipped.cpu(), ref.clipped.cpu())
    assert torch.allclose(
        gpu.hermite.crossing, ref.hermite.crossing, atol=1e-6 * h, rtol=0
    )
    assert torch.allclose(gpu.hermite.normal, ref.hermite.normal, atol=1e-5)
    assert torch.allclose(gpu.vertices, ref.vertices, atol=1e-4 * h, rtol=1e-6)


@pytest.mark.parametrize("surface", ["dmc", "dc"])
@pytest.mark.parametrize("case", ["multi_batched", "lidar"])
def test_cuda_matches_reference(surface: str, case: str) -> None:
    prog = program(MULTI if case == "multi_batched" else LIDAR, case == "multi_batched")
    field = indexed(prog, prog.body_names)
    grid = Grid(prog.xyz_min, prog.xyz_max, 64, field.slot_body.shape[0])
    gpu = pipeline.extract(field, grid, surface)
    ref = reference.extract(
        field, grid, surface, lipschitz=None, device=torch.device("cuda")
    )
    same(gpu, ref, max(hi - lo for lo, hi in zip(prog.xyz_min, prog.xyz_max)) / 64)
    top = topology(gpu.vertices, gpu.faces)
    assert top["nonmanifold"] == 0 and top["degenerate"] == 0


def test_sizing_run_then_overflow_grows_and_repeats() -> None:
    """First call sizes the buffers; with tiny remembered capacities every stage overflows once, same result."""
    prog = program(MULTI, True)
    field = indexed(prog, prog.body_names)
    grid = Grid(prog.xyz_min, prog.xyz_max, 64, field.slot_body.shape[0])
    pipeline._remembered.clear()
    full = pipeline.extract(field, grid, "dc")
    (key,) = pipeline._remembered
    sized = dict(pipeline._remembered[key])
    pipeline._remembered[key] = {stage: 16 for stage in sized}
    again = pipeline.extract(field, grid, "dc")
    assert torch.equal(again.faces, full.faces)
    assert torch.equal(again.vertices, full.vertices)
    assert all(pipeline._remembered[key][s] >= 16 for s in sized)


@pytest.mark.parametrize(
    "options",
    [
        {"CHUNKS": 1},
        {"CHUNKS": 3, "REUSE": True},
        {"CUT": None},
        {"CUT": 0.1},
        {"FIXED_CUT": 600, "REUSE": True},
    ],
)
def test_field_chunks_same_mesh(options: dict, monkeypatch: pytest.MonkeyPatch) -> None:
    """The field compiles in chunks linked with the mesher kernels: chunking options do not change a bit."""
    from torchcad.octree.cuda import source

    prog = program(LIDAR, False)
    field = indexed(prog, prog.body_names)
    grid = Grid(prog.xyz_min, prog.xyz_max, 64, field.slot_body.shape[0])
    want = pipeline.extract(field, grid, "dc")
    for name, value in options.items():
        monkeypatch.setattr(source, name, value)
    monkeypatch.setattr(source, "_programs", {})
    monkeypatch.setattr(source, "_reused", {})
    for _ in range(
        2 if options.get("REUSE") else 1
    ):  # REUSE: the second compile reuses every chunk
        source._programs.clear()
        got = pipeline.extract(field, grid, "dc")
        assert torch.equal(got.vertices, want.vertices) and torch.equal(
            got.faces, want.faces
        )
        assert torch.equal(got.hermite.normal, want.hermite.normal)
    if options.get("REUSE"):
        assert source.last_compile["compiled"] == 0


@pytest.mark.parametrize("sizing_factor", [4, 1])
def test_hash_corners_match_sort(
    monkeypatch: pytest.MonkeyPatch, sizing_factor: int
) -> None:
    """Hash corner dedupe gives the sort's result; a too small sizing-run table (factor 1) fills and is redone."""
    prog = program(LIDAR, False)
    field = indexed(prog, prog.body_names)
    grid = Grid(prog.xyz_min, prog.xyz_max, 64, field.slot_body.shape[0])
    monkeypatch.setattr(pipeline, "CORNER_DEDUPE", "sort")
    pipeline._remembered.clear()
    ref = pipeline.extract(field, grid, "dc")
    monkeypatch.setattr(pipeline, "CORNER_DEDUPE", "hash")
    monkeypatch.setattr(pipeline, "HASH_SIZING_FACTOR", sizing_factor)
    pipeline._remembered.clear()
    for _ in range(2):  # sizing run, then a run on the remembered capacities
        out = pipeline.extract(field, grid, "dc")
        assert torch.equal(out.faces, ref.faces)
        assert torch.equal(out.vertices, ref.vertices)
        assert torch.equal(out.vertex_edges, ref.vertex_edges)


def fold_vertices(
    vertices: torch.Tensor, faces: torch.Tensor, min_area: float = 0.0
) -> torch.Tensor:
    """Vertices of the folds: pairs of faces that share an edge and whose normals differ by more than 150 degrees.
    Pairs with a face smaller than min_area do not count."""
    p = vertices[faces].double()
    n = torch.linalg.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    area = n.norm(dim=1) / 2
    n = n / (2 * area[:, None]).clamp(min=1e-30)
    e = (
        torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        .sort(dim=1)
        .values
    )
    key = e[:, 0] * (vertices.shape[0] + 1) + e[:, 1]
    fid = torch.arange(faces.shape[0], device=faces.device).repeat(3)
    key, order = key.sort()
    fid = fid[order]
    pair = torch.nonzero(key[1:] == key[:-1]).squeeze(1)
    a, b = fid[pair], fid[pair + 1]
    fold = (n[a] * n[b]).sum(1) < reference.FOLD_COS
    fold &= torch.minimum(area[a], area[b]) > min_area
    return faces[torch.cat([a[fold], b[fold]])].unique()


REVOLVE = ROOT / "tests" / "programs" / "core" / "yaml" / "revolve_complex.yaml"
STINGRAY = ROOT / "tests" / "programs" / "aero" / "yaml" / "stingray_uav.yaml"


def window(
    prog: CADProgram, centre: tuple[float, float, float], resolution: int, cells: int
) -> tuple[tuple, tuple]:
    """Box of `cells` cells per axis around centre, on the cell grid of the program box at `resolution`."""
    lo, hi = [], []
    for a in range(3):
        h = (prog.xyz_max[a] - prog.xyz_min[a]) / resolution
        start = round((centre[a] - prog.xyz_min[a]) / h) - cells // 2
        lo.append(prog.xyz_min[a] + start * h)
        hi.append(prog.xyz_min[a] + (start + cells) * h)
    return tuple(lo), tuple(hi)


@pytest.mark.parametrize("cut_repair", [False, True])
@pytest.mark.parametrize("case", ["multi_batched", "lidar", "stingray"])
def test_cuda_matches_reference_cross_guard(
    monkeypatch: pytest.MonkeyPatch, case: str, cut_repair: bool
) -> None:
    """With the cross-quad guard on, CUDA and the torch reference give the same mesh. "stingray": 32^3 cells of the
    256 grid around two folds across quads (wing tip), where the guard changes the mesh. (revolve has CUDA/reference
    QEF differences already without the guard: not used.)"""
    path = {"multi_batched": MULTI, "lidar": LIDAR, "stingray": STINGRAY}[case]
    prog = program(path, case == "multi_batched")
    field = indexed(prog, prog.body_names if prog.is_multi_body else [None])
    if case == "stingray":
        lo, hi = window(prog, (-1.6, -0.68, 0.44), 256, 32)
        grid = Grid(lo, hi, 32, field.slot_body.shape[0])
    else:
        grid = Grid(prog.xyz_min, prog.xyz_max, 64, field.slot_body.shape[0])
    monkeypatch.setattr(reference, "CROSS_QUAD_GUARD", False)
    plain = pipeline.extract(field, grid, "dc")
    monkeypatch.setattr(reference, "CROSS_QUAD_GUARD", True)
    monkeypatch.setattr(reference, "CUT_REPAIR", cut_repair)
    gpu = pipeline.extract(field, grid, "dc")
    ref = reference.extract(
        field, grid, "dc", lipschitz=None, device=torch.device("cuda")
    )
    same(gpu, ref, max(b - a for a, b in zip(grid.lo, grid.hi)) / grid.resolution)
    if case == "stingray":
        assert not (
            torch.equal(gpu.vertices, plain.vertices)
            and torch.equal(gpu.faces, plain.faces)
        )


@pytest.mark.parametrize("cut_repair", [False, True])
def test_cross_quad_guard_removes_folds(
    monkeypatch: pytest.MonkeyPatch, cut_repair: bool
) -> None:
    """revolve_complex 256 keeps folds across quads (sharp edges on cell faces); the cross-quad guard removes them
    and keeps the topology."""
    prog = CADProgram.load_from_yaml(REVOLVE, device="cuda")
    field = indexed(prog, prog.body_names if prog.is_multi_body else [None])
    grid = Grid(prog.xyz_min, prog.xyz_max, 256, field.slot_body.shape[0])
    # Three collinear vertices give a triangle of area ~1e-22, whose normal is rounding noise: not a fold.
    # The real folds have triangles of 4e-9 and more.
    min_area = 1e-12
    monkeypatch.setattr(reference, "CROSS_QUAD_GUARD", False)
    plain = pipeline.extract(field, grid, "dc")
    assert fold_vertices(plain.vertices, plain.faces, min_area).numel() > 0
    monkeypatch.setattr(reference, "CROSS_QUAD_GUARD", True)
    monkeypatch.setattr(reference, "CUT_REPAIR", cut_repair)
    out = pipeline.extract(field, grid, "dc")
    assert fold_vertices(out.vertices, out.faces, min_area).numel() == 0
    assert out.faces.shape == plain.faces.shape
    moved = torch.nonzero((out.vertices != plain.vertices).any(1)).squeeze(1)
    assert torch.isin(moved, fold_vertices(plain.vertices, plain.faces)).all()
    top = topology(out.vertices, out.faces)
    assert top["nonmanifold"] == 0 and top["degenerate"] == 0 and top["boundary"] == 0


@pytest.mark.parametrize("lipschitz", [0.2, 1.1])
def test_missing_cells_match_reference(lipschitz: float) -> None:
    """Holes (bipolar edges next to a pruned cell): counted per slot, the same on CUDA and in the reference;
    none with a valid L, some with a far too small L."""
    prog = program(MULTI, True)
    field = indexed(prog, prog.body_names)
    grid = Grid(prog.xyz_min, prog.xyz_max, 64, field.slot_body.shape[0])
    gpu = pipeline.extract(field, grid, "dmc", lipschitz)
    ref = reference.extract(field, grid, "dmc", lipschitz, device=torch.device("cuda"))
    assert gpu.missing.tolist() == ref.missing.tolist()
    assert (sum(gpu.missing.tolist()) > 0) == (lipschitz < 1)


def test_region_table_keeps_the_mesh() -> None:
    """A region table of L (heuristic slots) prunes more but keeps every surface cell: same mesh."""
    prog = program(MULTI, True)
    field = indexed(prog, prog.body_names)
    grid = Grid(prog.xyz_min, prog.xyz_max, 64, field.slot_body.shape[0])
    n = field.slot_body.shape[0]
    full = pipeline.extract(field, grid, "dc", 1.1)
    table = torch.full((n, 8**3), 1.1, device="cuda")
    regional = pipeline.extract(
        field, grid, "dc", 4.0, region=table
    )  # the table replaces L = 4 at every level
    tested_regional = pipeline.last_stats["tested"]
    pipeline.extract(field, grid, "dc", 4.0)
    tested_full = pipeline.last_stats["tested"]
    assert isinstance(tested_regional, list) and isinstance(tested_full, list)
    assert sum(tested_regional) < sum(tested_full)
    assert torch.equal(regional.faces, full.faces)
    assert torch.allclose(regional.vertices, full.vertices)
