"""Octree mesher, pure-torch reference: topology, parity with sparse-dmc, sharp edges, batching, gradients."""

import math

import pytest
import torch
from meshcheck import hausdorff, is_closed_manifold, topology, volume

from torchcad.octree import EagerSlotField, Grid, reference
from torchcad.octree.api import mesh_slots
from torchcad.shape_velocity import attach_shape_velocity, polygon_normals
from torchcad.sparsedmc import sparse_sdf_to_mesh
from torchcad.stdlib.operations.difference import difference
from torchcad.stdlib.operations.rotate import rotate
from torchcad.stdlib.primitives import box, sphere

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
LO, HI = (-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)


def t(*rows: list[float]) -> torch.Tensor:
    """[B, K] float tensor on the test device."""
    return torch.tensor(rows, dtype=torch.float32, device=DEVICE)


def ball(radius: float = 0.6):
    return sphere(radius=t([radius]), center=t([0.05, -0.03, 0.02]))


def tilted_box():
    """A box turned about two axes: sharp edges not aligned with the grid."""
    return rotate(rotate(box(size=t([1.0, 0.8, 0.6])), "z", t([0.4])), "x", t([0.3]))


def hollow_box(wall: float):
    """A box with a wall of the given thickness (thin-wall case)."""
    return difference(
        box(size=t([1.2, 1.2, 1.2])),
        box(size=t([1.2 - 2 * wall, 1.2 - 2 * wall, 1.2 - 2 * wall])),
    )


def run(shapes, surface: str, resolution: int = 32, n_designs: int = 1):
    grid = Grid(LO, HI, resolution, len(shapes) * n_designs)
    return mesh_slots(
        EagerSlotField(shapes, [n_designs] * len(shapes), DEVICE), grid, surface
    )


@pytest.mark.parametrize("surface", ["dmc", "dc"])
@pytest.mark.parametrize("make", [ball, tilted_box], ids=["ball", "tilted_box"])
def test_closed_manifold_genus_zero(surface: str, make) -> None:
    verts, faces, _ = run([make()], surface)
    assert is_closed_manifold(verts[0], faces[0])
    assert topology(verts[0], faces[0])["euler"] == 2


@pytest.mark.parametrize("surface", ["dmc", "dc"])
@pytest.mark.parametrize("wall_cells", [0.5, 1.0, 2.0])
def test_thin_walls_stay_manifold(surface: str, wall_cells: float) -> None:
    resolution = 32
    verts, faces, _ = run(
        [hollow_box(wall_cells * 2.0 / resolution)], surface, resolution
    )
    top = topology(verts[0], faces[0])
    assert top["boundary"] == 0 and top["nonmanifold"] == 0


@pytest.mark.parametrize("make", [ball, tilted_box], ids=["ball", "tilted_box"])
def test_dmc_matches_sparse_dmc(make) -> None:
    """surface='dmc' with 0 Illinois steps is today's sparse-dmc mesh (same vertices, same face count)."""
    shape = make()
    verts, faces, _ = run([shape], "dmc", 64)
    with torch.no_grad():
        ref_v, ref_f, _ = sparse_sdf_to_mesh(shape, LO, HI, 64, 1, device=DEVICE)
    assert faces[0].shape[0] == ref_f[0].shape[0]
    assert verts[0].shape[0] == ref_v[0].shape[0]
    assert hausdorff(verts[0], ref_v[0]) < 1e-5


def test_dc_is_sharper_than_dmc() -> None:
    """On a turned box, DC vertices sit on the surface at edges and corners; DMC mass points do not.

    p99, not max: the fold guard moves a few vertices of folded quads back to their mass points.
    """
    shape = tilted_box()
    errors = {}
    for surface in ("dmc", "dc"):
        verts, _, _ = run([shape], surface, 32)
        errors[surface] = shape(verts[0]).abs().quantile(0.99).item()
    assert errors["dc"] < 0.1 * errors["dmc"]


def test_designs_and_bodies_are_independent() -> None:
    """A batched body (2 designs) and a body without batch in one call: each slot equals its own call."""
    radii, centres = t([0.5], [0.7]), t([0.0, 0.0, 0.0], [0.1, 0.0, 0.0])
    shapes = [sphere(radius=radii, center=centres), tilted_box()]
    field = EagerSlotField(shapes, [2, 1], DEVICE)
    verts, faces, _ = mesh_slots(field, Grid(LO, HI, 32, 3), "dc")
    for slot in range(3):
        body, design = int(field.slot_body[slot]), int(field.slot_design[slot])
        alone = (
            sphere(
                radius=radii[design : design + 1], center=centres[design : design + 1]
            )
            if body == 0
            else tilted_box()
        )
        v1, f1, _ = run([alone], "dc", 32)
        assert torch.equal(faces[slot], f1[0])
        assert torch.allclose(verts[slot], v1[0], atol=1e-6)


@pytest.mark.parametrize("surface", ["dmc", "dc"])
def test_volume_gradient_matches_finite_differences(surface: str) -> None:
    radius = t([0.6]).requires_grad_(True)
    grid = Grid(LO, HI, 64, 1)

    def vol(r: torch.Tensor) -> torch.Tensor:
        shape = sphere(radius=r, center=t([0.0, 0.0, 0.0]))
        verts, faces, _ = mesh_slots(
            EagerSlotField([shape], [1], DEVICE), grid, surface
        )
        return volume(verts[0], faces[0])

    (grad,) = torch.autograd.grad(vol(radius), radius)
    step = 1e-2
    with torch.no_grad():
        fd = (vol(radius + step) - vol(radius - step)) / (2 * step)
    assert grad.item() == pytest.approx(fd.item(), rel=2e-2)
    assert grad.item() == pytest.approx(4 * math.pi * 0.6**2, rel=2e-2)


def test_hermite_plane_velocity_matches_facet_plane_velocity_on_a_sharp_box() -> None:
    """The Hermite-plane velocity agrees with the facet-plane velocity (sparse-dmc) at box corners and edges."""
    size = t([1.0, 0.8, 0.6]).requires_grad_(True)
    shape = rotate(box(size=size), "z", t([0.4]))
    verts, faces, ex = run([shape], "dc", 32)
    hermite = torch.autograd.grad(volume(verts[0], faces[0]), size, retain_graph=True)[
        0
    ]
    plain = ex.vertices[ex.vertex_offsets[0] : ex.vertex_offsets[1]]
    inward = -polygon_normals(plain, faces[0])
    (facet_verts,) = attach_shape_velocity(
        shape, [plain], [faces[0]], [inward], 2.0 / 32
    )
    facet = torch.autograd.grad(volume(facet_verts, faces[0]), size)[0]
    assert torch.allclose(hermite, facet, rtol=2e-2)
    exact = torch.tensor([0.8 * 0.6, 1.0 * 0.6, 1.0 * 0.8], device=DEVICE)
    assert torch.allclose(hermite[0], exact, rtol=2e-2)


def test_kernel_constants_come_from_python() -> None:
    """The CUDA kernels read the shared constants from the generated #defines, not from hand copies."""
    from pathlib import Path

    from torchcad.compiler.bounds.enclosure import ROUNDING
    from torchcad.octree import layout, reference
    from torchcad.octree.cuda import source

    defines = dict(line.split()[1:3] for line in source.constants_source().splitlines())
    assert int(defines["COORD_BITS"]) == layout.COORD_BITS
    assert int(defines["COORD_MASK"].removesuffix("LL")) == layout.COORD_MASK
    assert int(defines["KEY_NONE"].removesuffix("LL"), 16) == layout.KEY_NONE
    assert float(defines["KEEP_MARGIN"]) == reference.KEEP_MARGIN
    assert float(defines["NORMAL_OFFSET"]) == reference.NORMAL_OFFSET
    assert float(defines["FOLD_COS"]) == reference.FOLD_COS
    assert int(defines["GUARD_ROUNDS"]) == reference.GUARD_ROUNDS
    assert float(defines["BOUND_ROUNDING"]) == ROUNDING
    cuda_dir = Path(source.__file__).parent
    for name in ("kernels.cuh", "field_kernels.cuh"):
        assert not [
            line
            for line in (cuda_dir / name).read_text().splitlines()
            if line.startswith("#define") and line.split()[1] in defines
        ]


def test_jacobi3_matches_eigh() -> None:
    """The batched Jacobi (the CUDA kernel's rotations) gives eigh's eigenvalues and an orthonormal eigenbasis."""
    from torchcad.octree.qef import jacobi3

    n = torch.nn.functional.normalize(
        torch.randn(500, 12, 3, dtype=torch.float64), dim=-1
    )
    a = torch.einsum("vki,vkj->vij", n[:, :5], n[:, :5])
    lam, vec = jacobi3(a)
    assert torch.allclose(
        torch.sort(lam, 1).values, torch.linalg.eigvalsh(a), atol=1e-12
    )
    assert torch.allclose(
        vec @ torch.diag_embed(lam) @ vec.transpose(1, 2), a, atol=1e-12
    )
    assert torch.allclose(
        vec.transpose(1, 2) @ vec, torch.eye(3, dtype=a.dtype).expand_as(a), atol=1e-12
    )


def test_sort_unique_matches_torch_unique() -> None:
    keys = torch.randint(0, 2**40, (5000,))
    keys = torch.cat([keys, keys[:2000]])
    u, inv = reference.unique(keys)
    u_ref, inv_ref = torch.unique(keys, return_inverse=True)
    assert torch.equal(u, u_ref) and torch.equal(inv, inv_ref)
