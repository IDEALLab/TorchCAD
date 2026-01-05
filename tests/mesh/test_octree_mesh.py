"""prog.mesh(mesher="octree") and sdf_to_mesh(mesher="octree"): results, batching and vertex gradients."""

import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from meshcheck import hausdorff, is_closed_manifold, volume

from torchcad.compiler import dispatch
from torchcad.core import Backend
from torchcad.mesh import sdf_to_mesh
from torchcad.octree.api import mesh_program
from torchcad.program import CADProgram
from torchcad.stdlib.primitives import sphere

ROOT = Path(__file__).parents[2]
MULTI = ROOT / "examples" / "core" / "yaml" / "multi_body_three.yaml"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


@pytest.fixture(autouse=True)
def _compiled_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(dispatch.BACKEND_ENV, raising=False)


def load() -> CADProgram:
    return CADProgram.load_from_yaml(MULTI, device=DEVICE)


@pytest.mark.parametrize("surface", ["dmc", "dc"])
def test_program_bodies_closed_and_equal_to_eager(surface: str) -> None:
    prog = load()
    compiled = prog.mesh(mesher="octree", surface=surface, resolution=64)
    eager = prog.mesh(mesher="octree", surface=surface, resolution=64, backend="eager")
    h = 6.0 / 64
    for name, mesh in compiled.items():
        assert mesh.backend == "octree" and mesh.batch_size == 1
        assert is_closed_manifold(mesh.vertices[0], mesh.faces[0]), name
        assert mesh.faces[0].shape == eager[name].faces[0].shape, name
        assert hausdorff(mesh.vertices[0], eager[name].vertices[0]) < 1e-3 * h, name


def test_designs_match_single_design_calls() -> None:
    radii = torch.tensor([[0.8], [0.6], [0.7], [0.5]], device=DEVICE)
    batched = (
        load()
        .with_params(sphere_radius=radii)
        .mesh(mesher="octree", surface="dc", resolution=64)
    )
    for b in range(4):
        alone = (
            load()
            .with_params(sphere_radius=radii[b : b + 1])
            .mesh(mesher="octree", surface="dc", resolution=64)
        )
        for name in batched:
            design = b if batched[name].batch_size > 1 else 0
            assert torch.equal(batched[name].faces[design], alone[name].faces[0]), (
                name,
                b,
            )
            assert torch.allclose(
                batched[name].vertices[design], alone[name].vertices[0], atol=1e-6
            ), (name, b)


@pytest.mark.parametrize("field_backend", ["compiled", "eager"])
@pytest.mark.parametrize("surface", ["dmc", "dc"])
def test_volume_gradients(field_backend: str, surface: str) -> None:
    """d volume / d (sphere radius, box size) for two designs vs central finite differences of the same mesher,
    and vs 4 pi r^2 and 3 s^2 for dc.

    The vertex gradient is the motion of the true surface (Hermite planes), not the derivative of the
    discrete mesh. They differ by O(h / size): dmc chamfers the box edges (h / size = 5 % here), so the
    finite-difference tolerance is 5 %.
    """

    def total(
        radius: torch.Tensor, size: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prog = load().with_params(sphere_radius=radius, box_size=size)
        meshes = prog.mesh(
            mesher="octree", surface=surface, resolution=128, backend=field_backend
        )
        return tuple(
            sum(volume(v, f) for v, f in zip(meshes[name].vertices, meshes[name].faces))
            for name in ("sphere_body", "box_body")
        )

    radius = torch.tensor([[0.8], [0.6]], device=DEVICE, requires_grad=True)
    size = torch.tensor([[1.2], [0.9]], device=DEVICE, requires_grad=True)
    sphere_volume, box_volume = total(radius, size)
    (d_radius,) = torch.autograd.grad(sphere_volume, radius, retain_graph=True)
    (d_size,) = torch.autograd.grad(box_volume, size)
    step = 2e-3
    with torch.no_grad():
        for design in range(2):
            bump = torch.zeros(2, 1, device=DEVICE)
            bump[design] = step
            up, down = (
                total(radius + bump, size + bump),
                total(radius - bump, size - bump),
            )
            # each design's volume moves only with its own param, so the batch sum gives the design's derivative
            assert d_radius[design, 0].item() == pytest.approx(
                ((up[0] - down[0]) / (2 * step)).item(), rel=5e-2
            )
            assert d_size[design, 0].item() == pytest.approx(
                ((up[1] - down[1]) / (2 * step)).item(), rel=5e-2
            )
    if surface == "dc":
        assert torch.allclose(
            d_radius[:, 0], 4 * math.pi * radius.detach()[:, 0] ** 2, rtol=2e-2
        )
        assert torch.allclose(d_size[:, 0], 3 * size.detach()[:, 0] ** 2, rtol=2e-2)


def test_compiled_and_eager_gradients_agree() -> None:
    """Hermite-plane velocity through the param VJP kernel (compiled) equals it through eager autograd."""
    grads = {}
    for backend in ("compiled", "eager"):
        size = torch.tensor([[1.2]], device=DEVICE, requires_grad=True)
        mesh = (
            load()
            .with_params(box_size=size)
            .mesh(mesher="octree", surface="dc", resolution=64, backend=backend)[
                "box_body"
            ]
        )
        weight = torch.linspace(0, 1, mesh.vertices[0].shape[0], device=DEVICE)[:, None]
        (grads[backend],) = torch.autograd.grad((mesh.vertices[0] * weight).sum(), size)
    assert torch.allclose(grads["compiled"], grads["eager"], rtol=1e-3)


@pytest.mark.parametrize("backend", ["compiled", "eager"])
def test_float64_params_mesh_as_float32(backend: str) -> None:
    """A program with float64 params meshes (the mesher works in float32) and matches the float32 program."""
    prog = load()
    names = prog.body_names
    params64 = {
        name: torch.tensor([[float(value)]], dtype=torch.float64, device=DEVICE)
        for name, value in prog.config["params"].items()
    }
    params32 = {name: value.float() for name, value in params64.items()}
    meshes = {}
    for dtype, params in ((torch.float64, params64), (torch.float32, params32)):
        meshes[dtype] = mesh_program(
            prog.with_params(**params), names, 64, None, backend=backend
        )
    h = 6.0 / 64
    for name in names:
        mesh64, mesh32 = meshes[torch.float64][name], meshes[torch.float32][name]
        assert mesh64.faces[0].shape[0] > 0, name
        assert mesh64.faces[0].shape == mesh32.faces[0].shape, name
        assert hausdorff(mesh64.vertices[0], mesh32.vertices[0]) < 1e-3 * h, name


def test_sdf_to_mesh_with_a_callable() -> None:
    shape = sphere(
        radius=torch.tensor([[0.6], [0.4]], device=DEVICE),
        center=torch.zeros(2, 3, device=DEVICE),
    )
    mesh = sdf_to_mesh(
        shape,
        (-1, -1, -1),
        (1, 1, 1),
        48,
        "octree",
        batch_size=2,
        device=torch.device(DEVICE),
        surface="dc",
    )
    assert mesh.resolution == 64 and len(mesh.vertices) == 2
    for v, f in zip(mesh.vertices, mesh.faces):
        assert is_closed_manifold(v, f)


@pytest.mark.parametrize("surface", ["dmc", "dc"])
def test_steep_field_raises_its_lipschitz_constant(surface: str) -> None:
    """|grad f| = 6 > L = 1.1: the first run prunes surface cells; L is raised per slot and the mesh is closed."""
    ball = sphere(
        radius=torch.tensor([[0.6]], device=DEVICE),
        center=torch.zeros(1, 3, device=DEVICE),
    )

    def wavy(p):
        return 6.0 * ball(p) + 0.3 * torch.sin(9 * p[..., 0])

    mesh = sdf_to_mesh(
        wavy,
        (-1, -1, -1),
        (1, 1, 1),
        64,
        "octree",
        device=torch.device(DEVICE),
        surface=surface,
    )
    assert is_closed_manifold(mesh.vertices[0], mesh.faces[0])


@pytest.mark.parametrize("lipschitz", [0.0, -1.0])
def test_eager_field_needs_positive_lipschitz(lipschitz: float) -> None:
    """L <= 0 means "prune with the compiled enclosure", which an eager field does not have: a clear error."""
    from torchcad.octree import Grid
    from torchcad.octree.api import mesh_slots
    from torchcad.octree.fields import EagerSlotField

    ball = sphere(
        radius=torch.tensor([[0.6]], device=DEVICE),
        center=torch.zeros(1, 3, device=DEVICE),
    )
    field = EagerSlotField([ball], [1], torch.device(DEVICE))
    with pytest.raises(ValueError, match="Lipschitz constant > 0"):
        mesh_slots(field, Grid((-1, -1, -1), (1, 1, 1), 16, 1), lipschitz=lipschitz)


@pytest.mark.cuda  # the learned L is kept for compiled fields (CUDA)
def test_learned_lipschitz_is_reused(monkeypatch: pytest.MonkeyPatch) -> None:
    """bwb_cst (|grad f| up to 3.4, no sound bound): the first call raises L, the second call runs once."""
    from torchcad.octree import api

    prog = CADProgram.load_from_yaml(
        ROOT / "examples" / "aero" / "yaml" / "bwb_cst.yaml", device=DEVICE
    )
    calls = []
    original = api._extract

    def counting(*args, **kwargs):
        calls.append(args[3])
        return original(*args, **kwargs)

    monkeypatch.setattr(api, "_extract", counting)
    with torch.no_grad():
        first = prog.mesh(resolution=64)
        n_first = len(calls)
        second = prog.mesh(resolution=64)
    assert n_first >= 2 and len(calls) == n_first + 1
    assert calls[-1] == calls[n_first - 1]
    for name in first:
        assert torch.equal(first[name].faces[0], second[name].faces[0])


@pytest.mark.slow
def test_region_table_self_corrects(monkeypatch: pytest.MonkeyPatch) -> None:
    """bwb_cst with region L: the second call prunes per region and gives the first call's mesh; a far too
    small learned table is detected (holes or steep crossings) and the mesh is still the same."""
    from torchcad.octree import api

    monkeypatch.setattr(api, "REGION_RES", 16)
    api._learned.clear()
    prog = CADProgram.load_from_yaml(
        ROOT / "examples" / "aero" / "yaml" / "bwb_cst.yaml", device=DEVICE
    )
    with torch.no_grad():
        first = prog.mesh(resolution=128)
        (key,) = api._learned
        table = api._learned[key].table
        assert table is not None
        second = prog.mesh(resolution=128)
        api._learned[key] = replace(
            api._learned[key], table=torch.full_like(table, 0.5)
        )
        third = prog.mesh(resolution=128)
    for name in first:
        assert torch.equal(first[name].faces[0], second[name].faces[0])
        assert torch.equal(first[name].faces[0], third[name].faces[0])


@pytest.mark.parametrize(
    ("mesher", "option"),
    [
        ("sparse-dmc", {"surface": "dc"}),
        ("skimage", {"surface": "dmc"}),
        ("octree", {"timer": object()}),
    ],
)
def test_options_the_mesher_does_not_use_raise(mesher: Backend, option: dict) -> None:
    """surface is an octree option, timer a sparse-dmc option: no silent ignore."""
    shape = sphere(
        radius=torch.tensor([[0.6]], device=DEVICE),
        center=torch.zeros(1, 3, device=DEVICE),
    )
    with pytest.raises(ValueError, match="does not use it"):
        sdf_to_mesh(
            shape,
            (-1, -1, -1),
            (1, 1, 1),
            16,
            mesher,
            device=torch.device(DEVICE),
            **option,
        )
    with pytest.raises(ValueError, match="does not use it"):
        load().mesh(mesher=mesher, resolution=16, **option)


def test_old_argument_names_warn_and_map() -> None:
    """backend=<mesher> is the old mesher=, field_backend= the old backend=: both still work and warn."""
    prog = load()
    with pytest.warns(DeprecationWarning, match="mesher="):
        old = prog.mesh(backend="sparse-dmc", resolution=16)
    new = prog.mesh(mesher="sparse-dmc", resolution=16)
    assert all(old[name].backend == "sparse-dmc" for name in old)
    assert all(torch.equal(old[name].faces[0], new[name].faces[0]) for name in new)
    with pytest.warns(DeprecationWarning, match="backend="):
        old = prog.mesh(resolution=16, field_backend="eager")
    new = prog.mesh(resolution=16, backend="eager")
    assert all(torch.equal(old[name].faces[0], new[name].faces[0]) for name in new)
    with pytest.raises(ValueError, match="once"):
        prog.mesh(mesher="octree", backend="sparse-dmc")
    with pytest.raises(ValueError, match="once"):
        prog.mesh(backend="eager", field_backend="eager")
    shape = sphere(
        radius=torch.tensor([[0.6]], device=DEVICE),
        center=torch.zeros(1, 3, device=DEVICE),
    )
    with pytest.warns(DeprecationWarning, match="mesher="):
        mesh = shape.get_mesh((-1, -1, -1), (1, 1, 1), 16, backend="sparse-dmc")
    assert mesh.backend == "sparse-dmc"


@pytest.mark.cuda
def test_without_nvjitlink_one_module(monkeypatch: pytest.MonkeyPatch) -> None:
    """No nvJitLink (link_problem gives a reason): the mesher and the fused field compile as one module, same mesh."""
    from torchcad.compiler.backends.cuda import link
    from torchcad.compiler.backends.cuda import runtime as runtime_cuda

    linked = load().mesh(mesher="octree", surface="dc", resolution=64)
    monkeypatch.setattr(link, "link_problem", lambda: "nvJitLink not found (test)")
    prog = load()
    whole = prog.mesh(mesher="octree", surface="dc", resolution=64)
    assert all(entry.fused for entry in prog._compiled.values())  # no templates
    modules = [key[1] for key in runtime_cuda._cache if key[0] == "module"]
    assert any(
        key[0] == "octree_whole" for key in modules
    )  # mesher and field: one module
    h = 6.0 / 64
    for name, mesh in whole.items():
        assert is_closed_manifold(mesh.vertices[0], mesh.faces[0]), name
        assert mesh.faces[0].shape == linked[name].faces[0].shape, name
        assert hausdorff(mesh.vertices[0], linked[name].vertices[0]) < 1e-3 * h, name
