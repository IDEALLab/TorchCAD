"""Indexed field: each point evaluated for its own (body, design) slot, vs the per-body compiled field and eager."""

from pathlib import Path

import pytest
import torch
from fixture_files import FIXTURES

from torchcad.compiler import dispatch
from torchcad.compiler.indexed import padded_by_design
from torchcad.program import CADProgram

EXAMPLES = Path(__file__).parents[2] / "tests" / "programs" / "core" / "yaml"
DEVICES = [pytest.param("cuda", marks=pytest.mark.cuda)]


@pytest.fixture(autouse=True)
def _compiled_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(dispatch.BACKEND_ENV, raising=False)


def batched(
    device: str, requires_grad: bool = False
) -> tuple[CADProgram, torch.Tensor]:
    """multi_body_three with two designs (sphere radius and box size differ)."""
    prog = CADProgram.load_from_yaml(EXAMPLES / "multi_body_three.yaml", device=device)
    radius = torch.tensor([[0.8], [0.6]], device=device, requires_grad=requires_grad)
    return prog.with_params(
        sphere_radius=radius, box_size=torch.tensor([[1.2], [0.9]], device=device)
    ), radius


def slot_points(
    prog: CADProgram, field, n: int = 4000
) -> tuple[torch.Tensor, torch.Tensor]:
    """Random points in the box, each with a random slot."""
    gen = torch.Generator().manual_seed(0)
    lo, hi = torch.tensor(prog.xyz_min), torch.tensor(prog.xyz_max)
    points = (lo + (hi - lo) * torch.rand(n, 3, generator=gen)).to(prog._device)
    slot = torch.randint(0, field.slot_body.shape[0], (n,), generator=gen).to(
        prog._device
    )
    return points, slot


@pytest.mark.parametrize("device", DEVICES)
def test_value_and_gradient_match_the_body_fields(device: str) -> None:
    prog, _ = batched(device)
    names: list[str | None] = list(prog.body_names)
    field = dispatch.indexed_field(prog, names)
    assert field is not None
    points, slot = slot_points(prog, field)
    value, grad = field.value_grad(points, slot)
    assert torch.equal(field.value(points, slot), value)
    for s in range(field.slot_body.shape[0]):
        body, design = int(field.slot_body[s]), int(field.slot_design[s])
        idx = torch.nonzero(slot == s).squeeze(1)
        x = points[idx].clone().requires_grad_(True)
        ref = dispatch.evaluate_body(prog, names[body], x)[design]
        (ref_grad,) = torch.autograd.grad(ref.sum(), x)
        assert torch.allclose(value[idx], ref.detach(), atol=1e-6), f"slot {s}"
        assert torch.allclose(grad[idx], ref_grad, atol=1e-5), f"slot {s}"


@pytest.mark.parametrize("device", DEVICES)
def test_param_gradient_matches_eager(device: str) -> None:
    prog, radius = batched(device, requires_grad=True)
    names: list[str | None] = list(prog.body_names)
    field = dispatch.indexed_field(prog, names)
    assert field is not None
    points, slot = slot_points(prog, field)
    weight = torch.linspace(-1, 1, points.shape[0], device=device)
    (grad,) = torch.autograd.grad((field.evaluate(points, slot) * weight).sum(), radius)
    eager = torch.zeros((), device=device)
    for s in range(field.slot_body.shape[0]):
        body, design = int(field.slot_body[s]), int(field.slot_design[s])
        idx = torch.nonzero(slot == s).squeeze(1)
        eager = (
            eager
            + (prog.get_shape(names[body])(points[idx])[design] * weight[idx]).sum()
        )
    (ref,) = torch.autograd.grad(eager, radius)
    assert torch.allclose(grad, ref, rtol=1e-4, atol=1e-5)


def test_padding_puts_each_design_on_whole_warps() -> None:
    design = torch.tensor([1, 0, 1, 1, 0, 2])
    source, warp_offsets = padded_by_design(design, 4)
    assert warp_offsets.tolist() == [0, 1, 2, 3, 3]
    assert (
        source[:2].tolist() == [1, 4]
        and source[32:35].tolist() == [0, 2, 3]
        and source[64] == 5
    )
    assert int((source >= 0).sum()) == 6


@pytest.mark.cuda
@pytest.mark.parametrize(
    "path",
    [
        FIXTURES / "lidar_module.yaml",
        FIXTURES / "stingray_uav.yaml",
        Path(__file__).parents[2]
        / "tests"
        / "programs"
        / "aero"
        / "yaml"
        / "bwb_cst.yaml",
    ],
    ids=["lidar", "stingray", "bwb_cst"],
)
def test_all_bodies_of_large_programs_match(path: Path) -> None:
    """Every body through one indexed field (many bodies, loops with hoisted item tables, iterates)."""
    prog = CADProgram.load_from_yaml(path, device="cuda")
    names: list[str | None] = list(prog.body_names)
    field = dispatch.indexed_field(prog, names)
    assert field is not None
    points, slot = slot_points(prog, field, 20000)
    value, grad = field.value_grad(points, slot)
    assert torch.equal(field.value(points, slot), value)
    for s in range(len(names)):
        idx = torch.nonzero(slot == s).squeeze(1)
        x = points[idx].clone().requires_grad_(True)
        ref = dispatch.evaluate_body(prog, names[s], x)[0]
        (ref_grad,) = torch.autograd.grad(ref.sum(), x)
        scale = float(ref.detach().abs().max().clamp(min=1))
        assert torch.allclose(value[idx], ref.detach(), atol=1e-6 * scale), names[s]
        assert torch.allclose(grad[idx], ref_grad, atol=1e-4), names[s]


@pytest.mark.cuda
@pytest.mark.parametrize(
    "path",
    [FIXTURES / "lidar_module.yaml", FIXTURES / "stingray_uav.yaml"],
    ids=["lidar", "stingray"],
)
def test_shared_split_gives_the_same_bits(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """value, value_grad and bound blocks in one prologue (SHARED_SPLIT): fewer per-point instructions, same bits."""
    from torchcad.compiler import indexed

    prog = CADProgram.load_from_yaml(path, device="cuda")
    names: list[str | None] = list(prog.body_names)
    field = dispatch.indexed_field(prog, names)
    assert field is not None
    points, slot = slot_points(prog, field, 20000)
    radius = torch.rand(
        points.shape[0], device="cuda", generator=torch.Generator("cuda").manual_seed(1)
    )
    outs, sizes = [], []
    for shared in (False, True):
        monkeypatch.setattr(indexed, "SHARED_SPLIT", shared)
        program = indexed.IndexedProgram(field.program.tapes)
        f = indexed.IndexedField(
            program, field.params, field.slot_body, field.slot_design
        )
        outs.append(
            [
                f.value(points, slot),
                *f.value_grad(points, slot),
                *f.bound(points, slot, radius),
            ]
        )
        sizes.append(
            sum(len(t.instrs) for parts in program.value_grad_parts for t, _ in parts)
            + sum(len(t.instrs) for t, _ in program.bound_tapes)
        )
    assert all(
        torch.equal(a.view(torch.int32), b.view(torch.int32)) for a, b in zip(*outs)
    )  # bits (NaN too)
    assert sizes[1] < sizes[0]
