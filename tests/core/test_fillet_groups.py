"""fillet with more than one radius: groups of edges, each with its own ball."""

import pytest
import torch
from torch import Tensor

from torchcad.compiler import interp, taps
from torchcad.compiler.frontend import incremental
from torchcad.compiler.program import body_outputs, compile_program
from torchcad.core import Shape
from torchcad.program import CADProgram
from torchcad.stdlib import box, fillet

CONFIG = {
    "name": "two_radii",
    "bounds": {
        "x": [-1, 1],
        "y": [-1, 1],
        "z": [-1, 1],
        "resolution": 32,
        "batch_size": 1,
    },
    "params": {"large": 0.2},
    "shapes": {
        "cube": {"type": "box", "size": [1.0, 1.0, 1.0]},
        "rounded": {
            "type": "fillet",
            "shape": "cube",
            "groups": [
                {"edges": [["cube/top", "cube/right"]], "radius": "$large"},
                {"edges": [["cube/bottom", "cube/left"]], "radius": 0.1},
            ],
        },
    },
    "output": "rounded",
}


@pytest.fixture(autouse=True)
def _float64():
    before = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    yield
    torch.set_default_dtype(before)


def _t(value: float) -> Tensor:
    return torch.tensor([[value]])


def _cube() -> Shape:
    cube = box(size=torch.tensor([[1.0, 1.0, 1.0]]))
    cube.name = "cube"
    return cube


def _points(n: int = 20000) -> Tensor:
    return (torch.rand(n, 3) - 0.5) * 1.6


def _groups(*groups: tuple[list[list[str]], float | Tensor]) -> list[dict]:
    return [
        {"edges": edges, "radius": r if isinstance(r, Tensor) else _t(r)}
        for edges, r in groups
    ]


def _single(edge: list[str], radius: float) -> Shape:
    return fillet(_cube(), edges=[edge], radius=_t(radius))


@pytest.mark.parametrize(
    "second",
    [["bottom", "left"], ["top", "back"]],
    ids=["no shared face", "shared face, third edge sharp"],
)
def test_outside_edges_of_two_radii_are_the_single_fillets(second):
    p = _points()
    first = ["top", "right"]
    both = fillet(_cube(), groups=_groups(([first], 0.2), ([second], 0.1)))(p)
    single = torch.maximum(_single(first, 0.2)(p), _single(second, 0.1)(p))
    torch.testing.assert_close(both, single, rtol=0, atol=1e-12)


def test_one_group_equals_edges_and_radius():
    p = _points()
    edges = [["top", "right"], ["top", "back"], ["right", "back"]]
    grouped = fillet(_cube(), groups=_groups((edges, 0.2)))(p)
    assert torch.equal(grouped, fillet(_cube(), edges=edges, radius=_t(0.2))(p))


def test_gradient_in_each_radius_equals_finite_differences():
    p = _points(2000)
    edges = [["top", "right"]], [["bottom", "left"]]

    def total(radii: Tensor) -> Tensor:
        groups = _groups(*zip(edges, radii[:, None, None]))
        return fillet(_cube(), groups=groups)(p).sum()

    radii = torch.tensor([0.2, 0.1], requires_grad=True)
    (gradient,) = torch.autograd.grad(total(radii), radii)
    step = 1e-6
    for index in range(2):
        move = torch.zeros(2)
        move[index] = step
        slope = (total(radii + move) - total(radii - move)) / (2 * step)
        torch.testing.assert_close(gradient[index], slope, rtol=1e-6, atol=1e-8)
    assert (gradient != 0).all()


def test_edge_in_two_groups_is_an_error():
    groups = _groups(([["top", "right"]], 0.2), ([["right", "top"]], 0.1))
    with pytest.raises(ValueError, match="in two groups"):
        fillet(_cube(), groups=groups)(_points(10))


def test_corner_between_two_radii_is_an_error():
    same = [["top", "right"], ["top", "back"]]
    groups = _groups((same, 0.2), ([["right", "back"]], 0.1))
    with pytest.raises(ValueError, match="corner between different radii"):
        fillet(_cube(), groups=groups)(_points(10))


@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"edges": [["top", "right"]]},
        {"edges": [["top", "right"]], "radius": 0.2, "groups": []},
        {"groups": []},
        {"groups": [{"edges": [["top", "right"]]}]},
        {"groups": [[["top", "right"]]]},
    ],
)
def test_bad_arguments(arguments):
    if "radius" in arguments:
        arguments = {**arguments, "radius": _t(arguments["radius"])}
    with pytest.raises(ValueError, match="group"):
        fillet(_cube(), **arguments)


def test_yaml_program_with_groups_equals_python():
    torch.set_default_dtype(torch.float32)
    prog = CADProgram(CONFIG, {"large": _t(0.2)})
    p = _points(2000)
    python = fillet(
        _cube(),
        groups=_groups(([["top", "right"]], 0.2), ([["bottom", "left"]], 0.1)),
    )
    torch.testing.assert_close(prog.get_shape()(p), python(p), rtol=0, atol=1e-6)


def test_compiled_tape_with_groups_equals_eager():
    torch.set_default_dtype(torch.float32)
    prog = CADProgram(CONFIG, {"large": _t(0.2)})
    p = _points(2000)
    incremental.clear()
    compiled = compile_program(prog, "cpu", torch.float32)
    (out,) = interp.run(compiled.lowered.tape, p, compiled.param_buffer()).values()
    (eager,) = body_outputs(prog, p, {}).values()
    torch.testing.assert_close(out, eager, rtol=0, atol=1e-6)


def test_one_face_owns_every_surface_point_with_two_radii():
    """The margins of both groups: exactly one face has a margin < 0, and both round edges own a part."""
    prog = CADProgram(CONFIG, {"large": _t(0.2)})
    shape = prog.get_shape()
    x = _points(4000)[None]
    for _ in range(3):  # to the surface
        x = x.detach().requires_grad_(True)
        value = shape(x)
        (normal,) = torch.autograd.grad(value.sum(), x)
        x = x - value[..., None] * normal / normal.square().sum(-1, keepdim=True)
    x = x.detach()
    x = x[shape(x).abs() < 1e-9][None].requires_grad_(True)
    with taps.record(prog) as recorder:
        shape(x)
    table = taps.NodeTable(recorder.nodes)
    faces = table.leaves()
    margins = torch.stack(
        [taps.margin(table, recorder.values, f, x)[0].detach() for f in faces]
    )
    clear = (margins.abs() > 5e-3).all(dim=0)
    assert clear.sum() > 0.2 * x.shape[1]
    owns = margins[:, clear] < 0
    assert (owns.sum(dim=0) == 1).all()
    names = [taps.face_name(table, f) for f in taps.round_faces(table, "rounded")]
    assert names == ["rounded[bottom,left]", "rounded[right,top]"]
    is_round = [table.nodes[f].face == "fillet" for f in faces]
    assert owns[torch.tensor(is_round)].any(dim=1).all()
