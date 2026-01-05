"""No Python reads of tensor values on the SDF path: revolve span, bezier warning, smooth k.

Each place used to read a tensor value in Python (if-on-tensor, float(t)), which
make_fx cannot trace. See notes/plan.md "Traceable value reads (Nov 2026)".
"""

import warnings

import pytest
import torch
from torch import Tensor
from torch.fx.experimental.proxy_tensor import make_fx

from torchcad.program import CADProgram
from torchcad.stdlib.curves import CubicBezier2D
from torchcad.stdlib.operations.blend_union import blend_union
from torchcad.stdlib.operations.revolve import revolve
from torchcad.stdlib.operations.smooth_difference import smooth_difference
from torchcad.stdlib.operations.smooth_intersection import smooth_intersection
from torchcad.stdlib.primitives import box, rectangle, sphere
from torchcad.utils.checks import warn_unless


def blend_union_exp(*shapes, k):
    """blend_union kind exp, called as the other smooth ops (k only)."""
    return blend_union(*shapes, kind="exp", k=k)


blend_union_exp.__name__ = "blend_union"  # its error messages name blend_union
SMOOTH_OPS = [blend_union_exp, smooth_intersection, smooth_difference]


def _points(n: int = 256, batch: int = 1) -> Tensor:
    generator = torch.Generator().manual_seed(0)
    return torch.rand(batch, n, 3, generator=generator) * 4 - 2


def _old_revolve_field(start_deg: float, end_deg: float, points: Tensor) -> Tensor:
    """Revolve end-cap field as before the change: span branch decided inside the field."""
    profile = rectangle(
        size=torch.tensor([[1.0, 0.6]]), center=torch.tensor([[1.0, 0.0]]), plane="xy"
    )
    start_rad = torch.tensor([[start_deg]]).squeeze() * (torch.pi / 180.0)
    end_rad = torch.tensor([[end_deg]]).squeeze() * (torch.pi / 180.0)
    p_r1, p_r2, p_h = points[..., 0], points[..., 2], points[..., 1]
    r = torch.sqrt(p_r1**2 + p_r2**2)
    zeros = torch.zeros_like(r)
    d_2d = torch.minimum(
        profile(torch.stack((r, p_h, zeros), dim=-1)),
        profile(torch.stack((-r, p_h, zeros), dim=-1)),
    )
    d_start = p_r1 * -torch.sin(start_rad) + p_r2 * torch.cos(start_rad)
    d_end = p_r1 * torch.sin(end_rad) + p_r2 * -torch.cos(end_rad)
    span_deg = (end_rad - start_rad) * (180.0 / torch.pi)
    if span_deg <= 180.0:
        d_angular = torch.maximum(-d_start, -d_end)
    else:
        d_angular = torch.minimum(-d_start, -d_end)
    return torch.maximum(d_2d, d_angular)


def _revolve(start_deg: float, end_deg: float):
    profile = rectangle(
        size=torch.tensor([[1.0, 0.6]]), center=torch.tensor([[1.0, 0.0]]), plane="xy"
    )
    return revolve(
        profile,
        axis="y",
        start_angle=torch.tensor([[start_deg]]),
        end_angle=torch.tensor([[end_deg]]),
    )


@pytest.mark.parametrize(
    "angles", [(0.0, 90.0), (0.0, 180.0), (30.0, 210.0), (0.0, 270.0), (90.0, -45.0)]
)
def test_revolve_bit_identical_and_traces(angles: tuple[float, float]) -> None:
    shape = _revolve(*angles)
    points = _points()
    assert torch.equal(shape(points), _old_revolve_field(*angles, points))
    graph = make_fx(lambda p: shape(p))(points)
    other = _points(batch=1) * 0.5
    assert torch.equal(graph(other), shape(other))


def _bezier(control_points: Tensor) -> CubicBezier2D:
    return CubicBezier2D(control_points)


def test_bezier_warning_points_at_caller() -> None:
    cp = torch.ones(1, 4, 2)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _bezier(cp)
    assert len(caught) == 1
    assert caught[0].category is UserWarning
    assert str(caught[0].message) == "near-zero control polygon length detected"
    assert caught[0].filename == __file__


def test_bezier_nan_does_not_warn() -> None:
    """Original condition (polygon_length < 1e-8) is kept: NaN length does not warn."""
    cp = torch.full((1, 4, 2), float("nan"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _bezier(cp)
    assert len(caught) == 0


def test_bezier_traces_with_control_points_as_input() -> None:
    """make_fx records torchcad::warn; the graph warns for degenerate new inputs."""

    def length(cp: Tensor) -> Tensor:
        return _bezier(cp).cp.sum()

    normal = torch.tensor([[[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]]])
    graph = make_fx(length)(normal)
    assert any(
        node.target == torch.ops.torchcad.warn.default for node in graph.graph.nodes
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        graph(normal)
        assert len(caught) == 0
        graph(torch.ones(1, 4, 2))
        assert len(caught) == 1


def test_warn_unless_passes_silently() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warn_unless(torch.tensor([True, True]), "never shown")


def _spheres(batch: int = 1) -> tuple:
    radius = torch.ones(batch, 1)
    first = sphere(radius=radius, center=torch.zeros(batch, 3))
    second = box(
        size=torch.full((batch, 3), 1.5),
        center=torch.tensor([[0.8, 0.0, 0.0]]).expand(batch, 3),
    )
    return first, second


@pytest.mark.parametrize("op", SMOOTH_OPS)
def test_smooth_tensor_k_bit_identical_to_float(op) -> None:
    first, second = _spheres()
    points = _points()
    with_float = op(first, second, k=7.3)(points)
    with_tensor = op(first, second, k=torch.tensor([[7.3]]))(points)
    assert torch.equal(with_float, with_tensor)


@pytest.mark.parametrize("op", SMOOTH_OPS)
def test_smooth_batched_k_per_design(op) -> None:
    first, second = _spheres(batch=2)
    points = _points(batch=2)
    batched = op(first, second, k=torch.tensor([[4.0], [20.0]]))(points)
    one_first, one_second = _spheres()
    for design, k in enumerate((4.0, 20.0)):
        assert torch.equal(
            batched[design],
            op(one_first, one_second, k=k)(points[design : design + 1])[0],
        )


@pytest.mark.parametrize("op", SMOOTH_OPS)
def test_smooth_tensor_k_errors(op) -> None:
    first, second = _spheres()
    with pytest.raises(
        ValueError, match=rf"{op.__name__} requires k > 0, got \[\[0.0\]\]"
    ):
        op(first, second, k=torch.tensor([[0.0]]))
    with pytest.raises(ValueError, match="batch size 2"):
        op(first, second, k=torch.tensor([[1.0], [2.0]]))
    with pytest.raises(ValueError, match=r"\[B, 1\]"):
        op(first, second, k=torch.tensor([1.0]))
    with pytest.raises(ValueError, match=rf"{op.__name__} requires k > 0, got -1"):
        op(first, second, k=-1.0)
    with pytest.raises(TypeError, match="k must be a number or a"):
        op(first, second, k="5")


@pytest.mark.parametrize("op", SMOOTH_OPS)
def test_smooth_k_traces_as_input_and_has_gradient(op) -> None:
    first, second = _spheres()
    points = _points()

    def field(p: Tensor, k: Tensor) -> Tensor:
        return op(first, second, k=k)(p)

    graph = make_fx(field)(points, torch.tensor([[5.0]]))
    new_k = torch.tensor([[12.0]])
    assert torch.equal(graph(points, new_k), op(first, second, k=12.0)(points))
    with pytest.raises(ValueError, match="requires k > 0"):
        graph(points, torch.tensor([[-1.0]]))

    k = torch.tensor([[5.0]], requires_grad=True)
    field(points, k).sum().backward()
    assert k.grad is not None and k.grad.abs().item() > 0


def test_yaml_blend_union_batched_k() -> None:
    """A batched k param now loads (before: float() of a [2, 1] tensor failed)."""
    prog = CADProgram.load_from_yaml("examples/core/yaml/blend_union.yaml")
    points = _points(batch=1)
    batched = prog.with_params(k=torch.tensor([[10.0], [50.0]])).get_shape()(
        points.expand(2, -1, -1)
    )
    for design, k in enumerate((10.0, 50.0)):
        assert torch.equal(
            batched[design], prog.with_params(k=k).get_shape()(points)[0]
        )
