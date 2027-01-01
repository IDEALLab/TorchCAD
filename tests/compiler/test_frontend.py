"""Frontend: traced tapes vs eager TorchCAD, bit for bit.

Fixture trees are tested in fp32 only: their YAML params load as fp32 tensors,
so an fp64 eager run mixes precisions and the tape (all fp64) cannot match it.
"""

from collections.abc import Callable
from functools import partial, reduce

import pytest
import torch
from fixture_files import FIXTURES
from slice_tree import diff_report, eager_field, make_inputs
from torch import Tensor

from torchcad.compiler import interp
from torchcad.compiler.ad import forward, point_seeds, reverse
from torchcad.compiler.backends.cuda import runtime as runtime_cuda
from torchcad.compiler.frontend import lower as frontend
from torchcad.program import CADProgram

needs_cuda = pytest.mark.cuda
N_POINTS = 20_000


def bounded_points(prog: CADProgram, device: str, dtype: torch.dtype) -> Tensor:
    """Random points in the program's bounds box."""
    bounds = prog.config["bounds"]
    lo = torch.tensor([bounds[a][0] for a in "xyz"], dtype=torch.float64)
    hi = torch.tensor([bounds[a][1] for a in "xyz"], dtype=torch.float64)
    g = torch.Generator().manual_seed(0)
    return (
        lo + (hi - lo) * torch.rand(N_POINTS, 3, generator=g, dtype=torch.float64)
    ).to(device, dtype)


def check_outputs(
    label: str, ref: dict[str, Tensor], tape, points: Tensor, cuda_run=runtime_cuda.run
) -> None:
    """Interpreter and kernel vs eager, per output, bit for bit. cuda_run runs the kernel (default: with CSE)."""
    params = torch.zeros(1, 0, device=points.device, dtype=points.dtype)
    runs = {"interp": interp.run} | ({"cuda": cuda_run} if points.is_cuda else {})
    bad = []
    for run_name, run in runs.items():
        out = run(tape, points, params)
        for name, value in ref.items():
            if not torch.equal(value, out[name]):
                bad.append(diff_report(f"{label} {run_name} {name}", value, out[name]))
    assert not bad, "\n".join(bad)


@needs_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_slice_tree(dtype: torch.dtype) -> None:
    params, points = make_inputs("cuda", dtype)
    params = params[:1]
    tape = frontend.lower({"field": lambda p: eager_field(params, p)}, "cuda", dtype)
    print(f"\nslice tree [{dtype}]: {len(tape.instrs)} instructions")
    check_outputs(
        f"slice [{dtype}]", {"field": eager_field(params, points)}, tape, points
    )


@needs_cuda
@pytest.mark.parametrize(
    "fixture",
    ["lidar_module.yaml", "coldplate3d.yaml", "roofpod-assembly/assembly_full.yaml"],
)
def test_fixture_fp32(fixture: str) -> None:
    prog = CADProgram.load_from_yaml(FIXTURES / fixture, device="cuda")
    names = prog.body_names if prog.is_multi_body else [None]
    shapes: dict[str, Callable[[Tensor], Tensor]] = {
        str(n): prog.get_shape(n) for n in names
    }
    tape = frontend.lower(shapes, "cuda", torch.float32)
    print(f"\n{fixture}: {len(shapes)} bodies, {len(tape.instrs)} instructions")
    points = bounded_points(prog, "cuda", torch.float32)
    check_outputs(
        fixture, {name: s(points) for name, s in shapes.items()}, tape, points
    )


@needs_cuda
@pytest.mark.parametrize("cse", [True, False])
@pytest.mark.parametrize("fixture", ["lidar_module.yaml"])
def test_fixture_grad_fp32(fixture: str, cse: bool) -> None:
    """Union of all bodies: d field / d point from the reverse tape vs eager autograd, kernel with and without CSE."""
    prog = CADProgram.load_from_yaml(FIXTURES / fixture, device="cuda")
    names = prog.body_names if prog.is_multi_body else [None]
    shapes = [prog.get_shape(n) for n in names]

    def field(p: Tensor) -> Tensor:
        return reduce(torch.minimum, [s(p) for s in shapes])

    tape = reverse(frontend.lower({"field": field}, "cuda", torch.float32), "field")
    print(f"\n{fixture} grad: {len(tape.instrs)} instructions")
    points = bounded_points(prog, "cuda", torch.float32).requires_grad_(True)
    value = field(points)
    value.sum().backward()
    assert points.grad is not None
    ref = {"field": value.detach()} | {
        f"grad_point{a}": points.grad[:, a].unsqueeze(0) for a in range(3)
    }
    run = partial(runtime_cuda.run, cse=cse)
    check_outputs(f"{fixture} grad cse={cse}", ref, tape, points.detach(), run)


def picked_knots(points: Tensor, values: dict[str, Tensor]) -> dict[str, Tensor]:
    """Distance to the nearest of 4 knots picked by a param-dependent gather (as in cable_path).

    Args:
        points: [N, 3].
        values: "knots" [B, 9] (3 knots), "t" [B, 4] (span per pick: floor, then clamp to [0, 2]).

    Returns:
        "y": [B, N].
    """
    knots = values["knots"].view(-1, 3, 3)
    span = torch.floor(values["t"]).long().clamp(0, 2)  # [B, 4]
    picked = torch.gather(knots, 1, span.unsqueeze(-1).expand(-1, -1, 3))  # [B, 4, 3]
    dist = (points.unsqueeze(0).unsqueeze(2) - picked.unsqueeze(1)).norm(
        dim=-1
    )  # [B, N, 4]
    return {"y": dist.min(dim=2).values}


@needs_cuda
def test_gather_with_param_index() -> None:
    """gather with an index computed from params (select chain): values bit-identical, grads close.

    Grads: the tape adds the contributions to one knot in tape order; torch's gather
    backward uses scatter_add with atomics (no fixed order). So parity only.
    """
    g = torch.Generator().manual_seed(0)
    n_designs = 8
    values = {
        "knots": torch.randn(n_designs, 9, generator=g).cuda(),
        "t": (
            torch.rand(n_designs, 4, generator=g) * 4.5 - 1
        ).cuda(),  # spans -1..3: some get clamped
    }
    lowered = frontend.lower_fn(
        picked_knots, {k: v[:1] for k, v in values.items()}, "cuda", torch.float32
    )
    assert any(ins.op == "select" for ins in lowered.tape.instrs)
    points = torch.randn(1000, 3, generator=g).cuda()
    params = torch.cat([values[name] for name in lowered.param_slots], dim=1)
    out = runtime_cuda.run(lowered.tape, points, params)["y"]
    ref = picked_knots(points, values)["y"]
    assert torch.equal(ref, out), diff_report("gather y", ref, out)

    knots = values["knots"].clone().requires_grad_(True)
    picked_knots(points, {"knots": knots, "t": values["t"]})["y"].sum().backward()
    grads = runtime_cuda.run(reverse(lowered.tape, "y"), points, params)
    tape_grad = torch.stack(
        [
            grads[f"grad_param{slot}"].sum(dim=1)
            for slot in lowered.param_slots["knots"]
        ],
        dim=1,
    )
    assert knots.grad is not None
    assert torch.allclose(knots.grad, tape_grad, rtol=1e-5, atol=1e-5)
    assert all(
        not grads[f"grad_param{slot}"].any() for slot in lowered.param_slots["t"]
    )  # floor: zero grad


def elementwise_field(p: Tensor) -> Tensor:
    """Uses the simple elementwise / view rules: unbind, where, compares, &, |, *_like, detach, libm ops, view, div by scalar."""
    x, y, z = p.unbind(-1)
    base = torch.where(x > 0, x, torch.ones_like(x))
    exponent = y.abs() + 0.5
    power = torch.where(
        x > 0, torch.pow(base, exponent), torch.pow(x.clamp_min(0), exponent).detach()
    )
    mask = ((x < y) & (z >= 0)) | (y <= z.clamp_max(0.5)) | (x == z)
    smooth = torch.exp(-y * y) + torch.log(z.abs() + 1)
    fill = torch.full_like(z, 0.25) + torch.zeros_like(z)
    value = (
        torch.atan2(y, x) / 7.1
        + torch.reciprocal(z.abs() + 1)
        + power
        + torch.where(mask & (x != y), smooth, fill)
    )
    return value.view(1, -1)


@needs_cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_elementwise_rules(dtype: torch.dtype) -> None:
    """Value and d value / d point vs eager autograd, bit for bit (detach must stop the gradient).

    Known deviation, fp64 kernel only: torch's nvcc build contracts
    mul + add into FMA inside libdevice pow, the tape kernel compiles with --fmad=false.
    About 6 in a million fp64 pow values differ by 1 ulp, so the fp64 kernel gets a tolerance.
    """
    tape = reverse(frontend.lower({"field": elementwise_field}, "cuda", dtype), "field")
    g = torch.Generator().manual_seed(0)
    points = (
        (torch.randn(N_POINTS, 3, generator=g, dtype=torch.float64) * 2)
        .to("cuda", dtype)
        .requires_grad_(True)
    )
    value = elementwise_field(points)
    value.sum().backward()
    assert points.grad is not None
    ref = {"field": value.detach()} | {
        f"grad_point{a}": points.grad[:, a].unsqueeze(0) for a in range(3)
    }
    if dtype == torch.float32:
        check_outputs(f"elementwise [{dtype}]", ref, tape, points.detach())
        return
    params = torch.zeros(1, 0, device="cuda", dtype=dtype)
    from_interp = interp.run(tape, points.detach(), params)
    from_cuda = runtime_cuda.run(tape, points.detach(), params)
    for name, v in ref.items():
        assert torch.equal(v, from_interp[name]), diff_report(
            f"elementwise fp64 interp {name}", v, from_interp[name]
        )
        close = (
            torch.allclose(v, from_cuda[name], rtol=1e-13, atol=0)
            and (v != from_cuda[name]).double().mean() < 1e-3
        )
        assert close, diff_report(f"elementwise fp64 cuda {name}", v, from_cuda[name])


def test_view_keeps_point_dim_whole() -> None:
    """view may add or drop dims around the point dim, but not merge it with other dims."""
    tape = frontend.lower(
        {"field": lambda p: p.view(1, -1, 3)[..., 0]}, "cpu", torch.float32
    )
    assert len(tape.outputs) == 1
    with pytest.raises(NotImplementedError, match="mixes the point dim"):
        frontend.lower({"field": lambda p: p.view(-1, 1)}, "cpu", torch.float32)


def test_upcast_of_constants_is_the_constant() -> None:
    """A float32 constant (linspace, literal tensor) cast to the float64 points lowers as the same numbers:
    bitwise equal to eager. A cast of a computed value stays refused."""

    def field(p: Tensor) -> Tensor:
        grid = torch.linspace(0.0, 1.0, 3, device=p.device).to(p.dtype)
        net = torch.tensor([0.1, 0.2, 0.3], device=p.device).to(p.dtype)
        return (p[:, :1] * grid + net).sum(-1)

    tape = frontend.lower({"field": field}, "cpu", torch.float64)
    points = torch.randn(
        64, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(0)
    )
    out = interp.run(tape, points, torch.zeros(1, 0, dtype=torch.float64))["field"]
    assert torch.equal(out[0], field(points))
    with pytest.raises(NotImplementedError, match="_to_copy"):
        frontend.lower(
            {"field": lambda p: p.float().double()[:, 0]}, "cpu", torch.float64
        )
    with pytest.raises(NotImplementedError, match="_to_copy"):
        frontend.lower(
            {
                "field": lambda p: (
                    p[:, 0] + (torch.linspace(0.0, 1.0, 3) * 3.0).double().sum()
                )
            },
            "cpu",
            torch.float64,
        )


def test_setitem_of_a_number_lowers() -> None:
    """u[i] = 1.0 (workplane bases) records fill_ of a select view: the write is seen by later reads."""

    def field(p: Tensor) -> Tensor:
        u = torch.zeros(3, device=p.device, dtype=p.dtype)
        u[1] = 2.5
        return (p * u).sum(-1)

    tape = frontend.lower({"field": field}, "cpu", torch.float32)
    points = torch.randn(16, 3, generator=torch.Generator().manual_seed(0))
    out = interp.run(tape, points, torch.zeros(1, 0))["field"]
    assert torch.equal(out[0], field(points))


def matrix_field(p: Tensor) -> Tensor:
    """An affine map built with transpose, diag_embed and diagonal (as point maps are), written through a transposed view."""
    rows = torch.stack([p.cos().sum(-1), p[:, 0], p[:, 1] * p[:, 2]], dim=-1)  # [N, 3]
    square = torch.diag_embed(1 / (rows.abs() + 1)) @ (
        rows[:, None] * p[:, :, None]
    ).transpose(-1, -2)  # [N, 3, 3]
    square = square.clone()
    square.transpose(-1, -2)[:, 0, 1] = p[:, 2]  # writes square[:, 1, 0]
    diagonal = square.diagonal(dim1=-2, dim2=-1)  # [N, 3]
    upper = square.diagonal(offset=1, dim1=-2, dim2=-1)  # [N, 2]
    return (diagonal * rows).sum(-1) + upper[:, 0] * upper[:, 1] + square[:, 1, 0]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_matrix_view_rules(dtype: torch.dtype) -> None:
    """transpose, diag_embed, diagonal: value, gradient and tangents to the points vs eager torch."""
    tape = frontend.lower({"field": matrix_field}, "cpu", dtype)
    g = torch.Generator().manual_seed(0)
    points = torch.randn(1000, 3, generator=g, dtype=dtype).requires_grad_(True)
    value = matrix_field(points)
    (grad,) = torch.autograd.grad(value.sum(), points)
    params = torch.zeros(1, 0, dtype=dtype)
    close = partial(
        torch.testing.assert_close, rtol=0, atol=100 * torch.finfo(dtype).eps
    )
    backward = interp.run(reverse(tape, "field"), points.detach(), params)
    close(backward["field"][0], value.detach())
    tangents = interp.run(forward(tape, point_seeds()), points.detach(), params)
    for a in range(3):
        close(backward[f"grad_point{a}"][0], grad[:, a])
        close(tangents[f"tangent{a}_field"][0], grad[:, a])


@pytest.mark.parametrize(
    ("field", "message"),
    [
        (lambda p: torch.diag_embed(p[:, 0])[0], "point dim"),
        (lambda p: torch.diag_embed(p, offset=1)[:, 0, 1], "offset=1"),
        (lambda p: p.diagonal(), "point dim"),
    ],
)
def test_matrix_view_rules_refuse(
    field: Callable[[Tensor], Tensor], message: str
) -> None:
    with pytest.raises(NotImplementedError, match=message):
        frontend.lower({"field": field}, "cpu", torch.float32)
