"""Points per design ([B, N, 3]): each design has its own points (emit_cuda.header, per_design).

CPU: the tape (interpreter) and its VJP tape with per-design points vs eager, and the kernel header.
CUDA: compiled fields, gradients and double backward vs eager, and CADProgram calls that no longer fall back.
"""

import warnings

import pytest
import torch
from fixture_files import FIXTURES
from test_frontend import bounded_points
from test_program import perturbed
from torch import Tensor

from torchcad import compiler
from torchcad.compiler import dispatch, interp, torch_ops
from torchcad.compiler.backends.cuda import emit as emit_cuda
from torchcad.compiler.field import CompiledField
from torchcad.compiler.program import (
    body_outputs,
    compile_program,
    node_program,
    numeric_params,
)
from torchcad.compiler.taps import TAPS, eager_taps
from torchcad.program import CADProgram

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
FIXTURE_NAMES = ["taps_small.yaml", "loft_basic.yaml", "lidar_module.yaml"]
DTYPE = torch.float32
N_DESIGNS, N_POINTS = 3, 400


def design_points(prog: CADProgram, device: str, dtype: torch.dtype = DTYPE) -> Tensor:
    """[B, N, 3]: different random points in the bounds for every design."""
    points = bounded_points(prog, device, dtype)[: N_DESIGNS * N_POINTS]
    return points.reshape(N_DESIGNS, N_POINTS, 3)


def assert_close_to(label: str, got: Tensor, ref: Tensor, rows_abs_sum: Tensor) -> None:
    """|got - ref| <= 1e-5 * sum |row| (eager sums the same rows in another order) plus a tiny absolute floor."""
    bad = (got - ref).abs() > 1e-5 * rows_abs_sum + 1e-6
    assert not bad.any(), (
        f"{label}: {int(bad.sum())} entries off, max |diff| {(got - ref).abs().max().item():.3g}"
    )


# ---- CPU ----


@pytest.mark.parametrize("fixture", FIXTURE_NAMES)
def test_interp_fields_match_eager(fixture: str) -> None:
    """Tape on [B, N, 3] points == eager on the same points, bit for bit; equal rows == shared points."""
    prog = CADProgram.load_from_yaml(FIXTURES / fixture, device="cpu")
    compiled = compile_program(prog, "cpu", DTYPE)
    points = design_points(prog, "cpu")
    values = perturbed(numeric_params(prog, "cpu", DTYPE), N_DESIGNS)
    params = compiled.param_buffer(values)
    out = interp.run(compiled.lowered.tape, points, params)
    ref = body_outputs(prog, points, values)
    assert all(torch.equal(out[k], ref[k]) for k in ref)
    shared = interp.run(compiled.lowered.tape, points[0], params)
    same = interp.run(
        compiled.lowered.tape, points[0].expand(N_DESIGNS, -1, -1), params
    )
    assert all(torch.equal(shared[k], same[k]) for k in shared)


@pytest.mark.parametrize("fixture", ["loft_basic.yaml", "lidar_module.yaml"])
def test_interp_vjp_matches_eager_autograd(fixture: str) -> None:
    """VJP tape on [B, N, 3] points (rows reduced as eval_vjp does) vs eager autograd: [B, N, 3] point gradients."""
    prog = CADProgram.load_from_yaml(FIXTURES / fixture, device="cpu")
    compiled = compile_program(prog, "cpu", DTYPE)
    tape = compiled.lowered.tape
    points = design_points(prog, "cpu")
    values = perturbed(numeric_params(prog, "cpu", DTYPE), N_DESIGNS)
    g = torch.Generator().manual_seed(1)
    seeds = [torch.rand(N_DESIGNS, N_POINTS, generator=g) for _ in tape.outputs]

    leaves = {k: v.clone().requires_grad_(True) for k, v in values.items()}
    pts = points.clone().requires_grad_(True)
    fields = body_outputs(prog, pts, leaves)
    loss = torch.stack(
        [(fields[name] * s).sum() for (name, _), s in zip(tape.outputs, seeds)]
    ).sum()
    loss.backward()

    out = interp.run(
        torch_ops.vjp_tape(tape), points, compiled.param_buffer(values), local=seeds
    )
    point_rows = torch.stack([out[f"grad_point{a}"] for a in range(3)])
    grad_points = torch_ops._point_grad(point_rows, points)
    assert grad_points.shape == points.shape
    assert pts.grad is not None
    assert_close_to(
        "points", grad_points, pts.grad, torch_ops._point_grad(point_rows.abs(), points)
    )
    for (
        name,
        slots,
    ) in (
        compiled.lowered.param_slots.items()
    ):  # sums over points cancel (rounded box): as test_taps
        rows = torch.stack(
            [out[f"grad_param{s}"].expand(N_DESIGNS, N_POINTS) for s in slots]
        )
        ref = leaves[name].grad
        torch.testing.assert_close(
            rows.sum(dim=2).T, ref, rtol=0, atol=1e-3 * ref.abs().max().item() + 1e-7
        )


def test_header_moves_points_per_design() -> None:
    """The kernel header moves points (and gpoint, the double backward's point seed) to design b's rows."""
    lines = "\n".join(emit_cuda.header(extra_inputs=("seed", "gpoint")))
    assert "int per_design) {" in lines
    assert "if (per_design) points += (size_t)b * n_points * 3;" in lines
    assert "if (per_design) gpoint += (size_t)b * n_points * 3;" in lines
    assert "gpoint +=" not in "\n".join(emit_cuda.header(extra_inputs=("seed",)))


# ---- CUDA ----


def _grads(
    run, points: Tensor, values: dict[str, Tensor], weights: dict[str, Tensor]
) -> dict[str, Tensor]:
    """Fields, d loss / d points and d loss / d params of one run."""
    leaves = {k: v.clone().requires_grad_(True) for k, v in values.items()}
    pts = points.clone().requires_grad_(True)
    fields = run(pts, leaves)
    sum((weights[k] * fields[k] ** 2).mean() for k in weights).backward()
    out = {f"field {k}": v.detach() for k, v in fields.items() if k in weights}
    return (
        out | {"points": pts.grad} | {f"param {k}": v.grad for k, v in leaves.items()}
    )


@needs_cuda
@pytest.mark.parametrize("fixture", FIXTURE_NAMES)
def test_compiled_matches_eager(fixture: str) -> None:
    """CompiledField on [B, N, 3]: fields bit-identical to eager, gradients ([B, N, 3] points, params) at parity."""
    prog = CADProgram.load_from_yaml(FIXTURES / fixture, device="cuda")
    fn = compiler.compile(prog, "cuda", DTYPE, check=False)
    assert isinstance(fn, CompiledField)
    points = design_points(prog, "cuda")
    values = perturbed(numeric_params(prog, "cuda", DTYPE), N_DESIGNS)
    g = torch.Generator(device="cuda").manual_seed(0)
    weights = {
        k: torch.rand(N_DESIGNS, N_POINTS, generator=g, device="cuda")
        for k in fn.output_names
    }
    ref = _grads(lambda p, v: body_outputs(prog, p, v), points, values, weights)
    got = _grads(lambda p, v: fn(p, **v), points, values, weights)
    assert got["points"].shape == points.shape
    for k in ref:
        if k.startswith("field"):
            assert torch.equal(got[k], ref[k]), k
        else:
            torch.testing.assert_close(
                got[k], ref[k], rtol=1e-4, atol=1e-5 * ref[k].abs().max().item() + 1e-7
            )


@needs_cuda
def test_compiled_equal_rows_match_shared() -> None:
    """[B, N, 3] with the same points for every design == [N, 3]: fields and param gradients bit for bit."""
    prog = CADProgram.load_from_yaml(FIXTURES / "lidar_module.yaml", device="cuda")
    fn = compiler.compile(prog, "cuda", DTYPE, check=False)
    assert isinstance(fn, CompiledField)
    points = bounded_points(prog, "cuda", DTYPE)[:N_POINTS]
    values = perturbed(numeric_params(prog, "cuda", DTYPE), N_DESIGNS)
    weights = {
        k: torch.ones(N_DESIGNS, N_POINTS, device="cuda") for k in fn.output_names
    }
    shared = _grads(lambda p, v: fn(p, **v), points, values, weights)
    rows = _grads(
        lambda p, v: fn(p.expand(N_DESIGNS, -1, -1), **v), points, values, weights
    )
    for k in shared:
        if k == "points":
            torch.testing.assert_close(rows[k], shared[k])
        else:
            assert torch.equal(rows[k], shared[k]), k


@needs_cuda
def test_compiled_taps_match_eager() -> None:
    """Taps (full VJP kernel) on [B, N, 3]: bit-identical to eager node values, point gradients at parity."""
    prog = CADProgram.load_from_yaml(FIXTURES / "lidar_module.yaml", device="cuda")
    table = node_program(prog, "cuda", DTYPE).table
    chosen = [p for p, n in table.nodes.items() if n.tappable][::11]
    fn = compiler.compile(prog, "cuda", DTYPE, check=False, taps=chosen)
    assert isinstance(fn, CompiledField)
    points = design_points(prog, "cuda")
    values = perturbed(numeric_params(prog, "cuda", DTYPE), N_DESIGNS)
    pts, pts_e = (
        points.clone().requires_grad_(True),
        points.clone().requires_grad_(True),
    )
    out = fn(pts, **values)
    _, rec = eager_taps(prog, pts_e, values)
    ref = torch.stack([rec.values[p].expand(N_DESIGNS, N_POINTS) for p in chosen])
    assert torch.equal(out[TAPS], ref)
    (grad,) = torch.autograd.grad(out[TAPS].sum(), pts)
    (grad_e,) = torch.autograd.grad(ref.sum(), pts_e)
    torch.testing.assert_close(
        grad, grad_e, rtol=1e-4, atol=1e-5 * grad_e.abs().max().item()
    )


@needs_cuda
def test_gradgradcheck_fp64() -> None:
    """Finite differences vs the VJP and double backward kernels on [B, N, 3] points (loft_basic, fp64)."""
    prog = CADProgram.load_from_yaml(FIXTURES / "loft_basic.yaml", device="cuda")
    fn = compiler.compile(prog, dtype=torch.float64)
    assert isinstance(fn, CompiledField)
    points = (
        bounded_points(prog, "cuda", torch.float64)[:16]
        .reshape(2, 8, 3)
        .requires_grad_(True)
    )
    values = perturbed(numeric_params(prog, "cuda", torch.float64), 2)
    names = ["radius", "side", "height"]
    leaves = [values[name].clone().requires_grad_(True) for name in names]

    def stacked(pts: Tensor, *params: Tensor) -> Tensor:
        return torch.stack(list(fn(pts, **dict(zip(names, params))).values()))  # type: ignore[arg-type]

    assert torch.autograd.gradcheck(
        stacked, (points, *leaves), eps=1e-6, atol=1e-6, rtol=1e-5
    )
    assert torch.autograd.gradgradcheck(
        stacked, (points, *leaves), eps=1e-6, atol=1e-6, rtol=1e-5
    )


@needs_cuda
def test_program_call_runs_compiled(monkeypatch: pytest.MonkeyPatch) -> None:
    """CADProgram call and taps with [B, N, 3] points: compiled (no fallback warning), eager's bits."""
    monkeypatch.setenv(dispatch.BACKEND_ENV, "compiled")
    prog = CADProgram.load_from_yaml(FIXTURES / "taps_small.yaml", device="cuda")
    batched = prog.with_params(r_a=torch.tensor([[0.6], [0.5], [0.7]], device="cuda"))
    for p in (prog, batched):
        points = design_points(p, "cuda")
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            compiled = p(points)
            taps = p.taps(points, ["a", "lobes"])
        assert (
            len(p._compiled) == 1 and next(iter(p._compiled.values())).field is not None
        )
        eager = p(points, backend="eager")
        assert isinstance(compiled, Tensor) and isinstance(eager, Tensor)
        assert compiled.shape == (N_DESIGNS, N_POINTS) and torch.equal(compiled, eager)
        taps_e = p.taps(points, ["a", "lobes"], backend="eager")
        assert all(torch.equal(taps[k], taps_e[k].expand(N_DESIGNS, -1)) for k in taps)
