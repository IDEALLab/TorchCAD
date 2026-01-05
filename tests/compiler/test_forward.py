"""Forward-mode AD (ad.forward): tangents vs torch.func.jvp, normals vs eager autograd.

Reference for tangents: torch.func.jvp (torch's forward-AD formulas), bit for bit.
Reference for normals (d field / d point): eager reverse-mode autograd. Forward and reverse
mode multiply the same local derivatives in another order, and torch's forward formula for
minimum / maximum (other_t + w * (self_t - other_t)) rounds where the reverse rule does not,
so normals match eager autograd at parity (printed), not bit for bit.
"""

import pytest
import torch
from capsule_loop import cable_points, loop_tape, make_cable, unrolled_tape
from fixture_files import FIXTURES
from slice_tree import build_tape, diff_report, eager_field
from test_ad import ad_inputs
from test_frontend import bounded_points
from test_loop import eager_grads as cable_eager_grads
from test_ops import (
    CPU_ZERO_SIGN_FREE,
    LOWERINGS,
    check,
    edge_inputs,
    op_tape,
    run_tape,
    torch_fn,
    with_imms,
)
from torch import Tensor

from torchcad.compiler import interp
from torchcad.compiler.ad import forward, point_seeds
from torchcad.compiler.backends.cuda import runtime as runtime_cuda
from torchcad.compiler.ir import Instr, Tape
from torchcad.compiler.ops import INPUT_OPS, OPS
from torchcad.compiler.program import body_outputs, compile_program
from torchcad.program import CADProgram

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)]
DTYPES = [torch.float32, torch.float64]
needs_cuda = pytest.mark.cuda
JVP_OPS = [
    name for name, op in OPS.items() if op.vjp is not None and 0 <= op.arity <= 3
]
TANGENTS = [-1.5, -0.0, 0.0, 1.0, 2.5, float("inf"), float("nan")]


def test_every_op_has_a_tangent_rule() -> None:
    missing = [
        name for name, op in OPS.items() if name not in INPUT_OPS and op.jvp is None
    ]
    assert not missing, f"ops without a tangent rule: {missing}"


def param_seed(arity: int) -> list[dict[Instr, Instr]]:
    """One direction: the tangent of param i is param arity + i."""
    return [
        {Instr("param", imm=i): Instr("param", imm=arity + i) for i in range(arity)}
    ]


def random_tangents(shape: tuple[int, int], device: str, dtype: torch.dtype) -> Tensor:
    """Tangent values drawn from TANGENTS (incl. +-0, inf, NaN), fixed seed."""
    g = torch.Generator().manual_seed(1)
    picks = torch.randint(len(TANGENTS), shape, generator=g)
    return torch.tensor(TANGENTS, dtype=dtype)[picks].to(device)


def torch_tangent(fn, primals: Tensor, tangents: Tensor) -> Tensor:
    """torch.func.jvp of fn(*columns) at the primal columns."""
    return torch.func.jvp(fn, tuple(primals.unbind(1)), tuple(tangents.unbind(1)))[1]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(("name", "imm"), with_imms(JVP_OPS))
def test_jvp_rule_matches_torch(
    name: str, imm: float | None, device: str, dtype: torch.dtype
) -> None:
    """Every edge-value combination: tangent from the forward tape (interpreter) vs torch.func.jvp."""
    arity = OPS[name].arity
    primals = edge_inputs(arity, device, dtype)
    tangents = random_tangents(tuple(primals.shape), device, dtype)
    ref = torch_tangent(
        lambda *xs: torch_fn(name)(*xs, *([imm] if imm is not None else [])),
        primals,
        tangents,
    )
    out = run_tape(
        interp.run,
        forward(op_tape(name, imm), param_seed(arity)),
        torch.cat([primals, tangents], dim=1),
    )
    zero_sign = not (device == "cpu" and name in CPU_ZERO_SIGN_FREE)
    check(
        f"{name} tangent",
        torch.cat([primals, tangents], dim=1),
        ref.to(dtype),
        out["tangent0_y"],
        zero_sign,
    )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("name", "imm"), with_imms([name for name in JVP_OPS if OPS[name].arity > 1])
)
def test_one_tangent_matches_torch(
    name: str, imm: float | None, device: str, dtype: torch.dtype
) -> None:
    """Only one arg has a tangent (the others have none: torch ZeroTensor, tape None), for each arg in turn."""
    arity = OPS[name].arity
    primals = edge_inputs(arity, device, dtype)
    tangents = random_tangents(tuple(primals.shape), device, dtype)
    for i in range(arity):

        def fn(x: Tensor, i: int = i) -> Tensor:
            xs = [x if j == i else primals[:, j] for j in range(arity)]
            return torch_fn(name)(*xs, *([imm] if imm is not None else []))

        ref = torch.func.jvp(fn, (primals[:, i],), (tangents[:, i],))[1]
        tape = forward(
            op_tape(name, imm), [{Instr("param", imm=i): Instr("param", imm=arity)}]
        )
        inputs = torch.cat([primals, tangents[:, i : i + 1]], dim=1)
        zero_sign = not (device == "cpu" and name in CPU_ZERO_SIGN_FREE)
        check(
            f"{name} tangent of arg {i} only",
            inputs,
            ref.to(dtype),
            run_tape(interp.run, tape, inputs)["tangent0_y"],
            zero_sign,
        )


@needs_cuda
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(("name", "imm"), with_imms(JVP_OPS))
def test_cuda_jvp_matches_interp(
    name: str, imm: float | None, dtype: torch.dtype
) -> None:
    arity = OPS[name].arity
    primals = edge_inputs(arity, "cuda", dtype)
    inputs = torch.cat(
        [primals, random_tangents(tuple(primals.shape), "cuda", dtype)], dim=1
    )
    tape = forward(op_tape(name, imm), param_seed(arity))
    ref, out = (
        run_tape(interp.run, tape, inputs),
        run_tape(runtime_cuda.run, tape, inputs),
    )
    for key in ref:
        check(f"{name} {key}", inputs, ref[key], out[key])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("label", "tape", "ref_fn", "k"), LOWERINGS, ids=[x[0] for x in LOWERINGS]
)
def test_lowering_jvp_matches_torch(
    label: str, tape: Tape, ref_fn, k: int, device: str, dtype: torch.dtype
) -> None:
    """Op chains the frontend emits for one torch call (max(dim), clamp): tangents vs torch.func.jvp."""
    primals = edge_inputs(k, device, dtype)
    tangents = random_tangents(tuple(primals.shape), device, dtype)
    ref = torch.func.jvp(ref_fn, (primals,), (tangents,))[1]
    inputs = torch.cat([primals, tangents], dim=1)
    runs = [interp.run] + ([runtime_cuda.run] if device == "cuda" else [])
    for run in runs:
        out = run_tape(run, forward(tape, param_seed(k)), inputs)
        check(f"{label} tangent [{run.__module__}]", inputs, ref, out["tangent0_y"])


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("k", [2, 3, 4, 8, 16])
def test_logsumexp_jvp(k: int, device: str, dtype: torch.dtype) -> None:
    """logsumexp{k}: random rows plus ties, +-inf, NaN; tangent vs torch.func.jvp (outer-dim layout as in eager)."""
    g = torch.Generator().manual_seed(k)
    rows = torch.randn(200, k, generator=g, dtype=torch.float64) * 5
    rows[0] = 1.0
    rows[1, 0] = float("inf")
    rows[2] = float("-inf")
    rows[3, k // 2] = float("nan")
    primals = rows.to(device, dtype)
    tangents = torch.randn(200, k, generator=g, dtype=torch.float64).to(device, dtype)
    ref = torch.func.jvp(
        lambda x: torch.logsumexp(torch.stack(x.unbind(-1), dim=0), dim=0),
        (primals,),
        (tangents,),
    )[1]
    inputs = torch.cat([primals, tangents], dim=1)
    runs = [interp.run] + ([runtime_cuda.run] if device == "cuda" else [])
    for run in runs:
        out = run_tape(
            run, forward(op_tape(f"logsumexp{k}", None), param_seed(k)), inputs
        )
        if device == "cpu" and k > 4:
            # The tape sums in torch CUDA's order (4 accumulators); torch CPU sums in another order.
            eps = torch.finfo(
                dtype
            ).eps  # error of a k-term sum: about k * eps * sum |terms|
            torch.testing.assert_close(
                out["tangent0_y"],
                ref,
                rtol=k * eps,
                atol=k * eps * tangents.abs().max().item(),
                equal_nan=True,
            )
            continue
        check(
            f"logsumexp{k} tangent [{run.__module__}]", inputs, ref, out["tangent0_y"]
        )


# ---- normals: value + 3 tangents in one pass ----


def tape_normals(
    run, tape: Tape, points: Tensor, params: Tensor, output: str
) -> tuple[Tensor, Tensor]:
    """Field [B, N] and d field / d point [B, N, 3] from the forward-mode tape."""
    out = run(forward(tape, point_seeds()), points, params)
    return out[output], torch.stack(
        [out[f"tangent{a}_{output}"] for a in range(3)], dim=-1
    )


def jvp_normals(field_fn, points: Tensor) -> Tensor:
    """d field / d point per axis by torch.func.jvp, [..., N, 3]."""
    columns = []
    for a in range(3):
        direction = torch.zeros_like(points)
        direction[:, a] = 1
        columns.append(torch.func.jvp(field_fn, (points,), (direction,))[1])
    return torch.stack(columns, dim=-1)


def report(label: str, ref: Tensor, out: Tensor) -> str:
    """diff_report plus the max relative difference."""
    rel = ((ref - out).abs() / ref.abs().clamp_min(1e-30)).nan_to_num(0).max().item()
    return f"{diff_report(label, ref, out)}, max rel diff {rel:.1e}"


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
def test_slice_normals(device: str, dtype: torch.dtype) -> None:
    """Slice tree, one design per point (edge points incl.): normals vs torch.func.jvp (bits) and eager autograd (close)."""
    params, points = ad_inputs(device, dtype)
    ref_jvp = jvp_normals(lambda p: eager_field(params, p).diagonal(), points)
    pts = points.clone().requires_grad_(True)
    field = eager_field(params, pts).diagonal()
    (ref_grad,) = torch.autograd.grad(field.sum(), pts)
    runs = {"interp": interp.run} | (
        {"cuda": runtime_cuda.run} if device == "cuda" else {}
    )
    for run_name, run in runs.items():
        value, normal = tape_normals(run, build_tape(), points, params, "field")
        value, normal = value.diagonal(), normal.diagonal().T
        print(
            f"\n{report(f'normals vs eager grad [{run_name} {device} {dtype}]', ref_grad, normal)}",
            end="",
        )
        assert torch.equal(value, field.detach())
        assert torch.equal(normal, ref_jvp), report(
            f"normals vs func.jvp [{run_name}]", ref_jvp, normal
        )
        torch.testing.assert_close(
            normal, ref_grad, rtol=1e-6 if dtype == torch.float32 else 1e-14, atol=0
        )


@needs_cuda
def test_lidar_normals() -> None:
    """lidar_module (params as inputs, fp32): normals of every body vs torch.func.jvp and eager autograd, interp and CUDA."""
    prog = CADProgram.load_from_yaml(FIXTURES / "lidar_module.yaml", device="cuda")
    compiled = compile_program(prog, "cuda", torch.float32)
    points = bounded_points(prog, "cuda", torch.float32)[:4096]
    params = compiled.param_buffer()
    pts = points.clone().requires_grad_(True)
    fields = body_outputs(prog, pts, compiled.defaults)
    bad = []
    for name, field in fields.items():
        (ref_grad,) = torch.autograd.grad(field.sum(), pts, retain_graph=True)
        ref_jvp = jvp_normals(
            lambda p, name=name: body_outputs(prog, p, compiled.defaults)[name][0],
            points,
        )
        for run_name, run in {"interp": interp.run, "cuda": runtime_cuda.run}.items():
            value, normal = tape_normals(
                run, compiled.lowered.tape, points, params, name
            )
            normal = normal[0]
            print(
                f"\n{report(f'lidar {name} normals vs eager grad [{run_name}]', ref_grad, normal)}",
                end="",
            )
            print(
                f"\n{report(f'lidar {name} normals vs func.jvp [{run_name}]', ref_jvp, normal)}",
                end="",
            )
            assert torch.equal(value, field.detach())
            if not torch.equal(normal, ref_jvp):
                bad.append(f"{name} {run_name}")
            torch.testing.assert_close(normal, ref_grad, rtol=1e-5, atol=1e-6)
    assert not bad, f"not bit-identical to torch.func.jvp: {bad}"


@needs_cuda
@pytest.mark.parametrize("dtype", DTYPES)
def test_loop_normals(dtype: torch.dtype) -> None:
    """Cable as a loop (winner-only tangent) vs the unrolled tape, torch.func.jvp and eager autograd."""
    cable = make_cable(64, "cuda", dtype)
    points = cable_points(cable, 20_000, "cuda", dtype)
    params = torch.zeros(1, 0, device="cuda", dtype=dtype)
    ref_grad = torch.stack(
        [cable_eager_grads(cable, points)[f"grad_point{a}"][0] for a in range(3)],
        dim=-1,
    )
    ref_jvp = jvp_normals(lambda p: cable(p)[0], points)
    bad = []
    for tape_name, tape in {
        "loop": loop_tape(cable),
        "unrolled": unrolled_tape(cable),
    }.items():
        for run_name, run in {"interp": interp.run, "cuda": runtime_cuda.run}.items():
            _, normal = tape_normals(run, tape, points, params, "f")
            normal = normal[0]
            label = f"{tape_name} {run_name} [{dtype}]"
            print(
                f"\n{report(f'cable normals vs eager grad {label}', ref_grad, normal)}",
                end="",
            )
            if not torch.equal(normal, ref_jvp):
                bad.append(
                    report(f"cable normals vs func.jvp {label}", ref_jvp, normal)
                )
            torch.testing.assert_close(
                normal,
                ref_grad,
                rtol=1e-5 if dtype == torch.float32 else 1e-12,
                atol=1e-6,
            )
    assert not bad, "\n".join(bad)
