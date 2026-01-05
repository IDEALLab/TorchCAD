"""Double backward: vjp(vjp(tape)) vs eager torch double backward (create_graph=True).

Tape level (per op, slice tree, loop): one design per point, so every gradient is one row.
torch op level (compiler.compile): parity, the sums over points and designs run in another order.
"""

import pytest
import torch
from capsule_loop import cable_points, loop_tape, make_cable, unrolled_tape
from slice_tree import (
    build_tape,
    diff_report,
    eager_field,
)
from test_ad import ad_inputs
from test_frontend import bounded_points
from test_ops import (
    CPU_ZERO_SIGN_FREE,
    check,
    edge_inputs,
    op_tape,
    torch_fn,
    with_imms,
)
from test_program import perturbed
from test_torch_op import FIXTURES, TRAINED, loss_of
from torch import Tensor

from torchcad import compiler
from torchcad.compiler import interp, torch_ops
from torchcad.compiler.ad import vjp
from torchcad.compiler.backends.cuda import runtime as runtime_cuda
from torchcad.compiler.field import CompiledField
from torchcad.compiler.ir import Tape
from torchcad.compiler.ops import OPS
from torchcad.compiler.program import body_outputs, numeric_params
from torchcad.program import CADProgram

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)]
DTYPES = [torch.float32, torch.float64]
needs_cuda = pytest.mark.cuda
GRAD_OPS = [
    name for name, op in OPS.items() if op.vjp is not None and 0 <= op.arity <= 3
]


def double_tape(tape: Tape) -> Tape:
    """Double backward tape. Locals: 0 = seed of the output, 1..3 = seed of grad_point, then one per param."""
    return vjp(vjp(tape), first_seed=1)


def run_double(
    run, tape: Tape, points: Tensor, params: Tensor, local: list[Tensor]
) -> dict[str, Tensor]:
    """Run double_tape(tape).

    Args:
        run: interp.run or runtime_cuda.run (the kernel reads the locals from a [n_local, B, N] buffer).
        tape: Forward tape with one output.
        points: [N, 3].
        params: [B, P].
        local: Seeds by slot (see double_tape), each broadcastable to [B, N].

    Returns:
        Output name -> [B, N].
    """
    double = double_tape(tape)
    if run is interp.run:
        return interp.run(double, points, params, local=local)
    shape = (params.shape[0], points.shape[0])
    buffer = torch.stack([x.expand(shape) for x in local]).contiguous()
    kernel = runtime_cuda.compile_source(
        ("test_double", double),
        lambda: torch_ops._emit_seeded(
            double, torch_ops._seed_fills(len(local)), ("seed",)
        ),
        points.dtype,
    )
    rows = runtime_cuda.launch_buffer(
        kernel, len(double.outputs), points, params, extra_inputs=(buffer,)
    )
    return {name: rows[j] for j, (name, _) in enumerate(double.outputs)}


# ---- per op, all edge-value combinations ----


def op_double(
    run, tape: Tape, inputs: Tensor, v: Tensor, w: Tensor
) -> dict[str, Tensor]:
    """Double tape of y = op(params): one design per input row, one dummy point. Outputs [C].

    Args:
        run: interp.run or runtime_cuda.run.
        tape: op_tape.
        inputs: [C, arity] param rows.
        v: [C] seed of y.
        w: [C, arity] seed of dy / dparams.
    """
    point = torch.zeros(1, 3, dtype=inputs.dtype, device=inputs.device)
    zero = torch.zeros(len(inputs), 1, dtype=inputs.dtype, device=inputs.device)
    local = [v.unsqueeze(1)] + [zero] * 3 + [x.unsqueeze(1) for x in w.T]
    return {
        name: value[:, 0]
        for name, value in run_double(run, tape, point, inputs, local).items()
    }


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(("name", "imm"), with_imms(GRAD_OPS))
def test_double_backward_rule_matches_torch(
    name: str, imm: float | None, device: str, dtype: torch.dtype
) -> None:
    """y = op(x); g = grad(y, x, v, create_graph); L = sum(w * g): dL/dx and dL/dv vs torch (interpreter)."""
    arity = OPS[name].arity
    inputs = edge_inputs(arity, device, dtype)
    gen = torch.Generator().manual_seed(2)
    v = torch.randn(len(inputs), generator=gen, dtype=torch.float64).to(device, dtype)
    w = torch.randn(len(inputs), arity, generator=gen, dtype=torch.float64).to(
        device, dtype
    )

    xs = [inputs[:, i].clone().requires_grad_(True) for i in range(arity)]
    vv = v.clone().requires_grad_(True)
    y = torch_fn(name)(*xs, *([imm] if imm is not None else []))
    gs = torch.autograd.grad(
        y, xs, grad_outputs=vv, create_graph=True, allow_unused=True
    )
    terms = [
        (g * w[:, i]).sum()
        for i, g in enumerate(gs)
        if g is not None and g.requires_grad
    ]
    ref = [torch.zeros_like(x) for x in xs + [vv]]
    if terms:
        total = sum(terms)
        assert isinstance(total, Tensor)
        found = torch.autograd.grad(total, xs + [vv], allow_unused=True)
        ref = [r if f is None else f for r, f in zip(ref, found)]

    out = op_double(interp.run, op_tape(name, imm), inputs, v, w)
    zero_sign = not (device == "cpu" and name in CPU_ZERO_SIGN_FREE)
    names = [f"grad_param{i}" for i in range(arity)] + ["grad_local0"]
    for i, key in enumerate(names):
        label = f"{name} d/d{'v' if key == 'grad_local0' else f'x{i}'}"
        # Known, other add order of 3 terms: torch CPU sums the norm's broadcast adjoints
        # as (0 + 1) + 2, the tape in CUDA order (0 + 2) + 1. pow d/dx on CUDA: torch's order depends on
        # autograd sequence numbers, which are per thread (forward nodes: main thread, create_graph nodes: CUDA thread).
        if (device == "cpu" and name == "norm3") or (
            device == "cuda" and name == "pow" and key == "grad_param0"
        ):
            eps = torch.finfo(dtype).eps
            torch.testing.assert_close(
                out[key],
                ref[i].detach(),
                rtol=4 * eps,
                atol=16 * eps * ref[i].abs().nan_to_num(0, 0, 0).max().item(),
                equal_nan=True,
            )
            continue
        # Known: at norm == 0 torch gives d/dv = +0 (its sum starts at +0), the tape a sum of -0 terms.
        sign = zero_sign and not (key == "grad_local0" and name.startswith("norm"))
        check(label, inputs, ref[i].detach(), out[key], sign)


@needs_cuda
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(("name", "imm"), with_imms(GRAD_OPS))
def test_cuda_double_matches_interp(
    name: str, imm: float | None, dtype: torch.dtype
) -> None:
    arity = OPS[name].arity
    inputs = edge_inputs(arity, "cuda", dtype)
    gen = torch.Generator().manual_seed(2)
    v = torch.randn(len(inputs), generator=gen, dtype=torch.float64).to("cuda", dtype)
    w = torch.randn(len(inputs), arity, generator=gen, dtype=torch.float64).to(
        "cuda", dtype
    )
    args = (op_tape(name, imm), inputs, v, w)
    ref, out = op_double(interp.run, *args), op_double(runtime_cuda.run, *args)
    for key in ref:
        check(f"{name} {key}", inputs, ref[key], out[key])


# ---- trees ----


def eager_double(
    field_fn, points: Tensor, params: Tensor | None, w_points: Tensor
) -> dict[str, Tensor]:
    """g = d field / d point (create_graph), L = sum(w * g); dL/dpoint [M, 3] and dL/dparams [M, P] (eager)."""
    pts = points.clone().requires_grad_(True)
    leaves = [pts]
    if params is not None:
        params = params.clone().requires_grad_(True)
        leaves.append(params)
    field = field_fn(pts, params)
    (g,) = torch.autograd.grad(field.sum(), pts, create_graph=True)
    found = torch.autograd.grad((g * w_points).sum(), leaves, allow_unused=True)
    out = {"point": found[0] if found[0] is not None else torch.zeros_like(pts)}
    if params is not None:
        out["param"] = found[1] if found[1] is not None else torch.zeros_like(params)
    return out


def tape_double(
    run, tape: Tape, points: Tensor, params: Tensor, w_points: Tensor
) -> dict[str, Tensor]:
    """Same as eager_double from the double tape (seed 1 for the field, w for its point gradient).

    params: [M, P] (design m for point m: the result is the diagonal) or [1, 0] (no params).
    """
    one_design = params.shape[0] == 1
    column = (
        (lambda x: x.unsqueeze(0)) if one_design else (lambda x: x.unsqueeze(1))
    )  # per point, as [B, N]
    local = [column(torch.ones_like(w_points[:, 0]))] + [column(x) for x in w_points.T]
    local += [column(torch.zeros_like(w_points[:, 0]))] * params.shape[1]
    out = run_double(run, tape, points, params, local)
    out = {
        name: value[0] if one_design else value.diagonal()
        for name, value in out.items()
    }
    result = {"point": torch.stack([out[f"grad_point{a}"] for a in range(3)], dim=-1)}
    if params.shape[1]:
        result["param"] = torch.stack(
            [out[f"grad_param{k}"] for k in range(params.shape[1])], dim=-1
        )
    return result


def compare(
    label: str, ref: dict[str, Tensor], out: dict[str, Tensor], exact: bool = True
) -> list[str]:
    """Print a diff line per quantity; return the ones that differ.

    Args:
        label: Printed prefix.
        ref: Eager values.
        out: Tape values.
        exact: Same values or both NaN. False: close (a few ulps of the largest value), same NaNs.
    """
    bad = []
    for key, a in ref.items():
        b = out[key]
        line = diff_report(f"{label} {key}", a, b)
        print("\n" + line, end="")
        same = (a == b) | (a.isnan() & b.isnan())
        if not exact:
            same |= (a - b).abs() <= 16 * torch.finfo(a.dtype).eps * a.abs().nan_to_num(
                0, 0, 0
            ).max()
        if not same.all():
            rows = [
                f"{i}: ref {a[tuple(i)].item()!r} got {b[tuple(i)].item()!r}"
                for i in (~same).nonzero()[:5].tolist()
            ]
            bad.append(line + "\n    " + "\n    ".join(rows))
    return bad


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
def test_slice_double_backward(device: str, dtype: torch.dtype) -> None:
    """Slice tree, loss on the normals: d/d points and d/d params per point vs eager, bit for bit on CUDA.

    On CPU only close: torch CPU sums broadcast adjoints in another order than CUDA (the tape's order).

    Eager evaluates each design at its own point only ([M, 1, 3] points), not the [M, M] matrix:
    in the double backward, a zero adjoint times NaN (a design whose sphere center is another
    row's point) would put NaN into the sums.
    """
    params, points = ad_inputs(device, dtype)
    gen = torch.Generator().manual_seed(3)
    w = torch.randn(len(points), 3, generator=gen, dtype=torch.float64).to(
        device, dtype
    )
    ref = eager_double(
        lambda p, q: eager_field(q, p.unsqueeze(1))[:, 0], points, params, w
    )
    runs = {"interp": interp.run} | (
        {"cuda": runtime_cuda.run} if device == "cuda" else {}
    )
    bad = []
    for run_name, run in runs.items():
        bad += compare(
            f"slice double [{run_name} {device} {dtype}]",
            ref,
            tape_double(run, build_tape(), points, params, w),
            exact=device == "cuda",
        )
    assert not bad, "\n".join(bad)


@needs_cuda
@pytest.mark.parametrize("dtype", DTYPES)
def test_loop_double_backward(dtype: torch.dtype) -> None:
    """Cable as a loop (winner-only) and unrolled, loss on the normals: d/d points vs eager.

    Loop and unrolled tape: bit-identical. Vs eager: NaN at the same values (points on the centerline,
    distance 0: torch and the tape both give 0 / 0 in the double backward), elsewhere close, not bit for
    bit (~10% of values differ by about 1 ulp). Cause of the ulp differences: eager runs the
    capsule on [N, S, 3] tensors, so the double backward sums broadcast values (h, b - a) per
    vector node; the scalar tape adds the same terms one use at a time, in another order.
    """
    cable = make_cable(64, "cuda", dtype)
    points = cable_points(cable, 2000, "cuda", dtype)
    gen = torch.Generator().manual_seed(3)
    w = torch.randn(len(points), 3, generator=gen, dtype=torch.float64).to(
        "cuda", dtype
    )
    ref = eager_double(lambda p, q: cable(p)[0], points, None, w)
    params = torch.zeros(1, 0, device="cuda", dtype=dtype)
    finite = ref["point"].isfinite()
    rtol = 1e-5 if dtype == torch.float32 else 1e-13
    loop: dict[str, Tensor] = {}
    for tape_name, tape in {
        "loop": loop_tape(cable),
        "unrolled": unrolled_tape(cable),
    }.items():
        for run_name, run in {"interp": interp.run, "cuda": runtime_cuda.run}.items():
            out = tape_double(run, tape, points, params, w)["point"]
            print(
                f"\n{diff_report(f'cable double {tape_name} [{run_name} {dtype}] vs eager', ref['point'][finite], out[finite])}"
                f", eager NaN at {int((~finite).sum())} values, tape NaN at {int(out.isnan().sum())}",
                end="",
            )
            assert torch.equal(out.isnan(), ~finite), "NaN at other values than eager"
            torch.testing.assert_close(
                out[finite],
                ref["point"][finite],
                rtol=rtol,
                atol=rtol * ref["point"][finite].abs().max().item(),
            )
            loop.setdefault(run_name, out)
            assert torch.equal(loop[run_name][finite], out[finite]), (
                f"loop and unrolled differ [{run_name}]"
            )


# ---- torch op: torch.autograd.grad(..., create_graph=True) through compiler.compile ----


def normal_loss(
    points: Tensor,
    fields: dict[str, Tensor],
    weights: dict[str, Tensor],
    w_points: Tensor,
) -> Tensor:
    """Loss on the field gradient: g = d loss_of(fields) / d points (create_graph), then a linear plus an eikonal-like term."""
    (g,) = torch.autograd.grad(loss_of(fields, weights), points, create_graph=True)
    return (w_points * g).sum() + ((g * g).sum(dim=1) - 1).square().mean()


@needs_cuda
@pytest.mark.parametrize("fixture", list(TRAINED))
def test_double_backward_matches_eager(fixture: str) -> None:
    """Loss on normals backpropagated to points and all params (3 designs): tape vs eager fp32 vs fp64 oracle.

    Parity rule as in test_torch_op.test_grads_match_eager_autograd: |tape - eager| <= tol * scale,
    or the tape at least as close as eager fp32 to fp64. scale = largest |row| of the double backward
    rows times sqrt(number of rows summed) (the size of the rounding error of the sum).
    """
    prog = CADProgram.load_from_yaml(FIXTURES / fixture, device="cuda")
    fn = compiler.compile(prog)
    assert isinstance(fn, CompiledField)
    points = bounded_points(prog, "cuda", torch.float32)[:4096]
    values = perturbed(numeric_params(prog, "cuda", torch.float32), 3)
    g = torch.Generator(device="cuda").manual_seed(0)
    weights = {
        name: torch.rand(3, len(points), generator=g, device="cuda")
        for name in fn.output_names
    }
    w_points = torch.randn(len(points), 3, generator=g, device="cuda")

    def eager(p: Tensor, v: dict[str, Tensor]) -> dict[str, Tensor]:
        return body_outputs(prog, p, v)

    grads = {}
    for label, run, dtype in [
        ("eager", eager, torch.float32),
        ("tape", lambda p, v: fn(p, **v), torch.float32),
        ("fp64", eager, torch.float64),
    ]:
        leaves = {
            name: value.to(dtype, copy=True).requires_grad_(True)
            for name, value in values.items()
        }
        pts = points.to(dtype, copy=True).requires_grad_(True)
        loss = normal_loss(
            pts,
            run(pts, leaves),
            {k: w.to(dtype) for k, w in weights.items()},
            w_points.to(dtype),
        )
        loss.backward()
        grads[label] = {"loss": loss.detach(), "points": pts.grad} | {
            f"param {k}": v.grad for k, v in leaves.items()
        }

    ref, out, oracle = grads["eager"], grads["tape"], grads["fp64"]
    print(
        f"\n{fixture}: loss eager {ref['loss'].item():.6e} tape {out['loss'].item():.6e} fp64 {oracle['loss'].item():.6e}"
    )
    torch.testing.assert_close(out["loss"], ref["loss"], rtol=1e-5, atol=0)
    bad = []
    for k in ref:
        if k == "loss" or ref[k] is None:
            continue
        scale = (
            ref[k].abs().max().clamp_min(1e-30) * 1e-3
            + (oracle[k] - ref[k]).abs().max()
        )
        err_tape, err_eager = (
            (out[k].double() - oracle[k]).abs(),
            (ref[k].double() - oracle[k]).abs(),
        )
        near = (ref[k] - out[k]).abs() <= scale
        line = (
            f"  {k}: max |tape - eager| {(ref[k] - out[k]).abs().max().item():.1e}, max |eager| "
            f"{ref[k].abs().max().item():.1e}, error vs fp64: tape {err_tape.max().item():.1e}, "
            f"eager {err_eager.max().item():.1e}"
        )
        print(line)
        if not (near | (err_tape <= err_eager)).all():
            bad.append(line)
    assert not bad, "not close:\n" + "\n".join(bad[:10])


@needs_cuda
def test_gradgradcheck_fp64() -> None:
    """Finite differences of the VJP kernel vs the double backward kernel (loft_basic, fp64, 2 designs)."""
    prog = CADProgram.load_from_yaml(FIXTURES / "loft_basic.yaml", device="cuda")
    fn = compiler.compile(prog, dtype=torch.float64)
    points = bounded_points(prog, "cuda", torch.float64)[:16].requires_grad_(True)
    values = perturbed(numeric_params(prog, "cuda", torch.float64), 2)
    names = TRAINED["loft_basic.yaml"]
    leaves = [values[name].clone().requires_grad_(True) for name in names]

    def stacked(pts: Tensor, *params: Tensor) -> Tensor:
        return torch.stack(list(fn(pts, **dict(zip(names, params))).values()))

    assert torch.autograd.gradgradcheck(
        stacked, (points, *leaves), eps=1e-6, atol=1e-6, rtol=1e-5
    )


@needs_cuda
def test_opcheck_vjp() -> None:
    """torch.library.opcheck on torchcad_compiler::eval_vjp (autograd registration of the double backward)."""
    prog = CADProgram.load_from_yaml(FIXTURES / "loft_basic.yaml", device="cuda")
    fn = compiler.compile(prog)
    assert isinstance(fn, CompiledField)
    points = bounded_points(prog, "cuda", torch.float32)[:64].requires_grad_(True)
    params = fn.compiled.param_buffer(
        perturbed(fn.compiled.defaults, 2)
    ).requires_grad_(True)
    grad_fields = torch.randn(
        len(fn.output_names), 2, 64, device="cuda", requires_grad=True
    )
    torch.library.opcheck(
        torch.ops.torchcad_compiler.eval_vjp.default,
        (points, params, grad_fields, fn.handle),
    )
