"""torch integration: compiler.compile and the torchcad_compiler::eval custom op vs eager TorchCAD autograd.

Goal is parity: fields bit-identical, gradients close (the sums over points and
designs run in another order than eager autograd, see torchcad/compiler/torch_ops.py).
"""

import pytest
import torch
from fixture_files import FIXTURES
from test_frontend import bounded_points
from test_program import perturbed

from torchcad import compiler
from torchcad.compiler import torch_ops
from torchcad.compiler.backends.cuda import runtime as runtime_cuda
from torchcad.compiler.field import CompiledField, EagerField
from torchcad.compiler.frontend import lower as frontend
from torchcad.compiler.program import body_outputs, numeric_params
from torchcad.program import CADProgram

needs_cuda = pytest.mark.cuda
TRAINED = {
    "lidar_module.yaml": [
        "housing_310_radius_top",
        "cavity_240_x_half",
        "tx_seat_x",
        "lens_seat_shoulder_y",
    ],
    "loft_basic.yaml": ["radius", "side", "height"],
}


def loss_of(
    fields: dict[str, torch.Tensor], weights: dict[str, torch.Tensor]
) -> torch.Tensor:
    """Smooth scalar loss with a different random weight per field value."""
    total = sum((weights[name] * fields[name] ** 2).mean() for name in weights)
    assert isinstance(total, torch.Tensor)
    return total


def abs_sums(
    fn: CompiledField,
    points: torch.Tensor,
    values: dict[str, torch.Tensor],
    weights: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Sum of |gradient row| per gradient entry: the scale of its rounding error.

    A gradient is a sum of per-(point, design) rows. Where the rows cancel, the result is
    small but its rounding error scales with sum |row|, in eager and in the tape alike.
    """
    params = fn.compiled.param_buffer(values)
    fields = torch.ops.torchcad_compiler.eval(points, params, fn.handle).requires_grad_(
        True
    )
    loss = loss_of(dict(zip(fn.output_names, fields.unbind(0))), weights)
    (grad_fields,) = torch.autograd.grad(loss, fields)
    rows = torch_ops.vjp_rows(points, params, grad_fields, fn.handle).abs()
    sums = {"points": rows[:3].sum(dim=1).T}
    for name, slots in fn.compiled.lowered.param_slots.items():
        sums[f"param {name}"] = torch.stack(
            [rows[3 + slot].sum(dim=1) for slot in slots], dim=1
        )
    return sums


@needs_cuda
@pytest.mark.parametrize("fixture", list(TRAINED))
def test_grads_match_eager_autograd(fixture: str) -> None:
    """Fields, d loss / d points and d loss / d params (all params, 3 designs) vs eager autograd.

    Fields: bit-identical. Gradients (parity): each entry has |tape - eager| <= 1e-5 * sum |row|
    (eager sums the same rows in another order, see torchcad/compiler/torch_ops.py), or the tape is at
    least as close as eager fp32 to an fp64 eager oracle. The second case covers params used
    several times with opposite signs (rounded box: size - r, then - r): eager sums each use
    over all points, then adds the large sums (cancellation); the tape adds per point first.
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

    def eager(p: torch.Tensor, v: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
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
        fields = run(pts, leaves)
        loss_of(fields, {k: w.to(dtype) for k, w in weights.items()}).backward()
        grads[label] = {f"field {k}": v.detach() for k, v in fields.items()}
        grads[label] |= {"points": pts.grad} | {
            f"param {k}": v.grad for k, v in leaves.items()
        }

    ref, out, oracle = grads["eager"], grads["tape"], grads["fp64"]
    assert all(torch.equal(ref[k], out[k]) for k in ref if k.startswith("field")), (
        "fields not bit-identical"
    )
    scale = abs_sums(fn, points, values, weights)
    n_same = sum(torch.equal(ref[k], out[k]) for k in scale)
    rel = {
        k: ((ref[k] - out[k]).abs() / scale[k].clamp_min(1e-30)).max().item()
        for k in scale
    }
    print(
        f"\n{fixture}: {n_same} of {len(scale)} gradients bit-identical, "
        f"worst |diff| / sum|row| {max(rel.values()):.1e} ({max(rel, key=lambda k: rel[k])})"
    )
    bad = []
    for k in scale:
        near = (ref[k] - out[k]).abs() <= 1e-5 * scale[k]
        err_tape, err_eager = (
            (out[k].double() - oracle[k]).abs(),
            (ref[k].double() - oracle[k]).abs(),
        )
        if not near.all():
            print(
                f"  {k}: |diff| / sum|row| {rel[k]:.1e}; error vs fp64: "
                f"tape {err_tape.max().item():.1e}, eager {err_eager.max().item():.1e}"
            )
        if not (near | (err_tape <= err_eager)).all():
            bad.append(k)
    assert not bad, f"not close: {bad[:10]}"


@needs_cuda
@pytest.mark.parametrize("fixture", list(TRAINED))
def test_adam_step_matches_eager(fixture: str) -> None:
    """One Adam step on a few params: params after the step match the eager run."""
    prog = CADProgram.load_from_yaml(FIXTURES / fixture, device="cuda")
    fn = compiler.compile(prog)
    assert isinstance(fn, CompiledField)
    points = bounded_points(prog, "cuda", torch.float32)[:4096]
    defaults = numeric_params(prog, "cuda", torch.float32)
    weights = {
        name: torch.ones(1, len(points), device="cuda") for name in fn.output_names
    }
    lr = 0.01

    after = {}
    for label, run in [
        ("eager", lambda p, v: body_outputs(prog, p, v)),
        ("tape", lambda p, v: fn(p, **v)),
    ]:
        leaves = {
            name: defaults[name].clone().requires_grad_(True)
            for name in TRAINED[fixture]
        }
        opt = torch.optim.Adam(leaves.values(), lr=lr)
        opt.zero_grad()
        loss_of(run(points, leaves), weights).backward()
        opt.step()
        after[label] = {name: leaf.detach() for name, leaf in leaves.items()}

    moved = {
        name: (after["eager"][name] - defaults[name]).abs().max().item()
        for name in TRAINED[fixture]
    }
    print(f"\n{fixture}: step sizes {moved}")
    assert any(m > 0 for m in moved.values()), "no param moved: test is vacuous"
    for name in TRAINED[fixture]:
        torch.testing.assert_close(
            after["tape"][name], after["eager"][name], rtol=0, atol=lr * 1e-3
        )


@needs_cuda
def test_gradcheck_fp64() -> None:
    """Finite differences vs the VJP kernel in fp64 (loft_basic built in fp64, 3 params, 2 designs)."""
    prog = CADProgram.load_from_yaml(FIXTURES / "loft_basic.yaml", device="cuda")
    fn = compiler.compile(prog, dtype=torch.float64)
    assert isinstance(fn, CompiledField)
    points = bounded_points(prog, "cuda", torch.float64)[:16].requires_grad_(True)
    values = perturbed(numeric_params(prog, "cuda", torch.float64), 2)
    leaves = [
        values[name].clone().requires_grad_(True) for name in TRAINED["loft_basic.yaml"]
    ]

    def stacked(pts: torch.Tensor, *params: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            list(
                fn(pts, None, **dict(zip(TRAINED["loft_basic.yaml"], params))).values()
            )
        )

    assert torch.autograd.gradcheck(
        stacked, (points, *leaves), eps=1e-6, atol=1e-6, rtol=1e-5
    )


@needs_cuda
def test_param_buffer_matches_program() -> None:
    """TapeProgram.param_buffer (default slices) gives the same buffer as CompiledProgram.param_buffer."""
    prog = CADProgram.load_from_yaml(FIXTURES / "lidar_module.yaml", device="cuda")
    fn = compiler.compile(prog)
    assert isinstance(fn, CompiledField)
    values = perturbed(fn.compiled.defaults, 2)
    for names in [
        [],
        TRAINED["lidar_module.yaml"],
        list(values)[:1],
        list(values)[-1:],
    ]:
        chosen = {name: values[name] for name in names}
        assert torch.equal(fn.param_buffer(chosen), fn.compiled.param_buffer(chosen))


@needs_cuda
def test_opcheck() -> None:
    """torch.library.opcheck: schema, fake impl, autograd registration, AOT dispatch."""
    prog = CADProgram.load_from_yaml(FIXTURES / "loft_basic.yaml", device="cuda")
    fn = compiler.compile(prog)
    assert isinstance(fn, CompiledField)
    points = bounded_points(prog, "cuda", torch.float32)[:64].requires_grad_(True)
    params = fn.compiled.param_buffer(
        perturbed(fn.compiled.defaults, 2)
    ).requires_grad_(True)
    torch.library.opcheck(
        torch.ops.torchcad_compiler.eval.default, (points, params, fn.handle)
    )


@needs_cuda
def test_fallback_to_eager(monkeypatch: pytest.MonkeyPatch) -> None:
    """Frontend without rules: compile warns, runs eager TorchCAD, gradients still flow."""
    monkeypatch.setattr(frontend, "RULES", {})
    prog = CADProgram.load_from_yaml(FIXTURES / "loft_basic.yaml", device="cuda")
    with pytest.warns(UserWarning, match="using eager TorchCAD"):
        fn = compiler.compile(prog)
    assert isinstance(fn, EagerField)
    points = bounded_points(prog, "cuda", torch.float32)[:256]
    radius = torch.tensor([[1.1]], device="cuda", requires_grad=True)
    fields = fn(points, radius=radius)
    assert torch.equal(
        fields["None"], body_outputs(prog, points, {"radius": radius.detach()})["None"]
    )
    fields["None"].sum().backward()
    assert radius.grad is not None and radius.grad.abs().item() > 0


@needs_cuda
def test_failed_check_raises_at_next_call_or_check_now() -> None:
    """Checks run on the GPU without a sync; the eager error comes at the next call or check_now()."""
    prog = CADProgram.load_from_yaml(FIXTURES / "loft_basic.yaml", device="cuda")
    fn = compiler.compile(prog)
    assert isinstance(fn, CompiledField)
    points = torch.rand(100, 3, device="cuda")
    fn(
        points, height=torch.tensor([[0.0]], device="cuda")
    )  # min == max: fails, not raised yet
    with pytest.raises(ValueError, match="requires min != max"):
        fn.check_now()
    fn(points, height=torch.tensor([[0.0]], device="cuda"))
    with pytest.raises(ValueError, match="requires min != max"):
        fn(points)
    fn(points)
    fn.check_now()  # defaults are valid: no error


@needs_cuda
def test_hoist_keeps_bits(monkeypatch: pytest.MonkeyPatch) -> None:
    """eval and eval_vjp with the uniform prologue give the bits of the single kernel."""
    prog = CADProgram.load_from_yaml(FIXTURES / "lidar_module.yaml", device="cuda")
    fn = compiler.compile(prog)
    assert isinstance(fn, CompiledField)
    points = bounded_points(prog, "cuda", torch.float32)[:4096]
    params = fn.compiled.param_buffer(perturbed(fn.compiled.defaults, 3))
    entry = torch_ops._entries[fn.handle]
    assert runtime_cuda.split_tape(entry.tape) is not None
    assert runtime_cuda.split_tape(entry.vjp, cse=False) is not None
    seed = torch.rand(len(fn.output_names), 3, len(points), device="cuda")
    out = {}
    for hoist in (False, True):
        monkeypatch.setattr(
            runtime_cuda, "hoist_pays", lambda *args, hoist=hoist: hoist
        )
        out[hoist] = [
            torch.ops.torchcad_compiler.eval(points, params, fn.handle),
            *torch.ops.torchcad_compiler.eval_vjp(points, params, seed, fn.handle),
        ]
    assert all(torch.equal(a, b) for a, b in zip(out[False], out[True]))
