"""Blocked VJP (blocked_vjp) vs the full VJP tape on every backend.

Device: CUDA (the only compiled backend).
The blocked VJP gives the rows of the full VJP tape bit for bit, also with zero seeds (skipped
fields). Exception (torchcad/compiler/kernels/blocked_vjp.py): param rows of params whose derived values several
fields share, where several of them have a nonzero seed: close, not bit-identical.
"""

import functools
from functools import reduce

import pytest
import torch
from fixture_files import FIXTURES
from slice_tree import diff_report
from test_frontend import bounded_points
from test_program import perturbed
from test_torch_op import TRAINED

from torchcad.compiler import torch_ops
from torchcad.compiler.field import CompiledField
from torchcad.compiler.program import compile_program
from torchcad.program import CADProgram

DEVICES = [pytest.param("cuda", marks=pytest.mark.cuda)]
PROGRAMS = [
    "lidar_module.yaml",
    "roofpod-assembly/assembly_full.yaml",
    "loft_basic.yaml",
]
N_DESIGNS = 3


def rows(
    fn: CompiledField,
    points: torch.Tensor,
    params: torch.Tensor,
    seed: torch.Tensor,
    blocked: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> torch.Tensor:
    """vjp_rows with the blocked or the full VJP kernel."""
    return torch_ops.vjp_rows(points, params, seed, fn.handle, blocked=blocked)


def force_blocked(monkeypatch: pytest.MonkeyPatch, blocked: bool) -> None:
    """Make the autograd ops use the blocked (True) or the full (False) VJP and double backward."""
    monkeypatch.setattr(
        torch_ops, "vjp_rows", functools.partial(VJP_ROWS, blocked=blocked)
    )
    monkeypatch.setattr(
        torch_ops, "vjp_vjp_rows", functools.partial(VJP_VJP_ROWS, blocked=blocked)
    )


VJP_ROWS, VJP_VJP_ROWS = torch_ops.vjp_rows, torch_ops.vjp_vjp_rows


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("fixture", PROGRAMS)
@pytest.mark.parametrize("seeds", ["dense", "winner"])
def test_blocked_matches_full_vjp(
    fixture: str, device: str, seeds: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rows [3 + P, B, N] of the blocked VJP = rows of the full VJP tape, bit for bit.

    dense: a random nonzero seed per field. winner: seed 1 only for the body with the smallest
    field at each point (what autograd gives for a loss on min over bodies), 0 elsewhere.
    """
    prog = CADProgram.load_from_yaml(FIXTURES / fixture, device=device)
    fn = CompiledField(compile_program(prog, device, torch.float32), check=False)
    points = bounded_points(prog, device, torch.float32)[:8192]
    params = fn.compiled.param_buffer(perturbed(fn.compiled.defaults, N_DESIGNS))
    fields = torch.ops.torchcad_compiler.eval(points, params, fn.handle)
    if seeds == "dense":
        g = torch.Generator().manual_seed(0)
        seed = (torch.rand(fields.shape, generator=g) + 0.5).to(device)
    else:
        seed = torch.zeros_like(fields).scatter_(
            0, fields.argmin(dim=0, keepdim=True), 1.0
        )
    full = rows(fn, points, params, seed, False, monkeypatch)
    blocked = rows(fn, points, params, seed, True, monkeypatch)
    n_diff = int((full != blocked).sum())
    print(
        f"\n{fixture} {device} {seeds}: {len(fn.output_names)} fields, {params.shape[1]} params, "
        f"{n_diff} of {full.numel()} row values differ",
        end="",
    )
    assert torch.equal(full[:3], blocked[:3]), diff_report(
        f"{fixture} {device} {seeds} point rows", full[:3], blocked[:3]
    )
    if seeds == "winner":
        assert torch.equal(full, blocked), diff_report(
            f"{fixture} {device} {seeds}", full, blocked
        )
    elif params.shape[
        1
    ]:  # shared param-derived values: backward rule per field (see torchcad/compiler/kernels/blocked_vjp.py); as test_program
        atol = 1e-5 * full[3:].abs().max().item()
        assert torch.allclose(full[3:], blocked[3:], rtol=1e-5, atol=atol), diff_report(
            f"{fixture} {device} {seeds}", full, blocked
        )


@pytest.mark.parametrize("device", DEVICES)
def test_blocked_vjp_grads_through_compile(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """compiler.compile backward with the blocked and the full VJP: same point and param gradients."""
    prog = CADProgram.load_from_yaml(FIXTURES / "lidar_module.yaml", device=device)
    fn = CompiledField(compile_program(prog, device, torch.float32), check=False)
    points = bounded_points(prog, device, torch.float32)[:8192]
    values = perturbed(fn.compiled.defaults, N_DESIGNS)
    grads = {}
    for blocked in (False, True):
        force_blocked(monkeypatch, blocked)
        leaves = {name: v.clone().requires_grad_(True) for name, v in values.items()}
        pts = points.clone().requires_grad_(True)
        field = reduce(
            torch.minimum, list(fn(pts, **leaves).values())
        )  # the torch_ops kernels
        (field**2).mean().backward()
        grads[blocked] = [pts.grad] + [leaves[name].grad for name in values]
    assert all(torch.equal(a, b) for a, b in zip(grads[False], grads[True]))


# ---- blocked double backward (blocked_vjp.build_double): the backward of torchcad_compiler::eval_vjp ----


def double_rows(
    fn: CompiledField,
    points: torch.Tensor,
    params: torch.Tensor,
    seed: torch.Tensor,
    gg_points: torch.Tensor,
    gg_params: torch.Tensor,
    blocked: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> torch.Tensor:
    """vjp_vjp_rows with the blocked or the full double backward kernel."""
    return torch_ops.vjp_vjp_rows(
        points, params, seed, gg_points, gg_params, fn.handle, blocked=blocked
    )


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("fixture", PROGRAMS)
def test_blocked_double_matches_full(
    fixture: str, device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rows [3 + P + F, B, N] of the blocked double backward vs the full double backward tape: parity.

    Seeds: random v per field (every 7th point 0: no block may be skipped there), random w and u.
    The blocks add the point and param adjoints field by field, the full tape in tape order, so the
    rows are close, not bit-identical. |full - blocked| <= 1e-5 * (largest |value|
    of the row group) + 1e-5 |full|. NaN at the same values.
    """
    prog = CADProgram.load_from_yaml(FIXTURES / fixture, device=device)
    fn = CompiledField(compile_program(prog, device, torch.float32), check=False)
    points = bounded_points(prog, device, torch.float32)[:8192]
    params = fn.compiled.param_buffer(perturbed(fn.compiled.defaults, N_DESIGNS))
    (n_designs, n_params), n_fields = (
        params.shape,
        len(fn.output_names),
    )  # no params: one design
    g = torch.Generator().manual_seed(1)
    seed = torch.rand(n_fields, n_designs, len(points), generator=g) + 0.5
    seed[:, :, ::7] = 0
    gg_points = torch.randn(len(points), 3, generator=g)
    gg_params = torch.randn(n_designs, n_params, generator=g)
    seed, gg_points, gg_params = (x.to(device) for x in (seed, gg_points, gg_params))
    full = double_rows(
        fn, points, params, seed, gg_points, gg_params, False, monkeypatch
    )
    blocked = double_rows(
        fn, points, params, seed, gg_points, gg_params, True, monkeypatch
    )
    assert torch.equal(full.isnan(), blocked.isnan())
    full, blocked = full.nan_to_num(0), blocked.nan_to_num(0)
    bad = []
    for name, rows_ in (
        ("points", slice(0, 3)),
        ("params", slice(3, 3 + n_params)),
        ("seeds", slice(3 + n_params, None)),
    ):
        ref, out = full[rows_], blocked[rows_]
        if not ref.numel():
            continue
        n_diff = int((ref != out).sum())
        print(
            f"\n{fixture} {device} double {name}: {n_diff} of {ref.numel()} values differ, "
            f"max |diff| {(ref - out).abs().max().item():.2e}, max |value| {ref.abs().max().item():.2e}",
            end="",
        )
        if not torch.allclose(out, ref, rtol=1e-5, atol=1e-5 * ref.abs().max().item()):
            bad.append(diff_report(f"{fixture} {device} double {name}", ref, out))
    assert not bad, "\n".join(bad)


@pytest.mark.parametrize("device", DEVICES)  # Metal has no fp64
@pytest.mark.parametrize("blocked", [True, False])
def test_double_gradgradcheck(
    device: str, blocked: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Finite differences of the VJP kernel vs the double backward kernel through compiler.compile (loft_basic, fp64)."""
    force_blocked(monkeypatch, blocked)
    prog = CADProgram.load_from_yaml(FIXTURES / "loft_basic.yaml", device=device)
    fn = CompiledField(compile_program(prog, device, torch.float64), check=False)
    points = bounded_points(prog, device, torch.float64)[:16].requires_grad_(True)
    values = perturbed(fn.compiled.defaults, 2)
    names = TRAINED["loft_basic.yaml"]
    leaves = [values[name].clone().requires_grad_(True) for name in names]

    def stacked(pts: torch.Tensor, *params: torch.Tensor) -> torch.Tensor:
        return torch.stack(list(fn(pts, **dict(zip(names, params))).values()))

    assert torch.autograd.gradgradcheck(
        stacked, (points, *leaves), eps=1e-6, atol=1e-6, rtol=1e-5
    )


@pytest.mark.cuda
@pytest.mark.parametrize("double", [False, True])
def test_part_kernels_give_the_whole_kernel_bits(
    double: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A chained block kernel run as part kernels (compiled in parallel, launched in a row) gives the bits of the
    whole kernel: first order and double backward, dense seeds, with the prologue split."""
    from torchcad.compiler.backends.cuda import runtime as runtime_cuda
    from torchcad.compiler.kernels import blocked_vjp, blocks

    prog = CADProgram.load_from_yaml(FIXTURES / "lidar_module.yaml", device="cuda")
    compiled = compile_program(prog, "cuda", torch.float32)
    tape = compiled.lowered.tape
    kernel = (blocked_vjp.build_double if double else blocked_vjp.build)(tape)
    points = bounded_points(prog, "cuda", torch.float32)[:5000]
    g = torch.Generator(device="cuda").manual_seed(0)
    n_fields, n_params = len(tape.outputs), tape.n_params
    params = compiled.param_buffer(perturbed(compiled.defaults, N_DESIGNS))
    params = (
        torch.cat(
            [params, torch.randn(N_DESIGNS, n_params, device="cuda", generator=g)], 1
        )
        if double
        else params
    )
    extra: tuple[torch.Tensor, ...] = (
        torch.randn(n_fields, N_DESIGNS, len(points), device="cuda", generator=g),
    )
    extra += (
        (torch.randn(len(points), 3, device="cuda", generator=g),) if double else ()
    )
    monkeypatch.setattr(blocks, "MIN_PART_INSTRS", 1)
    monkeypatch.setattr(blocks, "_compiled", {})  # part kernels cached by earlier tests
    blocks.parts.cache_clear()
    split = blocks.parts(kernel, True, True)
    assert len(split) > 1
    whole = runtime_cuda.launch_buffer(
        blocks.compile(kernel, "cuda", torch.float32),
        kernel.n_out,
        points,
        blocks.main_params(kernel, params),
        extra_inputs=extra,
    )
    assert torch.equal(blocks.launch(kernel, points, params, extra), whole)
