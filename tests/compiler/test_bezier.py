"""bezier_surface vs eager TorchCAD, unrolled and rolled, both input modes:
tests/programs/core/yaml/bezier_surface.yaml (control-net mode, 20 params) and bezier_surface_curves.yaml
(curve mode: two curves on workplanes, one rotated; 7 params).

Rolled: the argmin seed passes (2 candidates each) of the 16x16 grid and of the 4 edges (16 samples) become loops
(loop_detect),
the 4 Gauss-Newton steps and the 4 x 4 edge Newton steps become iterate loops
(iterate_detect). The steps are on eager's autograd tape, so the gradient tape
reverses them (iterate_grad, stored carries): eager's unrolled gradient.

Rule: forward and gradients bit-identical to eager; rolled == unrolled bit for bit.
bmm runs in cuBLAS; the tape copies its fma chain (torchcad/compiler/contract.py). For batched calls
(B >= 2) cuBLAS uses that chain only with M >= 64 rows, in fp32 and fp64; with B = 1 it uses it in fp64 only.
So the tests run many points, and the fp32 tests 4 designs. test_bezier_fp32_one_design measures the
parity case.
"""

from collections.abc import Callable, Iterator

import fixture_files
import pytest
import torch
from slice_tree import diff_report
from torch import Tensor

from torchcad.compiler import interp
from torchcad.compiler.ad import reverse
from torchcad.compiler.backends.cuda import runtime as runtime_cuda
from torchcad.compiler.frontend import iterate_detect, loop_detect
from torchcad.compiler.frontend.lower import Lowered, lower_fn
from torchcad.compiler.ir import Tape
from torchcad.compiler.program import body_outputs, numeric_params
from torchcad.program import CADProgram

FIXTURES = {
    mode: fixture_files.FIXTURES / f"bezier_surface{suffix}.yaml"
    for mode, suffix in (("net", ""), ("curves", "_curves"))
}
needs_cuda = pytest.mark.cuda
RUNS: dict[str, Callable[[Tape, Tensor, Tensor], dict[str, Tensor]]] = {
    "interp": interp.run,
    "cuda": runtime_cuda.run,
}
N_DESIGNS = 4


@pytest.fixture
def fp64() -> Iterator[None]:
    """Default dtype fp64 while the test runs: TorchCAD makes literals and seed grids in the default dtype."""
    saved = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(saved)


def count(tape: Tape, op: str) -> int:
    """Number of instructions with this op."""
    return sum(ins.op == op for ins in tape.instrs)


def program(mode: str, dtype: torch.dtype) -> tuple[CADProgram, dict[str, Tensor]]:
    """The patch program of a fixture and its numeric params ([1, 1] each)."""
    prog = CADProgram.load_from_yaml(FIXTURES[mode], device="cuda")
    return prog, numeric_params(prog, "cuda", dtype)


def field_fn(prog: CADProgram):
    """fn(points, params) -> {"field": patch SDF} for lower_fn."""
    return lambda points, values: {"field": body_outputs(prog, points, values)["None"]}


def lower_both(
    prog: CADProgram, defaults: dict[str, Tensor], dtype: torch.dtype
) -> tuple[Lowered, Lowered]:
    """(rolled, unrolled) lowerings; unrolled = no loops and no iterate."""
    rolled = lower_fn(field_fn(prog), defaults, "cuda", dtype)
    with loop_detect.unrolled(), iterate_detect.unrolled():
        unrolled = lower_fn(field_fn(prog), defaults, "cuda", dtype)
    return rolled, unrolled


def sample_points(prog: CADProgram, n: int, dtype: torch.dtype) -> Tensor:
    """n points: half random in the bounds box, half within the patch's height band (|z| < 0.6)."""
    bounds = prog.config["bounds"]
    lo = torch.tensor([bounds[a][0] for a in "xyz"], dtype=torch.float64)
    hi = torch.tensor([bounds[a][1] for a in "xyz"], dtype=torch.float64)
    points = lo + (hi - lo) * torch.rand(
        n, 3, generator=torch.Generator().manual_seed(0), dtype=torch.float64
    )
    points[n // 2 :, 2] *= 0.3
    return points.to("cuda", dtype)


def perturbed(defaults: dict[str, Tensor], n: int) -> dict[str, Tensor]:
    """n designs: the defaults plus random changes of 0.05 (cm, bulge, degree)."""
    g = torch.Generator().manual_seed(1)
    return {
        k: v.expand(n, -1)
        + 0.05 * torch.randn(n, v.shape[1], generator=g, dtype=torch.float64).to(v)
        for k, v in defaults.items()
    }


def buffer(lowered: Lowered, values: dict[str, Tensor]) -> Tensor:
    """[B, P] param buffer in slot order."""
    return torch.cat([values[name] for name in lowered.param_slots], dim=1)


def by_name(lowered: Lowered, out: dict[str, Tensor]) -> dict[str, Tensor]:
    """Rename grad_param{slot} to the param name (one slot per param here)."""
    renamed = {k: v for k, v in out.items() if not k.startswith("grad_param")}
    for name, slots in lowered.param_slots.items():
        renamed[name] = out[f"grad_param{slots[0]}"]
    return renamed


def eager_rows(
    prog: CADProgram, points: Tensor, values: dict[str, Tensor]
) -> dict[str, Tensor]:
    """Eager field and gradients with design m at point m.

    One batched call of all designs at all points, of which only the pairs (m, m) are used: with fewer than 64
    points per design, cuBLAS sums in another order than the tape (see the module docstring).
    """
    leaves = {k: v.clone().requires_grad_(True) for k, v in values.items()}
    query = points.expand(points.shape[0], -1, -1).clone().requires_grad_(True)
    f = body_outputs(prog, query, leaves)["None"].diagonal()
    f.sum().backward()
    assert query.grad is not None
    rows = {"field": f.detach()}
    for a in range(3):
        rows[f"grad_point{a}"] = query.grad[..., a].diagonal()
    for k, leaf in leaves.items():
        assert leaf.grad is not None
        rows[k] = leaf.grad[:, 0]
    return rows


def eager_designs(
    prog: CADProgram, points: Tensor, values: dict[str, Tensor], n_param_rows: int
) -> dict[str, Tensor]:
    """Eager, all designs in one batched call: field and d/d point [B, N]; d/d params [B, n_param_rows] (one-hot backward per point)."""
    n_designs = next(iter(values.values())).shape[0]
    leaves = {k: v.clone().requires_grad_(True) for k, v in values.items()}
    query = points.expand(n_designs, -1, -1).clone().requires_grad_(True)
    f = body_outputs(prog, query, leaves)["None"]
    (grad_query,) = torch.autograd.grad(f.sum(), query, retain_graph=True)
    out = {"field": f.detach()} | {
        f"grad_point{a}": grad_query[..., a] for a in range(3)
    }
    rows = {
        k: torch.zeros(n_designs, n_param_rows, dtype=f.dtype, device=f.device)
        for k in leaves
    }
    for d in range(n_designs):
        for m in range(n_param_rows):
            one_hot = torch.zeros_like(f)
            one_hot[d, m] = 1
            grads = torch.autograd.grad(
                f, list(leaves.values()), one_hot, retain_graph=True
            )
            for k, g in zip(leaves, grads):
                rows[k][d, m] = g[d, 0]
    return out | rows


# Curve mode: gradients of these params are parity only: eager sums the gradient of r1, r2
# (broadcast over 4 x 3 net entries) and of the rotation (in-place writes into R) in orders the tape does not copy.
PARITY_ONLY = {"net": (), "curves": ("r1", "r2", "top_rotate")}


def compare(
    label: str,
    ref: dict[str, Tensor],
    out: dict[str, Tensor],
    parity_only: tuple[str, ...] = (),
) -> list[str]:
    """Diff reports of the outputs that are not bit-identical (keys of ref); parity_only keys only need to be within 4 ulp."""
    bad = []
    for k, value in ref.items():
        got = out[k][..., : value.shape[-1]]
        if k in parity_only:
            eps = torch.finfo(value.dtype).eps
            if torch.allclose(
                got, value, rtol=4 * eps, atol=4 * eps * float(value.abs().max())
            ):
                print(f"\n  parity: {diff_report(f'{label} {k}', value, got)}", end="")
                continue
        if not torch.equal(value, got):
            bad.append(diff_report(f"{label} {k}", value, got))
    return bad


@needs_cuda
@pytest.mark.parametrize("mode", FIXTURES)
def test_bezier_lowering(mode: str) -> None:
    """Rolled tape: 10 seed loops (16x16 grid, 4 edges; 2 candidates each) and 5 iterate loops (GN, 4 edges); unrolled: none."""
    prog, defaults = program(mode, torch.float32)
    rolled, unrolled = lower_both(prog, defaults, torch.float32)
    grad = reverse(rolled.tape, "field")
    print(
        f"\nbezier {mode}: rolled {len(rolled.tape.instrs)} instr, {count(rolled.tape, 'loop')} loops, {count(rolled.tape, 'iterate')} iterate, "
        f"grad {len(grad.instrs)} instr, {count(grad, 'iterate_grad')} iterate_grad; unrolled {len(unrolled.tape.instrs)} instr",
        end="",
    )
    assert count(rolled.tape, "loop") == 10 and count(rolled.tape, "iterate") == 5
    assert count(unrolled.tape, "loop") == 0 and count(unrolled.tape, "iterate") == 0
    assert count(grad, "iterate_grad") == 5, (
        "every Newton loop is on eager's autograd tape"
    )


@needs_cuda
@pytest.mark.parametrize("mode", FIXTURES)
def test_bezier_forward_fp64(mode: str, fp64) -> None:
    """Forward, one design, 20k points, fp64: rolled (interp, CUDA) and unrolled (interp) bit-identical to eager."""
    prog, defaults = program(mode, torch.float64)
    rolled, unrolled = lower_both(prog, defaults, torch.float64)
    points = sample_points(prog, 20_000, torch.float64)
    ref = {"field": body_outputs(prog, points, defaults)["None"]}
    bad = []
    for run_name, run in RUNS.items():
        bad += compare(
            f"rolled {run_name}",
            ref,
            run(rolled.tape, points, buffer(rolled, defaults)),
        )
    bad += compare(
        "unrolled interp",
        ref,
        interp.run(unrolled.tape, points, buffer(unrolled, defaults)),
    )
    assert not bad, "\n".join(bad)


@needs_cuda
@pytest.mark.parametrize("mode", FIXTURES)
def test_bezier_gradients_fp64(mode: str, fp64) -> None:
    """d field / d point and d field / d each param (one design per point), fp64, vs eager; rolled == unrolled."""
    prog, defaults = program(mode, torch.float64)
    rolled, unrolled = lower_both(prog, defaults, torch.float64)
    grad_r, grad_u = reverse(rolled.tape, "field"), reverse(unrolled.tape, "field")
    points = sample_points(prog, 128, torch.float64)
    values = perturbed(defaults, points.shape[0])
    ref = eager_rows(prog, points, values)
    out_u = by_name(
        unrolled,
        {
            k: v.diagonal()
            for k, v in interp.run(grad_u, points, buffer(unrolled, values)).items()
        },
    )
    bad = []
    for run_name, run in RUNS.items():
        out_r = by_name(
            rolled,
            {
                k: v.diagonal()
                for k, v in run(grad_r, points, buffer(rolled, values)).items()
            },
        )
        not_equal = [k for k in ref if not torch.equal(out_r[k], out_u[k])]
        assert not not_equal, f"{run_name}: rolled != unrolled for {not_equal}"
        bad += compare(run_name, ref, out_r, PARITY_ONLY[mode])
    print(
        f"\nbezier {mode} fp64 gradients: {len(ref)} outputs x 2 runs, {len(bad)} not bit-identical",
        end="",
    )
    assert not bad, "\n".join(bad)


@needs_cuda
@pytest.mark.parametrize("mode", FIXTURES)
def test_bezier_designs_fp32(mode: str) -> None:
    """4 designs (params mode), fp32, 2048 points: field and d/d point for all, d/d params for 32 points per design."""
    prog, defaults = program(mode, torch.float32)
    rolled, _ = lower_both(prog, defaults, torch.float32)
    grad = reverse(rolled.tape, "field")
    points = sample_points(prog, 2048, torch.float32)
    values = perturbed(defaults, N_DESIGNS)
    ref = eager_designs(prog, points, values, n_param_rows=32)
    bad = []
    for run_name, run in RUNS.items():
        bad += compare(
            f"designs {run_name}",
            ref,
            by_name(rolled, run(grad, points, buffer(rolled, values))),
            PARITY_ONLY[mode],
        )
    assert not bad, "\n".join(bad)


@needs_cuda
def test_bezier_fp32_one_design() -> None:
    """Parity case: one design in fp32. Eager's cuBLAS bmm then sums without fma (M = 7 .. 20000), the tape with fma.

    Reports the deviation; asserts that few points (< 1 %) move by more than 1e-4 (a near-tie in a seed or
    line-search compare that flips, so the solve ends in another basin or step).
    """
    prog, defaults = program("net", torch.float32)
    rolled, _ = lower_both(prog, defaults, torch.float32)
    points = sample_points(prog, 20_000, torch.float32)
    ref = body_outputs(prog, points, defaults)["None"]
    out = runtime_cuda.run(rolled.tape, points, buffer(rolled, defaults))["field"]
    err = (out - ref).abs()
    print(
        f"\n{diff_report('bezier fp32 one design (parity)', ref, out)}; > 1e-4: {int((err > 1e-4).sum())}",
        end="",
    )
    assert float((err > 1e-4).float().mean()) < 1e-2
