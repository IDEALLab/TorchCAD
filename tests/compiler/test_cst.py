"""cst_airfoil_2d (tests/programs/aero/yaml/cst_airfoil_2d.yaml) vs eager TorchCAD, unrolled and rolled.

Rolled: the k argmin seed passes of each surface become loops (loop_detect) and the two 5-step Newton
solves become iterate loops (iterate_detect). Newton runs under no_grad in eager and its
result is detached: the tape gets detach from aten.alias, so no adjoint reaches the
iterate loops (envelope gradient, no iterate_grad).
Rule: forward and gradients bit-identical to eager; rolled == unrolled bit for bit.
"""

from collections.abc import Callable

import pytest
import torch
from fixture_files import FIXTURES
from slice_tree import diff_report
from test_frontend import bounded_points
from torch import Tensor

from torchcad.compiler import interp
from torchcad.compiler.ad import reverse
from torchcad.compiler.backends.cuda import runtime as runtime_cuda
from torchcad.compiler.frontend import iterate_detect, loop_detect
from torchcad.compiler.frontend.lower import Lowered, lower_fn
from torchcad.compiler.ir import Tape
from torchcad.compiler.program import body_outputs, numeric_params
from torchcad.program import CADProgram
from torchcad.stdlib.closest import N_CANDIDATES

FIXTURE = FIXTURES / "cst_airfoil_2d.yaml"
needs_cuda = pytest.mark.cuda
RUNS: dict[str, Callable[[Tape, Tensor, Tensor], dict[str, Tensor]]] = {
    "interp": interp.run,
    "cuda": runtime_cuda.run,
}


def count(tape: Tape, op: str) -> int:
    """Number of instructions with this op."""
    return sum(ins.op == op for ins in tape.instrs)


def program(device: str = "cuda") -> tuple[CADProgram, dict[str, Tensor]]:
    """The airfoil program and its numeric params ([1, K] each), on a device."""
    prog = CADProgram.load_from_yaml(FIXTURE, device=device)
    return prog, numeric_params(prog, device, torch.float32)


def field_fn(prog: CADProgram):
    """fn(points, params) -> {"field": airfoil SDF} for lower_fn."""
    return lambda points, values: {"field": body_outputs(prog, points, values)["None"]}


def lower_both(
    prog: CADProgram, defaults: dict[str, Tensor], device: str = "cuda"
) -> tuple[Lowered, Lowered]:
    """(rolled, unrolled) lowerings, traced on a device; unrolled = no loops and no iterate."""
    rolled = lower_fn(field_fn(prog), defaults, device, torch.float32)
    with loop_detect.unrolled(), iterate_detect.unrolled():
        unrolled = lower_fn(field_fn(prog), defaults, device, torch.float32)
    return rolled, unrolled


def sample_points(prog: CADProgram, n: int, device: str = "cuda") -> Tensor:
    """n points: half random in the bounds box, half within 2 cm of the chord plane z = 0 (near the surface)."""
    points = bounded_points(prog, device, torch.float32)[:n].clone()
    points[n // 2 :, 2] *= 0.2
    return points


def perturbed(defaults: dict[str, Tensor], n: int) -> dict[str, Tensor]:
    """n designs: the defaults with 2 % random relative changes."""
    g = torch.Generator().manual_seed(1)
    return {
        k: v.expand(n, -1) * (1 + 0.02 * torch.randn(n, v.shape[1], generator=g).to(v))
        for k, v in defaults.items()
    }


def eager_rows(
    prog: CADProgram, points: Tensor, values: dict[str, Tensor]
) -> dict[str, Tensor]:
    """Eager field and gradients with design m at point m (TorchCAD cannot batch the literal center)."""
    rows = []
    for m in range(points.shape[0]):
        leaves = {
            k: v[m : m + 1].clone().requires_grad_(True) for k, v in values.items()
        }
        point = points[m : m + 1].clone().requires_grad_(True)
        f = body_outputs(prog, point, leaves)["None"][0, 0]
        f.backward()
        assert point.grad is not None
        row = {"field": f.detach()} | {
            f"grad_point{a}": point.grad[0, a] for a in range(3)
        }
        for k, leaf in leaves.items():
            assert leaf.grad is not None
            row |= {f"{k}:{j}": leaf.grad[0, j] for j in range(leaf.shape[1])}
        rows.append(row)
    return {k: torch.stack([r[k] for r in rows]) for k in rows[0]}


def by_name(lowered: Lowered, out: dict[str, Tensor]) -> dict[str, Tensor]:
    """Rename grad_param{slot} to param:column, as in eager_rows."""
    renamed = {k: v for k, v in out.items() if not k.startswith("grad_param")}
    for name, slots in lowered.param_slots.items():
        renamed |= {
            f"{name}:{j}": out[f"grad_param{slot}"] for j, slot in enumerate(slots)
        }
    return renamed


@needs_cuda
def test_cst_forward() -> None:
    """Forward, one design, 20k points: rolled and unrolled tapes bit-identical to eager (interp and CUDA)."""
    prog, defaults = program()
    rolled, unrolled = lower_both(prog, defaults)
    tape_r, tape_u = rolled.tape, unrolled.tape
    print(
        f"\ncst forward: rolled {len(tape_r.instrs)} instr, {count(tape_r, 'loop')} loops, {count(tape_r, 'iterate')} iterate; "
        f"unrolled {len(tape_u.instrs)} instr",
        end="",
    )
    assert count(tape_r, "loop") == 2 * N_CANDIDATES and count(tape_r, "iterate") == 2
    assert count(tape_u, "loop") == 0 and count(tape_u, "iterate") == 0
    points = sample_points(prog, 20_000)
    params = torch.cat([defaults[name] for name in rolled.param_slots], dim=1)
    ref = body_outputs(prog, points, defaults)["None"]
    bad = []
    for label, tape in (("rolled", tape_r), ("unrolled", tape_u)):
        for run_name, run in RUNS.items():
            out = run(tape, points, params)["field"]
            if not torch.equal(ref, out):
                bad.append(diff_report(f"cst {label} {run_name}", ref, out))
    assert not bad, "\n".join(bad)


@needs_cuda
def test_cst_gradients() -> None:
    """d field / d point and d field / d params (one design per point) vs eager; rolled == unrolled."""
    prog, defaults = program()
    rolled, unrolled = lower_both(prog, defaults)
    grad_r, grad_u = reverse(rolled.tape, "field"), reverse(unrolled.tape, "field")
    assert count(grad_r, "iterate_grad") == 0, (
        "an adjoint reached the Newton loop: detach missing"
    )
    points = sample_points(prog, 256)
    values = perturbed(defaults, points.shape[0])
    params = torch.cat([values[name] for name in rolled.param_slots], dim=1)
    ref = eager_rows(prog, points, values)
    bad = []
    for run_name, run in RUNS.items():
        out_r = by_name(
            rolled, {k: v.diagonal() for k, v in run(grad_r, points, params).items()}
        )
        out_u = by_name(
            unrolled, {k: v.diagonal() for k, v in run(grad_u, points, params).items()}
        )
        not_equal = [k for k in ref if not torch.equal(out_r[k], out_u[k])]
        assert not not_equal, f"{run_name}: rolled != unrolled for {not_equal}"
        for k, value in ref.items():
            if not torch.equal(value, out_r[k]):
                bad.append(diff_report(f"cst {run_name} {k}", value, out_r[k]))
    print(
        f"\ncst gradients: {len(ref)} outputs x 2 runs, {len(bad)} not bit-identical",
        end="",
    )
    assert not bad, "\n".join(bad)
