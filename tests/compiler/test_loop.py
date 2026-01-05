"""Loop instruction (torchcad/compiler/macros/loop.py): a cable as one loop over capsule segments vs eager TorchCAD and the unrolled tape.

"Same bits" here: torch.equal (-0 equals +0), plus a printed count of sign-of-zero differences.
"""

from collections.abc import Callable

import pytest
import torch
from capsule_loop import cable_points, loop_tape, make_cable, unrolled_tape
from slice_tree import diff_report
from torch import Tensor

from torchcad.compiler import interp
from torchcad.compiler.ad import reverse
from torchcad.compiler.backends.cuda import runtime as runtime_cuda
from torchcad.compiler.frontend import lower as frontend
from torchcad.compiler.ir import Tape

DTYPES = [torch.float32, torch.float64]
RUNS: dict[str, Callable[[Tape, Tensor, Tensor], dict[str, Tensor]]] = {
    "interp": interp.run,
    "cuda": runtime_cuda.run,
}
needs_cuda = pytest.mark.cuda
N_POINTS = 20_000
SEGMENTS = 64


def compare(label: str, ref: dict[str, Tensor], out: dict[str, Tensor]) -> list[str]:
    """Diff lines for outputs that are not equal; prints sign-of-zero differences too."""
    bad = []
    for name, value in ref.items():
        got = out[name].reshape(value.shape)
        zero_sign = (
            ((value == 0) & (got == 0) & (value.signbit() != got.signbit()))
            .sum()
            .item()
        )
        print(
            f"\n{diff_report(f'{label} {name}', value, got)}, sign-of-zero diffs {zero_sign}",
            end="",
        )
        if not torch.equal(value, got):
            bad.append(diff_report(f"{label} {name}", value, got))
    return bad


def eager_grads(cable, points: Tensor) -> dict[str, Tensor]:
    """Eager field and d field / d point, each [1, N]."""
    points = points.clone().requires_grad_(True)
    value = cable(points)
    value.sum().backward()
    assert points.grad is not None
    return {"f": value.detach()} | {
        f"grad_point{a}": points.grad[:, a].unsqueeze(0) for a in range(3)
    }


@needs_cuda
@pytest.mark.parametrize("dtype", DTYPES)
def test_loop_forward_matches_eager(dtype: torch.dtype) -> None:
    cable = make_cable(SEGMENTS, "cuda", dtype)
    points = cable_points(cable, N_POINTS, "cuda", dtype)
    params = torch.zeros(1, 0, device="cuda", dtype=dtype)
    ref = {"f": cable(points)}
    tapes = {
        "loop": loop_tape(cable),
        "unrolled": unrolled_tape(cable),
        "frontend": frontend.lower({"f": cable}, "cuda", dtype),
    }
    bad = []
    for tape_name, tape in tapes.items():
        for run_name, run in RUNS.items():
            bad += compare(
                f"{tape_name} {run_name} [{dtype}]", ref, run(tape, points, params)
            )
    assert not bad, "\n".join(bad)


@needs_cuda
@pytest.mark.parametrize("dtype", DTYPES)
def test_winner_cuda_matches_interp(dtype: torch.dtype) -> None:
    cable = make_cable(SEGMENTS, "cuda", dtype)
    points = cable_points(cable, N_POINTS, "cuda", dtype)
    params = torch.zeros(1, 0, device="cuda", dtype=dtype)
    tape = loop_tape(cable, with_winner=True)
    ref = interp.run(tape, points, params)
    assert not compare(
        f"winner cuda vs interp [{dtype}]", ref, runtime_cuda.run(tape, points, params)
    )
    winners = ref["winner"]
    assert (
        torch.equal(winners, winners.round())
        and winners.min() >= 0
        and winners.max() <= SEGMENTS - 1
    )


@needs_cuda
@pytest.mark.parametrize("dtype", DTYPES)
def test_loop_grad_matches_eager(dtype: torch.dtype) -> None:
    """Winner-only backward of the loop vs eager autograd (all segments) and vs the reverse of the unrolled tape.

    The frontend tape's reverse is not checked here: it adds the 3 adjoints of the broadcast h in
    another order than eager (see capsule_loop.capsule_body), so its point gradients differ by ~1 ulp.
    """
    cable = make_cable(SEGMENTS, "cuda", dtype)
    points = cable_points(cable, N_POINTS, "cuda", dtype)
    params = torch.zeros(1, 0, device="cuda", dtype=dtype)
    ref = eager_grads(cable, points)
    tapes = {
        "loop": reverse(loop_tape(cable), "f"),
        "unrolled": reverse(unrolled_tape(cable), "f"),
    }
    print(
        f"\ngrad tapes: loop {len(tapes['loop'].instrs)} instr, unrolled {len(tapes['unrolled'].instrs)} instr",
        end="",
    )
    bad = []
    for tape_name, tape in tapes.items():
        for run_name, run in RUNS.items():
            bad += compare(
                f"grad {tape_name} {run_name} [{dtype}]", ref, run(tape, points, params)
            )
    assert not bad, "\n".join(bad)
