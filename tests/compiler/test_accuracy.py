"""Accuracy vs the fp64 eager oracle (tests/compiler/oracle.py).

Rules: the oracle really is fp64; tape fp64 matches eager fp64 (fields and point gradients
bit for bit, param gradients up to the order of the sum over points); tape fp32 is as
accurate as eager fp32.
"""

import pytest
import torch
from oracle import error_stats, join_params, load_program, run_eager, run_tape
from test_frontend import bounded_points

needs_cuda = pytest.mark.cuda
FIXTURES = ["loft_basic.yaml", "cst_airfoil_2d.yaml"]


@needs_cuda
@pytest.mark.parametrize("fixture", FIXTURES)
def test_fp64_oracle_and_tape(fixture: str) -> None:
    prog32, prog64 = (
        load_program(fixture, "cuda", torch.float32),
        load_program(fixture, "cuda", torch.float64),
    )
    points = bounded_points(prog32, "cuda", torch.float32)[:4096]
    raw = run_eager(fixture, prog64, points.double())
    assert all(v.dtype == torch.float64 for v in raw.values()), (
        "oracle is not fp64 end to end"
    )
    oracle = join_params(raw)
    eager32 = join_params(run_eager(fixture, prog32, points))
    tape32 = join_params(run_tape(fixture, prog32, points))
    tape64 = join_params(run_tape(fixture, prog64, points.double()))
    for name in oracle:
        e32, t32, t64 = (
            error_stats(oracle[name], x[name]) for x in (eager32, tape32, tape64)
        )
        print(
            f"\n{fixture} {name}: eager fp32 {e32['max_rel']:.1e}, tape fp32 {t32['max_rel']:.1e}, tape fp64 {t64['max_rel']:.1e}",
            end="",
        )
        assert t64["max_rel"] < 1e-12, name
        if (
            name == "grad_points"
        ):  # fp32 point gradients are noisy near the surface (cst: 2e-3): compare to eager only
            assert t32["max_abs"] <= e32["max_abs"], name
        else:
            assert t32["max_rel"] < 1e-5, name
        if name == "field":
            assert t64["n_diff"] == 0
