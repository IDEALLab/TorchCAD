"""Lowering skips graph nodes that no output or param check reads (lower._live_nodes) and puts each const at its
first use (lower.consts_at_first_use): same tape as lowering every node."""

from pathlib import Path

import pytest
import torch
from fixture_files import FIXTURES

from torchcad import CADProgram
from torchcad.compiler.frontend import lower
from torchcad.compiler.frontend.lower import lower_fn


def _both(monkeypatch, fn, params, device="cpu", dtype=torch.float64):
    out = []
    for value in (True, False):  # every node / skip dead ones
        monkeypatch.setattr(lower, "LOWER_DEAD", value)
        out.append(lower_fn(fn, params, device, dtype))
    return out


def _same(a, b) -> None:
    assert (
        a.tape.instrs == b.tape.instrs
        and a.tape.outputs == b.tape.outputs
        and a.param_slots == b.param_slots
    )


def test_dead_value_and_in_place_write_into_live_buffer(monkeypatch) -> None:
    """A dead value is skipped; a write into a live buffer through a view is kept (else buf[0, 0] would stay 0)."""

    def fn(points, params):
        r = params["r"]
        _dead = torch.cos(r) * 3.0 + 7.5  # no output reads it
        buf = torch.zeros(1, 2, dtype=points.dtype)
        view = buf[:, 0]
        view.copy_(r[:, 0] * 2.0)  # in-place into buf, which the output reads
        return {"f": (points[:, 0] * buf[0, 0] - 0.25).unsqueeze(0)}

    every, skip = _both(
        monkeypatch, fn, {"r": torch.tensor([[0.5]], dtype=torch.float64)}
    )
    _same(every, skip)
    assert any(
        ins.op == "param" for ins in skip.tape.instrs
    )  # the written param reaches the output


def test_consts_at_first_use_keeps_values() -> None:
    from torchcad.compiler import interp
    from torchcad.compiler.ir import TapeBuilder

    b = TapeBuilder()
    c1, c2 = b.const(2.0), b.const(3.0)
    x = b.point(0)
    y = b.emit("mul", x, c2)
    b.output("f", b.emit("add", y, c1))
    tape = b.build()
    moved = lower.consts_at_first_use(tape)
    assert [i.op for i in moved.instrs] == ["point", "const", "mul", "const", "add"]
    pts = torch.rand(10, 3, dtype=torch.float64)
    params = torch.zeros(1, 0, dtype=torch.float64)
    assert torch.equal(
        interp.run(tape, pts, params)["f"], interp.run(moved, pts, params)["f"]
    )


@pytest.mark.cuda
@pytest.mark.parametrize(
    "path",
    [
        FIXTURES / "stingray_uav.yaml",
        Path(__file__).parents[2] / "tests/programs/aero/yaml/bwb_cst.yaml",
    ],
)
def test_fixture_templates(monkeypatch, path) -> None:
    from torchcad.compiler.templates import program as tprog

    prog = CADProgram.load_from_yaml(path, device="cuda")
    out = []
    for value in (True, False):
        monkeypatch.setattr(lower, "LOWER_DEAD", value)
        out.append(tprog.compile_program(prog, "cuda", torch.float32).lowered)
    _same(*out)
