"""The op recorder (frontend/record.py) vs make_fx: the same lowered tape, check tape and param slots.

Covers solver loops (markers, autograd.grad inside the forward for CST), loops, taps, in-place writes,
constants and checks. CUDA programs on CUDA; the CPU trace (other reduction orders) on the CPU.
"""

import pytest
import torch
from fixture_files import FIXTURES
from torch.fx.experimental.proxy_tensor import make_fx

from torchcad import CADProgram
from torchcad.compiler.frontend import lower, record
from torchcad.compiler.frontend.lower import lower_fn
from torchcad.compiler.frontend.record import Trace
from torchcad.compiler.program import body_outputs, numeric_params
from torchcad.compiler.taps import node_program
from torchcad.utils.iteration import marked_iterations

PROGRAMS = [
    "lidar_module.yaml",
    "bezier_pods.yaml",
    "cst_airfoil_2d.yaml",
    "bezier_surface.yaml",
    "loft_basic.yaml",
    "taps_small.yaml",
    "coldplate3d.yaml",
    "roofpod-assembly/assembly_full.yaml",
]
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)]


def make_fx_trace(
    fn, params: dict[str, torch.Tensor], device: str, dtype: torch.dtype
) -> tuple[Trace, list[str]]:
    """lower.trace with make_fx instead of the recorder (the reference the recorder copies)."""
    names = list(params)
    output_names: list[str] = []

    def traced(points: torch.Tensor, *values: torch.Tensor) -> list[torch.Tensor]:
        outputs = fn(points, dict(zip(names, values)))
        output_names[:] = list(outputs)
        return list(outputs.values())

    points = torch.zeros(lower.N_TRACE, 3, device=device, dtype=dtype)
    with marked_iterations():
        module = make_fx(traced, tracing_mode="real")(points, *params.values())
    constants = {
        node.target: getattr(module, node.target)
        for node in module.graph.nodes
        if node.op == "get_attr"
    }
    return Trace(module.graph, constants), output_names


def lowered(
    prog: CADProgram, device: str, tracer: str, monkeypatch: pytest.MonkeyPatch
) -> lower.Lowered:
    """lower_fn of the program's bodies with one tracer."""
    if tracer == "make_fx":
        monkeypatch.setattr(lower, "trace", make_fx_trace)
    defaults = numeric_params(prog, device, torch.float32)
    out = lower_fn(
        lambda p, v: body_outputs(prog, p, v), defaults, device, torch.float32
    )
    monkeypatch.undo()
    return out


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("fixture", PROGRAMS)
def test_recorder_lowers_like_make_fx(
    fixture: str, device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    prog = CADProgram.load_from_yaml(FIXTURES / fixture, device=device)
    by_record, by_make_fx = (
        lowered(prog, device, tracer, monkeypatch) for tracer in ("record", "make_fx")
    )
    assert by_record.tape == by_make_fx.tape
    assert by_record.check_tape == by_make_fx.check_tape
    assert by_record.param_slots == by_make_fx.param_slots


def test_taps_trace_like_make_fx(monkeypatch: pytest.MonkeyPatch) -> None:
    """The taps trace (node_call_hook recorder inside the op recorder) gives the same tapes."""
    tapes = []
    for tracer in ("record", "make_fx"):
        if tracer == "make_fx":
            monkeypatch.setattr(lower, "trace", make_fx_trace)
        prog = CADProgram.load_from_yaml(FIXTURES / "taps_small.yaml")
        tapes.append(node_program(prog, "cpu", torch.float32).full.lowered.tape)
    assert tapes[0] == tapes[1]


def test_value_read_of_traced_tensor_raises() -> None:
    """Data-dependent Python control flow on a traced value cannot be recorded (as make_fx: an error)."""

    def fn(
        points: torch.Tensor, values: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        if bool(values["a"].sum() > 0):
            return {"f": points[:, 0].unsqueeze(0)}
        return {"f": points[:, 1].unsqueeze(0)}

    with pytest.raises(RuntimeError, match="data-dependent"):
        lower.trace(fn, {"a": torch.ones(1, 1)}, "cpu", torch.float32)


@pytest.mark.parametrize("device", DEVICES)
def test_new_constant_at_a_freed_written_address_is_constant(device: str) -> None:
    """A storage an in-place op wrote a param into, then freed: a new constant tensor that gets its address is still
    a constant (reads_inputs is keyed by storage address; a reused address made the tape depend on allocator state)."""
    seen = []

    def fn(points: torch.Tensor, param: torch.Tensor) -> list[torch.Tensor]:
        for _ in range(
            8
        ):  # the allocator hands a freed block of the same size right back (CUDA: always)
            scratch = torch.zeros(1, 8, device=device)
            scratch[:, 0] = param[
                :, 0
            ]  # input-dependent in-place write: scratch's storage reads inputs
            del scratch
            fresh = torch.zeros(
                1, 8, device=device
            )  # a constant, maybe at scratch's freed address
            seen.append(record.reads_inputs(fresh))
        return [points[:, 0].unsqueeze(0) + param]

    record.record(fn, torch.zeros(4, 3, device=device), torch.ones(1, 1, device=device))
    assert seen == [False] * 8


@pytest.mark.parametrize("device", DEVICES)
def test_write_into_an_empty_tensor_marks_no_other_empty_tensor(device: str) -> None:
    """Empty storages share address 0: an input-dependent write into one must not make every empty tensor
    input-dependent."""
    seen = []

    def fn(points: torch.Tensor, param: torch.Tensor) -> list[torch.Tensor]:
        empty = torch.zeros(1, 0, device=device)
        empty.copy_(param[:, :0] * 2.0)  # input-dependent in-place write of nothing
        other = torch.zeros(2, 0, device=device)
        seen.append(record.reads_inputs(other))
        return [points[:, 0].unsqueeze(0) + param]

    record.record(fn, torch.zeros(4, 3, device=device), torch.ones(1, 1, device=device))
    assert seen == [False]
