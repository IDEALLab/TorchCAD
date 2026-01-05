"""Register cap of CUDA forward kernels (runtime_cuda.REGISTER_CAP): only for kernels that call no template.

A capped kernel (__maxnreg__) cannot call a separately compiled template function that uses more registers:
nvJitLink rejects the link (coldplate3d on the templates path: glue capped at 128, a template at 255).
"""

import pytest
import torch
from fixture_files import FIXTURES

from torchcad import CADProgram
from torchcad.compiler import schedule
from torchcad.compiler.backends.cuda import runtime as runtime_cuda
from torchcad.compiler.passes import cse

needs_cuda = pytest.mark.cuda


@needs_cuda
def test_glue_that_calls_templates_is_not_capped(monkeypatch) -> None:
    from torchcad.compiler.program import compile_program
    from torchcad.compiler.templates import program as tprog

    prog = CADProgram.load_from_yaml(FIXTURES / "coldplate3d.yaml", device="cuda")
    glue = tprog.compile_program(prog, "cuda", torch.float32).lowered.tape
    assert any(ins.op == "call" for ins in glue.instrs)
    assert (
        schedule.max_live(schedule.schedule(cse(glue))) > runtime_cuda.REGISTER_CAP
    )  # it would be capped
    assert "__maxnreg__" not in runtime_cuda.forward_source(glue)
    # A kernel without template calls keeps the cap (a low cap here, so the fused coldplate tape is above it).
    monkeypatch.setattr(runtime_cuda, "REGISTER_CAP", 8)
    fused = compile_program(prog, "cuda", torch.float32).lowered.tape
    assert not any(ins.op == "call" for ins in fused.instrs)
    assert "__maxnreg__(8)" in runtime_cuda.forward_source(fused)


@needs_cuda
def test_coldplate_first_call_on_templates() -> None:
    """The default CUDA path (templates) links and runs; field and gradients are finite."""
    prog = CADProgram.load_from_yaml(FIXTURES / "coldplate3d.yaml", device="cuda")
    lo, hi = (
        torch.tensor(prog.xyz_min, device="cuda"),
        torch.tensor(prog.xyz_max, device="cuda"),
    )
    points = lo + (hi - lo) * torch.rand(
        2000, 3, device="cuda", generator=torch.Generator("cuda").manual_seed(0)
    )
    points.requires_grad_(True)
    out = prog(points)
    field = torch.stack([v[0] for v in out.values()]) if isinstance(out, dict) else out
    field.sum().backward()
    assert torch.isfinite(field).all()
    assert points.grad is not None and torch.isfinite(points.grad).all()
