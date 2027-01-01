"""Cold start guard: TorchCAD ops skip torch's lazy torch._dynamo import (utils.custom_ops.without_dynamo_guard).

The skip relies on torch internals (CustomOpDef._backend_fns, the __dynamo_disable cache of _disable_dynamo).
If a torch update changes them, without_dynamo_guard silently does nothing and every new process pays ~1 s again:
these tests fail instead.
"""

import subprocess
import sys

import pytest
from fixture_files import FIXTURES

DEVICES = [pytest.param("cuda", marks=pytest.mark.cuda)]

SCRIPT = """
import sys
import torch
from torchcad.program import CADProgram
prog = CADProgram.load_from_yaml({path!r}, device={device!r})
pts = (torch.rand(500, 3, generator=torch.Generator().manual_seed(0)) * 3 - 1.5).to({device!r}).requires_grad_(True)
out = prog(pts)
torch.autograd.grad(out.sum(), pts)
print("DYNAMO" if "torch._dynamo" in sys.modules else "CLEAN")
"""


@pytest.mark.parametrize("device", DEVICES)
def test_first_compiled_call_does_not_import_dynamo(device: str) -> None:
    """A new process: load, compiled forward and backward; torch._dynamo is never imported."""
    code = SCRIPT.format(path=str(FIXTURES / "taps_small.yaml"), device=device)
    run = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        check=False,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, run.stderr[-2000:]
    assert run.stdout.strip().splitlines()[-1] == "CLEAN"


def test_guard_marks_every_backend_kernel() -> None:
    """Each kernel of the guarded ops carries the __dynamo_disable mark (torch internals still as expected)."""
    from torchcad.compiler import torch_ops
    from torchcad.compiler.templates import ops as tpl_ops
    from torchcad.utils import checks, iteration, point_gradient
    from torchcad.utils.custom_ops import _DISABLED_ATTR

    for op in (
        torch_ops.eval_fields,
        torch_ops.eval_vjp,
        torch_ops.eval_vjp_vjp,
        tpl_ops.call,
        checks._check_op,
        checks._warn_op,
        iteration._iterate_begin,
        iteration._iterate_end,
        point_gradient.grad_begin,
        point_gradient.grad_end,
    ):
        fns = getattr(op, "_backend_fns", None)
        assert fns, f"{op}: torch no longer keeps _backend_fns"
        for kernel in fns.values():
            raw = getattr(kernel, "__wrapped__", None)
            assert raw is not None and getattr(raw, _DISABLED_ATTR, None) is raw, (
                f"{op}: kernel not marked"
            )


RENDER_THEN_DYNAMO = """
import sys
import torchcad  # preloads libtriton.so (utils.custom_ops) before anything renders
import pyvista as pv
p = pv.Plotter(off_screen=True)
p.add_mesh(pv.Sphere())
p.screenshot()  # without an NVIDIA driver: Mesa EGL loads its libLLVM-*.so with global symbols
p.close()
import torch._dynamo  # imports triton (libtriton.so has its own LLVM): segfaulted here without the preload
print("custom_ops" if "torchcad.utils.custom_ops" in sys.modules else "no custom_ops", "CLEAN")
"""


def test_render_then_late_dynamo_import_does_not_crash() -> None:
    """A render window (Mesa's LLVM on CPU-only machines), then the late torch._dynamo/triton import: no crash.

    Reproduces the CPU-suite segfault order (tests/aero plotter tests, then a double backward that imports
    torch._dynamo). On a GPU machine Mesa is not loaded and this passes either way.
    """
    pytest.importorskip("pyvista")
    run = subprocess.run(
        [sys.executable, "-c", RENDER_THEN_DYNAMO],
        capture_output=True,
        check=False,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, f"rc={run.returncode}\n{run.stderr[-3000:]}"
    assert run.stdout.strip().splitlines()[-1] == "custom_ops CLEAN"


def test_triton_preloaded_at_import() -> None:
    """With triton installed, importing TorchCAD loads libtriton.so early (RTLD_DEEPBIND) and imports no triton module."""
    from torchcad.utils import custom_ops

    if custom_ops.triton_library() is None:
        pytest.skip("triton not installed")
    code = (
        "import sys, torchcad; from torchcad.utils import custom_ops as c; "
        "print(c.TRITON_PRELOADED, 'triton' in sys.modules)"
    )
    run = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        check=False,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, run.stderr[-2000:]
    assert run.stdout.strip().splitlines()[-1] == "True False"
