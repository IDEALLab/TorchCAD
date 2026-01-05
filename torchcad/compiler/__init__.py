"""torchcad.compiler: compile a CADProgram to fused CUDA kernels (NVRTC); CPU and MPS run eager TorchCAD.

Pipeline: trace of the eager program (op recorder) -> scalar tape (frontend; loop instructions for repeated
loop items, iterate instructions for marked fixed_iterations loops) -> passes (CSE, uniform prologue) ->
emitters (one per backend) -> runtime. Reverse mode, forward
mode and double backward are tape transforms (ad); the tapes run as torch custom ops with autograd
(torch_ops). Results match eager TorchCAD bit for bit where practical (see the docs).

Entry points:
- CADProgram.__call__ / CADProgram.taps (dispatch): compiled by default, eager fallback.
- compile(prog, device, dtype, taps=...): a differentiable function points, **params -> fields.
"""

from torchcad.compiler.dispatch import BACKEND_ENV, BACKENDS, default_backend
from torchcad.compiler.field import CompiledField, EagerField, compile
from torchcad.compiler.taps import burial, margin, margin_taps, node_margins

__all__ = [
    "BACKEND_ENV",
    "BACKENDS",
    "CompiledField",
    "EagerField",
    "burial",
    "compile",
    "default_backend",
    "margin",
    "margin_taps",
    "node_margins",
]
