"""Per-primitive templates (CUDA only): compile a new tree in well under a second.

Every leaf primitive (box, sphere, circle, bezier surface, CST airfoil, ...) is lowered once per
signature (signature.py) to a template: two relocatable device functions, forward and VJP, compiled
once per process (registry.py). A new tree traces only its glue (CSG ops, transforms, param math) with
a call per leaf (program.py), compiles the glue kernels and links them with the templates (backends/cuda/link.py).

This is the default compiled path of CADProgram.__call__ on CUDA (dispatch._template_field);
CADProgram.compile() swaps in the fused kernel of the tree (dispatch.compile_fused). Direct use:
templates.compile(prog) -> CompiledField, as torchcad.compiler.compile. Not supported (the fused path
runs instead): imported sub-programs, taps.
"""

from torchcad.compiler.templates import ops  # noqa: F401  (registers the call ops and the lowering rule)
from torchcad.compiler.templates.program import (
    clear_glue_caches,
    compile,
    compile_program,
)

__all__ = ["clear_glue_caches", "compile", "compile_program"]
