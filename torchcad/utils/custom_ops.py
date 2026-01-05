"""Custom ops without torch's lazy torch._dynamo import.

torch.library.custom_op wraps every kernel in torch._disable_dynamo. That wrapper imports
torch._dynamo on the first call of the op (about 1 s in a new process: dynamo, sympy, triton,
inductor and torch.distributed modules), so the first call of any TorchCAD op in a process paid
for it. TorchCAD ops never run inside a torch.compile frame, so the wrapper has no use here.

without_dynamo_guard(op) marks each kernel of the op as already wrapped: the wrapper then calls
the kernel directly and never imports torch._dynamo. The kernels and their results are unchanged.

Triton load order: torch._dynamo imports triton, whose native module (libtriton.so) carries its own
LLVM. If another LLVM was loaded into the process before it with global symbols - Mesa's
libLLVM-*.so, which a VTK/pyvista render window loads on a machine without an NVIDIA driver -
libtriton's static initializers bind to that LLVM's symbols and the process segfaults in the
dlopen. torch._dynamo is now imported late (first autograd double backward, torch.compile, ...),
often after a plot, so preload_triton() loads libtriton.so at import with RTLD_DEEPBIND: its own
LLVM symbols win whatever was loaded before or after (~0.04 s). The later `import triton` reuses the
loaded library.
"""

import ctypes
import importlib.util
import os
import sys

from torch._library.custom_ops import CustomOpDef

_DISABLED_ATTR = "__dynamo_disable"  # torch._compile._disable_dynamo caches the wrapped kernel under this name


def without_dynamo_guard(op: CustomOpDef) -> CustomOpDef:
    """Let the op's kernels skip torch's torch._dynamo.disable wrapper (see module docstring).

    Call it after all kernels of the op are registered (custom_op with device_types registers them).
    On a torch without this wrapper it changes nothing.

    Args:
        op: Op made by torch.library.custom_op.

    Returns:
        The same op.
    """
    for kernel in getattr(op, "_backend_fns", {}).values():
        raw = getattr(
            kernel, "__wrapped__", None
        )  # _disable_dynamo's wrapper is functools.wraps(raw)
        if raw is not None:
            setattr(raw, _DISABLED_ATTR, raw)
    return op


def triton_library() -> str | None:
    """Path of triton's native module (triton/_C/libtriton.so) without importing triton, or None."""
    try:
        spec = importlib.util.find_spec("triton")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    path = os.path.join(spec.submodule_search_locations[0], "_C", "libtriton.so")
    return path if os.path.isfile(path) else None


def preload_triton() -> bool:
    """Load libtriton.so with RTLD_DEEPBIND (Linux), unless triton is already imported (see module docstring).

    Returns:
        True if the library was loaded here.
    """
    if (
        sys.platform != "linux"
        or "triton" in sys.modules
        or not hasattr(os, "RTLD_DEEPBIND")
    ):
        return False
    path = triton_library()
    if path is None:
        return False
    try:
        ctypes.CDLL(path, mode=os.RTLD_LOCAL | os.RTLD_DEEPBIND)
    except OSError:
        return False
    return True


TRITON_PRELOADED = preload_triton()
