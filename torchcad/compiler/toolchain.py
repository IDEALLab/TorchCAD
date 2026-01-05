"""Toolchain checks: can this process compile kernels for a device?

- CUDA: NVRTC (bundled with torch) needs a CUDA header directory, because torch's NVRTC wrapper
  adds CUDA_HOME/include to every compile. If torch found no CUDA_HOME, the headers of the installed
  nvidia pip packages are used (nvidia/cu13 for CUDA 13, nvidia/cuda_runtime for CUDA 12).

CUDA is the only compiled backend: CPU and MPS run eager TorchCAD.
"""

import os
from functools import cache
from pathlib import Path

import torch


def _pip_cuda_home() -> Path | None:
    """CUDA header root from the installed nvidia pip packages, or None.

    Returns:
        A directory whose include/ has cuda_runtime.h.
    """
    try:
        import nvidia  # namespace package of the nvidia-* wheels
    except ImportError:
        return None
    for root in map(Path, nvidia.__path__):
        for candidate in [
            root / "cu13",
            root / "cuda_runtime",
            *sorted(root.iterdir()),
        ]:
            if (candidate / "include" / "cuda_runtime.h").exists():
                return candidate
    return None


@cache
def cuda_problem() -> str | None:
    """Why CUDA kernels cannot be compiled here, or None if they can.

    Sets torch.utils.cpp_extension.CUDA_HOME to the pip headers if torch found none.

    Returns:
        Reason, or None.
    """
    if not torch.cuda.is_available():
        return "CUDA is not available"
    from torch.cuda._utils import _get_gpu_rtc_library
    from torch.utils import cpp_extension

    try:
        _get_gpu_rtc_library()
    except Exception as e:
        return f"NVRTC library not found ({e})"
    home = cpp_extension.CUDA_HOME
    if home is None or not (Path(home) / "include").is_dir():
        found = _pip_cuda_home()
        if found is None:
            return "no CUDA headers for NVRTC (set CUDA_HOME, or install the nvidia CUDA runtime pip package)"
        cpp_extension.CUDA_HOME = str(found)
    return None


def problem(device: torch.device, dtype: torch.dtype) -> str | None:
    """Why this device and dtype have no compiled backend, or None if they have one.

    Args:
        device: Device of the points.
        dtype: Point dtype.

    Returns:
        Reason, or None.
    """
    if dtype not in (torch.float32, torch.float64):
        return f"dtype {dtype} (compiled kernels support float32 and float64)"
    if device.type == "cuda":
        return cuda_problem()
    return f"no compiled backend for device type {device.type!r} (compiled kernels are CUDA only; CPU and MPS run eager)"


def usable_cpus() -> int:
    """CPUs this process may use: os.process_cpu_count() (Python 3.13+), else the affinity set (Linux), else
    os.cpu_count() (macOS and Windows have no os.sched_getaffinity). Sizes the compile threads and the number
    of kernel parts and segments."""
    if hasattr(os, "process_cpu_count"):
        return os.process_cpu_count() or 1
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1
