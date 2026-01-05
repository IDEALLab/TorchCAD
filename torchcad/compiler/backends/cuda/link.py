"""Relocatable CUDA code: NVRTC -rdc=true compiles and the nvJitLink link of relocatable cubins into one loadable cubin.

nvJitLink comes with the same CUDA toolkit as NVRTC (the nvidia pip package of torch's CUDA major version:
nvidia/cu13 for CUDA 13, nvidia/nvjitlink for CUDA 12; else the loader path). The driver's own linker
(cuLink*) can be older than NVRTC and rejects its relocatable cubins ("device kernel image is invalid").
Neither NVRTC nor nvJitLink needs a CUDA context, so both run in compile threads.

Without nvJitLink (link_problem() is not None) nothing is linked: dispatch uses the fused kernel instead of
templates, block kernels compile their parts as one module each, and the octree mesher compiles one module.
"""

import ctypes
from functools import cache
from pathlib import Path

import torch
from torch.cuda._utils import _get_gpu_rtc_compatible_flags, _get_gpu_rtc_library

NVJITLINK_INPUT_CUBIN = 1


def _pip_library_dirs(major: str) -> list[Path]:
    """Library directories of the nvidia pip packages that can hold libnvJitLink of this CUDA major version."""
    try:
        import nvidia  # namespace package of the nvidia-* wheels
    except ImportError:
        return []
    return [
        d
        for root in map(Path, nvidia.__path__)
        for d in (root / f"cu{major}" / "lib", root / "nvjitlink" / "lib")
    ]


@cache
def _nvjitlink() -> ctypes.CDLL:
    """libnvJitLink of torch's CUDA major version: from the nvidia pip packages, else from the loader path.

    Raises:
        OSError: torch has no CUDA, or the library is not found.
    """
    if torch.version.cuda is None:
        raise OSError("torch is built without CUDA")
    major = torch.version.cuda.split(".")[0]
    name = f"libnvJitLink.so.{major}"
    for directory in _pip_library_dirs(major):
        if (directory / name).exists():
            return ctypes.CDLL(str(directory / name))
    return ctypes.CDLL(name)


@cache
def link_problem() -> str | None:
    """Why relocatable cubins cannot be linked here (no nvJitLink of torch's CUDA version), or None if they can.

    Returns:
        Reason, or None.
    """
    try:
        _nvjitlink()
    except OSError as e:
        return f"nvJitLink not found ({e})"
    return None


@cache
def _include_options() -> tuple[str, ...]:
    """The -I options torch's NVRTC wrapper passes (the CUDA headers)."""
    from torch.utils.cpp_extension import include_paths

    return tuple(f"-I{p}" for p in include_paths("cuda"))


def compile_relocatable(source: str, capability: str, options: list[str]) -> bytes:
    """NVRTC -rdc=true compile of a source without a kernel name (device functions, kernels or both).

    The options are those of torch's _nvrtc_compile (architecture, CUDA headers, options, torch's flags),
    so the code is the same as from runtime_cuda.

    Args:
        source: Full CUDA source (with the scalar_t typedef).
        capability: Compute capability, e.g. "89".
        options: More NVRTC options (e.g. --fmad=false); -rdc=true is added.

    Returns:
        Relocatable cubin.
    """
    lib = _get_gpu_rtc_library()
    opts = [
        f"--gpu-architecture=sm_{capability}",
        *_include_options(),
        *options,
        "-rdc=true",
        *_get_gpu_rtc_compatible_flags(),
    ]
    array = (ctypes.c_char_p * len(opts))(*[o.encode() for o in opts])
    prog = ctypes.c_void_p()
    if (
        lib.nvrtcCreateProgram(
            ctypes.byref(prog), source.encode(), b"relocatable.cu", 0, None, None
        )
        != 0
    ):
        raise RuntimeError("nvrtcCreateProgram failed")
    try:
        if lib.nvrtcCompileProgram(prog, len(opts), array) != 0:
            size = ctypes.c_size_t()
            lib.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
            log = ctypes.create_string_buffer(size.value)
            lib.nvrtcGetProgramLog(prog, log)
            raise RuntimeError(
                f"Kernel compilation failed:\n{log.value.decode(errors='replace')}"
            )
        size = ctypes.c_size_t()
        lib.nvrtcGetCUBINSize(prog, ctypes.byref(size))
        image = ctypes.create_string_buffer(size.value)
        lib.nvrtcGetCUBIN(prog, image)
        return image.raw
    finally:
        lib.nvrtcDestroyProgram(ctypes.byref(prog))


def _check(lib: ctypes.CDLL, handle: ctypes.c_void_p, result: int) -> None:
    """Raise with nvJitLink's error log on a nonzero result."""
    if result != 0:
        size = ctypes.c_size_t()
        lib.nvJitLinkGetErrorLogSize(handle, ctypes.byref(size))
        log = ctypes.create_string_buffer(size.value + 1)
        lib.nvJitLinkGetErrorLog(handle, log)
        raise RuntimeError(
            f"nvJitLink error {result}: {log.value.decode(errors='replace')}"
        )


def link(cubins: list[bytes], device: torch.device | None = None) -> bytes:
    """One cubin from relocatable cubins.

    Args:
        cubins: Relocatable cubins (NVRTC -rdc=true); together they define every function they call.
        device: Device whose architecture to link for (default: the current device).

    Returns:
        Linked cubin, ready for cuModuleLoadData.
    """
    props = torch.cuda.get_device_properties(
        device if device is not None else torch.cuda.current_device()
    )
    lib = _nvjitlink()
    handle = ctypes.c_void_p()
    options = (ctypes.c_char_p * 1)(f"-arch=sm_{props.major}{props.minor}".encode())
    _check(lib, handle, lib.nvJitLinkCreate(ctypes.byref(handle), 1, options))
    try:
        for i, cubin in enumerate(cubins):
            _check(
                lib,
                handle,
                lib.nvJitLinkAddData(
                    handle,
                    NVJITLINK_INPUT_CUBIN,
                    ctypes.c_char_p(cubin),
                    ctypes.c_size_t(len(cubin)),
                    f"part{i}".encode(),
                ),
            )
        _check(lib, handle, lib.nvJitLinkComplete(handle))
        size = ctypes.c_size_t()
        _check(lib, handle, lib.nvJitLinkGetLinkedCubinSize(handle, ctypes.byref(size)))
        image = ctypes.create_string_buffer(size.value)
        _check(lib, handle, lib.nvJitLinkGetLinkedCubin(handle, image))
        return image.raw
    finally:
        lib.nvJitLinkDestroy(ctypes.byref(handle))
