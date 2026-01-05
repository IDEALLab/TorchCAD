"""Value checks on parameters that survive tracing.

A plain `if torch.any(bad): raise ValueError(...)` reads a tensor value in
Python. make_fx (and other tracers) cannot record that, so a tree whose params
are traced as inputs fails to trace. `check` is a torch custom op instead:
eager raises the same ValueError, and a trace records the op with its condition,
so a compiled backend can run the same check per design.

`warn_unless` is the same for warnings (torchcad::warn): eager warns, a trace
records the op.
"""

import os
import sys
import warnings

import torch
from torch import Tensor

from torchcad.utils.custom_ops import without_dynamo_guard


@torch.library.custom_op("torchcad::check", mutates_args=())
def _check_op(ok: Tensor, message: str, values: list[Tensor]) -> None:
    """Raise ValueError unless every element of ok is True.

    Args:
        ok: Bool tensor; the check passes if all elements are True.
        message: Error message; each "{}" is filled with values[i].tolist().
        values: Tensors shown in the message.
    """
    if not bool(ok.all()):
        raise ValueError(message.format(*(v.tolist() for v in values)))


@_check_op.register_fake
def _check_op_fake(ok: Tensor, message: str, values: list[Tensor]) -> None:
    """Shape-only version for fake-tensor tracing: nothing to check."""
    return


without_dynamo_guard(_check_op)


def check(ok: Tensor, message: str, values: list[Tensor] | None = None) -> None:
    """Raise ValueError(message) unless all of ok is True. Traceable (torchcad::check).

    Args:
        ok: Bool tensor; the check passes if all elements are True.
        message: Error message; each "{}" is filled with values[i].tolist().
        values: Tensors shown in the message, or None.

    Raises:
        ValueError: If any element of ok is False.
    """
    _check_op(ok, message, values or [])


# Frames inside torch (the custom op dispatch) and this module are skipped, so a
# warning points at the TorchCAD code that called warn_unless (or its caller).
_TORCH_DIR = os.path.dirname(torch.__file__) + os.sep
_THIS_FILE = os.path.abspath(__file__)


def _warn_at_caller(message: str, skip: tuple[str, ...]) -> None:
    """warnings.warn(message, UserWarning) located at the first frame outside skip.

    Like warnings.warn with skip_file_prefixes, which on Python 3.13.0 did not skip
    every prefix given (stacklevel counted by hand instead).

    Args:
        message: Warning message.
        skip: File path prefixes whose frames are skipped.
    """
    frame = sys._getframe(1)
    stacklevel = 2  # level 1 is this function, level 2 its caller
    while frame.f_back is not None and frame.f_code.co_filename.startswith(skip):
        frame = frame.f_back
        stacklevel += 1
    warnings.warn(message, UserWarning, stacklevel=stacklevel)


@torch.library.custom_op("torchcad::warn", mutates_args=())
def _warn_op(ok: Tensor, message: str, skip_file: str) -> None:
    """Warn (UserWarning) unless every element of ok is True.

    Args:
        ok: Bool tensor; no warning if all elements are True.
        message: Warning message.
        skip_file: Extra source file whose frames the warning location skips, or "".
    """
    if not bool(ok.all()):
        skip = (_TORCH_DIR, _THIS_FILE) + ((skip_file,) if skip_file else ())
        _warn_at_caller(message, skip)


@_warn_op.register_fake
def _warn_op_fake(ok: Tensor, message: str, skip_file: str) -> None:
    """Shape-only version for fake-tensor tracing: nothing to warn."""
    return


without_dynamo_guard(_warn_op)


def warn_unless(ok: Tensor, message: str, skip_file: str | None = None) -> None:
    """Warn (UserWarning) unless all of ok is True. Traceable (torchcad::warn).

    Args:
        ok: Bool tensor; no warning if all elements are True.
        message: Warning message.
        skip_file: Source file to skip when the warning picks its location
            (like stacklevel). Pass __file__ to point at your caller.
    """
    _warn_op(ok, message, os.path.abspath(skip_file) if skip_file else "")
