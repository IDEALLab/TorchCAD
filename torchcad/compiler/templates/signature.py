"""Signature of a leaf shape: what its evaluation code is, without its float tensor values.

The walk goes through the leaf's sdf function: closures, default args, bound methods, and objects
(their __dict__) such as curves or workplanes. It collects
- the float tensors on the points' device that depend on the program's params, in walk order: the
  template's inputs (one tensor once);
- everything else into the signature: code locations, Python numbers, strings, flags, and the values
  of other tensors (constant ones, int or bool tensors, CPU tensors), which the template bakes in.
Two leaves with the same signature run the same ops on different input values, so they share one
compiled template. A face Shape the leaf holds (Shape.face, e.g. a box's top) is part of the leaf: it is walked
as an object. A leaf that holds any other Shape is not a leaf: NotALeaf.
"""

import functools
import types
from collections.abc import Callable

import torch
from torch import Tensor
from torch.utils._python_dispatch import _disable_current_modes

from torchcad.core import Shape


class NotALeaf(Exception):
    """The shape's code holds another Shape that is not a face (an operation, not a primitive)."""


def _contents(cell: types.CellType) -> object:
    """A closure cell's value (an unset cell: None)."""
    try:
        return cell.cell_contents
    except ValueError:
        return None


def walk(
    shape: Shape, device: torch.device, is_input: Callable[[Tensor], bool]
) -> tuple[tuple, list[Tensor]]:
    """(signature, input tensors) of a leaf shape. See the module docstring.

    Args:
        shape: Leaf shape.
        device: Device of the points (input tensors live there).
        is_input: Whether a float tensor is an input; the others are constants baked into the template
            (their values are part of the signature), as in the fused tape: consts keep constant folding
            and loop rolling (item tables of constant samples) in the template.

    Returns:
        Hashable signature and the input tensors in walk order.
    """
    inputs: list[Tensor] = []
    seen: dict[int, int] = {}
    keep: list[object] = []  # objects whose id is in seen stay alive during the walk

    def visit(obj: object) -> tuple:
        if isinstance(
            obj, (bool, int, float, str, type(None), torch.dtype, torch.device)
        ):
            return (type(obj).__name__, obj.hex() if isinstance(obj, float) else obj)
        if id(obj) in seen:
            return ("seen", seen[id(obj)])
        seen[id(obj)] = len(seen)
        keep.append(obj)
        if isinstance(obj, Shape) and (
            obj.tap_info is None or obj.tap_info.face is None
        ):
            raise NotALeaf(f"holds shape {obj.name!r}")
        if isinstance(obj, Tensor):
            if (
                obj.is_floating_point()
                and obj.device == device
                and obj.numel() > 0
                and is_input(obj)
            ):
                inputs.append(obj)
                return ("input", tuple(obj.shape), obj.dtype)
            with (
                _disable_current_modes()
            ):  # reading the values is no op of the traced program
                values = tuple(obj.detach().flatten().tolist())
            return ("tensor", tuple(obj.shape), obj.dtype, str(obj.device), values)
        if isinstance(obj, (list, tuple)):
            return (type(obj).__name__, tuple(visit(v) for v in obj))
        if isinstance(obj, dict):
            return ("dict", tuple((visit(k), visit(v)) for k, v in obj.items()))
        if isinstance(obj, types.FunctionType):
            cells = tuple(visit(_contents(c)) for c in obj.__closure__ or ())
            code = (
                obj.__code__
            )  # the bytecode too: functions made by eval (formula3d) share a location
            return (
                "function",
                code.co_filename,
                code.co_firstlineno,
                code.co_name,
                code.co_code,
                repr(code.co_consts),
                cells,
                visit(obj.__defaults__),
            )
        if isinstance(obj, functools.partial):
            return ("partial", visit(obj.func), visit(obj.args), visit(obj.keywords))
        if isinstance(obj, types.MethodType):
            return ("method", visit(obj.__func__), visit(obj.__self__))
        if (
            isinstance(obj, (types.ModuleType, type, types.BuiltinFunctionType))
            or callable(obj)
            and not hasattr(obj, "__dict__")
        ):
            return (
                "ref",
                getattr(obj, "__module__", None),
                getattr(obj, "__qualname__", repr(obj)),
            )
        if hasattr(obj, "__dict__"):
            items = sorted(vars(obj).items(), key=lambda item: item[0])
            return (
                "object",
                type(obj).__module__,
                type(obj).__qualname__,
                tuple((k, visit(v)) for k, v in items),
            )
        return ("other", repr(obj))

    signature = visit(shape.sdf_fn)
    return signature, inputs
