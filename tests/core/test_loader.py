"""Loader tests."""

from torch import Tensor

from torchcad import loader
from torchcad.core import Shape
from torchcad.stdlib.operations import shell, union
from torchcad.stdlib.operations.shell import ShellMode
from torchcad.stdlib.primitives import sphere


def test_shape_factory_args_from_signature_works_for_shell() -> None:
    args = loader.ShapeFactoryArgs.from_signature(shell)
    assert args == loader.ShapeFactoryArgs(
        positionals=(),
        var_positionals=(),
        kwargs=(("shape", Shape), ("thickness", float), ("mode", ShellMode)),
        optional=frozenset({"mode"}),
    )


def test_node_shema_from_signature_works_for_union() -> None:
    args = loader.ShapeFactoryArgs.from_signature(union)
    assert args == loader.ShapeFactoryArgs(
        var_positionals=(("shapes", Shape),), positionals=(), kwargs=()
    )


def test_node_shema_from_signature_works_for_sphere() -> None:
    args = loader.ShapeFactoryArgs.from_signature(sphere)
    assert args == loader.ShapeFactoryArgs(
        kwargs=(("radius", Tensor), ("center", Tensor)),
        positionals=(),
        var_positionals=(),
    )
