"""Shell operation."""

from enum import Enum, auto
from typing import Self

import torch
from torch import Tensor

from torchcad.core import Shape
from torchcad.datum import reject_solid_bound_datums
from torchcad.loader import loadable_shape
from torchcad.stdlib.operations.warning import _warn_neural_csg

DATUM_POLICY = "propagate"
"""Geometry doesn't move (only the SDF changes): copy datums unchanged.

Correct for Port (a port's location survives shelling) but NOT for
"solid-bound" datums like MassDatum -- the solid's mass distribution
changes, so a density/material/mass_properties declaration on the
pre-shell node must not silently ride through onto the shell. See
`reject_solid_bound_datums`, called below before datums are copied.
"""


class ShellMode(Enum):
    """Modi used by `shell`."""

    Inward = auto()
    """Preserve outer dimensions."""
    Outward = auto()
    """Preserve inner dimensions."""
    Symmetric = auto()
    """Centered on surface."""

    @classmethod
    def from_str(cls, val: str) -> Self:
        """Convert from a string."""
        return cls[val.capitalize()]


@loadable_shape(deserialize_args={"mode": ShellMode.from_str})
def shell(shape: Shape, thickness: float, mode: ShellMode = ShellMode.Inward) -> Shape:
    """
    Hollow out a solid bounded by a shape.

    The solid bounded by the original shape is hollowed out, such that for
    - `mode = ShellMode.Inward`, the resulting outer boundary is the original shape,
    - `mode = ShellMode.Outward`, the resulting inner boundary is the original shape,
    - `mode = ShellMode.Symmetric`, the original shape is centered between the resulting inner and outer boundaries.
    SDF formulae:
    - `mode = ShellMode.Inward`: max(sdf(p), -sdf(p) - thickness)
    - `mode = ShellMode.Outward`: max(sdf(p) - thickness, -sdf(p))
    - `mode = ShellMode.Symmetric`: |sdf(p)| - thickness / 2

    Args:
        shape: A Shape objects.
        thickness: Total wall thickness of the shell.
        mode: See `ShellMode`

    Returns:
        Shape representing the shell of the input shape

    Example:
        >>> b = box(size=torch.tensor([[2., 2., 2.]]))
        >>> s = shell(b, thickness=0.5, mode=ShellMode.Inward)
    """

    # Warn if any neural shapes are involved
    _warn_neural_csg("shell", [shape])

    # shell() changes the solid (mass distribution) even though it doesn't
    # move it -- a MassDatum (density/material/mass_properties) on `shape`
    # must not silently ride onto the shell result (see the DATUM_POLICY
    # docstring above).
    reject_solid_bound_datums(shape.datums, "shell")

    match mode:
        case ShellMode.Inward:

            def sdf_fn(p: Tensor) -> Tensor:
                """Evaluate SDF and take elementwise inward shell."""
                sdf = shape(p)
                return torch.maximum(sdf, -sdf - thickness)

        case ShellMode.Outward:

            def sdf_fn(p: Tensor) -> Tensor:
                # Evaluate SDF and take elementwise outward shell
                sdf = shape(p)
                return torch.maximum(sdf - thickness, -sdf)

        case ShellMode.Symmetric:

            def sdf_fn(p: Tensor) -> Tensor:
                # Evaluate SDF and take elementwise symmetric shell
                return torch.abs(shape(p)) - 0.5 * thickness

    return Shape(
        sdf_fn,
        batch_size=shape.batch_size,
        plane=shape.plane,
        device=shape.device,
        datums=dict(shape.datums),
    )
