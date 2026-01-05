"""Union operation."""

from typing import Any

from torch import Tensor

from torchcad.core import Shape
from torchcad.datum import merge_datums
from torchcad.loader import loadable_shape
from torchcad.stdlib.operations.blend_union import (
    blend_union,
    deserialize_k,
    validate_positive,
)
from torchcad.stdlib.operations.inverse import inverse
from torchcad.stdlib.operations.plane_ops import _validate_same_plane
from torchcad.stdlib.operations.smooth_intersection import smooth_intersection

DATUM_POLICY = "merge"
"""Geometry isn't moved: merge ALL child datums (base + subtracted)."""


def check_shape_def(shape_def: dict[str, Any]) -> None:
    shapes = shape_def["shapes"]
    if len(shapes) < 2:
        raise ValueError(
            f"smooth_difference requires base shape + at least 1 to subtract. "
            f"Got {len(shapes)} shapes. Example: shapes: [base, hole]"
        )
    k = shape_def.get("k")
    if k is None:
        raise ValueError(
            "smooth_difference requires 'k' parameter for blend sharpness. Example: k: 8.0"
        )


@loadable_shape(
    check_shape_def=check_shape_def,
    deserialize_args={"k": deserialize_k},
    feed_positionals_from="shapes",
)
def smooth_difference(base: Shape, /, *to_subtract: Shape, k: float | Tensor) -> Shape:
    """
    Compute the smooth difference: base shape minus other shapes.

    Unlike standard difference (hard max with negation), smooth_difference
    creates rounded edges at the subtraction boundaries. Has continuous
    gradients everywhere.

    Implemented as: smooth_intersection(base, inverse(subtractor), k=k)
    For multiple subtractions, subtractors are first combined with blend_union.

    Note: Like standard difference, this is NOT symmetric.
    smooth_difference(a, b, k) != smooth_difference(b, a, k)

    Args:
        base: The base shape to subtract from
        *to_subtract: One or more shapes to subtract from the base
                      For 2D shapes, all must be in the same plane.
        k: Blend sharpness parameter (REQUIRED, must be > 0): a float or a [B, 1] tensor
           - Larger k -> sharper transition (approaches hard difference)
           - Smaller k -> smoother/rounder blend
           - Typical range: 2.0 to 50.0

    Returns:
        Shape representing base with all other shapes smoothly removed

    Raises:
        ValueError: If no shapes to subtract provided
        ValueError: If k is not positive
        ValueError: If batch sizes are incompatible
        ValueError: If 2D shapes have different planes
        TypeError: If k is neither a number nor a tensor

    Note:
        k=0 is equivalent to hard difference but is not differentiable
        at the boundaries. Use k > 0 for differentiability.

    Example:
        >>> cube = box(size=torch.tensor([[2., 2., 2.]]))
        >>> hole = sphere(radius=torch.tensor([[0.5]]), center=torch.tensor([[0., 0., 0.]]))
        >>> hollow = smooth_difference(cube, hole, k=8.0)
    """
    if len(to_subtract) < 1:
        raise ValueError(
            f"smooth_difference requires at least 1 shape to subtract, "
            f"got {len(to_subtract)}"
        )

    # Validate 2D shapes have same plane
    all_shapes = [base] + list(to_subtract)
    _validate_same_plane(all_shapes, "smooth_difference")

    validate_positive(k, all_shapes, "smooth_difference", "difference", "k")

    # Merge datums from ALL original named shapes (base + subtractors). The
    # subtractor/inverse intermediates are anonymous plumbing, so clear the
    # inverse's datums before it reaches smooth_intersection's merge.
    merged = merge_datums([base] + list(to_subtract))

    # For multiple subtractions, first blend_union the subtractors
    if len(to_subtract) == 1:
        subtractor = to_subtract[0]
    else:
        subtractor = blend_union(*to_subtract, kind="exp", k=k)

    # smooth_difference(base, sub) = smooth_intersection(base, inverse(sub))
    inv = inverse(subtractor)
    inv.datums = {}
    result = smooth_intersection(base, inv, k=k)
    result.datums = merged
    return result
