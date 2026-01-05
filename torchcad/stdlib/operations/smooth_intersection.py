"""Union operation."""

from typing import Any

from torch import Tensor

from torchcad.core import Shape
from torchcad.datum import merge_datums
from torchcad.loader import assert_at_least_2_shapes, loadable_shape
from torchcad.stdlib.operations.blend_union import (
    blend_union,
    deserialize_k,
    validate_positive,
)
from torchcad.stdlib.operations.inverse import inverse
from torchcad.stdlib.operations.plane_ops import _validate_same_plane

DATUM_POLICY = "merge"
"""Geometry isn't moved: merge child datum namespaces (identity map)."""


def check_shape_def(shape_def: dict[str, Any]) -> None:
    assert_at_least_2_shapes("smooth_intersection")(shape_def)
    k = shape_def.get("k")
    if k is None:
        raise ValueError(
            "smooth_intersection requires 'k' parameter for blend sharpness. Example: k: 10.0"
        )


@loadable_shape(
    check_shape_def=check_shape_def,
    deserialize_args={"k": deserialize_k},
)
def smooth_intersection(*shapes: Shape, k: float | Tensor) -> Shape:
    """
    Compute the smooth intersection of multiple shapes.

    Unlike standard intersection (hard max), smooth_intersection creates
    a rounded blend at the boundary. Has continuous gradients everywhere.

    Implemented as: inverse(blend_union(inverse(s1), inverse(s2), ..., kind="exp", k=k))

    Args:
        *shapes: Two or more Shape objects to combine
                 For 2D shapes, all must be in the same plane.
        k: Blend sharpness parameter (REQUIRED, must be > 0): a float or a [B, 1] tensor
           - Larger k -> sharper transition (approaches hard max)
           - Smaller k -> smoother/rounder blend
           - Typical range: 2.0 to 50.0

    Returns:
        Shape representing the smooth intersection of all inputs

    Raises:
        ValueError: If fewer than 2 shapes provided
        ValueError: If k is not positive
        ValueError: If batch sizes are incompatible
        ValueError: If 2D shapes have different planes
        TypeError: If k is neither a number nor a tensor

    Note:
        k=0 is equivalent to hard intersection (max) but is not differentiable
        at the boundaries where shapes meet. Use k > 0 for differentiability.

    Example:
        >>> s = sphere(radius=torch.tensor([[1.5]]), center=torch.tensor([[0., 0., 0.]]))
        >>> b = box(size=torch.tensor([[2., 2., 2.]]))
        >>> rounded_cube = smooth_intersection(s, b, k=10.0)
    """
    if len(shapes) < 2:
        raise ValueError(
            f"smooth_intersection requires at least 2 shapes, got {len(shapes)}"
        )

    # Validate 2D shapes have same plane
    _validate_same_plane(list(shapes), "smooth_intersection")

    validate_positive(k, list(shapes), "smooth_intersection", "intersection (max)", "k")

    # Merge datums from the ORIGINAL named shapes (the intermediate inverted
    # shapes are anonymous plumbing). Clear their datums so the inner
    # blend_union/inverse merges don't trip on unnamed datum-carrying shapes.
    merged = merge_datums(list(shapes))

    # smooth_max(a, b) = -smooth_min(-a, -b)
    inverted_shapes = [inverse(s) for s in shapes]
    for inv in inverted_shapes:
        inv.datums = {}
    smooth_min_result = blend_union(*inverted_shapes, kind="exp", k=k)
    result = inverse(smooth_min_result)
    result.datums = merged
    return result
