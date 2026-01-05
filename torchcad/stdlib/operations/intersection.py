"""Union operation."""

from functools import reduce

import torch
from torch import Tensor

from torchcad.core import Shape
from torchcad.datum import merge_datums
from torchcad.loader import assert_at_least_2_shapes, loadable_shape
from torchcad.stdlib.operations.plane_ops import _get_common_plane, _validate_same_plane
from torchcad.stdlib.operations.warning import _warn_neural_csg
from torchcad.utils import validate_batch_sizes

DATUM_POLICY = "merge"
"""Geometry isn't moved: merge child datum namespaces (identity map)."""


@loadable_shape(check_shape_def=assert_at_least_2_shapes("intersection"))
def intersection(*shapes: Shape) -> Shape:
    """
    Compute the intersection of multiple shapes.

    Intersection is the region that is inside ALL of the input shapes.
    SDF formula: max(sdf_a, sdf_b, ...)

    Args:
        *shapes: Two or more Shape objects to combine
                 For 2D shapes, all must be in the same plane.

    Returns:
        Shape representing the intersection of all inputs

    Raises:
        ValueError: If fewer than 2 shapes provided
        ValueError: If batch sizes are incompatible
        ValueError: If 2D shapes have different planes

    Example:
        >>> s = sphere(radius=torch.tensor([[1.5]]), center=torch.tensor([[0., 0., 0.]]))
        >>> b = box(size=torch.tensor([[2., 2., 2.]]))
        >>> rounded_cube = intersection(s, b)
    """
    if len(shapes) < 2:
        raise ValueError(f"intersection requires at least 2 shapes, got {len(shapes)}")

    # Warn if any neural shapes are involved
    _warn_neural_csg("intersection", list(shapes))

    # Validate 2D shapes have same plane
    _validate_same_plane(list(shapes), "intersection")

    batch_size = validate_batch_sizes(list(shapes), "intersection")

    def sdf_fn(p: Tensor) -> Tensor:
        # Evaluate all SDFs and take elementwise maximum
        sdfs = [shape(p) for shape in shapes]
        return reduce(torch.maximum, sdfs)

    # Preserve plane if all inputs have the same plane
    common_plane = _get_common_plane(list(shapes))
    return Shape(
        sdf_fn,
        batch_size=batch_size,
        plane=common_plane,
        device=shapes[0].device,
        datums=merge_datums(list(shapes)),
    )
