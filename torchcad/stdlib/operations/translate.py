from torch import Tensor

from torchcad.core import Shape, TapInfo
from torchcad.datum import transform_datums
from torchcad.frames import Affine, identity
from torchcad.loader import loadable_shape
from torchcad.stdlib.operations.coordinates import PLANE_PERPENDICULAR_AXIS
from torchcad.utils import get_batch_size, validate_tensor
from torchcad.utils.checks import check

DATUM_POLICY = "propagate"
"""Datums ride along: origin shifts by +offset, direction is unchanged."""


@loadable_shape()
def translate(shape: Shape, offset: Tensor) -> Shape:
    """
    Translate (move) a shape by an offset vector.

    SDF formula: sdf(p - offset)

    Args:
        shape: Shape to translate
        offset: [B, 3] tensor - translation vector - REQUIRED
                For 2D shapes, must be in-plane (perpendicular component = 0):
                - XY plane -> offset[:, 2] (Z) must be 0
                - XZ plane -> offset[:, 1] (Y) must be 0
                - YZ plane -> offset[:, 0] (X) must be 0

    Returns:
        Translated Shape

    Example:
        >>> s = sphere(
        ...     radius=torch.tensor([[1.0]]),
        ...     center=torch.tensor([[0., 0., 0.]])
        ... )
        >>> moved = translate(s, torch.tensor([[2., 0., 0.]]))  # Move 2 units along X
    """
    # Strict tensor validation
    offset_t = validate_tensor(offset, vec_size=3, name="offset")  # [B, 3]

    # Validate 2D shape translation (must be in-plane)
    _validate_2d_translation(shape, offset_t)

    # Get batch size (strict - all must match)
    batch_size = get_batch_size(shape, offset_t, names=["shape", "offset"])

    def sdf_fn(p: Tensor) -> Tensor:
        """Evaluate translated shape: [B, N, 3] -> [B, N]"""
        off_exp = offset_t.unsqueeze(1)  # [B, 1, 3]
        translated = p - off_exp  # [B, N, 3]

        return shape(translated)  # [B, N]

    # Push datums up the tree: forward map is +offset (point) / identity (vec).
    result_datums = transform_datums(
        shape.datums,
        lambda origin: origin + offset_t,
        lambda direction: direction,
    )

    # Preserve plane attribute for 2D shapes
    result = Shape(
        sdf_fn,
        batch_size=batch_size,
        plane=shape.plane,
        device=offset_t.device,
        datums=result_datums,
    )
    result.tap_info = TapInfo(similarity=True)
    result.point_map = lambda: Affine(
        identity(len(offset_t), offset_t).matrix, -offset_t
    )  # p - offset
    return result


def _validate_2d_translation(shape: "Shape", offset: Tensor) -> None:
    """
    Validate that a 2D shape is translated only within its plane.

    Args:
        shape: Shape to validate
        offset: [B, 3] tensor offset (must already be validated)

    Raises:
        ValueError: If the offset has a non-zero component perpendicular to the plane.
    """
    if shape.plane is None:
        return  # 3D shape, no validation needed

    perp_axis = PLANE_PERPENDICULAR_AXIS[shape.plane]

    # Check all batch items have zero perpendicular component
    perp_values = offset[:, perp_axis.index].abs()
    check(
        ~(perp_values.max() > 1e-6),
        f"Cannot translate {shape.plane.upper()}-plane shape in {perp_axis.name.upper()} direction. "
        "2D shapes can only be translated within their plane.",
    )
