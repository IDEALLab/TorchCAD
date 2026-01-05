import torch
from torch import Tensor

from torchcad.core import Shape, TapInfo
from torchcad.datum import transform_datums
from torchcad.frames import Affine, identity
from torchcad.loader import loadable_shape
from torchcad.stdlib.operations.coordinates import PLANE_PERPENDICULAR_AXIS
from torchcad.utils import get_batch_size, validate_tensor

DATUM_POLICY = "propagate"
"""Datums ride along: the perpendicular axis is reflected (involutory)."""


@loadable_shape()
def mirror(shape: Shape, plane: str, offset: Tensor | None = None) -> Shape:
    """
    Reflect shape across a plane. Returns reflected copy only (not merged).

    To get symmetric merged shape, use: union(original, mirror(original, plane))

    Args:
        shape: Shape to reflect
        plane: Mirror plane - 'xy', 'xz', or 'yz'
        offset: [1, 1] tensor - offset of mirror plane from origin (default: 0)
                (Only scalar offsets supported)

    Returns:
        Reflected Shape (at mirrored position)

    Example:
        >>> s = sphere(
        ...     radius=torch.tensor([[1.]]),
        ...     center=torch.tensor([[2., 0., 0.]])
        ... )
        >>> reflected = mirror(s, plane='yz', offset=torch.tensor([[0.]]))  # Now at [-2, 0, 0]
        >>> symmetric = union(s, reflected)  # Two spheres
    """
    if plane not in VALID_MIRROR_PLANES:
        raise ValueError(
            f"mirror() got invalid plane '{plane}'. Must be one of: {VALID_MIRROR_PLANES}"
        )

    # Validate offset is a tensor
    offset_t = validate_tensor(offset, vec_size=1, name="offset")  # [B, 1]

    # Get batch size (strict - all must match)
    batch_size = get_batch_size(shape, offset_t, names=["shape", "offset"])

    # Default offset to 0 (mirror through origin), on shape's device
    if offset is None:
        offset = torch.zeros(batch_size, 1, device=shape.device)

    axis_idx = PLANE_PERPENDICULAR_AXIS[plane].index

    def sdf_fn(p: Tensor) -> Tensor:
        """Evaluate mirrored shape: [B, N, 3] -> [B, N]"""
        p_reflected = p.expand(batch_size, -1, -1).clone()  # [B, N, 3]
        p_reflected[..., axis_idx] = 2 * offset_t - p_reflected[..., axis_idx]

        return shape(p_reflected)  # [B, N]

    def _point_map(origin: Tensor) -> Tensor:
        """Reflect the perpendicular axis: o[ax] <- 2*offset - o[ax]."""
        out = origin.clone()
        out[:, axis_idx] = 2 * offset_t.squeeze(-1) - out[:, axis_idx]
        return out

    def _vec_map(direction: Tensor) -> Tensor:
        """Reflect the perpendicular axis of a direction: d[ax] <- -d[ax]."""
        out = direction.clone()
        out[:, axis_idx] = -out[:, axis_idx]
        return out

    result_datums = transform_datums(shape.datums, _point_map, _vec_map)

    def point_map() -> Affine:
        """p[ax] <- 2 * offset - p[ax], the other axes unchanged."""
        base = identity(batch_size, offset_t)
        flip = torch.ones(3, dtype=offset_t.dtype, device=offset_t.device)
        flip[axis_idx] = -1.0
        shift = torch.zeros_like(base.offset)
        shift[:, axis_idx] = 2 * offset_t.squeeze(-1)
        return Affine(base.matrix * flip, shift)

    # Mirror preserves plane: reflection doesn't change which plane a 2D shape is in
    result = Shape(
        sdf_fn,
        batch_size=batch_size,
        plane=shape.plane,
        device=offset_t.device,
        datums=result_datums,
    )
    result.point_map = point_map
    result.tap_info = TapInfo(similarity=True)
    return result


VALID_MIRROR_PLANES = ("xy", "xz", "yz")
