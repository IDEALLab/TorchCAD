"""Face fields that primitives and ops share: named child Shapes that taps record as faces."""

from torch import Tensor

from torchcad.core import Shape, TapInfo


def axis_plane(
    name: str,
    label: str,
    axis: int,
    sign: float | Tensor,
    offset: Tensor,
    batch_size: int | None,
    half: Tensor | None = None,
) -> Shape:
    """A face on a plane normal to a coordinate axis: sign * (p[axis] - offset) - half, > 0 outside.

    Box faces, rectangle edges, extrude and loft caps.

    Args:
        name: Node name ("top", "start", ...).
        label: Face label for taps ("flat"; a 2D edge: "straight").
        axis: Coordinate axis of the normal (0, 1, 2).
        sign: Outward side: 1.0 or -1.0, or a [B, 1] tensor of them (per design).
        offset: [B, 1] coordinate the distance is measured from.
        batch_size: B.
        half: [B, 1] distance of the plane from offset (a box: its half size), None: the plane is at offset.

    Returns:
        The face Shape.
    """

    def plane(p: Tensor) -> Tensor:
        distance = sign * (p[..., axis] - offset)
        return distance if half is None else distance - half

    return Shape(
        plane,
        batch_size=batch_size,
        device=offset.device,
        name=name,
        tap_info=TapInfo(
            face=label,
            axis_index=axis,
            outward=None if isinstance(sign, Tensor) else sign,
        ),
    )
