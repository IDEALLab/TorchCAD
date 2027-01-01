import torch
from torch import Tensor

from torchcad.core import Shape, TapInfo
from torchcad.datum import transform_datums
from torchcad.frames import Affine, identity
from torchcad.loader import loadable_shape
from torchcad.stdlib.operations.coordinates import PLANE_PERPENDICULAR_AXIS
from torchcad.utils import get_batch_size, validate_tensor

DATUM_POLICY = "propagate"
"""Datums ride along: both origin and direction rotate by R(+theta)."""


@loadable_shape()
def rotate(
    shape: Shape,
    axis: str | None = None,
    angle: Tensor | None = None,
    rotation_vector: Tensor | None = None,
) -> Shape:
    """
    Rotate shape around an axis through the origin.

    Give either axis + angle, or rotation_vector (3D shapes only).
    Uses inverse rotation on query points (rotate points opposite direction,
    then evaluate original shape).

    Args:
        shape: Shape to rotate
        axis: Rotation axis - 'x', 'y', or 'z'
               For 2D shapes, must be the axis perpendicular to the plane:
               - XY plane -> axis='z'
               - XZ plane -> axis='y'
               - YZ plane -> axis='x'
        angle: [B, 1] tensor - rotation angle in DEGREES
        rotation_vector: [B, 3] tensor - direction = rotation axis, length = angle in DEGREES.
            Any 3D rotation with 3 numbers and no gimbal lock, e.g. for pose optimization.

    Returns:
        Rotated Shape

    Example:
        >>> b = box(size=torch.tensor([[2., 1., 1.]]))
        >>> rotated = rotate(b, axis='z', angle=torch.tensor([[45.]]))  # 45 degrees around Z
        >>> same = rotate(b, rotation_vector=torch.tensor([[0., 0., 45.]]))
    """
    if rotation_vector is not None:
        if axis is not None or angle is not None:
            raise ValueError(
                "rotate() got rotation_vector and axis/angle. Give one: rotation_vector, or axis + angle."
            )
        return _rotate_by_vector(shape, rotation_vector)
    if axis is None or angle is None:
        raise ValueError(
            "rotate() needs axis + angle, or rotation_vector. "
            "E.g. axis='z', angle=[[45.]], or rotation_vector=[[0., 0., 45.]]."
        )
    if axis not in VALID_ROTATE_AXES:
        raise ValueError(
            f"rotate() got invalid axis '{axis}'. Must be one of: {VALID_ROTATE_AXES}"
        )

    # Validate 2D shape rotation
    _validate_2d_rotation(shape, axis)

    # Validate angle is a tensor
    angle_t = validate_tensor(angle, vec_size=1, name="angle")  # [B, 1]

    # Get batch size (strict - all must match)
    batch_size = get_batch_size(shape, angle_t, names=["shape", "angle"])

    # cos/sin of the (inverse and forward) rotation angle are recomputed
    # FRESH inside each closure below, from `angle_t` directly -- NOT
    # precomputed once here and captured by reference. A one-time
    # precomputation would (a) go stale if `angle_t` is later mutated
    # in-place (e.g. a pose-optimization step) since the closures would keep
    # reading the ORIGINAL cos/sin values, and (b) tie every consumer of
    # this Shape (the SDF path, and MassDatum.resolve() -- see
    # torchcad.measure.moments) to the SAME autograd graph node, so a
    # second full `.backward()` through either consumer crashes ("Trying to
    # backward through the graph a second time") even with an unchanged
    # angle. Recomputing per call costs two cheap [B,1] trig evaluations
    # per SDF query / per resolve() call -- negligible next to the N-point
    # SDF evaluation itself -- and fixes both.

    def _rotate_forward(vec: Tensor) -> Tensor:
        """Apply R(+theta) about the origin to a [B, 3] point or direction."""
        angle_rad = angle_t * (torch.pi / 180.0)  # [B, 1]
        cos_pos = torch.cos(angle_rad).squeeze(-1)  # [B]
        sin_pos = torch.sin(angle_rad).squeeze(-1)  # [B]
        vx = vec[:, 0]  # [B]
        vy = vec[:, 1]
        vz = vec[:, 2]
        if axis == "x":
            rx, ry, rz = vx, cos_pos * vy - sin_pos * vz, sin_pos * vy + cos_pos * vz
        elif axis == "y":
            rx, ry, rz = cos_pos * vx + sin_pos * vz, vy, -sin_pos * vx + cos_pos * vz
        else:  # axis == "z"
            rx, ry, rz = cos_pos * vx - sin_pos * vy, sin_pos * vx + cos_pos * vy, vz
        return torch.stack([rx, ry, rz], dim=-1)

    def sdf_fn(p: Tensor) -> Tensor:
        """Evaluate rotated shape: [B, N, 3] -> [B, N]"""
        neg_angle_rad = -angle_t * (torch.pi / 180.0)  # [B, 1]
        cos_neg = torch.cos(neg_angle_rad)  # [B, 1]
        sin_neg = torch.sin(neg_angle_rad)  # [B, 1]

        x = p[..., 0]  # [B, N]
        y = p[..., 1]  # [B, N]
        z = p[..., 2]  # [B, N]

        # Apply rotation per axis (broadcasts [B,1] with [B,N])
        if axis == "x":
            xr, yr, zr = x, cos_neg * y - sin_neg * z, sin_neg * y + cos_neg * z
        elif axis == "y":
            xr, yr, zr = cos_neg * x + sin_neg * z, y, -sin_neg * x + cos_neg * z
        elif axis == "z":
            xr, yr, zr = cos_neg * x - sin_neg * y, sin_neg * x + cos_neg * y, z

        xr, yr, zr = torch.broadcast_tensors(xr, yr, zr)
        p_rotated = torch.stack([xr, yr, zr], dim=-1)  # [B, N, 3]

        return shape(p_rotated)  # [B, N]

    # Preserve plane if rotating around the perpendicular axis (stays in same plane)
    # e.g., rotating XY plane shape around Z keeps it in XY
    PERPENDICULAR_AXIS = {"xy": "z", "xz": "y", "yz": "x"}
    preserved_plane = None
    if shape.plane is not None and PERPENDICULAR_AXIS.get(shape.plane) == axis:
        preserved_plane = shape.plane

    # Rotation about the origin: same map for points and directions (no center).
    result_datums = transform_datums(shape.datums, _rotate_forward, _rotate_forward)

    def point_map() -> Affine:
        """p <- R(-angle) p = R^T p: the columns of R are the turned axes."""
        base = identity(batch_size, angle_t)
        forward = torch.stack(
            [_rotate_forward(base.matrix[:, i]) for i in range(3)], dim=-1
        )
        return Affine(forward.transpose(-1, -2), base.offset)

    result = Shape(
        sdf_fn,
        batch_size=batch_size,
        plane=preserved_plane,
        device=angle_t.device,
        datums=result_datums,
    )
    result.point_map = point_map
    result.tap_info = TapInfo(similarity=True, axis_index="xyz".index(axis))
    return result


def _rotate_by_vector(shape: Shape, rotation_vector: Tensor) -> Shape:
    """rotate() with a rotation vector: Rodrigues' formula, about the origin.

    Args:
        shape: 3D Shape to rotate.
        rotation_vector: [B, 3] tensor, direction = axis, length = angle in degrees.

    Returns:
        Rotated Shape.
    """
    if shape.plane is not None:
        raise ValueError(
            f"rotate() with rotation_vector needs a 3D shape, got a {shape.plane.upper()}-plane shape. "
            f"Use axis='{PLANE_PERPENDICULAR_AXIS[shape.plane].name}' + angle."
        )
    vector_t = validate_tensor(rotation_vector, vec_size=3, name="rotation_vector")
    batch_size = get_batch_size(shape, vector_t, names=["shape", "rotation_vector"])

    def turn(points: Tensor, sign: float) -> Tensor:
        """R(sign * vector) applied to points [B, ..., 3]. Recomputed per call, as above."""
        w = sign * vector_t * (torch.pi / 180.0)  # [B, 3] radians
        w = w.reshape(w.shape[0], *([1] * (points.dim() - 2)), 3)
        squared = (w * w).sum(-1, keepdim=True)  # theta^2
        nonzero = squared > 0
        theta = torch.sqrt(
            torch.where(nonzero, squared, 1.0)
        )  # safe: no sqrt'(0) in the graph
        half_sinc = torch.sin(theta / 2) / (theta / 2)
        sinc = torch.where(nonzero, torch.sin(theta) / theta, 1.0)  # sin(theta) / theta
        versine = torch.where(
            nonzero, half_sinc * half_sinc / 2, 0.5
        )  # (1 - cos theta) / theta^2, no cancellation
        # cross does not promote dtypes or broadcast like the other ops: do both first
        dtype = torch.promote_types(w.dtype, points.dtype)
        w_full, points_full = torch.broadcast_tensors(w.to(dtype), points.to(dtype))
        cross = torch.cross(w_full, points_full, dim=-1)
        along = (w * points).sum(-1, keepdim=True) * w
        cos = 1 - squared * versine  # cos theta, also 1 at theta = 0
        return points * cos + cross * sinc + along * versine

    def sdf_fn(p: Tensor) -> Tensor:
        """Evaluate rotated shape: [B, N, 3] -> [B, N]"""
        return shape(turn(p, -1.0))

    def _rotate_forward(vec: Tensor) -> Tensor:
        """R(+vector) to a [B, 3] point or direction."""
        return turn(vec, 1.0)

    def point_map() -> Affine:
        """p <- R(-vector) p: the rows of turn(identity) are R(-vector) applied to each axis."""
        base = identity(batch_size, vector_t)
        return Affine(turn(base.matrix, -1.0).transpose(-1, -2), base.offset)

    result = Shape(
        sdf_fn,
        batch_size=batch_size,
        device=vector_t.device,
        datums=transform_datums(shape.datums, _rotate_forward, _rotate_forward),
    )
    result.point_map = point_map
    result.tap_info = TapInfo(similarity=True)
    return result


def _validate_2d_rotation(shape: "Shape", axis: str) -> None:
    """
    Validate that a 2D shape is rotated around its perpendicular axis.

    Raises:
        ValueError: If the rotation axis is not perpendicular to the shape's plane.
    """
    if shape.plane is None:
        return  # 3D shape, no validation needed

    perpendicular = PLANE_PERPENDICULAR_AXIS[shape.plane]
    if axis != perpendicular.name:
        raise ValueError(
            f"Cannot rotate {shape.plane.upper()}-plane shape around {axis.upper()} axis. "
            f"Use axis='{perpendicular.name}' (perpendicular to the plane)."
        )


VALID_ROTATE_AXES = ("x", "y", "z")
