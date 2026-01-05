"""Revolve Operation."""

from typing import Any

import torch
from torch import Tensor

from torchcad.core import Shape, TapInfo
from torchcad.datum import ensure_no_datums
from torchcad.loader import loadable_shape
from torchcad.utils import validate_tensor
from torchcad.utils.checks import check

DATUM_POLICY = "drop"
"""2D->3D construction: refuse to carry datums; declare ports on the result."""

VALID_REVOLVE_AXES = ("x", "y", "z")

# Valid 2D planes for each revolve axis. The plane must contain the axis letter.
REVOLVE_AXIS_PLANES = {
    "x": ("xy", "xz"),
    "y": ("xy", "yz"),
    "z": ("xz", "yz"),
}

# Configuration for each axis: which coords form the radial plane, and which is height
# For axis='y': radial plane is XZ (indices 0, 2), height is Y (index 1)
REVOLVE_AXIS_CONFIG: dict[str, dict[str, Any]] = {
    "x": {"radial_indices": (1, 2), "height_idx": 0},  # YZ radial, X height
    "y": {"radial_indices": (0, 2), "height_idx": 1},  # XZ radial, Y height
    "z": {"radial_indices": (0, 1), "height_idx": 2},  # XY radial, Z height
}

# Synthetic point mapping: (axis, plane) -> which axis index gets replaced by r
# For revolve around Y with XY plane: r replaces X (index 0)
# For revolve around Y with YZ plane: r replaces Z (index 2)
REVOLVE_RADIAL_SUBSTITUTION: dict[tuple[str, str], int] = {
    ("x", "xy"): 1,  # r replaces Y
    ("x", "xz"): 2,  # r replaces Z
    ("y", "xy"): 0,  # r replaces X
    ("y", "yz"): 2,  # r replaces Z
    ("z", "xz"): 0,  # r replaces X
    ("z", "yz"): 1,  # r replaces Y
}


FAR_BELOW = 1e6  # the wedge value of full designs: below any SDF value, finite (no inf in slopes)


def _is_full_revolution(start_angle: Tensor, end_angle: Tensor) -> Tensor:
    """Per design: does the angle range represent a full 360 degree revolution? [B, 1] bool."""
    # Full revolution: difference is exactly 360 degrees (handles both 0->360 and 360->0)
    diff = torch.abs(end_angle - start_angle)
    return torch.abs(diff - 360.0) < 1e-6


@loadable_shape(input_shape_dim=2)
def revolve(
    shape: Shape,
    axis: str,
    start_angle: Tensor,
    end_angle: Tensor,
) -> Shape:
    """
    Revolve a 2D shape around an axis to create a 3D shape.

    The 2D shape is rotated around the specified axis from start_angle to end_angle
    (in degrees, right-handed rotation). For partial revolutions (< 360), flat end
    caps are created at the angle boundaries.

    Args:
        shape: 2D shape to revolve - REQUIRED
               The shape must have a valid plane attribute that contains the axis letter:
               - axis='x' requires plane='xy' or plane='xz'
               - axis='y' requires plane='xy' or plane='yz'
               - axis='z' requires plane='xz' or plane='yz'
        axis: Revolution axis - REQUIRED. One of: 'x', 'y', 'z'
        start_angle: [B, 1] tensor - start angle in degrees, one per design - REQUIRED
        end_angle: [B, 1] tensor - end angle in degrees, one per design - REQUIRED
                   For full revolution, use start_angle=[[0]], end_angle=[[360]].
                   B must be 1 or the batch size of shape. Designs may differ in
                   span (full / partial, small / large); each design gets its own.

    Returns:
        Shape object representing the revolved 3D shape

    Examples:
        >>> # Create a torus (circle revolved around Y axis)
        >>> c = circle(
        ...     radius=torch.tensor([[0.5]]),
        ...     center=torch.tensor([[2., 0.]]),
        ...     plane='xy'
        ... )
        >>> torus = revolve(
        ...     c, axis='y',
        ...     start_angle=torch.tensor([[0.]]),
        ...     end_angle=torch.tensor([[360.]])
        ... )

        >>> # Partial revolution (quarter turn)
        >>> quarter = revolve(
        ...     c, axis='y',
        ...     start_angle=torch.tensor([[0.]]),
        ...     end_angle=torch.tensor([[90.]])
        ... )
    """
    # Validate axis
    if axis is None:
        raise ValueError(
            f"revolve() missing required argument: 'axis'. "
            f"Must be one of: {VALID_REVOLVE_AXES}"
        )
    if axis not in VALID_REVOLVE_AXES:
        raise ValueError(
            f"revolve() got invalid axis '{axis}'. Must be one of: {VALID_REVOLVE_AXES}"
        )

    # Datums cannot ride a 2D->3D construction (drop policy)
    ensure_no_datums([shape], "revolve")

    # Validate angles provided
    if start_angle is None:
        raise ValueError("revolve() missing required argument: 'start_angle'")
    if end_angle is None:
        raise ValueError("revolve() missing required argument: 'end_angle'")

    # Validate angles are tensors
    start_t = validate_tensor(start_angle, vec_size=1, name="start_angle")  # [B, 1]
    end_t = validate_tensor(end_angle, vec_size=1, name="end_angle")  # [B, 1]

    # B must be 1 (shared angle) or the batch size of shape
    for name, angle in (("start_angle", start_t), ("end_angle", end_t)):
        if angle.shape[0] not in (1, shape.batch_size):
            raise ValueError(
                f"revolve() {name} has batch size {angle.shape[0]}, expected 1 or "
                f"{shape.batch_size} (the batch size of shape)."
            )

    # Validate that start != end (0 degree revolve is invalid), per design
    check(
        torch.abs(start_t - end_t) >= 1e-6,
        "revolve() requires start_angle != end_angle. "
        "Got start_angle={}, end_angle={} (0 degree revolution is invalid). "
        "For a full revolution, use start_angle=0, end_angle=360.",
        [start_t, end_t],
    )

    # Validate plane compatibility
    valid_planes = REVOLVE_AXIS_PLANES[axis]
    if shape.plane is None:
        raise ValueError(
            "revolve() requires a 2D shape with a plane attribute. "
            "Got shape with plane=None. Use circle(), rectangle(), etc."
        )
    if shape.plane not in valid_planes:
        raise ValueError(
            f"revolve() with axis='{axis}' requires a 2D shape in plane "
            f"{valid_planes}, but got shape with plane='{shape.plane}'. "
            f"The 2D plane must contain the axis letter '{axis}'."
        )

    # Convert to radians, kept [B, 1] so each design uses its own angle
    start_rad = start_t * (torch.pi / 180.0)
    end_rad = end_t * (torch.pi / 180.0)

    # Full revolution (no end caps needed), per design. All full: skip the caps.
    is_full = _is_full_revolution(start_t, end_t)  # [B, 1]
    all_full = bool(is_full.all())

    # Angular span decides intersection vs union of the end caps. Decided here at
    # build time (like is_full), per design, with the same tensor math the field used
    # before, so the field has no Python branch on a tensor value (traceable).
    span_deg = (end_rad - start_rad) * (180.0 / torch.pi)
    is_small_span = span_deg <= 180.0  # [B, 1]

    # Get axis configuration
    config = REVOLVE_AXIS_CONFIG[axis]
    radial_idx1, radial_idx2 = config["radial_indices"]
    height_idx = config["height_idx"]

    # Determine which radial coordinate maps to the 2D shape's first coordinate
    # Based on the shape's plane and the axis
    plane = shape.plane

    # Get which axis index to substitute with r (and -r)
    substitution_idx = REVOLVE_RADIAL_SUBSTITUTION[(axis, plane)]

    # Inherit batch_size from input shape
    batch_size = shape.batch_size

    def swept_fn(p: Tensor) -> Tensor:
        """The 2D shape swept all around the axis: [B, N, 3] -> [B, N]"""
        # Extract coordinates
        p_r1 = p[..., radial_idx1]  # [B, N] - first radial coord
        p_r2 = p[..., radial_idx2]  # [B, N] - second radial coord

        # Compute radial distance from axis
        r = torch.sqrt(p_r1**2 + p_r2**2)  # [B, N]

        # Create synthetic points by substituting r (and -r) for the appropriate coord
        zeros = torch.zeros_like(r)
        p_h = p[..., height_idx]  # [B, N] Height coordinate

        # Build synthetic point: place r, p_h, and zeros in correct positions
        coords_pos = tuple(
            r if i == substitution_idx else (p_h if i == height_idx else zeros)
            for i in range(3)
        )
        coords_neg = tuple(
            -r if i == substitution_idx else (p_h if i == height_idx else zeros)
            for i in range(3)
        )

        p_pos = torch.stack(coords_pos, dim=-1)  # [B, N, 3]
        p_neg = torch.stack(coords_neg, dim=-1)  # [B, N, 3]

        # Evaluate 2D shape at both synthetic points and take union (min)
        # This handles shapes that cross the axis
        d_pos = shape(p_pos)  # [B, N]
        d_neg = shape(p_neg)  # [B, N]
        return torch.minimum(d_pos, d_neg)

    # Named nodes for taps: swept = min(2D shape at +r, at -r); the angle caps start, end (flat faces);
    # wedge = their max (span <= 180) or min (span > 180), per design.
    swept = Shape(
        swept_fn,
        batch_size=batch_size,
        device=start_t.device,
        name="swept",
        tap_info=TapInfo(kind="min"),
    )

    def cap(name: str, n_1: Tensor, n_2: Tensor) -> Shape:
        """One angle cap: the half-space bound through the axis, > 0 outside the revolved range."""

        def plane(p: Tensor) -> Tensor:
            return -(p[..., radial_idx1] * n_1 + p[..., radial_idx2] * n_2)  # [B, N]

        return Shape(
            plane,
            batch_size=batch_size,
            device=start_t.device,
            name=name,
            tap_info=TapInfo(face="flat"),
        )

    # Start boundary plane (at start_angle, normal points toward end); end boundary plane (normal toward start)
    start_cap = cap("start", -torch.sin(start_rad), torch.cos(start_rad))
    end_cap = cap("end", torch.sin(end_rad), -torch.cos(end_rad))

    def wedge_fn(p: Tensor) -> Tensor:
        """The angular range: small span the intersection of the 2 caps, large span their union. Full designs:
        FAR_BELOW, so max(swept, wedge) is swept, bit for bit."""
        d_start, d_end = start_cap(p), end_cap(p)
        d_angular = torch.where(
            is_small_span,
            torch.maximum(d_start, d_end),
            torch.minimum(d_start, d_end),
        )  # [B, N]
        return torch.where(is_full, torch.full_like(d_angular, -FAR_BELOW), d_angular)

    wedge = Shape(
        wedge_fn,
        batch_size=batch_size,
        device=start_t.device,
        name="wedge",
        tap_info=TapInfo(kind="select", is_min=~is_small_span[:, 0]),
    )

    def sdf_fn(p: Tensor) -> Tensor:
        """Evaluate revolved shape SDF at points p: [B, N, 3]"""
        # For full revolution, just return the swept 2D SDF
        if all_full:
            return swept(p)
        # Final SDF: intersection of revolved shape and angular wedge (full designs: the wedge is far below)
        return torch.maximum(swept(p), wedge(p))

    def axis_line() -> tuple[Tensor, Tensor]:
        """The revolve axis through the origin: point and direction [B, 3] (every face it makes is round about it)."""
        point = torch.zeros(
            batch_size or 1, 3, dtype=start_t.dtype, device=start_t.device
        )
        direction = torch.zeros_like(point)
        direction[:, height_idx] = 1.0
        return point, direction

    return Shape(
        sdf_fn,
        batch_size=batch_size,
        device=start_t.device,
        tap_info=TapInfo(axis=axis_line, axis_index=height_idx),
    )
