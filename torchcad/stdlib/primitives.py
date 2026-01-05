"""
SDF Primitives - 2D and 3D Shapes

Strict tensor validation: ALL parameters must be [B, K] tensors.
No auto-conversion from Python types - use tensorify_shape_def() in YAML path.

2D Primitives:
- circle: 2D circle in specified plane
- rectangle: 2D rectangle with Euclidean distance (smooth gradients)
- rectangle_sharp: 2D rectangle with Chebyshev distance (sharp corners)

3D Primitives:
- sphere: 3D sphere
- box: 3D box with Euclidean distance (smooth gradients)
- box_sharp: 3D box with Chebyshev distance (sharp corners)

Bezier Primitives:
- bezier_halfplane: 3D half-space bounded by a 2D Bezier curve on a workplane
"""

from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor

from torchcad.loader import LoadContext, deserialize_int, loadable_shape

from ..core import Shape, TapInfo
from ..utils import get_batch_size, tensorify_control_points, validate_tensor
from .faces import axis_plane

if TYPE_CHECKING:
    from torchcad.stdlib.curves import Curve2D

# =============================================================================
# Constants
# =============================================================================

# Plane coordinate mapping: (first_axis, second_axis, perpendicular_axis)
PLANE_AXES = {
    "xy": (0, 1, 2),
    "xz": (0, 2, 1),
    "yz": (1, 2, 0),
}

VALID_PLANES = tuple(PLANE_AXES.keys())

# Face names by the 3D axis of their normal, (+, -): box faces and rectangle edges.
FACE_NAMES = {0: ("right", "left"), 1: ("back", "front"), 2: ("top", "bottom")}
VALID_AXES = ("x", "y", "z")


# =============================================================================
# Validation Helpers
# =============================================================================


def _validate_plane(plane, func_name: str) -> None:
    """
    Validate that plane parameter is provided and valid.

    Args:
        plane: The plane parameter value
        func_name: Function name for error message

    Raises:
        ValueError: If plane is None or invalid
    """
    if plane is None:
        raise ValueError(
            f"{func_name}() missing required argument: 'plane'. "
            f"Must be one of: {VALID_PLANES}"
        )
    if plane not in VALID_PLANES:
        raise ValueError(
            f"{func_name}() got invalid plane '{plane}'. Must be one of: {VALID_PLANES}"
        )


def _validate_mode_2d(min, max, size, center, func_name: str) -> str:
    """
    Validate and determine the mode for 2D primitives (rectangle).

    Args:
        min: min corner parameter
        max: max corner parameter
        size: size parameter
        center: center parameter
        func_name: Function name for error messages

    Returns:
        'corner' or 'centered' indicating the mode

    Raises:
        ValueError: If invalid combination of parameters
    """
    has_min = min is not None
    has_max = max is not None
    has_size = size is not None
    has_center = center is not None

    # Check for conflicting modes
    corner_mode = has_min or has_max
    centered_mode = has_size or has_center

    if corner_mode and centered_mode:
        raise ValueError(
            f"{func_name}() got conflicting arguments: cannot specify both corner mode "
            f"(min, max) and centered mode (size, center). Use one or the other."
        )

    # Corner mode validation
    if has_min and not has_max:
        raise ValueError(
            f"{func_name}() corner mode requires both 'min' and 'max'. Got min but not max."
        )
    if has_max and not has_min:
        raise ValueError(
            f"{func_name}() corner mode requires both 'min' and 'max'. Got max but not min."
        )
    if has_min and has_max:
        return "corner"

    # Centered mode validation
    if has_center and not has_size:
        raise ValueError(
            f"{func_name}() centered mode requires 'size'. Got center but not size."
        )
    if has_size:
        return "centered"

    # Nothing provided
    raise ValueError(
        f"{func_name}() requires either (min, max) for corner mode or (size,) or "
        f"(size, center) for centered mode. Got: min={min}, max={max}, size={size}, center={center}"
    )


def _validate_mode_3d(min, max, size, center, func_name: str) -> str:
    """
    Validate and determine the mode for 3D primitives (box).
    Same logic as 2D but for 3D shapes.
    """
    return _validate_mode_2d(min, max, size, center, func_name)


def _get_2d_coords(points_3d: Tensor, plane: str) -> Tensor:
    """
    Extract 2D coordinates from 3D points based on plane.

    Args:
        points_3d: [N, 3] or [B, N, 3] tensor of 3D points
        plane: 'xy', 'xz', or 'yz'

    Returns:
        [N, 2] or [B, N, 2] tensor of 2D coordinates
    """
    ax1, ax2, _ = PLANE_AXES[plane]
    # Use stack of simple index selects instead of fancy indexing
    # to avoid implicit data copies on MPS/CUDA.
    if points_3d.dim() == 2:
        return torch.stack([points_3d[:, ax1], points_3d[:, ax2]], dim=-1)
    # [B, N, 3]
    return torch.stack([points_3d[:, :, ax1], points_3d[:, :, ax2]], dim=-1)


# =============================================================================
# 2D Primitives
# =============================================================================


@loadable_shape()
def circle(
    radius: Tensor,
    center: Tensor,
    plane: str,
) -> Shape:
    """
    Create a 2D circle SDF in the specified plane.

    The signed distance function for a circle is:
        d(p) = ||p_2d - center|| - radius

    where p_2d are the coordinates in the specified plane.

    Args:
        radius: [B, 1] tensor - circle radius - REQUIRED
        center: [B, 2] tensor - circle center in-plane coordinates - REQUIRED
                For plane='xz', center columns are [x_val, z_val]
        plane: Which plane the circle lies in - REQUIRED
               One of: 'xy', 'xz', 'yz'

    Returns:
        Shape object that evaluates the circle SDF

    Examples:
        >>> # Circle in XY plane
        >>> c = circle(
        ...     radius=torch.tensor([[1.0]]),
        ...     center=torch.tensor([[0., 0.]]),
        ...     plane='xy'
        ... )
        >>> distances = c(torch.rand(100, 3))  # [1, 100]

        >>> # 10 circles with different radii
        >>> radii = torch.linspace(0.5, 2.0, 10).unsqueeze(1)  # [10, 1]
        >>> centers = torch.zeros(10, 2)  # [10, 2]
        >>> c_batch = circle(radius=radii, center=centers, plane='xy')
        >>> distances = c_batch(torch.rand(100, 3))  # [10, 100]
    """
    _validate_plane(plane, "circle")

    # Strict tensor validation - no auto-conversion
    radius_t = validate_tensor(radius, vec_size=1, name="radius")  # [B, 1]
    center_t = validate_tensor(center, vec_size=2, name="center")  # [B, 2]

    # Get batch size (strict - all must match)
    batch_size = get_batch_size(radius_t, center_t, names=["radius", "center"])

    def sdf_fn(p: Tensor) -> Tensor:
        """Evaluate circle SDF: [B, N, 3] -> [B, N]"""
        # Extract 2D coordinates from 3D points
        p_2d = _get_2d_coords(p, plane)  # [B, N, 2]

        c_exp = center_t.unsqueeze(1)  # [B, 1, 2]
        r_exp = radius_t.unsqueeze(1)  # [B, 1, 1]

        # Output is ALWAYS [B, N], no squeezing
        dist = torch.norm(p_2d - c_exp, dim=-1) - r_exp.squeeze(-1)
        return dist  # [B, N]

    ax1, ax2, normal_axis = PLANE_AXES[plane]

    def axis() -> tuple[Tensor, Tensor]:
        """The line through the center across the plane: point and direction [B, 3] (the side of an extrude)."""
        point = torch.zeros(batch_size, 3, dtype=center_t.dtype, device=center_t.device)
        point[:, ax1], point[:, ax2] = center_t[:, 0], center_t[:, 1]
        direction = torch.zeros_like(point)
        direction[:, normal_axis] = 1.0
        return point, direction

    return Shape(
        sdf_fn,
        batch_size=batch_size,
        plane=plane,
        device=radius_t.device,
        tap_info=TapInfo(axis=axis, axis_index=normal_axis),
    )


def _rectangle_impl(
    *,
    min: Tensor | None = None,
    max: Tensor | None = None,
    size: Tensor | None = None,
    center: Tensor | None = None,
    plane: str,
    exact: bool,
) -> Shape:
    """
    Shared implementation for rectangle and rectangle_sharp.

    Args:
        min: Corner mode - [B, 2] tensor minimum corner
        max: Corner mode - [B, 2] tensor maximum corner
        size: Centered mode - [B, 2] tensor size
        center: Centered mode - [B, 2] tensor center
        plane: Which plane ('xy', 'xz', 'yz') - REQUIRED
        exact: If True, use Euclidean distance; if False, use Chebyshev

    Returns:
        Shape object
    """
    func_name = "rectangle" if exact else "rectangle_sharp"
    _validate_plane(plane, func_name)
    mode = _validate_mode_2d(min, max, size, center, func_name)

    # Convert to centered representation internally with strict validation
    if mode == "corner":
        min_t = validate_tensor(min, vec_size=2, name="min")  # [B, 2]
        max_t = validate_tensor(max, vec_size=2, name="max")  # [B, 2]
        # Validate batch sizes match
        get_batch_size(min_t, max_t, names=["min", "max"])
        size_t = max_t - min_t
        center_t = (min_t + max_t) / 2
    else:
        size_t = validate_tensor(size, vec_size=2, name="size")  # [B, 2]
        if center is not None:
            center_t = validate_tensor(center, vec_size=2, name="center")  # [B, 2]
        else:
            # Default center to origin - match size batch size
            center_t = torch.zeros(size_t.shape[0], 2, device=size_t.device)

    batch_size = get_batch_size(size_t, center_t, names=["size", "center"])
    half_size_t = size_t / 2
    ax1, ax2, _ = PLANE_AXES[plane]

    def edge(axis: int, k: int, sign: float) -> Shape:
        """One straight edge (k: its in-plane coordinate), named by the 3D axis of its normal as the box faces."""
        name = FACE_NAMES[axis][0 if sign > 0 else 1]
        return axis_plane(
            name,
            "straight",
            axis,
            sign,
            center_t[:, k, None],
            batch_size,
            half=half_size_t[:, k, None],
        )

    # (+, -) edge per plane axis. max(+, -) = |p - c| - h, the same bits.
    edges = [
        (edge(ax1, 0, 1.0), edge(ax1, 0, -1.0)),
        (edge(ax2, 1, 1.0), edge(ax2, 1, -1.0)),
    ]

    def sdf_fn(p: Tensor) -> Tensor:
        """Evaluate rectangle SDF: [B, N, 3] -> [B, N]"""
        q = torch.stack(
            [torch.maximum(plus(p), minus(p)) for plus, minus in edges], dim=-1
        )  # [B, N, 2]

        if exact:
            # Euclidean outside, max of the axis distances inside. A where, not interior + exterior: on the
            # surface (m = 0) clamp and norm have slope 0, so the sum had a zero gradient there.
            m = q.max(dim=-1).values  # [B, N]
            return torch.where(m > 0, torch.norm(torch.clamp(q, min=0), dim=-1), m)
        # Chebyshev: max of axis distances
        return q.max(dim=-1).values  # [B, N]

    return Shape(sdf_fn, batch_size=batch_size, plane=plane, device=half_size_t.device)


@loadable_shape()
def rectangle(
    *,
    min: Tensor | None = None,
    max: Tensor | None = None,
    size: Tensor | None = None,
    center: Tensor | None = None,
    plane: str,
) -> Shape:
    """
    Create a 2D rectangle SDF with Euclidean distance (smooth gradients).

    Supports two parameter modes:
    - Corner mode: provide min and max corners
    - Centered mode: provide size and optionally center (defaults to origin)

    The Euclidean distance gives smooth gradients at corners, making it
    suitable for optimization and smooth blending operations.

    Args:
        min: Corner mode - [B, 2] tensor minimum corner
        max: Corner mode - [B, 2] tensor maximum corner
        size: Centered mode - [B, 2] tensor rectangle size
        center: Centered mode - [B, 2] tensor center point (defaults to origin)
        plane: Which plane the rectangle lies in - REQUIRED
               One of: 'xy', 'xz', 'yz'
               Center coordinates follow plane order: plane='xz' -> center=[x, z]

    Returns:
        Shape object that evaluates the rectangle SDF

    Examples:
        >>> # Corner mode
        >>> r = rectangle(
        ...     min=torch.tensor([[0., 0.]]),
        ...     max=torch.tensor([[2., 3.]]),
        ...     plane='xy'
        ... )

        >>> # Centered mode
        >>> r = rectangle(
        ...     size=torch.tensor([[2., 3.]]),
        ...     center=torch.tensor([[1., 1.5]]),
        ...     plane='xy'
        ... )

        >>> # Centered at origin
        >>> r = rectangle(size=torch.tensor([[2., 3.]]), plane='xz')
    """
    return _rectangle_impl(
        min=min, max=max, size=size, center=center, plane=plane, exact=True
    )


@loadable_shape()
def rectangle_sharp(
    *,
    min: Tensor | None = None,
    max: Tensor | None = None,
    size: Tensor | None = None,
    center: Tensor | None = None,
    plane: str,
) -> Shape:
    """
    Create a 2D rectangle SDF with Chebyshev distance (sharp corners).

    Same parameters as rectangle(), but uses Chebyshev (L-infinity) distance
    instead of Euclidean. This preserves sharp corners when the shape is
    offset or used in certain operations.

    See rectangle() for full parameter documentation.
    """
    return _rectangle_impl(
        min=min, max=max, size=size, center=center, plane=plane, exact=False
    )


# =============================================================================
# 3D Primitives
# =============================================================================


@loadable_shape()
def sphere(
    radius: Tensor,
    center: Tensor,
) -> Shape:
    """
    Create a sphere SDF.

    The signed distance function for a sphere is:
        d(p) = ||p - center|| - radius

    Args:
        radius: [B, 1] tensor - sphere radius - REQUIRED
        center: [B, 3] tensor - sphere center - REQUIRED

    Returns:
        Shape object that evaluates the sphere SDF

    Examples:
        >>> # Single sphere
        >>> s = sphere(
        ...     radius=torch.tensor([[1.0]]),
        ...     center=torch.tensor([[0., 0., 0.]])
        ... )
        >>> distances = s(torch.rand(100, 3))  # [1, 100]

        >>> # 10 spheres with different radii
        >>> radii = torch.linspace(0.5, 2.0, 10).unsqueeze(1)  # [10, 1]
        >>> centers = torch.zeros(10, 3)  # [10, 3]
        >>> s_batch = sphere(radius=radii, center=centers)
        >>> distances = s_batch(torch.rand(100, 3))  # [10, 100]
    """
    # Strict tensor validation - no auto-conversion
    radius_t = validate_tensor(radius, vec_size=1, name="radius")  # [B, 1]
    center_t = validate_tensor(center, vec_size=3, name="center")  # [B, 3]

    # Get batch size (strict - all must match)
    batch_size = get_batch_size(radius_t, center_t, names=["radius", "center"])

    def sdf_fn(p: Tensor) -> Tensor:
        """Evaluate sphere SDF: [B, N, 3] -> [B, N]"""
        c_exp = center_t.unsqueeze(1)  # [B, 1, 3]
        r_exp = radius_t.unsqueeze(1)  # [B, 1, 1]

        # Output is ALWAYS [B, N], no squeezing
        dist = torch.norm(p - c_exp, dim=-1) - r_exp.squeeze(-1)
        return dist  # [B, N]

    return Shape(sdf_fn, batch_size=batch_size, device=radius_t.device)


def _box_impl(
    *,
    min: Tensor | None = None,
    max: Tensor | None = None,
    size: Tensor | None = None,
    center: Tensor | None = None,
    exact: bool,
) -> Shape:
    """
    Shared implementation for box and box_sharp.

    Args:
        min: Corner mode - [B, 3] tensor minimum corner
        max: Corner mode - [B, 3] tensor maximum corner
        size: Centered mode - [B, 3] tensor size
        center: Centered mode - [B, 3] tensor center
        exact: If True, use Euclidean distance; if False, use Chebyshev

    Returns:
        Shape object
    """
    func_name = "box" if exact else "box_sharp"
    mode = _validate_mode_3d(min, max, size, center, func_name)

    # Convert to centered representation internally with strict validation
    if mode == "corner":
        min_t = validate_tensor(min, vec_size=3, name="min")  # [B, 3]
        max_t = validate_tensor(max, vec_size=3, name="max")  # [B, 3]
        # Validate batch sizes match
        get_batch_size(min_t, max_t, names=["min", "max"])
        size_t = max_t - min_t
        center_t = (min_t + max_t) / 2
    else:
        size_t = validate_tensor(size, vec_size=3, name="size")  # [B, 3]
        if center is not None:
            center_t = validate_tensor(center, vec_size=3, name="center")  # [B, 3]
        else:
            # Default center to origin - match size batch size
            center_t = torch.zeros(size_t.shape[0], 3, device=size_t.device)

    batch_size = get_batch_size(size_t, center_t, names=["size", "center"])
    half_size_t = size_t / 2

    def face(name: str, axis: int, sign: float) -> Shape:
        """One flat face, a named child of the box."""
        return axis_plane(
            name,
            "flat",
            axis,
            sign,
            center_t[:, axis, None],
            batch_size,
            half=half_size_t[:, axis, None],
        )

    # (+, -) face per axis. max(+, -) = |p - c| - h, the same bits.
    faces = [
        (face(plus, axis, 1.0), face(minus, axis, -1.0))
        for axis, (plus, minus) in FACE_NAMES.items()
    ]

    def sdf_fn(p: Tensor) -> Tensor:
        """Evaluate box SDF: [B, N, 3] -> [B, N]"""
        q = torch.stack(
            [torch.maximum(plus(p), minus(p)) for plus, minus in faces], dim=-1
        )  # [B, N, 3]

        if exact:
            # Euclidean outside, max of the axis distances inside. A where, not interior + exterior: on the
            # surface (m = 0) clamp and norm have slope 0, so the sum had a zero gradient there.
            m = q.max(dim=-1).values  # [B, N]
            return torch.where(m > 0, torch.norm(torch.clamp(q, min=0), dim=-1), m)
        # Chebyshev: max of axis distances
        return q.max(dim=-1).values  # [B, N]

    return Shape(sdf_fn, batch_size=batch_size, device=half_size_t.device)


@loadable_shape()
def box(
    *,
    min: Tensor | None = None,
    max: Tensor | None = None,
    size: Tensor | None = None,
    center: Tensor | None = None,
) -> Shape:
    """
    Create a 3D axis-aligned box SDF with Euclidean distance (smooth gradients).

    Supports two parameter modes:
    - Corner mode: provide min and max corners
    - Centered mode: provide size and optionally center (defaults to origin)

    The Euclidean distance gives smooth gradients at corners and edges,
    making it suitable for optimization and smooth blending operations.

    The formula is:
        q = abs(p - center) - half_size
        d(p) = norm(max(q, 0)) + min(max(q.x, q.y, q.z), 0)

    Args:
        min: Corner mode - [B, 3] tensor minimum corner
        max: Corner mode - [B, 3] tensor maximum corner
        size: Centered mode - [B, 3] tensor box size (width, height, depth)
        center: Centered mode - [B, 3] tensor center point (defaults to origin)

    Returns:
        Shape object that evaluates the box SDF

    Examples:
        >>> # Corner mode
        >>> b = box(
        ...     min=torch.tensor([[0., 0., 0.]]),
        ...     max=torch.tensor([[2., 3., 4.]])
        ... )

        >>> # Centered mode
        >>> b = box(
        ...     size=torch.tensor([[2., 3., 4.]]),
        ...     center=torch.tensor([[1., 1.5, 2.]])
        ... )

        >>> # Centered at origin
        >>> b = box(size=torch.tensor([[2., 2., 2.]]))

        >>> # Batched boxes
        >>> sizes = torch.tensor([[1., 1., 1.], [2., 2., 2.], [3., 3., 3.]])
        >>> centers = torch.zeros(3, 3)
        >>> b_batch = box(size=sizes, center=centers)
    """
    return _box_impl(min=min, max=max, size=size, center=center, exact=True)


@loadable_shape()
def box_sharp(
    *,
    min: Tensor | None = None,
    max: Tensor | None = None,
    size: Tensor | None = None,
    center: Tensor | None = None,
) -> Shape:
    """
    Create a 3D axis-aligned box SDF with Chebyshev distance (sharp corners).

    Same parameters as box(), but uses Chebyshev (L-infinity) distance
    instead of Euclidean. This preserves sharp corners and edges when
    the shape is offset or used in certain operations.

    See box() for full parameter documentation.
    """
    return _box_impl(min=min, max=max, size=size, center=center, exact=False)


# =============================================================================
# Formula Primitives
# =============================================================================


@loadable_shape(skip_validation=True)
def formula3d(expression: str, **params) -> Shape:
    """
    Create 3D shape from mathematical expression.

    The expression defines a signed distance function where:
    - Negative values = inside the shape
    - Zero = on the surface
    - Positive values = outside the shape

    Variables available: x, y, z (3D coordinates)
    Parameters referenced with $param_name syntax

    Args:
        expression: Mathematical expression string.
                   Example: "sqrt(x*x + y*y + z*z) - $radius"
        **params: Parameters as [B, 1] tensors

    Returns:
        Shape object with batch_size and plane=None

    Supported operations:
        - Arithmetic: +, -, *, / (unary -)
        - Functions: sqrt()
        - Variables: x, y, z
        - Parameters: $param_name

    Examples:
        >>> # Custom sphere
        >>> s = formula3d(
        ...     expression="sqrt(x*x + y*y + z*z) - $r",
        ...     r=torch.tensor([[1.0]])
        ... )
        >>>
        >>> # Batched parameters
        >>> radii = torch.linspace(0.5, 2.0, 10).unsqueeze(1)  # [10, 1]
        >>> s_batch = formula3d(expression="sqrt(x*x + y*y + z*z) - $r", r=radii)
        >>> s_batch.batch_size  # 10

    Note:
        Parameters are fixed at Shape creation time. To evaluate with
        different parameters, create a new Shape or use CADProgram.with_params().

    Raises:
        ValueError: If expression is invalid or uses unsupported operations
        TypeError: If parameters are not tensors
    """
    from ..expression import parse_expression

    # Validate params are tensors with [B, 1] format
    params_t = {}
    for name, value in params.items():
        params_t[name] = validate_tensor(value, vec_size=1, name=f"param '{name}'")

    # Determine batch size (all params must have same batch size)
    if params_t:
        batch_size = get_batch_size(*params_t.values(), names=list(params_t.keys()))
    else:
        # No parameters - unbatched
        batch_size = 1

    # Parse expression -> returns sdf_fn(points, params_dict)
    sdf_fn_parametric = parse_expression(
        expression=expression, params=params_t, allowed_vars=["x", "y", "z"]
    )

    # Infer device from parameter tensors (if any)
    _device = next(iter(params_t.values())).device if params_t else None

    # Close over params to match Shape's interface: sdf_fn(points) -> [B, N]
    def sdf_fn(p: Tensor) -> Tensor:
        """[N, 3] -> [B, N]"""
        return sdf_fn_parametric(p, params_t)

    return Shape(sdf_fn, batch_size=batch_size, plane=None, device=_device)


@loadable_shape(skip_validation=True)
def formula2d(expression: str, plane: str, **params) -> Shape:
    """
    Create 2D shape from mathematical expression.

    Similar to formula3d but:
    - Requires 'plane' parameter (xy, xz, or yz)
    - Expression must only use in-plane variables
    - Out-of-plane variable usage raises error

    Args:
        expression: Mathematical expression string.
                   Example: "sqrt(x*x + y*y) - $radius"
        plane: Which plane the 2D shape lies in ('xy', 'xz', or 'yz')
        **params: Parameters as [B, 1] tensors

    Returns:
        Shape object with batch_size and plane=plane

    Examples:
        >>> # Custom circle in XY plane
        >>> c = formula2d(
        ...     expression="sqrt(x*x + y*y) - $r",
        ...     plane='xy',
        ...     r=torch.tensor([[1.0]])
        ... )
        >>>
        >>> # This raises error (z not allowed in XY plane)
        >>> bad = formula2d(
        ...     expression="sqrt(x*x + y*y + z*z) - $r",
        ...     plane='xy',
        ...     r=torch.tensor([[1.0]])
        ... )
        ... # ValueError: Variable 'z' not allowed. Allowed variables: ['x', 'y']

    Note:
        Parameters are fixed at Shape creation time. To evaluate with
        different parameters, create a new Shape or use CADProgram.with_params().

    Raises:
        ValueError: If plane invalid or expression uses out-of-plane variables
        TypeError: If parameters are not tensors
    """
    from ..expression import parse_expression

    # Validate plane
    _validate_plane(plane, "formula2d")

    # Determine which variables are allowed based on plane
    plane_vars = {
        "xy": ["x", "y"],
        "xz": ["x", "z"],
        "yz": ["y", "z"],
    }
    allowed_vars = plane_vars[plane]

    # Validate params are tensors with [B, 1] format
    params_t = {}
    for name, value in params.items():
        params_t[name] = validate_tensor(value, vec_size=1, name=f"param '{name}'")

    # Determine batch size
    if params_t:
        batch_size = get_batch_size(*params_t.values(), names=list(params_t.keys()))
    else:
        batch_size = 1

    # Parse expression (validates plane constraints automatically)
    sdf_fn_parametric = parse_expression(
        expression=expression,
        params=params_t,
        allowed_vars=allowed_vars,  # Only in-plane variables allowed
    )

    # Infer device from parameter tensors (if any)
    _device = next(iter(params_t.values())).device if params_t else None

    # Close over params
    def sdf_fn(p: Tensor) -> Tensor:
        """[N, 3] -> [B, N]"""
        return sdf_fn_parametric(p, params_t)

    return Shape(sdf_fn, batch_size=batch_size, plane=plane, device=_device)


# =============================================================================
# Bezier Halfplane Helpers
# =============================================================================


def _eval_bezier_at(cp: Tensor, t: Tensor) -> Tensor:
    """
    Evaluate cubic Bezier at per-query-point t values using Bernstein basis.

    Unlike CubicBezier2D.sample() which takes shared (S,) t values,
    this accepts arbitrary-shape t for per-point closest-t computations.

    Args:
        cp: [B, 4, 2] control points
        t: [B, N, K] or [B, N] parameter values

    Returns:
        [B, N, K, 2] or [B, N, 2] points on curve (same leading dims as t, plus 2)
    """
    s = 1.0 - t

    # Expand t and s for broadcasting with 2D coords: (..., 1)
    t_ = t.unsqueeze(-1)  # (..., 1)
    s_ = s.unsqueeze(-1)  # (..., 1)

    # Reshape control points: (B, 2) -> broadcast with t shape
    # For t of shape (B, N, K), we need cp as (B, 1, 1, 2) per point
    n_extra = t.dim() - 1  # number of dims after B
    P0 = cp[:, 0, :]  # (B, 2)
    P1 = cp[:, 1, :]  # (B, 2)
    P2 = cp[:, 2, :]  # (B, 2)
    P3 = cp[:, 3, :]  # (B, 2)
    for _ in range(n_extra):
        P0 = P0.unsqueeze(1)
        P1 = P1.unsqueeze(1)
        P2 = P2.unsqueeze(1)
        P3 = P3.unsqueeze(1)

    result = (s_**3) * P0 + 3 * (s_**2) * t_ * P1 + 3 * s_ * (t_**2) * P2 + (t_**3) * P3
    return result


def _eval_bezier_deriv_at(cp: Tensor, t: Tensor) -> Tensor:
    """
    Evaluate cubic Bezier derivative (tangent) at per-query-point t values.

    C'(t) = 3[(1-t)^2 (P1-P0) + 2(1-t)t (P2-P1) + t^2 (P3-P2)]

    Args:
        cp: [B, 4, 2] control points
        t: [B, N] parameter values

    Returns:
        [B, N, 2] tangent vectors
    """
    s = 1.0 - t

    t_ = t.unsqueeze(-1)  # (B, N, 1)
    s_ = s.unsqueeze(-1)  # (B, N, 1)

    D01 = (cp[:, 1, :] - cp[:, 0, :]).unsqueeze(1)  # (B, 1, 2)
    D12 = (cp[:, 2, :] - cp[:, 1, :]).unsqueeze(1)  # (B, 1, 2)
    D23 = (cp[:, 3, :] - cp[:, 2, :]).unsqueeze(1)  # (B, 1, 2)

    return 3 * ((s_**2) * D01 + 2 * s_ * t_ * D12 + (t_**2) * D23)  # (B, N, 2)


def _closest_t(
    query_2d: Tensor, cp: Tensor, n_coarse: int = 16, n_fine: int = 8
) -> Tensor:
    """
    Find closest parameter t on cubic Bezier for each query point.

    Two-pass algorithm:
    1. Coarse pass (no_grad): n_coarse uniform samples, hard argmin to find basin
    2. Fine pass (differentiable): n_fine local samples in basin,
       constant-temperature softmin (tau=0.01) -> t*

    Args:
        query_2d: [B, N, 2] query points in 2D workplane coordinates
        cp: [B, 4, 2] control points
        n_coarse: Number of coarse samples (default: 16)
        n_fine: Number of fine samples (default: 8)

    Returns:
        [B, N] closest parameter t for each query point
    """
    B, N, _ = query_2d.shape
    device = query_2d.device

    # === Pass 1: Coarse (no_grad) ===
    with torch.no_grad():
        t_coarse = torch.linspace(0.0, 1.0, n_coarse, device=device)  # (n_coarse,)
        # Expand to (B, N, n_coarse) for _eval_bezier_at
        t_expanded = t_coarse.unsqueeze(0).unsqueeze(0).expand(B, N, n_coarse)
        pts_coarse = _eval_bezier_at(cp, t_expanded)  # (B, N, n_coarse, 2)

        # Distance from each query to each coarse sample
        q_exp = query_2d.unsqueeze(2)  # (B, N, 1, 2)
        dist_sq = ((pts_coarse - q_exp) ** 2).sum(dim=-1)  # (B, N, n_coarse)

        # Hard argmin to find basin
        best_idx = dist_sq.argmin(dim=-1)  # (B, N)
        t_best = t_coarse[best_idx]  # (B, N)

    # === Pass 2: Fine (differentiable) ===
    dt = 1.0 / (n_coarse - 1)
    t_lo = t_best - dt  # (B, N) — no clamp, allow extrapolation
    t_hi = t_best + dt  # (B, N)

    # n_fine samples in the window for each query point
    alpha = torch.linspace(0.0, 1.0, n_fine, device=device)  # (n_fine,)
    alpha = alpha.reshape(1, 1, n_fine)
    t_lo_exp = t_lo.unsqueeze(-1)  # (B, N, 1)
    t_hi_exp = t_hi.unsqueeze(-1)  # (B, N, 1)
    t_fine = t_lo_exp + alpha * (t_hi_exp - t_lo_exp)  # (B, N, n_fine)

    # Evaluate curve at fine samples
    pts_fine = _eval_bezier_at(cp, t_fine)  # (B, N, n_fine, 2)

    # Distances
    q_exp = query_2d.unsqueeze(2)  # (B, N, 1, 2)
    dist_sq_fine = ((pts_fine - q_exp) ** 2).sum(dim=-1)  # (B, N, n_fine)

    # Constant temperature softmin (testing: was adaptive)
    tau = torch.tensor(0.01, device=device).unsqueeze(0).unsqueeze(0)  # (1, 1)

    weights = torch.softmax(-dist_sq_fine / tau, dim=-1)  # (B, N, n_fine)
    t_star = (weights * t_fine).sum(dim=-1)  # (B, N)
    t_star = t_star.clamp(0.0, 1.0)  # clamp after softmin to stay on curve

    return t_star


# =============================================================================
# Bezier Halfplane Primitive
# =============================================================================


@loadable_shape(deserialize_args={"end_caps": str, "flip": bool}, skip_validation=True)
def bezier_halfplane(curve: "Curve2D", end_caps: str = "square", flip: bool = False):
    """
    Create a 3D SDF half-space bounded by a 2D Bezier curve on a workplane.

    The curve divides 3D space into two halves:
    - LEFT of curve direction (negative cross product) = inside (negative SDF)
    - RIGHT of curve direction = outside (positive SDF)

    The half-plane extends infinitely along the workplane normal.
    Beyond the curve endpoints (P0, P3), the boundary continues as
    straight G1 tangent rays (same direction as the curve tangent at
    each endpoint).

    Signed distance is computed as the cross product of the direction
    vector with the normalized tangent, both on the curve and on the
    tangent ray extensions.

    The workplane is read from curve.workplane (set at curve creation time).

    Args:
        curve: CubicBezier2D with [B, 4, 2] control points and .workplane set
        end_caps: Cap style at curve endpoints. Currently only "square" supported.
            "square" uses G1 tangent ray extensions at endpoints.
        flip: If True, invert the sign convention (RIGHT = inside)

    Returns:
        Shape object with sdf_fn: [N, 3] -> [B, N]

    Raises:
        ValueError: If end_caps is not "square" or curve has no workplane
    """
    if end_caps != "square":
        raise ValueError(
            f"bezier_halfplane end_caps='{end_caps}' not supported. "
            f"Only 'square' is currently implemented."
        )

    workplane = curve.workplane
    if workplane is None:
        raise ValueError(
            "bezier_halfplane requires a curve with a workplane set. "
            "Create curve with: CubicBezier2D(cp, workplane='xz') or "
            "CubicBezier2D(cp, workplane=Workplane.from_base('xz'))"
        )

    bs = curve.batch_size
    cp = curve.cp  # (B, 4, 2)

    def sdf_fn(p: Tensor) -> Tensor:
        """Evaluate bezier_halfplane SDF: [N, 3] -> [B, N]"""
        # 1. Project 3D points onto workplane -> (B, N, 2)
        query_2d = workplane.project(p)  # (B, N, 2)

        B = cp.shape[0]

        # 2. Find closest t* on curve
        t_star = _closest_t(query_2d, cp)  # (B, N)

        # 3. Evaluate curve position + tangent at t*
        closest_pt = _eval_bezier_at(cp, t_star)  # (B, N, 2)
        tangent = _eval_bezier_deriv_at(cp, t_star)  # (B, N, 2)

        # 4. Signed distance via cross product with normalized tangent
        tangent_norm = tangent / (tangent.norm(dim=-1, keepdim=True) + 1e-12)
        direction = query_2d - closest_pt  # (B, N, 2)
        # cross(direction, tangent_hat) = signed distance to local tangent line
        f_curve = (
            direction[..., 0] * tangent_norm[..., 1]
            - direction[..., 1] * tangent_norm[..., 0]
        )  # (B, N)

        if flip:
            f_curve = -f_curve

        # 6. G1 tangent ray extensions at endpoints
        # Beyond each endpoint, replace the curve distance with the
        # signed distance to the tangent ray (straight line continuation).
        # This gives G1 continuity at the junction.

        P0 = cp[:, 0, :].unsqueeze(1)  # (B, 1, 2)
        tang_0 = _eval_bezier_deriv_at(
            cp, torch.zeros(B, 1, device=cp.device)
        )  # (B, 1, 2)
        tang_0_norm = tang_0 / (tang_0.norm(dim=-1, keepdim=True) + 1e-12)

        P3 = cp[:, 3, :].unsqueeze(1)  # (B, 1, 2)
        tang_1 = _eval_bezier_deriv_at(
            cp, torch.ones(B, 1, device=cp.device)
        )  # (B, 1, 2)
        tang_1_norm = tang_1 / (tang_1.norm(dim=-1, keepdim=True) + 1e-12)

        # Signed distance to tangent ray at each endpoint:
        # cross(tangent, point - endpoint) gives signed distance to the line
        # (positive = right of tangent direction, negative = left)
        d0 = query_2d - P0  # (B, N, 2)
        ray_cross_0 = (
            d0[..., 0] * tang_0_norm[..., 1] - d0[..., 1] * tang_0_norm[..., 0]
        )  # (B, N)

        d3 = query_2d - P3  # (B, N, 2)
        ray_cross_3 = (
            d3[..., 0] * tang_1_norm[..., 1] - d3[..., 1] * tang_1_norm[..., 0]
        )  # (B, N)

        # Cross product with unit tangent IS the signed distance to the line
        f_ray_0 = ray_cross_0
        f_ray_3 = ray_cross_3

        if flip:
            f_ray_0 = -f_ray_0
            f_ray_3 = -f_ray_3

        # Behind P0 along tangent = use ray_0 instead of curve
        behind_start = ((query_2d - P0) * tang_0_norm).sum(dim=-1) < 0  # (B, N)
        # Past P3 along tangent = use ray_3 instead of curve
        past_end = ((query_2d - P3) * tang_1_norm).sum(dim=-1) > 0  # (B, N)

        f = torch.where(behind_start, f_ray_0, f_curve)
        f = torch.where(past_end, f_ray_3, f)

        return f

    return Shape(
        sdf_fn, batch_size=bs, plane=None, workplane=workplane, device=cp.device
    )


# =============================================================================
# Cable Path Primitive (cubic Hermite spline -> chain of capsules)
# =============================================================================


def _validate_points(points: Tensor, name: str = "points") -> Tensor:
    """Validate a knot tensor for a cable path.

    Args:
        points: Candidate knot tensor. Must be a [B, M, 3] float tensor with
            at least two knots (M >= 2).
        name: Parameter name for error messages.

    Returns:
        The validated [B, M, 3] tensor (unchanged).

    Raises:
        TypeError: If ``points`` is not a tensor.
        ValueError: If the shape is not [B, M, 3] or M < 2.
    """
    if not isinstance(points, Tensor):
        raise TypeError(
            f"'{name}' must be a [B, M, 3] tensor (got {type(points).__name__}). "
            f"YAML auto-converts a list of points; the Python API requires a tensor."
        )
    if points.dim() != 3 or points.shape[2] != 3:
        raise ValueError(
            f"'{name}' must have shape [B, M, 3] (got {list(points.shape)})."
        )
    if points.shape[1] < 2:
        raise ValueError(
            f"'{name}' needs at least 2 knots to form a path (got M={points.shape[1]})."
        )
    return points


def _catmull_rom_tangents(
    knots: Tensor,
    start_tangent: Tensor | None,
    end_tangent: Tensor | None,
) -> Tensor:
    """Per-knot tangents for a cubic Hermite spline.

    Interior knot tangents use the Catmull-Rom finite difference
    ``m_i = (P_{i+1} - P_{i-1}) / 2``. Endpoint tangents are taken from
    ``start_tangent`` / ``end_tangent`` when provided; otherwise they default
    to the one-sided chord difference (natural Catmull-Rom endpoint):
    ``m_0 = P_1 - P_0`` and ``m_{M-1} = P_{M-1} - P_{M-2}``. This matches the
    interior centered-difference scale and avoids a zero-velocity cusp (and the
    resulting spurious curvature spike) at the ends.

    Args:
        knots: [B, M, 3] knot positions (M >= 2).
        start_tangent: Optional [B, 3] tangent at the first knot.
        end_tangent: Optional [B, 3] tangent at the last knot.

    Returns:
        [B, M, 3] tangent vectors, one per knot (in position units per unit
        spline parameter, i.e. per knot interval).
    """
    if start_tangent is None:
        m_start = knots[:, 1:2] - knots[:, 0:1]  # [B, 1, 3]
    else:
        m_start = start_tangent.unsqueeze(1)  # [B, 1, 3]
    if end_tangent is None:
        m_end = knots[:, -1:] - knots[:, -2:-1]  # [B, 1, 3]
    else:
        m_end = end_tangent.unsqueeze(1)  # [B, 1, 3]

    num_knots = knots.shape[1]

    if num_knots == 2:
        return torch.cat([m_start, m_end], dim=1)

    interior = (knots[:, 2:] - knots[:, :-2]) / 2.0  # [B, M-2, 3]
    return torch.cat([m_start, interior, m_end], dim=1)  # [B, M, 3]


def _hermite_eval(knots: Tensor, tangents: Tensor, t: Tensor) -> Tensor:
    """Evaluate a piecewise cubic Hermite spline at parameter values.

    The global parameter ``t`` runs over ``[0, M-1]``; ``floor(t)`` selects the
    span and the fractional part is the local Hermite parameter ``u in [0, 1]``.
    Differentiable w.r.t. ``t`` (the span index is a constant under autograd),
    which the curvature measure relies on.

    Args:
        knots: [B, M, 3] knot positions.
        tangents: [B, M, 3] per-knot tangents (see ``_catmull_rom_tangents``).
        t: [B, T] global parameter values in ``[0, M-1]``.

    Returns:
        [B, T, 3] sampled positions on the spline.
    """
    num_knots = knots.shape[1]
    num_spans = num_knots - 1

    span = torch.floor(t).long().clamp(0, num_spans - 1)  # [B, T]
    u = (t - span).unsqueeze(-1)  # [B, T, 1]

    idx0 = span.unsqueeze(-1).expand(-1, -1, 3)  # [B, T, 3]
    idx1 = (span + 1).unsqueeze(-1).expand(-1, -1, 3)
    p0 = torch.gather(knots, 1, idx0)  # [B, T, 3]
    p1 = torch.gather(knots, 1, idx1)
    m0 = torch.gather(tangents, 1, idx0)
    m1 = torch.gather(tangents, 1, idx1)

    u2 = u * u
    u3 = u2 * u
    h00 = 2 * u3 - 3 * u2 + 1
    h10 = u3 - 2 * u2 + u
    h01 = -2 * u3 + 3 * u2
    h11 = u3 - u2

    return h00 * p0 + h10 * m0 + h01 * p1 + h11 * m1  # [B, T, 3]


def _check_cable_path_def(shape_def: dict[str, Any]) -> None:
    if shape_def.get("points") is None:
        raise ValueError(
            "cable_path requires a 'points' list of [x, y, z] knots. "
            "Example:\n"
            "  type: cable_path\n"
            "  points: [[0, 0, 0], [5, 2, 0], [10, 0, 0]]\n"
            "  radius: 0.5"
        )
    if shape_def.get("radius") is None:
        raise ValueError(
            "cable_path requires a 'radius'. Example:\n"
            "  type: cable_path\n"
            "  points: [[0, 0, 0], [5, 2, 0], [10, 0, 0]]\n"
            "  radius: 0.5"
        )


def _deserialize_points(val: Any, ctx: LoadContext) -> Tensor:
    """Tensorify a YAML knot list to ``[B, N, 3]``, preserving param gradients."""
    return tensorify_control_points(val, ctx.batch_size, ctx.device)


@loadable_shape(
    check_shape_def=_check_cable_path_def,
    deserialize_args={"points": _deserialize_points, "segments": deserialize_int},
)
def cable_path(
    points: Tensor,
    radius: Tensor,
    start_tangent: Tensor | None = None,
    end_tangent: Tensor | None = None,
    segments: int = 64,
) -> Shape:
    """Create a constant-radius cable as a chain of capsules along a spline.

    A cubic Hermite spline is laid through ``points`` (interior tangents from
    the Catmull-Rom finite difference, endpoint tangents from ``start_tangent`` /
    ``end_tangent`` when given, otherwise the one-sided chord difference
    ``P_1 - P_0`` / ``P_{M-1} - P_{M-2}``). The spline is sampled into
    ``segments`` line segments and the SDF is the minimum over the per-segment
    capsule (swept sphere) distances.

    Args:
        points: [B, M, 3] tensor of knot positions (M >= 2) - REQUIRED.
        radius: [B, 1] tensor - constant cable radius - REQUIRED.
        start_tangent: Optional [B, 3] tangent at the first knot. Defaults to the
            one-sided chord difference ``P_1 - P_0`` when None (was zero).
        end_tangent: Optional [B, 3] tangent at the last knot. Defaults to the
            one-sided chord difference ``P_{M-1} - P_{M-2}`` when None (was zero).
        segments: Number of line segments to sample the spline into.

    Returns:
        Shape object that evaluates the cable SDF: [B, N, 3] -> [B, N].

    Raises:
        ValueError: If ``points`` is not [B, M, 3] with M >= 2, ``segments`` < 1,
            or batch sizes disagree.
    """
    knots = _validate_points(points, name="points")  # [B, M, 3]
    radius_t = validate_tensor(radius, vec_size=1, name="radius")  # [B, 1]

    names = ["points", "radius"]
    tensors = [knots, radius_t]
    if start_tangent is not None:
        start_tangent = validate_tensor(start_tangent, vec_size=3, name="start_tangent")
        tensors.append(start_tangent)
        names.append("start_tangent")
    if end_tangent is not None:
        end_tangent = validate_tensor(end_tangent, vec_size=3, name="end_tangent")
        tensors.append(end_tangent)
        names.append("end_tangent")
    batch_size = get_batch_size(*tensors, names=names)

    if not isinstance(segments, int) or segments < 1:
        raise ValueError(f"'segments' must be an int >= 1 (got {segments}).")

    tangents = _catmull_rom_tangents(knots, start_tangent, end_tangent)
    num_spans = knots.shape[1] - 1

    # Sample the spline once (geometry is independent of the query points).
    t_line = torch.linspace(0.0, num_spans, segments + 1, device=knots.device)
    t_samples = t_line.unsqueeze(0).expand(batch_size, -1)  # [B, S+1]
    sample_pts = _hermite_eval(knots, tangents, t_samples)  # [B, S+1, 3]
    seg_a = sample_pts[:, :-1, :].contiguous()  # [B, S, 3]
    seg_b = sample_pts[:, 1:, :].contiguous()  # [B, S, 3]
    radius_bcast = radius_t.view(batch_size, 1, 1)  # [B, 1, 1]

    def sdf_fn(p: Tensor) -> Tensor:
        """Evaluate cable SDF: [B, N, 3] -> [B, N]."""
        p_exp = p.unsqueeze(2)  # [B, N, 1, 3]
        a = seg_a.unsqueeze(1)  # [B, 1, S, 3]
        b = seg_b.unsqueeze(1)  # [B, 1, S, 3]

        pa = p_exp - a  # [B, N, S, 3]
        ba = b - a  # [B, 1, S, 3]
        ba_dot = (ba * ba).sum(dim=-1).clamp(min=1e-12)  # [B, 1, S]
        h = ((pa * ba).sum(dim=-1) / ba_dot).clamp(0.0, 1.0)  # [B, N, S]
        closest = a + h.unsqueeze(-1) * ba  # [B, N, S, 3]
        seg_dist = (p_exp - closest).norm(dim=-1) - radius_bcast  # [B, N, S]

        # Batched min-over-segments (capsule-union), like the SDF-union idiom.
        return seg_dist.min(dim=2).values  # [B, N]

    shape = Shape(sdf_fn, batch_size=batch_size, device=knots.device)

    # Expose the sampled centerline as plain attributes the SDF never reads
    # (SDF-invariant, like datums). Used by ``measure.min_clearance`` to sample
    # the cable without recomputing the spline.
    def centerline_points(num_points: int) -> Tensor:
        """Resample ``num_points`` evenly spaced centerline points: [B, n, 3]."""
        if not isinstance(num_points, int) or num_points < 2:
            raise ValueError(
                f"centerline_points needs num_points >= 2 (got {num_points})."
            )
        line = torch.linspace(0.0, num_spans, num_points, device=knots.device)
        params = line.unsqueeze(0).expand(batch_size, -1)  # [B, n]
        return _hermite_eval(knots, tangents, params)  # [B, n, 3]

    shape.centerline = sample_pts  # [B, segments + 1, 3]
    shape.centerline_points = centerline_points
    return shape
