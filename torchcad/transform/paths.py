"""
Motion paths for shapes.

A Path describes how a Shape moves through a parameterized interval t in [0, 1].

- t = 0  -> shape unchanged (placed)
- t = 1  -> shape with the path's full transform applied

All paths share the same duck-typed interface:

    path.batch_size: int
    path.pose_at(t: [B, 1]) -> (translation: [B, 3], rotation_vector: [B, 3] | None)

The rotation vector is in degrees (direction = axis, length = angle), as ``rotate``'s
rotation_vector. The shape turns about the origin first, then moves by the translation.
``transform_at(t) -> (translation, axis, angle_deg)`` is the older fixed-axis form.

LinearPath:        straight-line translation + linear-in-t rotation.
CubicBezierPath:   cubic Bezier translation (P0 = origin) + linear-in-t rotation.
BSplinePath:       clamped uniform B-spline translation (P0 = origin) + B-spline rotation vectors.

Every path is a clamped uniform B-spline inside (``_Spline``): linear is degree 1, bezier is
degree 3 with 4 points, and a linear-in-t rotation is the same spline over its Greville points.
"""

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from torch import Tensor

from torchcad.core import Shape
from torchcad.stdlib.operations.rotate import rotate
from torchcad.stdlib.operations.translate import translate
from torchcad.utils import get_batch_size, validate_tensor

Axis = Literal["x", "y", "z"]
VALID_AXES: tuple[str, ...] = ("x", "y", "z")


def _validate_rotation_fields(
    rotate_by_axis: Axis | None,
    rotate_by_angle: Tensor | None,
    *,
    translate_anchor: Tensor,
) -> tuple[Axis | None, Tensor | None]:
    """
    Validate rotate_by_axis / rotate_by_angle as a coupled pair.

    Args:
        rotate_by_axis: 'x'/'y'/'z' or None.
        rotate_by_angle: [B, 1] tensor in degrees or None.
        translate_anchor: Reference tensor used for batch-size matching errors.

    Returns:
        Tuple of (axis, angle_tensor) after validation. ``angle_tensor`` is
        validated to [B, 1] when present.
    """
    has_axis = rotate_by_axis is not None
    has_angle = rotate_by_angle is not None
    if has_axis != has_angle:
        raise ValueError(
            "rotate_by_axis and rotate_by_angle must be both set or both None, "
            f"got axis={rotate_by_axis!r}, angle={rotate_by_angle!r}."
        )
    if not has_axis:
        return None, None
    if rotate_by_axis not in VALID_AXES:
        raise ValueError(
            f"rotate_by_axis must be one of {VALID_AXES}, got {rotate_by_axis!r}."
        )
    angle_t = validate_tensor(rotate_by_angle, vec_size=1, name="rotate_by_angle")
    get_batch_size(
        translate_anchor, angle_t, names=["translate_anchor", "rotate_by_angle"]
    )
    return rotate_by_axis, angle_t


@dataclass(frozen=True)
class _Spline:
    """A clamped uniform B-spline over t in [0, 1]: positions and rotation vectors at its control points.

    Attributes:
        points: [B, K, 3] control points (a path's first point is the origin).
        rotations: [B, K, 3] control rotation vectors in degrees, or None (no rotation).
        degree: Polynomial degree, 0 <= degree <= K - 1.
    """

    points: Tensor
    rotations: Tensor | None
    degree: int

    @property
    def knots(self) -> Tensor:
        """[K + degree + 1] knots: degree + 1 zeros, uniform inner knots, degree + 1 ones."""
        count = self.points.shape[1]
        inner = torch.linspace(
            0.0,
            1.0,
            count - self.degree + 1,
            dtype=self.points.dtype,
            device=self.points.device,
        )
        return torch.cat(
            [inner[:1].repeat(self.degree), inner, inner[-1:].repeat(self.degree)]
        )

    @property
    def spans(self) -> int:
        """Number of polynomial pieces (equal width in t)."""
        return self.points.shape[1] - self.degree

    def basis(self, t: Tensor) -> Tensor:
        """Basis values [..., K] at t [...] (Cox-de Boor; t = 1 belongs to the last span)."""
        knots = self.knots
        t = t.to(knots.dtype)
        span = torch.searchsorted(knots, t.detach().contiguous(), right=True) - 1
        span = span.clamp(self.degree, self.points.shape[1] - 1)
        values = torch.nn.functional.one_hot(span, len(knots) - 1).to(knots.dtype)
        t = t.unsqueeze(-1)
        for order in range(1, self.degree + 1):
            low, high = knots[: -order - 1], knots[order:-1]  # u_i, u_(i + order)
            nxt_low, nxt_high = (
                knots[1:-order],
                knots[order + 1 :],
            )  # u_(i + 1), u_(i + order + 1)
            left = _ratio(t - low, high - low) * values[..., :-1]
            right = _ratio(nxt_high - t, nxt_high - nxt_low) * values[..., 1:]
            values = left + right
        return values

    def pose(self, t: Tensor) -> tuple[Tensor, Tensor | None]:
        """Translation [B, M, 3] and rotation vector [B, M, 3] (degrees) or None at t [B, M]."""
        weights = self.basis(
            t
        )  # [B or 1, M, K], broadcast against the control points' batch
        translation = weights @ self.points
        if self.rotations is None:
            return translation, None
        return translation, weights @ self.rotations

    def derivative(self) -> "_Spline":
        """The derivative d/dt as a spline of one degree less (clamped uniform again). Needs degree >= 1."""
        knots = self.knots
        count, degree = self.points.shape[1], self.degree
        width = (
            knots[degree + 1 : count + degree] - knots[1:count]
        )  # u_(i + p + 1) - u_(i + 1), all > 0
        scale = (degree / width)[None, :, None]

        def slope(control: Tensor) -> Tensor:
            return scale * (control[:, 1:] - control[:, :-1])

        rotations = None if self.rotations is None else slope(self.rotations)
        return _Spline(slope(self.points), rotations, degree - 1)

    def speed_bound(self, t_lo: Tensor, t_hi: Tensor) -> tuple[Tensor, Tensor | None]:
        """Upper bounds of |p'(t)| and of the angular speed |omega(t)| (rad) over each slab [t_lo, t_hi].

        A B-spline stays in the convex hull of the control points whose support meets the slab, so the
        largest such derivative control point bounds the speed. The angular speed is at most |w'(t)|
        (the rotation vector's rate; the SO(3) Jacobian has norm <= 1).

        Args:
            t_lo: [S] slab starts.
            t_hi: [S] slab ends.

        Returns:
            ([B, S] translation speed bound, [B, S] angular speed bound or None), detached.
        """
        if self.degree == 0:
            zeros = self.points.new_zeros(self.points.shape[0], len(t_lo))
            return zeros, (None if self.rotations is None else zeros)
        slope = self.derivative()
        knots = self.knots
        count = slope.points.shape[1]
        start = knots[
            1 : count + 1
        ]  # support of derivative control point i: [u_(i + 1), u_(i + p + 1)]
        end = knots[self.degree + 1 : count + self.degree + 1]
        active = (start[None, :] < t_hi[:, None]) & (
            end[None, :] > t_lo[:, None]
        )  # [S, count]

        def bound(control: Tensor) -> Tensor:
            norms = control.detach().norm(dim=-1)  # [B, count]
            return torch.where(active[None], norms[:, None, :], 0.0).amax(-1)

        rotation = (
            None
            if slope.rotations is None
            else bound(slope.rotations) * (math.pi / 180.0)
        )
        return bound(slope.points), rotation

    def bending_energy(self) -> Tensor:
        """Integral over t in [0, 1] of |p''(t)|^2, exact (Gauss-Legendre per span). [B]; 0 below degree 2."""
        if self.degree < 2:
            return self.points.new_zeros(self.points.shape[0])
        curvature = self.derivative().derivative()
        nodes, weights = _gauss_legendre(max(1, self.degree - 1), self.points)
        width = 1.0 / self.spans
        starts = (
            torch.arange(self.spans, dtype=self.points.dtype, device=self.points.device)
            * width
        )
        t = (starts[:, None] + width * (nodes[None, :] + 1) / 2).reshape(
            1, -1
        )  # [1, spans * n]
        t = t.expand(self.points.shape[0], -1)
        second, _ = curvature.pose(t)  # [B, spans * n, 3]
        quadrature = (weights * width / 2).repeat(self.spans)  # [spans * n]
        return ((second * second).sum(-1) * quadrature).sum(-1)


def turn(points: Tensor, rotation_vector: Tensor) -> Tensor:
    """R(rotation_vector) applied to points [..., 3]; rotation_vector [..., 3] in degrees (Rodrigues, as ``rotate``).

    A zero vector is the identity, with finite slopes."""
    w = rotation_vector * (torch.pi / 180.0)
    squared = (w * w).sum(-1, keepdim=True)
    nonzero = squared > 0
    theta = torch.sqrt(torch.where(nonzero, squared, 1.0))  # no sqrt'(0) in the graph
    half_sinc = torch.sin(theta / 2) / (theta / 2)
    sinc = torch.where(nonzero, torch.sin(theta) / theta, 1.0)
    versine = torch.where(
        nonzero, half_sinc * half_sinc / 2, 0.5
    )  # (1 - cos theta) / theta^2
    w, points = torch.broadcast_tensors(w, points)
    along = (w * points).sum(-1, keepdim=True) * w
    return (
        points * (1 - squared * versine)
        + torch.cross(w, points, dim=-1) * sinc
        + along * versine
    )


def _ratio(top: Tensor, bottom: Tensor) -> Tensor:
    """top / bottom, 0 where bottom is 0 (a zero-width knot span in Cox-de Boor)."""
    safe = torch.where(bottom > 0, bottom, torch.ones_like(bottom))
    return torch.where(bottom > 0, top / safe, torch.zeros_like(top))


def _gauss_legendre(count: int, like: Tensor) -> tuple[Tensor, Tensor]:
    """Gauss-Legendre nodes and weights on [-1, 1] with dtype and device of like."""
    nodes, weights = np.polynomial.legendre.leggauss(count)
    return (
        torch.as_tensor(nodes, dtype=like.dtype, device=like.device),
        torch.as_tensor(weights, dtype=like.dtype, device=like.device),
    )


def _with_origin(points: list[Tensor]) -> Tensor:
    """[B, K, 3] control points: the origin, then the given [B, 3] points."""
    return torch.stack([torch.zeros_like(points[0]), *points], dim=1)


def _linear_rotation(
    axis: Axis | None, angle: Tensor | None, spline: _Spline
) -> _Spline:
    """spline with the fixed-axis rotation angle(t) = t * angle as rotation vectors at its Greville points.

    A B-spline over its Greville abscissae reproduces t exactly, so the angle stays linear in t.
    """
    if axis is None or angle is None:
        return spline
    count, degree = spline.points.shape[1], spline.degree
    knots = spline.knots
    greville = (
        torch.stack([knots[i + 1 : i + degree + 1].mean() for i in range(count)])
        if degree
        else knots[:count]
    )
    unit = torch.zeros(3, dtype=angle.dtype, device=angle.device)
    unit[VALID_AXES.index(axis)] = 1.0
    rotations = (
        angle[:, None, :] * greville.to(angle.dtype)[None, :, None] * unit
    )  # [B, K, 3]
    return _Spline(spline.points, rotations, degree)


@dataclass
class LinearPath:
    """
    Linear path: translation grows linearly in t, rotation angle grows linearly in t.

    Attributes:
        translate_by: [B, 3] tensor. Total translation applied at t = 1.
        rotate_by_axis: 'x' / 'y' / 'z' or None. Rotation axis.
        rotate_by_angle: [B, 1] tensor in DEGREES or None. Total rotation angle at t = 1.

    Both rotation fields are either both set or both None.

    Examples:
        >>> path = LinearPath(translate_by=torch.tensor([[2., 0., 0.]]))
        >>> path = LinearPath(
        ...     translate_by=torch.tensor([[2., 0., 0.]]),
        ...     rotate_by_axis='z',
        ...     rotate_by_angle=torch.tensor([[45.]]),
        ... )
    """

    translate_by: Tensor
    rotate_by_axis: Axis | None = None
    rotate_by_angle: Tensor | None = None

    def __post_init__(self) -> None:
        self.translate_by = validate_tensor(
            self.translate_by, vec_size=3, name="translate_by"
        )
        self.rotate_by_axis, self.rotate_by_angle = _validate_rotation_fields(
            self.rotate_by_axis,
            self.rotate_by_angle,
            translate_anchor=self.translate_by,
        )

    @property
    def batch_size(self) -> int:
        return self.translate_by.shape[0]

    def transform_at(self, t: Tensor) -> tuple[Tensor, Axis | None, Tensor | None]:
        """
        Partial transform at parameter t.

        Args:
            t: [B, 1] tensor (any real value; conventionally [0, 1]).

        Returns:
            (translation [B, 3], axis | None, angle_deg [B, 1] | None).
        """
        t_t = validate_tensor(t, vec_size=1, name="t")
        get_batch_size(self.translate_by, t_t, names=["translate_by", "t"])
        translation = t_t * self.translate_by  # [B, 1] * [B, 3] -> [B, 3]
        if self.rotate_by_angle is None:
            return translation, None, None
        return translation, self.rotate_by_axis, t_t * self.rotate_by_angle

    def pose_at(self, t: Tensor) -> tuple[Tensor, Tensor | None]:
        """Translation [B, 3] and rotation vector [B, 3] (degrees) or None at t [B, 1]."""
        return _pose_at(self, t)

    def _spline(self) -> _Spline:
        """This path as a degree 1 B-spline."""
        spline = _Spline(_with_origin([self.translate_by]), None, 1)
        return _linear_rotation(self.rotate_by_axis, self.rotate_by_angle, spline)


@dataclass
class CubicBezierPath:
    """
    Cubic Bezier path with P0 implicit at the origin.

    Position at parameter t is

        translation(t) = 3 (1 - t)^2 t * p1
                        + 3 (1 - t)   t^2 * p2
                        +                t^3 * p3

    At t = 0 the translation is the zero vector (identity transform on the
    shape); at t = 1 the translation equals p3. p1 and p2 bend the curve.

    Optional rotation uses the same linear-in-t rule as LinearPath: fixed
    axis, ``angle(t) = t * rotate_by_angle``.

    Attributes:
        p1: [B, 3] tensor. First control point (off-anchor).
        p2: [B, 3] tensor. Second control point.
        p3: [B, 3] tensor. End point (== translation at t = 1).
        rotate_by_axis: 'x' / 'y' / 'z' or None.
        rotate_by_angle: [B, 1] tensor in DEGREES or None.

    Examples:
        >>> path = CubicBezierPath(
        ...     p1=torch.tensor([[0., 0., 20.]]),
        ...     p2=torch.tensor([[15., 0., 45.]]),
        ...     p3=torch.tensor([[25., 0., 60.]]),
        ... )
    """

    p1: Tensor
    p2: Tensor
    p3: Tensor
    rotate_by_axis: Axis | None = None
    rotate_by_angle: Tensor | None = None

    def __post_init__(self) -> None:
        self.p1 = validate_tensor(self.p1, vec_size=3, name="p1")
        self.p2 = validate_tensor(self.p2, vec_size=3, name="p2")
        self.p3 = validate_tensor(self.p3, vec_size=3, name="p3")
        get_batch_size(self.p1, self.p2, self.p3, names=["p1", "p2", "p3"])
        self.rotate_by_axis, self.rotate_by_angle = _validate_rotation_fields(
            self.rotate_by_axis,
            self.rotate_by_angle,
            translate_anchor=self.p1,
        )

    @property
    def batch_size(self) -> int:
        return self.p1.shape[0]

    def transform_at(self, t: Tensor) -> tuple[Tensor, Axis | None, Tensor | None]:
        """
        Partial transform at parameter t.

        Args:
            t: [B, 1] tensor of path parameters.

        Returns:
            (translation [B, 3], axis | None, angle_deg [B, 1] | None).
        """
        t_t = validate_tensor(t, vec_size=1, name="t")
        get_batch_size(self.p1, t_t, names=["p1", "t"])
        one_minus_t = 1.0 - t_t  # [B, 1]
        w1 = 3.0 * one_minus_t * one_minus_t * t_t  # [B, 1]
        w2 = 3.0 * one_minus_t * t_t * t_t  # [B, 1]
        w3 = t_t * t_t * t_t  # [B, 1]
        translation = w1 * self.p1 + w2 * self.p2 + w3 * self.p3  # [B, 3]
        if self.rotate_by_angle is None:
            return translation, None, None
        return translation, self.rotate_by_axis, t_t * self.rotate_by_angle

    def pose_at(self, t: Tensor) -> tuple[Tensor, Tensor | None]:
        """Translation [B, 3] and rotation vector [B, 3] (degrees) or None at t [B, 1]."""
        return _pose_at(self, t)

    def _spline(self) -> _Spline:
        """This path as a degree 3 B-spline with 4 control points (the Bezier form)."""
        spline = _Spline(_with_origin([self.p1, self.p2, self.p3]), None, 3)
        return _linear_rotation(self.rotate_by_axis, self.rotate_by_angle, spline)


@dataclass
class BSplinePath:
    """
    Clamped uniform B-spline path with P0 implicit at the origin.

    The curve starts at the origin (t = 0, the shape as placed) and ends at the last point (t = 1).
    The inner knot spans share t equally. Optional rotations: one rotation vector per point
    (degrees, direction = axis, length = angle, as ``rotate``'s rotation_vector), blended by the
    same B-spline. The start rotation is the identity. The shape turns about its origin, then moves.
    Neighbouring rotations near 180 degrees apart can make a detour.

    Attributes:
        points: [B, K - 1, 3] tensor. Control points after the origin; the last one is the end.
        degree: Polynomial degree, 1 <= degree <= K - 1.
        rotations: [B, K - 1, 3] tensor of rotation vectors in DEGREES, or None.

    Examples:
        >>> path = BSplinePath(
        ...     points=torch.tensor([[[0., 0., 1.], [1., 0., 2.], [2., 0., 2.]]]),
        ...     degree=2,
        ... )
    """

    points: Tensor
    degree: int
    rotations: Tensor | None = None

    def __post_init__(self) -> None:
        if (
            not isinstance(self.points, Tensor)
            or self.points.dim() != 3
            or self.points.shape[2] != 3
        ):
            raise ValueError(
                f"BSplinePath points must be a [B, K - 1, 3] tensor, got "
                f"{list(self.points.shape) if isinstance(self.points, Tensor) else type(self.points).__name__}."
            )
        if (
            isinstance(self.degree, bool)
            or not isinstance(self.degree, int)
            or self.degree < 1
        ):
            raise ValueError(
                f"BSplinePath degree must be an int >= 1, got {self.degree!r}."
            )
        if self.points.shape[1] < self.degree:
            raise ValueError(
                f"BSplinePath of degree {self.degree} needs at least {self.degree} points "
                f"(the origin is the first control point), got {self.points.shape[1]}."
            )
        if self.rotations is not None and (
            not isinstance(self.rotations, Tensor)
            or self.rotations.shape != self.points.shape
        ):
            raise ValueError(
                f"BSplinePath rotations must be a tensor of the points' shape {list(self.points.shape)} "
                f"(one rotation vector per point), got "
                f"{list(self.rotations.shape) if isinstance(self.rotations, Tensor) else type(self.rotations).__name__}."
            )

    @property
    def batch_size(self) -> int:
        return self.points.shape[0]

    def transform_at(self, t: Tensor) -> tuple[Tensor, Axis | None, Tensor | None]:
        """
        Partial transform at parameter t, fixed-axis form (only without rotations; else use pose_at).

        Args:
            t: [B, 1] tensor of path parameters.

        Returns:
            (translation [B, 3], None, None).
        """
        if self.rotations is not None:
            raise ValueError(
                "BSplinePath with rotations turns about a changing axis: use pose_at(t), "
                "which returns (translation, rotation_vector)."
            )
        translation, _ = self.pose_at(t)
        return translation, None, None

    def pose_at(self, t: Tensor) -> tuple[Tensor, Tensor | None]:
        """Translation [B, 3] and rotation vector [B, 3] (degrees) or None at t [B, 1]."""
        return _pose_at(self, t)

    def _spline(self) -> _Spline:
        """This path as a _Spline (the origin prepended to points and rotations)."""
        rotations = None
        if self.rotations is not None:
            rotations = torch.cat(
                [torch.zeros_like(self.rotations[:, :1]), self.rotations], dim=1
            )
        points = torch.cat([torch.zeros_like(self.points[:, :1]), self.points], dim=1)
        return _Spline(points, rotations, self.degree)


def _pose_at(
    path: "LinearPath | CubicBezierPath | BSplinePath", t: Tensor
) -> tuple[Tensor, Tensor | None]:
    """pose_at of any path through its spline: t [B, 1] -> ([B, 3], [B, 3] | None)."""
    t_t = validate_tensor(t, vec_size=1, name="t")
    spline = path._spline()
    get_batch_size(spline.points, t_t, names=["path", "t"])
    translation, rotation = spline.pose(t_t)
    return translation[:, 0], (None if rotation is None else rotation[:, 0])


# Anything with the same duck-typed interface as LinearPath / CubicBezierPath / BSplinePath
# is accepted by move_along_path and render_path.
Path = "LinearPath | CubicBezierPath | BSplinePath"


def move_along_path(shape: Shape, path, t: Tensor) -> Shape:
    """
    Apply a path's transform at parameter t to a shape.

    Composes the existing ``translate`` and ``rotate`` primitives. Rotation is
    applied first (about the origin), then translation.

    Args:
        shape: Shape to move.
        path: Any object exposing ``pose_at(t) -> (translation, rotation_vector)``.
        t: [B, 1] tensor of path parameters.

    Returns:
        Transformed Shape.
    """
    translation, rotation = path.pose_at(t)
    out = shape
    if rotation is not None:
        out = rotate(out, rotation_vector=rotation)
    out = translate(out, offset=translation)
    return out


def sample_path(path, n_frames: int, device=None) -> Tensor:
    """
    Generate n_frames evenly spaced t values in [0, 1] for the given path.

    Args:
        path: Any object exposing ``batch_size`` (used for the leading dim).
        n_frames: Number of frames (>= 2).
        device: Optional device override.

    Returns:
        [B, n_frames] tensor of t values.
    """
    if n_frames < 2:
        raise ValueError(f"n_frames must be >= 2, got {n_frames}.")
    if device is None:
        # Try to infer device from one of the path's tensors.
        for attr in ("translate_by", "p1", "points"):
            t_attr = getattr(path, attr, None)
            if isinstance(t_attr, Tensor):
                device = t_attr.device
                break
    ts = torch.linspace(0.0, 1.0, n_frames, device=device)
    return ts.unsqueeze(0).expand(path.batch_size, -1)


PathFactory = Callable[..., object]
PATH_FACTORIES: dict[str, PathFactory] = {
    "linear": LinearPath,
    "bezier": CubicBezierPath,
    "bspline": BSplinePath,
}
"""Registry of path types loadable from YAML config."""
