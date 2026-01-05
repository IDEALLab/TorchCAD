"""blend_union: a rounded union of shapes (kind exp: log-sum-exp; kind cubic: a compact fillet)."""

import math
from collections.abc import Callable
from typing import Any

import torch
from torch import Tensor

from torchcad.core import Shape, TapInfo
from torchcad.datum import merge_datums
from torchcad.loader import assert_at_least_2_shapes, loadable_shape
from torchcad.stdlib.operations.plane_ops import _get_common_plane, _validate_same_plane
from torchcad.utils import validate_batch_sizes, validate_tensor
from torchcad.utils.checks import check

DATUM_POLICY = "merge"
"""Geometry isn't moved: merge child datum namespaces (identity map)."""


def deserialize_float(val: Any) -> float:
    # k should be scalar float, convert if tensorified
    if isinstance(val, Tensor):
        return float(val.squeeze())
    return float(val)


def deserialize_k(val: Any) -> float | Tensor:
    """Deserialize the smooth boolean k: a tensorified value stays a [B, 1] tensor.

    Keeping the tensor (no float() read) lets a tracer record k as a param input.

    Args:
        val: YAML value (a [B, 1] tensor after tensorify_shape_def) or a number.

    Returns:
        The tensor unchanged, or the number as float.
    """
    if isinstance(val, Tensor):
        return val
    return float(val)


def validate_positive(
    value: float | Tensor,
    shapes: list[Shape],
    op_name: str,
    hard_name: str,
    param: str,
) -> None:
    """Check a blend parameter (smooth boolean k, blend radius): a number or a [B, 1] tensor, B = shape batch size,
    > 0.

    The tensor check is traceable (torchcad::check).

    Args:
        value: The parameter.
        shapes: Input shapes (for the batch size).
        op_name: Operation name for messages, e.g. "blend_union".
        hard_name: Hard operation that value = 0 equals, e.g. "union (min)".
        param: The parameter's name in messages ("k" or "radius").

    Raises:
        TypeError: If value is neither a number nor a tensor.
        ValueError: If value has the wrong shape or batch size, or value <= 0.
    """
    note = (
        f"Note: {param}=0 is equivalent to hard {hard_name} but is not differentiable."
    )
    if isinstance(value, Tensor):
        validate_tensor(value, vec_size=1, name=param)
        batch_size = validate_batch_sizes(shapes, op_name)
        if value.shape[0] != batch_size:
            raise ValueError(
                f"{op_name} {param} has batch size {value.shape[0]}, but the shapes have "
                f"batch size {batch_size}. Use a [{batch_size}, 1] tensor or a float."
            )
        check(
            ~(value <= 0), f"{op_name} requires {param} > 0, got {{}}. " + note, [value]
        )
        return
    if not isinstance(value, (int, float)):
        raise TypeError(
            f"{param} must be a number or a [B, 1] tensor, got {type(value).__name__}"
        )
    if value <= 0:
        raise ValueError(f"{op_name} requires {param} > 0, got {value}. " + note)


# blend_union kind -> (its parameter, the other kind's parameter, an example call)
BLEND_UNION_KINDS = {
    "exp": ("k", "radius", "kind='exp', k=5.0"),
    "cubic": ("radius", "k", "kind='cubic', radius=0.05"),
}


EXP_TOL = 1e-4
"""An exp blend of two shapes is the hard min (max) up to EXP_TOL / k where they differ by >= ln(1/EXP_TOL) / k:
-log(1 + exp(-k d)) / k <= exp(-k d) / k. Taps treat it as a cubic blend of that radius. The error is relative
to the blend size 1/k, so it needs no mesh cell size: 1e-4 of the fillet is far below any cell that resolves it."""


def blend_node(
    sdf_fn: Callable[[Tensor], Tensor],
    shapes: list[Shape],
    kind: str,
    radius: Tensor,
    batch_size: int | None,
) -> Shape:
    """A blend node for taps: the strip between its two children is a face of its own ("blend").

    Args:
        sdf_fn: The blend's SDF.
        shapes: Its two children (for plane, device and datums).
        kind: Node kind, one of taps.BLEND_KINDS.
        radius: Blend radius, a 0-dim or [B, 1] tensor.
        batch_size: Batch size of the children.

    Returns:
        The Shape; its tap_info holds the radius per design, [B].
    """
    dev = shapes[0].device
    ones = torch.ones(batch_size or 1, 1, device=dev)
    radius_per_design = (radius * ones).reshape(-1)
    return Shape(
        sdf_fn,
        batch_size=batch_size,
        plane=_get_common_plane(shapes),
        device=dev,
        datums=merge_datums(shapes),
        tap_info=TapInfo(face="blend", kind=kind, radius=radius_per_design),
    )


def exp_radius(k: float | Tensor, device) -> Tensor:
    """Effective radius of an exp blend: ln(1/EXP_TOL) / k (see EXP_TOL)."""
    return math.log(1 / EXP_TOL) / _scalar_tensor(k, device)


def check_shape_def(shape_def: dict[str, Any]) -> None:
    """YAML checks beyond blend_union's own: two or more shapes, and a kind (else Python's missing-argument error)."""
    assert_at_least_2_shapes("blend_union")(shape_def)
    # without a kind, Python stops at the missing argument before blend_union's own message
    if "kind" not in shape_def:
        _check_kind(None, None, None)


def _check_kind(kind: str | None, k: Any, radius: Any) -> None:
    """A known kind with its own parameter only (exp: k, cubic: radius).

    Raises:
        ValueError: An unknown kind, its parameter missing, or the other kind's parameter given.
    """
    if kind not in BLEND_UNION_KINDS:
        raise ValueError(
            f"blend_union requires 'kind': exp (log-sum-exp, with k) or cubic (compact, with radius), got {kind!r}. "
            "Example: kind='cubic', radius=0.05"
        )
    needed, other, example = BLEND_UNION_KINDS[kind]
    given = {"k": k, "radius": radius}
    if given[needed] is None:
        raise ValueError(
            f"blend_union kind {kind} requires '{needed}' (> 0). Example: {example}"
        )
    if given[other] is not None:
        raise ValueError(
            f"blend_union kind {kind} takes '{needed}', not '{other}'. Remove '{other}' (the other kind's)."
        )


@loadable_shape(
    check_shape_def=check_shape_def,
    deserialize_args={"k": deserialize_k, "radius": deserialize_k},
)
def blend_union(
    *shapes: Shape,
    kind: str,
    k: float | Tensor | None = None,
    radius: float | Tensor | None = None,
) -> Shape:
    """
    Compute a blended union of shapes: a rounded join instead of the hard min.

    Two kinds:

    - exp: -log(sum(exp(-k*sdf_i))) / k (logsumexp). Smooth everywhere, any number of shapes. Its blend has
      no edge: every child shifts the surface a little everywhere (by up to ln(m)/k where m children tie).
    - cubic: min(a, b) - h^3 * radius / 6 with h = max(radius - |a - b|, 0) / radius. Exactly two shapes. The
      blend is compact: where |a - b| >= radius the value is the hard min, bit for bit, so faces away from the
      blend keep their exact surface. Where |a - b| < radius the blend strip is the surface: the node is a
      face of its own ("blend") for taps, and a child face owns a point only where mine - other + radius < 0.

    Args:
        *shapes: Two or more Shape objects (cubic: exactly two). For 2D shapes, all in the same plane.
        kind: "exp" or "cubic" (REQUIRED).
        k: exp only, blend sharpness > 0: a float, or a [B, 1] tensor (one k per design; traceable and
           differentiable). Larger k -> sharper. Typical range 2.0 to 50.0; blend size about 1/k.
        radius: cubic only, blend width > 0 in world units: a float or a [B, 1] tensor.

    Returns:
        Shape representing the blended union of all inputs

    Raises:
        ValueError: If fewer than 2 shapes (cubic: not exactly 2), an unknown kind, a missing or extra k/radius,
            k or radius not positive, incompatible batch sizes, or 2D shapes in different planes
        TypeError: If k or radius is neither a number nor a tensor

    Note:
        exp: k=0 would be the hard union (min) but is not differentiable. Where child surfaces (nearly)
        coincide rather than cross (e.g. mirrored halves overlapping at the symmetry plane), the exp blend
        inflates the shared surface outward by ln(m)/k, a seam ridge. Use hard union() for such cases.

    Example:
        >>> s1 = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[0., 0., 0.]]))
        >>> s2 = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[1., 0., 0.]]))
        >>> rounded = blend_union(s1, s2, kind="exp", k=5.0)
        >>> filleted = blend_union(s1, s2, kind="cubic", radius=0.2)
    """
    if len(shapes) < 2:
        raise ValueError(f"blend_union requires at least 2 shapes, got {len(shapes)}")
    _check_kind(kind, k, radius)
    if kind == "exp":
        assert k is not None  # _check_kind
        return _exp_union(list(shapes), k)
    assert radius is not None  # _check_kind
    if len(shapes) != 2:
        raise ValueError(
            f"blend_union kind cubic joins exactly 2 shapes, got {len(shapes)}. Nest them: "
            "blend_union(blend_union(a, b), c)."
        )
    return _cubic_union(shapes[0], shapes[1], radius)


def _scalar_tensor(value: float | Tensor, device) -> Tensor:
    """A float becomes a 0-dim float32 tensor; a [B, 1] tensor is used as is (one value per design)."""
    if isinstance(value, Tensor):
        return value
    return torch.tensor(value, dtype=torch.float32, device=device)


def _exp_union(shapes: list[Shape], k: float | Tensor) -> Shape:
    """The log-sum-exp blend (kind exp)."""
    _validate_same_plane(shapes, "blend_union")
    validate_positive(k, shapes, "blend_union", "union (min)", "k")
    batch_size = validate_batch_sizes(shapes, "blend_union")
    _dev = shapes[0].device
    k_tensor = _scalar_tensor(k, _dev)

    def sdf_fn(p: Tensor) -> Tensor:
        # Evaluate all SDFs: each is [B, N]
        sdfs = [shape(p) for shape in shapes]

        # Stack: [num_shapes, B, N]
        stacked = torch.stack(sdfs, dim=0)

        # Smooth min via logsumexp:
        # smooth_min(a, b) = -log(exp(-k*a) + exp(-k*b)) / k
        #                  = -logsumexp([-k*a, -k*b]) / k
        scaled = -k_tensor * stacked  # [num_shapes, B, N]

        # logsumexp along the shapes dimension
        lse = torch.logsumexp(scaled, dim=0)  # [B, N]

        return -lse / k_tensor

    if len(shapes) == 2:
        return blend_node(sdf_fn, shapes, "blend_exp", exp_radius(k, _dev), batch_size)
    return Shape(
        sdf_fn,
        batch_size=batch_size,
        plane=_get_common_plane(shapes),
        device=_dev,
        datums=merge_datums(shapes),
    )


def _cubic_union(a: Shape, b: Shape, radius: float | Tensor) -> Shape:
    """The compact cubic blend (kind cubic): the hard min where |a - b| >= radius."""
    shapes = [a, b]
    _validate_same_plane(shapes, "blend_union")
    validate_positive(radius, shapes, "blend_union", "union (min)", "radius")
    batch_size = validate_batch_sizes(shapes, "blend_union")
    _dev = a.device
    r_tensor = _scalar_tensor(radius, _dev)

    def sdf_fn(p: Tensor) -> Tensor:
        fa, fb = a(p), b(p)  # [B, N]
        h = torch.clamp(r_tensor - (fa - fb).abs(), min=0.0) / r_tensor
        return torch.minimum(fa, fb) - h**3 * r_tensor / 6.0

    return blend_node(sdf_fn, shapes, "blend_cubic", r_tensor, batch_size)
