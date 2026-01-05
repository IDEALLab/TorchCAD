"""Minimum clearance between a cable centerline and an obstacle Shape.

The cable exposes its sampled centerline as a plain ``centerline`` attribute
(and a ``centerline_points`` resampler) -- see
``torchcad.stdlib.primitives.cable_path`` / ``torchcad.stdlib.operations.cable``.
``min_clearance`` reads those points and evaluates the obstacle's SDF at them, so
it never recomputes the spline. The per-batch minimum is the smallest signed
distance from any centerline point to the obstacle surface: positive means the
centerline clears the obstacle, <= 0 means it touches or penetrates it.

Note this measures clearance of the cable *centerline*, not the cable surface;
subtract the cable radius for a surface-to-surface clearance.
"""

from torch import Tensor

from torchcad.core import Shape


def min_clearance(
    cable: Shape,
    obstacle: Shape,
    n_samples: int | None = None,
) -> Tensor:
    """Minimum signed distance from a cable centerline to an obstacle.

    Args:
        cable: A cable Shape built by ``cable`` / ``cable_path``; it must carry a
            ``centerline`` attribute (``[B, S, 3]``) and, if ``n_samples`` is
            given, a ``centerline_points`` resampler.
        obstacle: The Shape to measure clearance against. Its ``sdf_fn`` is
            evaluated at the centerline points: ``[B, N, 3] -> [B, N]``.
        n_samples: Optional number of centerline points to resample. ``None``
            uses the cable's precomputed ``centerline`` (one point per segment
            boundary).

    Returns:
        ``[B]`` tensor: per-batch minimum signed distance. ``> 0`` means the
        centerline clears the obstacle; ``<= 0`` means it touches/penetrates.

    Raises:
        ValueError: If ``cable`` exposes no centerline, or if ``n_samples`` is
            requested but the cable has no ``centerline_points`` resampler.
    """
    if n_samples is not None:
        resampler = getattr(cable, "centerline_points", None)
        if resampler is None:
            raise ValueError(
                "min_clearance(n_samples=...) needs a cable with a "
                "'centerline_points' resampler. Build it with the 'cable' op or "
                "'cable_path', or drop n_samples to use the stored centerline."
            )
        points = resampler(n_samples)  # [B, n, 3]
    else:
        points = getattr(cable, "centerline", None)
        if points is None:
            raise ValueError(
                "min_clearance requires a cable Shape with a '.centerline' "
                "attribute. Build it with the 'cable' op or 'cable_path'."
            )

    distances = obstacle.sdf_fn(points)  # [B, N]
    return distances.min(dim=1).values  # [B]
