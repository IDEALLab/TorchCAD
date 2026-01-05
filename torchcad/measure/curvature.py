"""Curvature / minimum-bend-radius of a cubic Hermite cable path.

The cable geometry is a piecewise cubic Hermite spline (see
``torchcad.stdlib.primitives.cable_path``). Curvature is read off the
parametrization directly via autograd:

    kappa(t) = |r'(t) x r''(t)| / |r'(t)|^3

using the same ``torch.autograd.grad`` idiom as
``isocontour.py:_compute_3d_normals``. The minimum bend radius is
``1 / max_t kappa(t)`` — the tightest curve the cable takes.
"""

import torch
from torch import Tensor

from ..stdlib.primitives import (
    _catmull_rom_tangents,
    _hermite_eval,
    _validate_points,
)


def _derivative_wrt_t(vec: Tensor, t: Tensor) -> Tensor:
    """Component-wise derivative of a sampled vector field w.r.t. ``t``.

    Each sample ``t[b, j]`` is an independent leaf, so for every spatial
    component the gradient of the summed field isolates ``d vec[b, j] / d t[b, j]``.
    The graph is kept alive (``create_graph=True``) so a second call yields the
    second derivative and downstream backprop still flows.

    Args:
        vec: [B, T, 3] sampled vector field (positions, then velocities).
        t: [B, T] leaf parameter tensor with ``requires_grad=True``.

    Returns:
        [B, T, 3] derivative of ``vec`` w.r.t. ``t``.
    """
    comps = []
    for c in range(3):
        (grad_c,) = torch.autograd.grad(
            vec[..., c].sum(),
            t,
            create_graph=True,
            retain_graph=True,
        )
        comps.append(grad_c)  # [B, T]
    return torch.stack(comps, dim=-1)  # [B, T, 3]


def hermite_curvature(
    points: Tensor,
    start_tangent: Tensor | None = None,
    end_tangent: Tensor | None = None,
    n_samples: int = 256,
) -> Tensor:
    """Curvature sampled along a cubic Hermite cable path.

    Args:
        points: [B, M, 3] knot positions (M >= 2).
        start_tangent: Optional [B, 3] tangent at the first knot. Defaults to the
            one-sided chord difference ``P_1 - P_0`` when None (was zero), which
            avoids a spurious endpoint curvature spike.
        end_tangent: Optional [B, 3] tangent at the last knot. Defaults to the
            one-sided chord difference ``P_{M-1} - P_{M-2}`` when None (was zero).
        n_samples: Number of parameter samples along the spline.

    Returns:
        [B, n_samples] curvature ``kappa(t)`` at evenly spaced parameter values.
    """
    knots = _validate_points(points, name="points")
    batch_size, num_knots, _ = knots.shape
    num_spans = num_knots - 1
    device = knots.device

    tangents = _catmull_rom_tangents(knots, start_tangent, end_tangent)

    # Nudge off the exact knot boundaries where floor() is non-differentiable.
    eps = 1e-3
    t_line = torch.linspace(eps, num_spans - eps, n_samples, device=device)
    t = t_line.unsqueeze(0).expand(batch_size, -1).clone().requires_grad_(True)

    pos = _hermite_eval(knots, tangents, t)  # [B, T, 3]
    vel = _derivative_wrt_t(pos, t)  # [B, T, 3]
    acc = _derivative_wrt_t(vel, t)  # [B, T, 3]

    cross = torch.linalg.cross(vel, acc, dim=-1)  # [B, T, 3]
    speed = vel.norm(dim=-1).clamp(min=1e-9)  # [B, T]
    return cross.norm(dim=-1) / speed.pow(3)  # [B, T]


def min_bend_radius(
    points: Tensor,
    start_tangent: Tensor | None = None,
    end_tangent: Tensor | None = None,
    n_samples: int = 256,
) -> Tensor:
    """Minimum bend radius of a cubic Hermite cable path.

    The bend radius is ``1 / kappa``; the minimum corresponds to the tightest
    (max-curvature) point on the spline. For knots on a circle of radius ``R``
    this returns approximately ``R``.

    Args:
        points: [B, M, 3] knot positions (M >= 2).
        start_tangent: Optional [B, 3] tangent at the first knot. Defaults to the
            one-sided chord difference ``P_1 - P_0`` when None (was zero), so the
            minimum is interior-dominated rather than an endpoint-cusp artifact.
        end_tangent: Optional [B, 3] tangent at the last knot. Defaults to the
            one-sided chord difference ``P_{M-1} - P_{M-2}`` when None (was zero).
        n_samples: Number of parameter samples along the spline.

    Returns:
        [B] minimum bend radius per batch element.
    """
    kappa = hermite_curvature(
        points,
        start_tangent=start_tangent,
        end_tangent=end_tangent,
        n_samples=n_samples,
    )  # [B, T]
    kappa_max = kappa.max(dim=1).values.clamp(min=1e-9)  # [B]
    return 1.0 / kappa_max  # [B]
