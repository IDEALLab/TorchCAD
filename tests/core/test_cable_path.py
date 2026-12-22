"""Tests for the cable_path primitive and the cable curvature measure (Phase 1).

Run with: python -m pytest tests/core/test_cable_path.py -v
"""

import math
import os
import sys
from pathlib import Path

import pytest

# Enable MPS fallback for torch.unique on Apple Silicon
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import torch

from torchcad import CADProgram
from torchcad.loader import load_yaml, validate_shapes
from torchcad.measure import hermite_curvature, min_bend_radius
from torchcad.stdlib import cable_path

CABLE_YAML = "tests/programs/core/yaml/cable_path.yaml"


def _circular_arc(radius: float, num_knots: int, arc: float = math.pi):
    """Build knots + matching endpoint tangents for a circular arc.

    Knots lie on a circle of the given radius in the xy-plane; endpoint
    tangents use the ideal circular velocity magnitude ``R * dtheta`` so the
    Hermite spline closely approximates the circle.

    Returns:
        (points [1, N, 3], start_tangent [1, 3], end_tangent [1, 3])
    """
    thetas = [arc * i / (num_knots - 1) for i in range(num_knots)]
    dtheta = arc / (num_knots - 1)
    pts = [[radius * math.cos(t), radius * math.sin(t), 0.0] for t in thetas]
    scale = radius * dtheta
    start = [[-scale * math.sin(thetas[0]), scale * math.cos(thetas[0]), 0.0]]
    end = [[-scale * math.sin(thetas[-1]), scale * math.cos(thetas[-1]), 0.0]]
    return (
        torch.tensor([pts]),
        torch.tensor(start),
        torch.tensor(end),
    )


def test_min_bend_radius_matches_circular_arc():
    """min_bend_radius of a circular-arc control set approximates R."""
    radius = 2.0
    points, start_t, end_t = _circular_arc(radius, num_knots=25, arc=math.pi)

    mbr = min_bend_radius(points, start_tangent=start_t, end_tangent=end_t)

    assert mbr.shape == (1,)
    # Cubic-Hermite + Catmull-Rom discretisation of a circle: within ~5%.
    assert mbr.item() == pytest.approx(radius, rel=0.05)


def test_min_bend_radius_default_tangents_no_endpoint_cusp():
    """Default (unsupplied) endpoint tangents must not cusp at the ends.

    With the old zero-velocity endpoint default, a curved Hermite path spikes
    in curvature at the first/last sample, so min_bend_radius collapses to a
    meaningless endpoint artifact (~0.094 for the repro path). The one-sided
    chord-difference default keeps the endpoint span at the interior scale, so
    the result is interior-dominated and within a reasonable factor of R.
    """
    radius = 2.0
    # Same circular-arc knots, but DO NOT supply endpoint tangents.
    points, _start_t, _end_t = _circular_arc(radius, num_knots=25, arc=math.pi)

    mbr = min_bend_radius(points).item()  # default tangents
    kappa_max = hermite_curvature(points, n_samples=256).max().item()

    # Far above the old endpoint-cusp artifact (~0.094) and sensible vs R.
    assert mbr > 0.5  # >5x the old artifact
    assert 0.5 < mbr < 2.0 * radius  # interior-dominated, near R (~1.09)
    # No endpoint spike: the old cusp gave kappa_max ~10.6 here.
    assert kappa_max < 2.0


def test_curvature_matches_analytic_circle():
    """Sampled curvature kappa(t) approximates the analytic 1/R."""
    radius = 2.0
    points, start_t, end_t = _circular_arc(radius, num_knots=25, arc=math.pi)

    kappa = hermite_curvature(
        points, start_tangent=start_t, end_tangent=end_t, n_samples=128
    )

    assert kappa.shape == (1, 128)
    assert kappa.max().item() == pytest.approx(1.0 / radius, rel=0.05)


def test_cable_path_sdf_signs():
    """Centerline/inside points are negative, far points positive."""
    radius = 0.3
    points, start_t, end_t = _circular_arc(2.0, num_knots=25, arc=math.pi)
    cable = cable_path(
        points=points,
        radius=torch.tensor([[radius]]),
        start_tangent=start_t,
        end_tangent=end_t,
    )

    # A knot on the centerline -> sdf ~= -radius (inside).
    centerline = points[:, points.shape[1] // 2, :]  # [1, 3]
    sdf_center = cable(centerline)
    assert sdf_center.shape == (1, 1)
    assert sdf_center.item() < 0.0
    assert sdf_center.item() == pytest.approx(-radius, abs=1e-3)

    # A point far from the cable -> positive.
    far = torch.tensor([[10.0, 10.0, 10.0]])
    assert cable(far).item() > 0.0


def test_cable_path_sdf_finite_on_grid():
    """SDF evaluates to finite values over a grid of points."""
    points, start_t, end_t = _circular_arc(2.0, num_knots=9, arc=math.pi)
    cable = cable_path(
        points=points,
        radius=torch.tensor([[0.3]]),
        start_tangent=start_t,
        end_tangent=end_t,
    )
    grid = torch.rand(1000, 3) * 6.0 - 3.0
    values = cable(grid)
    assert values.shape == (1, 1000)
    assert torch.isfinite(values).all()


def test_cable_path_yaml_validates_and_builds():
    """The example YAML passes validate_shapes and builds a Shape."""
    config = load_yaml(CABLE_YAML)
    validate_shapes(config)  # should not raise

    prog = CADProgram.load_from_yaml(CABLE_YAML)
    shape = prog._build_single_shape("wire", config["shapes"])
    assert shape.batch_size == 1

    # Knot on the centerline is inside the cable (radius 0.5 in the YAML).
    mid = torch.tensor([[3.5355, 3.5355, 0.0]])
    assert prog(mid).item() < 0.0


def test_cable_path_rejects_too_few_knots():
    """A single knot is rejected with a clear error."""
    with pytest.raises(ValueError, match="at least 2 knots"):
        cable_path(
            points=torch.zeros(1, 1, 3),
            radius=torch.tensor([[0.5]]),
        )


def test_cable_path_rejects_non_tensor_points():
    """Passing a raw list (Python API) is rejected; YAML auto-converts."""
    with pytest.raises(TypeError, match="tensor"):
        cable_path(
            points=[[0, 0, 0], [1, 0, 0]],
            radius=torch.tensor([[0.5]]),
        )
