"""Tests for torchcad.transform.paths."""

import pytest
import torch

from torchcad.stdlib import box, sphere, translate
from torchcad.transform import (
    CubicBezierPath,
    LinearPath,
    move_along_path,
    sample_path,
)


def _sphere(center=(0.0, 0.0, 0.0), radius=1.0, batch=1):
    return sphere(
        radius=torch.tensor([[radius]] * batch),
        center=torch.tensor([list(center)] * batch),
    )


def _box(size=(1.0, 1.0, 1.0), center=(0.0, 0.0, 0.0), batch=1):
    return box(
        size=torch.tensor([list(size)] * batch),
        center=torch.tensor([list(center)] * batch),
    )


def _query_points(batch=1):
    pts = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [-1.0, 0.5, 0.2],
            [3.0, 0.0, 0.0],
        ]
    )
    return pts.unsqueeze(0).expand(batch, -1, -1).contiguous()


# ---- construction ----


def test_translation_only():
    path = LinearPath(translate_by=torch.tensor([[2.0, 0.0, 0.0]]))
    assert path.batch_size == 1
    assert path.rotate_by_axis is None
    assert path.rotate_by_angle is None


def test_translation_and_rotation():
    path = LinearPath(
        translate_by=torch.tensor([[2.0, 0.0, 0.0]]),
        rotate_by_axis="z",
        rotate_by_angle=torch.tensor([[45.0]]),
    )
    assert path.batch_size == 1


def test_partial_rotation_axis_only_raises():
    with pytest.raises(ValueError, match="rotate_by_axis and rotate_by_angle"):
        LinearPath(
            translate_by=torch.tensor([[1.0, 0.0, 0.0]]),
            rotate_by_axis="z",
        )


def test_partial_rotation_angle_only_raises():
    with pytest.raises(ValueError, match="rotate_by_axis and rotate_by_angle"):
        LinearPath(
            translate_by=torch.tensor([[1.0, 0.0, 0.0]]),
            rotate_by_angle=torch.tensor([[45.0]]),
        )


def test_invalid_axis_raises():
    with pytest.raises(ValueError, match="rotate_by_axis must be one of"):
        LinearPath(
            translate_by=torch.tensor([[1.0, 0.0, 0.0]]),
            rotate_by_axis="w",
            rotate_by_angle=torch.tensor([[45.0]]),
        )


def test_batch_size_mismatch_raises():
    with pytest.raises(ValueError):
        LinearPath(
            translate_by=torch.tensor([[1.0, 0.0, 0.0]]),
            rotate_by_axis="z",
            rotate_by_angle=torch.tensor([[45.0], [90.0]]),
        )


# ---- math: t=0 identity ----


def test_t0_identity_translation_only():
    shape = _sphere()
    path = LinearPath(translate_by=torch.tensor([[2.0, 0.0, 0.0]]))
    moved = move_along_path(shape, path, t=torch.tensor([[0.0]]))

    pts = _query_points()
    torch.testing.assert_close(shape(pts), moved(pts))


def test_t0_identity_with_rotation():
    shape = _box(size=(2.0, 1.0, 1.0))
    path = LinearPath(
        translate_by=torch.tensor([[2.0, 0.0, 0.0]]),
        rotate_by_axis="z",
        rotate_by_angle=torch.tensor([[90.0]]),
    )
    moved = move_along_path(shape, path, t=torch.tensor([[0.0]]))

    pts = _query_points()
    torch.testing.assert_close(shape(pts), moved(pts))


# ---- math: t=1 equals manual end-transform ----


def test_t1_equals_manual_translation():
    shape = _sphere()
    delta = torch.tensor([[2.0, 0.5, -1.0]])
    path = LinearPath(translate_by=delta)

    moved = move_along_path(shape, path, t=torch.tensor([[1.0]]))
    manual = translate(shape, offset=delta)

    pts = _query_points()
    torch.testing.assert_close(moved(pts), manual(pts))


def test_t_midway_translation():
    shape = _sphere()
    delta = torch.tensor([[2.0, 0.0, 0.0]])
    path = LinearPath(translate_by=delta)

    moved = move_along_path(shape, path, t=torch.tensor([[0.5]]))
    manual = translate(shape, offset=delta * 0.5)

    pts = _query_points()
    torch.testing.assert_close(moved(pts), manual(pts))


# ---- gradient flow ----


def test_gradient_flows_through_translate_by():
    shape = _sphere()
    delta = torch.tensor([[2.0, 0.0, 0.0]], requires_grad=True)
    path = LinearPath(translate_by=delta)
    moved = move_along_path(shape, path, t=torch.tensor([[0.7]]))

    # SDF at origin depends on path offset -> gradient must flow.
    val = moved(torch.tensor([[[0.0, 0.0, 0.0]]])).sum()
    val.backward()
    assert delta.grad is not None
    assert delta.grad.abs().sum() > 0


def test_gradient_flows_through_rotate_by_angle():
    shape = _box(size=(2.0, 1.0, 1.0))
    angle = torch.tensor([[45.0]], requires_grad=True)
    path = LinearPath(
        translate_by=torch.tensor([[0.0, 0.0, 0.0]]),
        rotate_by_axis="z",
        rotate_by_angle=angle,
    )
    moved = move_along_path(shape, path, t=torch.tensor([[1.0]]))

    # Query off-axis so rotation actually shifts the SDF.
    val = moved(torch.tensor([[[1.0, 0.5, 0.0]]])).sum()
    val.backward()
    assert angle.grad is not None
    assert angle.grad.abs().item() > 0


# ---- batching ----


def test_batched_paths_independent():
    shape = _sphere(batch=2)
    delta = torch.tensor([[2.0, 0.0, 0.0], [0.0, 3.0, 0.0]])
    path = LinearPath(translate_by=delta)
    moved = move_along_path(shape, path, t=torch.tensor([[1.0], [1.0]]))

    # Probe each batch element at the point its own end-translation lands the origin.
    pts = torch.tensor([[[2.0, 0.0, 0.0]], [[0.0, 3.0, 0.0]]])
    sd = moved(pts)
    # Both batches should see the sphere center at their probe point -> sd == -1.
    torch.testing.assert_close(sd, torch.tensor([[-1.0], [-1.0]]))


def test_batched_t_independent():
    shape = _sphere(batch=2)
    delta = torch.tensor([[2.0, 0.0, 0.0], [2.0, 0.0, 0.0]])
    path = LinearPath(translate_by=delta)
    moved_t0 = move_along_path(shape, path, t=torch.tensor([[0.0], [1.0]]))
    pts = torch.tensor([[[0.0, 0.0, 0.0]], [[2.0, 0.0, 0.0]]])
    # batch 0 at t=0: sphere at origin, point at origin -> -1
    # batch 1 at t=1: sphere shifted to (2,0,0), point at (2,0,0) -> -1
    torch.testing.assert_close(moved_t0(pts), torch.tensor([[-1.0], [-1.0]]))


# ---- sample_path helper ----


def test_sample_path_endpoints():
    path = LinearPath(translate_by=torch.tensor([[2.0, 0.0, 0.0]]))
    ts = sample_path(path, n_frames=5)
    assert ts.shape == (1, 5)
    assert ts[0, 0].item() == 0.0
    assert ts[0, -1].item() == 1.0


def test_sample_path_requires_two_frames():
    path = LinearPath(translate_by=torch.tensor([[2.0, 0.0, 0.0]]))
    with pytest.raises(ValueError, match="n_frames must be >= 2"):
        sample_path(path, n_frames=1)


# ===========================================================================
# CubicBezierPath
# ===========================================================================


def _bezier_path(p1=(0.0, 0.0, 2.0), p2=(3.0, 0.0, 4.0), p3=(5.0, 0.0, 5.0), batch=1):
    return CubicBezierPath(
        p1=torch.tensor([list(p1)] * batch),
        p2=torch.tensor([list(p2)] * batch),
        p3=torch.tensor([list(p3)] * batch),
    )


def test_bezier_construction():
    path = _bezier_path()
    assert path.batch_size == 1
    assert path.rotate_by_axis is None


def test_bezier_t0_is_identity():
    shape = _sphere()
    path = _bezier_path()
    moved = move_along_path(shape, path, t=torch.tensor([[0.0]]))
    pts = _query_points()
    torch.testing.assert_close(shape(pts), moved(pts))


def test_bezier_t1_translation_equals_p3():
    shape = _sphere()
    p3 = (5.0, 0.0, 5.0)
    path = _bezier_path(p3=p3)
    moved = move_along_path(shape, path, t=torch.tensor([[1.0]]))
    manual = translate(shape, offset=torch.tensor([list(p3)]))
    pts = _query_points()
    torch.testing.assert_close(moved(pts), manual(pts))


def test_bezier_midpoint_matches_formula():
    p1 = torch.tensor([[0.0, 0.0, 2.0]])
    p2 = torch.tensor([[3.0, 0.0, 4.0]])
    p3 = torch.tensor([[5.0, 0.0, 5.0]])
    path = CubicBezierPath(p1=p1, p2=p2, p3=p3)

    t = torch.tensor([[0.5]])
    one_minus_t = 1.0 - t
    expected = 3.0 * one_minus_t**2 * t * p1 + 3.0 * one_minus_t * t**2 * p2 + t**3 * p3
    translation, axis, angle = path.transform_at(t)
    torch.testing.assert_close(translation, expected)
    assert axis is None and angle is None


def test_bezier_gradient_flows_through_p2():
    shape = _sphere()
    p2 = torch.tensor([[3.0, 0.0, 4.0]], requires_grad=True)
    path = CubicBezierPath(
        p1=torch.tensor([[0.0, 0.0, 2.0]]),
        p2=p2,
        p3=torch.tensor([[5.0, 0.0, 5.0]]),
    )
    moved = move_along_path(shape, path, t=torch.tensor([[0.5]]))
    val = moved(torch.tensor([[[0.0, 0.0, 0.0]]])).sum()
    val.backward()
    assert p2.grad is not None
    assert p2.grad.abs().sum() > 0


def test_bezier_batched_independent():
    shape = _sphere(batch=2)
    path = CubicBezierPath(
        p1=torch.tensor([[0.0, 0.0, 2.0], [0.0, 0.0, 2.0]]),
        p2=torch.tensor([[3.0, 0.0, 4.0], [0.0, 3.0, 4.0]]),
        p3=torch.tensor([[5.0, 0.0, 5.0], [0.0, 5.0, 5.0]]),
    )
    moved = move_along_path(shape, path, t=torch.tensor([[1.0], [1.0]]))
    pts = torch.tensor([[[5.0, 0.0, 5.0]], [[0.0, 5.0, 5.0]]])
    torch.testing.assert_close(moved(pts), torch.tensor([[-1.0], [-1.0]]))


def test_bezier_with_rotation():
    shape = _box(size=(2.0, 1.0, 1.0))
    angle = torch.tensor([[60.0]], requires_grad=True)
    path = CubicBezierPath(
        p1=torch.tensor([[0.0, 0.0, 2.0]]),
        p2=torch.tensor([[3.0, 0.0, 4.0]]),
        p3=torch.tensor([[5.0, 0.0, 5.0]]),
        rotate_by_axis="z",
        rotate_by_angle=angle,
    )
    moved = move_along_path(shape, path, t=torch.tensor([[1.0]]))
    val = moved(torch.tensor([[[1.0, 0.5, 0.0]]])).sum()
    val.backward()
    assert angle.grad is not None and angle.grad.abs().item() > 0


def test_bezier_batch_mismatch_raises():
    with pytest.raises(ValueError):
        CubicBezierPath(
            p1=torch.tensor([[0.0, 0.0, 2.0]]),
            p2=torch.tensor([[3.0, 0.0, 4.0], [0.0, 3.0, 4.0]]),
            p3=torch.tensor([[5.0, 0.0, 5.0]]),
        )
