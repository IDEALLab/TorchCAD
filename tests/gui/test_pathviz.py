"""Headless tests for the GUI path-scrub geometry helpers (no Qt/pyvista)."""

import numpy as np
import torch

from torchcad.gui.pathviz import (
    infer_moving_static,
    path_polyline,
    pose_matrix,
    sequence_fixed_poses,
)
from torchcad.transform.paths import CubicBezierPath, LinearPath


def _bezier() -> CubicBezierPath:
    return CubicBezierPath(
        p1=torch.tensor([[0.0, 0.0, 12.0]]),
        p2=torch.tensor([[10.0, 0.0, 18.0]]),
        p3=torch.tensor([[14.0, 0.0, 18.0]]),
    )


def test_pose_matrix_identity_at_zero() -> None:
    matrix = pose_matrix(_bezier(), 0.0)
    assert np.allclose(matrix, np.eye(4))


def test_pose_matrix_endpoint_at_one() -> None:
    matrix = pose_matrix(_bezier(), 1.0)
    assert np.allclose(matrix[:3, :3], np.eye(3))  # no rotation defined
    assert np.allclose(matrix[:3, 3], [14.0, 0.0, 18.0])  # == p3


def test_pose_matrix_linear_halfway() -> None:
    path = LinearPath(translate_by=torch.tensor([[4.0, 0.0, 0.0]]))
    matrix = pose_matrix(path, 0.5)
    assert np.allclose(matrix[:3, 3], [2.0, 0.0, 0.0])


def test_pose_matrix_linear_rotation_at_one() -> None:
    path = LinearPath(
        translate_by=torch.tensor([[0.0, 0.0, 0.0]]),
        rotate_by_axis="z",
        rotate_by_angle=torch.tensor([[90.0]]),
    )
    matrix = pose_matrix(path, 1.0)
    expected = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    assert np.allclose(matrix[:3, :3], expected, atol=1e-6)


def test_path_polyline_runs_centroid_to_endpoint() -> None:
    base_mean = np.array([0.0, 0.0, 21.5])
    poly = path_polyline(_bezier(), base_mean, n_points=16)
    assert poly.shape == (16, 3)
    assert np.allclose(poly[0], base_mean)  # t = 0: placed centroid
    assert np.allclose(poly[-1], base_mean + [14.0, 0.0, 18.0])  # t = 1: + p3


def test_infer_moving_static_multi_body() -> None:
    moving, static = infer_moving_static("screw", ["plate", "screw"])
    assert moving == "screw"
    assert static == ["plate"]


def test_infer_moving_static_single_body_falls_back_to_body() -> None:
    # Single-output programs are meshed under the actor name "body".
    moving, static = infer_moving_static("screw", ["body"])
    assert moving == "body"
    assert static == []


def test_sequence_fixed_poses_first_step() -> None:
    # Active step 0: later step held at its placed pose (t = 0); active omitted.
    poses = sequence_fixed_poses(["lid", "battery"], active_index=0)
    assert poses == {"battery": 0.0}


def test_sequence_fixed_poses_last_step() -> None:
    # Active step 1: the earlier step is already removed (t = 1).
    poses = sequence_fixed_poses(["lid", "battery"], active_index=1)
    assert poses == {"lid": 1.0}


def test_sequence_fixed_poses_middle_step() -> None:
    poses = sequence_fixed_poses(["a", "b", "c"], active_index=1)
    assert poses == {"a": 1.0, "c": 0.0}


def test_sequence_fixed_poses_single_step_is_empty() -> None:
    assert sequence_fixed_poses(["only"], active_index=0) == {}
