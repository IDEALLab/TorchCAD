"""Tests for torchcad.measure.summary.mesh_summary's centroid/inertia keys.

mesh_summary() gains ``centroid``/``inertia`` (geometric, density=1, about
the centroid) via mesh_moments() when the mesh is watertight (mass-properties
Phase 4). Non-watertight meshes omit both keys.
"""

import pytest
import torch

from torchcad.measure.summary import mesh_summary


def _box_mesh(size=(1.0, 2.0, 3.0), center=(0.5, -0.5, 1.0)):
    """Axis-aligned box, 12 outward-oriented triangles (watertight)."""
    sx, sy, sz = size[0] / 2, size[1] / 2, size[2] / 2
    vertices = torch.tensor(
        [
            [-sx, -sy, -sz],
            [sx, -sy, -sz],
            [sx, sy, -sz],
            [-sx, sy, -sz],
            [-sx, -sy, sz],
            [sx, -sy, sz],
            [sx, sy, sz],
            [-sx, sy, sz],
        ]
    ) + torch.tensor(center)
    faces = torch.tensor(
        [
            [0, 2, 1],
            [0, 3, 2],  # z = -sz
            [4, 5, 6],
            [4, 6, 7],  # z = +sz
            [0, 1, 5],
            [0, 5, 4],  # y = -sy
            [3, 7, 6],
            [3, 6, 2],  # y = +sy
            [0, 4, 7],
            [0, 7, 3],  # x = -sx
            [1, 2, 6],
            [1, 6, 5],  # x = +sx
        ],
        dtype=torch.long,
    )
    return vertices, faces


def test_watertight_box_gets_centroid_and_inertia():
    size = (1.0, 2.0, 3.0)
    center = (0.5, -0.5, 1.0)
    vertices, faces = _box_mesh(size, center)

    summary = mesh_summary(vertices, faces)

    assert summary["topology"]["watertight"] is True
    assert summary["centroid"] == pytest.approx(list(center), abs=1e-4)

    mass = size[0] * size[1] * size[2]  # density = 1
    expected_diag = [
        mass / 12 * (size[1] ** 2 + size[2] ** 2),
        mass / 12 * (size[0] ** 2 + size[2] ** 2),
        mass / 12 * (size[0] ** 2 + size[1] ** 2),
    ]
    inertia = summary["inertia"]
    for i in range(3):
        assert inertia[i][i] == pytest.approx(expected_diag[i], rel=1e-3)
        for j in range(3):
            if i != j:
                assert abs(inertia[i][j]) < 1e-4


def test_non_watertight_mesh_omits_centroid_and_inertia():
    vertices, faces = _box_mesh()
    faces = faces[:-1]  # drop one face -> boundary edges -> not watertight

    summary = mesh_summary(vertices, faces)

    assert summary["topology"]["watertight"] is False
    assert "centroid" not in summary
    assert "inertia" not in summary
