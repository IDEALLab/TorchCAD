"""Tests for audit item 6: inverted mesh winding is a hard error.

`mesh_moments`/`mesh_moments_soup` themselves stay raw/signed by contract
(composable via plain addition -- see their docstrings); the PART
measurement level (`CADProgram._local_part_moments_for`, via `_record`) is
where "is this a valid solid" is checked: a signed volume <= 0 means
inside-out (inverted / clockwise-wound) triangle orientation, and raises
(USER DECISION: hard error).

Also covers `mesh_summary()`'s prior self-inconsistency: an abs()-based
positive `volume` alongside a signed, un-abs'd (and therefore sign-flipped)
`inertia` for a reversed mesh.
"""

import pytest
import torch

from torchcad import CADProgram
from torchcad.core import Shape
from torchcad.measure.summary import mesh_summary
from torchcad.mesh import MeshResult


def _box_mesh(size=(1.0, 1.0, 1.0), center=(0.0, 0.0, 0.0), reversed_winding=False):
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
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [3, 7, 6],
            [3, 6, 2],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=torch.long,
    )
    if reversed_winding:
        faces = faces[:, [0, 2, 1]]  # swap two indices per triangle -> flip normal
    return vertices, faces


class TestPartLevelHardError:
    def test_reversed_winding_cube_raises_through_part_path(self, monkeypatch):
        vertices, faces = _box_mesh(reversed_winding=True)

        def fake_get_mesh(
            self, xyz_min, xyz_max, resolution, backend, device=None, timer=None
        ):
            return MeshResult(
                vertices=[vertices],
                faces=[faces],
                batch_size=1,
                backend=backend,
                xyz_min=xyz_min,
                xyz_max=xyz_max,
                resolution=resolution,
            )

        monkeypatch.setattr(Shape, "get_mesh", fake_get_mesh)

        shapes = {
            "base": {
                "type": "sphere",  # geometry irrelevant -- get_mesh is faked
                "radius": 1.0,
                "center": [0.0, 0.0, 0.0],
                "density": 1000.0,
            }
        }
        cfg = {
            "name": "reversed_winding_test",
            "bounds": {
                "x": [-2.0, 2.0],
                "y": [-2.0, 2.0],
                "z": [-2.0, 2.0],
                "resolution": 32,
                "batch_size": 1,
            },
            "shapes": shapes,
            "output": "base",
        }
        prog = CADProgram(cfg, {})
        with pytest.raises(ValueError, match="NON-POSITIVE signed volume"):
            prog.mass_properties(mesher="sparse-dmc")

    def test_correct_winding_cube_does_not_raise(self, monkeypatch):
        vertices, faces = _box_mesh(reversed_winding=False)

        def fake_get_mesh(
            self, xyz_min, xyz_max, resolution, backend, device=None, timer=None
        ):
            return MeshResult(
                vertices=[vertices],
                faces=[faces],
                batch_size=1,
                backend=backend,
                xyz_min=xyz_min,
                xyz_max=xyz_max,
                resolution=resolution,
            )

        monkeypatch.setattr(Shape, "get_mesh", fake_get_mesh)

        shapes = {
            "base": {
                "type": "sphere",
                "radius": 1.0,
                "center": [0.0, 0.0, 0.0],
                "density": 1000.0,
            }
        }
        cfg = {
            "name": "correct_winding_test",
            "bounds": {
                "x": [-2.0, 2.0],
                "y": [-2.0, 2.0],
                "z": [-2.0, 2.0],
                "resolution": 32,
                "batch_size": 1,
            },
            "shapes": shapes,
            "output": "base",
        }
        prog = CADProgram(cfg, {})
        report = prog.mass_properties(mesher="sparse-dmc")
        assert report.total_mass.item() == pytest.approx(1000.0, rel=1e-4)


class TestMeshSummaryOrientationConsistency:
    """mesh_summary() ground-truth: what did it do BEFORE the fix, and what
    does it do now for a reversed-winding mesh."""

    def test_reversed_winding_omits_centroid_inertia_with_note(self):
        vertices, faces = _box_mesh(reversed_winding=True)
        summary = mesh_summary(vertices, faces)

        # Volume is still reported (divergence-theorem abs()), watertight
        # topology is unaffected by winding direction -- but centroid/
        # inertia (which come from the SIGNED mesh_moments) would have been
        # silently wrong (sign-flipped inertia) before this fix.
        assert summary["volume"] == pytest.approx(1.0, rel=1e-4)
        assert summary["topology"]["watertight"] is True
        assert "centroid" not in summary
        assert "inertia" not in summary
        assert "orientation_warning" in summary

    def test_correct_winding_still_reports_centroid_inertia(self):
        vertices, faces = _box_mesh(reversed_winding=False)
        summary = mesh_summary(vertices, faces)

        assert "centroid" in summary
        assert "inertia" in summary
        assert "orientation_warning" not in summary
