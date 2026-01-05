"""The octree mesher warns where the surface crosses cells without a sign change (a part thinner than a cell)."""

import warnings

import pytest
import torch

from torchcad.mesh import ThinFaceWarning, sdf_to_mesh
from torchcad.stdlib.primitives import sphere

BOX = ((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))


def thin_warnings(sdf, resolution: int) -> list[str]:
    """The ThinFaceWarning texts of one octree DMC mesh on the CPU."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sdf_to_mesh(
            sdf,
            *BOX,
            resolution=resolution,
            mesher="octree",
            surface="dmc",
            device=torch.device("cpu"),
        )
    return [str(w.message) for w in caught if issubclass(w.category, ThinFaceWarning)]


def sheet(thickness: float):
    """A plate 1.2 x 1.2 x thickness around z = 0.035 (between two grid planes), [N, 3] -> [1, N]."""

    def sdf(p: torch.Tensor) -> torch.Tensor:
        half = torch.tensor([0.6, 0.6, thickness / 2], dtype=p.dtype)
        q = (p - torch.tensor([0.0, 0.0, 0.035], dtype=p.dtype)).abs() - half
        return (q.clamp(min=0).norm(dim=-1) + q.amax(-1).clamp(max=0))[None]

    return sdf


def test_sheet_below_a_cell_warns() -> None:
    texts = thin_warnings(sheet(0.02), 32)  # cell 0.0625: the sheet is 0.3 cells thick
    assert len(texts) == 1 and "thinner than a grid cell" in texts[0]


def test_sheet_above_a_cell_does_not_warn() -> None:
    assert thin_warnings(sheet(0.3), 32) == []


@pytest.mark.parametrize("resolution", [16, 32, 64])
def test_sphere_and_box_do_not_warn(resolution: int) -> None:
    ball = sphere(torch.tensor([[0.7]]), torch.tensor([[0.03, -0.02, 0.035]]))
    assert thin_warnings(ball, resolution) == []
    assert thin_warnings(sheet(1.0), resolution) == []
