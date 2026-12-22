"""The octree mesher warns where the surface crosses cells without a sign change (a part thinner than a cell)."""

import warnings
from pathlib import Path

import pytest
import torch

from torchcad.mesh import ThinFaceWarning, sdf_to_mesh
from torchcad.program import CADProgram
from torchcad.stdlib.primitives import sphere

BOX = ((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0))
EXAMPLES = Path(__file__).parents[2] / "examples"
THIN_PROGRAM = """
bounds: {{x: [-1, 1], y: [-1, 1], z: [-1, 1], resolution: 32, batch_size: 1}}
shapes:
  block: {{type: box, size: [1.2, 1.2, 1.0], center: [0, 0, 0.035]}}
  sheet: {{type: box, size: [{width}, {width}, 0.02], center: [0, 0, 0.035]}}
  slotted: {{type: difference, shapes: [block, sheet]}}
output: {output}
"""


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


def program_warnings(path: Path, method: str) -> list[str]:
    """The ThinFaceWarning texts of prog.mesh() or prog.feature_mesh() on CUDA."""
    prog = CADProgram.load_from_yaml(path, device="cuda")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        getattr(prog, method)()
    return [str(w.message) for w in caught if issubclass(w.category, ThinFaceWarning)]


@pytest.mark.cuda
@pytest.mark.parametrize("method", ["mesh", "feature_mesh"])
@pytest.mark.parametrize(
    "name",
    [
        "quickstart/cap.yaml",
        "quickstart/assembly.yaml",
        "bearing_block/bearing_block.yaml",
    ],
)
def test_examples_do_not_warn_on_cuda(name: str, method: str) -> None:
    """The check reads f at the cell centres, not the middle of the compiled enclosure (inf in solid cells)."""
    assert program_warnings(EXAMPLES / name, method) == []


@pytest.mark.cuda
@pytest.mark.parametrize("output, width", [("sheet", 1.2), ("slotted", 1.0)])
def test_sheet_and_gap_below_a_cell_warn_on_cuda(
    tmp_path: Path, output: str, width: float
) -> None:
    """A compiled sheet, and a closed gap in a block, both 0.3 cells thick."""
    path = tmp_path / "thin.yaml"
    path.write_text(THIN_PROGRAM.format(output=output, width=width))
    texts = program_warnings(path, "mesh")
    assert len(texts) == 1 and "thinner than a grid cell" in texts[0]
