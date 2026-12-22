"""The committed imported-SDF example loads, builds, and meshes."""

from pathlib import Path

import torch

from torchcad.program import CADProgram

_CORE = Path(__file__).resolve().parents[2] / "tests" / "programs" / "core"
EXAMPLE = _CORE / "imported_sphere" / "imported_sphere.yaml"


def test_example_loads_and_builds():
    prog = CADProgram.load_from_yaml(EXAMPLE)
    prog._build_shapes()
    # Sphere is translated +0.5 in x; its new center is inside, origin-ish edge.
    inside = prog(torch.tensor([[0.5, 0.0, 0.0]]))
    assert inside.shape == (1, 1)
    assert inside[0, 0] < 0


def test_example_meshes():
    prog = CADProgram.load_from_yaml(EXAMPLE)
    result = prog.mesh(mesher="octree")
    verts = result.vertices[0]
    assert verts.shape[0] > 50  # reconstructs a closed-ish blob
