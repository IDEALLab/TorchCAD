"""The committed imported-SDF examples load, build, and mesh."""

from pathlib import Path

import pytest
import torch

from torchcad.program import CADProgram

_CORE = Path(__file__).resolve().parents[2] / "examples" / "core"
EXAMPLE = _CORE / "imported_sphere" / "imported_sphere.yaml"
VENTILATOR = _CORE / "imported_ventilator" / "imported_ventilator.yaml"
FLANGE = _CORE / "imported_flange" / "imported_flange.yaml"


def test_example_loads_and_builds():
    prog = CADProgram.load_from_yaml(EXAMPLE)
    prog._build_shapes()
    # Sphere is translated +0.5 in x; its new center is inside, origin-ish edge.
    inside = prog(torch.tensor([[0.5, 0.0, 0.0]]))
    assert inside.shape == (1, 1)
    assert inside[0, 0] < 0


def test_example_meshes():
    prog = CADProgram.load_from_yaml(EXAMPLE)
    result = prog.mesh(mesher="skimage")
    verts = result.vertices[0]
    assert verts.shape[0] > 50  # reconstructs a closed-ish blob


@pytest.mark.parametrize("yaml_path", [VENTILATOR, FLANGE])
def test_real_part_example_builds_and_evaluates(yaml_path):
    # The two committed real-B-rep examples load their normal-quality assets and
    # evaluate to a finite SDF batch of the right shape. (Sign at the origin is
    # part-dependent: inside the ventilator hub, outside the flange bore.)
    prog = CADProgram.load_from_yaml(yaml_path)
    prog._build_shapes()
    sdf = prog(torch.zeros(1, 3))
    assert sdf.shape == (1, 1)
    assert torch.isfinite(sdf).all()


@pytest.mark.slow
@pytest.mark.parametrize("yaml_path", [VENTILATOR, FLANGE])
def test_real_part_example_meshes(yaml_path):
    prog = CADProgram.load_from_yaml(yaml_path)
    verts = prog.mesh(mesher="skimage").vertices[0]
    assert verts.shape[0] > 1000  # a real machined part reconstructs many verts
