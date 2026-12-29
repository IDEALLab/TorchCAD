"""Tests for CADProgram.mass_properties(mesh_result): mass from the meshes of the output bodies."""

import math

import pytest
import torch

from torchcad import CADProgram

SPHERE_VOLUME = 4.0 / 3.0 * math.pi


def _prog(shapes, output, params=None, resolution=64):
    """Build a program with bounds [-4, 4]^3 from shape definitions."""
    config = {
        "name": "mass_from_body_mesh_test",
        "params": params or {},
        "bounds": {
            "x": [-4.0, 4.0],
            "y": [-4.0, 4.0],
            "z": [-4.0, 4.0],
            "resolution": resolution,
            "batch_size": 1,
        },
        "shapes": shapes,
        "output": output,
    }
    return CADProgram(config, dict(params or {}))


def _sphere(density=1000.0):
    return {
        "type": "sphere",
        "radius": 1.0,
        "center": [0.0, 0.0, 0.0],
        "density": density,
    }


def test_part_is_the_output_body():
    prog = _prog({"base": _sphere()}, output="base")

    report = prog.mass_properties(prog.mesh())

    assert report.total_mass.item() == pytest.approx(1000.0 * SPHERE_VOLUME, rel=0.02)
    assert torch.allclose(report.total_cg, torch.zeros(1, 3), atol=1e-2)
    assert report.warnings == []


def test_part_under_transforms_matches_internal_mesh():
    shapes = {
        "motor": _sphere(),
        "scaled": {"type": "scale", "shape": "motor", "factor": [1.5, 1.0, 1.0]},
        "moved": {"type": "translate", "shape": "scaled", "offset": [2.0, 0.0, 0.0]},
        "rotated": {"type": "rotate", "shape": "moved", "axis": "z", "angle": 90.0},
    }
    prog = _prog(shapes, output="rotated")

    report = prog.mass_properties(prog.mesh())
    internal = prog.mass_properties()

    assert set(report.parts) == {"motor"}
    assert report.total_mass.item() == pytest.approx(
        1000.0 * 1.5 * SPHERE_VOLUME, rel=0.02
    )
    assert torch.allclose(report.total_cg, torch.tensor([[0.0, 2.0, 0.0]]), atol=2e-2)
    assert torch.allclose(report.total_mass, internal.total_mass, rtol=0.03)
    assert torch.allclose(
        report.total_inertia_cg, internal.total_inertia_cg, rtol=0.05, atol=5.0
    )


def test_mirrored_part():
    shapes = {
        "motor": _sphere(),
        "moved": {"type": "translate", "shape": "motor", "offset": [2.0, 0.0, 0.0]},
        "mirrored": {
            "type": "mirror",
            "shape": "moved",
            "plane": "yz",
            "offset": 0,
        },
    }
    prog = _prog(shapes, output="mirrored")

    report = prog.mass_properties(prog.mesh())

    assert report.total_mass.item() == pytest.approx(1000.0 * SPHERE_VOLUME, rel=0.02)
    assert torch.allclose(report.total_cg, torch.tensor([[-2.0, 0.0, 0.0]]), atol=2e-2)


def test_several_bodies():
    shapes = {
        "light": _sphere(density=100.0),
        "heavy": _sphere(density=900.0),
        "heavy_moved": {
            "type": "translate",
            "shape": "heavy",
            "offset": [2.5, 0.0, 0.0],
        },
    }
    prog = _prog(shapes, output=["light", "heavy_moved"])

    report = prog.mass_properties(prog.mesh())

    assert report.part_mass["light"].item() == pytest.approx(
        100.0 * SPHERE_VOLUME, rel=0.02
    )
    assert report.part_mass["heavy"].item() == pytest.approx(
        900.0 * SPHERE_VOLUME, rel=0.02
    )
    # CG = (100 * 0 + 900 * 2.5) / 1000
    assert report.total_cg[0, 0].item() == pytest.approx(2.25, abs=2e-2)


def test_pose_gradient():
    shapes = {
        "motor": _sphere(),
        "moved": {"type": "translate", "shape": "motor", "offset": ["$dx", 0.0, 0.0]},
    }
    dx = torch.tensor([[2.0]], requires_grad=True)
    prog = _prog(shapes, output="moved", params={"dx": 1.0}).with_params(dx=dx)

    report = prog.mass_properties(prog.mesh())
    report.total_cg[:, 0].sum().backward()

    assert dx.grad.item() == pytest.approx(1.0, abs=1e-3)


def test_two_parts_in_one_body_raise():
    shapes = {
        "arm": _sphere(),
        "motor": _sphere(),
        "motor_moved": {
            "type": "translate",
            "shape": "motor",
            "offset": [2.5, 0.0, 0.0],
        },
        "both": {"type": "union", "shapes": ["arm", "motor_moved"]},
    }
    prog = _prog(shapes, output="both")

    with pytest.raises(ValueError, match="is not exactly one output body"):
        prog.mass_properties(prog.mesh())

    assert set(prog.mass_properties().parts) == {"arm", "motor"}


def test_missing_body_raises():
    shapes = {"light": _sphere(density=100.0), "heavy": _sphere(density=900.0)}
    prog = _prog(shapes, output=["light", "heavy"])
    meshes = prog.mesh()
    del meshes["heavy"]

    with pytest.raises(ValueError, match="is the output body 'heavy'"):
        prog.mass_properties(meshes)


def test_one_mesh_for_several_bodies_raises():
    shapes = {"light": _sphere(density=100.0), "heavy": _sphere(density=900.0)}
    prog = _prog(shapes, output=["light", "heavy"])

    with pytest.raises(ValueError, match="several output bodies"):
        prog.mass_properties(prog.mesh()["light"])


def test_mesh_with_resolution_or_mesher_raises():
    prog = _prog({"base": _sphere()}, output="base")
    mesh = prog.mesh()

    with pytest.raises(ValueError, match="Give either mesh_result or"):
        prog.mass_properties(mesh, resolution=32)
    with pytest.raises(ValueError, match="Give either mesh_result or"):
        prog.mass_properties(mesh, mesher="octree")
