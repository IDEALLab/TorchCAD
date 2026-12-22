"""The thin-face guard: a face thinner than a grid cell warns and the mesh stays bounded."""

import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import torch

from torchcad.mesh import ThinFaceWarning
from torchcad.program import CADProgram

from .test_extract import blended, two_boxes_cut

WING = (
    Path(__file__).parents[2] / "tests" / "programs" / "aero" / "yaml" / "cst_wing.yaml"
)


def thin_warnings(make_mesh: Callable[[], Any]) -> tuple[list[str], Any]:
    """The ThinFaceWarning texts raised while making the mesh, and the mesh."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = make_mesh()
    texts = [str(w.message) for w in caught if issubclass(w.category, ThinFaceWarning)]
    return texts, result


def test_thin_trailing_edge_warns_and_stays_bounded() -> None:
    """cst_wing.yaml at res 64: the trailing-edge face is 0.2-0.4 cells thick. Before the guard: 253k triangles,
    max |f| 10 cells."""
    prog = CADProgram.load_from_yaml(WING)
    texts, result = thin_warnings(lambda: prog.feature_mesh(resolution=64))
    assert any(t.startswith("sharp mesher:") and "wing/upper" in t for t in texts)
    points, tri = result.vertices[0], result.faces[0]
    cell = max(h - lo for lo, h in zip(result.xyz_min, result.xyz_max)) / 64
    assert len(tri) < 20000
    value = prog(points.float()[None])
    assert isinstance(value, torch.Tensor)
    assert float(value.abs().max()) < 0.5 * cell
    assert float(points[:, 1].max()) > 5.9  # the whole span is meshed


@pytest.mark.parametrize("make", [two_boxes_cut, blended])
def test_normal_shapes_do_not_warn(make) -> None:
    texts, _ = thin_warnings(lambda: make().feature_mesh(resolution=32))
    assert texts == []


def test_frozen_points_are_corners_on_the_body() -> None:
    """Points dropped by the guard are corner nodes on the body at their DMC edge, never far wedges."""
    from torchcad.sharp.build import build
    from torchcad.sharp.extract import body_field_slots, extract
    from torchcad.sharp.faces import with_float_params
    from torchcad.sharp.hole import far_wedges, frozen_points
    from torchcad.sharp.mesh import CORNER

    prog = CADProgram.load_from_yaml(WING)
    prog = with_float_params(prog, torch.float64)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ThinFaceWarning)
        ext = extract(prog, None, 64)
    far = far_wedges(ext)
    frozen = frozen_points(prog, ext, far)
    assert int(frozen.sum()) > 100
    assert not bool((frozen[: len(far)] & far).any())
    mesh = build(prog, ext)
    at = len(ext.vertices) + frozen.nonzero()[:, 0]  # build keeps the old node ids
    assert bool((mesh.node_kind[at] == CORNER).all())
    value = body_field_slots(prog, ext.slots, mesh.points[at], mesh.node_slot[at])
    assert float(value.abs().max()) < 1e-6 * ext.cell


def test_one_sample_chains_do_not_crash(tmp_path: Path) -> None:
    """cst_wing.yaml with te_thickness 0 at res 32: every chain of the strip pair has one sample (sharp/m6:
    IndexError in the chain build, the same as the res-256 GUI crash of te_thickness 0.03). The strips swallow
    the sub-cell wing, so the area check warns."""
    path = tmp_path / "te0.yaml"
    path.write_text(WING.read_text().replace("te_thickness: 0.03", "te_thickness: 0.0"))
    prog = CADProgram.load_from_yaml(path)
    texts, _ = thin_warnings(lambda: prog.feature_mesh(resolution=32))
    assert any("surface area" in t for t in texts)


def test_thin_wing_at_res_32_is_not_empty() -> None:
    """cst_wing.yaml at res 32 (sharp/m6: an empty mesh): the guard warns and the wing is meshed."""
    prog = CADProgram.load_from_yaml(WING)
    texts, result = thin_warnings(lambda: prog.feature_mesh(resolution=32))
    assert any(t.startswith("sharp mesher:") for t in texts)
    assert len(result.faces[0]) > 1000 and float(result.vertices[0][:, 1].max()) > 5.5
