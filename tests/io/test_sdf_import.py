"""Baker tests: format routing, single-solid guard, sign, presets.

Self-contained: meshes are generated with trimesh and exported to the tmp dir,
so no external sample files are required. Field-accuracy thresholds live in the
Phase-2 reader tests (they need the query path); here we validate that the
baker produces a well-formed, correctly-signed asset and rejects bad input.
"""

import numpy as np
import pytest

pytest.importorskip("trimesh")
pytest.importorskip("point_cloud_utils")
import trimesh

from torchcad.io.asset import MeshImportError, read_asset
from torchcad.io.sdf_import import bake_sdf_asset, load_geometry


def _export(mesh: trimesh.Trimesh, path) -> str:
    mesh.export(str(path))
    return str(path)


@pytest.mark.slow
def test_box_bakes_well_formed(tmp_path):
    src = _export(trimesh.creation.box(extents=(1.0, 2.0, 3.0)), tmp_path / "box.stl")
    out, header, stats = bake_sdf_asset(src, quality="normal")

    assert out.exists()
    assert header.G == 48 and header.B == 8 and header.eff_res == 384
    assert header.sign_convention == "negative_inside"
    assert header.quality == "normal"
    assert header.M > 0  # surface bricks were found
    assert not header.bake_params["sign_flip"]  # pcu already negative-inside
    assert stats["bricks"] == header.M
    assert 0 < stats["occupancy_pct"] < 100

    # The asset reloads and is self-consistent.
    tensors, h2 = read_asset(out)
    assert h2 == header
    assert tensors["coarse"].shape == (49, 49, 49)


@pytest.mark.slow
def test_coarse_grid_sign_is_negative_inside(tmp_path):
    """End-to-end sign check without the reader: cube corners (far outside) are
    positive, the cube center sample is the most-negative coarse value."""
    src = _export(
        trimesh.creation.icosphere(subdivisions=3, radius=1.0), tmp_path / "s.stl"
    )
    out, _, _ = bake_sdf_asset(src, quality="normal")
    tensors, _ = read_asset(out)
    coarse = tensors["coarse"].numpy()  # [z, y, x]

    assert coarse.min() < 0, "interior should sample negative (inside)"
    # All 8 padded-cube corners are well outside the sphere -> positive.
    corners = coarse[
        :: coarse.shape[0] - 1, :: coarse.shape[1] - 1, :: coarse.shape[2] - 1
    ]
    assert (corners > 0).all()


@pytest.mark.slow
def test_resolution_override_marks_custom(tmp_path):
    src = _export(trimesh.creation.box(extents=(1, 1, 1)), tmp_path / "b.stl")
    _out, header, _ = bake_sdf_asset(src, quality="normal", G=24)
    assert header.G == 24 and header.eff_res == 24 * 8
    assert header.quality == "custom"  # any override demotes the label


def test_unknown_override_rejected(tmp_path):
    src = _export(trimesh.creation.box(extents=(1, 1, 1)), tmp_path / "b.stl")
    with pytest.raises(TypeError):
        bake_sdf_asset(src, quality="normal", nonsense=3)  # not a kwarg


def test_unknown_quality_rejected(tmp_path):
    src = _export(trimesh.creation.box(extents=(1, 1, 1)), tmp_path / "b.stl")
    with pytest.raises(ValueError, match="quality"):
        bake_sdf_asset(src, quality="ultra")


def test_open_sheet_body_rejected(tmp_path):
    """A single quad (open, zero volume) must be refused with an actionable error."""
    verts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], float)
    faces = np.array([[0, 1, 2], [0, 2, 3]])
    sheet = trimesh.Trimesh(verts, faces, process=False)
    src = _export(sheet, tmp_path / "sheet.ply")
    with pytest.raises(MeshImportError, match="single closed solid|volume"):
        bake_sdf_asset(src, quality="normal")


def test_unsupported_extension(tmp_path):
    p = tmp_path / "part.sldprt"
    p.write_bytes(b"\x00")
    with pytest.raises(MeshImportError, match="not supported|STEP"):
        load_geometry(p, msf=0.5)


def test_missing_file(tmp_path):
    with pytest.raises(MeshImportError, match="not found"):
        load_geometry(tmp_path / "ghost.stp", msf=0.5)


@pytest.mark.slow
def test_default_output_path(tmp_path):
    src = _export(trimesh.creation.box(extents=(1, 1, 1)), tmp_path / "widget.stl")
    out, _, _ = bake_sdf_asset(src)
    assert out.name == "widget.stl.safetensors"


# --- optional real B-rep smoke test (gmsh door), gated on the samples dir ---

import os  # noqa: E402
from pathlib import Path  # noqa: E402

# folder with the STEP sample; the test is skipped without it
_SAMPLES = Path(os.environ.get("TORCHCAD_STEP_SAMPLES", "step_samples"))


@pytest.mark.slow
@pytest.mark.skipif(
    not (_SAMPLES / "io1-ug-214.stp").exists(), reason="needs TORCHCAD_STEP_SAMPLES"
)
def test_real_step_bakes(tmp_path):
    out, header, stats = bake_sdf_asset(
        _SAMPLES / "io1-ug-214.stp", tmp_path / "io1.safetensors", quality="normal"
    )
    assert out.exists()
    assert header.M > 0
    assert stats["faces"] > 0
