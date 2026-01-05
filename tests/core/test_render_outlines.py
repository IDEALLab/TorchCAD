"""
Tests for `outlines=True` (silhouette hull + crease lines) in the PyVista renderer.
"""

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

# Imports below the importorskip so the module skips cleanly without pyvista.
from torchcad import CADProgram  # noqa: E402
from torchcad.render import save_mesh_image  # noqa: E402
from torchcad.render.pyvista import make_outline_actors  # noqa: E402


def _box_program():
    config = {
        "name": "outline_test",
        "bounds": {
            "x": [-1.0, 1.0],
            "y": [-1.0, 1.0],
            "z": [-1.0, 1.0],
            "resolution": 32,
            "batch_size": 1,
        },
        "shapes": {
            "body": {"type": "box", "size": [1.0, 1.0, 1.0], "center": [0, 0, 0]}
        },
        "output": "body",
    }
    return CADProgram(config, {})


def test_box_creases_found():
    """A cube has 12 sharp edges, so the crease actor must have lines."""
    plotter = pv.Plotter(off_screen=True)
    outline, crease = make_outline_actors(plotter, pv.Box().triangulate())
    assert crease.GetMapper().GetInput().GetNumberOfLines() > 0
    assert outline.GetUseBounds() == 0  # outlines never drive camera fits
    plotter.close()


def test_save_mesh_image_outlines_differs(tmp_path):
    """outlines=True renders and changes the image; the default stays off."""
    prog = _box_program()
    mesh = prog.mesh(mesher="skimage")
    plain, lined = tmp_path / "plain.png", tmp_path / "lined.png"
    save_mesh_image(mesh, str(plain), origin=False, show_bounds=False)
    save_mesh_image(mesh, str(lined), origin=False, show_bounds=False, outlines=True)
    from PIL import Image

    a = np.asarray(Image.open(plain), dtype=float)
    b = np.asarray(Image.open(lined), dtype=float)
    assert a.shape == b.shape
    assert np.abs(a - b).mean() > 0.1  # the black lines change the image
