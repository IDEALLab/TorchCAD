"""
Tests for per-shape `color:` render hints and the optional `render:` subset.

- `color:` on a shape definition is a render hint resolved to body names via
  CADProgram.output_colors (and defaulted into visualize/save_mesh_image).
- `render:` names the subset of output bodies to mesh/visualize; bodies left
  out stay reachable via the Python API but are skipped by mesh()/visualize().
"""

import os
import sys
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pytest

from torchcad import CADProgram
from torchcad.loader import validate_shapes


def _config(render=None, colors=True):
    """Small 3-body config: two visible bodies + one measure-only `keepout`."""
    shapes = {
        "sphere_body": {"type": "sphere", "radius": 0.6, "center": [-1.0, 0, 0]},
        "box_body": {"type": "box", "size": [1.0, 1.0, 1.0], "center": [0.5, 0, 0]},
        "keepout": {"type": "sphere", "radius": 0.8, "center": [1.5, 0, 0]},
    }
    if colors:
        shapes["sphere_body"]["color"] = "steelblue"
        shapes["box_body"]["color"] = "tomato"
    config = {
        "name": "colors_render_test",
        "bounds": {
            "x": [-3.0, 3.0],
            "y": [-2.0, 2.0],
            "z": [-2.0, 2.0],
            "resolution": 32,
            "batch_size": 1,
        },
        "shapes": shapes,
        "output": ["sphere_body", "box_body", "keepout"],
    }
    if render is not None:
        config["render"] = render
    return config


def _prog(**kwargs):
    return CADProgram(_config(**kwargs), {})


# --- output_colors -----------------------------------------------------------


def test_output_colors_resolved_from_shape_defs():
    assert _prog().output_colors == {
        "sphere_body": "steelblue",
        "box_body": "tomato",
    }


def test_output_colors_empty_when_no_colors():
    assert _prog(colors=False).output_colors == {}


def test_color_resolved_through_output_rename_dict():
    config = _config(colors=True)
    del config["shapes"]["keepout"]  # avoid orphan under the rename-dict output
    config["output"] = {"left": "sphere_body", "right": "box_body"}
    prog = CADProgram(config, {})
    assert prog.output_colors == {"left": "steelblue", "right": "tomato"}


# --- render subset -----------------------------------------------------------


def test_render_names_default_to_all_bodies():
    prog = _prog()
    assert prog.render_names == ["sphere_body", "box_body", "keepout"]


def test_render_names_honor_subset_and_keep_body_order():
    prog = _prog(render=["box_body", "sphere_body"])
    # body_names is still the full API surface...
    assert "keepout" in prog.body_names
    # ...but render_names is the subset, ordered by body_names.
    assert prog.render_names == ["sphere_body", "box_body"]


def test_mesh_skips_non_render_bodies():
    prog = _prog(render=["sphere_body", "box_body"])
    meshes = prog.mesh(mesher="octree")
    assert set(meshes) == {"sphere_body", "box_body"}


def test_mesh_bodies_all_force_meshes_everything():
    prog = _prog(render=["sphere_body", "box_body"])
    meshes = prog.mesh(mesher="octree", bodies="all")
    assert set(meshes) == {"sphere_body", "box_body", "keepout"}


def test_mesh_rejects_bad_bodies_arg():
    with pytest.raises(ValueError, match="bodies must be"):
        _prog().mesh(mesher="octree", bodies="nope")


# --- validation --------------------------------------------------------------


def test_color_key_accepted_by_validation():
    validate_shapes(_config())  # should not raise


def test_render_must_be_subset_of_output():
    config = _config(render=["sphere_body", "ghost"])
    with pytest.raises(ValueError, match="not in 'output'"):
        validate_shapes(config)


def test_render_must_be_a_list():
    config = _config()
    config["render"] = "sphere_body"
    with pytest.raises(ValueError, match="must be a list"):
        validate_shapes(config)


def test_example_yaml_loads_and_filters():
    # Assert structure, not exact color strings (the example doubles as a live
    # GUI demo and gets its colors tweaked).
    path = "tests/programs/core/yaml/multi_body_colors.yaml"
    prog = CADProgram.load_from_yaml(path)
    assert set(prog.output_colors) == {"sphere_body", "box_body"}
    assert all(isinstance(c, str) and c for c in prog.output_colors.values())
    assert prog.render_names == ["sphere_body", "box_body"]
    assert "keepout" in prog.body_names
