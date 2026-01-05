"""Scenes of the constraint tests: the YAML files in fixtures/ (from constraint-lab-3d) and the lab's demo scenes.

Each scene is (name, config, param changes, batch size). params() makes float64 [B, K] tensors that need grad;
in a batch, design i adds i * 0.01 to every param.
"""

import copy
from pathlib import Path

import torch
import yaml

SHAPES = Path(__file__).parent / "fixtures"

A, B = "a/turned_a/box_a", "b/turned_b/box_b"
PLATE, BRACKET = "plate/turned_plate/plate_box", "bracket/turned_bracket/bracket_shape"
BLOCK, KEY = "block/turned_block/block_shape", "key/turned_key/key_box"
CUBE = "cube/turned_cube/cube_box"
FRAME, PANEL = "frame/turned_frame/frame_shape", "panel/turned_panel/panel_box"
STAIRS, STEP_B, STEP_C = (
    "stairs/turned_stairs/stairs_shape",
    "b/turned_b/b_box",
    "c/turned_c/c_box",
)
TOP = "plate/turned_plate/plate_box/top"
POST = "post/turned_post/post_shape/post_disk"
ROD = "rod/turned_rod/rod_shape/rod_disk"
CONE = "cone/turned_cone/cone_shape/swept/cone_tilted/cone_profile/right"
CLOSEST_TOP = "plate/turned_plate/plate_shape/top"
TORUS = "torus/turned_torus/torus_shape/swept/torus_ring"
ARC = "arc/turned_arc/arc_shape/swept/arc_profile/right"
TUBE = "tube/turned_tube/tube_shape/swept/tube_profile/left"
ZOO = {
    "cone": "swept/cone_tilted/cone_profile/right",
    "tube": "swept/tube_profile/left",
    "torus": "swept/torus_ring",
    "arc": "swept/arc_profile/right",
    "can": "can_flipped/can_body/can_disk",
}


def pair(kind: str, a: str, b: str, **keys) -> dict:
    return {"type": kind, "face_a": a, "face_b": b, **keys}


DEMOS = {  # name: (shape YAML, param changes, constraints)
    "touch_top_bottom": ("two_boxes", {}, [pair("touch", f"{A}/top", f"{B}/bottom")]),
    "touch_side": ("two_boxes", {}, [pair("touch", f"{A}/right", f"{B}/left")]),
    "touch_steep": (
        "two_boxes",
        {"b_rx": 60.0, "b_ry": 40.0},
        [pair("touch", f"{A}/top", f"{B}/bottom")],
    ),
    "align_tops": ("two_boxes", {}, [pair("align", f"{A}/top", f"{B}/top")]),
    "parallel_tops": ("two_boxes", {}, [pair("parallel", f"{A}/top", f"{B}/top")]),
    "perpendicular_top_side": (
        "two_boxes",
        {},
        [pair("perpendicular", f"{A}/top", f"{B}/right")],
    ),
    "angle_tops": (
        "two_boxes",
        {},
        [pair("angle", f"{A}/top", f"{B}/top", degrees=20.0)],
    ),
    "angle_about_x": (
        "two_boxes",
        {},
        [pair("angle", f"{A}/top", f"{B}/top", degrees=30.0, about="x")],
    ),
    "gap_range": (
        "two_boxes",
        {},
        [pair("gap", f"{A}/top", f"{B}/bottom", minimum=-0.1, maximum=0.4)],
    ),
    "bracket_on_plate": (
        "bracket_plate",
        {},
        [
            pair("touch", f"{PLATE}/top", f"{BRACKET}/foot/bottom"),
            pair("distance", f"{PLATE}/left", f"{BRACKET}/upright/left", distance=0.3),
        ],
    ),
    "key_in_slot": (
        "key_slot",
        {},
        [
            pair("touch", f"{BLOCK}/cutter/bottom", f"{KEY}/bottom"),
            pair("touch", f"{BLOCK}/cutter/front", f"{KEY}/front"),
        ],
    ),
    "cube_on_chamfer": (
        "chamfer_block",
        {},
        [
            pair(
                "touch",
                f"{BLOCK}/chamfer_moved/chamfer_turned/chamfer_box/top",
                f"{CUBE}/bottom",
            ),
        ],
    ),
    "panel_in_frame": (
        "frame_panel",
        {},
        [
            pair("distance", f"{FRAME}/outer/top", f"{PANEL}/top", distance=0.05),
            pair("distance", f"{FRAME}/window/left", f"{PANEL}/left", distance=0.1),
            pair("distance", f"{FRAME}/window/front", f"{PANEL}/front", distance=0.1),
        ],
    ),
    "stairs_tower": (
        "stairs_tower",
        {},
        [
            pair("touch", f"{STAIRS}/step_2/top", f"{STEP_B}/bottom"),
            pair("touch", f"{STEP_B}/top", f"{STEP_C}/bottom"),
        ],
    ),
    **{
        f"coaxial_{body}": (
            "axial_zoo",
            {},
            [pair("coaxial", ROD, f"{body}/turned_{body}/{body}_shape/{path}")],
        )
        for body, path in ZOO.items()
    },
    "parallel_plane_axis": ("distance_axes", {}, [pair("parallel", TOP, ROD)]),
    "perpendicular_axes": ("distance_axes", {}, [pair("perpendicular", POST, ROD)]),
    "plane_to_axis": (
        "distance_axes",
        {},
        [pair("distance", TOP, ROD, distance=0.3, to="axis")],
    ),
    "plane_to_axis_beside": (
        "distance_axes",
        {"rod_x": 1.6},
        [pair("distance", TOP, ROD, distance=0.3, to="axis")],
    ),
    "plane_to_axis_steep": (
        "distance_axes",
        {"rod_rx": 80.0},
        [pair("distance", TOP, ROD, distance=0.3, to="axis")],
    ),
    "axis_to_axis": (
        "distance_axes",
        {},
        [pair("distance", POST, ROD, distance=0.5, to="axis")],
    ),
    "axis_to_axis_crossed": (
        "distance_axes",
        {"rod_rz": 85.0},
        [pair("distance", POST, ROD, distance=0.5, to="axis")],
    ),
    "plane_to_cone_axis": (
        "distance_axes",
        {},
        [pair("distance", TOP, CONE, distance=0.6, to="axis")],
    ),
    "rod_turns_flat": (
        "distance_closest",
        {},
        [pair("distance", CLOSEST_TOP, ROD, distance=0.2, to="closest")],
    ),
    "rod_beside": (
        "distance_closest",
        {"rod_x": 1.8},
        [pair("distance", CLOSEST_TOP, ROD, distance=0.2, to="closest")],
    ),
    "cone_on_side": (
        "distance_closest",
        {},
        [pair("distance", CLOSEST_TOP, CONE, distance=0.0, to="closest")],
    ),
    "torus_on_plate": (
        "distance_closest",
        {},
        [pair("distance", CLOSEST_TOP, TORUS, distance=0.0, to="closest")],
    ),
    "arc_shows": (
        "distance_closest",
        {},
        [pair("distance", CLOSEST_TOP, ARC, distance=0.1, to="closest")],
    ),
    "rods_parallel": (
        "distance_closest",
        {},
        [pair("distance", POST, ROD, distance=0.1, to="closest")],
    ),
    "post_in_tube": (
        "distance_closest",
        {"tube_x": -1.1, "tube_y": 0.0, "tube_z": 0.45, "tube_rz": 10.0},
        [pair("distance", POST, TUBE, distance=0.1, to="closest")],
    ),
}


def load(name: str) -> dict:
    return yaml.safe_load((SHAPES / f"{name}.yaml").read_text())


def scenes() -> list[tuple[str, dict, dict, int]]:
    out: list[tuple[str, dict, dict, int]] = []
    for path in sorted(SHAPES.glob("*.yaml")):
        config = load(path.stem)
        if config.get("constraints"):
            out.append((f"shape_{path.stem}", config, {}, 1))
    for name, (shape, changes, entries) in DEMOS.items():
        config = load(shape)
        config["constraints"] = {f"c{i}": entry for i, entry in enumerate(entries)}
        out.append((f"demo_{name}", config, changes, 1))
    config = load("two_boxes")
    config["constraints"] = {
        "t": pair("touch", f"{A}/top", f"{B}/bottom"),
        "s": pair("touch", f"{A}/right", f"{B}/left"),
    }
    config["bounds"]["batch_size"] = 3
    out.append(("batched_two_boxes", config, {}, 3))
    return out


def params(config: dict, changes: dict, batch: int = 1) -> dict:
    out = {}
    for name, value in {**config["params"], **changes}.items():
        base = torch.tensor(value, dtype=torch.float64).reshape(1, -1)
        steps = torch.arange(batch, dtype=torch.float64)[:, None] * 0.01
        out[name] = (base + steps).requires_grad_(True)
    return out


def scene(name: str) -> tuple[dict, dict]:
    """The config (a copy) and params of one scene."""
    for scene_name, config, changes, batch in scenes():
        if scene_name == name:
            return copy.deepcopy(config), params(config, changes, batch)
    raise KeyError(name)
