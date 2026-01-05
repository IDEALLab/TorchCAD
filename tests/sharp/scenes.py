"""Small CAD scenes shared by the sharp tests: box cuts and blends at resolution 16."""

import torch

from torchcad.program import CADProgram

BOUNDS = {
    "x": [-1.5, 1.5],
    "y": [-1, 1],
    "z": [-1, 1],
    "resolution": 16,
    "batch_size": 1,
}


def program(shapes: dict, params: dict) -> CADProgram:
    config = {"bounds": BOUNDS, "params": params, "shapes": shapes, "output": "body"}
    tensors = {k: torch.tensor([[v]], dtype=torch.float64) for k, v in params.items()}
    return CADProgram(config, tensors)


def two_boxes_cut() -> CADProgram:
    """Two unit boxes side by side (coplanar tops, bottoms, fronts and backs), a small box cut from one corner."""
    s = ["$s", "$s", "$s"]
    return program(
        {
            "a": {"type": "box", "size": s, "center": [0, 0, 0]},
            "b": {"type": "box", "size": s, "center": [0.6, 0, 0]},
            "c": {"type": "box", "size": [0.4, 0.4, 0.4], "center": [-0.5, 0, 0.5]},
            "u": {"type": "union", "shapes": ["a", "b"]},
            "body": {"type": "difference", "shapes": ["u", "c"]},
        },
        {"s": 1.0},
    )


def blended() -> CADProgram:
    """A plate on a block, joined by a cubic blend."""
    return program(
        {
            "block": {"type": "box", "size": [0.8, 0.4, 0.6], "center": [0, 0, 0]},
            "plate": {"type": "box", "size": [1.4, 0.9, 0.12], "center": [0, 0, 0.36]},
            "body": {
                "type": "blend_union",
                "kind": "cubic",
                "shapes": ["block", "plate"],
                "radius": "$r",
            },
        },
        {"r": 0.08},
    )


def smooth(kind: str, k: float = 40.0) -> CADProgram:
    """A block and a ball joined by an exp blend: blend_union kind exp, smooth_intersection or smooth_difference."""
    extra = {"kind": "exp"} if kind == "blend_union" else {}
    return program(
        {
            "block": {"type": "box", "size": [0.8, 0.4, 0.6], "center": [0, 0, 0]},
            "ball": {"type": "sphere", "radius": 0.35, "center": [0.3, 0.1, 0.25]},
            "body": {"type": kind, "shapes": ["block", "ball"], "k": "$k", **extra},
        },
        {"k": k},
    )


def steps() -> CADProgram:
    """Three boxes in a union as a stair: coplanar bottoms, backs, fronts and right sides."""
    return program(
        {
            "step_1": {"type": "box", "size": [1.8, 1.2, 0.2], "center": [0, 0, 0]},
            "step_2": {"type": "box", "size": [1.2, 1.2, 0.4], "center": [0.3, 0, 0.1]},
            "step_3": {"type": "box", "size": [0.6, 1.2, 0.6], "center": [0.6, 0, 0.2]},
            "body": {"type": "union", "shapes": ["step_1", "step_2", "step_3"]},
        },
        {},
    )
