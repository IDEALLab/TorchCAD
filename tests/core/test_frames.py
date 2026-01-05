"""Frames (torchcad/frames.py): the exact affine map from world points to the points a node receives.

1. Every node of a chain of all transforms (translate, union, rotate both forms, mirror, non-uniform scale):
   frame(...).apply(points) = the points the node really receives; inverse() maps them back.
2. A batch of designs: one frame per design, differentiable in the params.
3. A transform whose declared map is wrong raises.
"""

import importlib
from typing import Any

import pytest
import torch

from torchcad.compiler import taps
from torchcad.frames import Affine, frame
from torchcad.program import CADProgram

scale_module = importlib.import_module(
    "torchcad.stdlib.operations.scale"
)  # the module, not the scale function

BOUNDS = {"x": [-2, 2], "y": [-2, 2], "z": [-2, 2], "resolution": 16}


def chain() -> CADProgram:
    """a = translate(union(rotate_vector(rotate_axis(mirror(scale(box)))), sphere))."""
    config: dict[str, Any] = {
        "name": "chain",
        "bounds": BOUNDS | {"batch_size": 1},
        "shapes": {
            "box_a": {"type": "box", "size": [1, 0.5, 0.3], "center": [0, 0, 0]},
            "s": {"type": "scale", "shape": "box_a", "factor": [1.5, 0.5, 2.0]},
            "m": {"type": "mirror", "shape": "s", "plane": "xz", "offset": 0.2},
            "r1": {"type": "rotate", "shape": "m", "axis": "y", "angle": 33},
            "r2": {"type": "rotate", "shape": "r1", "rotation_vector": [20, -40, 70]},
            "sph": {"type": "sphere", "radius": 0.3, "center": [1, 0, 0]},
            "u": {"type": "union", "shapes": ["r2", "sph"]},
            "a": {"type": "translate", "shape": "u", "offset": [0.3, -0.2, 0.5]},
        },
        "output": "a",
    }
    return CADProgram(config, {})


def received(prog: CADProgram, points: torch.Tensor) -> dict[str, torch.Tensor]:
    """The points every named node receives, path -> [B, N, 3]."""
    with taps.record(prog) as recorder:
        taps.body_outputs(prog, points, {})
    return recorder.inputs


def test_every_node_of_a_chain():
    points = torch.randn(50, 3)
    for path, inputs in received(chain(), points).items():
        local = frame(chain(), path)
        torch.testing.assert_close(local.apply(points), inputs, rtol=0, atol=2e-6)
        torch.testing.assert_close(
            local.inverse().apply(local.apply(points)), points[None], rtol=0, atol=2e-6
        )


def test_batch_one_frame_per_design():
    config: dict[str, Any] = {
        "name": "posed",
        "bounds": BOUNDS | {"batch_size": 3},
        "params": {"rot": [0, 0, 0], "pos": [0, 0, 0]},
        "shapes": {
            "box_a": {"type": "box", "size": [1, 0.5, 0.3], "center": [0, 0, 0]},
            "r": {"type": "rotate", "shape": "box_a", "rotation_vector": "$rot"},
            "a": {"type": "translate", "shape": "r", "offset": "$pos"},
        },
        "output": "a",
    }
    rot = torch.tensor([[10.0, 0, 0], [0, 50, 0], [5, 5, 90]], requires_grad=True)
    prog = CADProgram(config, {"rot": [0, 0, 0], "pos": [0, 0, 0]}).with_params(
        rot=rot, pos=torch.randn(3, 3)
    )
    points = torch.randn(40, 3)
    local = frame(prog, "a/r/box_a")
    assert local.matrix.shape == (3, 3, 3)
    torch.testing.assert_close(
        local.apply(points), received(prog, points)["a/r/box_a"], rtol=0, atol=2e-6
    )
    (gradient,) = torch.autograd.grad(local.apply(points).sum(), rot)
    assert gradient.abs().sum() > 0


def test_wrong_map_raises(monkeypatch):
    """A scale that declares the identity instead of p / factor: the check catches it."""
    monkeypatch.setattr(
        scale_module,
        "Affine",
        lambda matrix, offset: Affine(torch.eye(3).expand_as(matrix), offset),
    )
    with pytest.raises(ValueError, match="non-affine"):
        frame(chain(), "a/u/r2/r1/m/s/box_a")
