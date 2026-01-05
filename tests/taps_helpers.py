"""Shared helpers of the face and taps tests: a small program from a shapes dict, and the eager record of its
named node calls."""

from typing import Any

import torch
from torch import Tensor

from torchcad.compiler import taps
from torchcad.program import CADProgram

BOUNDS = {"x": [-2, 2], "y": [-2, 2], "z": [-2, 2], "resolution": 32, "batch_size": 1}


def program(
    shapes: dict, output: str, params: dict[str, Tensor] | None = None
) -> CADProgram:
    """A program of these shapes in BOUNDS.

    Args:
        shapes: YAML shapes section.
        output: Output body name.
        params: Param name -> [1, K] tensor (the YAML params section gets their values).

    Returns:
        The program.
    """
    config: dict[str, Any] = {
        "name": "faces",
        "bounds": BOUNDS,
        "shapes": shapes,
        "output": output,
    }
    if params is not None:
        config["params"] = {
            name: float(value.detach()) for name, value in params.items()
        }
    return CADProgram(config, params or {})


def record(
    prog: CADProgram, points: Tensor, body: str | None = None
) -> tuple[taps.NodeTable, dict[str, Tensor]]:
    """Eager record of one body's named node calls.

    Args:
        prog: Program.
        points: [N, 3] or [B, N, 3] points.
        body: Body name, None for a single-body program.

    Returns:
        (node table, path -> value).
    """
    with taps.record(prog) as recorder:
        prog.get_shape(body)(points)
    return taps.NodeTable(recorder.nodes), recorder.values


def table_of(prog: CADProgram) -> taps.NodeTable:
    """Node table of a single-body program (recorded at one point)."""
    return record(prog, torch.zeros(1, 3))[0]
