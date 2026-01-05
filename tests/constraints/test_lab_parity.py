"""prog.evaluate_constraints against the rows of constraint-lab-3d (lab3d.declare.evaluate_constraints at 92b2a97 with
its device fixes), stored in lab_rows.json, on every scene of scenes.py, float64.

On the lab's own TorchCAD the rows were bitwise equal. Here the tolerance is 1e-7: the reference was built on a Mac,
and the search-heavy scenes (cone, chamfer, flange) differ by up to 4e-8 on Linux CPU and CUDA.
A scene's interference entries have no lab rows: the lab has no such type, and evaluate_constraints skips them.
"""

import json
from pathlib import Path

import pytest
import torch

from tests.constraints import scenes
from torchcad.program import CADProgram

LAB = json.loads((Path(__file__).parent / "lab_rows.json").read_text())
FAST = [
    "shape_two_boxes",
    "shape_seat",
    "demo_angle_about_x",
    "demo_plane_to_axis",
    "batched_two_boxes",
]
NAMES = [name for name, *_ in scenes.scenes()]


def check(name: str) -> None:
    config, params = scenes.scene(name)
    rows = CADProgram(config, params).evaluate_constraints()
    # the lab rows, then the automatic within-bounds row (not in the lab)
    assert list(rows) == [*LAB[name], "within bounds"]
    for key in LAB[name]:
        residual = rows[key]
        for part in ("equalities", "inequalities"):
            got = getattr(residual, part).detach()
            want = torch.tensor(LAB[name][key][part], dtype=torch.float64).reshape(
                got.shape
            )
            assert got.dtype == torch.float64
            assert torch.allclose(got, want, rtol=0.0, atol=1e-7), (
                name,
                key,
                part,
                got,
                want,
            )


@pytest.mark.parametrize("name", FAST)
def test_fast_scenes(name):
    check(name)


@pytest.mark.slow
@pytest.mark.parametrize("name", [n for n in NAMES if n not in FAST])
def test_every_scene(name):
    check(name)
