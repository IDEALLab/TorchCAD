"""Headless tests of the Assembly tab's constraint helpers and solver (no Qt or pyvista)."""

from pathlib import Path

import numpy as np
import pytest
import torch

from torchcad.constraints import Residual
from torchcad.gui import constraints as assembly
from torchcad.gui.features import yaml_node_lines
from torchcad.gui.mesher import FeatureLabels, load_program
from torchcad.gui.solve import free_params, rows, solve
from torchcad.program import CADProgram

TWO_BOXES = "tests/constraints/fixtures/two_boxes.yaml"


def labels(names: list[str], parent: list[int]) -> FeatureLabels:
    """Labels with only the fields face_rgba reads."""
    empty = np.zeros((0, 2), dtype=np.int64)
    return FeatureLabels(
        tri_face=np.arange(len(names)),
        face_names=names,
        face_kinds=["flat"] * len(names),
        face_parent=np.array(parent),
        seg=empty,
        seg_curve=np.zeros(0, dtype=np.int64),
        curve_faces=empty,
        curve_smooth=np.zeros(0, dtype=bool),
        corners=np.zeros(0, dtype=np.int64),
        normals=np.zeros((0, 3)),
    )


def residual(eq: list[float], ineq: list[float], faces: list[str]) -> Residual:
    return Residual(
        torch.tensor([eq]), torch.tensor([ineq]), [torch.zeros(1, 3)], faces
    )


def test_declared_keeps_yaml_order_and_types() -> None:
    config = {"constraints": {"b": {"type": "gap"}, "a": {"type": "touch"}}}
    assert list(assembly.entry_types(config).items()) == [("b", "gap"), ("a", "touch")]
    assert assembly.entry_types({}) == {}


def test_face_colors_first_constraint_wins_and_only_filters() -> None:
    residuals = {
        "one": residual([0.0], [0.0], ["a/box/top", "b/box/bottom"]),
        "two": residual([0.0], [0.0], ["b/box/bottom", "c/p#2/right"]),
    }
    colors = assembly.face_colors(residuals)
    assert colors["b/box/bottom"] == assembly.COLORS[0]
    assert colors["c/p/right"] == assembly.COLORS[1]  # call numbers dropped
    assert set(assembly.face_colors(residuals, only="two")) == {
        "b/box/bottom",
        "c/p/right",
    }


def test_face_rgba_paints_faces_blend_subfaces_and_repeated_calls() -> None:
    names = ["a/top", "a/bottom", "a/fillet", "a/fillet|top|side", "a/p#2/top"]
    rgba = assembly.face_rgba(
        labels(names, [-1, -1, -1, 2, -1]),
        {"a/top": "#E69F00", "a/fillet": "#56B4E9", "a/p/top": "#009E73"},
        (10, 20, 30),
    )
    assert rgba[0].tolist() == [0xE6, 0x9F, 0x00, 255]
    assert rgba[1].tolist() == [10, 20, 30, round(255 * assembly.SEE_THROUGH)]
    # a blend sub-face of a constrained blend
    assert rgba[3].tolist() == [0x56, 0xB4, 0xE9, 255]
    assert rgba[4].tolist() == [0x00, 0x9E, 0x73, 255]


def test_row_text_and_holds() -> None:
    good = residual([1e-6, -2e-6], [-0.3], [])
    bad = residual([0.0], [0.02], [])
    assert assembly.holds(good) and not assembly.holds(bad)
    assert "ok" in assembly.row_text("seat", "seat", good).splitlines()[0]
    assert "x" in assembly.row_text("seat", "seat", bad).splitlines()[0]
    assert "..." in assembly.row_text("seat", "seat", None)


def test_rows_take_positive_part_of_inequalities() -> None:
    r = rows({"one": residual([0.5], [-1.0, 2.0], [])})
    assert r.tolist() == [[0.5, 0.0, 2.0]]


def test_yaml_lines_of_a_constraint_entry() -> None:
    text = "shapes:\n  b:\n    type: box\nconstraints:\n  b_on_a:\n    type: touch\n    face_a: a/top\n"
    assert yaml_node_lines(text, "b_on_a", section="constraints") == (4, 6)
    assert yaml_node_lines(text, "b", section="constraints") is None


def test_solve_two_boxes_moves_every_param_until_the_gap_holds() -> None:
    prog = load_program(Path(TWO_BOXES), {})
    assert free_params(prog) == list(prog.config["params"])
    steps = []
    out = solve(prog, on_step=lambda values, cost, residuals: steps.append(cost))
    assert steps and steps[-1] < 1e-10
    solved = prog.with_params(**out).evaluate_constraints()
    assert all(assembly.holds(r) for r in solved.values())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_solve_on_cuda_takes_the_steps_of_the_cpu() -> None:
    """A program on CUDA solves on CUDA (compiled face fields), to the CPU's params."""
    cpu = solve(CADProgram.load_from_yaml(TWO_BOXES, device="cpu"))
    cuda = solve(CADProgram.load_from_yaml(TWO_BOXES, device="cuda"))
    for name, value in cpu.items():
        assert abs(cuda[name] - value) < 1e-9, (name, cuda[name], value)


def test_load_program_takes_cuda_when_there_is_one(monkeypatch) -> None:
    """The GUI loads on CUDA when there is one (Solve then runs the compiled fields), else the CPU;
    TORCHCAD_GUI_DEVICE overrides it."""
    monkeypatch.delenv("TORCHCAD_GUI_DEVICE", raising=False)
    expected = "cuda" if torch.cuda.is_available() else "cpu"
    assert load_program(Path(TWO_BOXES), {}).device.type == expected
    monkeypatch.setenv("TORCHCAD_GUI_DEVICE", "cpu")
    assert load_program(Path(TWO_BOXES), {}).device.type == "cpu"
