"""Headless tests of the Assembly tab's automatic within-bounds row: listed after the declared rows, ok when flush,
the crossed face and "bounds too small" in the text, tinted body, the LM row in length units."""

import pytest
import torch

from torchcad.gui import constraints as assembly
from torchcad.gui.solve import (
    evaluate_all,
    interference_units,
    solve,
    violated,
)
from torchcad.program import CADProgram


def program(ground_size: float, part_z: float) -> CADProgram:
    """A fixed ground box under a part box (half size 0.25 at z part_z) in the bounds [-1, 1]^3, part on ground."""
    config = {
        "bounds": {
            "x": [-1, 1],
            "y": [-1, 1],
            "z": [-1, 1],
            "resolution": 64,
            "batch_size": 1,
        },
        "params": {"part_z": part_z},
        "shapes": {
            "ground": {
                "type": "box",
                "size": [ground_size, ground_size, 0.25],
                "center": [0, 0, -0.875],
            },
            "part_box": {"type": "box", "size": [0.5, 0.5, 0.5], "center": [0, 0, 0]},
            "part": {
                "type": "translate",
                "shape": "part_box",
                "offset": [0, 0, "$part_z"],
            },
        },
        "output": ["ground", "part"],
        "constraints": {
            "on": {
                "type": "touch",
                "face_a": "ground/top",
                "face_b": "part_box/bottom",
            },
        },
    }
    return CADProgram(config, {"part_z": torch.tensor([[part_z]], dtype=torch.float64)})


WITHIN = "within bounds"


def text_of(prog, residuals, name=WITHIN):
    kinds = assembly.kinds(assembly.entry_types(prog.config), residuals)
    tolerance = assembly.tolerances(prog.config, residuals)
    return assembly.row_text(
        name, kinds[name], residuals[name], tolerance[name], prog.config
    )


def test_rows_follow_the_declared_ones_and_hold_when_flush() -> None:
    prog = program(2.0, 0.75)  # ground fills x and y up to the faces, part top on z = 1
    residuals = evaluate_all(prog)
    assert list(residuals) == ["on", WITHIN]
    assert residuals[WITHIN].faces == ["ground", "part"]
    kinds = assembly.kinds(assembly.entry_types(prog.config), residuals)
    assert kinds[WITHIN] == assembly.WITHIN
    assert text_of(prog, residuals).splitlines()[0].endswith("ok")
    assert (
        assembly.tinted_bodies(
            residuals, {}, tolerance=assembly.tolerances(prog.config, residuals)
        )
        == set()
    )


def test_crossing_says_which_face_and_how_far() -> None:
    prog = program(1.0, 0.875)  # part top at 1.125
    residuals = evaluate_all(prog)
    text = text_of(prog, residuals)
    assert text.splitlines()[0].endswith("x")
    assert "part reaches 0.125 past the +z bounds face" in text
    assert "ground" not in text
    tolerance = assembly.tolerances(prog.config, residuals)
    assert assembly.tinted_bodies(residuals, {}, tolerance=tolerance) == {"part"}
    assert bool(violated(residuals, assembly.tolerances(prog.config, residuals)))


def test_fixed_body_larger_than_the_bounds() -> None:
    prog = program(3.0, 0.0)  # a ground plate 3 wide in bounds 2 wide: x forever
    residuals = evaluate_all(prog)
    text = text_of(prog, residuals)
    assert text.splitlines()[0].endswith("x")
    assert "bounds too small for ground: it is 3 wide along x, the bounds 2" in text
    assert "part" not in text.split("\n", 1)[1]  # the part is inside: no line for it


def test_lm_row_is_the_reach_in_length() -> None:
    prog = program(1.0, 0.875)
    units = interference_units(prog)
    s3 = (2 / 16) ** 3  # no interference: BASE_RES
    assert units == {WITHIN: pytest.approx(s3)}
    value = float(evaluate_all(prog)[WITHIN].inequalities)
    assert value / units[WITHIN] == pytest.approx(0.125, rel=1e-12)


def test_solve_with_a_fixed_body_brings_the_part_back_in() -> None:
    """No param moves the ground: only the part's term of the row has a slope."""
    prog = program(1.0, 1.5)  # part fully above the bounds (bottom at 1.25)
    out = solve(prog)
    solved = evaluate_all(
        prog.with_params(part_z=torch.tensor([[out["part_z"]]], dtype=torch.float64))
    )
    tolerance = assembly.tolerances(prog.config, solved)
    kinds = assembly.kinds(assembly.entry_types(prog.config), solved)
    assert all(
        assembly.holds(r, kinds[n], tolerance.get(n, 0.0)) for n, r in solved.items()
    )
    assert out["part_z"] == pytest.approx(-0.5, abs=1e-6)  # on the ground
