"""Headless tests of the Assembly tab's interference rows: text, ok/x at 0, tinted bodies, points, the LM row."""

from pathlib import Path

import numpy as np
import pytest
import torch

from torchcad.constraints import Residual
from torchcad.gui import constraints as assembly
from torchcad.gui.mesher import FeatureLabels, load_program
from torchcad.gui.solve import (
    Cancelled,
    evaluate_all,
    interference_units,
    solve,
    violated,
)

SHAPES = "tests/constraints/fixtures/interference"


def interference(value: float, point=None) -> Residual:
    points = [] if point is None else [torch.tensor([point], dtype=torch.float64)]
    return Residual(torch.zeros(1, 0), torch.tensor([[value]]), points, [])


def test_holds_only_at_zero() -> None:
    assert assembly.holds(interference(0.0), "interference")
    assert not assembly.holds(interference(1e-12), "interference")
    assert assembly.holds(interference(1e-12))  # a face row would pass at this size


def test_touch_tolerance_follows_the_float_type() -> None:
    """ok up to s^3 times 64 ulps of the bounds in the residual's float type; the solver stops on the same rule."""
    prog = load_program(Path(SHAPES, "boxes_clearance.yaml"), {})
    s3 = (2 / 64) ** 3
    f64 = {
        "b_clear": Residual(
            torch.zeros(1, 0), torch.tensor([[3e-23]], dtype=torch.float64), [], []
        )
    }
    limit = assembly.tolerances(prog.config, f64)["b_clear"]
    assert limit == pytest.approx(s3 * 64 * torch.finfo(torch.float64).eps * 2)
    assert assembly.holds(
        f64["b_clear"], "interference", limit
    )  # deep_slot_key's flush end
    assert not assembly.holds(interference(1e-15), "interference", limit)
    assert not bool(violated(f64, {"b_clear": limit}))
    f32 = {
        "b_clear": Residual(
            torch.zeros(1, 0), torch.tensor([[1e-12]], dtype=torch.float32), [], []
        )
    }
    assert assembly.tolerances(prog.config, f32)["b_clear"] > 1e3 * limit
    text = assembly.row_text("b_clear", "interference", f64["b_clear"], limit)
    assert text.splitlines()[0].endswith("ok")


def test_stop_cancels_before_the_first_evaluation() -> None:
    prog = load_program(Path(SHAPES, "boxes_clearance.yaml"), {})
    with pytest.raises(Cancelled):
        solve(prog, stop=lambda: True)


def test_row_text() -> None:
    text = assembly.row_text("clear", "interference", interference(3.2e-6))
    assert text.splitlines()[0].endswith("x") and "value 3.2e-06" in text
    assert "  ok" in assembly.row_text("clear", "interference", interference(0.0))


def test_tinted_bodies_of_violated_rows() -> None:
    bodies = {"one": ["a", "b"], "two": ["c", "d"]}
    residuals = {"one": interference(1e-6), "two": interference(0.0)}
    assert assembly.tinted_bodies(residuals, bodies) == {"a", "b"}
    assert assembly.tinted_bodies(residuals, bodies, only="two") == set()
    config = {
        "constraints": {
            "one": {"type": "interference", "bodies": ["a", "b"]},
            "t": {"type": "touch"},
        }
    }
    assert assembly.interference_pairs(config) == {"one": ["a", "b"]}


def test_tinted_body_faces() -> None:
    empty = np.zeros((0, 2), dtype=np.int64)
    labels = FeatureLabels(
        tri_face=np.arange(1),
        face_names=["a/top"],
        face_kinds=["flat"],
        face_parent=np.array([-1]),
        seg=empty,
        seg_curve=np.zeros(0, dtype=np.int64),
        curve_faces=empty,
        curve_smooth=np.zeros(0, dtype=bool),
        corners=np.zeros(0, dtype=np.int64),
        normals=np.zeros((0, 3)),
    )
    plain = assembly.face_rgba(labels, {}, (10, 20, 30))
    tinted = assembly.face_rgba(labels, {}, (10, 20, 30), tinted=True)
    assert plain[0, :3].tolist() == [10, 20, 30]
    assert tinted[0, :3].tolist() == assembly.hex_rgb(assembly.TINT)


def test_nan_points_are_dropped() -> None:
    residuals = {
        "x": interference(1e-6, [0.1, 0.2, 0.3]),
        "y": interference(0.0, [np.nan] * 3),
    }
    assert assembly.measured_points(residuals).tolist() == [[0.1, 0.2, 0.3]]


def test_evaluate_all_keeps_yaml_order() -> None:
    prog = load_program(Path(SHAPES, "boxes_clearance.yaml"), {})
    rows = ["b_level", "b_square", "b_clear", "within bounds"]
    assert list(evaluate_all(prog)) == rows  # YAML order, then the automatic row
    s3 = pytest.approx((2 / 64) ** 3)
    assert interference_units(prog) == {
        "b_clear": s3,
        "within bounds": s3,
    }


@pytest.mark.slow
def test_solve_clears_to_exactly_zero() -> None:
    """Two cubes at touch with clearance 0.05: Solve moves b out to a gap of 0.05, the row reads touch (ok)."""
    prog = load_program(Path(SHAPES, "boxes_clearance.yaml"), {})
    out = solve(prog)
    assert out["b_x"] == pytest.approx(0.55, abs=1e-6)
    solved = prog.with_params(
        **{k: torch.tensor([[v]], dtype=torch.float64) for k, v in out.items()}
    )
    rows = solved.evaluate_interferences()
    limit = assembly.tolerances(solved.config, rows)["b_clear"]
    assert 0.0 <= float(rows["b_clear"].inequalities) <= limit  # touch, up to rounding
