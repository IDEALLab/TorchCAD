"""prog.evaluate_constraints and the YAML `constraints:` key: order, names, faces, dtype, graph, batch, errors."""

import pytest
import torch

from tests.constraints import scenes
from torchcad.compiler import taps
from torchcad.constraints import Residual
from torchcad.constraints.face import face, terms
from torchcad.program import CADProgram

A, B = scenes.A, scenes.B
TOUCH = scenes.pair("touch", f"{A}/top", f"{B}/bottom")
SIDE = scenes.pair("touch", f"{A}/right", f"{B}/left")


def two_boxes(constraints: dict, dtype=torch.float64, batch: int = 1) -> CADProgram:
    config = scenes.load("two_boxes")
    config["constraints"] = constraints
    config["bounds"]["batch_size"] = batch
    params = {
        k: v.detach().to(dtype).requires_grad_(True)
        for k, v in scenes.params(config, {}, batch).items()
    }
    return CADProgram(config, params)


def test_order_names_and_faces():
    rows = two_boxes({"side": SIDE, "top": TOUCH}).evaluate_constraints()
    assert list(rows) == ["side", "top", "within bounds"]  # then the automatic row
    assert isinstance(rows["top"], Residual)
    assert rows["top"].faces == [f"{A}/top", f"{B}/bottom"]
    assert rows["top"].equalities.shape == (1, 3) and rows[
        "top"
    ].inequalities.shape == (1, 1)
    some = two_boxes({"side": SIDE, "top": TOUCH}).evaluate_constraints(["top"])
    assert list(some) == ["top", "within bounds"]
    assert torch.equal(some["top"].equalities, rows["top"].equalities)


def test_short_references_resolve():
    rows = two_boxes(
        {"top": scenes.pair("touch", "box_a/top", "box_b/bottom")}
    ).evaluate_constraints()
    assert rows["top"].faces == [f"{A}/top", f"{B}/bottom"]


def test_graph_to_params():
    prog = two_boxes({"top": TOUCH})
    rows = prog.evaluate_constraints()["top"].equalities
    (slope,) = torch.autograd.grad(rows[:, 0].sum(), prog.params["b_z"])
    assert slope.abs() > 0.5  # the gap moves with b's height


def test_rows_follow_the_params_dtype():
    rows64 = two_boxes({"top": TOUCH}).evaluate_constraints()["top"]
    rows32 = two_boxes({"top": TOUCH}, torch.float32).evaluate_constraints()["top"]
    assert rows64.equalities.dtype == torch.float64
    assert (
        rows32.equalities.dtype == torch.float32
        and rows32.inequalities.dtype == torch.float32
    )
    assert all(point.dtype == torch.float32 for point in rows32.points)
    assert torch.allclose(rows32.equalities.double(), rows64.equalities, atol=1e-5)


def test_batch_rows_per_design():
    batched = two_boxes({"top": TOUCH}, batch=3).evaluate_constraints()["top"]
    assert batched.equalities.shape == (3, 3)
    config = scenes.load("two_boxes")
    config["constraints"] = {"top": TOUCH}
    for i in range(3):
        params = {
            k: torch.tensor([[float(v) + 0.01 * i]], dtype=torch.float64)
            for k, v in config["params"].items()
        }
        one = CADProgram(config, params).evaluate_constraints()["top"]
        assert torch.allclose(batched.equalities[i], one.equalities[0], atol=1e-12)


def test_no_constraints():
    assert two_boxes({}).evaluate_constraints() == {}


def test_interference_is_skipped():
    entry = {
        "type": "interference",
        "bodies": ["a", "b"],
        "clearance": 0.0,
        "resolution": 64,
    }
    rows = two_boxes({"clear": entry, "top": TOUCH}).evaluate_constraints()
    assert list(rows) == ["top", "within bounds"]
    with pytest.raises(KeyError, match="not declared"):
        two_boxes({"clear": entry}).evaluate_constraints(["clear"])


def test_errors():
    with pytest.raises(ValueError, match="type 'mate'"):
        two_boxes(
            {"c": {"type": "mate", "face_a": "x", "face_b": "y"}}
        ).evaluate_constraints()
    with pytest.raises(ValueError, match="unknown keys"):
        two_boxes({"c": {**TOUCH, "gap": 1}}).evaluate_constraints()
    with pytest.raises(ValueError, match="face_b"):
        two_boxes({"c": {"type": "touch", "face_a": f"{A}/top"}}).evaluate_constraints()
    with pytest.raises(
        ValueError, match="unknown keys"
    ):  # the lab's `axis` is now `about`
        two_boxes(
            {"c": scenes.pair("angle", f"{A}/top", f"{B}/top", degrees=30.0, axis="x")}
        ).evaluate_constraints()
    with pytest.raises(ValueError, match="about"):
        two_boxes(
            {"c": scenes.pair("angle", f"{A}/top", f"{B}/top", degrees=30.0, about="w")}
        ).evaluate_constraints()
    with pytest.raises(KeyError, match="several paths"):
        two_boxes(
            {"c": scenes.pair("touch", "top", f"{B}/bottom")}
        ).evaluate_constraints()
    with pytest.raises(KeyError, match="no path"):
        two_boxes(
            {"c": scenes.pair("touch", "nothing/top", f"{B}/bottom")}
        ).evaluate_constraints()
    with pytest.raises(KeyError, match="not declared"):
        two_boxes({"top": TOUCH}).evaluate_constraints(["missing"])


def test_seat_columns():
    """The column layout is a contract: Seat has 6 equalities and its 3 exists rows."""
    config, params = scenes.scene("shape_seat")
    rows = CADProgram(config, params).evaluate_constraints()
    (seat, *_) = rows.values()  # then the within-bounds row
    assert seat.equalities.shape == (1, 6) and seat.inequalities.shape == (1, 3)
    assert len(seat.faces) == 6 and len(seat.points) == 4


def knobbed(kind: str, knob_z: float = 0.4) -> CADProgram:
    """two_boxes with a knob above b's top at height `knob_z`, joined by `kind` (a cubic blend_union or a plain union), and a touch on b's
    bottom. At the default height the knob is far from it (more than the radius): the blend changes nothing there."""
    config = scenes.load("two_boxes")
    shapes = config["shapes"]
    shapes["knob"] = {"type": "box", "size": [0.2, 0.2, 0.2], "center": [0, 0, knob_z]}
    shapes["b_shape"] = {"type": "union", "shapes": ["box_b", "knob"]}
    if kind == "cubic":
        shapes["b_shape"] = {
            **shapes["b_shape"],
            "type": "blend_union",
            "kind": "cubic",
            "radius": 0.05,
        }
    shapes["turned_b"]["shape"] = "b_shape"
    config["constraints"] = {"t": scenes.pair("touch", "box_a/top", "box_b/bottom")}
    return CADProgram(config, scenes.params(config, {}))


def test_touch_on_a_face_of_a_cubic_blend():
    blended = knobbed("cubic").evaluate_constraints()["t"]
    plain = knobbed("union").evaluate_constraints()["t"]
    assert torch.equal(blended.equalities, plain.equalities)
    assert torch.equal(blended.inequalities, plain.inequalities)


@pytest.mark.parametrize("path", ["box_b/top", "knob/bottom", "b_shape"])
def test_cubic_blend_terms_are_its_margin(path):
    """The largest term of a face is its margin (taps.margin), also through a cubic blend, and for the blend strip
    (the blend node's own face). The knob sits on b's top here: the blend is active."""
    prog = knobbed("cubic", knob_z=0.2)
    f = face(prog, path)
    points = torch.rand(1, 500, 3, dtype=torch.float64) - torch.tensor([0.5, 0.5, 0.3])
    table, values = f.record(points)
    t = torch.stack([term.value(values) for term in terms(table, f.local_path)])
    torch.testing.assert_close(
        t.amax(dim=0), taps.margin(table, values, f.local_path), atol=1e-12, rtol=0
    )
