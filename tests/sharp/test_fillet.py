"""Feature meshes of fillets: labels, tangent seams, sharp ends, watertight. CPU, resolution 32."""

import pytest
import torch
from torch import Tensor

from tests.core.test_fillet_faces import CUBE, PLATE, SCENES, _box, _fillet
from torchcad.program import CADProgram
from torchcad.sharp import faces as sharp_faces
from torchcad.sharp.faces import (
    build_faces,
    combo_equations,
    recorded_taps,
    tap_rows,
    tap_values,
)
from torchcad.sharp.labels import Labels

from .scenes import BOUNDS
from .test_feature import RES, assert_consistent


def _program(shapes: dict) -> CADProgram:
    """The scene "part" as the body "body"."""
    bounds = {
        **{axis: [-1.3, 1.3] for axis in "xyz"},
        "resolution": 16,
        "batch_size": 1,
    }
    shapes = {**shapes, "body": shapes["part"]}
    return CADProgram({"bounds": bounds, "shapes": shapes, "output": "body"}, {})


def _mesh(shapes: dict):
    """(feature mesh, largest |field| at its nodes)."""
    prog = _program(shapes)
    result = prog.feature_mesh(resolution=RES)
    assert_consistent(result)
    field = prog.get_shape()(result.vertices[0])[0]
    return result, field.abs().max().item()


def _used(labels: Labels) -> set[str]:
    """Names of the faces that have triangles."""
    return {labels.face_names[f] for f in labels.tri_face.unique().tolist()}


def _curves(labels: Labels) -> dict[frozenset, bool]:
    """Face pair -> smooth."""
    return {
        frozenset(labels.face_names[f] for f in pair): bool(smooth)
        for pair, smooth in zip(labels.curve_faces.tolist(), labels.curve_smooth)
    }


def test_one_box_edge():
    result, error = _mesh(SCENES["one box edge"])
    labels = result.labels[0]
    ball = "body|right|top"
    assert error < 1e-9
    assert ball in _used(labels)
    curves = {pair: s for pair, s in _curves(labels).items() if ball in pair}
    assert curves == {
        frozenset((ball, "body/cube/top")): True,
        frozenset((ball, "body/cube/right")): True,
        frozenset((ball, "body/cube/front")): False,
        frozenset((ball, "body/cube/back")): False,
    }
    # the seam with the top lies at x = 0.5 - radius
    names = labels.face_names
    seam = {names.index(ball), names.index("body/cube/top")}
    k = [set(pair) for pair in labels.curve_faces.tolist()].index(seam)
    seg = labels.seg[labels.curve_offsets[k] : labels.curve_offsets[k + 1]]
    x: Tensor = result.vertices[0][seg.reshape(-1)]
    assert (x[:, 0] - 0.35).abs().max() < 1e-7 and (x[:, 2] - 0.5).abs().max() < 1e-7


@pytest.mark.parametrize(
    "scene, parts", [("one box edge", 1), ("three edges at a corner", 4)]
)
def test_the_fillet_is_the_parent_of_its_round_faces(scene, parts):
    """As a blend and its sub-faces: the fillet is a face without triangles of its own."""
    result, _ = _mesh(SCENES[scene])
    labels = result.labels[0]
    names, parent = labels.face_names, labels.face_parent.tolist()
    whole = names.index("body")
    children = [name for name, p in zip(names, parent) if p == whole]
    assert children == [name for name in names if name.startswith("body|")]
    assert len(children) == parts and set(children) <= _used(labels)
    assert {p for p, name in zip(parent, names) if name not in children} == {-1}
    assert "body" not in _used(labels)


def test_a_fillet_under_a_blend_is_split_by_its_round_faces():
    """The blend's sub-faces name the round edge, not the fillet node, which owns nothing."""
    shapes = {
        **CUBE,
        "round": _fillet("cube", ["top", "right"]),
        "ball": {"type": "sphere", "radius": 0.3, "center": [0, 0, 0.6]},
        "part": {
            "type": "blend_union",
            "kind": "cubic",
            "shapes": ["round", "ball"],
            "radius": 0.1,
        },
    }
    faces = build_faces(_program(shapes), None)
    at = {name: i for i, name in enumerate(faces.display)}
    fillet, blend = at["body/round"], at["body"]
    assert fillet in faces.blends and blend in faces.blends
    assert all(fillet not in sub[1:] for sub in faces.subs)
    assert faces.parent[at["body/round|right|top"]] == fillet
    of_blend = [i for i, sub in enumerate(faces.subs) if sub[0] == blend]
    assert len(of_blend) == 7 and (faces.parent[of_blend] == blend).all()


@pytest.mark.parametrize("shift", [0.0, 0.03])
def test_box_with_round_corners(shift):
    """Where a corner ball touches a flat face, two round edges meet in a point. On a coarse grid the mesher can put a
    short curve between them there, with a node a little off the surface. All seams are smooth."""
    cube = _box([1, 1, 1], [shift, 0.5 * shift, -shift])
    result, error = _mesh({**SCENES["all box edges"], "cube": cube})
    labels = result.labels[0]
    assert error < 5e-3
    assert len(_used(labels)) == 6 + 12 + 8
    names = [name.split("|")[1:] or [name.split("/")[-1]] for name in labels.face_names]
    seams = 0
    for (a, b), smooth in zip(labels.curve_faces.tolist(), labels.curve_smooth):
        first, second = set(names[a]), set(names[b])
        if first < second or second < first:
            seams += 1
            assert smooth
    assert seams >= 2 * 12 + 3 * 8  # an edge and its 2 faces, a corner and its 3 edges


@pytest.mark.parametrize(
    "scene, side",
    [
        ("bracket", "body/sharp/boss/boss_side"),
        ("hole rim", "body/sharp/hole/hole_side"),
    ],
)
def test_round_rim(scene, side):
    result, error = _mesh(SCENES[scene])
    labels = result.labels[0]
    assert error < 1e-9
    (ball,) = [name for name in _used(labels) if "|" in name]
    top = "body/sharp/plate/top"
    curves = {pair: s for pair, s in _curves(labels).items() if ball in pair}
    assert curves == {frozenset((ball, top)): True, frozenset((ball, side)): True}
    pairs = [{labels.face_names[f] for f in p} for p in labels.curve_faces.tolist()]
    closed = [bool(c) for p, c in zip(pairs, labels.curve_closed) if ball in p]
    assert closed == [True, True]


def test_inside_edge_ends_flush_with_the_faces_next_to_it():
    """The front and back of the post grow past their own edges: they close the ends of the round edge."""
    result, error = _mesh(SCENES["inside edge that ends at two faces"])
    assert error < 1e-9
    ball = "body|plate/top|post/right"
    curves = _curves(result.labels[0])
    assert not curves[frozenset((ball, "body/sharp/post/front"))]
    assert not curves[frozenset((ball, "body/sharp/post/back"))]
    assert curves[frozenset((ball, "body/sharp/post/right"))]


def test_edge_that_does_not_exist_gives_an_empty_face():
    result, _ = _mesh(SCENES["sunk boss"])
    labels = result.labels[0]
    ball = "body|boss/boss_side|plate/top"
    assert ball in labels.face_names and ball not in _used(labels)
    assert labels.face_parent[labels.face_names.index(ball)] == labels.face_names.index(
        "body"
    )


def test_seams_are_solved_across_the_face():
    """The equations of a tangent seam: the plain face and the side of the ball, not two tangent fields."""
    prog = _program(SCENES["all box edges"])
    faces = build_faces(prog, None)
    at = {name: i for i, name in enumerate(faces.display)}
    top, edge = at["body/cube/top"], at["body|right|top"]
    corner = at["body|back|right|top"]
    assert (top, edge) in faces.seams and (edge, corner) in faces.seams
    assert (top, corner) not in faces.seams  # they touch in a point
    plain, seam = combo_equations(faces, [top, edge])
    assert plain == ({top: 1.0}, -1) and seam[1] == faces.seams[top, edge]
    rows = [row for _, row in combo_equations(faces, [corner, edge, top])]
    assert rows == [-1, faces.seams[top, edge], faces.seams[edge, corner]]


def test_the_solves_do_not_evaluate_the_margins(monkeypatch):
    """The margin taps of a fillet cost the square of its number of edges. Only the labels and checks read them."""
    passes = []

    def counted(*args, margins: bool):
        passes.append(margins)
        return recorded_taps(*args, margins=margins)

    monkeypatch.setattr(sharp_faces, "recorded_taps", counted)
    _mesh(SCENES["one box edge"])
    assert len(passes) > 10 and sum(passes) <= 3


def test_tap_rows_without_the_margins_equal_the_full_pass():
    prog = _program(SCENES["three edges at a corner"])
    faces = build_faces(prog, None)
    points = torch.rand(200, 3, dtype=torch.float64) - 0.5
    design = torch.zeros(200, dtype=torch.long)
    full = tap_values(prog, faces, points, design)
    margin = torch.zeros(len(faces.names), dtype=torch.bool)
    margin[list(faces.margin_taps)] = True
    coeff = torch.rand(200, len(faces.names), dtype=torch.float64) * ~margin
    values, picked, gradient = tap_rows(
        prog, faces, points, coeff, points.new_zeros(200), design
    )
    assert margin.any() and not values[margin].any()
    assert torch.equal(values[~margin], full[~margin])
    x = points.clone().requires_grad_()
    want = (coeff * tap_values(prog, faces, x, design).T).sum(dim=1)
    torch.testing.assert_close(picked, want.detach())
    torch.testing.assert_close(gradient, torch.autograd.grad(want.sum(), x)[0])


def test_an_equation_that_reads_a_margin_tap_is_an_error():
    faces = build_faces(prog := _program(SCENES["one box edge"]), None)
    coeff = torch.zeros(4, len(faces.names), dtype=torch.float64)
    coeff[:, 0] = coeff[1, min(faces.margin_taps)] = 1.0
    points = torch.rand(4, 3, dtype=torch.float64)
    with pytest.raises(RuntimeError, match="reads the margin taps"):
        tap_rows(prog, faces, points, coeff, points.new_zeros(4), torch.zeros(4).long())


def test_two_designs():
    shapes = {**CUBE, "body": _fillet("cube", ["top", "right"], radius="$r")}
    config = {
        "bounds": {**BOUNDS, "batch_size": 2},
        "params": {"r": 0.1},
        "shapes": {
            "cube": {**shapes["cube"], "size": "$size"},
            "body": shapes["body"],
        },
        "output": "body",
    }
    config["params"]["size"] = [1.0, 1.0, 1.0]
    radius = torch.tensor([[0.1], [0.2]], dtype=torch.float64)
    size = torch.ones(2, 3, dtype=torch.float64)
    config["shapes"]["cube"]["center"] = "$center"
    config["params"]["center"] = [0.0, 0.0, 0.0]
    params = {"r": radius, "size": size, "center": torch.zeros_like(size)}
    out = CADProgram(config, params).feature_mesh(resolution=RES)
    for d in range(2):
        assert_consistent(out[d])
        labels, points = out.labels[d], out.vertices[d]
        ball = labels.face_names.index("body|right|top")
        strip = labels.tri[labels.tri_face == ball].reshape(-1)
        low = points[strip][:, 0].min().item()
        assert abs(low - (0.5 - radius[d].item())) < 1e-7


def test_overlap_of_an_outside_and_an_inside_edge_is_refused():
    """A round upright edge that ends in a round foot: no face describes the place where both change the surface."""
    shapes = {
        **PLATE,
        "post": _box([0.6, 0.6, 1.0], [0, 0, 0.4]),
        "sharp": {"type": "union", "shapes": ["plate", "post"]},
        "part": _fillet(
            "sharp", ["plate/top", "post/right"], ["post/right", "post/front"]
        ),
    }
    with pytest.raises(NotImplementedError, match="fillet 'body' overlap"):
        _mesh(shapes)
