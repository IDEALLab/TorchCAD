"""The faces of a fillet: names, taps, margins (which face owns the surface) and face constraints.

Run with: python -m pytest tests/core/test_fillet_faces.py -v
"""

import pytest
import torch
from torch import Tensor

from tests.constraints.scenes import pair
from tests.taps_helpers import program
from torchcad.compiler import interp, taps
from torchcad.constraints.face import face
from torchcad.constraints.rows import best_exposure, centroid
from torchcad.program import CADProgram
from torchcad.stdlib.primitives import FACE_NAMES

RADIUS = 0.15
NEAR_A_CURVE = (
    5e-3  # two faces have a margin of 0 on a curve: leave out points this close to one
)


def _box(size: list[float], center: list[float]) -> dict:
    return {"type": "box", "size": size, "center": center}


def _cylinder(name: str, radius: float, low: float, high: float) -> dict:
    """A cylinder along z. Its side face is <name>_side."""
    side = {"type": "circle", "radius": radius, "center": [0, 0], "plane": "xy"}
    solid = {"type": "extrude", "shape": f"{name}_side", "axis": "z"}
    return {f"{name}_side": side, name: {**solid, "min": low, "max": high}}


def _join(kind: str, *names: str) -> dict:
    return {"type": kind, "shapes": list(names)}


def _fillet(shape: str, *edges: list[str], radius: float | str = RADIUS) -> dict:
    return {"type": "fillet", "shape": shape, "edges": list(edges), "radius": radius}


CUBE = {"cube": _box([1, 1, 1], [0, 0, 0])}
PLATE = {"plate": _box([2, 2, 0.4], [0, 0, -0.2])}
BOX_EDGES = [
    [first, second]
    for i in range(3)
    for j in range(i)
    for first in FACE_NAMES[i]
    for second in FACE_NAMES[j]
]


def _boss(top: float) -> dict:
    """A plate (top at z = 0) and a cylinder on it, their edge round."""
    return {
        **PLATE,
        **_cylinder("boss", 0.4, -0.3, top),
        "sharp": _join("union", "plate", "boss"),
        "part": _fillet("sharp", ["plate/top", "boss_side"]),
    }


SCENES = {
    "one box edge": {**CUBE, "part": _fillet("cube", ["top", "right"])},
    "all box edges": {**CUBE, "part": _fillet("cube", *BOX_EDGES)},
    "two edges without a corner": {
        **CUBE,
        "part": _fillet("cube", ["top", "right"], ["top", "front"]),
    },
    "three edges at a corner": {
        **CUBE,
        "part": _fillet("cube", ["top", "right"], ["top", "back"], ["right", "back"]),
    },
    "bracket": _boss(0.6),
    "boss lower than the radius": _boss(0.08),
    "sunk boss": _boss(-0.05),
    "hole rim": {
        **PLATE,
        **_cylinder("hole", 0.4, -1.0, 1.0),
        "sharp": {"type": "difference", "shapes": ["plate", "hole"]},
        "part": _fillet("sharp", ["plate/top", "hole_side"]),
    },
    "inside edge that ends at two faces": {
        **PLATE,
        "post": _box([0.6, 0.6, 1.0], [0, 0, 0.4]),
        "sharp": _join("union", "plate", "post"),
        "part": _fillet("sharp", ["plate/top", "post/right"]),
    },
    "extrusion, moved and scaled": {
        "side": {
            "type": "rectangle",
            "size": [1, 0.8],
            "center": [0, 0],
            "plane": "xy",
        },
        "bar": {
            "type": "extrude",
            "shape": "side",
            "axis": "z",
            "min": -0.4,
            "max": 0.4,
        },
        "big": {"type": "scale", "shape": "bar", "factor": 1.3},
        "turned": {"type": "rotate", "shape": "big", "axis": "x", "angle": 30},
        "part": _fillet(
            "turned",
            ["bar/end", "side/right"],
            ["bar/end", "side/back"],
            ["side/right", "side/back"],
        ),
    },
    "a fillet below a union and next to another fillet": {
        **_cylinder("boss", 0.4, -0.2, 0.9),
        "round_boss": _fillet("boss", ["end", "boss_side"], radius=0.1),
        **PLATE,
        "cube": _box([0.5, 0.5, 0.5], [0.8, 0.8, 0.1]),
        "sharp": _join("union", "plate", "round_boss", "cube"),
        "round": _fillet("sharp", ["cube/top", "cube/left"]),
        "post": _box([0.3, 0.3, 2.0], [-0.7, -0.7, 0]),
        "part": _join("union", "round", "post"),
    },
}
# scenes in which a round face owns nothing
EMPTY = {"sunk boss"}


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def _points(n: int, half: float = 1.3) -> Tensor:
    return (torch.rand(n, 3, dtype=torch.float64) - 0.5) * 2 * half


def _surface(prog: CADProgram, n: int = 8000) -> Tensor:
    """Points on the surface, (N, 3)."""
    x, shape = _points(n), prog.get_shape()
    for _ in range(12):
        x.requires_grad_(True)
        value = shape(x)[0]
        (slope,) = torch.autograd.grad(value.sum(), x)
        length = slope.pow(2).sum(-1, keepdim=True).clamp(min=1e-12)
        x = (x - value[:, None] * slope / length).detach()
    return x[shape(x)[0].abs() < 1e-10]


def _record(prog: CADProgram, x: Tensor):
    """(node table, values, faces, margins (F, N)) at points (N, 3)."""
    x = x[None].requires_grad_(True)
    with taps.record(prog) as recorder:
        prog.get_shape()(x)
    table = taps.NodeTable(recorder.nodes)
    faces = table.leaves()
    margins = [taps.margin(table, recorder.values, f, x)[0].detach() for f in faces]
    return table, recorder.values, faces, torch.stack(margins)


# ---- names and taps ----


def test_names():
    prog = program(SCENES["bracket"], "part")
    with taps.record(prog) as recorder:
        prog.get_shape()(_points(5))
    table = taps.NodeTable(recorder.nodes)
    round_faces = [f for f in table.leaves() if table.nodes[f].face == "fillet"]
    assert [taps.face_name(table, f) for f in round_faces] == [
        "part[boss/boss_side,plate/top]"
    ]
    assert table.resolve("part[boss/boss_side,plate/top]") == round_faces[0]
    # the fillet leaves the other faces where they are: they keep the names they have without it
    assert taps.face_name(table, "part/sharp/plate/top") == "sharp/plate/top"
    assert table.resolve("sharp/plate/top") == "part/sharp/plate/top"
    assert taps.face_name(table, "part") == "part"


def test_a_fillet_below_another_node_keeps_the_names_of_that_node():
    moved = {"type": "translate", "shape": "part", "offset": [0.1, 0.0, 0.0]}
    prog = program({**SCENES["bracket"], "moved": moved}, "moved")
    with taps.record(prog) as recorder:
        prog.get_shape()(_points(5))
    table = taps.NodeTable(recorder.nodes)
    names = [taps.face_name(table, f) for f in table.leaves()]
    assert "moved/sharp/plate/top" in names
    assert "moved/part[boss/boss_side,plate/top]" in names
    assert not any(name.startswith("moved/part/") for name in names)


def test_names_do_not_depend_on_the_order_of_the_edges():
    names = []
    for edges in (BOX_EDGES, [edge[::-1] for edge in BOX_EDGES[::-1]]):
        prog = program({**CUBE, "part": _fillet("cube", *edges)}, "part")
        with taps.record(prog) as recorder:
            prog.get_shape()(_points(5))
        table = taps.NodeTable(recorder.nodes)
        names.append([taps.face_name(table, f) for f in table.leaves()])
    assert names[0] == names[1]
    assert len(names[0]) == 6 + 12 + 8
    assert "part[right,top]" in names[0] and "part[back,right,top]" in names[0]


def test_taps_are_the_round_fields():
    p = _points(2000)
    p[:, 1] = 0.0
    x, z = p[:, 0] - 0.5 + RADIUS, p[:, 2] - 0.5 + RADIUS
    prog = program(SCENES["one box edge"], "part")
    out = prog.taps(p, ["part[right,top]"], backend="eager")["part[right,top]"][0]
    torch.testing.assert_close(out, torch.hypot(x, z) - RADIUS, rtol=0, atol=1e-7)

    # an inside edge: > 0 outside the solid too
    x, z = p[:, 0] - 0.3 - RADIUS, p[:, 2] - RADIUS
    prog = program(SCENES["inside edge that ends at two faces"], "part")
    name = "part[plate/top,post/right]"
    out = prog.taps(p, [name], backend="eager")[name][0]
    torch.testing.assert_close(out, RADIUS - torch.hypot(x, z), rtol=0, atol=1e-7)


@pytest.mark.parametrize("name", ["bracket", "two edges without a corner"])
def test_traced_taps_equal_eager(name):
    prog = program(SCENES[name], "part")
    p = _points(500).float()
    nodes = taps.node_program(prog, "cpu", torch.float32)
    paths = [path for path, node in nodes.table.nodes.items() if node.tappable]
    compiled = nodes.with_taps(paths)
    out = interp.run(compiled.lowered.tape, p, compiled.param_buffer())
    _, eager = taps.eager_taps(prog, p, {})
    assert set(paths) == set(eager.nodes)
    for path in paths:
        got, want = out[taps.TAP_PREFIX + path], eager.values[path]
        torch.testing.assert_close(got, want.expand_as(got), rtol=1e-4, atol=2e-5)


def test_plain_evaluation_calls_no_extra_nodes():
    """The margins cost nothing unless taps are recorded."""
    from torchcad.core import node_call_hook

    seen = []

    def hook(shape, points, evaluate):
        seen.append(shape.name)
        return evaluate(shape, points)

    prog = program(SCENES["one box edge"], "part")
    token = node_call_hook.set(hook)
    try:
        prog.get_shape()(_points(5))
    finally:
        node_call_hook.reset(token)
    assert seen[:2] == ["part", "cube"] and set(seen[2:]) == {
        "right",
        "left",
        "back",
        "front",
        "top",
        "bottom",
    }


# ---- margins ----


@pytest.mark.parametrize("scene", SCENES)
@pytest.mark.parametrize("offset", [0.0, 1e-3, -1e-3])
def test_one_face_owns_every_surface_point(scene, offset):
    """At and next to the surface exactly one face has a margin < 0, and its field is the active term. The round faces
    own where the fillet changed the field, or a face that grew there."""
    prog = program(SCENES[scene], "part")
    x = _surface(prog).requires_grad_(True)
    out = prog.get_shape()(x)[0]
    (normal,) = torch.autograd.grad(out.sum(), x)
    x = (x + offset * normal / normal.norm(dim=-1, keepdim=True)).detach()
    table, values, faces, margins = _record(prog, x)
    clear = (margins.abs() > NEAR_A_CURVE).all(dim=0)
    assert clear.sum() > 0.2 * len(x)
    owns = margins[:, clear] < 0
    assert (owns.sum(dim=0) == 1).all()

    fields = torch.stack([values[f][0].detach() for f in faces])[:, clear]
    owner = fields.gather(0, owns.to(torch.int8).argmax(dim=0)[None])[0]
    scale = 1.3 if "scaled" in scene else 1.0  # a leaf's field is below the scale op
    active = prog.get_shape()(x[clear])[0]
    if offset == 0 or scale == 1.0:
        # a face of a cut shape has its own field with the other sign
        torch.testing.assert_close(owner.abs(), active.abs(), rtol=0, atol=1e-7)
    is_round = torch.tensor([table.nodes[f].face == "fillet" for f in faces])
    assert owns[is_round].any() == (scene not in EMPTY)


@pytest.mark.parametrize(
    "scene, parts",
    [
        ("one box edge", {"right|top"}),
        (
            "three edges at a corner",
            {"back|right", "back|top", "right|top", "back|right|top"},
        ),
        ("bracket", {"boss/boss_side|plate/top"}),
    ],
)
def test_the_fillet_name_means_all_round_faces(scene, parts):
    """The name of the fillet owns what any of its round edges and corners owns: all the fillet changed."""
    prog = program(SCENES[scene], "part")
    x = _surface(prog)
    table, values, _, _ = _record(prog, x)
    names = [taps.face_name(table, f) for f in taps.round_faces(table, "part")]
    assert set(names) == {f"part[{part}]".replace("|", ",") for part in parts}
    whole = taps.margin(table, values, "part")[0].detach()
    each = torch.stack([taps.margin(table, values, n)[0].detach() for n in names])
    assert ((whole < 0) == (each < 0).any(dim=0)).all()
    clear = whole.abs() > NEAR_A_CURVE
    sharp = values[table.nodes["part"].children[0]][0].detach()
    is_round = sharp.abs() > 1e-6
    assert is_round.any() and torch.equal((whole < 0)[clear], is_round[clear])
    # the taps it says it needs are enough
    needed = {p: values[p] for p in taps.margin_taps(table, "part")}
    assert torch.equal(taps.margin(table, needed, "part")[0], whole)


def test_an_edge_that_does_not_exist_owns_nothing_under_both_names():
    prog = program(SCENES["sunk boss"], "part")
    x = _surface(prog)
    table, values, _, _ = _record(prog, x)
    for name in ("part", "part[boss/boss_side,plate/top]"):
        assert (taps.margin(table, values, name) > 0).all()


def test_a_face_keeps_its_part_and_loses_the_strip():
    prog = program(SCENES["one box edge"], "part")
    x = torch.tensor([[0.0, 0.1, 0.5], [0.3, 0.1, 0.5], [0.4, 0.1, 0.5]])
    _, _, faces, margins = _record(prog, x.double())
    top = margins[faces.index("part/cube/top")]
    # the seam is at x = 0.35: the margin is the distance to it
    expected = torch.tensor([-0.35, -0.05, 0.05], dtype=torch.float64)
    torch.testing.assert_close(top, expected, rtol=0, atol=1e-7)


def test_coincident_faces_still_tie():
    """The bottoms of a plate and a post are one plane. Both own it, as without a fillet."""
    shapes = {
        "plate": _box([2, 2, 0.4], [0, 0, 0.2]),
        "post": _box([0.6, 0.6, 1.0], [0, 0, 0.5]),
        "sharp": _join("union", "plate", "post"),
        "part": _fillet("sharp", ["plate/top", "post/left"]),
    }
    x = torch.tensor([[0.0, 0.1, 0.0], [0.7, 0.1, 0.0]], dtype=torch.float64)
    _, _, faces, margins = _record(program(shapes, "part"), x)
    plate, post = (
        margins[faces.index(f"part/sharp/{n}/bottom")] for n in ("plate", "post")
    )
    assert (plate < 0).all()
    assert (post < 0).tolist() == [True, False]


def test_margin_gradients_reach_the_radius():
    radius = torch.tensor([[RADIUS]], dtype=torch.float64, requires_grad=True)
    shapes = {**CUBE, "part": _fillet("cube", ["top", "right"], radius="$r")}
    prog = program(shapes, "part", {"r": radius})
    x = torch.tensor([[[0.3, 0.1, 0.5]]], dtype=torch.float64, requires_grad=True)
    with taps.record(prog) as recorder:
        prog.get_shape()(x)
    table = taps.NodeTable(recorder.nodes)
    margin = taps.margin(table, recorder.values, "part/cube/top", x)
    margin.sum().backward()
    # margin = x - (0.5 - r)
    assert abs(radius.grad.item() - 1.0) < 1e-6
    torch.testing.assert_close(
        x.grad[0, 0], torch.tensor([1.0, 0.0, 0.0]).double(), rtol=0, atol=1e-6
    )


# ---- face constraints ----


def _touch(cap: dict, face_a: str = "cap/top") -> CADProgram:
    """A box that touches the top of `cap`, with the constraint."""
    config = {
        "bounds": {
            **{axis: [-1.0, 1.0] for axis in "xyz"},
            "resolution": 16,
            "batch_size": 1,
        },
        "params": {"r": RADIUS},
        "shapes": {**cap, "lid": _box([0.4, 0.4, 0.2], [0, 0, 0.6])},
        "output": ["body", "lid"],
        "constraints": {"t": pair("touch", face_a, "lid/bottom")},
    }
    radius = torch.tensor([[RADIUS]], dtype=torch.float64, requires_grad=True)
    return CADProgram(config, {"r": radius})


def _cap(width: float, *edges: list[str]) -> dict:
    """A box of this width, its top at z = 0.5."""
    return {
        "cap": _box([width, 1, 1], [0, 0, 0]),
        "body": _fillet("cap", *edges, radius="$r"),
    }


def test_a_mate_reads_the_face_without_the_strip():
    prog = _touch(_cap(1.0, ["top", "right"]))
    # the seeds that show cover x = -0.5 .. 0.35
    middle = centroid(face(prog, "cap/top"))[0]
    assert abs(middle[0].item() + RADIUS / 2) < 0.03
    rows = prog.evaluate_constraints()["t"]
    assert rows.equalities.abs().max() < 1e-6 and (rows.inequalities <= 0).all()
    rows.equalities.sum().backward()


def test_a_face_that_the_fillet_removed_is_reported():
    """The strips of both edges meet: nothing of the top is left."""
    edges = [["top", "right"], ["top", "left"]]
    kept, removed = (
        face(_touch(_cap(width, *edges)), "cap/top") for width in (0.4, 0.28)
    )
    assert best_exposure(kept).item() < 0 < best_exposure(removed).item()


def test_constraint_on_a_round_face_is_refused():
    with pytest.raises(NotImplementedError, match=r"body\[right,top\].*fillet 'body'"):
        _touch(_cap(1.0, ["top", "right"]), "body[right,top]").evaluate_constraints()
    with pytest.raises(NotImplementedError, match="'body' is a fillet"):
        _touch(_cap(1.0, ["top", "right"]), "body").evaluate_constraints()
