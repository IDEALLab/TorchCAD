"""point_gradient (torchcad.utils.point_gradient): a field's gradient inside an op, eager and on the tape.

Run with: python -m pytest tests/compiler/test_point_gradient.py -v
"""

import copy
import math
import sys

import pytest
import torch
from torch import Tensor

from torchcad.compiler import interp
from torchcad.compiler.ad import forward, point_seeds, vjp
from torchcad.compiler.frontend import incremental
from torchcad.compiler.frontend.lower import lower_fn, trace
from torchcad.compiler.program import body_outputs, compile_program
from torchcad.program import CADProgram
from torchcad.utils.iteration import fixed_iterations, watch_iterations
from torchcad.utils.point_gradient import point_gradient

DTYPE = torch.float64
SIZE = torch.tensor([[0.6]], dtype=DTYPE)


def bump(points: Tensor, size: Tensor) -> Tensor:
    """A smooth field with a norm, a clamp and a min in it: [B, N, 3] -> [B, N]."""
    x, y, z = points.unbind(dim=-1)
    side = torch.linalg.vector_norm(points[..., :2], dim=-1) - size
    wave = torch.sin(3 * x) * y / (2 + z * z) + size * z
    return torch.minimum(side, wave) + (z - size).clamp(min=0) ** 2


def slope_field(points: Tensor, values: dict[str, Tensor]) -> dict[str, Tensor]:
    """A field made from the value and the gradient of bump at [N, 3] points: {"field": [B, N]}."""
    size = values["size"]
    points = points[None].expand(len(size), -1, -1)
    moved = points * size[..., None]
    value, gradient = point_gradient(lambda p: bump(p, size), moved, keep_graph=True)
    x, y, z = gradient.unbind(dim=-1)
    return {"field": value * x + torch.sin(y) * size + z * z}


def _points(n: int) -> Tensor:
    g = torch.Generator().manual_seed(0)
    return torch.rand(n, 3, generator=g, dtype=DTYPE) * 2 - 1


def _close(a: Tensor, b: Tensor) -> None:
    torch.testing.assert_close(a, b, rtol=0, atol=1e-12)


def test_eager_gradient_per_design() -> None:
    """Each design gets the gradient of its own field, also in float differences."""
    size = torch.tensor([[0.6], [0.3]], dtype=DTYPE)
    p = _points(200)[None].expand(2, -1, -1)
    value, gradient = point_gradient(lambda q: bump(q, size), p, keep_graph=False)
    assert torch.equal(value, bump(p, size))
    assert not value.requires_grad and not gradient.requires_grad
    h = 1e-6
    for axis in range(3):
        step = h * torch.eye(3, dtype=DTYPE)[axis]
        slope = (bump(p + step, size) - bump(p - step, size)) / (2 * h)
        torch.testing.assert_close(gradient[..., axis], slope, rtol=0, atol=1e-6)


def test_tape_equals_eager() -> None:
    """Value, and reverse mode through the tangents (second derivatives of the field), for two designs."""
    lowered = lower_fn(slope_field, {"size": SIZE}, "cpu", DTYPE)
    sizes = torch.tensor([[0.6], [0.4]], dtype=DTYPE).requires_grad_()
    p = _points(500).requires_grad_()
    weights = torch.rand(
        2, 500, dtype=DTYPE, generator=torch.Generator().manual_seed(1)
    )
    eager = slope_field(p, {"size": sizes})["field"]
    out = interp.run(lowered.tape, p.detach(), sizes.detach())["field"]
    _close(out, eager.detach())

    p_grad, size_grad = torch.autograd.grad((eager * weights).sum(), [p, sizes])
    grads = interp.run(vjp(lowered.tape), p.detach(), sizes.detach(), [weights])
    for axis in range(3):
        _close(grads[f"grad_point{axis}"].sum(0), p_grad[:, axis])
    _close(grads["grad_param0"].sum(1, keepdim=True), size_grad)


def test_forward_mode_through_the_tangents() -> None:
    tape = lower_fn(slope_field, {"size": SIZE}, "cpu", DTYPE).tape
    p = _points(300)
    x = p.clone().requires_grad_()
    slope_field(x, {"size": SIZE})["field"].sum().backward()
    tangents = interp.run(forward(tape, point_seeds()), p, SIZE)
    for axis in range(3):
        _close(tangents[f"tangent{axis}_field"][0], x.grad[:, axis])


def test_trace_runs_the_field_once() -> None:
    graph, _ = trace(slope_field, {"size": SIZE}, "cpu", DTYPE)
    targets = [str(node.target) for node in graph.graph.nodes]
    assert targets.count("torchcad.grad_begin.default") == 1
    assert targets.count("torchcad.grad_end.default") == 1
    assert targets.count("aten.minimum.default") == 1


def test_loop_is_seen_and_refused() -> None:
    """A solver loop has no tangent rule: watch_iterations tells the caller, and the lowering raises."""

    def root(p: Tensor) -> Tensor:
        """sqrt(1 + x^2) by Newton steps."""
        square = 1 + p[..., 0] ** 2
        start = 1 + p[..., 0].abs()
        (out,) = fixed_iterations(lambda r: ((r + square / r) / 2,), (start,), 4)
        return out

    def field(points: Tensor, values: dict[str, Tensor]) -> dict[str, Tensor]:
        p = points[None] * values["size"][..., None]
        return {"field": point_gradient(root, p, keep_graph=True)[1][..., 0]}

    p = _points(10)[None]
    with watch_iterations() as watch:
        bump(p, SIZE)
    assert not watch.has_loop
    with watch_iterations() as watch:
        root(p)
    assert watch.has_loop
    with pytest.raises(NotImplementedError, match="iterate"):
        lower_fn(field, {"size": SIZE}, "cpu", DTYPE)


# ---- in fillet ----

BRACKET = {
    "plate": {"type": "box", "size": [1.4, 1.2, 0.4], "center": [0, 0, 0]},
    "disk": {"type": "circle", "radius": "$boss", "center": [0, 0], "plane": "xy"},
    "boss": {"type": "extrude", "shape": "disk", "axis": "z", "min": 0.0, "max": 0.7},
    "sharp": {"type": "union", "shapes": ["plate", "boss"]},
    "round": {
        "type": "fillet",
        "shape": "sharp",
        "edges": [["plate/top", "disk"]],
        "radius": "$r",
    },
    "ball": {"type": "sphere", "radius": 0.2, "center": [0.6, 0.6, 0.6]},
    "part": {"type": "union", "shapes": ["round", "ball"]},
}
HEIGHTS = [[0.1, 0.1, 0.1, 0.1], [0.1, 0.5, 0.5, 0.1], [0.1, 0.4, 0.4, 0.1], [0.1] * 4]
SKIN = {
    "skin": {
        "type": "bezier_surface",
        "control_net": [
            [[x, y, z] for y, z in zip((-0.7, -0.2, 0.2, 0.7), row)]
            for x, row in zip((-0.9, -0.3, 0.3, 0.9), HEIGHTS)
        ],
    },
    "clip": {"type": "box", "size": [1.0, 0.8, 1.0], "center": [0, 0, 0]},
    "core": {"type": "intersection", "shapes": ["skin", "clip"]},
    "part": {
        "type": "fillet",
        "shape": "core",
        "edges": [["skin", "clip/right"]],
        "radius": "$r",
    },
}


def program(shapes: dict, params: dict[str, float]) -> CADProgram:
    axis = [-1, 1]
    bounds = {"x": axis, "y": axis, "z": axis, "resolution": 32, "batch_size": 1}
    config = {"params": params, "bounds": bounds, "shapes": shapes, "output": "part"}
    values = {k: torch.tensor([[v]], dtype=DTYPE) for k, v in params.items()}
    return CADProgram(copy.deepcopy(config), values)


@pytest.mark.parametrize(
    "edit",
    [
        {"ball": {**BRACKET["ball"], "radius": 0.25}},
        {"plate": {**BRACKET["plate"], "size": [1.5, 1.2, 0.4]}},
        {"disk": {**BRACKET["disk"], "center": [0.1, 0]}},
        {"round": {**BRACKET["round"], "edges": [["disk", "boss/end"]]}},
    ],
    ids=["outside", "face", "curved face", "edges"],
)
def test_incremental_trace_with_markers(
    edit: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After an edit, the fragments with gradient markers inside give the tape of a fresh trace."""
    params = {"r": 0.1, "boss": 0.25}
    first, second = program(BRACKET, params), program({**BRACKET, **edit}, params)
    incremental.clear()
    monkeypatch.setenv(incremental.ENV, "1")
    compile_program(first, "cpu", DTYPE)
    before = incremental.STATS.copy()
    reused = compile_program(second, "cpu", DTYPE).lowered.tape
    if "ball" in edit:  # the fillet itself is a reused fragment
        assert incremental.STATS["eval_hit"] > before["eval_hit"]
        assert incremental.STATS["mismatch"] == before["mismatch"]
    monkeypatch.setenv(incremental.ENV, "0")
    fresh = compile_program(second, "cpu", DTYPE).lowered.tape
    assert reused.instrs == fresh.instrs and reused.outputs == fresh.outputs


def test_edit_of_a_fillet_keeps_the_params_of_its_shape(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the fillet changes: its reused shape still reads its params (the fillet evaluates it again)."""
    shapes = {
        "disk": BRACKET["disk"],
        "boss": {**BRACKET["boss"], "max": "$h"},
        "part": {
            "type": "fillet",
            "shape": "boss",
            "edges": [["disk", "boss/end"]],
            "radius": 0.1,
        },
    }
    params = {"boss": 0.25, "h": 0.7}
    first = program(shapes, params)
    second = program({**shapes, "part": {**shapes["part"], "radius": 0.12}}, params)
    incremental.clear()
    monkeypatch.setenv(incremental.ENV, "1")
    compile_program(first, "cpu", DTYPE)
    before = incremental.STATS.copy()
    reused = compile_program(second, "cpu", DTYPE)
    assert incremental.STATS["build_hit"] > before["build_hit"]  # the boss is reused
    monkeypatch.setenv(incremental.ENV, "0")
    fresh = compile_program(second, "cpu", DTYPE).lowered.tape
    assert reused.lowered.tape.instrs == fresh.instrs
    # a lower boss: the field above it changes
    p = torch.tensor([[0.0, 0.1, 0.6]], dtype=DTYPE)
    values = {**reused.defaults, "h": torch.tensor([[0.5]], dtype=DTYPE)}
    (out,) = interp.run(reused.lowered.tape, p, reused.param_buffer(values)).values()
    (eager,) = body_outputs(second, p, values).values()
    _close(out, eager)


ROD = {
    "plate": BRACKET["plate"],
    "disk": BRACKET["disk"],
    "rod": {"type": "extrude", "shape": "disk", "axis": "z", "min": -0.9, "max": 0.9},
    "tilted": {"type": "rotate", "shape": "rod", "axis": "y", "angle": "$tilt"},
    "round": {
        "type": "fillet",
        "shape": "sharp",
        "edges": [["plate/top", "disk"]],
        "radius": "$r",
    },
    "part": {"type": "translate", "shape": "round", "offset": ["$move", 0.0, 0.0]},
}
ON_AXIS = {
    "post": {"sharp": {"type": "union", "shapes": ["plate", "tilted"]}},
    "hole": {"sharp": {"type": "difference", "shapes": ["plate", "tilted"]}},
}


@pytest.mark.parametrize("tilt", [0.0, 0.5], ids=["square", "tilted"])
@pytest.mark.parametrize("kind", ON_AXIS)
def test_gradients_are_finite_on_the_axis_of_a_cylinder(kind: str, tilt: float) -> None:
    """A cylinder has no normal on its axis. The gradients there are finite, in the points and in every param (also
    the offset of a translate above the fillet), and the tape gives those of eager."""
    params = {"r": 0.1, "boss": 0.25, "tilt": tilt, "move": 0.0}
    prog = program({**ROD, **ON_AXIS[kind]}, params)
    along = torch.tensor([[0.0], [0.2], [0.3]], dtype=DTYPE)
    axis = torch.tensor([[math.sin(tilt), 0.0, math.cos(tilt)]], dtype=DTYPE)
    points = torch.cat([along * axis, _points(20)])

    p = points.clone().requires_grad_()
    inputs = {
        k: torch.tensor([[v]], dtype=DTYPE, requires_grad=True)
        for k, v in params.items()
    }
    (eager,) = body_outputs(prog, p, inputs).values()
    p_grad, *param_grads = torch.autograd.grad(eager.sum(), [p, *inputs.values()])
    assert p_grad.isfinite().all()
    assert all(grad.isfinite().all() for grad in param_grads)

    incremental.clear()
    compiled = compile_program(prog, "cpu", DTYPE)
    weights = torch.ones(1, len(points), dtype=DTYPE)
    grads = interp.run(
        vjp(compiled.lowered.tape), points, compiled.param_buffer(), [weights]
    )
    for a in range(3):
        torch.testing.assert_close(
            grads[f"grad_point{a}"][0], p_grad[:, a], rtol=0, atol=1e-10
        )
    for name, grad in zip(inputs, param_grads):
        (slot,) = compiled.lowered.param_slots[name]
        row = grads[f"grad_param{slot}"].sum(1, keepdim=True)
        torch.testing.assert_close(row, grad, rtol=1e-10, atol=1e-10)


def test_face_with_a_solver_loop_uses_differences(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An edge between a bezier_surface (Newton loops) and a box face: compiled as in eager."""
    module = sys.modules["torchcad.stdlib.operations.fillet"]
    monkeypatch.setattr(module, "CURVED_STEPS", 0)  # keeps the tape small
    differences = []
    original = module._central_differences

    def counted(field, points: Tensor, step: Tensor) -> Tensor:
        differences.append(1)
        return original(field, points, step)

    monkeypatch.setattr(module, "_central_differences", counted)
    prog = program(SKIN, {"r": 0.1})
    p = _points(400) * 0.7
    incremental.clear()
    compiled = compile_program(prog, "cpu", DTYPE)
    traced = len(differences)
    (out,) = interp.run(compiled.lowered.tape, p, compiled.param_buffer()).values()
    (eager,) = body_outputs(prog, p, {}).values()
    # The trace and the eager run each use differences (--incr-verify traces a second time).
    assert traced > 0 and len(differences) > traced
    _close(out, eager)
    assert ((eager - prog.get_shape().inputs[0](p)).abs() > 1e-3).any()
