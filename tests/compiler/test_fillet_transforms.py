"""fillet with transforms on a filleted face's path: the traced tape vs eager, values and gradients (CPU).

The op moves points to a face with the transforms' point maps (frames.compose_frame), so the trace has
their matrix ops: transpose, bmm, diag_embed, diagonal.
"""

import sys

import pytest
import torch
from torch import Tensor

from torchcad.compiler import interp
from torchcad.compiler.ad import vjp
from torchcad.compiler.frontend import incremental
from torchcad.compiler.program import body_outputs, compile_program
from torchcad.program import CADProgram

PARAMS = {"r": 0.1, "boss": 0.25, "shift": 0.1, "angle": 20.0, "factor": 1.2}
TRANSLATE = {"type": "translate", "offset": ["$shift", 0.05, -0.1]}
ROTATE = {"type": "rotate", "axis": "x", "angle": "$angle"}
ROTATE_VECTOR = {"type": "rotate", "rotation_vector": ["$angle", 10.0, 5.0]}
MIRROR = {"type": "mirror", "plane": "xy", "offset": "$shift"}
SCALE = {"type": "scale", "factor": "$factor"}
STRETCH = {"type": "scale", "factor": ["$factor", 0.9, 1.1]}
CHAINS = {
    "translate": [TRANSLATE],
    "rotate": [ROTATE],
    "rotate_vector": [ROTATE_VECTOR],
    "mirror": [MIRROR],
    "scale": [SCALE],
    "stretch": [STRETCH],
    "rotate_translate": [ROTATE, TRANSLATE],
    "stretch_rotate": [STRETCH, ROTATE],
    "mirror_scale": [MIRROR, SCALE],
}


def bracket(chain: list[dict], dtype: torch.dtype) -> CADProgram:
    """A plate and a boss moved by a chain of transforms, with a round foot and a round top edge."""
    shapes: dict[str, dict] = {
        "plate": {"type": "box", "size": [1.4, 1.2, 0.4], "center": [0, 0, 0]},
        "boss_circle": {
            "type": "circle",
            "radius": "$boss",
            "center": [0, 0],
            "plane": "xy",
        },
        "boss": {
            "type": "extrude",
            "shape": "boss_circle",
            "axis": "z",
            "min": -0.7,
            "max": 0.7,
        },
    }
    top = "boss"
    for k, transform in enumerate(chain):
        shapes[f"moved{k}"] = {**transform, "shape": top}
        top = f"moved{k}"
    shapes["bracket"] = {"type": "union", "shapes": ["plate", top]}
    shapes["part"] = {
        "type": "fillet",
        "shape": "bracket",
        "edges": [["plate/top", "boss_circle"], ["boss/end", "boss_circle"]],
        "radius": "$r",
    }
    used = {k: v for k, v in PARAMS.items() if f"'${k}'" in repr(shapes)}
    axis = [-1, 1]
    bounds = {"x": axis, "y": axis, "z": axis, "resolution": 32, "batch_size": 1}
    config = {"params": used, "bounds": bounds, "shapes": shapes, "output": "part"}
    return CADProgram(
        config, {k: torch.tensor([[v]], dtype=dtype) for k, v in used.items()}
    )


def only(outputs: dict[str, Tensor]) -> Tensor:
    """The field of the one body."""
    (out,) = outputs.values()
    return out


@pytest.mark.parametrize("steps", [0, 2])
@pytest.mark.parametrize("chain", CHAINS)
def test_tape_equals_eager(
    chain: str, steps: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Field, d / d points and d / d every param, for a batch of designs (fp64: differences are rounding). Every chain
    with and without more Newton steps, whichever the op would pick for it."""
    dtype = torch.float64
    module = sys.modules["torchcad.stdlib.operations.fillet"]
    monkeypatch.setattr(module, "_newton_steps", lambda tree, faces: steps)
    prog = bracket(CHAINS[chain], dtype)
    incremental.clear()
    compiled = compile_program(prog, "cpu", dtype)
    tape = compiled.lowered.tape

    g = torch.Generator().manual_seed(0)
    points = torch.rand(1000, 3, generator=g, dtype=dtype) * 2 - 1
    weights = torch.rand(2, 1000, generator=g, dtype=dtype)
    designs = torch.tensor([[1.0], [0.9]], dtype=dtype)
    values = {k: v * designs for k, v in compiled.defaults.items()}
    params = compiled.param_buffer(values)
    out = only(interp.run(tape, points, params))
    grads = interp.run(vjp(tape), points, params, [weights])

    inputs = {k: v.clone().requires_grad_() for k, v in values.items()}
    p = points.clone().requires_grad_()
    eager = only(body_outputs(prog, p, inputs))
    sharp = prog.get_shape().inputs[0](points)
    assert ((eager[0] - sharp[0]).abs() > 1e-3).any()  # the edges are round
    torch.testing.assert_close(out, eager.detach(), rtol=0, atol=1e-14)
    p_grad, *param_grads = torch.autograd.grad(
        (eager * weights).sum(), [p, *inputs.values()]
    )
    for a in range(3):
        torch.testing.assert_close(
            grads[f"grad_point{a}"].sum(0), p_grad[:, a], rtol=0, atol=1e-10
        )
    for name, grad in zip(inputs, param_grads):
        (slot,) = compiled.lowered.param_slots[name]
        row = grads[f"grad_param{slot}"].sum(1, keepdim=True)
        torch.testing.assert_close(row, grad, rtol=1e-10, atol=1e-10)
