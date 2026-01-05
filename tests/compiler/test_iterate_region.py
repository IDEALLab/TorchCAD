"""Marked fixed-count loops (torchcad.utils.iteration.fixed_iterations, torchcad/compiler/frontend/iterate_region.py).

The trace records one step between two marker ops; the frontend makes it one iterate instruction.
Rules: eager runs the plain loop (same bits as before); the marked loop gives the bits of the
unrolled tape (forward and reverse); a step that is no valid loop is unrolled on the tape.
"""

import pytest
import torch
from fixture_files import FIXTURES
from torch import Tensor
from torch.fx.experimental.proxy_tensor import make_fx

from torchcad import CADProgram
from torchcad.compiler import interp
from torchcad.compiler.ad import reverse
from torchcad.compiler.backends.cuda import runtime as runtime_cuda
from torchcad.compiler.frontend import iterate_detect, lower
from torchcad.compiler.frontend.iterate_region import BEGIN_OP
from torchcad.compiler.frontend.lower import lower_fn
from torchcad.compiler.ir import Tape
from torchcad.compiler.program import body_outputs, numeric_params
from torchcad.utils.iteration import fixed_iterations, marked_iterations

needs_cuda = pytest.mark.cuda
N_STEPS = 4


def count(tape: Tape, op: str) -> int:
    """Number of instructions with this op."""
    return sum(ins.op == op for ins in tape.instrs)


def newton_step(a: Tensor, px: Tensor, py: Tensor):
    """One Newton step towards the closest point on y = a x^2 to (px, py), as a fixed_iterations step."""

    def step(x: Tensor) -> tuple[Tensor]:
        r = a * x * x - py
        d = 2.0 * a * x
        g = (x - px) + r * d
        gp = 1.0 + d * d + r * (2.0 * a)
        return ((x - g / gp.clamp(min=1e-3)).clamp(-3.0, 3.0),)

    return step


def parabola(
    points: Tensor, values: dict[str, Tensor], passthrough: bool = False
) -> dict[str, Tensor]:
    """Distance to y = a x^2 after N_STEPS marked Newton steps; passthrough adds a carry the step returns unchanged."""
    a = values["a"]
    px, py = points[:, 0].unsqueeze(0), points[:, 1].unsqueeze(0)
    step = newton_step(a, px, py)
    if passthrough:
        x, _ = fixed_iterations(
            lambda x, y: (step(x)[0], y), (px.clamp(-3.0, 3.0), py * 1.0), N_STEPS
        )
    else:
        (x,) = fixed_iterations(step, (px.clamp(-3.0, 3.0),), N_STEPS)
    dx, dy = x - px, a * x * x - py
    return {"field": torch.sqrt(dx * dx + dy * dy + 1e-30)}


def test_eager_is_the_plain_loop() -> None:
    """Outside the compiler's trace fixed_iterations is the Python loop: same bits, same gradients, no markers."""
    a = torch.tensor([[0.7]], dtype=torch.float64, requires_grad=True)
    p = torch.rand(
        64, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(0)
    )
    px, py = p[:, 0].unsqueeze(0), p[:, 1].unsqueeze(0)
    (x,) = fixed_iterations(newton_step(a, px, py), (px,), N_STEPS)
    y = px
    for _ in range(N_STEPS):
        (y,) = newton_step(a, px, py)(y)
    assert torch.equal(x, y)
    (gx,) = torch.autograd.grad(x.sum(), a)
    (gy,) = torch.autograd.grad(y.sum(), a)
    assert torch.equal(gx, gy)


def test_marked_trace_records_one_step() -> None:
    """Inside marked_iterations the trace has one marker pair and the step's ops once."""
    a = torch.tensor([[0.7]], dtype=torch.float64)
    graph, _ = lower.trace(parabola, {"a": a}, "cpu", torch.float64)
    targets = [str(node.target) for node in graph.graph.nodes]
    assert targets.count(BEGIN_OP) == 1
    assert (
        targets.count("aten.reciprocal.default") + targets.count("aten.div.Tensor") <= 2
    )
    with marked_iterations():
        marked = make_fx(lambda p, a: parabola(p, {"a": a})["field"])(
            torch.zeros(5, 3, dtype=torch.float64), a
        )
    plain = make_fx(lambda p, a: parabola(p, {"a": a})["field"])(
        torch.zeros(5, 3, dtype=torch.float64), a
    )
    assert BEGIN_OP in [str(node.target) for node in marked.graph.nodes]
    assert BEGIN_OP not in [
        str(node.target) for node in plain.graph.nodes
    ]  # the flag is off again outside


@needs_cuda
@pytest.mark.parametrize("passthrough", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_marked_loop_matches_unrolled(passthrough: bool, dtype: torch.dtype) -> None:
    """The iterate from a marked step gives the unrolled tape's bits (field and every gradient).

    With a carry passed through unchanged the step is no valid loop: it is unrolled on the tape (no iterate).
    """

    def fn(points, values):
        return parabola(points, values, passthrough)

    defaults = {"a": torch.tensor([[0.7]], device="cuda", dtype=dtype)}
    rolled = lower_fn(fn, defaults, "cuda", dtype).tape
    with iterate_detect.unrolled():
        unrolled = lower_fn(fn, defaults, "cuda", dtype).tape
    assert count(unrolled, "iterate") == 0
    assert count(rolled, "iterate") == (0 if passthrough else 1)
    points = (
        torch.rand(
            256, 3, generator=torch.Generator().manual_seed(1), dtype=torch.float64
        ).to("cuda", dtype)
        * 3
        - 1
    )
    params = (
        torch.full((4, 1), 0.7, device="cuda", dtype=dtype)
        + torch.arange(4, device="cuda", dtype=dtype)[:, None] * 0.1
    )
    for run in (interp.run, runtime_cuda.run):
        out_r, out_u = (
            run(reverse(rolled, "field"), points, params),
            run(reverse(unrolled, "field"), points, params),
        )
        for name in out_u:
            assert torch.equal(out_r[name], out_u[name]), name


def test_value_read_after_the_loop_is_rejected() -> None:
    """A step value read after the loop (not a carry) cannot become a loop: clear error (the program runs eager)."""
    leaked = []

    def fn(points: Tensor, values: dict[str, Tensor]) -> dict[str, Tensor]:
        x0 = points[:, 0].unsqueeze(0)

        def step(x: Tensor) -> tuple[Tensor]:
            leaked.append(x * 2.0)
            return (x * values["a"] + 1.0,)

        (x,) = fixed_iterations(step, (x0,), N_STEPS)
        return {"field": x + leaked[-1]}

    with pytest.raises(NotImplementedError, match="read after the loop"):
        lower_fn(
            fn, {"a": torch.tensor([[0.5]], dtype=torch.float64)}, "cpu", torch.float64
        )


@needs_cuda
@pytest.mark.parametrize("name", ["bezier_surface", "cst_airfoil_2d"])
def test_fixture_solvers_are_marked(name: str) -> None:
    """The closest-point solvers (bezier_surface, CST) come out as iterates without unrolling or re-roll search;
    their tape gives the unrolled tape's bits (field and gradients, CUDA)."""
    prog = CADProgram.load_from_yaml(FIXTURES / f"{name}.yaml", device="cuda")
    defaults = numeric_params(prog, "cuda", torch.float32)

    def fn(points, values):
        return {"field": body_outputs(prog, points, values)["None"]}

    with iterate_detect.unrolled():
        marked = lower_fn(
            fn, defaults, "cuda", torch.float32
        ).tape  # markers on, rolling off
        unrolled_trace = lower.trace(fn, defaults, "cuda", torch.float32)
    # unrolled() re-emits the marked steps on the tape.
    rolled = lower_fn(fn, defaults, "cuda", torch.float32).tape
    assert count(marked, "iterate") == 0 and count(rolled, "iterate") > 0
    assert sum(
        str(n.target) == BEGIN_OP for n in unrolled_trace[0].graph.nodes
    ) == count(rolled, "iterate")
    points = (
        torch.rand(4096, 3, generator=torch.Generator().manual_seed(2)).cuda() * 2 - 1
    )
    params = (
        torch.cat([v for v in defaults.values()], dim=1)
        if defaults
        else torch.zeros(1, 0, device="cuda")
    )
    out_r = runtime_cuda.run(reverse(rolled, "field"), points, params)
    out_u = runtime_cuda.run(reverse(marked, "field"), points, params)
    for key in out_u:
        assert torch.equal(out_r[key], out_u[key]), key
