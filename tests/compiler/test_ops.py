"""Per-op tests on edge values: ties, +-0, denormals, +-inf, NaN.

For every op: all combinations of EDGE values as inputs.
- Ops with a backward rule: forward and gradient vs torch autograd (interpreter),
  then interpreter vs CUDA kernel.
- Ops without one (sign, compares, detach): interpreter vs CUDA kernel.
"and" and "or" are tested through the backward rules that use them.
"select" has no gradient for its condition: torch gives None there, the tape gives +0.
libm ops (pow, atan2, ...) also get random inputs: edge values alone give exact results.

"Same bits" means: equal values, equal sign of zero, NaN where the other has NaN.
"""

import itertools
from collections.abc import Callable

import pytest
import torch
from torch import Tensor

from torchcad.compiler import interp
from torchcad.compiler.ad import reverse
from torchcad.compiler.backends.cuda import runtime as runtime_cuda
from torchcad.compiler.ir import Tape, TapeBuilder
from torchcad.compiler.ops import OPS

DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)]
DTYPES = [torch.float32, torch.float64]
needs_cuda = pytest.mark.cuda

EDGE = [
    -2.0,
    -1.0,
    -0.0,
    0.0,
    1.0,
    2.0,
    1e-40,
    float("inf"),
    float("-inf"),
    float("nan"),
]
# pow / pow_scalar: torch's special cases (0, 1, 0.5, -0.5, -1, 2, 3, -2) and the CST exponents.
POW_EXPONENTS = [0.0, 1.0, 0.5, -0.5, -1.0, 2.0, 3.0, -2.0, 7.5, 6.5, 5.5, -1.5, 4.0]
IMMS = {"clamp_min": [0.0, 1.0], "clamp_max": [0.0, 1.0], "pow_scalar": POW_EXPONENTS}
# All edge combinations only up to arity 3; logsumexp with more inputs has its own test.
GRAD_OPS = [
    name for name, op in OPS.items() if op.vjp is not None and 0 <= op.arity <= 3
]
FORWARD_ONLY_OPS = ["eq", "lt", "le", "gt", "ge", "isnan", "not", "detach"]
# torch CPU is not self-consistent here: minimum / maximum of -0 and +0 give a different
# sign of zero for contiguous and strided inputs (vectorized vs scalar loop). Not our bug.
CPU_ZERO_SIGN_FREE = {"min", "max", "clamp_tensor"}
# torch CPU atan2, pow and pow_scalar give other bits for strided inputs (scalar loop: libm) than for contiguous
# ones (vectorized loop: SLEEF), and the interpreter reads strided param columns. Short tensors run in the
# scalar tail, so even contiguous ones depend on length and vector width. Not our bug:
# their CPU forward is not compared. On CUDA both layouts call the same libm function.
CPU_LAYOUT_DEPENDENT = {"atan2", "pow", "pow_scalar"}


def with_imms(names: list[str]) -> list[tuple[str, float | None]]:
    """(op, imm) pairs: each clamp op once per bound, other ops once with None."""
    return [(name, imm) for name in names for imm in IMMS.get(name, [None])]


def torch_fn(name: str) -> Callable[..., Tensor]:
    """The torch reference of an op (every op under test has one)."""
    fn = OPS[name].torch_fn
    assert fn is not None, name
    return fn


def edge_inputs(arity: int, device: str, dtype: torch.dtype) -> Tensor:
    """[C, arity]: every combination of EDGE values. One design per combination."""
    return torch.tensor(
        list(itertools.product(EDGE, repeat=arity)), dtype=dtype, device=device
    )


def op_tape(name: str, imm: float | None) -> Tape:
    """Tape y = op(param0, ..., param{arity-1})."""
    b = TapeBuilder()
    args = [b.param(i) for i in range(OPS[name].arity)]
    b.output("y", b.emit(name, *args, imm=imm))
    return b.build()


def run_tape(run, tape: Tape, params: Tensor) -> dict[str, Tensor]:
    """Run with one dummy point; every output becomes [C]."""
    point = torch.zeros(1, 3, dtype=params.dtype, device=params.device)
    return {
        name: v[:, 0].to(params.dtype) for name, v in run(tape, point, params).items()
    }


def same_bits(a: Tensor, b: Tensor, zero_sign: bool = True) -> Tensor:
    """Elementwise: same value and (if zero_sign) sign of zero, or both NaN."""
    both_nan = a.isnan() & b.isnan()
    same_sign = (a.signbit() == b.signbit()) | (not zero_sign)
    return both_nan | ((a == b) & same_sign)


def check(
    label: str, inputs: Tensor, ref: Tensor, out: Tensor, zero_sign: bool = True
) -> None:
    """Assert same bits; on failure list the first bad input rows."""
    ok = same_bits(ref, out, zero_sign)
    bad = (~ok).nonzero().flatten()[:8].tolist()
    rows = [
        f"{inputs[i].tolist()} -> ref {ref[i].item()} got {out[i].item()}" for i in bad
    ]
    assert ok.all(), (
        f"{label}: {int((~ok).sum())} of {len(ok)} differ\n  " + "\n  ".join(rows)
    )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(("name", "imm"), with_imms(GRAD_OPS))
def test_grad_rule_matches_autograd(
    name: str, imm: float | None, device: str, dtype: torch.dtype
) -> None:
    inputs = edge_inputs(OPS[name].arity, device, dtype)
    xs = [inputs[:, i].clone().requires_grad_(True) for i in range(inputs.shape[1])]
    y = torch_fn(name)(*xs, *([imm] if imm is not None else []))
    y.backward(torch.ones_like(y))

    out = run_tape(interp.run, reverse(op_tape(name, imm), "y"), inputs)
    zero_sign = not (device == "cpu" and name in CPU_ZERO_SIGN_FREE)
    if not (device == "cpu" and name in CPU_LAYOUT_DEPENDENT):
        check(f"{name} forward", inputs, y.detach(), out["y"], zero_sign)
    for i, x in enumerate(xs):
        grad = (
            x.grad if x.grad is not None else torch.zeros_like(x)
        )  # no grad path (select condition)
        check(f"{name} grad arg {i}", inputs, grad, out[f"grad_param{i}"])


@needs_cuda
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    ("name", "imm"), with_imms(GRAD_OPS) + with_imms(FORWARD_ONLY_OPS)
)
def test_cuda_matches_interp(name: str, imm: float | None, dtype: torch.dtype) -> None:
    inputs = edge_inputs(OPS[name].arity, "cuda", dtype)
    tape = op_tape(name, imm)
    if OPS[name].vjp is not None:
        tape = reverse(tape, "y")
    ref = run_tape(interp.run, tape, inputs)
    out = run_tape(runtime_cuda.run, tape, inputs)
    for key in ref:
        check(f"{name} {key}", inputs, ref[key], out[key])


def chain_tape(op: str, arity: int) -> Tape:
    """Tape y = op(op(param0, param1), param2) ... (how the frontend lowers max(dim) / min(dim))."""
    b = TapeBuilder()
    y = b.param(0)
    for i in range(1, arity):
        y = b.emit(op, y, b.param(i))
    b.output("y", y)
    return b.build()


def clamp_tape(lo: float, hi: float) -> Tape:
    """Tape y = clamp_max(clamp_min(param0, lo), hi) (how the frontend lowers clamp(x, lo, hi))."""
    b = TapeBuilder()
    b.output("y", b.emit("clamp_max", b.emit("clamp_min", b.param(0), imm=lo), imm=hi))
    return b.build()


def detach_tape() -> Tape:
    """Tape y = param0 * detach(param0) (how the frontend lowers x * x.detach())."""
    b = TapeBuilder()
    x = b.param(0)
    b.output("y", b.emit("mul", x, b.emit("detach", x)))
    return b.build()


# (label, tape, torch reference on the stacked inputs [C, k], k)
LOWERINGS = [
    ("max(dim) k=2", chain_tape("max_first", 2), lambda x: x.max(dim=-1).values, 2),
    ("max(dim) k=3", chain_tape("max_first", 3), lambda x: x.max(dim=-1).values, 3),
    ("min(dim) k=2", chain_tape("min_first", 2), lambda x: x.min(dim=-1).values, 2),
    ("min(dim) k=3", chain_tape("min_first", 3), lambda x: x.min(dim=-1).values, 3),
    ("clamp(x, 0, 1)", clamp_tape(0.0, 1.0), lambda x: torch.clamp(x[:, 0], 0, 1), 1),
    (
        "clamp_min(x, 0)",
        op_tape("clamp_min", 0.0),
        lambda x: torch.clamp_min(x[:, 0], 0),
        1,
    ),
    (
        "clamp_max(x, 1)",
        op_tape("clamp_max", 1.0),
        lambda x: torch.clamp_max(x[:, 0], 1),
        1,
    ),
    ("x * x.detach()", detach_tape(), lambda x: x[:, 0] * x[:, 0].detach(), 1),
]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    ("label", "tape", "ref_fn", "k"), LOWERINGS, ids=[x[0] for x in LOWERINGS]
)
def test_lowering_matches_torch(
    label: str, tape: Tape, ref_fn, k: int, device: str, dtype: torch.dtype
) -> None:
    """Op chains the frontend emits for one torch call: values and grads vs torch autograd."""
    inputs = edge_inputs(k, device, dtype)
    x = inputs.clone().requires_grad_(True)
    y = ref_fn(x)
    y.backward(torch.ones_like(y))
    grad = x.grad
    assert grad is not None
    runs = [interp.run] + ([runtime_cuda.run] if device == "cuda" else [])
    for run in runs:
        out = run_tape(run, reverse(tape, "y"), inputs)
        check(f"{label} forward [{run.__module__}]", inputs, y.detach(), out["y"])
        for i in range(k):
            check(
                f"{label} grad arg {i} [{run.__module__}]",
                inputs,
                grad[:, i],
                out[f"grad_param{i}"],
            )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("k", [4, 8, 16])
def test_logsumexp_many(k: int, device: str, dtype: torch.dtype) -> None:
    """logsumexp{k}: random rows plus rows with ties, +-inf and NaN; values and grads vs torch."""
    g = torch.Generator().manual_seed(k)
    rows = torch.randn(200, k, generator=g, dtype=torch.float64) * 5
    rows[0] = 1.0  # all tied
    rows[1, 0] = float("inf")
    rows[2] = float("-inf")
    rows[3, k // 2] = float("nan")
    inputs = rows.to(device, dtype)
    x = inputs.clone().requires_grad_(True)
    y = torch.logsumexp(
        torch.stack(x.unbind(-1), dim=0), dim=0
    )  # contiguous [k, C], as in eager smooth unions
    y.backward(torch.ones_like(y))
    grad = x.grad
    assert grad is not None
    runs = [interp.run] + ([runtime_cuda.run] if device == "cuda" else [])
    for run in runs:
        out = run_tape(run, reverse(op_tape(f"logsumexp{k}", None), "y"), inputs)
        check(f"logsumexp{k} forward [{run.__module__}]", inputs, y.detach(), out["y"])
        for i in range(k):
            check(
                f"logsumexp{k} grad arg {i} [{run.__module__}]",
                inputs,
                grad[:, i],
                out[f"grad_param{i}"],
            )


def libm_inputs(name: str, device: str, dtype: torch.dtype) -> Tensor:
    """[C, arity] random inputs for a libm op, over the range where it has finite values (and a bit beyond)."""
    g = torch.Generator().manual_seed(0)
    n = 50_000  # one design per row; CUDA grid.y allows at most 65535
    if name == "pow":
        base = torch.randn(n, generator=g, dtype=torch.float64) * 3
        base[: n // 2] = base[: n // 2].abs()  # half positive bases
        exponent = torch.randn(n, generator=g, dtype=torch.float64) * 3
        exponent[n // 2 :: 2] = torch.randint(
            -4, 5, (len(exponent[n // 2 :: 2]),), generator=g
        ).double()  # integer exponents
        x = torch.stack([base, exponent], dim=1)
    elif name == "log":
        x = (torch.rand(n, 1, generator=g, dtype=torch.float64) * 40 - 30).exp()
    else:
        x = torch.randn(n, OPS[name].arity, generator=g, dtype=torch.float64) * 4
    return x.to(device, dtype)


@needs_cuda
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("name", ["pow", "atan2", "reciprocal", "exp", "log"])
def test_libm_random(name: str, dtype: torch.dtype) -> None:
    """Random inputs on CUDA: values and grads of torch autograd vs interpreter vs kernel, bit for bit.

    CUDA only: see CPU_LAYOUT_DEPENDENT.
    """
    inputs = libm_inputs(name, "cuda", dtype)
    xs = [inputs[:, i].clone().requires_grad_(True) for i in range(inputs.shape[1])]
    y = torch_fn(name)(*xs)
    y.backward(torch.ones_like(y))
    tape = reverse(op_tape(name, None), "y")
    for run in [interp.run, runtime_cuda.run]:
        out = run_tape(run, tape, inputs)
        check(f"{name} forward [{run.__module__}]", inputs, y.detach(), out["y"])
        for i, x in enumerate(xs):
            assert x.grad is not None
            check(
                f"{name} grad arg {i} [{run.__module__}]",
                inputs,
                x.grad,
                out[f"grad_param{i}"],
            )
