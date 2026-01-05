"""Frontend rules for the ops of the closest-point solvers (cst_airfoil_2d first).

lower.py merges RULES into its rule table (no op may have a rule in both). Rules and their bit-exactness notes:
- pow.Tensor_Scalar -> pow_scalar (torch's special cases in prelude tk_pow_scalar), 2 -> square.
- pow.Tensor_Tensor -> pow with the exponent as imm. The exponent must be a compile-time
  constant (in TorchCAD it is an arange): no gradient w.r.t. the exponent.
- argmin -> loop winner (loop_detect) or an unrolled first-index min chain; NaN wins, like torch.
- gather by a loop winner -> the role value recomputed at the winning row (loop_detect.payload).
- alias (what x.detach() traces to; the trace does not record no_grad) -> detach (rule in lower.py).
  This gives eager's envelope gradient for CST: no adjoint reaches the Newton steps.
- sum.default over the point dim: only for autograd.grad(f.sum(), t) inside the forward,
  whose value is never read (ones_like reads only its shape). A use fails tape validation.
- sum over a last dim of 8: torch CUDA keeps 4 accumulators (element i -> i % 4) and adds
  them as (a0 + a2) + (a1 + a3) (measured for fp32 and fp64, N = 64 .. 200k; k = 4 gives
  the same rule as frontend's 2 accumulators). torch CPU (measured):
  fp32 sequential, fp64 the same 4 accumulators added in sequence ((a0 + a1) + a2) + a3. keepdim supported.
- div.Tensor by a Python number: torch CUDA multiplies by the reciprocal (computed in the
  tensor dtype), x * (1 / b), not x / b. Same in autograd (grad / b), so mul's backward matches.
  torch CPU divides. Rule: lower._div.
- factories (arange, ones_like, zeros_like, full_like, scalar_tensor) -> consts.
- bmm -> one dot{k} per output (cuBLAS fma chain), linalg_cross -> 3 cross per vector
  (torchcad/compiler/contract.py: ops, measured order, group reverse rules).
- index.Tensor of a 1-d tensor (bezier seed grid[best_idx]) -> loop payload, else a pick (as gather).
"""

from collections.abc import Callable

import numpy as np
import torch

from torchcad.compiler import contract
from torchcad.compiler.frontend import loop_detect
from torchcad.compiler.frontend import lower as frontend
from torchcad.compiler.ir import TapeBuilder

aten = torch.ops.aten
DEAD = -1  # tape index of a value that must never be read


def _pow_scalar(b, node, x, exponent):
    if exponent == 2:
        return frontend._apply(b, "square", x)
    return frontend._apply(b, "pow_scalar", x, imm=float(exponent))


def _argmin(b, node, x, dim=None, keepdim=False):
    if dim is None:
        raise NotImplementedError(f"argmin over all elements (node {node.name})")
    _, winners = loop_detect.min_dim(b, node, x, dim, keepdim)
    if winners is not None:
        return winners
    parts = frontend._parts(node, x, dim % x.ndim)
    out = np.empty(parts[0].shape, dtype=object)
    for e in np.ndindex(parts[0].shape):
        out[e] = _argmin_chain(b, [part[e] for part in parts])
    return np.expand_dims(out, dim) if keepdim else out


def _argmin_chain(b: TapeBuilder, items: list[int]) -> int:
    """Index of the first minimum (a NaN counts as the minimum), unrolled; same keep rule as min_first."""
    best, index = items[0], b.const(0.0)
    for j, item in enumerate(items[1:], 1):
        keep = b.emit("or", b.emit("isnan", best), b.emit("le", best, item))
        best = b.emit("select", keep, best, item)
        index = b.emit("select", keep, index, b.const(float(j)))
    return index


def _gather(b, node, x, dim, index, sparse_grad=False):
    """Gather by a loop winner: payload of the loop (no select chain); otherwise frontend's rule."""
    d = dim % x.ndim
    out = np.empty(index.shape, dtype=object)
    for pos in np.ndindex(index.shape):
        options = [x[pos[:d] + (j,) + pos[d + 1 :]] for j in range(x.shape[d])]
        value = loop_detect.payload(b, index[pos], options)
        if value is None:
            return frontend._gather(b, node, x, dim, index, sparse_grad)
        out[pos] = value
    return out


def _index(b, node, x, indices):
    """x[idx] for a 1-d x (bezier seeds: ug_flat[best_idx]): loop payload when idx is a loop winner, else a pick."""
    if x.ndim != 1 or len(indices) != 1 or indices[0] is None:
        raise NotImplementedError(
            f"index.Tensor of a {x.ndim}-d tensor with {len(indices)} indices (node {node.name})"
        )
    index, options = indices[0], list(x)
    picker = frontend.Picker(b, node)
    out = np.empty(index.shape, dtype=object)
    for pos in np.ndindex(index.shape):
        value = loop_detect.payload(b, index[pos], options)
        out[pos] = picker.pick(options, index[pos]) if value is None else value
    return out


def _bmm(b, node, x, y):
    """bmm: one dot instruction per output, in cuBLAS's fma order (torchcad/compiler/contract.py); a row's outputs are one group."""
    if frontend.N_TRACE in (
        frontend._traced_shape(node, 0)[2],
        frontend._traced_shape(node, 1)[1],
    ):
        raise NotImplementedError(f"bmm over the point dim (node {node.name})")
    batch = max(x.shape[0], y.shape[0])
    out = np.empty((batch, x.shape[1], y.shape[2]), dtype=object)
    for i in range(batch):
        row_x, col_y = x[min(i, x.shape[0] - 1)], y[min(i, y.shape[0] - 1)]
        for m in range(x.shape[1]):
            for j in range(y.shape[2]):
                out[i, m, j] = contract.emit_dot(
                    b.emit, list(row_x[m]), list(col_y[:, j])
                )
    return out


def _mv(b, node, matrix, vec):
    """mv (workplane rotation R @ u): out_i = dot(vec, R_i); the outputs share vec, so they are one group
    and the backward gives grad_vec = fma chain over i (as bmm). Not measured against cuBLAS gemv; TorchCAD's
    rotations multiply unit vectors (exact products, sums with zeros), so the order does not change bits there."""
    return np.array(
        [contract.emit_dot(b.emit, list(vec), list(row)) for row in matrix],
        dtype=object,
    )


def _mean(b, node, x, dims, keepdim=False, dtype=None):
    """mean.dim = sum (frontend order) * (1 / k), 1 / k rounded in the dtype. Exact for k = 2^n (control-net centers: k = 4)."""
    k = x.shape[dims[0] % x.ndim]
    inverse = float(torch.tensor(1.0, dtype=node.meta["val"].dtype) / k)
    return frontend._apply(b, "mul", _sum(b, node, x, dims, keepdim, dtype), inverse)


def _cross(b, node, x, y, dim=-1):
    """linalg_cross over the last dim: per vector one group of 3 cross instructions (torchcad/compiler/contract.py)."""
    if dim % x.ndim != x.ndim - 1 or x.shape[-1] != 3:
        raise NotImplementedError(
            f"linalg_cross over dim {dim} of shape {x.shape} (node {node.name})"
        )
    x, y = np.broadcast_arrays(x, y)
    out = np.empty(x.shape, dtype=object)
    for pos in np.ndindex(x.shape[:-1]):
        out[pos] = contract.emit_cross(b.emit, list(x[pos]), list(y[pos]))
    return out


def _dead_sum(b, node, x):
    if frontend.N_TRACE not in frontend._traced_shape(node):
        raise NotImplementedError(
            f"sum over all elements without the point dim (node {node.name})"
        )
    return np.array(DEAD, dtype=object)


def _sum(b, node, x, dims, keepdim=False, dtype=None):
    """frontend's sum, plus keepdim and a last dim of 8 (see module docstring)."""
    val = node.args[0].meta["val"]
    last8 = (
        len(dims) == 1
        and dtype is None
        and dims[0] % x.ndim == x.ndim - 1
        and x.shape[-1] == 8
    )
    if last8 and val.device.type == "cpu":
        out = frontend._sum_in_order(
            b,
            frontend._parts(node, x, x.ndim - 1),
            n_acc=1 if val.dtype == torch.float32 else 4,
        )
    elif last8:
        accs = [frontend._apply(b, "add", x[..., j], x[..., j + 4]) for j in range(4)]
        out = frontend._apply(
            b,
            "add",
            frontend._apply(b, "add", accs[0], accs[2]),
            frontend._apply(b, "add", accs[1], accs[3]),
        )
    else:
        out = frontend._sum(b, node, x, dims, dtype=dtype)
    return np.expand_dims(out, dims[0] % x.ndim) if keepdim else out


def _like(value: float | None):
    """ones_like / zeros_like / full_like: consts with the lowered shape of x."""

    def rule(b, node, x, fill_value=None, **kwargs):
        v = value if value is not None else fill_value
        return np.full(np.shape(x), b.const(float(v)), dtype=object)

    return rule


def _arange(b, node, *args, **kwargs):
    # Numbers only: run torch once on the CPU (exact small integers) and bake the values in.
    kwargs = {k: v for k, v in kwargs.items() if k == "dtype"}
    return frontend._const_array(b, torch.arange(*args, **kwargs))


def _logical_and_(b, node, x, y):
    # In place: later users of x see the new values.
    x[...] = frontend._apply(b, "and", x, y)
    return x


def _clamp_tensor(b, node, x, lo=None, hi=None):
    if lo is None or hi is None:
        raise NotImplementedError(f"clamp.Tensor with one bound (node {node.name})")
    return frontend._apply(b, "clamp_tensor", x, lo, hi)


def _const_only(op: str) -> Callable:
    """Elementwise rule for an op without a backward rule: its input must not depend on points or params."""

    def rule(b, node, x):
        memo: dict[int, float | None] = {}
        if any(
            frontend._const_value(b, k, node.meta["val"].dtype, memo) is None
            for k in np.asarray(x).flat
        ):
            raise NotImplementedError(
                f"{op} of a value that depends on points or params: no backward rule (node {node.name})"
            )
        return frontend._apply(b, op, x)

    return rule


RULES: dict[object, Callable] = {
    aten.pow.Tensor_Scalar: _pow_scalar,
    aten.argmin.default: _argmin,
    aten.gather.default: _gather,
    aten.sum.default: _dead_sum,
    aten.sum.dim_IntList: _sum,
    aten.arange.default: _arange,
    aten.ones_like.default: _like(1.0),
    aten.zeros_like.default: _like(0.0),
    aten.full_like.default: _like(None),
    aten.scalar_tensor.default: lambda b, node, value, **kwargs: np.array(
        b.const(float(value)), dtype=object
    ),
    aten.mul.Scalar: frontend._binary("mul"),
    aten.sub.Scalar: frontend._binary("sub"),
    aten.logical_and_.default: _logical_and_,
    aten.clamp.Tensor: _clamp_tensor,
    aten.lgamma.default: _const_only("lgamma"),
    aten.index.Tensor: _index,
    aten.bmm.default: _bmm,
    aten.linalg_cross.default: _cross,
    # bezier_surface curve mode (control net from two curves on workplanes)
    aten.mv.default: _mv,
    aten.mean.dim: _mean,
    aten.sign.default: frontend._unary("sign"),
    aten.eye.default: lambda b, node, n, *args, **kwargs: frontend._const_array(
        b, torch.eye(n, *args)
    ),
}
