"""Tape ops, torch marker op and lowering rule for template calls.

- torchcad_tpl::call(points, inputs, name) -> [B, N]: what the glue trace records instead of a leaf
  (its value in the trace is zeros; only the shape is used).
- call(x, y, z, p_0 .. p_{K-1}), imm = Template: the leaf's field at one point (CUDA: NAME(pt, pa)).
- call_vjp(x, y, z, p_0 .. p_{K-1}, g), imm = Template: d/d of the call's args, seeded by g;
  iter_out(call_vjp, imm = s) is the gradient of arg s (CUDA: NAME_vjp(pt, pa, g, r)).
call's reverse rule emits call_vjp and adds each arg's gradient to its adjoint. call_vjp has no reverse rule:
the double backward of a tape with calls runs on the fused tape of its tree (torch_ops.double_tape).
"""

import numpy as np
import torch
from torch import Tensor

from torchcad.compiler.frontend import lower
from torchcad.compiler.ops import OPS, Op, _jvp_missing
from torchcad.compiler.templates import registry
from torchcad.utils.custom_ops import without_dynamo_guard


@torch.library.custom_op("torchcad_tpl::call", mutates_args=())
def call(points: Tensor, inputs: list[Tensor], name: str) -> Tensor:
    """Marker for a leaf call in the glue trace: zeros of the leaf's field shape [B, N]."""
    return points.new_zeros(points.shape[:-1])


@call.register_fake
def _call_fake(points: Tensor, inputs: list[Tensor], name: str) -> Tensor:
    return points.new_empty(points.shape[:-1])


without_dynamo_guard(call)


def _lower_call(
    b, node, points: np.ndarray, inputs: list[np.ndarray], name: str
) -> np.ndarray:
    """Lowering rule: one call instruction per leaf (points: 3 values, inputs: K values in walk order)."""
    xyz = [int(v) for v in np.asarray(points).flat]
    values = [int(v) for x in inputs for v in np.asarray(x).flat]
    template = registry.by_name[name]
    xyz += [b.const(0.0)] * (
        3 - len(xyz)
    )  # 2D leaves: pad (the template reads only the first D)
    if len(xyz) != 3 or len(values) != template.n_params:
        raise NotImplementedError(
            f"template call with {len(xyz)} point values and {len(values)} inputs (node {node.name})"
        )
    k = b.emit("call", *xyz, *values, imm=template)
    shape = tuple(1 if s == lower.N_TRACE else s for s in node.meta["val"].shape)
    return np.full(shape, k, dtype=object)


def _reverse_call(emit, tape, k: int, adjoint: dict[int, int]) -> None:
    """ad.reverse step for a call: call_vjp, then each arg's gradient added to its adjoint (args in order)."""
    if k not in adjoint:
        return
    ins = tape.instrs[k]
    grad = emit("call_vjp", *ins.args, adjoint[k], imm=ins.imm)
    for s, a in enumerate(ins.args):
        g = emit("iter_out", grad, imm=s)
        adjoint[a] = emit("add", adjoint[a], g) if a in adjoint else g


def _reverse_call_vjp(emit, tape, k: int, adjoint: dict[int, int]) -> None:
    if any(
        other.op == "iter_out" and other.args[0] == k and j in adjoint
        for j, other in enumerate(tape.instrs)
    ):
        raise NotImplementedError(
            "double backward through a template call (torch_ops.double_tape uses the fused tape)"
        )


def _parts(ins) -> tuple[registry.Template, int | None]:
    """(template, base of its design-level region in the param buffer or None) of a call or call_vjp."""
    return ins.imm if isinstance(ins.imm, tuple) else (ins.imm, None)


def _arrays(ins, scalars: list[str], indent: str, with_inputs: bool) -> list[str]:
    """C arrays pt (3 point values) and, without a region, pa (K inputs) of a call or call_vjp."""
    k = _parts(ins)[0].n_params
    lines = [f"{indent}  const scalar_t pt[3] = {{{', '.join(scalars[:3])}}};"]
    if with_inputs:
        lines.append(
            f"{indent}  const scalar_t pa[{max(k, 1)}] = {{{', '.join(scalars[3 : 3 + k]) or '0'}}};"
        )
    return lines


def _inputs(name: str, base: int | None) -> tuple[str, str]:
    """(function, its params argument): the whole function with the K inputs, or its main part with the region."""
    return (
        (name, "pa")
        if base is None
        else (name + "_main", f"params + b * n_params + {base}")
    )


def _call_lines(tape, k: int, indent: str) -> list[str]:
    ins = tape.instrs[k]
    template, base = _parts(ins)
    function, inputs = _inputs(template.name, base)
    lines = [
        f"{indent}scalar_t v{k};",
        indent + "{",
        *_arrays(ins, [f"v{a}" for a in ins.args], indent, base is None),
    ]
    return lines + [f"{indent}  v{k} = {function}(pt, {inputs});", indent + "}"]


def _call_vjp_lines(tape, k: int, indent: str) -> list[str]:
    ins = tape.instrs[k]
    template, base = _parts(ins)
    function, inputs = _inputs(template.name + "_vjp", base)
    args = [f"v{a}" for a in ins.args]
    n, n_out = 3 + template.n_params, len(args) - 1
    lines = [
        f"{indent}scalar_t v{k} = 0;",
        f"{indent}scalar_t " + ", ".join(f"v{k}_o{s} = 0" for s in range(n_out)) + ";",
        indent + "{",
        *_arrays(ins, args, indent, base is None),
    ]
    call = [
        f"{indent}  scalar_t r[{n}];",
        f"{indent}  {function}(pt, {inputs}, {args[-1]}, r);",
    ]
    call += [f"{indent}  v{k}_o{s} = r[{s}];" for s in range(n)]
    # a zero seed (e.g. the losing side of a min or max) gives zero gradients: skip the template's VJP
    return (
        lines
        + [f"{indent}  if ({args[-1]} != 0) {{"]
        + ["  " + line for line in call]
        + [f"{indent}  }}", indent + "}"]
    )


def _region(vjp: bool):
    """Op.region: the call's design-level part, read from args 3 .. 3 + K (its inputs)."""

    def region(ins) -> tuple[tuple[int, ...], int] | None:
        template, base = _parts(ins)
        size = template.n_ext_vjp if vjp else template.n_ext
        return (
            (tuple(range(3, 3 + template.n_params)), size)
            if size and base is None
            else None
        )

    return region


def _region_lines(region, ext_of_slot, ext_pointer: str, indent: str) -> list[str]:
    """Op.region_lines: NAME_pre(inputs, region) in the glue's prologue kernel, once per design."""
    template = region.imm
    function = template.name + ("_vjp_pre" if region.op == "call_vjp" else "_pre")
    values = ", ".join(ext_of_slot(s) for s in region.args) or "0"
    return [
        indent + "{",
        f"{indent}  const scalar_t pa[{max(len(region.args), 1)}] = {{{values}}};",
        f"{indent}  {function}(pa, {ext_pointer}, threadIdx.x, blockDim.x);  // all threads of the design's block",
        indent + "}",
    ]


def _cost(vjp: bool):
    """Op.cost: the template's cost per point, of the main part once its region is in place."""
    return lambda ins: _parts(ins)[0].cost[2 * vjp + (_parts(ins)[1] is not None)]


_NO_TANGENT = _jvp_missing("no tangent rule through a template call")
OPS["call"] = Op(
    "call",
    -1,
    None,
    None,
    jvp=_NO_TANGENT,
    reverse_rule=_reverse_call,
    c_lines=_call_lines,
    cost=_cost(False),
    region=_region(False),
    region_lines=_region_lines,
)
OPS["call_vjp"] = Op(
    "call_vjp",
    -1,
    None,
    None,
    jvp=_NO_TANGENT,
    reverse_rule=_reverse_call_vjp,
    c_lines=_call_vjp_lines,
    cost=_cost(True),
    region=_region(True),
    region_lines=_region_lines,
)
lower.RULES[torch.ops.torchcad_tpl.call.default] = _lower_call
