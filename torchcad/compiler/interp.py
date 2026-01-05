"""Reference interpreter: runs a tape with eager torch ops.

Eager TorchCAD vs this interpreter tests the frontend and passes.
This interpreter vs a kernel tests the backend.
"""

import torch
from torch import Tensor

from torchcad.compiler.ir import Tape
from torchcad.compiler.ops import OPS


def run(
    tape: Tape, points: Tensor, params: Tensor, local: list[Tensor] | None = None
) -> dict[str, Tensor]:
    """Evaluate a tape.

    Args:
        tape: Tape to run.
        points: [N, 3] points shared by all designs, or [B, N, 3] per design.
        params: [B, P] parameter buffer, one row per design.
        local: Values for "local" inputs, by slot ([B, N] each).

    Returns:
        Output name -> [B, N] tensor.
    """
    n_designs, n_points = params.shape[0], points.shape[-2]
    rows = points if points.dim() == 3 else points[None]  # [B, N, 3] or [1, N, 3]
    values: list[Tensor] = []
    winners: dict[int, Tensor] = {}  # loop instruction -> index of its winning item
    multi: dict[
        int, tuple[list[Tensor], list[list[Tensor]] | None]
    ] = {}  # iterate / iterate_grad instruction -> its outputs (and stored carries)
    for k, ins in enumerate(tape.instrs):
        if ins.op == "point":
            v = rows[..., ins.imm]  # [B, N] or [1, N]
        elif ins.op == "param":
            v = params[:, ins.imm].unsqueeze(1)  # [B, 1]
        elif ins.op == "local":
            assert local is not None, "the tape reads local slots: pass local="
            v = local[ins.imm]
        elif ins.op == "const":
            v = torch.tensor(ins.imm, dtype=points.dtype, device=points.device)
        elif ins.op == "loop":
            from torchcad.compiler.macros import loop  # loop imports this module

            v, winners[k] = loop.run(
                ins.imm, [values[a] for a in ins.args], points, params
            )
        elif ins.op == "winner":
            v = winners[ins.args[0]]
        elif ins.op in ("iterate", "iterate_grad", "iter_out"):
            from torchcad.compiler.macros import iterate  # iterate imports this module

            v = iterate.interp_instr(k, ins, values, multi, points, params)
        else:
            args = [values[a] for a in ins.args]
            if ins.imm is not None:
                args.append(ins.imm)
            torch_fn = OPS[ins.op].torch_fn
            assert torch_fn is not None, f"{ins.op} has no torch function"
            v = torch_fn(*args)
        values.append(v)
    return {name: values[k].expand(n_designs, n_points) for name, k in tape.outputs}
