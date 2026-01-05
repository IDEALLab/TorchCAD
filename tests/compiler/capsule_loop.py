"""Shared test cable: a TorchCAD cable_path, and the same field as a hand-made loop over its segments.

The loop body is one capsule (cable_path's sdf_fn for one segment), built with the
same scalar ops in the same order as the frontend lowers the eager code.
The item table holds the segment ends a, b from the eager cable (shape.centerline).
"""

import torch
from torch import Tensor

from torchcad.compiler.ir import Tape, TapeBuilder
from torchcad.compiler.macros.loop import emit_loop, inline, make_loop
from torchcad.stdlib.primitives import cable_path

KNOTS = [[0.0, 0.0, 0.0], [50.0, 20.0, 5.0], [100.0, 0.0, 10.0]]
RADIUS = 3.0
LO, HI = [-10.0, -10.0, -10.0], [110.0, 30.0, 20.0]  # box around the cable
# Body local slots: args (point x, y, z, radius), then the item columns (a x, y, z, b x, y, z).
POINT, RADIUS_SLOT, A, B = 0, 3, 4, 7
N_ARGS, WIDTH = 4, 6


def make_cable(segments: int, device: str, dtype: torch.dtype):
    """Eager TorchCAD cable with this many segments (one design)."""
    knots = torch.tensor([KNOTS], device=device, dtype=dtype)
    radius = torch.tensor([[RADIUS]], device=device, dtype=dtype)
    return cable_path(knots, radius, segments=segments)


def capsule_body() -> Tape:
    """Distance to one capsule: norm(p - (a + h * (b - a))) - r, h = clamp(dot(p - a, b - a) / dot(b - a, b - a))."""
    b = TapeBuilder()
    p = [b.emit("local", imm=POINT + c) for c in range(3)]
    r = b.emit("local", imm=RADIUS_SLOT)
    a = [b.emit("local", imm=A + c) for c in range(3)]
    end = [b.emit("local", imm=B + c) for c in range(3)]

    def dot(x: list[int], y: list[int]) -> int:
        # torch sum over a last dim of 3: (x0 + x2) + x1 (frontend._sum_in_order)
        m = [b.emit("mul", x[c], y[c]) for c in range(3)]
        return b.emit("add", b.emit("add", m[0], m[2]), m[1])

    pa = [b.emit("sub", p[c], a[c]) for c in range(3)]
    ba = [b.emit("sub", end[c], a[c]) for c in range(3)]
    ba_dot = b.emit("clamp_min", dot(ba, ba), imm=1e-12)
    h = b.emit(
        "clamp_max",
        b.emit("clamp_min", b.emit("div", dot(pa, ba), ba_dot), imm=0.0),
        imm=1.0,
    )
    # Eager sums the 3 adjoints of the broadcast h as (g0 + g2) + g1 (sum over a last dim of 3).
    # reverse() adds the uses of a value in reverse emission order, so emit the uses as 1, 2, 0.
    h_ba = {c: b.emit("mul", h, ba[c]) for c in (1, 2, 0)}
    closest = [b.emit("add", a[c], h_ba[c]) for c in range(3)]
    dist = b.emit("norm3", *(b.emit("sub", p[c], closest[c]) for c in range(3)))
    b.output("f", b.emit("sub", dist, r))
    return b.build()


def segment_rows(cable) -> Tensor:
    """[S, 6] item table: segment start a and end b, from the eager cable's centerline."""
    line = cable.centerline[0]  # [S + 1, 3]
    return torch.cat([line[:-1], line[1:]], dim=1)


def loop_tape(cable, with_winner: bool = False) -> Tape:
    """Cable field as one loop instruction. Outputs "f" (and "winner": index of the closest segment)."""
    b = TapeBuilder()
    loop = make_loop(capsule_body(), N_ARGS, segment_rows(cable))
    f = emit_loop(b, loop, [b.point(a) for a in range(3)] + [b.const(RADIUS)])
    b.output("f", f)
    if with_winner:
        b.output("winner", b.emit("winner", f))
    return b.build()


def unrolled_tape(cable) -> Tape:
    """Same field with the body copied once per segment (segment ends as consts) and a min_first chain."""
    b = TapeBuilder()
    args = [b.point(a) for a in range(3)] + [b.const(RADIUS)]
    body = capsule_body()
    f_index = dict(body.outputs)["f"]
    field = None
    for row in segment_rows(cable).tolist():
        f = inline(b.emit, body, args + [b.const(v) for v in row])[f_index]
        field = f if field is None else b.emit("min_first", field, f)
    assert field is not None
    b.output("f", field)
    return b.build()


def cable_points(cable, n: int, device: str, dtype: torch.dtype) -> Tensor:
    """n random points in the box, then the centerline samples (ties of two segments, distance 0) and the knots."""
    g = torch.Generator().manual_seed(0)
    lo, hi = (
        torch.tensor(LO, dtype=torch.float64),
        torch.tensor(HI, dtype=torch.float64),
    )
    points = (lo + (hi - lo) * torch.rand(n, 3, generator=g, dtype=torch.float64)).to(
        device, dtype
    )
    return torch.cat(
        [
            points,
            cable.centerline[0].to(dtype),
            torch.tensor(KNOTS, device=device, dtype=dtype),
        ]
    )
