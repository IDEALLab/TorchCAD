"""Shared test tree: union(translate(sphere), box), as eager TorchCAD and as a hand-built tape.

Parameters come from one [B, P] buffer, so eager and tape see the same values.
The tape helpers stand in for frontend lowering rules.
"""

import torch
from torch import Tensor

from torchcad.compiler.ir import Tape, TapeBuilder
from torchcad.stdlib.operations.translate import translate
from torchcad.stdlib.operations.union import union
from torchcad.stdlib.primitives import box, sphere

# Slots in the [B, P] parameter buffer.
RADIUS, SPHERE_CENTER, OFFSET, BOX_SIZE, BOX_CENTER = 0, 1, 4, 7, 10
N_PARAMS = 13
N_DESIGNS = 4


def tape_sphere(b: TapeBuilder, p: list[int], radius: int, center: int) -> int:
    """norm(p - center) - radius."""
    d = [b.emit("sub", p[a], b.param(center + a)) for a in range(3)]
    return b.emit("sub", b.emit("norm3", *d), b.param(radius))


def tape_translate(b: TapeBuilder, p: list[int], offset: int) -> list[int]:
    """p - offset (the child sees moved points)."""
    return [b.emit("sub", p[a], b.param(offset + a)) for a in range(3)]


def tape_box(b: TapeBuilder, p: list[int], size: int, center: int) -> int:
    """Exact box: m = max(q) inside, norm(clamp(q, min=0)) outside (select on m > 0), q = |p - center| - size / 2.

    Uses clamp and max_first, not min/max: same values, but torch gives them other gradient tie rules.
    """
    half = b.const(0.5)
    q = [
        b.emit(
            "sub",
            b.emit("abs", b.emit("sub", p[a], b.param(center + a))),
            b.emit("mul", b.param(size + a), half),
        )
        for a in range(3)
    ]
    m = b.emit("max_first", b.emit("max_first", q[0], q[1]), q[2])
    exterior = b.emit("norm3", *(b.emit("clamp_min", qa, imm=0.0) for qa in q))
    return b.emit("select", b.emit("gt", m, b.const(0.0)), exterior, m)


def build_tape() -> Tape:
    """Tape for union(translate(sphere), box)."""
    b = TapeBuilder()
    p = [b.point(a) for a in range(3)]
    s = tape_sphere(b, tape_translate(b, p, OFFSET), RADIUS, SPHERE_CENTER)
    bx = tape_box(b, p, BOX_SIZE, BOX_CENTER)
    b.output("field", b.emit("min", s, bx))
    return b.build()


def eager_field(params: Tensor, points: Tensor) -> Tensor:
    """Same tree in eager TorchCAD. Returns [B, N]."""
    s = sphere(
        radius=params[:, RADIUS : RADIUS + 1],
        center=params[:, SPHERE_CENTER : SPHERE_CENTER + 3],
    )
    s = translate(s, params[:, OFFSET : OFFSET + 3])
    bx = box(
        size=params[:, BOX_SIZE : BOX_SIZE + 3],
        center=params[:, BOX_CENTER : BOX_CENTER + 3],
    )
    return union(s, bx)(points)


def make_inputs(device: str, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    """Random designs and points, plus edge points (sphere centers: norm = 0)."""
    g = torch.Generator().manual_seed(0)
    params = torch.rand(N_DESIGNS, N_PARAMS, generator=g, dtype=torch.float64) * 2 - 1
    params[:, RADIUS] = params[:, RADIUS].abs() + 0.2
    params[:, BOX_SIZE : BOX_SIZE + 3] = params[:, BOX_SIZE : BOX_SIZE + 3].abs() + 0.2
    points = torch.rand(100_000, 3, generator=g, dtype=torch.float64) * 4 - 2
    centers = (
        params[:, SPHERE_CENTER : SPHERE_CENTER + 3] + params[:, OFFSET : OFFSET + 3]
    )
    points = torch.cat([points, centers, params[:, BOX_CENTER : BOX_CENTER + 3]])
    return params.to(device, dtype), points.to(device, dtype)


def diff_report(name: str, a: Tensor, b: Tensor) -> str:
    """One line: share of bit-different values and max abs difference."""
    differ = (a != b).float().mean().item()
    return f"{name}: bit-different {differ:.2e}, max abs diff {(a - b).abs().max().item():.2e}"
