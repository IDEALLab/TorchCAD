"""Face constraints declared in the YAML, next to the geometry, measured as residual rows.

    constraints:
      key_on_floor: {type: touch, face_a: floor/top, face_b: key_box/bottom}
      lens_seat:
        type: seat
        walls: [lens_seat/front, lens_seat/left, lens_seat/bottom]
        faces: [lens_250_below_flat/back, lens_250_block/left, lens_250_block/bottom]

`prog.evaluate_constraints()` returns one Residual per declared constraint, in YAML order, with the graph to every
param. What to optimize, and how, is up to the caller (no solver here). The types, their keys and their row layout
are in docs/content/constraint_decisions.md ("YAML API"). Everything in the submodules is private.
"""

from dataclasses import dataclass, field

from torch import Tensor

__all__ = ["Residual"]


@dataclass
class Residual:
    """The rows of one constraint, B = bounds.batch_size, in the params' float type.

    Attributes:
        equalities: (B, k), want == 0.
        inequalities: (B, m), want <= 0. The column order per type is fixed (see the docs).
        points: Detached (B, 3) points where the rows were measured, for plots.
        faces: The resolved face paths the constraint reads, e.g. "a/turned_a/box_a/top". The automatic
            "within bounds" row: the body names it reads (two points per body, in that order).
        times: Detached (B,) path times t in [0, 1] of the points: [t*] for a swept interference (an entry with
            path:), [] for every other row.
    """

    equalities: Tensor
    inequalities: Tensor
    points: list[Tensor]
    faces: list[str] = field(default_factory=list)
    times: list[Tensor] = field(default_factory=list)
