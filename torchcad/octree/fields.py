"""Slot fields: the SDF of each slot (a (body, design) pair) at arbitrary points.

The mesher evaluates each point for its own slot. Two implementations:
- EagerSlotField: eager TorchCAD shapes and SDF callables (any device; on CUDA called by the pipeline between
  its kernels).
- compiler.indexed.IndexedField: the compiled program, one kernel for all slots (CUDA).
"""

from collections.abc import Callable, Sequence
from typing import Protocol

import torch
from torch import Tensor

from torchcad.compiler.indexed import design_major_slots
from torchcad.utils.memory import run_chunked


def points_by_design(
    points: Tensor, design: Tensor, n_designs: int
) -> tuple[Tensor, Tensor]:
    """Points as a zero-padded table with one row per design, for a shape that takes [B, N, 3].

    Args:
        points: [N, 3], N > 0.
        design: [N] design of each point.
        n_designs: B.

    Returns:
        The table [B, longest row, 3], and per point its column in it [N]: shape(table)[design, column] is each
        point's value.
    """
    order = torch.argsort(design, stable=True)
    counts = torch.bincount(design, minlength=n_designs)
    column = torch.empty_like(design)
    column[order] = (
        torch.arange(len(design), device=design.device)
        - (torch.cumsum(counts, 0) - counts)[design[order]]
    )
    table = points.new_zeros(n_designs, int(counts.max()), 3)
    return table.index_put((design, column), points), column


class SlotField(Protocol):
    """What the mesher needs from a field.

    Attributes:
        slot_body: [S] int64 body of each slot.
        slot_design: [S] int64 design of each slot (non-decreasing: slots are design-major).
    """

    slot_body: Tensor
    slot_design: Tensor

    def value(self, points: Tensor, slot: Tensor) -> Tensor:
        """[N] field of slot[i] at points[i] (no grad)."""
        ...

    def value_grad(self, points: Tensor, slot: Tensor) -> tuple[Tensor, Tensor]:
        """([N] value, [N, 3] gradient w.r.t. the point), no grad."""
        ...


class BoundedSlotField(SlotField, Protocol):
    """A slot field with an enclosure (IndexedField): what slots with L <= 0 need."""

    def bound(
        self, points: Tensor, slot: Tensor, radius: Tensor
    ) -> tuple[Tensor, Tensor]:
        """([N] v, [N] L) with |field(p) - v| <= L * radius for p within radius of points[i]."""
        ...


class EagerSlotField:
    """Slot field from eager shapes: shapes[body](points) -> [B_body, N].

    A body with one design, or a plain callable ([N, 3] -> [B, N]), is evaluated at all of its points and each
    point keeps the row of its own design (a plain callable with B designs: B times the work). A Shape takes
    [B, N, 3] (one point set per design): its points are grouped by design, padded to the largest group, and
    evaluated once (no B times work). Calls run in chunks that fit the free memory (torchcad.utils.memory).
    """

    def __init__(
        self,
        shapes: Sequence[Callable[[Tensor], Tensor]],
        designs_per_body: Sequence[int],
        device: torch.device,
    ) -> None:
        """
        Args:
            shapes: One callable per body: [N, 3] -> [B_body, N].
            designs_per_body: B_body of each body.
            device: Device of the slot tables.
        """
        from torchcad.core import Shape

        self.shapes = list(shapes)
        self.designs = list(designs_per_body)
        self.per_design = [
            isinstance(shape, Shape) and b > 1
            for shape, b in zip(self.shapes, self.designs)
        ]
        self.slot_body, self.slot_design = design_major_slots(designs_per_body, device)

    @property
    def device(self) -> torch.device:
        return self.slot_body.device

    def _body(self, k: int, points: Tensor, design: Tensor) -> Tensor:
        """[N] field of body k at points [N, 3], each for its own design."""
        shape = self.shapes[k]
        if not self.per_design[k]:
            rows = shape(points)
            return rows[design, torch.arange(points.shape[0], device=points.device)]
        table, column = points_by_design(points, design, self.designs[k])
        return shape(table)[design, column]

    def _gather(self, points: Tensor, slot: Tensor) -> Tensor:
        """[N] value with autograd to points and to the shapes' params."""
        out = points.new_zeros(points.shape[0])
        body, design = self.slot_body[slot], self.slot_design[slot]
        for k in range(len(self.shapes)):
            idx = torch.nonzero(body == k).squeeze(1)
            if idx.numel() == 0:
                continue
            # float64 params give a float64 field: the mesher works in the points' dtype
            values = self._body(k, points[idx], design[idx]).to(out.dtype)
            out = out.index_put((idx,), values)
        return out

    def value(self, points: Tensor, slot: Tensor) -> Tensor:
        """[N] field of slot[i] at points[i]."""
        with torch.no_grad():
            if points.shape[0] == 0:
                return points.new_zeros(0)
            parts = run_chunked(
                lambda i, j: self._gather(points[i:j], slot[i:j]),
                points.shape[0],
                points.device,
            )
            return torch.cat(parts)

    def value_grad(self, points: Tensor, slot: Tensor) -> tuple[Tensor, Tensor]:
        """([N] value, [N, 3] d value / d point), both detached."""
        if points.shape[0] == 0:
            return points.new_zeros(0), points.new_zeros(0, 3)

        def chunk(i: int, j: int) -> tuple[Tensor, Tensor]:
            with torch.enable_grad():
                x = points[i:j].detach().clone().requires_grad_(True)
                f = self._gather(x, slot[i:j])
                (g,) = torch.autograd.grad(f.sum(), x)
            return f.detach(), g

        parts = run_chunked(chunk, points.shape[0], points.device)
        return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])

    def value_with_param_grad(self, points: Tensor, slot: Tensor) -> Tensor:
        """[N] field with autograd to the params the shapes close over (points detached)."""
        with torch.enable_grad():
            return self._gather(points.detach(), slot)
