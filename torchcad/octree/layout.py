"""Grid geometry, cell keys and table helpers shared by every stage and backend.

Terms:
- slot: one surface to mesh, a (body, design) pair. The field maps slots to bodies and designs
  (fields.SlotField). Slots are ordered design-major, so the points of one design are contiguous
  (the param gradient sums per design).
- cell (s, x, y, z): the cube [lo + (x, y, z) * h, lo + (x+1, y+1, z+1) * h] at resolution r,
  with h = (hi - lo) / r per axis (cells may be anisotropic).
- key: int64 = s << 36 | x << 24 | y << 12 | z. Sorting by key sorts by slot, then x, y, z.
  The same encoding names corners (coordinates 0..r) and cells (0..r-1).
"""

from dataclasses import dataclass

import torch
from torch import Tensor

from torchcad.sparsedmc.tables import get_tables

COORD_BITS = 12
COORD_MASK = (1 << COORD_BITS) - 1
SLOT_SHIFT = 3 * COORD_BITS
MAX_RESOLUTION = COORD_MASK  # corners need coordinates up to the resolution itself
MAX_SLOTS = 1 << (63 - SLOT_SHIFT)
KEY_NONE = 2**63 - 1  # no cell / empty slot (sorts after every key)

# Bourke corner c of a cell sits at offset CORNER_OFFSETS[c] (sparsedmc.tables convention).
CORNER_OFFSETS = [
    [0, 0, 0],
    [1, 0, 0],
    [1, 1, 0],
    [0, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [1, 1, 1],
    [0, 1, 1],
]
EDGE_CORNERS = [
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 0],
    [4, 5],
    [5, 6],
    [6, 7],
    [7, 4],
    [0, 4],
    [1, 5],
    [2, 6],
    [3, 7],
]
EDGE_AXIS = [0, 1, 0, 1, 0, 1, 0, 1, 2, 2, 2, 2]
# Corner of each local edge with the smaller coordinates: the edge runs from it along EDGE_AXIS.
EDGE_LOWER_CORNER = [
    min(pair, key=lambda c: sum(CORNER_OFFSETS[c])) for pair in EDGE_CORNERS
]


@dataclass(frozen=True)
class Grid:
    """The box, the target resolution and the number of slots.

    Attributes:
        lo: Box min corner (x, y, z).
        hi: Box max corner.
        resolution: Cells per axis at the finest level (power of 2).
        n_slots: Number of slots (surfaces to mesh).
    """

    lo: tuple[float, float, float]
    hi: tuple[float, float, float]
    resolution: int
    n_slots: int

    def __post_init__(self) -> None:
        r = self.resolution
        if r < 2 or r & (r - 1) or r > MAX_RESOLUTION:
            raise ValueError(
                f"resolution must be a power of 2 in [2, {MAX_RESOLUTION}], got {r}"
            )
        if self.n_slots > MAX_SLOTS:
            raise ValueError(f"too many slots: {self.n_slots} > {MAX_SLOTS}")

    def cell_size(self, resolution: int, device: torch.device) -> Tensor:
        """[3] float32 cell size at this resolution."""
        lo = torch.tensor(self.lo, dtype=torch.float64)
        hi = torch.tensor(self.hi, dtype=torch.float64)
        return ((hi - lo) / resolution).to(device=device, dtype=torch.float32)

    def origin(self, device: torch.device) -> Tensor:
        """[3] float32 box min corner."""
        return torch.tensor(self.lo, dtype=torch.float32, device=device)


def per_slot(value: float | tuple[float, ...], n_slots: int) -> tuple[float, ...]:
    """A number given once or per slot, as a tuple with one value per slot."""
    values = (
        (float(value),) * n_slots
        if isinstance(value, (int, float))
        else tuple(float(v) for v in value)
    )
    if len(values) != n_slots:
        raise ValueError(f"expected one value per slot ({n_slots}), got {len(values)}")
    return values


def encode(slot: Tensor, xyz: Tensor) -> Tensor:
    """Keys of cells or corners.

    Args:
        slot: [N] int slot index.
        xyz: [N, 3] int coordinates.

    Returns:
        [N] int64 keys.
    """
    xyz = xyz.long()
    return (
        (slot.long() << SLOT_SHIFT)
        | (xyz[:, 0] << (2 * COORD_BITS))
        | (xyz[:, 1] << COORD_BITS)
        | xyz[:, 2]
    )


def decode(keys: Tensor) -> tuple[Tensor, Tensor]:
    """Inverse of encode: ([N] int64 slot, [N, 3] int64 coordinates)."""
    xyz = torch.stack(
        [
            (keys >> (2 * COORD_BITS)) & COORD_MASK,
            (keys >> COORD_BITS) & COORD_MASK,
            keys & COORD_MASK,
        ],
        1,
    )
    return keys >> SLOT_SHIFT, xyz


def positions(grid: Grid, xyz: Tensor, resolution: int) -> Tensor:
    """[N, 3] float32 world positions of integer grid coordinates at this resolution."""
    return grid.origin(xyz.device) + xyz.float() * grid.cell_size(
        resolution, xyz.device
    )


def tables(device: torch.device) -> dict[str, Tensor]:
    """The DMC tables of sparsedmc plus the edge helpers above, as int64 tensors on the device."""
    (
        _,
        _,
        _,
        _,
        quad_offsets,
        dual_points,
        problematic,
        _,
        quad_edges,
        edge_to_slot,
    ) = get_tables(device)

    def t(values: list) -> Tensor:
        return torch.tensor(values, dtype=torch.long, device=device)

    return {
        "corner_offsets": t(CORNER_OFFSETS),
        "edge_corners": t(EDGE_CORNERS),
        "edge_axis": t(EDGE_AXIS),
        "edge_lower": t(EDGE_LOWER_CORNER),
        "quad_offsets": quad_offsets.long(),  # [3, 4, 3]: cells around an edge along each axis
        "quad_edges": quad_edges.long(),  # [3, 4]: local edge of that edge in each of those cells
        "dual_points": dual_points.long(),  # [256, 4]: edge mask per vertex slot
        "problematic": problematic.long(),  # [256]: ambiguous face direction or 255
        "edge_to_slot": edge_to_slot.long(),  # [256, 12]
    }
