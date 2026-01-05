"""The knobs of the sharp mesher. Lengths are in cells (the largest axis spacing of the DMC grid)."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Config:
    """Mesher settings.

    Attributes:
        split_rounds: Rounds of edge splitting.
        seg_long: A curve segment longer than this many cells is split.
        edge_long: Any other edge longer than this many cells is split.
        flip_rounds: Rounds of Delaunay flips after the splits.
        relax_sweeps: Jacobi sweeps of vertex relaxation.
        relax_halvings: Step halvings of the relax fold guard before a step is dropped.
        relax_band: Rings around the curves that relax moves; None moves every node.
        finish_rounds: Rounds of (collapse, untangle).
        collapse_rounds: Collapse rounds per finish round.
        untangle_rings: Rings around the folded triangles that untangle moves.
        untangle_steps: Adam steps of the untangle energy.
        untangle_lr: Adam learning rate, in cells.
        untangle_delta: The energy's regularizer d = delta * cell^2, halved every steps / 4.
        untangle_slide: A curve node slides at most this fraction of its shorter segment.
    """

    split_rounds: int = 5
    seg_long: float = 4 / 3
    edge_long: float = 2.0
    flip_rounds: int = 4
    relax_sweeps: int = 3
    relax_halvings: int = 3
    relax_band: int | None = 2
    finish_rounds: int = 2
    collapse_rounds: int = 3
    untangle_rings: int = 2
    untangle_steps: int = 80
    untangle_lr: float = 0.02
    untangle_delta: float = 0.05
    untangle_slide: float = 0.4
