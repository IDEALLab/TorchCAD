"""``MassReport``: the result of ``CADProgram.mass_properties()`` (Phase 3).

Thin wrapper around per-part and total ``Moments`` (world frame, already
density-scaled i.e. MASS moments, not volume moments). Every derived value
(mass/cg/inertia) goes through :class:`torchcad.measure.moments.Moments`'
properties -- the single tested choke point -- rather than recomputing
anything here.

Boolean-clipping caveat: a massive part later intersected/differenced by
another shape is NOT re-clipped by that boolean -- ``mass_properties()``
meshes each massive part's OWN declared shape in its OWN local frame and
poses it into world via its ``MassDatum`` affine, independent of whatever
else the part's geometry is combined with downstream. Declaring
``density``/``material``/``mass_properties`` states "this is a rigid part
with this mass distribution," not "measure whatever survives the final
boolean." If a part is meant to be trimmed before its mass is counted,
declare the mass metadata on the ALREADY-TRIMMED node instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from torch import Tensor

from .moments import Moments


@dataclass
class MassReport:
    """Result of :meth:`CADProgram.mass_properties`.

    Attributes:
        parts: Map of part (declaring node) name -> world-frame ``Moments``
            (mass moments, i.e. already density-scaled / override-derived).
        total: Sum of all ``parts`` (world frame) -- the whole-assembly
            ``Moments``.
        warnings: Human-readable notes that don't hard-fail the call, e.g.
            "part '<name>': mesh is not watertight; moments may be
            inaccurate."
    """

    parts: dict[str, Moments]
    total: Moments
    warnings: list[str] = field(default_factory=list)

    @property
    def part_mass(self) -> dict[str, Tensor]:
        """Map of part name -> ``[B]`` mass."""
        return {name: m.volume for name, m in self.parts.items()}

    @property
    def part_cg(self) -> dict[str, Tensor]:
        """Map of part name -> ``[B, 3]`` world center of gravity."""
        return {name: m.cg for name, m in self.parts.items()}

    @property
    def part_inertia_cg(self) -> dict[str, Tensor]:
        """Map of part name -> ``[B, 3, 3]`` world inertia about its own CG."""
        return {name: m.inertia_cg for name, m in self.parts.items()}

    @property
    def total_mass(self) -> Tensor:
        """``[B]`` total assembly mass."""
        return self.total.volume

    @property
    def total_cg(self) -> Tensor:
        """``[B, 3]`` assembly center of gravity, world frame."""
        return self.total.cg

    @property
    def total_inertia_cg(self) -> Tensor:
        """``[B, 3, 3]`` assembly inertia about the assembly CG, world frame."""
        return self.total.inertia_cg
