"""The field calls of the mesher: face values and gradients, the face sign, the curve solve.

`Field` is what the improve stages need; `SharpField` serves it from an extraction (torchcad.sharp.extract).
"""

from typing import Protocol

import torch
from torch import Tensor

from torchcad.program import CADProgram
from torchcad.sharp.extract import Extraction, solve_slots
from torchcad.sharp.faces import face_rows


class Field(Protocol):
    """Face and curve evaluations of an extraction (every slot; faces are global faces, see faces.Slots).

    Attributes:
        cell: Cell size of the extraction grid.
    """

    cell: float

    def face_value(self, points: Tensor, face: Tensor) -> tuple[Tensor, Tensor]:
        """f_face and its gradient at points, as the face's own tap (no outward sign).

        Args:
            points: (N, 3).
            face: Face index per point (N,), >= 0.

        Returns:
            Values (N,) and gradients (N, 3). One field call.
        """
        ...

    def face_grad(self, points: Tensor, face: Tensor, slot: Tensor) -> Tensor:
        """The face's gradient at points, signed out of the body.

        Args:
            points: (N, 3).
            face: Face index per point (N,), -1 reads the first face of the point's slot.
            slot: Slot per point (N,).

        Returns:
            (N, 3) gradients. One field call.
        """
        ...

    def curve_solve(self, which: Tensor, start: Tensor) -> Tensor:
        """Points on the edge or corner of the faces `which`, solved from start.

        Args:
            which: Faces per point (N, 3), -1 padded.
            start: (N, 3).

        Returns:
            (N, 3) solved points.
        """
        ...


class SharpField:
    """`Field` of one extraction: the slots' taps and the extraction's edge solve.

    The outward sign of each face is the table's (static, from the signs on the face's path).

    Args:
        prog: The program the extraction was made from.
        result: The extraction.
    """

    def __init__(self, prog: CADProgram, result: Extraction) -> None:
        self.prog, self.slots, self.cell = prog, result.slots, float(result.cell)

    def face_value(self, points: Tensor, face: Tensor) -> tuple[Tensor, Tensor]:
        """See `Field.face_value`."""
        return face_rows(self.prog, self.slots, points, face)

    def face_grad(self, points: Tensor, face: Tensor, slot: Tensor) -> Tensor:
        """See `Field.face_grad`."""
        f = torch.where(face >= 0, face, self.slots.start[slot])
        _, grad = self.face_value(points, f)
        return grad * self.slots.sign[f][:, None]

    def curve_solve(self, which: Tensor, start: Tensor) -> Tensor:
        """See `Field.curve_solve`."""
        return solve_slots(self.prog, self.slots, which, start)
