from torch import Tensor

from torchcad.core import Shape
from torchcad.datum import reject_solid_bound_datums

# NOTE: inverse exists in stdlib.operations but has no YAML dispatch — omitted until wired up

DATUM_POLICY = "propagate"
"""Geometry doesn't move (only the SDF sign flips): copy datums unchanged.

Declared for invariant completeness even though inverse is unregistered (no YAML
dispatch), so the registry test does not cover it; this future-proofs it.

Correct for Port (a port's location survives the sign flip) but NOT for
"solid-bound" datums like MassDatum -- swapping inside/outside changes the
solid, so a density/material/mass_properties declaration on the pre-inverse
node must not silently ride through. See `reject_solid_bound_datums`.
"""


def inverse(shape: Shape) -> Shape:
    """
    Invert a shape by negating its SDF (swap inside/outside).

    This flips the sign of the signed distance function, turning
    the interior into exterior and vice versa.

    Args:
        shape: Shape to invert

    Returns:
        Inverted Shape where inside becomes outside and vice versa

    Example:
        >>> s = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[0., 0., 0.]]))
        >>> s_inv = inverse(s)
        >>> # Points inside sphere now have positive distance
    """

    def sdf_fn(p: Tensor) -> Tensor:
        return -shape(p)

    # inverse() changes the solid (swaps inside/outside) even though it
    # doesn't move it -- a MassDatum must not silently ride onto the result.
    reject_solid_bound_datums(shape.datums, "inverse")

    # Inverse preserves plane attribute and copies datums unchanged (no motion)
    result = Shape(
        sdf_fn,
        batch_size=shape.batch_size,
        plane=shape.plane,
        device=shape.device,
        datums=dict(shape.datums),
    )
    result.op, result.inputs = "inverse", (shape,)  # not a @loadable_shape
    return result
