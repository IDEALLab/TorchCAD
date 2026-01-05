"""add_port operation: attach a named Port datum to a shape.

The SDF is unchanged; the result carries the same datums as the input plus a new
``Port`` under the given name. Chain ``add_port`` to attach several ports. Ports
are pure annotations that ride alongside the field and are pushed up the
transform tree by later ops (translate/rotate/mirror/scale) and merged
(namespaced) by CSG ops.

YAML::

    motor: { type: add_port, shape: motor_body, name: power_out,
             origin: [2, 0, 1], direction: [1, 0, 0] }
"""

from torch import Tensor

from torchcad.core import Shape
from torchcad.datum import Port
from torchcad.loader import loadable_shape
from torchcad.utils import get_batch_size, validate_tensor

DATUM_POLICY = "propagate"
"""Geometry is unchanged; the result simply gains one extra Port datum."""


@loadable_shape()
def add_port(
    shape: Shape,
    name: str,
    origin: Tensor,
    direction: Tensor,
    up: Tensor | None = None,
) -> Shape:
    """Attach one named ``Port`` to a shape (chain calls to add several).

    Args:
        shape: Shape to annotate. The result calls it unchanged (same field values).
        name: Port name -- the key in the result's ``datums``. Must not collide
            with an existing datum on ``shape``.
        origin: ``[B, 3]`` tensor - port position, in the same frame as ``shape``.
        direction: ``[B, 3]`` tensor - port direction (normalized internally;
            need not be unit).
        up: Optional ``[B, 3]`` tensor - secondary frame axis.

    Returns:
        A Shape with the same field, calling ``shape``, and
        ``datums = {**shape.datums, name: Port(origin, direction, up)}``.

    Raises:
        TypeError: If ``name`` is not a string, or origin/direction/up are not
            tensors.
        ValueError: If ``name`` already names a datum on ``shape``, origin/
            direction/up are not ``[B, 3]``, or batch sizes disagree with ``shape``.
    """
    if not isinstance(name, str):
        raise TypeError(
            f"add_port 'name' must be a string port name, got {type(name).__name__}."
        )

    origin_t = validate_tensor(origin, vec_size=3, name="origin")
    direction_t = validate_tensor(direction, vec_size=3, name="direction")
    up_t = validate_tensor(up, vec_size=3, name="up") if up is not None else None

    items: list = [shape, origin_t, direction_t]
    names = ["shape", "origin", "direction"]
    if up_t is not None:
        items.append(up_t)
        names.append("up")
    get_batch_size(*items, names=names)  # strict batch match (raises on mismatch)

    if name in shape.datums:
        raise ValueError(
            f"add_port: shape already has a datum named '{name}'. "
            f"Existing datums: {sorted(shape.datums)}. Choose a different port name."
        )

    port = Port(origin_t, direction_t, up_t)
    new_datums = {**shape.datums, name: port}

    def sdf_fn(p: Tensor) -> Tensor:
        # a call, not shape.sdf_fn: a named child stays a node of its own for taps
        return shape(p)

    return Shape(
        sdf_fn,
        batch_size=shape.batch_size,
        plane=shape.plane,
        is_neural=shape.is_neural,
        workplane=shape.workplane,
        device=shape.device,
        datums=new_datums,
    )
