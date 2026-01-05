"""Datum frames -- named annotations that ride alongside an SDF Shape.

A ``Datum`` is a pure decoration: it never affects the SDF, meshing, autograd,
or batching. It is defined in a Shape's *local* coordinates and pushed UP the
transform tree by each op's local forward map -- the algebraic inverse of the
inverse map the op applies to query points. No node ever computes a composite
transform; each op applies only its own map via :meth:`Datum.push_forward`.

``Port`` is the first (and currently only) concrete datum: a named frame with an
origin and a unit direction, plus an optional ``up`` axis. New datum kinds
(edges, surface patches) can be added later as ``Datum`` subclasses with zero
changes to the transform ops -- they ride the identical dual-walk.

Boundary: this is **not** a B-rep. The SDF is the sole definition of the solid;
datums carry no adjacency topology and booleans merge namespaces -- they never
reconcile datums by intersection.
"""

from collections.abc import Callable
from typing import TYPE_CHECKING

from torch import Tensor

from torchcad.utils import validate_tensor

if TYPE_CHECKING:
    from torchcad.core import Shape

PointMap = Callable[[Tensor], Tensor]
"""Maps a ``[B, 3]`` origin/point from a child frame to its parent frame."""

VecMap = Callable[[Tensor], Tensor]
"""Applies an op's linear part to a ``[B, 3]`` direction."""


def _normalize(vec: Tensor) -> Tensor:
    """Return ``vec`` scaled to unit length along its last axis.

    Args:
        vec: ``[B, 3]`` tensor.

    Returns:
        ``[B, 3]`` unit-length tensor (norm clamped away from zero).
    """
    norm = vec.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return vec / norm


def _reject_near_zero(vec: Tensor, name: str, eps: float = 1e-8) -> None:
    """Raise if any ``[B, 3]`` row has L2 norm below ``eps``.

    A near-zero vector has no well-defined orientation: normalizing it yields a
    degenerate, non-unit result that would corrupt downstream frame math.

    Args:
        vec: ``[B, 3]`` tensor to check (one direction per batch element).
        name: Field name for the error message (e.g. ``"direction"``).
        eps: Minimum acceptable L2 norm.

    Raises:
        ValueError: If any batch element's norm is below ``eps``.
    """
    norms = vec.norm(dim=-1)
    bad = (norms < eps).nonzero(as_tuple=True)[0]
    if bad.numel() > 0:
        idx = bad.tolist()
        raise ValueError(
            f"Port {name} must be a non-zero vector (got near-zero norm for "
            f"batch element(s) {idx}); a port needs a well-defined orientation."
        )


class Datum:
    """Base class for a named frame that rides alongside a Shape.

    Subclasses store their data in local coordinates and implement
    :meth:`push_forward` to return a transformed copy. The base class carries no
    geometry; it only fixes the dual-walk interface that every datum kind shares.
    """

    def push_forward(self, point_map: PointMap, vec_map: VecMap) -> "Datum":
        """Return a copy of this datum pushed through one op's forward map.

        Args:
            point_map: Maps a ``[B, 3]`` origin/point to the parent frame.
            vec_map: Applies the op's linear part to a ``[B, 3]`` direction.

        Returns:
            A new transformed ``Datum`` of the same concrete type.

        Raises:
            NotImplementedError: Always, on the base class.
        """
        raise NotImplementedError(
            f"Datum subclass {type(self).__name__} must implement push_forward()."
        )


class Port(Datum):
    """A named frame: an origin plus a unit direction (optional ``up`` axis).

    All fields are strict ``[B, 3]`` tensors. ``direction`` (and ``up`` when
    present) are stored as unit vectors; :meth:`push_forward` renormalizes them
    after applying ``vec_map``, so a non-uniform scale never leaves a
    denormalized direction.

    Attributes:
        origin: ``[B, 3]`` port position.
        direction: ``[B, 3]`` unit direction.
        up: Optional ``[B, 3]`` unit secondary axis.
    """

    def __init__(
        self,
        origin: Tensor,
        direction: Tensor,
        up: Tensor | None = None,
    ) -> None:
        """Initialize a Port frame.

        Args:
            origin: ``[B, 3]`` tensor - port position in local coordinates.
            direction: ``[B, 3]`` tensor - port direction (normalized internally;
                need not be pre-unit).
            up: Optional ``[B, 3]`` tensor - secondary frame axis (normalized).

        Raises:
            TypeError: If origin/direction/up are not tensors.
            ValueError: If origin/direction/up are not ``[B, 3]`` shaped, if
                their batch sizes ``B`` disagree, or if any direction/up vector
                has a near-zero norm (no well-defined orientation).
        """
        self.origin = validate_tensor(origin, vec_size=3, name="origin")
        direction = validate_tensor(direction, vec_size=3, name="direction")
        if up is not None:
            up = validate_tensor(up, vec_size=3, name="up")

        batch = self.origin.shape[0]
        if direction.shape[0] != batch:
            raise ValueError(
                f"Port origin and direction must share batch size B; got "
                f"origin B={batch}, direction B={direction.shape[0]}."
            )
        if up is not None and up.shape[0] != batch:
            raise ValueError(
                f"Port origin and up must share batch size B; got "
                f"origin B={batch}, up B={up.shape[0]}."
            )

        _reject_near_zero(direction, "direction")
        self.direction = _normalize(direction)
        if up is not None:
            _reject_near_zero(up, "up")
            up = _normalize(up)
        self.up: Tensor | None = up

    def push_forward(self, point_map: PointMap, vec_map: VecMap) -> "Port":
        """Return a copy with origin/direction(/up) pushed to the parent frame.

        Args:
            point_map: Applied to ``origin``.
            vec_map: Applied (linear part) to ``direction`` and ``up``; the
                results are renormalized.

        Returns:
            A new ``Port`` in the parent frame.
        """
        new_origin = point_map(self.origin)
        new_direction = vec_map(self.direction)
        new_up = vec_map(self.up) if self.up is not None else None
        return Port(new_origin, new_direction, new_up)

    def __repr__(self) -> str:
        up = "" if self.up is None else f", up={self.up.tolist()}"
        return (
            f"<Port origin={self.origin.tolist()} "
            f"direction={self.direction.tolist()}{up}>"
        )


def transform_datums(
    datums: dict[str, Datum],
    point_map: PointMap,
    vec_map: VecMap,
) -> dict[str, Datum]:
    """Push every datum in a dict through one op's forward map.

    Args:
        datums: Mapping of name -> ``Datum`` in the child frame.
        point_map: Applied to each datum's origin/points.
        vec_map: Applied (linear part) to each datum's directions.

    Returns:
        A new dict (same keys) of transformed datums.
    """
    return {
        name: datum.push_forward(point_map, vec_map) for name, datum in datums.items()
    }


def merge_datums(shapes: "list[Shape]") -> dict[str, Datum]:
    """Merge child datums into one namespace, keyed by each child's name.

    Each child's datums are namespaced by ``child.name`` -- e.g.
    ``union(motor, esc)`` yields ``motor.power_out`` / ``esc.power_in``. Children
    that carry no datums are skipped. ALL children are merged, including a
    difference's subtracted shapes.

    Args:
        shapes: The shapes being combined by a CSG op.

    Returns:
        Flat dict of ``"<child.name>.<datum>" -> Datum``.

    Raises:
        ValueError: If a child carries datums but has ``name is None`` (it cannot
            be namespaced), or if two children produce the same namespaced key.
    """
    merged: dict[str, Datum] = {}
    for shape in shapes:
        child_datums = getattr(shape, "datums", None) or {}
        if not child_datums:
            continue
        name = getattr(shape, "name", None)
        if name is None:
            raise ValueError(
                f"Cannot merge datums from an unnamed shape carrying "
                f"{sorted(child_datums)}: its name is None, so its ports cannot be "
                "namespaced. Build it as a named program node (e.g. the result of "
                "add_port) before combining it, instead of an anonymous Shape."
            )
        for key, datum in child_datums.items():
            namespaced = f"{name}.{key}"
            if namespaced in merged:
                raise ValueError(
                    f"Datum name collision while merging: '{namespaced}' appears "
                    "more than once. Rename the port or the child shape so every "
                    "merged datum key is unique."
                )
            merged[namespaced] = datum
    return merged


def reject_solid_bound_datums(datums: dict[str, Datum], op_name: str) -> None:
    """Raise if any datum is "solid-bound" (describes the SOLID itself, not
    just a frame riding along for the ride).

    Some ops (``shell``, ``inverse``) have ``DATUM_POLICY = "propagate"``:
    geometrically the frame doesn't move, so a ``Port`` should ride through
    unchanged (a port's location survives shelling). But a datum like
    ``MassDatum`` (density/material/mass_properties metadata) describes the
    SOLID's mass distribution -- shelling changes the solid (a shell has far
    less mass than the solid it hollows out), so silently propagating a
    ``MassDatum`` would report the PRE-shell solid's mass on the POST-shell
    node. This is checked generically via a ``solid_bound = True`` class
    attribute (``getattr(datum, "solid_bound", False)``) rather than an
    ``isinstance(datum, MassDatum)`` check, so this module (``torchcad.datum``,
    imported by low-level stdlib ops) never needs to import
    ``torchcad.measure`` -- keeping the import direction one-way
    (measure -> datum, never the reverse).

    Args:
        datums: The input shape's datums dict (child, pre-op).
        op_name: Operation name, used in the error message.

    Raises:
        ValueError: If any datum has ``solid_bound = True``.
    """
    bound = sorted(key for key, d in datums.items() if getattr(d, "solid_bound", False))
    if bound:
        raise ValueError(
            f"{op_name}() changes the solid: mass-properties metadata "
            f"{bound} cannot ride through unchanged (the pre-{op_name} "
            f"node's density/material/mass_properties would silently "
            f"report the WRONG solid's mass after {op_name}()). Declare "
            f"density/material/mass_properties on the {op_name} RESULT "
            "node instead."
        )


def ensure_no_datums(shapes: "list[Shape]", op_name: str) -> None:
    """Raise if any input shape carries datums (for ``drop``-policy ops).

    2D->3D constructors (extrude/revolve/loft/ruled_loft/cst wings) cannot
    transport a port frame defined on a 2D profile -- the port belongs on the
    resulting 3D body.

    Args:
        shapes: Input shapes to check.
        op_name: Operation name, used in the error message.

    Raises:
        ValueError: If any shape has a non-empty ``datums`` dict.
    """
    for shape in shapes:
        datums = getattr(shape, "datums", None)
        if datums:
            raise ValueError(
                f"{op_name}() drops datums: an input shape carries frame-tagged "
                f"annotations {sorted(datums)} (ports and/or mass-properties "
                "metadata from density/material/mass_properties), but a 2D->3D "
                "construction cannot transport a frame from a 2D profile -- its "
                "exact affine can't be recovered through a non-affine op. "
                "Declare a port with add_port, or mass metadata "
                "(density/material/mass_properties), on the resulting 3D shape "
                "instead of the input profile it consumes."
            )
