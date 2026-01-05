"""See-through and hidden bodies: right-click a body in the 3D view to set its look."""

from collections.abc import Iterable

SOLID, SEE_THROUGH, HIDDEN = "solid", "see-through", "hidden"
LOOKS = {SOLID: "Solid", SEE_THROUGH: "See-through", HIDDEN: "Hide"}
SEE_THROUGH_OPACITY = 0.15
PICK_TOLERANCE = 0.002  # vtkCellPicker tolerance, a fraction of the window diagonal


def body_opacity(look: str, base: float) -> float:
    """A body's actor opacity: a see-through body stays faint whatever the view asks for."""
    return min(base, SEE_THROUGH_OPACITY) if look == SEE_THROUGH else base


def pick_body(
    plotter, names: Iterable[str], looks: dict[str, str], x: float, y: float
) -> str | None:
    """The body under display pixel (x, y): the nearest solid one, else the nearest see-through one.

    A see-through body in front does not block a click on a solid body behind it. Hidden bodies are never picked.
    """
    from torchcad.gui.features import _pick

    depth = {}
    for name in names:
        hit = _pick(plotter, plotter.actors.get(name), x, y, PICK_TOLERANCE)
        if hit is not None:
            depth[name] = hit[1]
    solid = {name: d for name, d in depth.items() if looks.get(name, SOLID) == SOLID}
    pool = solid or depth
    return min(pool, key=pool.get) if pool else None
