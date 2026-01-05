"""The YAML `constraints:` key: reading it and evaluating the declared constraints. Private to torchcad.constraints.

    constraints:
      key_on_floor: {type: touch, face_a: floor/top, face_b: key_box/bottom}

The entry's keys other than `type` are the fields of its type (rows.py). Geometry calls ignore the key.
"""

import dataclasses

from torchcad.constraints import Residual
from torchcad.constraints.face import face_cache, params_dtype
from torchcad.constraints.interference import Interference
from torchcad.constraints.rows import (
    Align,
    Angle,
    Coaxial,
    Distance,
    Gap,
    Parallel,
    Perpendicular,
    Seat,
    Tangent,
    Touch,
)
from torchcad.program import CADProgram

TYPES = {
    "touch": Touch,
    "align": Align,
    "parallel": Parallel,
    "perpendicular": Perpendicular,
    "distance": Distance,
    "angle": Angle,
    "coaxial": Coaxial,
    "tangent": Tangent,
    "gap": Gap,
    "seat": Seat,
    # evaluated by its own call (prog.evaluate_interferences, interference.py)
    "interference": Interference,
}
FACE_TYPES = set(TYPES) - {"interference"}


def parsed(config: dict, kinds: set[str]) -> dict:
    """The config's entries whose type is in `kinds`: name -> constraint object, in YAML order. {} if it has none.
    The other entries only need a known type.

    Raises:
        ValueError: An entry has an unknown type, unknown keys, misses a key or has a bad value.
    """
    out = {}
    for name, spec in (config.get("constraints") or {}).items():
        spec = dict(spec)
        kind = spec.pop("type", None)
        if kind not in TYPES:
            raise ValueError(
                f"constraint {name!r}: type {kind!r} is not one of {', '.join(TYPES)}."
            )
        if kind not in kinds:
            continue
        cls = TYPES[kind]
        keys = sorted(f.name for f in dataclasses.fields(cls))
        if unknown := set(spec) - set(keys):
            raise ValueError(
                f"constraint {name!r} ({kind}): unknown keys {sorted(unknown)}. Keys: {keys}."
            )
        try:
            out[name] = cls(**spec)
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"constraint {name!r} ({kind}): {error}. Keys: {keys}."
            ) from None
    return out


def declared(config: dict) -> dict:
    """The config's face constraints: name -> constraint object, in YAML order (see parsed)."""
    return parsed(config, FACE_TYPES)


def interferences(config: dict) -> dict:
    """The config's interference entries: name -> Interference, in YAML order (see parsed)."""
    return parsed(config, {"interference"})


def chosen(every: dict, constraints, what: str) -> list[str]:
    """The names to evaluate: "all" (every one of `every`, in YAML order) or the given list.

    Raises:
        KeyError: A name that is not in `every`.
    """
    names = list(every) if constraints == "all" else list(constraints)
    if missing := [name for name in names if name not in every]:
        raise KeyError(
            f"constraints {missing} are not declared as {what}. Declared: {list(every)}."
        )
    return names


def evaluate(prog: CADProgram, constraints="all") -> dict[str, Residual]:
    """The declared constraints' rows at the program's params, in the params' float type, with the graph to them.

    Args:
        prog: The program; its YAML declares the constraints.
        constraints: "all" (every face constraint the YAML declares, in YAML order) or a list of their names.

    Returns:
        Name -> Residual.

    Raises:
        KeyError: A name that the YAML does not declare (or declares as an interference).
    """
    every = declared(prog.config)
    names = chosen(every, constraints, "face constraints")
    dtype = params_dtype(prog)
    out = {}
    with face_cache():
        for name in names:
            residual = every[name].residual(prog)
            out[name] = Residual(
                residual.equalities.to(dtype),
                residual.inequalities.to(dtype),
                [point.to(dtype) for point in residual.points],
                residual.faces,
            )
    return out
