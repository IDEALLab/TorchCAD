"""Static material -> density lookup for mass-properties overrides.

``MATERIALS`` maps a small set of engineering-relevant material names to a
representative density in kg/m^3. These are single-point estimates, not
authoritative datasheet values -- real material batches vary (moisture
content for wood, resin/fiber ratio for composites, foam blowing process,
alloy temper). Values are chosen from the middle of commonly cited ranges:

- balsa: ~100-200 kg/m^3 depending on grade: 160
- plywood (birch): ~600-750 kg/m^3: 680
- CFRP (unidirectional laminate): ~1500-1600 kg/m^3: 1600
- GFRP (glass fiber laminate): ~1800-2000 kg/m^3: 1900
- PLA (3D printing): ~1210-1250 kg/m^3: 1240
- ABS (3D printing): ~1010-1080 kg/m^3: 1050
- EPS foam (expanded polystyrene, rigid): ~11-30 kg/m^3: 25
- XPS foam (extruded polystyrene, rigid): ~28-45 kg/m^3: 35
- aluminum 6061: 2700 kg/m^3 (alloy handbook value)
- steel (mild/structural): 7850 kg/m^3 (alloy handbook value)
- brass: 8500 kg/m^3 (alloy handbook value)
- titanium (Ti-6Al-4V): 4430 kg/m^3 (alloy handbook value)

For anything more precise, use the per-shape ``density:`` override instead of
``material:``.
"""

from __future__ import annotations

from typing import Any

MATERIALS: dict[str, float] = {
    "balsa": 160.0,
    "plywood_birch": 680.0,
    "cfrp": 1600.0,
    "gfrp": 1900.0,
    "pla": 1240.0,
    "abs": 1050.0,
    "eps_foam": 25.0,
    "xps_foam": 35.0,
    "aluminum_6061": 2700.0,
    "steel": 7850.0,
    "brass": 8500.0,
    "titanium_6al4v": 4430.0,
}


def density_for(name: str) -> float:
    """Look up a material's density in kg/m^3.

    Args:
        name: Material name, must be a key in ``MATERIALS``.

    Returns:
        Density in kg/m^3.

    Raises:
        ValueError: If ``name`` is not a known material. Lists the available
            names so the caller can pick a valid one (or fall back to an
            explicit ``density:`` override).
    """
    try:
        return MATERIALS[name]
    except KeyError:
        raise ValueError(
            f"Unknown material '{name}'. Available materials: "
            f"{sorted(MATERIALS)}. Use an explicit 'density:' (kg/m^3) if "
            f"your material isn't in this list."
        ) from None


def resolve_shape_density(shape_def: dict[str, Any]) -> float | None:
    """Resolve a shape's density from its ``density:``/``material:`` keys.

    ``density`` and ``material`` are mutually exclusive per-shape metadata
    keys (see ``NODE_SCHEMA`` handling in ``torchcad.loader``): at most one
    may be present.

    Args:
        shape_def: A shape's YAML definition dict.

    Returns:
        Density in kg/m^3, or ``None`` if neither key is present.

    Raises:
        ValueError: If both ``density`` and ``material`` are present, if
            ``density`` is not a positive number, or if ``material`` is
            unknown (see ``density_for``).
        TypeError: If ``density`` is present but not a number.
    """
    density = shape_def.get("density")
    material = shape_def.get("material")

    if density is not None and material is not None:
        raise ValueError(
            f"Shape declares both 'density' ({density!r}) and 'material' "
            f"({material!r}); these are mutually exclusive. Use one or the "
            f"other."
        )

    if density is not None:
        if isinstance(density, bool) or not isinstance(density, (int, float)):
            raise TypeError(
                f"'density' must be a number (kg/m^3), got "
                f"{type(density).__name__}: {density!r}."
            )
        if density <= 0:
            raise ValueError(f"'density' must be > 0 (kg/m^3), got {density}.")
        return float(density)

    if material is not None:
        if not isinstance(material, str):
            raise TypeError(
                f"'material' must be a string name, got "
                f"{type(material).__name__}: {material!r}."
            )
        return density_for(material)

    return None
