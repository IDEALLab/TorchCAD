"""Fixture files of the compiler tests: tests/compiler/fixtures, except the programs in tests/programs.

tests/programs holds the programs that several test folders share; `FIXTURES / "stingray_uav.yaml"` resolves to the
file there. tests/compiler/fixtures keeps the small synthetic test trees.
"""

from pathlib import Path

FIXTURE_DIR = Path(__file__).parent / "fixtures"
PROGRAMS = Path(__file__).parents[1] / "programs"
EXAMPLES = Path(__file__).parents[2] / "examples"  # the shipped examples
IN_PROGRAMS = {  # fixture name (or its first directory) -> tests/programs subdirectory
    "cst_airfoil_2d.yaml": "aero/yaml",
    "cst_wing.yaml": "aero/yaml",
    "stingray_uav.yaml": "aero/yaml",
    "bwb_analytical.yaml": "aero/yaml",
    "loft_basic.yaml": "core/yaml",
    "lidar_module.yaml": "core/yaml",
    "bezier_pods.yaml": "core/yaml",
    "bezier_surface.yaml": "core/yaml",
    "bezier_surface_curves.yaml": "core/yaml",
    "coldplate3d.yaml": "core/yaml",
    "roofpod-assembly": "core",  # "roofpod-assembly/assembly_full.yaml" with its parts/ (relative imports)
}


class _FixtureDir:
    """`FIXTURES / name` -> Path of the fixture (in tests/programs for names in IN_PROGRAMS)."""

    def __truediv__(self, name: str) -> Path:
        name = str(name)
        subdir = IN_PROGRAMS.get(name, IN_PROGRAMS.get(Path(name).parts[0]))
        return PROGRAMS / subdir / name if subdir is not None else FIXTURE_DIR / name

    def __fspath__(self) -> str:
        return str(FIXTURE_DIR)

    def __str__(self) -> str:
        return str(FIXTURE_DIR)


FIXTURES = _FixtureDir()
