"""Fixture files of the compiler tests: tests/compiler/fixtures, except programs that are TorchCAD examples.

The examples are the single source of truth for programs that exist there (an example edit then also runs
through the compiler tests); `FIXTURES / "stingray_uav.yaml"` resolves to the example file. Real designs
that were test fixtures before (lidar_module, the roofpod set, bezier_*, coldplate3d) are examples now;
tests/compiler/fixtures keeps the small synthetic test trees.
"""

from pathlib import Path

FIXTURE_DIR = Path(__file__).parent / "fixtures"
EXAMPLES = Path(__file__).parents[2] / "examples"
IN_EXAMPLES = {  # fixture name (or its first directory) -> examples subdirectory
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
    """`FIXTURES / name` -> Path of the fixture (the example for names in IN_EXAMPLES)."""

    def __truediv__(self, name: str) -> Path:
        name = str(name)
        subdir = IN_EXAMPLES.get(name, IN_EXAMPLES.get(Path(name).parts[0]))
        return EXAMPLES / subdir / name if subdir is not None else FIXTURE_DIR / name

    def __fspath__(self) -> str:
        return str(FIXTURE_DIR)

    def __str__(self) -> str:
        return str(FIXTURE_DIR)


FIXTURES = _FixtureDir()
