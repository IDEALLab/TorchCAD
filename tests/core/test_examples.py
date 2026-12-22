"""Loader tests."""

from pathlib import Path

import pytest

from torchcad.program import CADProgram

ROOT = Path(__file__).parents[2]


def find_programs() -> list[Path]:
    """The test programs in the yaml/ folders and the shipped examples."""
    return [
        *sorted((ROOT / "tests" / "programs").glob("*/yaml/*.yaml")),
        *sorted((ROOT / "examples").rglob("*.yaml")),
    ]


@pytest.mark.parametrize(
    "path", find_programs(), ids=lambda p: str(p.relative_to(ROOT))
)
def test_loader_can_load_program(path: Path) -> None:
    CADProgram.load_from_yaml(path)._build_shapes()
