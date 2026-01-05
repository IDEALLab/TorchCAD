"""Loader tests."""

import glob
from pathlib import Path

import pytest

from torchcad.program import CADProgram


def find_examples() -> list[str]:
    project_root = Path(__file__).parent.parent.parent
    example_dirs = [
        project_root / "examples" / "core" / "yaml",
        project_root / "aerospace" / "yaml",
    ]
    return [
        f for example_dir in example_dirs for f in glob.glob(f"{example_dir}/*.yaml")
    ]


@pytest.mark.parametrize("example_path", find_examples())
def test_loader_can_load_examples(example_path: str) -> None:
    CADProgram.load_from_yaml(example_path)._build_shapes()
