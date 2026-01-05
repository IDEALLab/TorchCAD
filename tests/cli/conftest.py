"""Shared fixtures for CLI tests."""

from pathlib import Path

import pytest

SMALL_BOX_YAML = """\
name: tiny_box
bounds:
  x: [-1.0, 1.0]
  y: [-1.0, 1.0]
  z: [-1.0, 1.0]
  resolution: 24
  batch_size: 1
shapes:
  b:
    type: box
    size: [1.0, 1.0, 1.0]
    center: [0.0, 0.0, 0.0]
output: b
"""


@pytest.fixture
def tiny_box_yaml(tmp_path: Path) -> Path:
    p = tmp_path / "tiny_box.yaml"
    p.write_text(SMALL_BOX_YAML, encoding="utf-8")
    return p
