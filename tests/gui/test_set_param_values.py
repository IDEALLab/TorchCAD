"""set_param_values rewrites numbers in the top-level params block only."""

import pytest

pytest.importorskip("qtpy")

from torchcad.gui.yamlview import set_param_values

TEXT = """params:
  radius: 1.0  # the ball
  height: 2
shapes:
  ball: { type: sphere, radius: $radius, center: [0, 0, 0] }
  other:
    radius: 5.0
output: ball
"""


def test_sets_values_and_keeps_comments() -> None:
    out = set_param_values(TEXT, {"radius": 0.25, "height": 3.0})
    assert "  radius: 0.25  # the ball\n" in out
    assert "  height: 3\n" in out
    assert "    radius: 5.0\n" in out  # a nested key outside params stays


def test_unknown_param_raises() -> None:
    with pytest.raises(ValueError, match="width"):
        set_param_values(TEXT, {"width": 1.0})


def test_values_read_back_exactly() -> None:
    """A solved touch can hinge on the last digits: the text reads back as the same float, short when it can."""
    import yaml

    for value in (0.55, 0.5500000000000231, -1.2345678901234567e-17, 1e-17, 3.0):
        out = set_param_values(TEXT, {"radius": value})
        assert yaml.safe_load(out)["params"]["radius"] == value
    assert "  radius: 0.55  # the ball\n" in set_param_values(TEXT, {"radius": 0.55})
