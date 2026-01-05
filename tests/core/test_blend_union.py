"""blend_union kind cubic: compact blend (the hard min outside the band), and its taps: the blend strip is a face.

Run with: python -m pytest tests/core/test_blend_union.py -v
"""

import math

import pytest
import torch

from tests.taps_helpers import record
from torchcad.compiler import taps
from torchcad.program import CADProgram
from torchcad.stdlib import blend_union, sphere
from torchcad.stdlib.operations.blend_union import EXP_TOL

RADIUS = 0.1


def _spheres():
    first = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0, 0.0]]))
    second = sphere(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[1.5, 0.0, 0.0]])
    )
    return first, second


def _config(kind_def: dict) -> dict:
    """A box with a cylinder boss on top, joined by blend_union."""
    return {
        "params": {},
        "bounds": {
            "x": [-1, 1],
            "y": [-1, 1],
            "z": [-1, 1],
            "resolution": 32,
            "batch_size": 1,
        },
        "shapes": {
            "base": {"type": "box", "size": [0.8, 0.8, 0.3], "center": [0.0, 0.0, 0.0]},
            "disk": {
                "type": "circle",
                "radius": 0.2,
                "center": [0.0, 0.0],
                "plane": "xy",
            },
            "boss": {
                "type": "extrude",
                "shape": "disk",
                "axis": "z",
                "min": 0.0,
                "max": 0.5,
            },
            "part": {"type": "blend_union", "shapes": ["base", "boss"], **kind_def},
        },
        "output": "part",
    }


def test_cubic_is_the_hard_min_outside_the_band():
    first, second = _spheres()
    points = torch.rand(1, 4000, 3, generator=torch.Generator().manual_seed(0)) * 4 - 2
    a, b = first(points), second(points)
    blended = blend_union(first, second, kind="cubic", radius=RADIUS)(points)
    outside = (a - b).abs() >= RADIUS
    assert outside.any() and (~outside).any()
    assert torch.equal(blended[outside], torch.minimum(a, b)[outside])
    assert (blended[~outside] <= torch.minimum(a, b)[~outside]).all()
    gap = torch.minimum(a, b)[~outside] - blended[~outside]
    assert gap.max() <= RADIUS / 6 + 1e-6  # largest where a = b: radius / 6


def test_cubic_tensor_radius_per_design():
    first, second = _spheres()
    points = torch.rand(1, 500, 3, generator=torch.Generator().manual_seed(1)) * 4 - 2
    with_float = blend_union(first, second, kind="cubic", radius=RADIUS)(points)
    with_tensor = blend_union(
        first, second, kind="cubic", radius=torch.tensor([[RADIUS]])
    )(points)
    assert torch.equal(with_float, with_tensor)


@pytest.mark.parametrize(
    ("kind_def", "message"),
    [
        ({}, "requires 'kind'"),
        ({"kind": "poly", "k": 5.0}, "requires 'kind'"),
        ({"kind": "exp"}, "requires 'k'"),
        ({"kind": "cubic"}, "requires 'radius'"),
        ({"kind": "cubic", "radius": 0.05, "k": 5.0}, "not 'k'"),
        ({"kind": "exp", "k": 5.0, "radius": 0.05}, "not 'radius'"),
    ],
)
def test_yaml_kind_errors(kind_def, message):
    with pytest.raises(ValueError, match=message):
        # shapes are built on first use
        CADProgram(_config(kind_def), {}).get_shape(None)


def test_python_kind_errors_match_yaml():
    first, second = _spheres()
    with pytest.raises(ValueError, match="requires 'kind'"):
        blend_union(first, second, kind="poly", k=5.0)
    with pytest.raises(ValueError, match="requires 'radius'"):
        blend_union(first, second, kind="cubic")
    with pytest.raises(ValueError, match="not 'radius'"):
        blend_union(first, second, kind="exp", k=5.0, radius=RADIUS)


def test_cubic_joins_exactly_two():
    first, second = _spheres()
    with pytest.raises(ValueError, match="exactly 2"):
        blend_union(first, second, first, kind="cubic", radius=RADIUS)
    with pytest.raises(ValueError, match="radius > 0"):
        blend_union(first, second, kind="cubic", radius=0.0)


def test_blend_strip_is_a_face_and_owns_the_band():
    """Far from the boss the box top owns; in the band round the boss foot the strip owns; on the boss side, the
    cylinder owns. The box top's face kind passes through the blend node."""
    prog = CADProgram(_config({"kind": "cubic", "radius": 0.05}), {})
    far = [0.35, 0.0, 0.15]  # box top, far from the boss
    # on the box top plane, next to the boss foot: |a - b| < radius
    band = [
        0.21,
        0.0,
        0.15,
    ]
    side = [0.2, 0.0, 0.4]  # boss side, high above the box
    table, values = record(prog, torch.tensor([far, band, side], dtype=torch.float32))
    assert (
        table.nodes["part"].face == "blend"
        and table.nodes["part"].kind == "blend_cubic"
    )
    top = taps.margin(table, values, "part/base/top")[0]
    strip = taps.margin(table, values, "part")[0]
    side_face = taps.margin(table, values, "part/boss/disk")[0]
    assert top[0] < 0 and strip[0] > 0  # far: the box top
    # band: the strip, not its children
    assert strip[1] < 0 and top[1] > 0 and side_face[1] > 0
    assert side_face[2] < 0 and strip[2] > 0  # boss side
    assert taps.face_kind(table, "part/base/top") == "flat"
    assert set(taps.margin_taps(table, "part")) >= {"part/base", "part/boss"}


def test_exp_blend_has_radius_ln_1_over_tol_over_k():
    """Two-shape exp: a blend node of radius ln(1/EXP_TOL)/k. Three shapes: no margins."""
    k = 20.0
    prog = CADProgram(_config({"kind": "exp", "k": k}), {})
    table, values = record(prog, torch.zeros(1, 3))
    node = table.nodes["part"]
    assert node.kind == "blend_exp" and node.face == "blend"
    assert node.radius is not None
    assert float(node.radius[0]) == pytest.approx(math.log(1 / EXP_TOL) / k)
    taps.margin(table, values, "part/base/top")
    first, second = _spheres()
    assert blend_union(first, second, first, kind="exp", k=k).tap_info is None
