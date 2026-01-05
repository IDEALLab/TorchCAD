"""Port transport through transforms + CSG namespacing (Phase 2).

Asserts a Port's world origin AND direction match hand-computed coordinates
through translate / rotate / mirror / scale (incl. non-uniform), union namespace
merging, the nested rotate(union(add_port(A), B)) case (the key correctness
test), and that a drop-policy op (extrude) refuses a datum-carrying shape.

Run with: python -m pytest tests/core/test_port_transport.py -v
"""

import pytest
import torch

from torchcad import CADProgram, Port
from torchcad.core import Shape
from torchcad.stdlib import add_port, circle, sphere
from torchcad.stdlib.operations import (
    extrude,
    mirror,
    rotate,
    scale,
    translate,
    union,
)


def _t(*xs: float) -> torch.Tensor:
    """Make a [1, 3] tensor from three floats."""
    return torch.tensor([list(xs)], dtype=torch.float32)


def _ported(name: str, origin, direction, *, center=(0.0, 0.0, 0.0)) -> Shape:
    """Build a unit sphere carrying one Port, name-tagged like a program node."""
    body = sphere(radius=torch.tensor([[1.0]]), center=_t(*center))
    shape = add_port(body, "p", origin, direction)
    shape.name = name
    return shape


def _approx(tensor: torch.Tensor, *expected: float, tol: float = 1e-5) -> None:
    got = tensor.reshape(-1).tolist()
    assert got == pytest.approx(list(expected), abs=tol), f"{got} != {expected}"


# --------------------------------------------------------------------------- #
# Single transforms                                                           #
# --------------------------------------------------------------------------- #
def test_translate_transports_port() -> None:
    """translate shifts origin by +offset, leaves direction unchanged."""
    s = _ported("a", _t(1.0, 0.0, 0.0), _t(1.0, 0.0, 0.0))
    out = translate(s, _t(5.0, 2.0, 3.0))
    port = out.datums["p"]
    _approx(port.origin, 6.0, 2.0, 3.0)
    _approx(port.direction, 1.0, 0.0, 0.0)


def test_rotate_z_90_transports_port() -> None:
    """rotate 90deg about z: (2,0,0)->(0,2,0), dir (1,0,0)->(0,1,0)."""
    s = _ported("a", _t(2.0, 0.0, 0.0), _t(1.0, 0.0, 0.0))
    out = rotate(s, axis="z", angle=torch.tensor([[90.0]]))
    port = out.datums["p"]
    _approx(port.origin, 0.0, 2.0, 0.0)
    _approx(port.direction, 0.0, 1.0, 0.0)


def test_mirror_yz_transports_port() -> None:
    """mirror across yz (offset 0): x flips for both origin and direction."""
    s = _ported("a", _t(2.0, 1.0, 0.0), _t(1.0, 0.0, 0.0))
    out = mirror(s, plane="yz", offset=torch.tensor([[0.0]]))
    port = out.datums["p"]
    _approx(port.origin, -2.0, 1.0, 0.0)
    _approx(port.direction, -1.0, 0.0, 0.0)


def test_scale_nonuniform_renormalizes_direction() -> None:
    """Non-uniform scale moves origin elementwise and renormalizes direction."""
    s = _ported("a", _t(1.0, 2.0, 0.0), _t(1.0, 1.0, 0.0))
    out = scale(s, factor=torch.tensor([[2.0, 1.0, 1.0]]))
    port = out.datums["p"]
    _approx(port.origin, 2.0, 2.0, 0.0)
    # direction (1,1,0)->(unit)->*(2,1,1)=(1.414,0.707,0)->renorm
    expected = torch.tensor([2.0, 1.0, 0.0])
    expected = expected / expected.norm()
    _approx(port.direction, *expected.tolist())
    assert port.direction.norm().item() == pytest.approx(1.0, abs=1e-6)
    # Points the right way: x component dominates after stretching x.
    assert port.direction[0, 0] > port.direction[0, 1] > 0


# --------------------------------------------------------------------------- #
# CSG namespacing                                                             #
# --------------------------------------------------------------------------- #
def test_union_namespaces_child_ports() -> None:
    """union namespaces each child's ports by the child's name."""
    a = _ported("a", _t(2.0, 0.0, 0.0), _t(1.0, 0.0, 0.0))
    b = _ported("b", _t(0.0, 3.0, 0.0), _t(0.0, 1.0, 0.0), center=(5.0, 0.0, 0.0))
    out = union(a, b)
    assert set(out.datums) == {"a.p", "b.p"}
    _approx(out.datums["a.p"].origin, 2.0, 0.0, 0.0)
    _approx(out.datums["b.p"].direction, 0.0, 1.0, 0.0)


def test_union_unnamed_datum_carrier_raises() -> None:
    """A datum-carrying child with name=None cannot be namespaced -> error."""
    a = _ported("a", _t(2.0, 0.0, 0.0), _t(1.0, 0.0, 0.0))
    a.name = None
    b = sphere(radius=torch.tensor([[1.0]]), center=_t(5.0, 0.0, 0.0))
    b.name = "b"
    with pytest.raises(ValueError, match="name is None"):
        union(a, b)


# --------------------------------------------------------------------------- #
# Nested rotate(union(add_port(A), B)) -- the key correctness case            #
# --------------------------------------------------------------------------- #
def _nested_config() -> dict:
    return {
        "bounds": {
            "x": [-6.0, 6.0],
            "y": [-6.0, 6.0],
            "z": [-6.0, 6.0],
            "resolution": 16,
            "batch_size": 1,
        },
        "shapes": {
            "a_body": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "A": {
                "type": "add_port",
                "shape": "a_body",
                "name": "power_out",
                "origin": [2, 0, 0],
                "direction": [1, 0, 0],
            },
            "B": {"type": "sphere", "radius": 1.0, "center": [3, 0, 0]},
            "asm": {"type": "union", "shapes": ["A", "B"]},
            "result": {
                "type": "rotate",
                "shape": "asm",
                "axis": "z",
                "angle": 90,
            },
        },
        "output": "result",
    }


def test_nested_rotate_union_add_port_via_program() -> None:
    """rotate(union(add_port(A), B), 90 about z) via the YAML/program path.

    Hand computation: A's port is local (2,0,0)/dir (1,0,0). union namespaces it
    'A.power_out' (no motion). rotate 90 about z maps (2,0,0)->(0,2,0) and
    (1,0,0)->(0,1,0).
    """
    prog = CADProgram(_nested_config(), params={})
    shape = prog.get_shape()
    assert set(shape.datums) == {"A.power_out"}
    port = shape.datums["A.power_out"]
    _approx(port.origin, 0.0, 2.0, 0.0)
    _approx(port.direction, 0.0, 1.0, 0.0)


# --------------------------------------------------------------------------- #
# Drop policy                                                                  #
# --------------------------------------------------------------------------- #
def test_extrude_rejects_datum_carrier() -> None:
    """A 2D->3D constructor refuses a datum-carrying input shape."""
    profile = circle(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0]]), plane="xy"
    )
    ported = add_port(profile, "p", _t(0.0, 0.0, 0.0), _t(0.0, 0.0, 1.0))
    with pytest.raises(ValueError, match="drops datums"):
        extrude(ported, axis="z", min=torch.tensor([[0.0]]), max=torch.tensor([[1.0]]))


def test_port_constructor_validates_shape() -> None:
    """Port enforces [B, 3] origin/direction and renormalizes direction."""
    with pytest.raises((ValueError, TypeError)):
        Port(torch.tensor([1.0, 0.0, 0.0]), torch.tensor([[1.0, 0.0, 0.0]]))
    p = Port(_t(0.0, 0.0, 0.0), _t(0.0, 0.0, 5.0))
    assert p.direction.norm().item() == pytest.approx(1.0, abs=1e-6)
    _approx(p.direction, 0.0, 0.0, 1.0)


def test_port_zero_direction_raises() -> None:
    """A zero/near-zero direction has no orientation -> ValueError."""
    with pytest.raises(ValueError, match="non-zero vector"):
        Port(_t(0.0, 0.0, 0.0), _t(0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="non-zero vector"):
        Port(_t(0.0, 0.0, 0.0), _t(1e-12, 0.0, 0.0))


def test_port_mismatched_batch_raises() -> None:
    """origin B=2 with direction B=1 -> ValueError naming the sizes."""
    origin = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=torch.float32)
    with pytest.raises(ValueError, match="batch size"):
        Port(origin, _t(1.0, 0.0, 0.0))


def test_port_nonunit_direction_normalizes() -> None:
    """A valid non-unit direction [3,0,0] still normalizes to [1,0,0]."""
    p = Port(_t(0.0, 0.0, 0.0), _t(3.0, 0.0, 0.0))
    assert p.direction.norm().item() == pytest.approx(1.0, abs=1e-6)
    _approx(p.direction, 1.0, 0.0, 0.0)


def test_add_port_chains_and_rejects_collision() -> None:
    """Chained add_port accumulates datums; duplicate name raises."""
    body = sphere(radius=torch.tensor([[1.0]]), center=_t(0.0, 0.0, 0.0))
    one = add_port(body, "in", _t(0.0, 0.0, 0.0), _t(1.0, 0.0, 0.0))
    two = add_port(one, "out", _t(1.0, 0.0, 0.0), _t(-1.0, 0.0, 0.0))
    assert set(two.datums) == {"in", "out"}
    with pytest.raises(ValueError, match="already has a datum"):
        add_port(two, "in", _t(0.0, 0.0, 0.0), _t(0.0, 1.0, 0.0))


def test_add_port_keeps_field_values() -> None:
    """add_port calls its shape: the same field values, bit for bit, in float32 and float64."""
    body = sphere(radius=torch.tensor([[1.0]]), center=_t(0.2, 0.0, 0.0))
    ported = add_port(body, "p", _t(1.0, 0.0, 0.0), _t(1.0, 0.0, 0.0))
    points = torch.rand(1, 500, 3) * 4 - 2
    for dtype in (torch.float32, torch.float64):
        assert torch.equal(ported(points.to(dtype)), body(points.to(dtype)))
