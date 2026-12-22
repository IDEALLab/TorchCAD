"""Phase 3 cable routing: cable op, port-ref resolution, min_clearance.

Covers the end-to-end ``cable_routed.yaml`` (endpoints coincide with resolved
port origins), the ``min_clearance`` sign, port-ref error paths, the clamped
endpoint tangents, and that both new example YAMLs validate + build.
"""

import warnings
from pathlib import Path

import pytest
import torch

from torchcad.core import Shape
from torchcad.datum import Datum, Port
from torchcad.loader import OrphanShapeWarning, validate_shapes
from torchcad.measure import min_clearance
from torchcad.program import CADProgram
from torchcad.stdlib import sphere
from torchcad.stdlib.operations.cable import cable, resolve_port_ref

EXAMPLES = Path(__file__).resolve().parents[2] / "tests" / "programs" / "core" / "yaml"
CABLE_ROUTED = EXAMPLES / "cable_routed.yaml"
ADD_PORT = EXAMPLES / "add_port.yaml"

TOL = 1e-5


def _build(yaml_path: Path, name: str):
    """Build a single named node from a YAML program."""
    prog = CADProgram.load_from_yaml(str(yaml_path))
    return prog, prog._build_single_shape(name, prog.config["shapes"])


# --- end-to-end: cable endpoints coincide with resolved port origins ---------


def test_cable_endpoints_match_resolved_port_origins() -> None:
    prog = CADProgram.load_from_yaml(str(CABLE_ROUTED))
    cfg = prog.config["shapes"]
    wire = prog._build_single_shape("wire_1", cfg)
    assembly = prog._build_single_shape("assembly", cfg)

    start_origin = assembly.datums["motor.power_out"].origin  # [B, 3]
    end_origin = assembly.datums["esc.power_in"].origin

    assert torch.allclose(wire.centerline[:, 0], start_origin, atol=TOL)
    assert torch.allclose(wire.centerline[:, -1], end_origin, atol=TOL)


# --- min_clearance sign ------------------------------------------------------


def _make_cable():
    start = Port(torch.tensor([[0.0, 0.0, 0.0]]), torch.tensor([[1.0, 0.0, 0.0]]))
    end = Port(torch.tensor([[10.0, 0.0, 0.0]]), torch.tensor([[1.0, 0.0, 0.0]]))
    via = torch.tensor([[[5.0, 3.0, 0.0]]])
    wire = cable(start, end, radius=torch.tensor([[0.5]]), via=via)
    return wire


def test_min_clearance_positive_for_non_colliding_obstacle() -> None:
    wire = _make_cable()
    # Obstacle well off the route (below, in -y).
    obstacle = sphere(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[5.0, -5.0, 0.0]])
    )
    clearance = min_clearance(wire, obstacle)
    assert clearance.shape == (1,)
    assert clearance.item() > 0.0


def test_min_clearance_nonpositive_for_colliding_obstacle() -> None:
    wire = _make_cable()
    # Obstacle centered on a centerline point -> centerline penetrates it.
    mid = wire.centerline[0, wire.centerline.shape[1] // 2]  # [3]
    obstacle = sphere(radius=torch.tensor([[1.0]]), center=mid.unsqueeze(0))
    clearance = min_clearance(wire, obstacle)
    assert clearance.item() <= 0.0


def test_min_clearance_n_samples_resamples() -> None:
    wire = _make_cable()
    obstacle = sphere(
        radius=torch.tensor([[1.0]]), center=torch.tensor([[5.0, -5.0, 0.0]])
    )
    dense = min_clearance(wire, obstacle, n_samples=256)
    assert dense.shape == (1,)
    assert dense.item() > 0.0


# --- port-ref resolution + error paths ---------------------------------------


def test_resolve_port_ref_first_dot_split() -> None:
    prog = CADProgram.load_from_yaml(str(CABLE_ROUTED))
    cfg = prog.config["shapes"]

    def lookup(name):
        return prog._build_single_shape(name, cfg)

    nodes = list(cfg.keys())
    # 'assembly.motor.power_out' -> node 'assembly', datum key 'motor.power_out'.
    port = resolve_port_ref("assembly.motor.power_out", lookup, nodes)
    assert isinstance(port, Port)
    assert torch.allclose(port.origin, torch.tensor([[1.0, 0.0, 0.0]]), atol=TOL)


def test_resolve_port_ref_bad_node() -> None:
    prog = CADProgram.load_from_yaml(str(CABLE_ROUTED))
    cfg = prog.config["shapes"]

    def lookup(name):
        return prog._build_single_shape(name, cfg)

    with pytest.raises(ValueError, match="is not a defined shape node"):
        resolve_port_ref("nope.power_out", lookup, list(cfg.keys()))


def test_resolve_port_ref_bad_datum_key() -> None:
    prog = CADProgram.load_from_yaml(str(CABLE_ROUTED))
    cfg = prog.config["shapes"]

    def lookup(name):
        return prog._build_single_shape(name, cfg)

    with pytest.raises(ValueError, match="has no datum"):
        resolve_port_ref("assembly.does_not_exist", lookup, list(cfg.keys()))


def test_resolve_port_ref_not_a_port() -> None:
    shape = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0, 0.0]]))
    shape.datums = {"d": Datum()}  # a bare (non-Port) datum

    def lookup(name):
        return shape

    with pytest.raises(TypeError, match="not a Port"):
        resolve_port_ref("node.d", lookup, ["node"])


def _unreached_lookup(name: str) -> Shape:
    raise AssertionError("lookup must not run for a malformed (no-dot) ref")


def test_resolve_port_ref_no_dot() -> None:
    with pytest.raises(ValueError, match="<node>.<datum>"):
        resolve_port_ref("justanode", _unreached_lookup, ["justanode"])


# --- endpoint tangents: cable leaves along the port directions ---------------


def test_endpoint_tangents_parallel_to_port_directions() -> None:
    start_dir = torch.tensor([[1.0, 0.0, 0.0]])
    end_dir = torch.tensor([[0.0, 1.0, 0.0]])
    start = Port(torch.tensor([[0.0, 0.0, 0.0]]), start_dir)
    end = Port(torch.tensor([[10.0, 5.0, 0.0]]), end_dir)
    wire = cable(start, end, radius=torch.tensor([[0.3]]))

    pts = wire.centerline_points(2000)[0]  # [2000, 3]
    tangent_start = pts[1] - pts[0]
    tangent_end = pts[-1] - pts[-2]

    # Parallel <=> zero cross product (sign-agnostic, as spec allows).
    cross_start = torch.linalg.cross(tangent_start, start_dir[0])
    cross_end = torch.linalg.cross(tangent_end, end_dir[0])
    assert cross_start.norm().item() < 1e-3
    assert cross_end.norm().item() < 1e-3


def test_min_bend_radius_warn_emits() -> None:
    start = Port(torch.tensor([[0.0, 0.0, 0.0]]), torch.tensor([[1.0, 0.0, 0.0]]))
    end = Port(torch.tensor([[2.0, 0.0, 0.0]]), torch.tensor([[-1.0, 0.0, 0.0]]))
    via = torch.tensor([[[1.0, 0.2, 0.0]]])  # tight kink -> small bend radius
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cable(
            start,
            end,
            radius=torch.tensor([[0.1]]),
            via=via,
            min_bend_radius_warn=100.0,
        )
    assert any("min bend radius" in str(w.message) for w in caught)


# --- examples load, validate, build ------------------------------------------


@pytest.mark.parametrize("yaml_path", [ADD_PORT, CABLE_ROUTED])
def test_example_yaml_validates_and_builds(yaml_path: Path) -> None:
    prog = CADProgram.load_from_yaml(str(yaml_path))
    validate_shapes(prog.config)
    prog._build_shapes()


# --- orphan detection follows cable start/end port refs ----------------------


def _cable_ref_config() -> dict:
    """Config where 'motor'/'esc' are reachable ONLY via the cable's port refs.

    Neither ported node is named in any union or shape_ref -- only the cable's
    'start'/'end' '<node>.<datum>' strings reference them. The orphan walk must
    follow those refs (their node part) or it falsely flags them.
    """
    return {
        "shapes": {
            "motor_body": {"type": "box", "size": [2, 2, 2], "center": [0, 0, 0]},
            "motor": {
                "type": "add_port",
                "shape": "motor_body",
                "name": "power_out",
                "origin": [1, 0, 0],
                "direction": [1, 0, 0],
            },
            "esc_body": {"type": "box", "size": [2, 2, 2], "center": [10, 0, 0]},
            "esc": {
                "type": "add_port",
                "shape": "esc_body",
                "name": "power_in",
                "origin": [9, 0, 0],
                "direction": [1, 0, 0],
            },
            "wire": {
                "type": "cable",
                "start": "motor.power_out",
                "end": "esc.power_in",
                "radius": 0.5,
            },
        },
        "output": "wire",
    }


def test_node_reachable_only_via_cable_ref_not_orphan() -> None:
    # 'motor'/'esc' (and their bodies) are reachable only through the cable's
    # start/end refs -- validate_shapes must not flag them as orphans.
    with warnings.catch_warnings():
        warnings.simplefilter("error", OrphanShapeWarning)
        validate_shapes(_cable_ref_config())


def test_genuine_orphan_still_flagged() -> None:
    config = _cable_ref_config()
    # An extra node referenced by nothing must still be reported.
    config["shapes"]["lonely"] = {
        "type": "sphere",
        "radius": 1.0,
        "center": [0, 0, 0],
    }
    with pytest.warns(OrphanShapeWarning, match="Orphan shape"):
        validate_shapes(config)
