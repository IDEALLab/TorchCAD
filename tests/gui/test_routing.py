"""Headless tests for the GUI routing overlay extraction (no Qt/pyvista)."""

import numpy as np

from torchcad.gui.mesher import load_program
from torchcad.gui.routing import (
    cables_render_data,
    collect_cables,
    collect_ports,
    min_bend_radius_polyline,
    ports_render_data,
)

_EXAMPLE = "tests/programs/core/yaml/cable_routed.yaml"


def _prog():
    return load_program(_EXAMPLE, {})


def test_collect_ports_dedups_to_world_frames() -> None:
    ports = collect_ports(_prog())
    canon = {p.canonical for p in ports}
    # Two distinct world ports survive into the output; the pre-transform
    # construction frame (esc_built at local -1,0,0) must be filtered out.
    assert canon == {"motor.power_out", "esc.power_in"}


def test_collect_ports_world_placement() -> None:
    by_key = {p.canonical: p for p in collect_ports(_prog())}
    assert np.allclose(by_key["motor.power_out"].origin, [1.0, 0.0, 0.0])
    assert np.allclose(by_key["esc.power_in"].origin, [9.0, 0.0, 0.0])
    assert np.allclose(by_key["motor.power_out"].direction, [1.0, 0.0, 0.0])


def test_collect_ports_carries_aliases() -> None:
    by_key = {p.canonical: p for p in collect_ports(_prog())}
    aliases = by_key["motor.power_out"].aliases
    # The same world frame is reachable under several namespaced refs.
    assert "assembly.motor.power_out" in aliases
    assert "motor.power_out" == by_key["motor.power_out"].canonical  # shortest


def test_collect_cables_centerline_and_knots() -> None:
    cables = collect_cables(_prog())
    assert [c.name for c in cables] == ["wire_1"]
    cable = cables[0]
    assert cable.centerline.shape[1] == 3
    # knots = [start, via, end] in world.
    assert np.allclose(cable.knots[0], [1.0, 0.0, 0.0])
    assert np.allclose(cable.knots[1], [5.0, 2.0, 0.0])
    assert np.allclose(cable.knots[-1], [9.0, 0.0, 0.0])


def test_cable_min_bend_radius_matches_expected() -> None:
    cable = collect_cables(_prog())[0]
    # Example documents min_bend_radius ~= 1.34 from the via bowing the cable.
    assert 1.2 < cable.min_bend_radius < 1.5


def test_min_bend_radius_straight_line_is_inf() -> None:
    line = np.array([[0.0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]])
    assert min_bend_radius_polyline(line) == float("inf")


def test_min_bend_radius_circle_arc() -> None:
    # Points on a unit circle -> radius of curvature ~= 1.0.
    theta = np.linspace(0, np.pi / 2, 12)
    arc = np.stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)], axis=1)
    assert abs(min_bend_radius_polyline(arc) - 1.0) < 0.05


def test_render_data_shapes() -> None:
    prog = _prog()
    pdata = ports_render_data(collect_ports(prog))
    cdata = cables_render_data(collect_cables(prog))
    # ports: (origin, direction, up, color, key)
    assert all(len(t) == 5 for t in pdata)
    # cables: (centerline, knots, color, name)
    assert all(len(t) == 4 for t in cdata)
    # The example sets `color: blue` on the cable, so that hint is propagated.
    assert cdata[0][2] == "blue"
