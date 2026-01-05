"""Coincident faces in taps.margin (with points): a sibling with the same value and the same normal is the same
surface, so it does not bury. And faces of subtracted shapes: their normal points away from the material.

fixtures/stairs_tower.yaml: 3 boxes in a union share the bottom plane (z = -0.7) and the right side (x = 0.9).
"""

import torch

from tests.constraints import scenes
from torchcad.compiler import taps
from torchcad.constraints.face import face, normal
from torchcad.program import CADProgram

STAIRS = "stairs/turned_stairs/stairs_shape"


def program(name: str = "stairs_tower", **changes) -> CADProgram:
    config = scenes.load(name)
    params = {
        k: torch.tensor([[float(v)]])
        for k, v in {**config["params"], **changes}.items()
    }
    return CADProgram(config, params)


def margins(prog: CADProgram, path: str, point: list[float]) -> tuple[float, float]:
    """The face's taps.margin at one world point: with points (the tie rule) and without."""
    points = torch.tensor([[point]], dtype=torch.float64, requires_grad=True)
    with taps.record(prog) as recorder:
        prog.get_shape("stairs")(points)
    table = taps.NodeTable(recorder.nodes)
    with_rule = taps.margin(table, recorder.values, path, points=points)
    without = taps.margin(table, recorder.values, path)
    return float(with_rule.detach()), float(without.detach())


def test_shared_bottom_is_owned():
    with_rule, without = margins(
        program(), f"{STAIRS}/step_1/bottom", [0.6, 0.0, -0.7]
    )  # under all 3 steps
    assert (
        with_rule < -0.1
    )  # the tied bottoms do not count: the box's own sides set the margin
    assert abs(without) < 1e-6  # no rule: the 3 bottoms tie, nobody owns the point


def test_shared_side_is_owned():
    with_rule, _ = margins(program(), f"{STAIRS}/step_1/right", [0.9, 0.0, -0.6])
    assert with_rule < -0.1


def test_an_edge_is_no_coincidence():
    """step_3's top meets its right side at the edge: they tie, but their normals differ, so the margin stays 0."""
    top = face(program(), f"{STAIRS}/step_3/top")
    edge = torch.tensor([[[0.9, 0.0, -0.1]]], dtype=torch.float64)
    assert abs(float(top.margin(edge).detach())) < 1e-5


def test_shared_bottom_owned_when_turned():
    """Turned stairs: each tied bottom owns all points of the shared plane under step_1."""
    turned = program(stairs_rx=20.0, stairs_rz=-20.0)
    local = torch.stack(
        [
            torch.linspace(0.35, 0.85, 50),
            torch.linspace(-0.55, 0.55, 50),
            torch.full((50,), -0.1),
        ],
        -1,
    ).double()
    for step in ("step_1", "step_2", "step_3"):
        bottom = face(turned, f"{STAIRS}/{step}/bottom")
        world = bottom.to_local.inverse().apply(local[None])
        assert (bottom.margin(world) < 0).all(), step


def test_slot_floor_normal_points_up():
    """key_slot: the slot's floor is a face of the subtracted cutter, its normal points out of the material."""
    floor = face(program("key_slot"), "block/turned_block/block_shape/cutter/bottom")
    point = torch.tensor([[[0.0, 0.0, -0.4]]], dtype=torch.float64)
    assert floor.sign == -1.0
    assert torch.allclose(
        normal(floor, point),
        torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64),
        atol=1e-6,
    )
