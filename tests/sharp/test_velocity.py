"""Fast CPU tests of the shape velocity of feature_mesh nodes: analytic node velocities on a box, analytic and
finite-difference gradients of volume, face area and curve length on a cylinder, and agreement with the octree DMC."""

import math

import pytest
import torch
from torch import Tensor

from torchcad.program import CADProgram
from torchcad.sharp.mesh import CORNER, CURVE, SURFACE

from .scenes import blended, two_boxes_cut

RES = 32
BOUNDS = {"x": [-1, 1], "y": [-1, 1], "z": [-1, 1], "resolution": 16, "batch_size": 1}
BOX = (0.8, 0.6)  # y and z size of the box; its x size is the param a
HEIGHT = (-0.3, 0.4)  # z range of the cylinder


def box(a: Tensor) -> CADProgram:
    shapes = {"body": {"type": "box", "size": ["$a", *BOX], "center": [0, 0, 0]}}
    config = {
        "bounds": BOUNDS,
        "params": {"a": 1.0},
        "shapes": shapes,
        "output": "body",
    }
    return CADProgram(config, {"a": a})


def cylinder(r: Tensor) -> CADProgram:
    shapes = {
        "disc": {"type": "circle", "radius": "$r", "center": [0, 0], "plane": "xy"},
        "body": {
            "type": "extrude",
            "shape": "disc",
            "axis": "z",
            "min": HEIGHT[0],
            "max": HEIGHT[1],
        },
    }
    config = {
        "bounds": BOUNDS,
        "params": {"r": 0.5},
        "shapes": shapes,
        "output": "body",
    }
    return CADProgram(config, {"r": r})


def param(value: float, grad: bool = True) -> Tensor:
    return torch.tensor([[value]], dtype=torch.float64, requires_grad=grad)


def node_velocity(nodes: Tensor, theta: Tensor) -> Tensor:
    """d nodes / d theta (V, 3) for a scalar param, by double backward: grad of <u, nodes> to theta is linear in u."""
    probe = torch.zeros_like(nodes, requires_grad=True)
    (pulled,) = torch.autograd.grad(nodes, theta, probe, create_graph=True)
    (velocity,) = torch.autograd.grad(pulled.sum(), probe)
    return velocity


def volume(nodes: Tensor, tri: Tensor) -> Tensor:
    p = nodes[tri]
    return (torch.linalg.cross(p[:, 1], p[:, 2]) * p[:, 0]).sum() / 6


def face_area(nodes: Tensor, labels, name: str) -> Tensor:
    f = labels.face_names.index(name)
    tri = labels.tri[labels.face_offsets[f] : labels.face_offsets[f + 1]]
    p = nodes[tri]
    return (
        torch.linalg.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]).norm(dim=1).sum() / 2
    )


def curve_length(nodes: Tensor, labels, first: str, second: str) -> Tensor:
    pair = {labels.face_names.index(first), labels.face_names.index(second)}
    curve = next(
        c for c, faces in enumerate(labels.curve_faces.tolist()) if set(faces) == pair
    )
    seg = labels.seg[labels.curve_offsets[curve] : labels.curve_offsets[curve + 1]]
    return (nodes[seg[:, 1]] - nodes[seg[:, 0]]).norm(dim=1).sum()


def measures(prog: CADProgram) -> Tensor:
    """Volume, area of the side face and length of the top circle of a cylinder mesh."""
    out = prog.feature_mesh(resolution=RES)
    nodes, labels = out.vertices[0], out.labels[0]
    return torch.stack(
        [
            volume(nodes, out.faces[0]),
            face_area(nodes, labels, "body/disc"),
            curve_length(nodes, labels, "body/disc", "body/end"),
        ]
    )


def gradients(r: Tensor) -> Tensor:
    """d measures / d r (3,) of a cylinder of radius r."""
    values = measures(cylinder(r))
    return torch.stack(
        [torch.autograd.grad(v, r, retain_graph=True)[0].reshape(()) for v in values]
    )


def test_box_nodes_move_with_their_faces() -> None:
    """Growing the box in x moves the right face by +1/2, the left by -1/2, the rest not: for face, edge and
    corner nodes alike (an edge node of the top and right faces moves only in x)."""
    a = param(1.0)
    out = box(a).feature_mesh(resolution=RES)
    nodes, kind = out.vertices[0], out.labels[0].node_kind
    velocity = node_velocity(nodes, a)
    on_side = (nodes[:, 0].abs() - 0.5).abs() < 1e-6
    expected = torch.zeros_like(velocity)
    expected[:, 0] = torch.where(on_side, 0.5 * nodes[:, 0].sign(), 0.0)
    for k in (SURFACE, CURVE, CORNER):
        mine = kind == k
        assert bool(mine.any())
        assert (velocity[mine] - expected[mine]).abs().max() < 1e-3


def test_cylinder_gradients_match_analytic() -> None:
    grad = gradients(param(0.5))
    height = HEIGHT[1] - HEIGHT[0]
    exact = torch.tensor(
        [2 * math.pi * 0.5 * height, 2 * math.pi * height, 2 * math.pi],
        dtype=grad.dtype,
    )
    assert torch.allclose(grad, exact, rtol=2e-3)


def test_cylinder_gradients_match_finite_differences() -> None:
    """Central differences of remeshed cylinders. Remeshing adds noise of order cell^2 / h: h stays coarse."""
    h = 1e-2
    with torch.no_grad():
        plus = measures(cylinder(param(0.5 + h, grad=False)))
        minus = measures(cylinder(param(0.5 - h, grad=False)))
    fd = (plus - minus) / (2 * h)
    grad = gradients(param(0.5))
    assert torch.allclose(grad, fd, rtol=1e-2)


def test_volume_gradient_matches_octree_dmc() -> None:
    r = param(0.5)
    sharp = torch.autograd.grad(measures(cylinder(r))[0], r)[0]
    r32 = torch.tensor([[0.5]], requires_grad=True)
    dmc = cylinder(r32).mesh(resolution=RES)
    octree = torch.autograd.grad(volume(dmc.vertices[0].double(), dmc.faces[0]), r32)[0]
    assert torch.allclose(sharp.float(), octree, rtol=5e-3)


@pytest.mark.parametrize("make", [two_boxes_cut, blended])
def test_velocity_is_finite_on_cut_and_blend(make) -> None:
    prog = make()
    name = next(iter(prog.params))
    theta = prog.params[name].clone().requires_grad_(True)
    out = prog.with_params(**{name: theta}).feature_mesh(resolution=RES)
    velocity = node_velocity(out.vertices[0], theta)
    assert bool(torch.isfinite(velocity).all()) and bool((velocity != 0).any())


def test_no_grad_without_param_grad() -> None:
    out = box(param(1.0, grad=False)).feature_mesh(resolution=RES)
    assert not out.vertices[0].requires_grad
