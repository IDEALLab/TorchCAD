"""Face fields of cst_airfoil_2d (upper, lower, te edges) and cst_wing (upper, lower, te, tip, root faces).

The faces decide ownership (which face is the surface where, as a max, like box and rectangle); the SDF value is
unchanged off the surface. On the surface the SDF returns the largest face field, so its gradient is the unit
normal (the closest-point distance has a zero gradient there).

Run with: python -m pytest tests/aero/test_cst_faces.py -v
"""

import pytest
import torch

from tests.taps_helpers import record
from torchcad.compiler import taps
from torchcad.extralib.aero.cst import (
    _bernstein_coeffs,
    _evaluate_y,
    _make_search_grid,
    cst_parts_varying,
)
from torchcad.program import CADProgram

UPPER = [0.17, 0.16, 0.15, 0.14, 0.13, 0.12, 0.11, 0.10]
LOWER = [-0.12, -0.11, -0.10, -0.09, -0.08, -0.07, -0.06, -0.05]


def _program(te: float = 0.0, symmetric: bool = False) -> CADProgram:
    config = {
        "params": {"te": te, "upper": UPPER, "lower": LOWER},
        "bounds": {
            "x": [-1.5, 0.5],
            "y": [-1.5, 1.5],
            "z": [-0.5, 0.5],
            "resolution": 32,
            "batch_size": 1,
        },
        "shapes": {
            "airfoil": {
                "type": "cst_airfoil_2d",
                "upper_weights": "$upper",
                "lower_weights": "$lower",
                "leading_edge_weight": 0.0,
                "te_thickness": "$te",
                "center": [0.0, 0.0],
                "plane": "xz",
            },
            "prism": {
                "type": "extrude",
                "shape": "airfoil",
                "axis": "y",
                "min": -0.5,
                "max": 0.5,
            },
            "wing": {
                "type": "cst_wing",
                "airfoil": "airfoil",
                "span": 1.2,
                "chord": "0.6 * (1 - 0.5*eta)",
                "centerline_x": "-0.15",
                "centerline_z": "0.0",
                "twist": "-3.0 * eta",
                **({"symmetric": True} if symmetric else {}),
            },
        },
        "output": ["prism", "wing"],
    }
    # float64: YAML literals would be float32
    params = {
        "te": torch.tensor([[te]], dtype=torch.float64),
        "upper": torch.tensor([UPPER], dtype=torch.float64),
        "lower": torch.tensor([LOWER], dtype=torch.float64),
    }
    return CADProgram(config, params)


def _upper_points(n: int = 40) -> tuple[torch.Tensor, torch.Tensor]:
    """Points on the airfoil's upper curve, in the curve frame (t, y) and in the world (x = -t, z = y)."""
    t = torch.linspace(0.05, 0.95, n, dtype=torch.float64)[None]
    y, _ = _evaluate_y(
        t,
        torch.tensor([UPPER], dtype=torch.float64).unsqueeze(-2),
        torch.zeros(1, 1, dtype=torch.float64),
        torch.zeros(1, 1, dtype=torch.float64),
        1.0,
        _bernstein_coeffs("cpu", torch.float64),
    )
    world = torch.stack([-t[0], torch.zeros_like(t[0]), y[0]], dim=-1)
    return torch.stack([t[0], y[0]], dim=-1), world


def test_airfoil_edges_are_faces_and_extrude_to_curved_and_flat():
    prog = _program()
    table, _ = record(prog, torch.zeros(1, 3, dtype=torch.float64), "prism")
    faces = {
        path.split("/")[-1]: node.face
        for path, node in table.nodes.items()
        if node.face
    }
    assert faces == {
        "upper": "free",
        "lower": "free",
        "te": "straight",
        "start": "flat",
        "end": "flat",
    }
    assert taps.face_kind(table, "prism/airfoil/upper") == "freeform"
    assert taps.face_kind(table, "prism/airfoil/te") == "flat"


def test_surface_gradient_is_the_unit_normal():
    """The closest-point distance had |grad| = 0 on the surface; now the largest face field takes over there."""
    prog = _program()
    _, world = _upper_points()
    world = world.clone().requires_grad_(True)
    value = prog.get_shape("prism")(world)
    (gradient,) = torch.autograd.grad(value.sum(), world)
    assert value.abs().max() < 1e-12
    assert torch.allclose(
        gradient.norm(dim=-1), torch.ones(len(world), dtype=torch.float64), atol=1e-9
    )
    assert (gradient[:, 2] > 0).all()  # the upper skin's normal points up


def test_value_off_the_surface_is_sign_times_closest_distance():
    torch.manual_seed(0)
    p_chord = torch.rand(1, 500, dtype=torch.float64) * 1.4 - 0.2
    p_thick = torch.rand(1, 500, dtype=torch.float64) * 0.4 - 0.2
    w_up = torch.tensor(UPPER, dtype=torch.float64).expand(1, 500, 8)
    w_lo = torch.tensor(LOWER, dtype=torch.float64).expand(1, 500, 8)
    zero = torch.zeros(1, 500, 1, dtype=torch.float64)
    binom, grid = (
        _bernstein_coeffs("cpu", torch.float64),
        _make_search_grid(64, "cpu", torch.float64),
    )
    parts = cst_parts_varying(p_chord, p_thick, w_up, w_lo, zero, zero, binom, grid)
    dist = torch.minimum(
        torch.minimum(parts["d_upper"], parts["d_lower"]), parts["d_te"]
    )
    inside = (
        (p_chord >= 0)
        & (p_chord <= 1)
        & (p_thick <= parts["y_upper"])
        & (p_thick >= parts["y_lower"])
    )
    from torchcad.extralib.aero.cst import cst_signed_distance_varying

    value = cst_signed_distance_varying(
        p_chord, p_thick, w_up, w_lo, zero, zero, binom, grid
    )
    # same bits (no point here is on the surface)
    assert torch.equal(value, torch.where(inside, -dist, dist))


def test_upper_owns_its_skin():
    """On the upper skin: its own field is 0, the other edges are below it (the airfoil is their max)."""
    prog = _program()
    _, world = _upper_points()
    table, values = record(prog, world, "prism")
    upper, lower, te = (
        values[f"prism/airfoil/{name}"][0] for name in ("upper", "lower", "te")
    )
    assert upper.abs().max() < 1e-12
    assert (lower < -1e-3).all() and (te < -1e-3).all()
    assert (taps.margin(table, values, "prism/airfoil/upper")[0] < 0).all()


@pytest.mark.parametrize("symmetric", [False, True])
def test_wing_faces(symmetric):
    prog = _program(symmetric=symmetric)
    table, _ = record(prog, torch.zeros(1, 3, dtype=torch.float64), "wing")
    faces = [path.split("/")[-1] for path, node in table.nodes.items() if node.face]
    assert faces == ["upper", "lower", "te", "tip"] + ([] if symmetric else ["root"])


def test_wing_sharp_trailing_edge_is_a_face_pair_edge():
    """te_thickness 0: on the trailing-edge line upper = lower = 0, with normals apart (a wedge, not tangent)."""
    prog = _program()
    # TE at chord 0.6 and 0.3
    root, tip = (
        torch.tensor([-0.6, 0.0, 0.0]),
        torch.tensor([-0.375, 1.2, 0.0]),
    )
    # The TE is twisted (-3 deg at the tip about the quarter chord): find it on each station by a field solve.
    s = torch.linspace(0.1, 0.9, 9, dtype=torch.float64)[:, None]
    x = (root + s * (tip - root)).double()
    for _ in range(20):  # Gauss-Newton onto upper = lower = 0
        x = x.detach().requires_grad_(True)
        _, values = record(prog, x, "wing")
        F = torch.stack([values["wing/upper"][0], values["wing/lower"][0]], dim=-1)
        J = torch.stack(
            [
                torch.autograd.grad(F[:, i].sum(), x, retain_graph=True)[0]
                for i in range(2)
            ],
            dim=1,
        )
        x = (
            x
            - (
                J.transpose(1, 2)
                @ torch.linalg.solve(J @ J.transpose(1, 2), F[..., None])
            )[..., 0]
        )
    assert F.abs().max() < 1e-10
    unit = J / J.norm(dim=-1, keepdim=True)
    assert ((unit[:, 0] * unit[:, 1]).sum(-1) < 0.99).all()  # not tangent
