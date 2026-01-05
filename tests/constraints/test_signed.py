"""torchcad.constraints.pair.signed_gap across the touch: apart, touching and overlapping, against brute force, at scales 0.01..100.

Each scene moves body b along the closest pair's direction, from overlap (b sunk into a) through the touch to apart.
Brute force (test_pair): the closest gap of the sampled faces where b is apart, the lowest a.plain of b's samples that
a owns where b is sunk; near the touch the lower of both. Both are within about the sample spacing of the truth.
"""

import copy

import pytest
import torch
import yaml

from tests.constraints.test_pair import SCENES as PAIR_SCENES
from tests.constraints.test_pair import SHAPES, brute_depth, brute_gaps
from torchcad.constraints.face import face
from torchcad.constraints.pair import closest_pair, signed_gap
from torchcad.program import CADProgram

CONTACT = [
    -0.5,
    -0.2,
    -0.05,
    0.0,
    1e-3,
    0.01,
    0.1,
    0.5,
    1.0,
    2.0,
]  # x h: b's move from the touch, away from a
SCENES = {  # name: face a, face b, brute force spacing at scale 1
    **{
        name: (PAIR_SCENES[name][0], PAIR_SCENES[name][1], 0.01)
        for name in ("rod_plate", "hole_rim", "tube_post", "corner_hole")
    },
    "thin_rod": ("a/a_shape/top", "b/turned_b/b_shape/b_disk", 0.002),
    "fat_rod": ("a/a_shape/top", "b/turned_b/b_shape/b_disk", 0.01),
    "grazing": ("a/a_shape/top", "b/turned_b/b_shape/b_disk", 0.01),
    "tight_tube": ("a/a_shape/swept/profile/left", "b/turned_b/b_shape/b_disk", 0.005),
    "equal_hole": ("a/a_shape/hole/hole_disk", "b/turned_b/b_shape/b_disk", 0.005),
    "small_hole_fat_rod": (
        "a/a_shape/hole/hole_disk",
        "b/turned_b/b_shape/b_disk",
        0.01,
    ),
}
SCALED = [
    "rod_plate",
    "hole_rim",
    "tight_tube",
    "equal_hole",
    "small_hole_fat_rod",
]  # also at scales 0.01 and 100
LENGTH_KEYS = {
    "size",
    "center",
    "radius",
    "min",
    "max",
    "offset",
}  # every length in the scenes


def scaled(value, s: float):
    """Numbers times s, in nested lists; "$param" strings unchanged (the params are scaled)."""
    if isinstance(value, list):
        return [scaled(v, s) for v in value]
    return value * s if isinstance(value, (int, float)) else value


def program(name: str, shift: torch.Tensor, s: float = 1.0) -> CADProgram:
    """The scene scaled by s (lengths; angles unchanged), one design per row of shift (B, 3): body b moved by it."""
    config = copy.deepcopy(yaml.safe_load((SHAPES / f"{name}.yaml").read_text()))
    config["bounds"] = {
        **config["bounds"],
        **{k: scaled(config["bounds"][k], s) for k in "xyz"},
    }
    config["bounds"]["batch_size"] = len(shift)
    for shape in config["shapes"].values():
        shape.update({k: scaled(v, s) for k, v in shape.items() if k in LENGTH_KEYS})
    is_length = lambda k: k[-2:] in ("_x", "_y", "_z")
    params = {
        k: torch.full((len(shift), 1), float(v) * (s if is_length(k) else 1.0))
        for k, v in config["params"].items()
    }
    body = SCENES[name][1].split("/")[0]
    for i, axis in enumerate("xyz"):
        params[f"{body}_{axis}"] = (
            params[f"{body}_{axis}"] + shift[:, i : i + 1].float()
        )
    return CADProgram(config, params)


def across_the_touch(name: str, s: float):
    """The signed gap at each CONTACT move, and brute force's value and noise."""
    path_a, path_b, spacing = SCENES[name]
    prog = program(name, torch.zeros(1, 3), s)
    touch = closest_pair(face(prog, path_a), face(prog, path_b))
    u = (touch.q - touch.p)[0]
    gap = u.norm()
    u = u / gap.clamp_min(1e-12)
    moves = torch.tensor(CONTACT, dtype=torch.float64) * touch.pair.h
    prog = program(name, (moves - gap)[:, None] * u[None], s)
    a, b = face(prog, path_a), face(prog, path_b)
    spacing, noise = spacing * s, 1.5 * spacing * s
    apart, sunk = brute_gaps(a, b, spacing), brute_depth(a, b, spacing)
    truth = torch.where(
        sunk < -noise,
        sunk,
        torch.where(apart > noise, apart, torch.minimum(sunk, apart)),
    )
    return signed_gap(a, b), truth, noise


@pytest.mark.parametrize(
    "name, s",
    [
        (name, 1.0)
        if name == "rod_plate"
        else pytest.param(name, 1.0, marks=pytest.mark.slow)
        for name in SCENES
    ]
    + [
        pytest.param(n, s, marks=pytest.mark.slow)
        for n in SCALED
        for s in (0.01, 100.0)
    ],
)
def test_across_the_touch(name, s):
    gap, truth, noise = across_the_touch(name, s)
    value = gap.value.detach()
    assert ((value - truth).abs() <= noise).all(), (value, truth, noise)
    assert gap.depth[
        : CONTACT.index(0.0) + 1
    ].all()  # sunk and touching: the depth (1e-3 h is on the switch)


@pytest.mark.parametrize("move", [-0.05, 0.1])  # sunk (the depth), apart (|p - q|)
@pytest.mark.parametrize("param", ["rod_z", "rod_rx"])
def test_slope_matches_finite_differences(move, param):
    """The slope of the signed gap (envelope theorem) for a pose param, sunk and apart."""
    path_a, path_b, _ = SCENES["rod_plate"]
    config = yaml.safe_load((SHAPES / "rod_plate.yaml").read_text())
    base = {k: float(v) for k, v in config["params"].items()}
    prog = CADProgram(config, {k: torch.tensor([[v]]) for k, v in base.items()})
    start = closest_pair(face(prog, path_a), face(prog, path_b))
    base["rod_z"] += move - float(
        (start.p - start.q).norm()
    )  # the plate top is flat: z moves the gap as much

    def gap(value):
        params = {k: torch.tensor([[v]]) for k, v in base.items()} | {
            param: value.reshape(1, 1)
        }
        prog = CADProgram(config, params)
        return signed_gap(face(prog, path_a), face(prog, path_b))

    x = torch.tensor(base[param], requires_grad=True)
    g = gap(x)
    (slope,) = torch.autograd.grad(g.value.sum(), x)
    step = 1e-3
    fd = (gap(x.detach() + step).value - gap(x.detach() - step).value).detach() / (
        2 * step
    )
    assert bool(g.depth[0]) == (move < 0)
    assert float(slope) == pytest.approx(float(fd), abs=2e-3, rel=1e-2)
