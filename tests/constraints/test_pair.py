"""torchcad.constraints.pair.closest_pair against brute force on the scenes in fixtures/pair/: edges, rims, saddles, flat faces.

Each scene has a fixed face a and a moving face b; a sweep moves body b. Brute force samples each face that is not
flat where it shows, SPACING apart, and takes the closest pair of samples (a flat face: the exact distance to its
plane). Its samples all lie where the faces show, so its gap is never below the true gap, and at most about one
SPACING above it. The search must be within that band: not above brute force, not more than SPACING below it.
"""

from pathlib import Path

import pytest
import torch
import yaml

from torchcad.compiler import taps
from torchcad.constraints.face import (
    Face,
    child_signs,
    face,
    near_face,
    node_is_min,
    seed_grid,
    seed_spacing,
    shown_seeds,
    snap,
)
from torchcad.constraints.pair import closest_pair, depth
from torchcad.program import CADProgram

SHAPES = Path(__file__).parent / "fixtures" / "pair"
SPACING = 0.01  # brute force: final sample spacing
SPLIT = 5  # brute force: each cell splits into SPLIT^3 per refinement
FRAMES = 36  # a sweep's frames: frame i is at i / (FRAMES - 1) of the way
SCENES = {  # name: face a (fixed), face b (moving), sweep {param: (first, last)}, frames tested (batched)
    "tube_post": (
        "post/turned_post/post_shape/post_disk",
        "tube/turned_tube/tube_shape/swept/tube_profile/left",
        {"tube_rz": (0.0, 15.0)},
        [0, 17, 22, 35],
    ),  # 17: the start pair is a saddle (symmetry)
    "rod_plate": (
        "plate/turned_plate/plate_shape/top",
        "rod/turned_rod/rod_shape/rod_disk",
        {"rod_rx": (3.0, 35.0)},
        [0, 18, 35],
    ),
    "cone_plate": (
        "plate/turned_plate/plate_shape/top",
        "cone/turned_cone/cone_shape/swept/cone_tilted/cone_profile/right",
        {"cone_rx": (-30.0, 45.0)},
        [0, 18, 35],
    ),
    "crossed_rods": (
        "fixed/turned_fixed/fixed_shape/fixed_disk",
        "slider/turned_slider/slider_shape/slider_disk",
        {"slider_x": (0.0, -0.55), "slider_y": (0.0, 0.99)},
        [0, 18, 35],
    ),
    "arc_plate": (
        "plate/turned_plate/plate_shape/top",
        "arc/turned_arc/spun_arc/arc_shape/swept/arc_profile/right",
        {"arc_spin": (0.0, 360.0)},
        [0, 5, 18],
    ),  # 5: two terms active at a corner
    "hole_rim": (
        "plate/turned_plate/plate_shape/hole/hole_disk",
        "rod/turned_rod/rod_shape/rod_disk",
        {"rod_y": (-0.35, 0.35)},
        [0, 7, 18, 35],
    ),
    "rim_rim": (
        "lower/turned_lower/lower_shape/swept/lower_profile/right",
        "upper/turned_upper/upper_shape/swept/upper_profile/right",
        {"upper_x": (-0.25, 0.25)},
        [0, 18, 35],
    ),
    "corner_hole": (
        "block/turned_block/block_shape/hole/hole_disk",
        "rod/turned_rod/rod_shape/rod_disk",
        {"rod_x": (0.36, 0.66), "rod_y": (0.38, 0.72)},
        [0, 4, 25, 35],
    ),  # 25: a maximum on the far wall
    "torus_plate": (
        "plate/turned_plate/plate_shape/top",
        "torus/turned_torus/torus_shape/swept/torus_ring",
        {"torus_x": (0.6, 1.55)},
        [0, 18, 35],
    ),
    "bumps": (
        "bumps/turned_bumps/bumps_shape/left/left_disk",
        "rod/turned_rod/rod_shape/rod_disk",
        {"rod_x": (-0.45, 0.45)},
        [0, 18, 35],
    ),
}


FAST = {"rod_plate", "hole_rim"}  # CI runs these scenes, the rest are marked slow


def fast_or_slow(name: str):
    return name if name in FAST else pytest.param(name, marks=pytest.mark.slow)


def program(
    name: str, frames: list[int], shift: torch.Tensor | None = None
) -> CADProgram:
    """The scene with one design per frame (batched). shift (B, 3): moves face b's body by it, in the world."""
    config = yaml.safe_load((SHAPES / f"{name}.yaml").read_text())
    _, path_b, sweep, _ = SCENES[name]
    config["bounds"]["batch_size"] = len(frames)
    params = {
        k: torch.full((len(frames), 1), float(v)) for k, v in config["params"].items()
    }
    s = torch.tensor(frames, dtype=torch.float64)[:, None] / (FRAMES - 1)
    params.update({k: (lo + s * (hi - lo)).float() for k, (lo, hi) in sweep.items()})
    if shift is not None:
        body = path_b.split("/")[0]
        for i, axis in enumerate("xyz"):
            params[f"{body}_{axis}"] = (
                params[f"{body}_{axis}"] + shift[:, i : i + 1].float()
            )
    return CADProgram(config, params)


# ---- brute force ----


def samples(f: Face, spacing: float = SPACING) -> torch.Tensor:
    """Points on face f where it shows, about `spacing` apart, in its body's own frame (N, 3).

    The seed grid's points near the face cover it; each refinement keeps the sub-cells whose center is within half a
    sub-cell diagonal of the face, so the kept cells still cover it. Then snapped onto it and kept where it shows.
    """
    grid = seed_grid(f.bounds)
    cell = float(grid[1, 2] - grid[0, 2])
    points = near_face(f.plain_local, grid, f.bounds)[0]
    offsets = (torch.arange(SPLIT, dtype=torch.float64) - (SPLIT - 1) / 2) / SPLIT
    offsets = torch.stack(
        torch.meshgrid(offsets, offsets, offsets, indexing="ij"), -1
    ).reshape(-1, 3)
    while cell > spacing * 1.01:
        points = (points[:, None] + cell * offsets[None]).reshape(-1, 3)
        cell = cell / SPLIT
        with torch.no_grad():
            points = points[f.plain_local(points[None])[0].abs() <= cell * 3**0.5 / 2]
    points = snap(f.plain_local, points[None])[0]
    with torch.no_grad():
        on = f.plain_local(points[None])[0].abs() < 1e-9
    return points[on & (f.margin_local(points[None])[0].detach() <= 1e-7)]


def closest_distance(p: torch.Tensor, q: torch.Tensor) -> float:
    """Smallest distance between the points p (N, 3) and q (M, 3). On CUDA if there is one: the finest scenes take
    minutes on a CPU."""
    if torch.cuda.is_available():
        p, q = p.cuda(), q.cuda()
    best = torch.inf
    for p_chunk in p.split(4096):
        for q_chunk in q.split(65536):  # 2 GB of distances
            best = min(best, float(torch.cdist(p_chunk, q_chunk).min()))
    return best


def brute_gaps(a: Face, b: Face, spacing: float = SPACING) -> torch.Tensor:
    """The closest gap of the sampled faces per design, (B,). A flat face: the exact distance to its plane."""
    if a.kind == "flat":
        a, b = b, a
    local = samples(a, spacing)
    B = a.to_local.matrix.shape[0]
    world_a = a.to_local.inverse().apply(local[None].expand(B, -1, -1))
    if b.kind == "flat":
        with torch.no_grad():
            return b.plain(world_a).abs().amin(-1)
    world_b = b.to_local.inverse().apply(samples(b, spacing)[None].expand(B, -1, -1))
    gaps = [closest_distance(world_a[i], world_b[i]) for i in range(B)]
    return torch.tensor(gaps, dtype=torch.float64)


# ---- tests ----


@pytest.mark.parametrize("name", [fast_or_slow(name) for name in SCENES])
def test_against_brute_force(name):
    path_a, path_b, _, frames = SCENES[name]
    prog = program(name, frames)
    a, b = face(prog, path_a), face(prog, path_b)
    result = closest_pair(a, b)
    gap = (result.p - result.q).norm(dim=-1)
    brute = brute_gaps(a, b)
    assert result.converged.all() and result.feasible.all(), (
        result.converged,
        result.feasible,
    )
    assert (gap <= brute + 1e-6).all(), (gap, brute)  # never above a pair that exists
    assert (gap >= brute - 1.5 * SPACING).all(), (
        gap,
        brute,
    )  # never below the true gap (brute: at most ~SPACING above)
    for f, x in ((a, result.p), (b, result.q)):  # on the face, where it shows
        assert f.plain(x[:, None]).abs().max() < 1e-6
        if f.kind != "flat":
            assert f.margin(x[:, None]).max() < 1e-6


@pytest.mark.slow
def test_saddle_start_escapes():
    """tube_post frame 17: the best seed pair is a saddle (on a symmetry plane); the check moves off it."""
    path_a, path_b, *_ = SCENES["tube_post"]
    prog = program("tube_post", [17])
    a, b = face(prog, path_a), face(prog, path_b)
    result = closest_pair(a, b)
    assert result.escapes[0] >= 1
    assert (
        float((result.p - result.q).norm()) < 0.0545 + 1e-3
    )  # the saddle's gap is 0.0600 (brute: 0.0544)


@pytest.mark.slow
def test_batch_matches_single():
    path_a, path_b, _, frames = SCENES["corner_hole"]
    prog = program("corner_hole", frames)
    batched = closest_pair(face(prog, path_a), face(prog, path_b))
    for i, frame in enumerate(frames):
        one = program("corner_hole", [frame])
        single = closest_pair(face(one, path_a), face(one, path_b))
        assert torch.allclose(batched.p[i], single.p[0], atol=1e-6)
        assert torch.allclose(batched.q[i], single.q[0], atol=1e-6)


def test_seeds_reach_the_face():
    """A hole of radius 10 in a scene 400 wide: the seed grid has a column on the hole's axis, where the circle's field
    has no gradient, so those seeds cannot snap. They must not be used (they started the search off the face)."""
    config = {
        "name": "big_hole",
        "params": {},
        "bounds": {
            "x": [-200, 200],
            "y": [-200, 200],
            "z": [-200, 200],
            "resolution": 32,
            "batch_size": 1,
        },
        "shapes": {
            "plate_box": {"type": "box", "size": [160, 160, 40], "center": [0, 0, -20]},
            "hole_disk": {
                "type": "circle",
                "radius": 10,
                "center": [0, 0],
                "plane": "xy",
            },
            "hole": {
                "type": "extrude",
                "shape": "hole_disk",
                "axis": "z",
                "min": -60,
                "max": 20,
            },
            "plate_shape": {"type": "difference", "shapes": ["plate_box", "hole"]},
            "plate": {"type": "translate", "shape": "plate_shape", "offset": [0, 0, 0]},
            "rod_disk": {
                "type": "circle",
                "radius": 30,
                "center": [0, 0],
                "plane": "yz",
            },
            "rod_shape": {
                "type": "extrude",
                "shape": "rod_disk",
                "axis": "x",
                "min": -50,
                "max": 50,
            },
            "turned_rod": {
                "type": "rotate",
                "shape": "rod_shape",
                "rotation_vector": [0, 0, 10],
            },
            "rod": {"type": "translate", "shape": "turned_rod", "offset": [0, 0, 50]},
        },
        "output": ["plate", "rod"],
    }
    prog = CADProgram(config, {})
    hole, rod = (
        face(prog, "plate/plate_shape/hole/hole_disk"),
        face(prog, "rod/turned_rod/rod_shape/rod_disk"),
    )
    world, use = shown_seeds(hole)
    assert use.any()
    assert hole.plain(world[use][None]).abs().max() <= 1e-5 * seed_spacing(hole.bounds)
    result = closest_pair(hole, rod)
    assert result.converged.all() and result.feasible.all()
    assert float((result.p - result.q).norm()) == pytest.approx(
        20.0, abs=1e-3
    )  # the rod's bottom (z 20) on the rim


# ---- terms ----

TIE = 1e-6  # x seed spacing: a term this close to 0 is a tie
TERMS_SCENES = [
    "hole_rim",
    "corner_hole",
    "rim_rim",
    "arc_plate",
    "bumps",
]  # faces trimmed by min and max nodes


def faces_with_terms(name: str) -> list[Face]:
    a, b, _, frames = SCENES[name]
    prog = program(name, frames)
    return [f for f in (face(prog, a), face(prog, b)) if f.terms()]


@pytest.mark.parametrize("name", [fast_or_slow(name) for name in TERMS_SCENES])
def test_terms_on_the_face(name):
    """On the face where it shows, its own branch is 0: each term is the sibling's value with a sign alone."""
    for f in faces_with_terms(name):
        world, use = shown_seeds(f)
        _, values = f.record(f.to_local.apply(world))
        for term in f.terms():
            alone = term.coefficient * values[term.piece]
            full = alone + term.mine_coefficient * values[term.mine]
            assert ((full - alone).abs()[use] <= 1e-4 * seed_spacing(f.bounds)).all()


@pytest.mark.parametrize("name", [fast_or_slow(name) for name in TERMS_SCENES])
def test_terms_off_the_face(name):
    """Anywhere in the bounds, all terms <= 0 exactly where the face's branch is the max (at a max node) or the min
    (at a min node) of the branches at every node on its path. Near ties (a term within TIE of 0) either is right."""
    for f in faces_with_terms(name):
        local = seed_grid(f.bounds)[None] + 0.0123 * seed_spacing(
            f.bounds
        )  # off the grid's planes of symmetry
        table, values = f.record(local)
        picked = torch.ones_like(values[f.local_path], dtype=torch.bool)
        for node, child in taps.path_nodes(table, f.local_path):
            signs = child_signs(node)
            branches = torch.stack(
                [s * values[c] for c, s in zip(node.children, signs)], dim=-1
            )
            mine = signs[node.children.index(child)] * values[child]
            picked &= torch.where(
                node_is_min(node), mine <= branches.amin(-1), mine >= branches.amax(-1)
            )
        t = torch.stack(
            [
                term.coefficient * values[term.piece]
                + term.mine_coefficient * values[term.mine]
                for term in f.terms()
            ],
            dim=-1,
        )
        clear = (t.abs() > TIE * seed_spacing(f.bounds)).all(-1)
        assert ((t <= 0).all(-1) == picked)[clear].all()


# ---- depth ----

SINK = 0.05  # how far body b sinks into body a, past the touch (along the closest pair)


def brute_depth(a: Face, b: Face, spacing: float = SPACING) -> torch.Tensor:
    """The lowest a.plain of b's samples that a owns, per design (B,): never below the true depth."""
    B = b.to_local.matrix.shape[0]
    world = b.to_local.inverse().apply(samples(b, spacing)[None].expand(B, -1, -1))
    with torch.no_grad():
        plain, t = a.plain_and_terms(world, a.terms())
        return plain.masked_fill(~(t <= 1e-7).all(-1), torch.inf).amin(-1)


@pytest.mark.parametrize("name", [fast_or_slow(name) for name in SCENES])
def test_depth_against_brute_force(name):
    """Body b moves SINK past the touch, into body a: depth finds the deepest point of face b that face a owns.
    (In rim_rim the rims slide past each other in one frame: nothing of b enters what a owns, depth > 0.)"""
    path_a, path_b, _, frames = SCENES[name]
    prog = program(name, frames)
    touch = closest_pair(face(prog, path_a), face(prog, path_b))
    u = touch.q - touch.p
    gap = u.norm(dim=-1, keepdim=True)
    prog = program(name, frames, -(gap + SINK) * u / gap)
    a, b = face(prog, path_a), face(prog, path_b)
    result = depth(a, b)
    with torch.no_grad():
        found = a.plain(result.q[:, None])[:, 0]
    brute = brute_depth(a, b)
    assert result.converged.all() and result.feasible.all(), (
        result.converged,
        result.feasible,
    )
    assert (found <= brute + 1e-6).all(), (
        found,
        brute,
    )  # never above a point that exists
    assert (found >= brute - 1.5 * SPACING).all(), (
        found,
        brute,
    )  # brute: at most ~SPACING above the true depth
