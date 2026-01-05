"""Tests of torchcad.sharp.build: the merge and loop helpers against plain Python references, and a build of a CST
wing whose trailing edge is thinner than a cell (strip, fronts, chains, rows, tips, caps)."""

from collections import defaultdict

import numpy as np
import pytest
import torch

from torchcad.program import CADProgram
from torchcad.sharp import faces as F
from torchcad.sharp.build import build
from torchcad.sharp.curves import Arcs, Samples, clip_spans
from torchcad.sharp.extract import extract
from torchcad.sharp.hole import boundary_loops, far_wedges, find_strip
from torchcad.sharp.mesh import check
from torchcad.sharp.ops import interp
from torchcad.sharp.zips import zip_rows


def zip_chains(
    A: list, sa: list, Bn: list, sb: list, closed: bool, period: float
) -> list:
    """Plain Python reference: the merge of two chains by s, A first on ties."""
    if not A or not Bn:
        return []
    if closed:
        A, sa = [*A, A[0]], [*sa, sa[0] + period]
        Bn, sb = [*Bn, Bn[0]], [*sb, sb[0] + period]
    out, i, j = [], 0, 0
    while i < len(A) - 1 or j < len(Bn) - 1:
        if j == len(Bn) - 1 or (i < len(A) - 1 and sa[i + 1] <= sb[j + 1]):
            out.append((A[i], A[i + 1], Bn[j]))
            i += 1
        else:
            out.append((A[i], Bn[j + 1], Bn[j]))
            j += 1
    return out


def loops_of(edges: list) -> list:
    """Plain Python reference: the boundary walk."""
    nxt = defaultdict(list)
    for a, b in edges:
        nxt[a].append(b)
        nxt[b].append(a)
    used, loops = set(), []

    def walk(start: int, first: int) -> list:
        chain, prev, cur = [start], start, first
        used.add((min(start, first), max(start, first)))
        while True:
            chain.append(cur)
            if len(nxt[cur]) != 2 or cur == start:
                return chain
            nb = next(x for x in nxt[cur] if x != prev)
            key = (min(cur, nb), max(cur, nb))
            if key in used:
                return chain
            used.add(key)
            prev, cur = cur, nb

    for s in list(nxt):
        if len(nxt[s]) != 2:
            for f in nxt[s]:
                if (min(s, f), max(s, f)) not in used:
                    loops.append((walk(s, f), False))
    for s in list(nxt):
        for f in nxt[s]:
            if (min(s, f), max(s, f)) not in used:
                c = walk(s, f)
                loops.append((c[:-1], True) if c[-1] == s else (c, False))
    return loops


def test_zip_rows_is_the_merge() -> None:
    rng = np.random.default_rng(0)
    jobs: list[tuple[list[int], list[float], list[int], list[float], bool, float]] = []
    for k in range(300):
        na, nb = rng.integers(0, 7, size=2)
        sa = np.round(rng.random(na) * 4) / 4  # ties are common
        sb = np.round(rng.random(nb) * 4) / 4
        if k % 3:  # most chains sorted, some not
            sa, sb = np.sort(sa), np.sort(sb)
        a = list(range(1000 * k, 1000 * k + na))
        b = list(range(1000 * k + 500, 1000 * k + 500 + nb))
        jobs.append((a, sa.tolist(), b, sb.tolist(), bool(k % 5 == 0), 1.5))
    expected = [
        t for a, sa, b, sb, c, p in jobs for t in zip_chains(a, sa, b, sb, c, p)
    ]

    def flat(
        chains: list[tuple[list[int], list[float]]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        nodes = [n for c, _ in chains for n in c]
        s = [x for _, sc in chains for x in sc]
        job = [i for i, (c, _) in enumerate(chains) for _ in c]
        return (
            torch.tensor(nodes),
            torch.tensor(s, dtype=torch.float64),
            torch.tensor(job),
        )

    tri, _ = zip_rows(
        *flat([(j[0], j[1]) for j in jobs]),
        *flat([(j[2], j[3]) for j in jobs]),
        torch.tensor([j[4] for j in jobs]),
        torch.tensor([j[5] for j in jobs], dtype=torch.float64),
    )
    assert [tuple(t) for t in tri.tolist()] == expected


def test_boundary_loops_is_the_walk() -> None:
    rng = np.random.default_rng(1)
    for _ in range(200):
        n = int(rng.integers(3, 14))
        # random cycles and paths, some sharing nodes (pinches)
        edges = set()
        for _ in range(int(rng.integers(1, 4))):
            k = int(rng.integers(2, n + 1))
            nodes = rng.choice(n, size=k, replace=False).tolist()
            cycle = bool(rng.integers(0, 2)) and k > 2
            for a, b in zip(nodes, nodes[1:] + (nodes[:1] if cycle else [])):
                edges.add((min(a, b), max(a, b)))
        edge_list = sorted(edges)
        expected = loops_of(edge_list)
        node, loop, closed = boundary_loops(torch.tensor(edge_list), n)
        got = [(node[loop == i].tolist(), bool(closed[i])) for i in range(len(closed))]
        assert got == expected


def test_interp_matches_np_interp() -> None:
    rng = np.random.default_rng(2)
    xp = np.concatenate([[0.0], np.sort(rng.random(9)), [1.0]])
    fp = rng.random((11, 3))
    x = np.concatenate([rng.random(50), xp, [-0.5, 1.5]])
    expected = np.stack([np.interp(x, xp, fp[:, k]) for k in range(3)], 1)
    q = len(x)
    got = interp(
        torch.tensor(x),
        torch.tensor(xp)[None].expand(q, -1).contiguous(),
        torch.tensor(fp)[None].expand(q, -1, -1),
        torch.full((q,), len(xp)),
    )
    np.testing.assert_allclose(got.numpy(), expected, rtol=0, atol=1e-14)


def cst_wing() -> CADProgram:
    """A small tapered CST wing with a cusp trailing edge (te_thickness 0), and the same wing clipped by a box."""
    config = {
        "bounds": {
            "x": [-0.9, 0.5],
            "y": [-0.2, 1.4],
            "z": [-0.4, 0.9],
            "resolution": 64,
            "batch_size": 1,
        },
        "params": {},
        "shapes": {
            "airfoil": {
                "type": "cst_airfoil_2d",
                "upper_weights": [0.17, 0.16, 0.15, 0.14, 0.13, 0.12, 0.11, 0.10],
                "lower_weights": [w / 100 for w in range(-12, -4)],  # -0.12 .. -0.05
                "leading_edge_weight": 0.05,
                "te_thickness": 0.0,
                "center": [0.0, 0.0],
                "plane": "xz",
            },
            "wing": {
                "type": "cst_wing",
                "airfoil": "airfoil",
                "span": 1.2,
                "chord": "0.6 * (1 - eta*0.5)",
                "centerline_x": "-0.15",
                "centerline_z": "0.0",
                "twist": "-3.0 * eta",
            },
            "clip": {"type": "box", "min": [-1.0, 0.1, -0.5], "max": [0.6, 1.0, 0.5]},
            "clipped": {"type": "intersection", "shapes": ["wing", "clip"]},
        },
        "output": ["wing", "clipped"],
    }
    return CADProgram(config, {})


# deliberate invariant: the build batches its field calls per stage (see the build module docstring); more calls
# on this wing mean a stage lost its batching
MAX_BUILD_FIELD_CALLS = 28


@pytest.mark.parametrize("body", ["wing", "clipped"])
def test_build_cst_wing(body: str, monkeypatch: pytest.MonkeyPatch) -> None:
    prog = cst_wing()
    ext = extract(prog, body, 64)
    hole = find_strip(prog, ext, far_wedges(ext)).hole
    assert int(hole.sum()) > 500  # the trailing edge strip
    calls = [0]
    tap_values = F.tap_values

    def counted(*args: object) -> torch.Tensor:
        calls[0] += 1
        return tap_values(*args)  # type: ignore[arg-type]

    monkeypatch.setattr(F, "tap_values", counted)
    mesh = build(prog, ext)
    topo = check(mesh)
    bad = ["open", "nonmanifold", "winding", "segmiss", "degenerate"]
    assert {k: topo[k] for k in bad} == dict.fromkeys(bad, 0)
    assert calls[0] <= MAX_BUILD_FIELD_CALLS
    # every node's faces and kind are consistent: curve nodes have two faces, surface nodes one at most
    two = (mesh.node_which >= 0).sum(1)
    assert bool((two[mesh.node_kind == 1] == 2).all())
    assert bool((two[mesh.node_kind == 0] <= 1).all())


def test_clip_spans_ignores_feet_outside_every_chain() -> None:
    """A foot outside every chain's span must not count for chain 0: here it would move the median past the
    bound node and clip the chain on the side of its real feet."""
    s = torch.arange(11, dtype=torch.float64)  # one chain, s = 0 .. 10
    node = torch.full((11,), -1)
    node[7] = 99  # a bound curve node at s = 7
    samples = Samples(
        torch.zeros(11, 3, dtype=torch.float64),
        torch.zeros(11, dtype=torch.long),
        node,
        node,
    )
    zero = torch.zeros(1, dtype=torch.long)
    arcs = Arcs(
        walk=zero,
        chain_pair=zero,
        first=zero,
        last=torch.tensor([10]),
        sample=torch.arange(11),
        chain=torch.zeros(11, dtype=torch.long),
        pos=samples.pos,
        pair=torch.zeros(11, dtype=torch.long),
        s=s,
    )
    front_s = torch.tensor([5.0, 6.0, 50.0, 60.0, 70.0], dtype=torch.float64)
    lo, hi = clip_spans(
        samples, arcs, front_s, torch.zeros(5, dtype=torch.long), torch.tensor([False])
    )
    # the feet at s = 5, 6 stay inside
    assert (float(lo[0]), float(hi[0])) == (0.0, 7.0)
