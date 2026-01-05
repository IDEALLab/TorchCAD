"""Fast CPU tests of torchcad.sharp.labels on hand-built meshes: a gridded cube, a cylinder, unused nodes."""

import math

import torch
from torch import Tensor

from torchcad.sharp import Mesh, check
from torchcad.sharp.labels import Labels, build_labels, compact

DT = torch.float64


def shuffle_segments(seg: Tensor, seed: int) -> Tensor:
    """Segments in random order, each flipped at random: ordering must not rely on the input order."""
    g = torch.Generator().manual_seed(seed)
    seg = seg[torch.randperm(len(seg), generator=g)]
    flip = torch.rand(len(seg), generator=g) < 0.5
    return torch.where(flip[:, None], seg.flip(1), seg)


def cube_mesh(n: int) -> Mesh:
    """The unit cube, an n x n grid per face. Face 2 * axis + side. Curve segments along the 12 edges."""
    ids: dict[tuple[int, int, int], int] = {}
    points: list[list[float]] = []
    kind: list[int] = []
    which: list[list[int]] = []
    for i in range(n + 1):
        for j in range(n + 1):
            for k in range(n + 1):
                c = (i, j, k)
                faces = [2 * a + (c[a] == n) for a in range(3) if c[a] in (0, n)]
                if not faces:
                    continue
                ids[c] = len(points)
                points.append([x / n for x in c])
                kind.append(len(faces) - 1)
                which.append(faces + [-1] * (3 - len(faces)))
    tri, tri_face = [], []
    for axis in range(3):
        u, v = [a for a in range(3) if a != axis]
        for side in (0, n):
            for a in range(n):
                for b in range(n):
                    corner = []
                    for da, db in ((0, 0), (1, 0), (1, 1), (0, 1)):
                        g = [0, 0, 0]
                        g[axis], g[u], g[v] = side, a + da, b + db
                        corner.append(ids[(g[0], g[1], g[2])])
                    tri += [corner[:3], [corner[0], corner[2], corner[3]]]
                    tri_face += [2 * axis + (side == n)] * 2
    seg = []
    for c, i in ids.items():
        for axis in range(3):
            d = list(c)
            d[axis] += 1
            nb = ids.get((d[0], d[1], d[2]))
            if nb is not None and kind[i] >= 1 and kind[nb] >= 1:
                shared = set(which[i]) & set(which[nb]) - {-1}
                if len(shared) == 2:
                    seg.append([i, nb])
    return Mesh(
        points=torch.tensor(points, dtype=DT),
        tri=torch.tensor(tri),
        tri_face=torch.tensor(tri_face),
        seg=shuffle_segments(torch.tensor(seg), 0),
        node_kind=torch.tensor(kind),
        node_which=torch.tensor(which),
        node_slot=torch.zeros(len(points), dtype=torch.long),
    )


def cylinder_mesh(m: int) -> Mesh:
    """A closed cylinder: side face 0, top 1, bottom 2. Rings of m curve nodes at z = 0 and 1, a mid ring, two
    cap centres."""
    angle = torch.arange(m, dtype=DT) * 2 * math.pi / m
    ring = torch.stack([angle.cos(), angle.sin()], 1)

    def at(z: float) -> Tensor:
        return torch.cat([ring, torch.full((m, 1), z, dtype=DT)], 1)

    points = torch.cat(
        [at(0), at(0.5), at(1), torch.tensor([[0, 0, 0], [0, 0, 1.0]], dtype=DT)]
    )
    bottom, mid, top, c_bot, c_top = 0, m, 2 * m, 3 * m, 3 * m + 1
    tri, tri_face = [], []
    for i in range(m):
        j = (i + 1) % m
        for lo, hi in ((bottom, mid), (mid, top)):
            tri += [[lo + i, lo + j, hi + j], [lo + i, hi + j, hi + i]]
            tri_face += [0, 0]
        tri += [[top + i, top + j, c_top], [bottom + j, bottom + i, c_bot]]
        tri_face += [1, 2]
    which = torch.full((3 * m + 2, 3), -1)
    which[bottom : bottom + m, :2] = torch.tensor([0, 2])
    which[top : top + m, :2] = torch.tensor([0, 1])
    which[mid : mid + m, 0] = 0
    which[c_bot, 0], which[c_top, 0] = 2, 1
    kind = (which >= 0).sum(1) - 1
    seg = [[lo + i, lo + (i + 1) % m] for lo in (bottom, top) for i in range(m)]
    return Mesh(
        points=points,
        tri=torch.tensor(tri),
        tri_face=torch.tensor(tri_face),
        seg=shuffle_segments(torch.tensor(seg), 1),
        node_kind=kind,
        node_which=which,
        node_slot=torch.zeros(len(points), dtype=torch.long),
    )


def with_unused(mesh: Mesh, count: int) -> Mesh:
    """The mesh with `count` unused nodes inserted at random places in the numbering."""
    n = len(mesh.points) + count
    g = torch.Generator().manual_seed(2)
    new_ids = torch.randperm(n, generator=g)[: len(mesh.points)].sort().values
    points = torch.rand(n, 3, generator=g, dtype=DT)
    points[new_ids] = mesh.points
    kind = torch.zeros(n, dtype=torch.long)
    kind[new_ids] = mesh.node_kind
    which = torch.full((n, 3), -1)
    which[new_ids] = mesh.node_which
    return Mesh(
        points,
        new_ids[mesh.tri],
        mesh.tri_face,
        new_ids[mesh.seg],
        kind,
        which,
        torch.zeros(n, dtype=torch.long),
    )


def assert_faces(labels: Labels, mesh: Mesh) -> None:
    """Each face slice is exactly that face's triangles, in their input order."""
    for f in range(len(labels.face_names)):
        lo, hi = labels.face_offsets[f : f + 2].tolist()
        assert torch.equal(labels.tri[lo:hi], mesh.tri[mesh.tri_face == f])
    assert int(labels.face_offsets[-1]) == len(mesh.tri)


def assert_curves(labels: Labels, mesh: Mesh) -> None:
    """Each curve is a head-to-tail chain on its two faces; open curves end at stops, closed ones loop."""
    assert len(labels.seg) == len(mesh.seg)
    for k in range(len(labels.curve_offsets) - 1):
        lo, hi = labels.curve_offsets[k : k + 2].tolist()
        seg = labels.seg[lo:hi]
        assert (labels.seg_curve[lo:hi] == k).all()
        assert torch.equal(seg[1:, 0], seg[:-1, 1]), f"curve {k} not ordered"
        nodes = torch.cat([seg[:, 0], seg[-1:, 1]])
        assert bool(labels.curve_closed[k]) == bool(nodes[0] == nodes[-1])
        faces = mesh.node_which[nodes]
        for f in labels.curve_faces[k].tolist():
            assert f >= 0 and (faces == f).any(1).all(), f"curve {k} not on face {f}"


def test_cube_labels() -> None:
    n = 3
    mesh = cube_mesh(n)
    labels = build_labels(mesh, [f"face{f}" for f in range(6)])
    assert check(mesh)["unused"] == 0
    assert_faces(labels, mesh)
    assert_curves(labels, mesh)
    assert len(labels.curve_offsets) - 1 == 12
    assert (labels.curve_offsets.diff() == n).all()
    assert not labels.curve_closed.any()
    assert len(labels.corners) == 8
    assert (mesh.node_kind[labels.corners] == 2).all()
    ends = torch.cat(
        [
            labels.seg[labels.curve_offsets[:-1], 0],
            labels.seg[labels.curve_offsets[1:] - 1, 1],
        ]
    )
    assert (mesh.node_kind[ends] == 2).all()
    pairs = {tuple(p) for p in labels.curve_faces.tolist()}
    assert len(pairs) == 12  # each pair of adjacent faces once
    assert (labels.face_parent == -1).all()


def test_cylinder_labels() -> None:
    mesh = cylinder_mesh(12)
    labels = build_labels(mesh, ["side", "top", "bottom"])
    assert_faces(labels, mesh)
    assert_curves(labels, mesh)
    assert len(labels.curve_offsets) - 1 == 2
    assert labels.curve_closed.all()
    assert len(labels.corners) == 0
    assert sorted(map(tuple, labels.curve_faces.tolist())) == [(0, 1), (0, 2)]


def test_face_parent_and_unlabeled() -> None:
    mesh = cylinder_mesh(6)
    mesh.tri_face[:3] = -1
    labels = build_labels(mesh, ["side", "top", "bottom"], torch.tensor([-1, -1, 0]))
    assert int(labels.face_offsets[0]) == 3
    assert (labels.tri_face[:3] == -1).all()
    assert_faces(labels, mesh)
    assert labels.face_parent.tolist() == [-1, -1, 0]


def test_compact_keeps_geometry() -> None:
    clean = cube_mesh(2)
    mesh = with_unused(clean, 50)
    assert check(mesh)["unused"] == 50
    out, old_to_new = compact(mesh)
    assert check(out)["unused"] == 0
    assert len(out.points) == len(clean.points)
    assert int((old_to_new < 0).sum()) == 50
    assert torch.equal(out.points[out.tri], mesh.points[mesh.tri])
    assert torch.equal(out.points[out.seg], mesh.points[mesh.seg])
    assert torch.equal(out.node_kind, clean.node_kind)
    assert torch.equal(out.node_which, clean.node_which)
    labels = build_labels(out, [f"face{f}" for f in range(6)])
    assert_faces(labels, out)
    assert_curves(labels, out)
