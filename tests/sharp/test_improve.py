"""Fast CPU tests of torchcad.sharp: helpers, mesh checks, the hand-written Adam, improve on a sphere."""

from dataclasses import replace

import torch
from torch import Tensor

from torchcad.sharp import Config, Mesh, check, improve
from torchcad.sharp.improve import adam_step, energy_grad
from torchcad.sharp.mesh import folded
from torchcad.sharp.ops import (
    cached_normals,
    curve_neighbours,
    edge_table,
    signed_area,
)

DT = torch.float64


class SphereField:
    """The unit sphere as one face: f = |x| - 1, outward gradient x / |x|."""

    cell = 0.12

    def face_value(self, points: Tensor, face: Tensor) -> tuple[Tensor, Tensor]:
        r = points.norm(dim=1, keepdim=True)
        return r[:, 0] - 1, points / r

    def face_grad(self, points: Tensor, face: Tensor, slot: Tensor) -> Tensor:
        return self.face_value(points, face)[1]

    def curve_solve(self, which: Tensor, start: Tensor) -> Tensor:
        assert (which[:, 1] < 0).all(), "the sphere has no curves"
        return start / start.norm(
            dim=1, keepdim=True
        )  # a fused projection: [face, -1, -1]


def octahedron() -> tuple[Tensor, Tensor]:
    p = torch.tensor(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=DT
    )
    t = torch.tensor(
        [
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ]
    )
    return p, t


def subdivide(p: Tensor, t: Tensor) -> tuple[Tensor, Tensor]:
    """1:4 split of every triangle at its edge midpoints."""
    pts, mid, tris = [*p], {}, []
    for tri in t.tolist():
        m = []
        for a, b in zip(tri, tri[1:] + tri[:1], strict=True):
            key = (min(a, b), max(a, b))
            if key not in mid:
                mid[key] = len(pts)
                pts.append((pts[a] + pts[b]) / 2)
            m.append(mid[key])
        (a, b, c), (ab, bc, ca) = tri, m
        tris += [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
    return torch.stack(pts), torch.tensor(tris)


def sphere_mesh(levels: int) -> Mesh:
    """An octahedron subdivided 1:4 `levels` times, nodes on the unit sphere, outward winding."""
    p, t = octahedron()
    for _ in range(levels):
        p, t = subdivide(p, t)
    p = p / p.norm(dim=1, keepdim=True)
    n = len(p)
    return Mesh(
        p,
        t,
        torch.zeros(len(t), dtype=torch.long),
        torch.zeros(0, 2, dtype=torch.long),
        torch.zeros(n, dtype=torch.long),
        torch.full((n, 3), -1),
        torch.zeros(n, dtype=torch.long),
    )


def test_edge_table_and_neighbours() -> None:
    t = torch.tensor([[0, 1, 2], [2, 1, 3]])
    edges, slot = edge_table(t, 4)
    assert edges.tolist() == [[0, 1], [0, 2], [1, 2], [1, 3], [2, 3]]
    assert slot.tolist() == [[0, 2, 1], [2, 3, 4]]
    lo, hi, deg = curve_neighbours(torch.tensor([[0, 1], [1, 2]]), 4)
    assert (
        lo.tolist() == [1, 0, 1, 4]
        and hi.tolist() == [1, 2, 1, -1]
        and deg.tolist() == [1, 2, 1, 0]
    )


def test_signed_area() -> None:
    p = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=DT)
    up = torch.tensor([[0, 0, 1.0]], dtype=DT)
    assert signed_area(p, torch.tensor([[0, 1, 2]]), up).item() == 1.0
    assert signed_area(p, torch.tensor([[0, 2, 1]]), up).item() == -1.0


def test_check_counts() -> None:
    p, t = octahedron()
    n = len(p)
    mesh = Mesh(
        p,
        t,
        torch.zeros(len(t), dtype=torch.long),
        torch.tensor([[0, 2]]),
        torch.zeros(n, dtype=torch.long),
        torch.full((n, 3), -1),
        torch.zeros(n, dtype=torch.long),
    )
    assert set(check(mesh).values()) == {0}
    flipped = t.clone()
    flipped[0] = flipped[0].flip(0)
    assert check(replace(mesh, tri=flipped))["winding"] == 3
    one_off = check(
        Mesh(
            torch.cat([p, p[:1]]),
            t[1:],
            mesh.tri_face[1:],
            torch.tensor([[0, 2]]),
            torch.zeros(n + 1, dtype=torch.long),
            torch.full((n + 1, 3), -1),
            torch.zeros(n + 1, dtype=torch.long),
        )
    )
    assert one_off["open"] == 3 and one_off["unused"] == 1 and one_off["segmiss"] == 0
    assert check(replace(mesh, seg=torch.tensor([[0, 1]])))["segmiss"] == 1


def test_adam_step_matches_torch_optim() -> None:
    gen = torch.Generator().manual_seed(0)
    x0 = torch.randn(50, 3, dtype=DT, generator=gen)
    grads = [torch.randn(50, 3, dtype=DT, generator=gen) for _ in range(20)]
    reference = x0.clone().requires_grad_(True)
    opt = torch.optim.Adam([reference], lr=0.003)
    x, avg, avg_sq = x0.clone(), torch.zeros_like(x0), torch.zeros_like(x0)
    for k, g in enumerate(grads):
        reference.grad = g.clone()
        opt.step()
        x, avg, avg_sq = adam_step(x, g, avg, avg_sq, k + 1, 0.003)
    assert torch.equal(x, reference.detach())


def test_energy_grad_matches_autograd() -> None:
    torch.manual_seed(0)
    x = torch.randn(40, 3, dtype=DT)
    tri = torch.randint(0, 40, (60, 3))
    ref = torch.nn.functional.normalize(torch.randn(60, 3, dtype=DT), dim=1)
    delta = 0.05
    xg = x.clone().requires_grad_(True)
    q = xg[tri]
    e0, e1, e2 = q[:, 1] - q[:, 0], q[:, 2] - q[:, 1], q[:, 0] - q[:, 2]
    A = (torch.linalg.cross(e0, -e2) * ref).sum(1) / 2
    hA = (A + torch.sqrt(A * A + 4 * delta * delta)) / 2
    energy = ((e0 * e0).sum(1) + (e1 * e1).sum(1) + (e2 * e2).sum(1)) / hA
    (want,) = torch.autograd.grad(energy.sum(), xg)
    torch.testing.assert_close(energy_grad(x, tri, ref, delta), want)


def ref_normals(field: SphereField, mesh: Mesh, points: Tensor) -> Tensor:
    """Fresh reference normals of the mesh's triangles at these points."""
    return cached_normals(
        field, points, mesh.tri, mesh.tri_face, mesh.node_slot, None
    ).normal


def test_improve_sphere_unfolds_and_stays_on_surface() -> None:
    field = SphereField()
    mesh = sphere_mesh(2)
    v = 7  # swap two neighbours: the triangles around them fold
    first = mesh.tri[(mesh.tri == v).any(1)][0]
    w = int(first[first != v][0])
    p = mesh.points.clone()
    p[[v, w]] = p[[w, v]]
    mesh = replace(mesh, points=p)
    before = int(folded(mesh, ref_normals(field, mesh, mesh.points)).sum())
    assert before > 0
    out = improve(mesh, field, Config(relax_band=None))
    after = int(folded(out, ref_normals(field, out, out.points)).sum())
    assert after == 0
    assert len(out.tri) > len(mesh.tri)  # edges longer than 2 cells were split
    topo = check(out)
    assert (
        topo["open"]
        == topo["nonmanifold"]
        == topo["winding"]
        == topo["degenerate"]
        == 0
    )
    used = torch.zeros(len(out.points), dtype=torch.bool)
    used[out.tri.reshape(-1)] = True
    assert (out.points[used].norm(dim=1) - 1).abs().max() < 1e-12


class CountingSphere(SphereField):
    """The sphere, recording the size of each face_grad call."""

    def __init__(self) -> None:
        self.sizes: list[int] = []

    def face_grad(self, points: Tensor, face: Tensor, slot: Tensor) -> Tensor:
        self.sizes.append(len(points))
        return super().face_grad(points, face, slot)


def test_cached_normals_refresh_only_moved_triangles() -> None:
    field, mesh = CountingSphere(), sphere_mesh(1)
    cache = cached_normals(
        field, mesh.points, mesh.tri, mesh.tri_face, mesh.node_slot, None
    )
    assert (
        cached_normals(
            field, mesh.points, mesh.tri, mesh.tri_face, mesh.node_slot, cache
        )
        is cache
    )
    p = mesh.points.clone()
    p[0] *= 1.01
    moved = cached_normals(field, p, mesh.tri, mesh.tri_face, mesh.node_slot, cache)
    assert field.sizes == [len(mesh.tri), int((mesh.tri == 0).any(1).sum())]
    assert torch.equal(moved.normal, ref_normals(SphereField(), mesh, p))
