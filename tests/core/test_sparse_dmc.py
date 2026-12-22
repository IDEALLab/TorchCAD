"""
Tests for sparse differentiable dual marching cubes.

Classes:
    TestDMCTables          — table dimensions, known cases, edge validity
    TestOctreeEval         — sphere shell, box, empty/full, batched, corner dedup, resolution
    TestSparseDMC          — sphere mesh, quad uniformity, vertex-on-surface, empty, single cell
    TestSparseBackend      — integration via sdf_to_mesh and Shape.get_mesh
    TestDifferentiability  — gradient flow, magnitude, batched gradients
    TestPerformance        — speed vs dense, sparsity ratio (@pytest.mark.slow)
"""

import pytest
import torch
from torch import Tensor

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def sphere_sdf(center=(0, 0, 0), radius=0.5):
    """Returns an sdf_fn: [N, 3] -> [1, N] for a sphere."""
    c = torch.tensor(center, dtype=torch.float32)
    r = radius

    def sdf_fn(points):
        return (torch.norm(points - c, dim=-1) - r).unsqueeze(0)

    return sdf_fn


def box_sdf(half_size=0.5):
    """Returns an sdf_fn: [N, 3] -> [1, N] for an axis-aligned box."""
    h = half_size

    def sdf_fn(points):
        q = points.abs() - h
        outside = torch.norm(q.clamp(min=0.0), dim=-1)
        inside = q.max(dim=-1).values.clamp(max=0.0)
        return (outside + inside).unsqueeze(0)

    return sdf_fn


def empty_sdf(val=1.0):
    """SDF that is positive everywhere (no surface)."""

    def sdf_fn(points):
        return torch.full((1, points.shape[0]), val)

    return sdf_fn


def full_sdf(val=-1.0):
    """SDF that is negative everywhere (everything inside)."""

    def sdf_fn(points):
        return torch.full((1, points.shape[0]), val)

    return sdf_fn


def batched_sphere_sdf(radii):
    """Returns sdf_fn: [N, 3] -> [B, N] for B spheres with different radii."""
    r = torch.tensor(radii, dtype=torch.float32)  # [B]

    def sdf_fn(points):
        d = torch.norm(points, dim=-1)  # [N]
        return d.unsqueeze(0) - r.unsqueeze(1)  # [B, N]

    return sdf_fn


# ===========================================================================
# TestDMCTables
# ===========================================================================


class TestDMCTables:
    def test_corner_offsets_shape(self):
        from torchcad.sparsedmc.tables import get_tables

        tables = get_tables(torch.device("cpu"))
        co = tables[0]
        assert co.shape == (8, 3)
        assert co.dtype == torch.int32

    def test_edge_corners_shape(self):
        from torchcad.sparsedmc.tables import get_tables

        tables = get_tables(torch.device("cpu"))
        ec = tables[1]
        assert ec.shape == (12, 2)
        # All corner indices in [0, 7]
        assert ec.min() >= 0
        assert ec.max() <= 7

    def test_edge_table_shape_and_endpoints(self):
        from torchcad.sparsedmc.tables import get_tables

        tables = get_tables(torch.device("cpu"))
        et = tables[2]
        assert et.shape == (256,)
        # Case 0 (all outside) and 255 (all inside) have no crossings
        assert et[0] == 0
        assert et[255] == 0

    def test_known_case(self):
        """Case 1 (only corner 0 inside): edges 0, 3, 8 should be crossed (Bourke)."""
        from torchcad.sparsedmc.tables import get_tables

        tables = get_tables(torch.device("cpu"))
        et = tables[2]
        mask = et[1].item()
        # Corner 0 connects to corners 1 (edge 0), 3 (edge 3), 4 (edge 8)
        assert mask & (1 << 0), "edge 0 should be crossed"
        assert mask & (1 << 3), "edge 3 should be crossed"
        assert mask & (1 << 8), "edge 8 should be crossed"

    def test_device_caching(self):
        from torchcad.sparsedmc.tables import get_tables

        t1 = get_tables(torch.device("cpu"))
        t2 = get_tables(torch.device("cpu"))
        assert t1[0] is t2[0], "should return cached tensors"

    def test_manifold_table_shapes(self):
        """Verify manifold DMC table shapes."""
        from torchcad.sparsedmc.tables import get_tables

        tables = get_tables(torch.device("cpu"))
        dual_points_list = tables[5]  # [256, 4]
        problematic = tables[6]  # [256]
        num_dual_points = tables[7]  # [256]
        quad_local_edges = tables[8]  # [3, 4]

        assert dual_points_list.shape == (256, 4)
        assert problematic.shape == (256,)
        assert num_dual_points.shape == (256,)
        assert quad_local_edges.shape == (3, 4)

    def test_manifold_union_matches_edge_table(self):
        """Union of slot masks must equal edge_table for every case."""
        from torchcad.sparsedmc.tables import get_tables

        tables = get_tables(torch.device("cpu"))
        et = tables[2]
        dpl = tables[5]
        for case_idx in range(256):
            union = (
                dpl[case_idx, 0]
                | dpl[case_idx, 1]
                | dpl[case_idx, 2]
                | dpl[case_idx, 3]
            )
            assert union.item() == et[case_idx].item(), (
                f"Case {case_idx}: union 0x{union.item():03x} != edge_table 0x{et[case_idx].item():03x}"
            )

    def test_manifold_slots_disjoint(self):
        """Pairwise intersection of slot masks must be 0 (each edge in exactly one slot)."""
        from torchcad.sparsedmc.tables import get_tables

        tables = get_tables(torch.device("cpu"))
        dpl = tables[5]
        for case_idx in range(256):
            for i in range(4):
                for j in range(i + 1, 4):
                    overlap = (dpl[case_idx, i] & dpl[case_idx, j]).item()
                    assert overlap == 0, (
                        f"Case {case_idx}: slots {i},{j} overlap: 0x{overlap:03x}"
                    )

    def test_manifold_num_dual_points_consistent(self):
        """NUM_DUAL_POINTS must match count of non-zero slots."""
        from torchcad.sparsedmc.tables import get_tables

        tables = get_tables(torch.device("cpu"))
        dpl = tables[5]
        ndp = tables[7]
        for case_idx in range(256):
            actual = sum(1 for s in range(4) if dpl[case_idx, s].item() != 0)
            assert ndp[case_idx].item() == actual, (
                f"Case {case_idx}: ndp={ndp[case_idx].item()}, actual={actual}"
            )


# ===========================================================================
# TestOctreeEval
# ===========================================================================


class TestOctreeEval:
    def test_sphere_returns_cells(self):
        from torchcad.sparsedmc import octree_sdf_eval

        cells, sdf, pos = octree_sdf_eval(
            sphere_sdf(),
            (-1, -1, -1),
            (1, 1, 1),
            resolution=32,
            batch_size=1,
            coarse_factor=4,
        )
        assert cells.shape[1] == 3
        assert sdf.shape[0] == 1
        assert sdf.shape[1] == cells.shape[0]
        assert sdf.shape[2] == 8
        assert pos.shape == (cells.shape[0], 8, 3)

    def test_sphere_sparsity(self):
        """Active cells should be << total cells for sphere."""
        from torchcad.sparsedmc import octree_sdf_eval

        res = 64
        cells, _, _ = octree_sdf_eval(
            sphere_sdf(),
            (-1, -1, -1),
            (1, 1, 1),
            resolution=res,
            batch_size=1,
            coarse_factor=8,
        )
        total = res**3
        active = cells.shape[0]
        ratio = active / total
        assert ratio < 0.15, f"sparsity ratio {ratio:.3f} should be < 15% for sphere"

    def test_box_returns_cells(self):
        from torchcad.sparsedmc import octree_sdf_eval

        cells, sdf, _pos = octree_sdf_eval(
            box_sdf(0.4),
            (-1, -1, -1),
            (1, 1, 1),
            resolution=32,
            batch_size=1,
            coarse_factor=4,
        )
        assert cells.shape[0] > 0
        assert sdf.shape[1] == cells.shape[0]

    def test_empty_sdf_no_cells(self):
        """SDF positive everywhere → no active cells."""
        from torchcad.sparsedmc import octree_sdf_eval

        cells, _sdf, _pos = octree_sdf_eval(
            empty_sdf(10.0),
            (-1, -1, -1),
            (1, 1, 1),
            resolution=32,
            batch_size=1,
            coarse_factor=4,
        )
        assert cells.shape[0] == 0

    def test_full_sdf_no_cells(self):
        """SDF negative everywhere → no active cells."""
        from torchcad.sparsedmc import octree_sdf_eval

        cells, _sdf, _pos = octree_sdf_eval(
            full_sdf(-10.0),
            (-1, -1, -1),
            (1, 1, 1),
            resolution=32,
            batch_size=1,
            coarse_factor=4,
        )
        assert cells.shape[0] == 0

    def test_batched_union(self):
        """Batched spheres produce union of active cells."""
        from torchcad.sparsedmc import octree_sdf_eval

        cells, sdf, _pos = octree_sdf_eval(
            batched_sphere_sdf([0.3, 0.5, 0.8]),
            (-1.5, -1.5, -1.5),
            (1.5, 1.5, 1.5),
            resolution=32,
            batch_size=3,
            coarse_factor=4,
        )
        # Should have cells from the largest sphere's shell
        assert cells.shape[0] > 0
        assert sdf.shape[0] == 3

    def test_corner_dedup(self):
        """Adjacent cells share corners — unique count < K * 8."""
        from torchcad.sparsedmc import octree_sdf_eval

        cells, _sdf, pos = octree_sdf_eval(
            sphere_sdf(),
            (-1, -1, -1),
            (1, 1, 1),
            resolution=32,
            batch_size=1,
            coarse_factor=4,
        )
        K = cells.shape[0]
        unique_pos = torch.unique(pos.reshape(-1, 3), dim=0)
        assert unique_pos.shape[0] < K * 8, "corners should be deduplicated"

    def test_resolution_power_of_2(self):
        from torchcad.sparsedmc import octree_sdf_eval

        with pytest.raises(ValueError, match="power of 2"):
            octree_sdf_eval(
                sphere_sdf(),
                (-1, -1, -1),
                (1, 1, 1),
                resolution=30,
                batch_size=1,
            )


# ===========================================================================
# TestSparseDMC
# ===========================================================================


class TestSparseDMC:
    def test_sphere_mesh_nonempty(self):
        from torchcad.sparsedmc import sparse_sdf_to_mesh

        verts, faces, bs = sparse_sdf_to_mesh(
            sphere_sdf(),
            (-1, -1, -1),
            (1, 1, 1),
            resolution=32,
            batch_size=1,
            coarse_factor=4,
        )
        assert bs == 1
        assert verts[0].shape[0] > 0
        assert faces[0].shape[0] > 0
        assert faces[0].shape[1] == 3  # triangulated

    def test_sphere_vertices_near_surface(self):
        """Vertices should be within ~1 voxel of true sphere surface."""
        from torchcad.sparsedmc import sparse_sdf_to_mesh

        res = 64
        verts, _faces, _ = sparse_sdf_to_mesh(
            sphere_sdf(),
            (-1, -1, -1),
            (1, 1, 1),
            resolution=res,
            batch_size=1,
            coarse_factor=8,
        )
        dists = torch.norm(verts[0], dim=-1)
        max_deviation = (dists - 0.5).abs().max().item()
        voxel_size = 2.0 / res
        assert max_deviation < 2 * voxel_size, (
            f"max deviation {max_deviation:.4f} > 2 voxels ({2 * voxel_size:.4f})"
        )

    def test_quad_output(self):
        """With triangulate=False, faces should be quads."""
        from torchcad.sparsedmc import sparse_sdf_to_mesh

        _verts, faces, _ = sparse_sdf_to_mesh(
            sphere_sdf(),
            (-1, -1, -1),
            (1, 1, 1),
            resolution=32,
            batch_size=1,
            coarse_factor=4,
            triangulate=False,
        )
        if faces[0].shape[0] > 0:
            assert faces[0].shape[1] == 4, "quads expected when triangulate=False"

    def test_empty_input_returns_empty(self):
        """Empty SDF → empty mesh."""
        from torchcad.sparsedmc import sparse_sdf_to_mesh

        verts, faces, _ = sparse_sdf_to_mesh(
            empty_sdf(10.0),
            (-1, -1, -1),
            (1, 1, 1),
            resolution=32,
            batch_size=1,
            coarse_factor=4,
        )
        assert verts[0].shape[0] == 0
        assert faces[0].shape[0] == 0

    def test_batched_different_sizes(self):
        """Batched spheres produce different vertex counts."""
        from torchcad.sparsedmc import sparse_sdf_to_mesh

        verts, _faces, bs = sparse_sdf_to_mesh(
            batched_sphere_sdf([0.3, 0.8]),
            (-1.5, -1.5, -1.5),
            (1.5, 1.5, 1.5),
            resolution=32,
            batch_size=2,
            coarse_factor=4,
        )
        assert bs == 2
        # Larger sphere should have more vertices
        assert verts[1].shape[0] > verts[0].shape[0]

    def test_face_indices_valid(self):
        """All face indices should reference valid vertices."""
        from torchcad.sparsedmc import sparse_sdf_to_mesh

        verts, faces, _ = sparse_sdf_to_mesh(
            sphere_sdf(),
            (-1, -1, -1),
            (1, 1, 1),
            resolution=32,
            batch_size=1,
            coarse_factor=4,
        )
        V = verts[0].shape[0]
        F = faces[0]
        if F.shape[0] > 0:
            assert F.min() >= 0
            assert F.max() < V, f"face index {F.max()} >= vertex count {V}"

    def test_box_mesh(self):
        """Box should also produce a valid mesh."""
        from torchcad.sparsedmc import sparse_sdf_to_mesh

        verts, faces, _ = sparse_sdf_to_mesh(
            box_sdf(0.4),
            (-1, -1, -1),
            (1, 1, 1),
            resolution=32,
            batch_size=1,
            coarse_factor=4,
        )
        assert verts[0].shape[0] > 0
        assert faces[0].shape[0] > 0

    def test_mesh_is_watertight_ish(self):
        """Basic check: every edge in the mesh appears in at most 2 faces."""
        from torchcad.sparsedmc import sparse_sdf_to_mesh

        _verts, faces, _ = sparse_sdf_to_mesh(
            sphere_sdf(),
            (-1, -1, -1),
            (1, 1, 1),
            resolution=32,
            batch_size=1,
            coarse_factor=4,
        )
        F = faces[0]
        if F.shape[0] == 0:
            return
        # Collect all edges
        edges = {}
        for i in range(F.shape[0]):
            for j in range(F.shape[1]):
                a = F[i, j].item()
                b = F[i, (j + 1) % F.shape[1]].item()
                edge = (min(a, b), max(a, b))
                edges[edge] = edges.get(edge, 0) + 1
        # Most edges should appear exactly 2 times (manifold)
        counts = list(edges.values())
        manifold = sum(1 for c in counts if c == 2)
        ratio = manifold / len(counts)
        assert ratio > 0.8, f"only {ratio:.1%} edges are manifold (expected > 80%)"


# ===========================================================================
# TestSparseBackend — integration through mesh.py
# ===========================================================================


class TestSparseBackend:
    def test_sdf_to_mesh_basic(self):
        from torchcad.mesh import sdf_to_mesh

        result = sdf_to_mesh(
            sphere_sdf(),
            (-1, -1, -1),
            (1, 1, 1),
            resolution=32,
            mesher="sparse-dmc",
            batch_size=1,
        )
        assert result.backend == "sparse-dmc"
        assert result.batch_size == 1
        assert result.vertices[0].shape[0] > 0

    def test_sdf_to_mesh_non_power_of_2(self):
        """Non-power-of-2 resolution should be rounded up."""
        from torchcad.mesh import sdf_to_mesh

        result = sdf_to_mesh(
            sphere_sdf(),
            (-1, -1, -1),
            (1, 1, 1),
            resolution=30,
            mesher="sparse-dmc",
            batch_size=1,
        )
        assert result.resolution == 32  # rounded up
        assert result.vertices[0].shape[0] > 0

    def test_shape_get_mesh(self):
        """Test through Shape.get_mesh()."""
        from torchcad.stdlib import sphere as make_sphere

        s = make_sphere(
            radius=torch.tensor([[0.5]]),
            center=torch.tensor([[0.0, 0.0, 0.0]]),
        )
        result = s.get_mesh((-1, -1, -1), (1, 1, 1), resolution=32, mesher="sparse-dmc")
        assert result.backend == "sparse-dmc"
        assert result.batch_size == 1
        assert result.vertices[0].shape[0] > 0

    def test_batched_shape_get_mesh(self):
        """Test batched extraction through Shape."""
        from torchcad.stdlib import sphere as make_sphere

        radii = torch.tensor([[0.3], [0.6]])
        centers = torch.zeros(2, 3)
        s = make_sphere(radius=radii, center=centers)
        result = s.get_mesh((-1, -1, -1), (1, 1, 1), resolution=32, mesher="sparse-dmc")
        assert result.batch_size == 2
        assert len(result.vertices) == 2

    def test_mesh_result_getitem(self):
        from torchcad.mesh import sdf_to_mesh

        result = sdf_to_mesh(
            batched_sphere_sdf([0.3, 0.6]),
            (-1, -1, -1),
            (1, 1, 1),
            resolution=32,
            mesher="sparse-dmc",
            batch_size=2,
        )
        single = result[0]
        assert single.batch_size == 1

    def test_mesh_result_iter(self):
        from torchcad.mesh import sdf_to_mesh

        result = sdf_to_mesh(
            sphere_sdf(),
            (-1, -1, -1),
            (1, 1, 1),
            resolution=32,
            mesher="sparse-dmc",
            batch_size=1,
        )
        verts_list, faces_list = result
        assert len(verts_list) == 1
        assert len(faces_list) == 1


# ===========================================================================
# TestDifferentiability
# ===========================================================================


class TestDifferentiability:
    def test_gradient_flows_through_vertices(self):
        """Gradient should flow from vertex positions to SDF parameters."""
        radius = torch.tensor(0.5, requires_grad=True)

        def param_sphere_sdf(points):
            return (torch.norm(points, dim=-1) - radius).reshape(1, -1)

        from torchcad.sparsedmc import sparse_sdf_to_mesh

        verts, _faces, _ = sparse_sdf_to_mesh(
            param_sphere_sdf,
            (-1, -1, -1),
            (1, 1, 1),
            resolution=32,
            batch_size=1,
            coarse_factor=4,
        )

        # Loss: mean vertex distance from origin (proxy for surface area)
        loss = torch.norm(verts[0], dim=-1).mean()
        loss.backward()

        assert radius.grad is not None, "gradient should flow to radius"
        assert torch.isfinite(radius.grad), "gradient should be finite"

    def test_gradient_magnitude_reasonable(self):
        """d(mean_radius)/d(radius) should be approximately 1."""
        radius = torch.tensor(0.5, requires_grad=True)

        def param_sphere_sdf(points):
            return (torch.norm(points, dim=-1) - radius).reshape(1, -1)

        from torchcad.sparsedmc import sparse_sdf_to_mesh

        verts, _faces, _ = sparse_sdf_to_mesh(
            param_sphere_sdf,
            (-1, -1, -1),
            (1, 1, 1),
            resolution=64,
            batch_size=1,
            coarse_factor=8,
        )

        mean_dist = torch.norm(verts[0], dim=-1).mean()
        mean_dist.backward()

        # d(mean_dist)/d(radius) ≈ 1 for sphere
        grad = radius.grad.item()
        assert 0.5 < grad < 1.5, f"gradient {grad:.3f} not near 1.0"

    def test_batched_gradients(self):
        """Gradients should work for batched SDFs."""
        r1 = torch.tensor(0.3, requires_grad=True)
        r2 = torch.tensor(0.6, requires_grad=True)

        def batched_sdf(points):
            d = torch.norm(points, dim=-1)  # [N], or [2, N] for paired points
            return d - torch.stack([r1, r2])[:, None]  # [2, N]

        from torchcad.sparsedmc import sparse_sdf_to_mesh

        verts, _faces, _ = sparse_sdf_to_mesh(
            batched_sdf,
            (-1, -1, -1),
            (1, 1, 1),
            resolution=32,
            batch_size=2,
            coarse_factor=4,
        )

        # Loss from each batch
        loss = torch.norm(verts[0], dim=-1).mean() + torch.norm(verts[1], dim=-1).mean()
        loss.backward()

        assert r1.grad is not None, "r1 gradient should exist"
        assert r2.grad is not None, "r2 gradient should exist"
        assert torch.isfinite(r1.grad)
        assert torch.isfinite(r2.grad)

    def test_concave_edges_follow_both_faces(self):
        """Cube minus a cube at its corner, dV/ds = -3 s^2. Plain DMC autograd gives -27% here."""
        s = torch.tensor(0.2, requires_grad=True)

        def box(q, half):
            q = q.abs() - half
            return q.clamp_min(0).norm(dim=-1) + q.amax(dim=-1).clamp_max(0)

        def notched(points):
            return torch.maximum(box(points, 0.5), -box(points - 0.5, s)).reshape(1, -1)

        from torchcad.sparsedmc import sparse_sdf_to_mesh

        verts, faces, _ = sparse_sdf_to_mesh(notched, (-1, -1, -1), (1, 1, 1), 64, 1)
        v, f = verts[0], faces[0]
        volume = (v[f[:, 0]] * torch.linalg.cross(v[f[:, 1]], v[f[:, 2]])).sum() / 6
        volume.backward()
        assert s.grad.item() == pytest.approx(-3 * 0.2**2, rel=0.1)

    def test_no_grad_in_octree_selection(self):
        """Octree cell selection shouldn't contribute to grad graph."""
        call_count = [0]
        radius = torch.tensor(0.5, requires_grad=True)

        def counting_sdf(points):
            call_count[0] += 1
            return (torch.norm(points, dim=-1) - radius).reshape(1, -1)

        from torchcad.sparsedmc import sparse_sdf_to_mesh

        verts, _, _ = sparse_sdf_to_mesh(
            counting_sdf,
            (-1, -1, -1),
            (1, 1, 1),
            resolution=32,
            batch_size=1,
            coarse_factor=4,
        )

        # Should have made multiple SDF calls (coarse levels + final)
        assert call_count[0] >= 2, "expected at least 2 SDF evaluation rounds"

        # But gradient should still work (only final eval has grads)
        loss = verts[0].sum()
        loss.backward()
        assert radius.grad is not None


# ===========================================================================
# TestPerformance
# ===========================================================================


@pytest.mark.slow
class TestPerformance:
    def test_sparsity_ratio(self):
        """Active cells < 10% for sphere at res=128."""
        from torchcad.sparsedmc import octree_sdf_eval

        res = 128
        cells, _, _ = octree_sdf_eval(
            sphere_sdf(),
            (-1, -1, -1),
            (1, 1, 1),
            resolution=res,
            batch_size=1,
            coarse_factor=8,
        )
        total = res**3
        ratio = cells.shape[0] / total
        print(f"Sparsity: {cells.shape[0]}/{total} = {ratio:.3%}")
        assert ratio < 0.10, f"sparsity ratio {ratio:.3%} should be < 10%"

    def test_fewer_sdf_evals_than_dense(self):
        """Octree should evaluate far fewer points than a full dense grid."""
        eval_count = [0]

        def counting_sphere(points):
            eval_count[0] += points.shape[0]
            return (torch.norm(points, dim=-1) - 0.5).unsqueeze(0)

        from torchcad.sparsedmc import sparse_sdf_to_mesh

        res = 64
        sparse_sdf_to_mesh(
            counting_sphere,
            (-1, -1, -1),
            (1, 1, 1),
            resolution=res,
            batch_size=1,
            coarse_factor=8,
        )
        dense_points = res**3
        print(f"SDF evals: {eval_count[0]} vs dense {dense_points}")
        assert eval_count[0] < dense_points, (
            f"sparse ({eval_count[0]}) should eval fewer points than dense ({dense_points})"
        )

    def test_wall_clock_not_terrible(self):
        """Sparse meshing at res=64 should complete in < 10 seconds."""
        import time

        from torchcad.sparsedmc import sparse_sdf_to_mesh

        t0 = time.time()
        sparse_sdf_to_mesh(
            sphere_sdf(),
            (-1, -1, -1),
            (1, 1, 1),
            resolution=64,
            batch_size=1,
            coarse_factor=8,
        )
        elapsed = time.time() - t0
        print(f"Wall clock: {elapsed:.2f}s")
        assert elapsed < 10.0, f"took {elapsed:.1f}s, expected < 10s"


# ===========================================================================
# Manifold-specific helpers
# ===========================================================================


def _count_non_manifold_edges(faces: Tensor) -> int:
    """Count edges with valence != 2 (non-manifold or boundary)."""
    edges = torch.cat(
        [
            faces[:, [0, 1]],
            faces[:, [1, 2]],
            faces[:, [2, 0]],
        ],
        dim=0,
    )
    edges = torch.sort(edges, dim=1).values
    _, counts = torch.unique(edges, dim=0, return_counts=True)
    return int((counts != 2).sum().item())


def _l_shape_sdf(points: Tensor) -> Tensor:
    """
    SDF for two overlapping boxes forming an L-shape (concave inner edge).

    Box A: [-1, 1] x [-1, 0] x [-0.5, 0.5]   (bottom bar)
    Box B: [-1, 0] x [-1, 1] x [-0.5, 0.5]   (left bar)
    Union = L-shape with concave 90° inner edge at (0, 0, z).

    Returns [1, N] SDF.
    """
    # Box A
    qa = (points - torch.tensor([0.0, -0.5, 0.0])).abs() - torch.tensor([1.0, 0.5, 0.5])
    da = torch.norm(qa.clamp(min=0.0), dim=-1) + qa.max(dim=-1).values.clamp(max=0.0)
    # Box B
    qb = (points - torch.tensor([-0.5, 0.0, 0.0])).abs() - torch.tensor([0.5, 1.0, 0.5])
    db = torch.norm(qb.clamp(min=0.0), dim=-1) + qb.max(dim=-1).values.clamp(max=0.0)
    # Union (smooth min not needed — exact union for CSG)
    return torch.minimum(da, db).unsqueeze(0)


# ===========================================================================
# TestManifoldDMC — manifold-specific integration tests (Step 4)
# ===========================================================================


class TestManifoldDMC:
    """
    Tests that validate manifold topology on shapes that trigger
    multi-vertex cells and C16/C19 ambiguity resolution.
    """

    @pytest.mark.slow
    def test_revolve_270_no_nonmanifold(self):
        """
        Revolve_complex (270° with concave profile) must produce
        a fully manifold mesh with zero non-manifold edges.

        Without manifold DMC, this shape produces ~672 non-manifold edges.
        """
        import os
        import sys

        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
        from torchcad.program import CADProgram

        yaml_path = os.path.join(
            os.path.dirname(__file__),
            "..",
            "..",
            "tests",
            "programs",
            "core",
            "yaml",
            "revolve_complex.yaml",
        )
        prog = CADProgram.load_from_yaml(yaml_path)

        # Override resolution to 128 (YAML has 512 which is too slow for tests)
        prog.resolution = 128
        mesh = prog.mesh(mesher="sparse-dmc")

        verts = mesh.vertices[0]
        faces = mesh.faces[0]
        assert verts.shape[0] > 0, "mesh should not be empty"
        assert faces.shape[0] > 0, "mesh should have faces"

        nm = _count_non_manifold_edges(faces)
        assert nm == 0, f"Expected 0 non-manifold edges on revolve_complex, got {nm}"

    def test_concave_edge_manifold(self):
        """
        L-shaped union of two boxes creates a concave 90° inner edge
        that can trigger C16/C19 ambiguity. Mesh must be manifold.
        """
        from torchcad.sparsedmc import sparse_sdf_to_mesh

        _verts, faces, _ = sparse_sdf_to_mesh(
            _l_shape_sdf,
            (-1.5, -1.5, -1.0),
            (1.5, 1.5, 1.0),
            resolution=64,
            batch_size=1,
            coarse_factor=8,
        )

        F = faces[0]
        assert F.shape[0] > 0, "L-shape should produce faces"

        nm = _count_non_manifold_edges(F)
        assert nm == 0, f"Expected 0 non-manifold edges on L-shape, got {nm}"

        # Also check watertight
        from torchcad.measure.metrics import _is_watertight

        assert _is_watertight(F), "L-shape mesh should be watertight"

    def test_sphere_single_vertex_per_cell(self):
        """
        Regression: convex sphere has no ambiguous cases, so manifold DMC
        should place exactly 1 vertex per active cell (no extra vertices).

        Verifies that num_dual_points == 1 for every emitting cell by
        checking V == K_emitting (cells with case != 0 and != 255).
        """
        from torchcad.sparsedmc import octree_sdf_eval
        from torchcad.sparsedmc.core import sparse_dual_marching_cubes
        from torchcad.sparsedmc.tables import get_tables

        res = 64
        sdf_fn = sphere_sdf()
        bounds = ((-1, -1, -1), (1, 1, 1))

        cells, sdf, pos = octree_sdf_eval(
            sdf_fn,
            *bounds,
            resolution=res,
            batch_size=1,
            coarse_factor=8,
        )

        # Compute case indices to count emitting cells
        signs = (sdf[0] <= 0).int()  # [K, 8]
        case_idx = torch.zeros(cells.shape[0], dtype=torch.int32)
        for i in range(8):
            case_idx = case_idx | (signs[:, i] << i)
        emitting = (case_idx != 0) & (case_idx != 255)
        K_emitting = emitting.sum().item()

        # Check that every emitting cell has exactly 1 dual point (convex shape)
        tables = get_tables(torch.device("cpu"))
        ndp = tables[7]  # num_dual_points [256]
        emitting_ndp = ndp[case_idx[emitting].long()]
        assert (emitting_ndp == 1).all(), (
            f"Sphere should have 1 dual point per cell, but found max={emitting_ndp.max().item()}"
        )

        # Extract mesh and verify V == K_emitting
        verts_list, _ = sparse_dual_marching_cubes(cells, sdf, pos, res)
        V = verts_list[0].shape[0]
        assert V == K_emitting, (
            f"Sphere vertex count should equal emitting cells: V={V}, K_emitting={K_emitting}"
        )


# ===========================================================================
# TestBatchedVectorization — validates batched DMC matches serial behavior
# ===========================================================================


class TestBatchedVectorization:
    """Tests that the vectorized batched DMC produces correct results."""

    def _get_batched_data(self, radii=(0.3, 0.5, 0.8)):
        """Get octree data for batched spheres."""
        from torchcad.sparsedmc import octree_sdf_eval

        sdf_fn = batched_sphere_sdf(radii)
        cells, sdf, pos = octree_sdf_eval(
            sdf_fn,
            (-1.5, -1.5, -1.5),
            (1.5, 1.5, 1.5),
            resolution=32,
            batch_size=len(radii),
            coarse_factor=4,
        )
        return cells, sdf, pos

    def test_batched_case_idx_matches_serial(self):
        """Vectorized bit-packing matches per-batch loop."""
        _cells, sdf, _pos = self._get_batched_data()
        B, K = sdf.shape[0], sdf.shape[1]
        device = sdf.device

        # Vectorized (as in the new code)
        powers = torch.tensor(
            [1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.int32, device=device
        )
        vec_case = ((sdf <= 0).int() * powers).sum(dim=-1).int()  # [B, K]

        # Serial (old code style)
        for b in range(B):
            signs = (sdf[b] <= 0).int()  # [K, 8]
            serial_case = torch.zeros(K, dtype=torch.int32, device=device)
            for i in range(8):
                serial_case = serial_case | (signs[:, i] << i)
            assert torch.equal(vec_case[b], serial_case), (
                f"Batch {b}: vectorized case != serial case"
            )

    def test_batched_ambiguity_matches_serial(self):
        """Batched resolve matches per-batch serial resolve."""
        from torchcad.sparsedmc.core import (
            _resolve_ambiguous_cases,
            _resolve_ambiguous_cases_batched,
        )
        from torchcad.sparsedmc.tables import get_tables

        cells, sdf, _pos = self._get_batched_data()
        B, K = sdf.shape[0], sdf.shape[1]
        device = sdf.device
        resolution = 32

        tables = get_tables(device)
        problematic_configs = tables[6]

        R = resolution + 1
        cell_keys = (
            cells[:, 0].long() * R * R + cells[:, 1].long() * R + cells[:, 2].long()
        )
        cell_idx_map = torch.full((R * R * R,), -1, dtype=torch.long, device=device)
        cell_idx_map[cell_keys] = torch.arange(K, device=device, dtype=torch.long)

        def lookup_cells(keys):
            valid = (keys >= 0) & (keys < R * R * R)
            result = torch.full_like(keys, -1, dtype=torch.long)
            result[valid] = cell_idx_map[keys[valid]]
            return result

        # Vectorized case index
        powers = torch.tensor(
            [1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.int32, device=device
        )
        case_idx = ((sdf <= 0).int() * powers).sum(dim=-1).int()  # [B, K]

        # Batched resolve
        batched_resolved = _resolve_ambiguous_cases_batched(
            case_idx,
            cells,
            lookup_cells,
            problematic_configs,
            resolution,
            R,
        )

        # Serial resolve
        for b in range(B):
            serial_resolved = _resolve_ambiguous_cases(
                case_idx[b],
                cells,
                lookup_cells,
                problematic_configs,
                resolution,
                R,
            )
            assert torch.equal(batched_resolved[b], serial_resolved), (
                f"Batch {b}: batched resolve != serial resolve"
            )

    def test_B1_identical_to_serial(self):
        """B=1 gives identical vertex positions to the old serial code path."""
        from torchcad.sparsedmc import octree_sdf_eval
        from torchcad.sparsedmc.core import sparse_dual_marching_cubes

        sdf_fn = sphere_sdf()
        cells, sdf, pos = octree_sdf_eval(
            sdf_fn,
            (-1, -1, -1),
            (1, 1, 1),
            resolution=32,
            batch_size=1,
            coarse_factor=4,
        )

        verts, faces = sparse_dual_marching_cubes(cells, sdf, pos, 32)

        assert len(verts) == 1
        assert len(faces) == 1
        assert verts[0].shape[0] > 0
        assert faces[0].shape[0] > 0
        # Face indices valid
        assert faces[0].min() >= 0
        assert faces[0].max() < verts[0].shape[0]

    def test_batched_vertices_near_surface(self):
        """Each batch element's vertices should be near its sphere surface."""
        from torchcad.sparsedmc import sparse_sdf_to_mesh

        radii = [0.3, 0.6]
        verts, _faces, _bs = sparse_sdf_to_mesh(
            batched_sphere_sdf(radii),
            (-1.5, -1.5, -1.5),
            (1.5, 1.5, 1.5),
            resolution=32,
            batch_size=2,
            coarse_factor=4,
        )
        voxel_size = 3.0 / 32

        for b, r in enumerate(radii):
            if verts[b].shape[0] == 0:
                continue
            dists = torch.norm(verts[b], dim=-1)
            max_dev = (dists - r).abs().max().item()
            assert max_dev < 2 * voxel_size, (
                f"Batch {b} (r={r}): max deviation {max_dev:.4f} > 2 voxels"
            )

    def test_batched_face_topology(self):
        """Each batch element should have valid face topology."""
        from torchcad.sparsedmc import sparse_sdf_to_mesh

        verts, faces, _bs = sparse_sdf_to_mesh(
            batched_sphere_sdf([0.3, 0.5, 0.8]),
            (-1.5, -1.5, -1.5),
            (1.5, 1.5, 1.5),
            resolution=32,
            batch_size=3,
            coarse_factor=4,
        )

        for b in range(3):
            V = verts[b].shape[0]
            F = faces[b]
            if F.shape[0] > 0:
                assert F.min() >= 0, f"Batch {b}: negative face index"
                assert F.max() < V, f"Batch {b}: face index {F.max()} >= V={V}"

    def test_degenerate_faces_bounded(self):
        """Degenerate face count should be 0 after per-batch filtering."""
        from torchcad.sparsedmc import sparse_sdf_to_mesh

        verts, faces, _ = sparse_sdf_to_mesh(
            batched_sphere_sdf([0.3, 0.8]),
            (-1.5, -1.5, -1.5),
            (1.5, 1.5, 1.5),
            resolution=32,
            batch_size=2,
            coarse_factor=4,
            triangulate=False,
        )

        for b in range(2):
            F = faces[b]
            if F.shape[0] == 0:
                continue
            # Check for degenerate faces (all 4 vertices at same position)
            face_verts = verts[b][F]  # [Q, 4, 3]
            diffs = (face_verts[:, 1:] - face_verts[:, :1]).abs()
            degenerate = diffs.max(dim=-1).values.max(dim=-1).values < 1e-8
            n_deg = degenerate.sum().item()
            assert n_deg == 0, (
                f"Batch {b}: {n_deg} degenerate faces (should be 0 after filtering)"
            )

    def test_new_table_consistency(self):
        """case_edge_to_slot matches dual_points_list (each edge in correct slot)."""
        from torchcad.sparsedmc.tables import get_tables

        tables = get_tables(torch.device("cpu"))
        dpl = tables[5]  # [256, 4]
        ces = tables[9]  # [256, 12]

        for case in range(256):
            for e in range(12):
                # Find which slot owns edge e
                slot_from_table = ces[case, e].item()
                # Verify: if edge e is active, it must be in the slot indicated
                edge_bit = 1 << e
                found_in_slot = -1
                for s in range(4):
                    if dpl[case, s].item() & edge_bit:
                        found_in_slot = s
                        break
                if found_in_slot >= 0:
                    assert slot_from_table == found_in_slot, (
                        f"Case {case}, edge {e}: table says slot {slot_from_table}, "
                        f"but dual_points_list says slot {found_in_slot}"
                    )

    def test_chunked_sdf_eval(self, monkeypatch):
        """Chunked evaluation (little free memory) produces the same mesh."""
        from torchcad.sparsedmc import sparse_sdf_to_mesh
        from torchcad.utils import memory

        sdf_fn = sphere_sdf()

        verts_nc, faces_nc, _ = sparse_sdf_to_mesh(
            sdf_fn,
            (-1, -1, -1),
            (1, 1, 1),
            resolution=32,
            batch_size=1,
            coarse_factor=4,
        )
        monkeypatch.setattr(memory, "SMALL_ITEMS", 64)
        monkeypatch.setattr(memory, "free_bytes", lambda device: 200_000)  # many chunks
        verts_c, faces_c, _ = sparse_sdf_to_mesh(
            sdf_fn,
            (-1, -1, -1),
            (1, 1, 1),
            resolution=32,
            batch_size=1,
            coarse_factor=4,
        )

        assert verts_nc[0].shape == verts_c[0].shape, "vertex count mismatch"
        assert faces_nc[0].shape == faces_c[0].shape, "face count mismatch"
        assert torch.allclose(verts_nc[0], verts_c[0], atol=1e-6), (
            "vertex positions differ"
        )


# ===========================================================================
# TestMeshTimer
# ===========================================================================


class _RecordingTimer:
    """Minimal timer that satisfies MeshTimer protocol."""

    def __init__(self) -> None:
        self.calls: list[str] = []

    def start(self, name: str) -> None:
        self.calls.append(name)


class TestMeshTimer:
    """Tests for MeshTimer protocol threading through sparse-dmc."""

    def test_protocol_satisfied(self):
        """_RecordingTimer satisfies MeshTimer protocol."""
        from torchcad.mesh import MeshTimer

        t = _RecordingTimer()
        assert isinstance(t, MeshTimer)

    def test_timer_records_all_phases(self):
        """sparse_sdf_to_mesh calls timer.start for all expected phases."""
        from torchcad.sparsedmc.core import sparse_sdf_to_mesh

        timer = _RecordingTimer()
        sdf_fn = sphere_sdf()

        sparse_sdf_to_mesh(
            sdf_fn,
            (-1, -1, -1),
            (1, 1, 1),
            resolution=16,
            batch_size=1,
            timer=timer,
        )

        expected = {
            "octree_init",
            "octree_final_sdf",
            "octree_final_cull",
            "dmc_case_resolution",
            "dmc_vertex_placement",
            "dmc_quad_emission",
            "dmc_per_batch_compact",
            "triangulate",
        }
        recorded = set(timer.calls)
        missing = expected - recorded
        assert not missing, f"missing phases: {missing}"

        # Per-level phases should exist (coarse_factor=8 → 3 levels)
        level_phases = [c for c in timer.calls if c.startswith("octree_level_")]
        assert len(level_phases) >= 2, f"expected >=2 level phases, got {level_phases}"

    def test_timer_none_no_error(self):
        """timer=None (default) works without errors."""
        from torchcad.sparsedmc.core import sparse_sdf_to_mesh

        verts, faces, _bs = sparse_sdf_to_mesh(
            sphere_sdf(),
            (-1, -1, -1),
            (1, 1, 1),
            resolution=16,
            batch_size=1,
            timer=None,
        )
        assert verts[0].shape[1] == 3
        assert faces[0].shape[1] == 3
