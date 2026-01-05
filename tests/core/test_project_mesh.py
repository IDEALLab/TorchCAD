"""
Tests for project_mesh — lightweight mesh update via SDF projection.

Classes:
    TestProjectMesh — sphere smooth, box sharp, faces unchanged,
                      batched, max_displacement, identity
"""

import torch

from torchcad.mesh import project_mesh, sdf_to_mesh

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def sphere_sdf(radius=0.5):
    """Returns sdf_fn: [B, N, 3] -> [B, N] for a centered sphere."""
    r = radius

    def sdf_fn(points):
        # points: [B, N, 3]
        return torch.norm(points, dim=-1) - r  # [B, N]

    return sdf_fn


def box_sdf(half_size=0.5):
    """Returns sdf_fn: [B, N, 3] -> [B, N] for a centered box."""
    h = half_size

    def sdf_fn(points):
        q = points.abs() - h  # [B, N, 3]
        outside = torch.norm(q.clamp(min=0.0), dim=-1)  # [B, N]
        inside = q.max(dim=-1).values.clamp(max=0.0)  # [B, N]
        return outside + inside

    return sdf_fn


def batched_sphere_sdf(radii):
    """Returns sdf_fn: [B, N, 3] -> [B, N] for B spheres with different radii."""
    r = torch.tensor(radii, dtype=torch.float32)  # [B]

    def sdf_fn(points):
        # points: [B, N, 3]
        d = torch.norm(points, dim=-1)  # [B, N]
        return d - r.unsqueeze(1)  # [B, N]

    return sdf_fn


def _make_mesh(sdf_fn, batch_size=1, resolution=16, bounds=1.5):
    """Helper to create a mesh via skimage."""
    bb = (-bounds, -bounds, -bounds)
    BB = (bounds, bounds, bounds)
    return sdf_to_mesh(
        sdf_fn, bb, BB, resolution, mesher="skimage", batch_size=batch_size
    )


def _make_mesh_unbatched(sdf_fn, resolution=16, bounds=1.5):
    """Helper for unbatched sdf_fn: [N,3]->[1,N] wrapped for skimage."""

    def wrapped(points):
        # skimage passes [N, 3], expects [B, N] or [N]
        return sdf_fn(points.unsqueeze(0))  # [1, N]

    return _make_mesh(wrapped, batch_size=1, resolution=resolution, bounds=bounds)


# ===========================================================================
# TestProjectMesh
# ===========================================================================


class TestProjectMesh:
    """Tests for project_mesh()."""

    def test_smooth_shape_sphere(self):
        """Sphere r=0.5 mesh projected onto sphere r=0.6 — vertices near r=0.6."""
        mesh = _make_mesh_unbatched(sphere_sdf(0.5), resolution=16)
        target_sdf = sphere_sdf(0.6)

        result = project_mesh(mesh, target_sdf)

        # All vertices should be near radius 0.6
        radii = result.vertices[0].norm(dim=-1)
        assert radii.shape[0] > 0
        assert (radii - 0.6).abs().max() < 0.05, (
            f"max error: {(radii - 0.6).abs().max():.4f}"
        )

    def test_sharp_shape_box(self):
        """Box 0.5 mesh projected onto box 0.55 — vertices moved outward."""
        mesh = _make_mesh_unbatched(box_sdf(0.5), resolution=16)
        target_sdf = box_sdf(0.55)

        result = project_mesh(mesh, target_sdf)

        # Vertices should be further from origin on average
        orig_dist = mesh.vertices[0].norm(dim=-1).mean()
        new_dist = result.vertices[0].norm(dim=-1).mean()
        assert new_dist > orig_dist, "Projected vertices should be further out"

        # SDF at projected vertices should be closer to zero
        pts = result.vertices[0].unsqueeze(0)  # [1, V, 3]
        sdf_at_proj = target_sdf(pts)[0]  # [V]
        assert sdf_at_proj.abs().mean() < 0.05

    def test_faces_unchanged(self):
        """Faces should be identical after projection."""
        mesh = _make_mesh_unbatched(sphere_sdf(0.5), resolution=16)
        target_sdf = sphere_sdf(0.6)

        result = project_mesh(mesh, target_sdf)

        assert len(result.faces) == len(mesh.faces)
        for b in range(mesh.batch_size):
            assert torch.equal(result.faces[b], mesh.faces[b])

    def test_batched(self):
        """Batched projection: 3 spheres [0.4, 0.5, 0.6] -> [0.5, 0.6, 0.7]."""
        source_radii = [0.4, 0.5, 0.6]
        target_radii = [0.5, 0.6, 0.7]

        # Build mesh with source radii
        source_sdf = batched_sphere_sdf(source_radii)

        def source_sdf_flat(points):
            # skimage expects [N,3] -> [B, N]
            return source_sdf(points.unsqueeze(0).expand(3, -1, -1))

        mesh = _make_mesh(source_sdf_flat, batch_size=3, resolution=16)

        # Project onto target
        target_sdf = batched_sphere_sdf(target_radii)
        result = project_mesh(mesh, target_sdf)

        assert result.batch_size == 3
        for b, r in enumerate(target_radii):
            radii = result.vertices[b].norm(dim=-1)
            assert (radii - r).abs().max() < 0.06, (
                f"Batch {b}: max error {(radii - r).abs().max():.4f} for target r={r}"
            )

    def test_max_displacement(self):
        """Large SDF delta with small clamp — displacement limited."""
        mesh = _make_mesh_unbatched(sphere_sdf(0.5), resolution=16)
        # Target is much larger — without clamping, displacement would be ~0.5
        target_sdf = sphere_sdf(1.0)

        clamp = 0.05
        result = project_mesh(mesh, target_sdf, max_displacement=clamp)

        # Displacement per vertex should be <= clamp (with small tolerance)
        disp = (result.vertices[0] - mesh.vertices[0]).norm(dim=-1)
        assert disp.max() <= clamp + 1e-5, (
            f"max displacement {disp.max():.4f} > clamp {clamp}"
        )

    def test_identity_projection(self):
        """Projecting onto the same shape — vertices barely move."""
        sdf_fn = sphere_sdf(0.5)
        mesh = _make_mesh_unbatched(sdf_fn, resolution=16)

        result = project_mesh(mesh, sdf_fn)

        disp = (result.vertices[0] - mesh.vertices[0]).norm(dim=-1)
        # Marching cubes vertices are already near the surface, so displacement should be tiny
        assert disp.max() < 0.02, (
            f"max displacement {disp.max():.4f} on identity projection"
        )

    def test_metadata_preserved(self):
        """Backend, bounds, resolution metadata carried through."""
        mesh = _make_mesh_unbatched(sphere_sdf(0.5), resolution=16)
        result = project_mesh(mesh, sphere_sdf(0.6))

        assert result.backend == mesh.backend
        assert result.xyz_min == mesh.xyz_min
        assert result.xyz_max == mesh.xyz_max
        assert result.resolution == mesh.resolution
        assert result.batch_size == mesh.batch_size
