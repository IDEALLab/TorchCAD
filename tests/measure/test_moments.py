"""Tests for torchcad.measure.moments (mass / CG / inertia raw moments).

Classes:
    TestAnalyticValues     — sphere, box, disjoint two-sphere union vs closed form
    TestTransform          — transform-then-measure == measure-then-transform,
                              transform composition
    TestAssemblySum        — union-mesh moments == sum of part moments
    TestGradients          — dV/dr, dI/dr, dCG/dc, cross-batch leakage through
                              sdf_to_mesh(mesher="sparse-dmc") (@pytest.mark.slow)
    TestScaledAndFrames    — .scaled(density), frame-mismatch on __add__
    TestRefConditioning    — far-offset fp32 precision (audit item 3), and a
                              float64 randomized cross-check of the ref-based
                              transform/__add__ formulas against the old
                              raw-origin (ref=0) formulation.
"""

import math

import pytest
import torch

from torchcad.measure.moments import (
    Moments,
    mesh_moments,
    mesh_moments_list,
    mesh_moments_soup,
)
from torchcad.mesh import sdf_to_mesh

DEVICE = "cpu"

# ─── Mesh builders ─────────────────────────────────────────────────────────


def uv_sphere(radius=1.0, center=(0.0, 0.0, 0.0), n_theta=80, n_phi=160):
    """Closed UV-sphere mesh, outward-oriented (CCW winding as seen from outside)."""
    theta = torch.linspace(0, math.pi, n_theta)
    phi = torch.linspace(0, 2 * math.pi, n_phi)
    tt, pp = torch.meshgrid(theta, phi, indexing="ij")
    x = radius * torch.sin(tt) * torch.cos(pp)
    y = radius * torch.sin(tt) * torch.sin(pp)
    z = radius * torch.cos(tt)
    vertices = torch.stack([x, y, z], dim=-1).reshape(-1, 3)
    vertices = vertices + torch.tensor(center, dtype=vertices.dtype)

    idx = torch.arange(n_theta * n_phi).reshape(n_theta, n_phi)
    faces = []
    for i in range(n_theta - 1):
        for j in range(n_phi - 1):
            a, b, c, d = idx[i, j], idx[i, j + 1], idx[i + 1, j], idx[i + 1, j + 1]
            faces.append([a, c, b])
            faces.append([b, c, d])
    faces = torch.tensor(faces, dtype=torch.long)
    return vertices, faces


def box_mesh(size=(1.0, 1.0, 1.0), center=(0.0, 0.0, 0.0)):
    """Axis-aligned box, 12 outward-oriented triangles."""
    sx, sy, sz = size[0] / 2, size[1] / 2, size[2] / 2
    vertices = torch.tensor(
        [
            [-sx, -sy, -sz],
            [sx, -sy, -sz],
            [sx, sy, -sz],
            [-sx, sy, -sz],
            [-sx, -sy, sz],
            [sx, -sy, sz],
            [sx, sy, sz],
            [-sx, sy, sz],
        ]
    ) + torch.tensor(center)
    faces = torch.tensor(
        [
            [0, 2, 1],
            [0, 3, 2],  # z = -sz
            [4, 5, 6],
            [4, 6, 7],  # z = +sz
            [0, 1, 5],
            [0, 5, 4],  # y = -sy
            [3, 7, 6],
            [3, 6, 2],  # y = +sy
            [0, 4, 7],
            [0, 7, 3],  # x = -sx
            [1, 2, 6],
            [1, 6, 5],  # x = +sx
        ],
        dtype=torch.long,
    )
    return vertices, faces


def cat_meshes(parts):
    """Concatenate (vertices, faces) parts into a single disjoint union mesh."""
    all_vertices = []
    all_faces = []
    offset = 0
    for vertices, faces in parts:
        all_vertices.append(vertices)
        all_faces.append(faces + offset)
        offset += vertices.shape[0]
    return torch.cat(all_vertices, dim=0), torch.cat(all_faces, dim=0)


def assert_close(actual: torch.Tensor, expected: torch.Tensor, rtol=1e-4, atol=1e-6):
    """torch.allclose with an assert message showing the max abs diff."""
    assert torch.allclose(actual, expected, rtol=rtol, atol=atol), (
        f"max abs diff {(actual - expected).abs().max().item():.3e}"
    )


def sphere_sdf_batched(r):
    """[B, N, 3] -> [B, N] for a batch of centered spheres, radii r: [B]."""

    def sdf_fn(points):
        return torch.norm(points, dim=-1) - r[:, None]

    return sdf_fn


# ─── TestAnalyticValues ─────────────────────────────────────────────────────


class TestAnalyticValues:
    def test_sphere(self):
        radius = 1.3
        center = (2.0, -1.0, 0.5)
        vertices, faces = uv_sphere(radius, center)
        m = mesh_moments(vertices, faces)

        v_true = 4.0 / 3.0 * math.pi * radius**3
        assert m.V[0].item() == pytest.approx(v_true, rel=2e-3)
        assert m.cg[0].tolist() == pytest.approx(center, abs=1e-3)

        i_true = 2.0 / 5.0 * v_true * radius**2
        inertia = m.inertia_cg[0]
        assert torch.diagonal(inertia).tolist() == pytest.approx(
            [i_true, i_true, i_true], rel=2e-3
        )
        off_diag = inertia - torch.diag(torch.diagonal(inertia))
        assert off_diag.abs().max().item() < 1e-3

    def test_box_exact(self):
        size = (1.0, 2.0, 3.0)
        center = (0.5, -0.5, 1.0)
        vertices, faces = box_mesh(size, center)
        m = mesh_moments(vertices, faces)

        v_true = size[0] * size[1] * size[2]
        assert m.V[0].item() == pytest.approx(v_true, abs=1e-5)
        assert m.cg[0].tolist() == pytest.approx(center, abs=1e-5)

        mass = v_true
        i_true = [
            mass / 12 * (size[1] ** 2 + size[2] ** 2),
            mass / 12 * (size[0] ** 2 + size[2] ** 2),
            mass / 12 * (size[0] ** 2 + size[1] ** 2),
        ]
        inertia = m.inertia_cg[0]
        assert torch.diagonal(inertia).tolist() == pytest.approx(i_true, abs=1e-4)
        off_diag = inertia - torch.diag(torch.diagonal(inertia))
        assert off_diag.abs().max().item() < 1e-5

    def test_disjoint_two_sphere_union(self):
        r1, c1 = 0.6, (-2.0, 0.0, 0.0)
        r2, c2 = 0.9, (3.0, 1.0, -1.0)
        part1 = uv_sphere(r1, c1)
        part2 = uv_sphere(r2, c2)
        vertices, faces = cat_meshes([part1, part2])

        m_union = mesh_moments(vertices, faces)

        v1_true = 4.0 / 3.0 * math.pi * r1**3
        v2_true = 4.0 / 3.0 * math.pi * r2**3
        m1 = torch.tensor(c1) * v1_true
        m2 = torch.tensor(c2) * v2_true

        assert m_union.V[0].item() == pytest.approx(v1_true + v2_true, rel=2e-3)
        assert m_union.M1[0].tolist() == pytest.approx((m1 + m2).tolist(), rel=2e-3)


# ─── TestTransform ──────────────────────────────────────────────────────────


class TestTransform:
    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_transform_commutes_with_mesh_moments(self, seed):
        """mesh_moments(A x + t) == mesh_moments(x).transform(A, t)."""
        torch.manual_seed(seed)
        vertices, faces = box_mesh((1.0, 1.5, 2.0), (0.2, -0.3, 0.1))

        rot_angle = torch.rand(1).item() * 2 * math.pi
        axis = torch.randn(3)
        axis = axis / axis.norm()
        rotation = _axis_angle_rotation(axis, rot_angle)
        scale = torch.diag(0.5 + torch.rand(3))
        A = rotation @ scale
        t = torch.randn(3) * 2.0

        vertices_transformed = vertices @ A.T + t
        m_direct = mesh_moments(vertices_transformed, faces)

        m_local = mesh_moments(vertices, faces)
        m_pushed = m_local.transform(A, t)

        # m_direct and m_pushed generally have DIFFERENT `ref` (m_direct's is
        # the bbox center of the rotated/scaled vertex cloud; m_pushed's is
        # the transformed local bbox center -- these only coincide for
        # translation-only maps). Raw `.S` is only comparable about a common
        # ref, so compare the ref-invariant public views instead.
        assert m_direct.V.item() == pytest.approx(m_pushed.V.item(), rel=1e-4)
        assert_close(m_direct.M1, m_pushed.M1)
        assert_close(m_direct.cg, m_pushed.cg)
        assert_close(m_direct.inertia_cg, m_pushed.inertia_cg, rtol=1e-3, atol=1e-4)

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_transform_composition(self, seed):
        """transform(A2,t2) ∘ transform(A1,t1) == transform(A2@A1, A2@t1+t2)."""
        torch.manual_seed(seed + 100)
        vertices, faces = box_mesh((1.0, 1.0, 1.0))
        m = mesh_moments(vertices, faces)

        A1 = torch.diag(0.5 + torch.rand(3))
        t1 = torch.randn(3)
        A2 = _axis_angle_rotation(
            torch.randn(3) / torch.randn(3).norm(), torch.rand(1).item() * math.pi
        )
        t2 = torch.randn(3)

        m_sequential = m.transform(A1, t1).transform(A2, t2)

        A_combined = A2 @ A1
        t_combined = (A2 @ t1) + t2
        m_combined = m.transform(A_combined, t_combined)

        assert m_sequential.V.item() == pytest.approx(m_combined.V.item(), rel=1e-4)
        assert_close(m_sequential.M1, m_combined.M1)
        assert_close(m_sequential.S, m_combined.S)


def _axis_angle_rotation(axis: torch.Tensor, angle: float) -> torch.Tensor:
    """Rodrigues' rotation formula, axis: [3] unit vector."""
    k = axis / axis.norm()
    kx, ky, kz = k[0], k[1], k[2]
    K = torch.tensor(
        [[0.0, -kz, ky], [kz, 0.0, -kx], [-ky, kx, 0.0]],
    )
    eye = torch.eye(3)
    return eye + math.sin(angle) * K + (1 - math.cos(angle)) * (K @ K)


# ─── TestAssemblySum ─────────────────────────────────────────────────────────


class TestAssemblySum:
    def test_union_mesh_equals_sum_of_parts(self):
        part1 = box_mesh((1.0, 1.0, 1.0), (-3.0, 0.0, 0.0))
        part2 = box_mesh((2.0, 1.0, 0.5), (3.0, 1.0, -1.0))

        m1 = mesh_moments(*part1)
        m2 = mesh_moments(*part2)
        m_sum = m1 + m2

        vertices, faces = cat_meshes([part1, part2])
        m_union = mesh_moments(vertices, faces)

        # m_union's ref (bbox center of the combined mesh) generally differs
        # from m_sum's (the V-weighted mean of the two parts' own refs) --
        # raw `.S` isn't directly comparable; inertia_cg is ref-invariant.
        assert m_union.V.item() == pytest.approx(m_sum.V.item(), abs=1e-5)
        assert_close(m_union.M1, m_sum.M1, rtol=0, atol=1e-5)
        assert_close(m_union.inertia_cg, m_sum.inertia_cg, rtol=1e-4, atol=1e-5)


class TestMeshMomentsSoup:
    """mesh_moments_soup (Phase 3 assembly hot path) vs the per-part loop."""

    def test_soup_matches_per_part_loop(self):
        part1 = box_mesh((1.0, 1.0, 1.0), (-3.0, 0.0, 0.0))
        part2 = uv_sphere(radius=0.7, center=(3.0, 1.0, -1.0), n_theta=20, n_phi=40)
        part3 = box_mesh((2.0, 0.5, 1.5), (0.0, -2.0, 2.0))
        parts = [part1, part2, part3]

        expected = mesh_moments_list(parts, frame="local")

        vertices_list, faces_list, part_ids_list = [], [], []
        offset = 0
        for idx, (v, f) in enumerate(parts):
            vertices_list.append(v)
            faces_list.append(f + offset)
            part_ids_list.append(torch.full((f.shape[0],), idx, dtype=torch.long))
            offset += v.shape[0]

        soup_vertices = torch.cat(vertices_list, dim=0)
        soup_faces = torch.cat(faces_list, dim=0)
        soup_part_ids = torch.cat(part_ids_list, dim=0)

        actual = mesh_moments_soup(
            soup_vertices, soup_faces, soup_part_ids, len(parts), frame="local"
        )

        # mesh_moments_soup's per-part ref (mean of face-corner vertices)
        # differs from mesh_moments_list's per-part ref (bbox min/max
        # center) -- raw `.S` isn't directly comparable; inertia_cg is
        # ref-invariant.
        assert_close(actual.V, expected.V, rtol=1e-4, atol=1e-6)
        assert_close(actual.M1, expected.M1, rtol=1e-4, atol=1e-5)
        assert_close(actual.inertia_cg, expected.inertia_cg, rtol=1e-4, atol=1e-4)

    def test_soup_single_part_matches_mesh_moments(self):
        vertices, faces = uv_sphere(radius=1.1, center=(0.5, 0.0, 0.0))
        part_ids = torch.zeros(faces.shape[0], dtype=torch.long)

        expected = mesh_moments(vertices, faces)
        actual = mesh_moments_soup(vertices, faces, part_ids, 1)

        # Single part: mesh_moments_soup's centroid ref and mesh_moments'
        # bbox-center ref differ in general, but for a symmetric UV-sphere
        # mesh they happen to coincide; keep the comparison ref-invariant
        # anyway for robustness against mesh-generator changes.
        assert_close(actual.V, expected.V, rtol=1e-4, atol=1e-6)
        assert_close(actual.M1, expected.M1, rtol=1e-4, atol=1e-5)
        assert_close(actual.inertia_cg, expected.inertia_cg, rtol=1e-4, atol=1e-4)


# ─── TestGradients ───────────────────────────────────────────────────────────


@pytest.mark.slow
class TestGradients:
    """Gradient checks through the real sdf_to_mesh(mesher='sparse-dmc') pipeline.

    Tolerances (1%) match a prior session's verified script (0.1%/0.25% error);
    left loose here since resolution/bounds differ slightly from that script.
    """

    XYZ_MIN = (-1.0, -1.0, -1.0)
    XYZ_MAX = (1.2, 1.2, 1.2)
    RESOLUTION = 96

    def _batched_moments(self, r):
        sdf_fn = sphere_sdf_batched(r)
        mesh = sdf_to_mesh(
            sdf_fn,
            self.XYZ_MIN,
            self.XYZ_MAX,
            resolution=self.RESOLUTION,
            mesher="sparse-dmc",
            batch_size=r.shape[0],
        )
        return mesh_moments_list(list(zip(mesh.vertices, mesh.faces)))

    def test_dV_dr_and_cross_batch_leakage(self):
        r = torch.tensor([0.40, 0.55], requires_grad=True)
        moments = self._batched_moments(r)

        grad0 = torch.autograd.grad(moments.V[0], r, retain_graph=True)[0]
        analytic0 = 4 * math.pi * r[0].item() ** 2
        assert grad0[0].item() == pytest.approx(analytic0, rel=1e-2)
        assert grad0[1].item() == 0.0, "cross-batch gradient leakage must be exact 0"

        grad1 = torch.autograd.grad(moments.V[1], r)[0]
        analytic1 = 4 * math.pi * r[1].item() ** 2
        assert grad1[1].item() == pytest.approx(analytic1, rel=1e-2)
        assert grad1[0].item() == 0.0, "cross-batch gradient leakage must be exact 0"

    def test_dI_dr(self):
        r = torch.tensor([0.40, 0.55], requires_grad=True)
        moments = self._batched_moments(r)
        inertia = moments.inertia_cg  # density = 1

        ixx0 = inertia[0, 0, 0]
        grad0 = torch.autograd.grad(ixx0, r, retain_graph=True)[0]
        analytic0 = 8.0 / 3.0 * math.pi * r[0].item() ** 4
        assert grad0[0].item() == pytest.approx(analytic0, rel=1e-2)
        assert grad0[1].item() == 0.0

    def test_dCG_dc_identity(self):
        """CG jacobian w.r.t. a translated sphere's center is ~identity."""

        def cg_from_center(center):
            def sdf_fn(points):
                return torch.norm(points - center, dim=-1).reshape(1, -1) - 0.4

            mesh = sdf_to_mesh(
                sdf_fn,
                self.XYZ_MIN,
                self.XYZ_MAX,
                resolution=self.RESOLUTION,
                mesher="sparse-dmc",
                batch_size=1,
            )
            moments = mesh_moments_list(list(zip(mesh.vertices, mesh.faces)))
            return moments.cg[0]

        center = torch.tensor([0.1, -0.05, 0.2], requires_grad=True)
        jacobian = torch.autograd.functional.jacobian(cg_from_center, center)
        assert jacobian.diagonal().tolist() == pytest.approx([1.0, 1.0, 1.0], abs=0.02)
        off_diag = jacobian - torch.diag(jacobian.diagonal())
        assert off_diag.abs().max().item() < 0.02


# ─── TestScaledAndFrames ─────────────────────────────────────────────────────


class TestScaledAndFrames:
    def test_scaled_scalar_density(self):
        vertices, faces = box_mesh((1.0, 2.0, 3.0))
        m = mesh_moments(vertices, faces)
        density = 2.7
        m_scaled = m.scaled(density)

        assert m_scaled.V.item() == pytest.approx(density * m.V.item())
        assert_close(m_scaled.M1, density * m.M1, rtol=1e-5, atol=1e-6)
        assert_close(m_scaled.S, density * m.S, rtol=1e-5, atol=1e-6)
        assert_close(m_scaled.cg, m.cg, rtol=1e-5, atol=1e-6)

    def test_scaled_batched_density(self):
        part1 = box_mesh((1.0, 1.0, 1.0), (-2.0, 0.0, 0.0))
        part2 = box_mesh((1.0, 1.0, 1.0), (2.0, 0.0, 0.0))
        m = mesh_moments_list([part1, part2])
        density = torch.tensor([1.5, 3.0])

        m_scaled = m.scaled(density)
        assert m_scaled.V.tolist() == pytest.approx((density * m.V).tolist())
        assert_close(m_scaled.M1, density.unsqueeze(-1) * m.M1, rtol=1e-5, atol=1e-6)

    def test_add_frame_mismatch_raises(self):
        vertices, faces = box_mesh((1.0, 1.0, 1.0))
        m_local = mesh_moments(vertices, faces, frame="local")
        m_world = mesh_moments(vertices, faces, frame="world")

        with pytest.raises(ValueError, match="frame"):
            m_local + m_world

    def test_add_matching_frame_ok(self):
        vertices, faces = box_mesh((1.0, 1.0, 1.0))
        m1 = mesh_moments(vertices, faces, frame="local")
        m2 = mesh_moments(vertices, faces, frame="local")
        m_sum = m1 + m2
        assert m_sum.frame == "local"
        assert m_sum.V.item() == pytest.approx(2 * m1.V.item())


# ─── TestRefConditioning (audit item 3) ──────────────────────────────────────


class TestRefConditioning:
    """`Moments.ref` fp32-conditioning fix, verified two ways:

    1. A far-offset part (fp32) gets a correct inertia_cg -- the old
       raw-origin representation lost ~2x accuracy at x=1e4 (audit repro).
    2. `.transform`/`.__add__`'s ref-aware formulas, cross-checked in
       float64 against the OLD raw-origin (ref=0) formulas, reproduced
       verbatim here (independent of the library implementation) as ground
       truth.
    """

    def test_far_offset_fp32_inertia_matches_analytic(self):
        """Unit cube translated to x=1e4 (fp32): inertia_cg within 1e-3 rel
        of the analytic box formula. The old raw-origin S lost precision
        catastrophically here (~2x error per the audit repro)."""
        vertices, faces = box_mesh((1.0, 1.0, 1.0), center=(1.0e4, 0.0, 0.0))
        m = mesh_moments(vertices, faces)

        assert m.V.item() == pytest.approx(1.0, rel=1e-4)
        assert m.cg[0].tolist() == pytest.approx([1.0e4, 0.0, 0.0], rel=1e-6)

        i_true = 1.0 / 12.0 * (1.0**2 + 1.0**2)  # mass=1, size=(1,1,1)
        inertia = m.inertia_cg[0]
        assert torch.diagonal(inertia).tolist() == pytest.approx(
            [i_true, i_true, i_true], rel=1e-3
        )
        off_diag = inertia - torch.diag(torch.diagonal(inertia))
        assert off_diag.abs().max().item() < 1e-3 * i_true

    @pytest.mark.parametrize("seed", [0, 1, 2, 3])
    def test_transform_matches_old_raw_origin_formula_float64(self, seed):
        """`.transform()` (ref co-transforms, S has no translation terms),
        followed by `._shift_ref(0)` to express S about the origin again,
        must reproduce the OLD raw-origin transform formula exactly (up to
        float64 rounding). The old formula is reproduced verbatim below,
        independent of moments.py, as ground truth -- NOT derived from the
        new code.
        """
        torch.manual_seed(seed)
        dtype = torch.float64
        V = torch.rand(1, dtype=dtype) + 0.5
        M1 = torch.randn(1, 3, dtype=dtype) * 3.0
        # An arbitrary symmetric matrix (doesn't need to be a physically
        # valid moment tensor -- this is a pure algebraic identity check).
        L = torch.randn(1, 3, 3, dtype=dtype)
        S = torch.einsum("bij,bkj->bik", L, L)
        ref0 = torch.zeros(1, 3, dtype=dtype)
        m = Moments(V=V, M1=M1, S=S, ref=ref0, frame="local")

        A = torch.randn(3, 3, dtype=dtype) + 3.0 * torch.eye(3, dtype=dtype)
        t = torch.randn(3, dtype=dtype) * 5.0

        # New (ref-based) path, shifted back to ref=0 for comparison.
        m_new = m.transform(A, t)
        m_new_origin = m_new._shift_ref(ref0)

        # OLD formula (pre-item-3, S always "about origin"), reproduced here:
        #   V'  = |det A| V
        #   M1' = |det A| (A M1 + t V)
        #   S'  = |det A| (A S Aᵀ + A M1 tᵀ + t M1ᵀ Aᵀ + V t tᵀ)
        det_abs = torch.linalg.det(A).abs()
        AM1 = torch.einsum("ij,bj->bi", A, M1)
        ASAT = torch.einsum("ik,bkl,jl->bij", A, S, A)
        outer_AM1_t = torch.einsum("bi,j->bij", AM1, t)
        V_old = det_abs * V
        M1_old = det_abs * (AM1 + t.unsqueeze(0) * V.unsqueeze(-1))
        Vtt = V.view(-1, 1, 1) * torch.einsum("i,j->ij", t, t).unsqueeze(0)
        S_old = det_abs.view(-1, 1, 1) * (
            ASAT + outer_AM1_t + outer_AM1_t.transpose(-1, -2) + Vtt
        )

        assert torch.allclose(m_new.V, V_old, rtol=1e-10)
        assert torch.allclose(m_new.M1, M1_old, rtol=1e-10)
        assert torch.allclose(m_new_origin.S, S_old, rtol=1e-8, atol=1e-10)

    @pytest.mark.parametrize("seed", [10, 11, 12, 13])
    def test_add_matches_old_raw_origin_sum_float64(self, seed):
        """`__add__`'s V-weighted-ref-shift dance, shifted back to the
        origin, must equal the OLD formula's plain ``S1 + S2`` (which
        implicitly assumed both operands were already about a common
        ref=origin)."""
        torch.manual_seed(seed)
        dtype = torch.float64
        ref0 = torch.zeros(1, 3, dtype=dtype)

        def rand_moments():
            V = torch.rand(1, dtype=dtype) + 0.5
            M1 = torch.randn(1, 3, dtype=dtype)
            L = torch.randn(1, 3, 3, dtype=dtype)
            S = torch.einsum("bij,bkj->bik", L, L)
            return Moments(V=V, M1=M1, S=S, ref=ref0, frame="local")

        m1 = rand_moments()
        m2 = rand_moments()
        m_sum = m1 + m2
        m_sum_origin = m_sum._shift_ref(ref0)

        assert torch.allclose(m_sum.V, m1.V + m2.V, rtol=1e-10)
        assert torch.allclose(m_sum.M1, m1.M1 + m2.M1, rtol=1e-10)
        assert torch.allclose(m_sum_origin.S, m1.S + m2.S, rtol=1e-8, atol=1e-10)

    @pytest.mark.parametrize("seed", [20, 21, 22])
    def test_add_with_nonzero_offset_refs_matches_shifted_raw_sum(self, seed):
        """Two operands with DIFFERENT, nonzero refs (the realistic case --
        each part's own bbox center): __add__'s result, shifted to the
        origin, must still equal the plain sum of each operand's S-about-
        origin (computed independently via the single-point parallel-axis
        formula S_origin = S_ref + V*ref*M1ᵀ/V + ... i.e. via `_shift_ref`
        applied individually before summing -- a different composition path
        than __add__ takes, so agreement is a genuine cross-check)."""
        torch.manual_seed(seed)
        dtype = torch.float64

        def rand_moments(ref_scale):
            V = torch.rand(1, dtype=dtype) + 0.5
            M1 = torch.randn(1, 3, dtype=dtype) * ref_scale
            L = torch.randn(1, 3, 3, dtype=dtype)
            S = torch.einsum("bij,bkj->bik", L, L)
            ref = torch.randn(1, 3, dtype=dtype) * ref_scale
            return Moments(V=V, M1=M1, S=S, ref=ref, frame="local")

        m1 = rand_moments(2.0)
        m2 = rand_moments(3.0)

        ref0 = torch.zeros(1, 3, dtype=dtype)
        s1_origin = m1._shift_ref(ref0).S
        s2_origin = m2._shift_ref(ref0).S

        m_sum = m1 + m2
        m_sum_origin = m_sum._shift_ref(ref0)

        assert torch.allclose(
            m_sum_origin.S, s1_origin + s2_origin, rtol=1e-7, atol=1e-9
        )


# ─── TestConserveMassTransform ──────────────────────────────────────────────
# Audit item 3: `Moments.transform` applied |det A| volume-measure scaling
# to ALL moments, including override-derived MASS moments -- a
# `mass_properties: {mass: 2}` part wrapped in `scale: [2, 3, 4]` reported
# mass 48 instead of the declared 2. Fixed via a `conserve` kwarg
# ("volume" default, "mass" new): mass mode drops the |det A| factor
# entirely (V unchanged, M1' = A M1 + t V, S' = A S Aᵀ).


class TestConserveMassTransform:
    def test_default_is_volume_semantics(self):
        """No `conserve` argument -> identical to the pre-fix behavior."""
        vertices, faces = box_mesh((1.0, 1.0, 1.0))
        m = mesh_moments(vertices, faces)
        A = torch.diag(torch.tensor([2.0, 3.0, 4.0]))
        t = torch.tensor([1.0, 2.0, 3.0])

        m_default = m.transform(A, t)
        m_explicit_volume = m.transform(A, t, conserve="volume")

        assert m_default.V.item() == pytest.approx(m_explicit_volume.V.item())
        assert_close(m_default.M1, m_explicit_volume.M1)
        assert_close(m_default.S, m_explicit_volume.S)
        # |det A| = 24: volume mode scales V by that factor.
        assert m_default.V.item() == pytest.approx(24.0 * m.V.item())

    def test_mass_conserving_nonuniform_scale(self):
        """conserve='mass' under a non-uniform scale: V is UNCHANGED (no
        |det A| factor), cg maps through the affine like any point, and S
        transforms by pure congruence (A S Aᵀ, no det factor)."""
        vertices, faces = box_mesh((1.0, 1.0, 1.0))
        m = mesh_moments(vertices, faces)  # V = 1.0 (unit box)
        A = torch.diag(torch.tensor([2.0, 3.0, 4.0]))  # |det A| = 24
        t = torch.zeros(3)

        m_mass = m.transform(A, t, conserve="mass")

        assert m_mass.V.item() == pytest.approx(m.V.item()), (
            "mass must be conserved (not scaled by |det A|=24)"
        )
        assert_close(m_mass.cg, torch.einsum("ij,bj->bi", A, m.cg) + t)
        # Direct formula check (no det factor): M1' = A M1 + t V.
        expected_M1 = torch.einsum("ij,bj->bi", A, m.M1) + t * m.V.unsqueeze(-1)
        assert_close(m_mass.M1, expected_M1)
        # S' = A S Aᵀ (no det factor).
        expected_S = torch.einsum("ik,bkl,jl->bij", A, m.S, A)
        assert_close(m_mass.S, expected_S)

    def test_mass_conserving_under_rotation_translation_matches_volume(self):
        """|det A| == 1 (pure rotate/translate/mirror-style orthogonal A):
        'mass' and 'volume' modes agree exactly (nothing to conserve
        against)."""
        vertices, faces = box_mesh((1.0, 1.5, 2.0), (0.2, -0.3, 0.1))
        m = mesh_moments(vertices, faces)
        axis = torch.tensor([0.0, 0.0, 1.0])
        A = _axis_angle_rotation(axis, math.pi / 3)
        t = torch.tensor([5.0, -2.0, 1.0])

        m_volume = m.transform(A, t, conserve="volume")
        m_mass = m.transform(A, t, conserve="mass")

        assert m_volume.V.item() == pytest.approx(m_mass.V.item(), rel=1e-5)
        assert_close(m_volume.M1, m_mass.M1)
        assert_close(m_volume.S, m_mass.S)

    def test_invalid_conserve_raises(self):
        vertices, faces = box_mesh((1.0, 1.0, 1.0))
        m = mesh_moments(vertices, faces)
        with pytest.raises(ValueError, match="conserve"):
            m.transform(torch.eye(3), torch.zeros(3), conserve="bogus")
