"""Tests for sdf_overlap_integral() — unified keep-out / overlap metric.

Maps to notes/unified_overlap_chomp_plan.md §4. Each test asserts at least one
of: correctness vs analytic oracle, no NaN/Inf (fwd+bwd), monotonicity,
compact support (clear -> exactly 0), certificate never under-reports.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import math

import pytest
import torch

from torchcad.measure.overlap import (
    OverlapIntegralResult,
    _integrand,
    _smooth_max,
    aabb_overlap_volume,
    sdf_overlap_integral,
    sdf_overlap_volume,
)
from torchcad.stdlib.primitives import box, sphere


def _box(size, center, dtype=torch.float64):
    return box(
        size=torch.tensor([size], dtype=dtype),
        center=torch.tensor([center], dtype=dtype),
    )


def _sphere(radius, center, dtype=torch.float64):
    return sphere(
        torch.tensor([[radius]], dtype=dtype),
        torch.tensor([center], dtype=dtype),
    )


def _bounds(lo, hi, dtype=torch.float64):
    return torch.tensor(lo, dtype=dtype), torch.tensor(hi, dtype=dtype)


# ============================================================================
# 4.1 Analytic-oracle correctness
# ============================================================================


class TestAnalyticOracle:
    def test_volume_vs_aabb(self):
        """volume+sum recovers closed-form box-box intersection volume."""
        sa = _box([1.0, 1.0, 1.0], [0.0, 0.0, 0.0])
        sb = _box([1.0, 1.0, 1.0], [0.5, 0.2, 0.0])
        bmin, bmax = _bounds([-1.5, -1.5, -1.5], [1.5, 1.5, 1.5])
        r = sdf_overlap_integral(
            sa,
            sb,
            bmin,
            bmax,
            kind="volume",
            reduce="sum",
            base_res=8,
            levels=5,
            region="bounds",
        )
        expected = aabb_overlap_volume(
            torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float64),
            torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float64),
            torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float64),
            torch.tensor([[0.5, 0.2, 0.0]], dtype=torch.float64),
        )
        assert torch.isclose(r.value, expected, rtol=0.02), (r.value, expected)

    def test_depth_separated_zero(self):
        """Boxes clear by > band -> cost exactly 0, grad 0 (compact support)."""
        c = torch.tensor([[3.0, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
        sa = _box([1.0, 1.0, 1.0], [0.0, 0.0, 0.0])
        sb = box(size=torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float64), center=c)
        bmin, bmax = _bounds([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])
        r = sdf_overlap_integral(
            sa,
            sb,
            bmin,
            bmax,
            kind="depth",
            reduce="mean",
            band=0.05,
            levels=1,
            base_res=16,
            region="bounds",
        )
        assert r.value.item() == 0.0
        g = torch.autograd.grad(r.value.sum(), c, allow_unused=True)[0]
        assert g is None or torch.all(g == 0)

    def test_depth_max_known_penetration(self):
        """Two equal spheres: max penetration depth = r - a (analytic)."""
        r_s, a = 1.0, 0.6  # centers at +-a, distance 2a < 2r -> overlap
        sa = _sphere(r_s, [-a, 0.0, 0.0])
        sb = _sphere(r_s, [a, 0.0, 0.0])
        bmin, bmax = _bounds([-2.0, -2.0, -2.0], [2.0, 2.0, 2.0])
        res = sdf_overlap_integral(
            sa,
            sb,
            bmin,
            bmax,
            kind="depth",
            reduce="max",
            band=0.02,
            levels=5,
            base_res=8,
            lipschitz=1.0,
            smooth_max_tau=1e-4,
            region="bounds",
        )
        true_max = r_s - a
        # value (lower bound) within band+cell_diag below true; certified >= true.
        assert res.value.item() <= true_max + 1e-6
        assert res.value.item() >= true_max - 0.1
        assert (res.value + res.uncertainty).item() >= true_max - 1e-9


# ============================================================================
# 4.2 Symmetry (the §2.1 invariant)
# ============================================================================


class TestSymmetry:
    @pytest.mark.parametrize(
        "a,b",
        [
            # tiny sphere deep in big block, offset boxes
            (
                ("sphere", 0.2, [0.1, 0.0, 0.0]),
                ("box", [2.0, 2.0, 2.0], [0.0, 0.0, 0.0]),
            ),
            (
                ("box", [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]),
                ("box", [1.0, 1.0, 1.0], [0.4, 0.3, 0.1]),
            ),
        ],
    )
    def test_swap_invariant(self, a, b):
        def make(spec):
            if spec[0] == "sphere":
                return _sphere(spec[1], spec[2])
            return _box(spec[1], spec[2])

        sa, sb = make(a), make(b)
        bmin, bmax = _bounds([-1.5, -1.5, -1.5], [1.5, 1.5, 1.5])
        kw = {
            "kind": "depth",
            "reduce": "mean",
            "band": 0.05,
            "levels": 1,
            "base_res": 16,
            "region": "bounds",
        }
        ab = sdf_overlap_integral(sa, sb, bmin, bmax, **kw).value
        ba = sdf_overlap_integral(sb, sa, bmin, bmax, **kw).value
        assert torch.allclose(ab, ba, atol=1e-10), (ab, ba)


# ============================================================================
# 4.3 Reduction semantics
# ============================================================================


class TestReductions:
    def _pair(self):
        sa = _box([1.0, 1.0, 1.0], [0.0, 0.0, 0.0])
        sb = _box([1.0, 1.0, 1.0], [0.5, 0.0, 0.0])
        bmin, bmax = _bounds([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])
        return sa, sb, bmin, bmax

    def test_sum_equals_mean_times_volume(self):
        sa, sb, bmin, bmax = self._pair()
        kw = {
            "kind": "depth",
            "band": 0.05,
            "levels": 1,
            "base_res": 16,
            "region": "bounds",
        }
        s = sdf_overlap_integral(sa, sb, bmin, bmax, reduce="sum", **kw).value
        m = sdf_overlap_integral(sa, sb, bmin, bmax, reduce="mean", **kw).value
        v_region = (bmax - bmin).prod()
        assert torch.isclose(s, m * v_region, rtol=1e-6)

    def test_max_ge_mean(self):
        sa, sb, bmin, bmax = self._pair()
        kw = {
            "kind": "depth",
            "band": 0.05,
            "levels": 4,
            "base_res": 8,
            "region": "bounds",
        }
        mx = sdf_overlap_integral(sa, sb, bmin, bmax, reduce="max", **kw).value
        mn = sdf_overlap_integral(sa, sb, bmin, bmax, reduce="mean", **kw).value
        assert mx.item() >= mn.item()

    def test_volume_mean_warns(self):
        sa, sb, bmin, bmax = self._pair()
        with pytest.warns(UserWarning):
            sdf_overlap_integral(
                sa,
                sb,
                bmin,
                bmax,
                kind="volume",
                reduce="mean",
                levels=1,
                base_res=8,
                region="bounds",
            )

    def test_volume_max_raises(self):
        sa, sb, bmin, bmax = self._pair()
        with pytest.raises(ValueError):
            sdf_overlap_integral(sa, sb, bmin, bmax, kind="volume", reduce="max")

    def test_certificate_never_under_reports(self):
        """KEY: thin overlap between coarse samples -> certified_max >= true_max."""
        r_s, a = 1.0, 0.85  # shallow overlap: true_max = 0.15
        true_max = r_s - a
        sa = _sphere(r_s, [-a, 0.0, 0.0])
        sb = _sphere(r_s, [a, 0.0, 0.0])
        # sweep grid offsets via slightly different bounds so centers miss apex
        for off in [0.0, 0.013, 0.027, 0.041]:
            bmin, bmax = _bounds([-1.5 + off, -1.5, -1.5], [1.5 + off, 1.5, 1.5])
            res = sdf_overlap_integral(
                sa,
                sb,
                bmin,
                bmax,
                kind="depth",
                reduce="max",
                band=0.01,
                levels=2,
                base_res=6,
                lipschitz=1.0,
                smooth_max_tau=1e-4,
                region="bounds",
            )
            certified = (res.value + res.uncertainty).item()
            assert certified >= true_max - 1e-9, (off, certified, true_max)


# ============================================================================
# 4.4 Octree vs fixed-grid
# ============================================================================


class TestOctreeVsGrid:
    def test_depth_mean_octree_matches_dense(self):
        sa = _sphere(0.8, [-0.3, 0.0, 0.0])
        sb = _sphere(0.8, [0.3, 0.0, 0.0])
        bmin, bmax = _bounds([-1.2, -1.2, -1.2], [1.2, 1.2, 1.2])
        dense = sdf_overlap_integral(
            sa,
            sb,
            bmin,
            bmax,
            kind="depth",
            reduce="mean",
            band=0.05,
            levels=1,
            base_res=48,
            region="bounds",
        ).value
        octree = sdf_overlap_integral(
            sa,
            sb,
            bmin,
            bmax,
            kind="depth",
            reduce="mean",
            band=0.05,
            levels=4,
            base_res=6,
            region="bounds",
        ).value
        # tol absorbs O(h^2) midpoint bias on deep curved cells (C4)
        assert torch.isclose(dense, octree, rtol=0.1), (dense, octree)


# ============================================================================
# 4.5 Differentiability
# ============================================================================


class TestDifferentiability:
    def test_gradcheck_depth_mean(self):
        c = torch.tensor([[0.4, 0.1, 0.0]], dtype=torch.float64, requires_grad=True)
        sa = _box([1.0, 1.0, 1.0], [0.0, 0.0, 0.0])
        bmin, bmax = _bounds([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])

        def f(center):
            sb = box(
                size=torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float64), center=center
            )
            return sdf_overlap_integral(
                sa,
                sb,
                bmin,
                bmax,
                kind="depth",
                reduce="mean",
                band=0.1,
                levels=1,
                base_res=8,
                smooth_max_tau=1e-3,
                region="bounds",
            ).value

        assert torch.autograd.gradcheck(f, (c,), atol=1e-5, rtol=1e-3)

    def test_live_grad_when_overlapping(self):
        c = torch.tensor([[0.3, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
        sa = _box([1.0, 1.0, 1.0], [0.0, 0.0, 0.0])
        sb = box(size=torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float64), center=c)
        bmin, bmax = _bounds([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])
        r = sdf_overlap_integral(
            sa,
            sb,
            bmin,
            bmax,
            kind="depth",
            reduce="mean",
            band=0.05,
            levels=1,
            base_res=16,
            region="bounds",
        )
        g = torch.autograd.grad(r.value.sum(), c)[0]
        assert torch.isfinite(g).all()
        assert g.abs().sum() > 0

    def test_deep_penetration_finite(self):
        """Deep overlap: fwd + bwd finite (no saturation->nan, diary 2026-06-22)."""
        c = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
        sa = _box([2.0, 2.0, 2.0], [0.0, 0.0, 0.0])
        sb = box(size=torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float64), center=c)
        bmin, bmax = _bounds([-1.5, -1.5, -1.5], [1.5, 1.5, 1.5])
        r = sdf_overlap_integral(
            sa,
            sb,
            bmin,
            bmax,
            kind="depth",
            reduce="mean",
            band=0.05,
            levels=1,
            base_res=16,
            region="bounds",
        )
        assert torch.isfinite(r.value).all()
        g = torch.autograd.grad(r.value.sum(), c)[0]
        assert torch.isfinite(g).all()

    def test_max_straight_through_grad_finite(self):
        c = torch.tensor([[0.3, 0.0, 0.0]], dtype=torch.float64, requires_grad=True)
        sa = _sphere(1.0, [0.0, 0.0, 0.0])
        sb = sphere(torch.tensor([[1.0]], dtype=torch.float64), center=c)
        bmin, bmax = _bounds([-2.0, -2.0, -2.0], [2.0, 2.0, 2.0])
        r = sdf_overlap_integral(
            sa,
            sb,
            bmin,
            bmax,
            kind="depth",
            reduce="max",
            band=0.05,
            levels=3,
            base_res=6,
            region="bounds",
        )
        g = torch.autograd.grad(r.value.sum(), c)[0]
        assert torch.isfinite(g).all()


# ============================================================================
# 4.6 Batching
# ============================================================================


class TestBatching:
    def test_batch_rows_independent(self):
        # row 0 overlapping, row 1 separated
        sa = box(
            size=torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=torch.float64),
            center=torch.tensor(
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64
            ),
        )
        sb = box(
            size=torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=torch.float64),
            center=torch.tensor(
                [[0.4, 0.0, 0.0], [3.0, 0.0, 0.0]], dtype=torch.float64
            ),
        )
        bmin, bmax = _bounds([-1.5, -1.5, -1.5], [1.5, 1.5, 1.5])
        r = sdf_overlap_integral(
            sa,
            sb,
            bmin,
            bmax,
            kind="depth",
            reduce="mean",
            band=0.05,
            levels=1,
            base_res=16,
            region="bounds",
        )
        assert r.value.shape == (2,)
        assert r.value[0].item() > 0
        assert r.value[1].item() == 0.0

    def test_per_row_aabb_equals_solo(self):
        """region='auto' per-row AABB: each row == its B=1 value (levels=1)."""
        # two different box pairs in one batch
        sa = box(
            size=torch.tensor([[1.0, 1.0, 1.0], [1.4, 1.0, 1.0]], dtype=torch.float64),
            center=torch.tensor(
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64
            ),
        )
        sb = box(
            size=torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=torch.float64),
            center=torch.tensor(
                [[0.5, 0.0, 0.0], [0.7, 0.0, 0.0]], dtype=torch.float64
            ),
        )
        aabb_a = (
            torch.tensor([[-0.5, -0.5, -0.5], [-0.7, -0.5, -0.5]], dtype=torch.float64),
            torch.tensor([[0.5, 0.5, 0.5], [0.7, 0.5, 0.5]], dtype=torch.float64),
        )
        aabb_b = (
            torch.tensor([[0.0, -0.5, -0.5], [0.2, -0.5, -0.5]], dtype=torch.float64),
            torch.tensor([[1.0, 0.5, 0.5], [1.2, 0.5, 0.5]], dtype=torch.float64),
        )
        dummy = torch.zeros(3, dtype=torch.float64)
        batched = sdf_overlap_integral(
            sa,
            sb,
            dummy,
            dummy,
            kind="depth",
            reduce="mean",
            band=0.05,
            levels=1,
            base_res=16,
            region="auto",
            aabb_a=aabb_a,
            aabb_b=aabb_b,
        ).value

        # rebuild solo (B=1) shapes directly and compare per row
        solos = []
        a_specs = [
            ([1.0, 1.0, 1.0], [0.0, 0.0, 0.0]),
            ([1.4, 1.0, 1.0], [0.0, 0.0, 0.0]),
        ]
        b_specs = [
            ([1.0, 1.0, 1.0], [0.5, 0.0, 0.0]),
            ([1.0, 1.0, 1.0], [0.7, 0.0, 0.0]),
        ]
        for i in range(2):
            sai = _box(*a_specs[i])
            sbi = _box(*b_specs[i])
            aa = (aabb_a[0][i : i + 1], aabb_a[1][i : i + 1])
            bb = (aabb_b[0][i : i + 1], aabb_b[1][i : i + 1])
            solo = sdf_overlap_integral(
                sai,
                sbi,
                dummy,
                dummy,
                kind="depth",
                reduce="mean",
                band=0.05,
                levels=1,
                base_res=16,
                region="auto",
                aabb_a=aa,
                aabb_b=bb,
            ).value
            solos.append(solo.item())
        assert abs(batched[0].item() - solos[0]) < 1e-9
        assert abs(batched[1].item() - solos[1]) < 1e-9


# ============================================================================
# 4.7 Edge cases
# ============================================================================


class TestEdgeCases:
    def test_band_nonpositive_raises(self):
        sa = _box([1.0, 1.0, 1.0], [0.0, 0.0, 0.0])
        sb = _box([1.0, 1.0, 1.0], [0.5, 0.0, 0.0])
        bmin, bmax = _bounds([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])
        with pytest.raises(ValueError):
            sdf_overlap_integral(sa, sb, bmin, bmax, band=0.0)
        with pytest.raises(ValueError):
            sdf_overlap_integral(sa, sb, bmin, bmax, band=-0.1)

    def test_invalid_kind_reduce_raise(self):
        sa = _box([1.0, 1.0, 1.0], [0.0, 0.0, 0.0])
        sb = _box([1.0, 1.0, 1.0], [0.5, 0.0, 0.0])
        bmin, bmax = _bounds([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])
        with pytest.raises(ValueError):
            sdf_overlap_integral(sa, sb, bmin, bmax, kind="bogus")
        with pytest.raises(ValueError):
            sdf_overlap_integral(sa, sb, bmin, bmax, reduce="bogus")

    def test_standoff_clear_point(self):
        """standoff shifts the clear threshold.

        For two separated boxes the symmetric depth D = min(d_a, d_b) is maximized
        at the face-to-face midpoint where each surface is gap/2 away, so
        max D = -gap/2. Cost is 0 everywhere iff max(D + s) < -band, i.e.
        s < gap/2 - band; cost > 0 once s >= gap/2 - band.
        """
        gap = 0.2  # surface separation -> max D = -0.1
        band = 0.05
        sa = _box([1.0, 1.0, 1.0], [0.0, 0.0, 0.0])
        sb = _box([1.0, 1.0, 1.0], [1.0 + gap, 0.0, 0.0])  # faces at 0.5 and 0.5+gap
        bmin, bmax = _bounds([-1.0, -1.0, -1.0], [2.0, 1.0, 1.0])
        # standoff 0: gap/2=0.1 > band=0.05 -> clear -> exactly 0
        r_clear = sdf_overlap_integral(
            sa,
            sb,
            bmin,
            bmax,
            kind="depth",
            reduce="sum",
            band=band,
            standoff=0.0,
            levels=1,
            base_res=24,
            region="bounds",
        ).value
        assert r_clear.item() == 0.0
        # standoff = gap: max z = -0.1 + 0.2 = 0.1 > 0 -> cost > 0
        r_viol = sdf_overlap_integral(
            sa,
            sb,
            bmin,
            bmax,
            kind="depth",
            reduce="sum",
            band=band,
            standoff=gap,
            levels=1,
            base_res=24,
            region="bounds",
        ).value
        assert r_viol.item() > 0

    def test_empty_region_zero(self):
        sa = _box([1.0, 1.0, 1.0], [0.0, 0.0, 0.0])
        sb = _box([1.0, 1.0, 1.0], [5.0, 0.0, 0.0])
        # degenerate region (min == max on x)
        bmin, bmax = _bounds([1.0, -1.0, -1.0], [1.0, 1.0, 1.0])
        r = sdf_overlap_integral(
            sa,
            sb,
            bmin,
            bmax,
            kind="depth",
            reduce="mean",
            band=0.05,
            levels=1,
            base_res=8,
            region="bounds",
        )
        assert r.value.item() == 0.0

    def test_float32_runs(self):
        sa = _box([1.0, 1.0, 1.0], [0.0, 0.0, 0.0], dtype=torch.float32)
        sb = _box([1.0, 1.0, 1.0], [0.5, 0.0, 0.0], dtype=torch.float32)
        bmin, bmax = _bounds([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0], dtype=torch.float32)
        r = sdf_overlap_integral(
            sa,
            sb,
            bmin,
            bmax,
            kind="depth",
            reduce="mean",
            band=0.05,
            levels=1,
            base_res=12,
            region="bounds",
        )
        assert r.value.dtype == torch.float32
        assert torch.isfinite(r.value).all()


# ============================================================================
# 4.8 Regression / parity
# ============================================================================


class TestParity:
    def test_shim_returns_overlap_integral_result(self):
        sa = _box([1.0, 1.0, 1.0], [0.0, 0.0, 0.0])
        sb = _box([1.0, 1.0, 1.0], [0.5, 0.0, 0.0])
        bmin, bmax = _bounds([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])
        r = sdf_overlap_volume(sa, sb, bmin, bmax, base_res=8, levels=4)
        assert isinstance(r, OverlapIntegralResult)
        assert r.value.item() > 0

    def test_volume_integrand_is_product_of_sigmoids(self):
        """volume integrand = sigma(-sdf_a/band)*sigma(-sdf_b/band), NOT
        sigma(D/band). The two differ in the boundary layer (sigma(min(a,b)) !=
        sigma(a)*sigma(b)). Tested on the integrand directly (the octree applies
        Lipschitz inside/outside resolution that would mask it)."""
        band = 0.1
        # both points just inside their surfaces (equal depth 0.05)
        sdf_a = torch.tensor([-0.05], dtype=torch.float64)
        sdf_b = torch.tensor([-0.05], dtype=torch.float64)
        g = _integrand(
            sdf_a,
            sdf_b,
            kind="volume",
            relation="keepout",
            band=band,
            standoff=0.0,
            tau=1e-3,
        )
        product = torch.sigmoid(-sdf_a / band) * torch.sigmoid(-sdf_b / band)
        assert torch.allclose(g, product)
        # sigma(combined-depth) would be a single sigmoid -> clearly different
        depth = -_smooth_max(sdf_a, sdf_b, 1e-3)  # = 0.05
        sigma_of_min = torch.sigmoid(depth / band)
        assert not torch.allclose(g, sigma_of_min, atol=1e-3), (g, sigma_of_min)

    def test_surface_tie_integrand(self):
        """On A's surface (sdf_a=0), well inside B: volume integrand = 0.5*~1,
        NOT sigma(min)=sigma(0)=0.5 (here equal) — but depth cost uses min."""
        band = 0.1
        sdf_a = torch.tensor([0.0], dtype=torch.float64)
        sdf_b = torch.tensor([-1.0], dtype=torch.float64)
        g = _integrand(
            sdf_a,
            sdf_b,
            kind="volume",
            relation="keepout",
            band=band,
            standoff=0.0,
            tau=1e-3,
        )
        # sigma(0) * sigma(10) ~ 0.5 * 1
        assert torch.isclose(g, torch.tensor([0.5], dtype=torch.float64), atol=1e-3)


# ============================================================================
# relation="contain" (asymmetric A-inside-B; recovers clearance_chomp)
# ============================================================================


class TestContain:
    def _grid_ref(self, A_lo, A_hi, B, g, eps):
        """Reference: mean C1 cost c(sdf_B) over a midpoint grid of box A."""
        lo = torch.tensor(A_lo, dtype=torch.float64)
        hi = torch.tensor(A_hi, dtype=torch.float64)
        t = (torch.arange(g, dtype=torch.float64) + 0.5) / g
        gx, gy, gz = torch.meshgrid(t, t, t, indexing="ij")
        unit = torch.stack([gx, gy, gz], -1).reshape(-1, 3)
        pts = lo + unit * (hi - lo)
        d = B(pts.unsqueeze(0)).squeeze(0)
        cost = torch.where(
            d > 0,
            d + eps / 2,
            torch.where(d > -eps, (d + eps) ** 2 / (2 * eps), torch.zeros_like(d)),
        )
        return cost.mean()

    def test_contain_depth_matches_reference(self):
        """contain depth+mean == mean c(sdf_B) over A's box (no smoothmax -> exact)."""
        g, eps = 6, 0.05
        # box A straddling sphere B's surface -> mix of inside/outside samples
        A_lo, A_hi = [-0.3, -0.3, -0.3], [1.3, 0.3, 0.3]
        sa = _box([1.6, 0.6, 0.6], [0.5, 0.0, 0.0])
        sb = _sphere(0.8, [0.0, 0.0, 0.0])
        bmin = torch.tensor(A_lo, dtype=torch.float64)
        bmax = torch.tensor(A_hi, dtype=torch.float64)
        got = sdf_overlap_integral(
            sa,
            sb,
            bmin,
            bmax,
            kind="depth",
            reduce="mean",
            relation="contain",
            band=eps,
            levels=1,
            base_res=g,
            region="bounds",
        ).value
        ref = self._grid_ref(A_lo, A_hi, sb, g, eps)
        assert torch.isclose(got, ref, atol=1e-12), (got, ref)

    def test_contain_is_asymmetric(self):
        """contain(A,B) != contain(B,A) in general (sdf_B over A's box)."""
        sa = _box([1.0, 1.0, 1.0], [0.0, 0.0, 0.0])
        sb = _sphere(0.6, [0.3, 0.0, 0.0])
        bmin, bmax = _bounds([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5])
        ab = sdf_overlap_integral(
            sa,
            sb,
            bmin,
            bmax,
            kind="depth",
            reduce="sum",
            relation="contain",
            band=0.05,
            levels=1,
            base_res=12,
            region="bounds",
        ).value
        ba = sdf_overlap_integral(
            sb,
            sa,
            bmin,
            bmax,
            kind="depth",
            reduce="sum",
            relation="contain",
            band=0.05,
            levels=1,
            base_res=12,
            region="bounds",
        ).value
        assert not torch.allclose(ab, ba)

    def test_contain_max_is_deepest_protrusion(self):
        """contain max = max sdf_B over A's box (deepest protrusion outside B)."""
        sa = _box([2.0, 0.4, 0.4], [0.0, 0.0, 0.0])
        sb = _sphere(0.5, [0.0, 0.0, 0.0])  # box pokes out along x to |x|=1
        bmin, bmax = _bounds([-1.0, -0.2, -0.2], [1.0, 0.2, 0.2])
        res = sdf_overlap_integral(
            sa,
            sb,
            bmin,
            bmax,
            kind="depth",
            reduce="max",
            relation="contain",
            band=0.02,
            levels=4,
            base_res=8,
            lipschitz=1.0,
            region="bounds",
        )
        # deepest protrusion is at a box corner (1, 0.2, 0.2): sqrt(1.08) - 0.5
        true_max = math.sqrt(1.0 + 0.04 + 0.04) - 0.5  # ~0.539
        assert res.value.item() <= true_max + 1e-6
        assert res.value.item() > 0.4  # octree found something deep
        assert (res.value + res.uncertainty).item() >= true_max - 1e-9

    def test_contain_volume_no_warn(self):
        """contain + volume + mean = fraction of A outside B; meaningful -> no warn."""
        import warnings as _w

        sa = _box([1.0, 1.0, 1.0], [0.0, 0.0, 0.0])
        sb = _sphere(0.6, [0.0, 0.0, 0.0])
        bmin, bmax = _bounds([-0.5, -0.5, -0.5], [0.5, 0.5, 0.5])
        with _w.catch_warnings():
            _w.simplefilter("error")  # any warning -> failure
            r = sdf_overlap_integral(
                sa,
                sb,
                bmin,
                bmax,
                kind="volume",
                reduce="mean",
                relation="contain",
                band=0.05,
                levels=1,
                base_res=12,
                region="bounds",
            )
        assert 0.0 <= r.value.item() <= 1.0


# ============================================================================
# 4.10 Audit-driven additions
# ============================================================================


class TestAuditDriven:
    def test_tg2_depth_to_true_min_as_tau_shrinks(self):
        """D = -smoothmax(sdf_a, sdf_b) -> min(d_a, d_b) as tau -> 0, with the
        -tau*log2 bias bounded by tau*log2 and shrinking monotonically. Tested on
        _smooth_max directly (grid discretization would otherwise dominate)."""
        # asymmetric inputs (the bias vanishes on the a==b ridge)
        sdf_a = torch.tensor(-0.4, dtype=torch.float64)
        sdf_b = torch.tensor(-0.6, dtype=torch.float64)
        true = torch.maximum(sdf_a, sdf_b)  # -0.4 ; depth = 0.4
        prev_err = None
        for tau in [1e-1, 1e-2, 1e-3]:
            sm = _smooth_max(sdf_a, sdf_b, tau)
            bias = (sm - true).item()
            assert -1e-12 <= -bias <= tau * math.log(2.0) + 1e-9  # over-reports max
            err = abs(bias)
            if prev_err is not None:
                assert err < prev_err  # monotone shrink
            prev_err = err
        assert prev_err < 1e-3

    def test_tg5_mean_diluted_by_clear_cells(self):
        """Large region with small overlap: mean diluted by V_region (denominator
        = full region volume, not accumulated cells). Guards D3."""
        sa = _box([1.0, 1.0, 1.0], [0.0, 0.0, 0.0])
        sb = _box([1.0, 1.0, 1.0], [0.5, 0.0, 0.0])
        kw = {
            "kind": "depth",
            "reduce": "sum",
            "band": 0.05,
            "levels": 1,
            "base_res": 16,
        }
        small_b = _bounds([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])
        big_b = _bounds([-3.0, -3.0, -3.0], [3.0, 3.0, 3.0])
        # sum (integral) is region-independent (same overlap captured);
        # mean must shrink as region grows (more clear cells dilute).
        s_small = sdf_overlap_integral(sa, sb, *small_b, region="bounds", **kw).value
        m_small = sdf_overlap_integral(
            sa,
            sb,
            *small_b,
            region="bounds",
            **{**kw, "reduce": "mean", "base_res": 48},
        ).value
        m_big = sdf_overlap_integral(
            sa,
            sb,
            *big_b,
            region="bounds",
            **{**kw, "reduce": "mean", "base_res": 144},
        ).value
        assert s_small.item() > 0
        assert m_big.item() < m_small.item()

    def test_tg6_mixed_design_batch_octree(self):
        """Octree batch: row 0 needs refinement, row 1 doesn't; each row == solo."""
        sa = box(
            size=torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=torch.float64),
            center=torch.tensor(
                [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=torch.float64
            ),
        )
        sb = box(
            size=torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]], dtype=torch.float64),
            center=torch.tensor(
                [[0.4, 0.1, 0.0], [3.0, 0.0, 0.0]], dtype=torch.float64
            ),
        )
        bmin, bmax = _bounds([-1.5, -1.5, -1.5], [1.5, 1.5, 1.5])
        kw = {
            "kind": "depth",
            "reduce": "mean",
            "band": 0.05,
            "levels": 4,
            "base_res": 6,
            "region": "bounds",
        }
        batched = sdf_overlap_integral(sa, sb, bmin, bmax, **kw).value

        solo0 = sdf_overlap_integral(
            _box([1.0, 1.0, 1.0], [0.0, 0.0, 0.0]),
            _box([1.0, 1.0, 1.0], [0.4, 0.1, 0.0]),
            bmin,
            bmax,
            **kw,
        ).value
        solo1 = sdf_overlap_integral(
            _box([1.0, 1.0, 1.0], [0.0, 0.0, 0.0]),
            _box([1.0, 1.0, 1.0], [3.0, 0.0, 0.0]),
            bmin,
            bmax,
            **kw,
        ).value
        assert torch.isclose(batched[0], solo0[0], rtol=1e-9, atol=1e-12)
        assert torch.isclose(batched[1], solo1[0], rtol=1e-9, atol=1e-12)
        assert batched[1].item() == 0.0
