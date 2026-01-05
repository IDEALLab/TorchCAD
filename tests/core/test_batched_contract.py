"""
Tests for the batched SDF contract: [B, N, 3] -> [B, N].

Verifies that shapes accept [B, N, 3] input and produce [B, N] output,
matching per-batch sequential evaluation.
"""

import torch

from torchcad.stdlib import (
    box,
    circle,
    extrude,
    loft,
    mirror,
    rectangle,
    revolve,
    rotate,
    scale,
    sphere,
    translate,
    union,
)

# ============================================================================
# Helpers
# ============================================================================


def _random_points(B, N, seed=42):
    """Generate [B, N, 3] random points in [-2, 2]^3."""
    g = torch.Generator().manual_seed(seed)
    return torch.rand(B, N, 3, generator=g) * 4 - 2


def _assert_close(a, b, atol=1e-5):
    """Assert two tensors are close."""
    assert a.shape == b.shape, f"Shape mismatch: {a.shape} vs {b.shape}"
    assert torch.allclose(a, b, atol=atol), f"Max diff: {(a - b).abs().max().item()}"


# ============================================================================
# 1. Primitives with [B, N, 3]
# ============================================================================


class TestPrimitivesBatched:
    """Verify primitives accept [B, N, 3] and match per-batch reference."""

    def test_sphere_batched(self):
        s = sphere(
            radius=torch.tensor([[1.0]]),
            center=torch.tensor([[0.0, 0.0, 0.0]]),
        )
        pts = _random_points(4, 100)
        result = s(pts)  # B_params=1 broadcasts with [4, N, 3] -> [4, N]
        assert result.shape == (4, 100)

        # Per-batch reference
        for b in range(4):
            ref = s(pts[b])  # [N, 3] -> [1, N]
            _assert_close(result[b : b + 1], ref)

    def test_box_batched(self):
        b_shape = box(
            size=torch.tensor([[2.0, 1.0, 1.0]]),
            center=torch.tensor([[0.0, 0.0, 0.0]]),
        )
        pts = _random_points(3, 50)
        result = b_shape(pts)
        assert result.shape == (3, 50)

    def test_circle_batched(self):
        c = circle(
            radius=torch.tensor([[1.0]]),
            center=torch.tensor([[0.0, 0.0]]),
            plane="xy",
        )
        pts = _random_points(2, 80)
        result = c(pts)
        assert result.shape == (2, 80)

    def test_rectangle_batched(self):
        r = rectangle(
            size=torch.tensor([[2.0, 1.0]]),
            center=torch.tensor([[0.0, 0.0]]),
            plane="xy",
        )
        pts = _random_points(2, 60)
        result = r(pts)
        assert result.shape == (2, 60)

    def test_sphere_multi_batch_params(self):
        """B_params=4, input [4, N, 3] -> [4, N]."""
        radii = torch.tensor([[0.5], [1.0], [1.5], [2.0]])
        centers = torch.zeros(4, 3)
        s = sphere(radius=radii, center=centers)

        pts = _random_points(4, 50)
        result = s(pts)
        assert result.shape == (4, 50)

        # Per-batch reference
        for b in range(4):
            ref_s = sphere(
                radius=radii[b : b + 1],
                center=centers[b : b + 1],
            )
            ref = ref_s(pts[b])  # [N, 3] -> [1, N]
            _assert_close(result[b : b + 1], ref)

    def test_input_1_N_3_broadcasts_with_B_params(self):
        """[1, N, 3] input broadcasts with B_params > 1."""
        radii = torch.tensor([[0.5], [1.0], [1.5]])
        centers = torch.zeros(3, 3)
        s = sphere(radius=radii, center=centers)

        pts = _random_points(1, 50)  # [1, N, 3]
        result = s(pts)
        assert result.shape == (3, 50)


# ============================================================================
# 2. Transforms with B > 1
# ============================================================================


class TestTransformsBatched:
    """Verify transforms work with [B, N, 3] input (no flatten+diagonal)."""

    def test_translate_batched(self):
        """B_params=3 translate, [3, N, 3] input -> [3, N] output."""
        B = 3
        s = sphere(
            radius=torch.ones(B, 1),
            center=torch.zeros(B, 3),
        )
        offsets = torch.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 3.0]])
        moved = translate(s, offsets)

        pts = _random_points(B, 50)
        result = moved(pts)
        assert result.shape == (B, 50)

        # Per-batch reference
        for b in range(B):
            ref_s = translate(
                sphere(radius=torch.ones(1, 1), center=torch.zeros(1, 3)),
                offsets[b : b + 1],
            )
            ref = ref_s(pts[b])
            _assert_close(result[b : b + 1], ref)

    def test_rotate_batched(self):
        B = 4
        b_shape = box(
            size=torch.tensor([[2.0, 1.0, 1.0]]).expand(B, -1),
            center=torch.zeros(B, 3),
        )
        angles = torch.tensor([[0.0], [45.0], [90.0], [180.0]])
        rotated = rotate(b_shape, axis="z", angle=angles)

        pts = _random_points(B, 50)
        result = rotated(pts)
        assert result.shape == (B, 50)

        for b in range(B):
            ref_s = rotate(
                box(size=torch.tensor([[2.0, 1.0, 1.0]]), center=torch.zeros(1, 3)),
                axis="z",
                angle=angles[b : b + 1],
            )
            ref = ref_s(pts[b])
            _assert_close(result[b : b + 1], ref)

    def test_scale_batched(self):
        B = 3
        s = sphere(
            radius=torch.ones(B, 1),
            center=torch.zeros(B, 3),
        )
        factors = torch.tensor([[1.0, 1.0, 1.0], [2.0, 1.0, 1.0], [1.0, 2.0, 3.0]])
        scaled = scale(s, factors)

        pts = _random_points(B, 50)
        result = scaled(pts)
        assert result.shape == (B, 50)

        for b in range(B):
            ref_s = scale(
                sphere(radius=torch.ones(1, 1), center=torch.zeros(1, 3)),
                factors[b : b + 1],
            )
            ref = ref_s(pts[b])
            _assert_close(result[b : b + 1], ref)

    def test_mirror_batched(self):
        B = 3
        s = sphere(
            radius=torch.ones(B, 1),
            center=torch.tensor([[1.0, 0.0, 0.0]]).expand(B, -1).clone(),
        )
        offsets = torch.tensor([[0.0], [1.0], [2.0]])
        mirrored = mirror(s, plane="yz", offset=offsets)

        pts = _random_points(B, 50)
        result = mirrored(pts)
        assert result.shape == (B, 50)

        for b in range(B):
            ref_s = mirror(
                sphere(
                    radius=torch.ones(1, 1),
                    center=torch.tensor([[1.0, 0.0, 0.0]]),
                ),
                plane="yz",
                offset=offsets[b : b + 1],
            )
            ref = ref_s(pts[b])
            _assert_close(result[b : b + 1], ref)


# ============================================================================
# 3. Nested transforms
# ============================================================================


class TestNestedTransforms:
    def test_translate_rotate_sphere(self):
        """translate(rotate(sphere)) with B=4."""
        B = 4
        s = sphere(
            radius=torch.ones(B, 1),
            center=torch.zeros(B, 3),
        )
        angles = torch.tensor([[0.0], [30.0], [60.0], [90.0]])
        offsets = torch.tensor(
            [
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 1.0, 0.0],
            ]
        )
        shape = translate(rotate(s, axis="z", angle=angles), offsets)

        pts = _random_points(B, 50)
        result = shape(pts)
        assert result.shape == (B, 50)

        for b in range(B):
            ref = translate(
                rotate(
                    sphere(radius=torch.ones(1, 1), center=torch.zeros(1, 3)),
                    axis="z",
                    angle=angles[b : b + 1],
                ),
                offsets[b : b + 1],
            )
            _assert_close(result[b : b + 1], ref(pts[b]))


# ============================================================================
# 4. Boolean inside transform
# ============================================================================


class TestBooleanInsideTransform:
    def test_rotate_union(self):
        """rotate(union(sphere, box)) with B=4."""
        B = 4
        s = sphere(
            radius=torch.full((B, 1), 0.5),
            center=torch.zeros(B, 3),
        )
        b_shape = box(
            size=torch.ones(B, 3),
            center=torch.tensor([[0.5, 0.0, 0.0]]).expand(B, -1).clone(),
        )
        u = union(s, b_shape)
        angles = torch.tensor([[0.0], [45.0], [90.0], [135.0]])
        rotated = rotate(u, axis="z", angle=angles)

        pts = _random_points(B, 50)
        result = rotated(pts)
        assert result.shape == (B, 50)

        for b in range(B):
            ref = rotate(
                union(
                    sphere(radius=torch.tensor([[0.5]]), center=torch.zeros(1, 3)),
                    box(size=torch.ones(1, 3), center=torch.tensor([[0.5, 0.0, 0.0]])),
                ),
                axis="z",
                angle=angles[b : b + 1],
            )
            _assert_close(result[b : b + 1], ref(pts[b]))


# ============================================================================
# 5. Loft with B > 1
# ============================================================================


class TestLoftBatched:
    def test_loft_batched_min_max(self):
        """Loft with batched min/max parameters."""
        B = 3
        c = circle(
            radius=torch.ones(B, 1),
            center=torch.zeros(B, 2),
            plane="xy",
        )
        mins = torch.tensor([[0.0], [0.0], [0.0]])
        maxs = torch.tensor([[1.0], [2.0], [3.0]])
        l = loft(c, c, axis="z", min=mins, max=maxs)

        pts = _random_points(B, 50)
        result = l(pts)
        assert result.shape == (B, 50)

        for b in range(B):
            ref = loft(
                circle(radius=torch.ones(1, 1), center=torch.zeros(1, 2), plane="xy"),
                circle(radius=torch.ones(1, 1), center=torch.zeros(1, 2), plane="xy"),
                axis="z",
                min=mins[b : b + 1],
                max=maxs[b : b + 1],
            )
            _assert_close(result[b : b + 1], ref(pts[b]))


# ============================================================================
# 6. Extrude / Revolve with B > 1
# ============================================================================


class TestExtrudeRevolveBatched:
    def test_extrude_batched(self):
        """Extrude with batched min/max."""
        B = 2
        c = circle(
            radius=torch.ones(B, 1),
            center=torch.zeros(B, 2),
            plane="xy",
        )
        mins = torch.tensor([[0.0], [-1.0]])
        maxs = torch.tensor([[2.0], [3.0]])
        ext = extrude(c, axis="z", min=mins, max=maxs)

        pts = _random_points(B, 50)
        result = ext(pts)
        assert result.shape == (B, 50)

        for b in range(B):
            ref = extrude(
                circle(radius=torch.ones(1, 1), center=torch.zeros(1, 2), plane="xy"),
                axis="z",
                min=mins[b : b + 1],
                max=maxs[b : b + 1],
            )
            _assert_close(result[b : b + 1], ref(pts[b]))

    def test_revolve_full(self):
        """Revolve (full 360) passes [B, N, 3] through correctly."""
        c = circle(
            radius=torch.tensor([[0.3]]),
            center=torch.tensor([[1.0, 0.0]]),
            plane="xy",
        )
        torus = revolve(
            c,
            axis="y",
            start_angle=torch.tensor([[0.0]]),
            end_angle=torch.tensor([[360.0]]),
        )
        pts = _random_points(3, 50)
        result = torus(pts)
        # B_params=1, input B=3 -> broadcasts to [3, N]
        assert result.shape == (3, 50)


# ============================================================================
# 7. Edge cases: B_input vs B_params broadcasting
# ============================================================================


class TestBroadcasting:
    def test_1_N_3_with_B_params(self):
        """[1, N, 3] input with B_params > 1 produces [B, N]."""
        B = 2
        offsets = torch.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
        s = sphere(
            radius=torch.ones(B, 1),
            center=torch.zeros(B, 3),
        )
        moved = translate(s, offsets)

        pts = _random_points(1, 50)
        result = moved(pts)
        assert result.shape == (B, 50)

    def test_N_3_auto_unsqueeze(self):
        """[N, 3] input auto-unsqueezes to [1, N, 3], output is [B, N]."""
        s = sphere(
            radius=torch.tensor([[1.0]]),
            center=torch.tensor([[0.0, 0.0, 0.0]]),
        )
        pts_2d = torch.rand(50, 3)  # [N, 3]
        result = s(pts_2d)
        assert result.shape == (1, 50)

    def test_matched_B_input_B_params(self):
        """B_input == B_params -> matched evaluation."""
        radii = torch.tensor([[0.5], [1.0], [1.5]])
        centers = torch.zeros(3, 3)
        s = sphere(radius=radii, center=centers)

        pts = _random_points(3, 50)  # [3, 50, 3]
        result = s(pts)
        assert result.shape == (3, 50)


# ============================================================================
# 8. Formula shapes with [B, N, 3]
# ============================================================================


class TestFormulaBatched:
    def test_formula3d_batched(self):
        from torchcad.stdlib.primitives import formula3d

        radii = torch.tensor([[0.5], [1.0], [2.0]])
        s = formula3d(expression="sqrt(x*x + y*y + z*z) - $r", r=radii)

        pts = _random_points(3, 50)
        result = s(pts)
        assert result.shape == (3, 50)

        # Reference against sphere primitive
        for b in range(3):
            ref_s = sphere(
                radius=radii[b : b + 1],
                center=torch.zeros(1, 3),
            )
            ref = ref_s(pts[b])
            _assert_close(result[b : b + 1], ref, atol=1e-4)
