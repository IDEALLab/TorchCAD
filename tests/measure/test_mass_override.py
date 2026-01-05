"""Tests for the `mass_properties:` override machinery in torchcad.measure.moments:

- override_to_moments: analytic (m, cg, I_cg) -> raw Moments round-trip.
- parse_mass_properties: validation + tensorization of the YAML block.
"""

import pytest
import torch

from torchcad.measure.moments import (
    MassOverride,
    Moments,
    override_to_moments,
    parse_mass_properties,
)


def assert_close(actual, expected, rtol=1e-5, atol=1e-6):
    assert torch.allclose(actual, expected, rtol=rtol, atol=atol), (
        f"max abs diff {(actual - expected).abs().max().item():.3e}"
    )


# ─── TestOverrideToMoments ───────────────────────────────────────────────────


class TestOverrideToMoments:
    def test_round_trip_full_inertia(self):
        """(m, cg, I_cg) -> Moments -> (.volume, .cg, .inertia_cg) recovers input."""
        mass = torch.tensor([2.5])
        cg = torch.tensor([[1.0, -2.0, 0.5]])
        i_cg = torch.tensor([[[3.0, 0.2, -0.1], [0.2, 4.0, 0.3], [-0.1, 0.3, 5.0]]])

        moments = override_to_moments(mass, cg, i_cg)

        assert isinstance(moments, Moments)
        assert_close(moments.volume, mass)
        assert_close(moments.cg, cg)
        assert_close(moments.inertia_cg, i_cg)

    def test_round_trip_diagonal_inertia(self):
        mass = torch.tensor([1.0])
        cg = torch.tensor([[0.0, 0.0, 0.0]])
        i_cg = torch.diag(torch.tensor([1.0, 2.0, 3.0])).unsqueeze(0)

        moments = override_to_moments(mass, cg, i_cg)
        assert_close(moments.inertia_cg, i_cg)

    def test_point_mass_zero_inertia(self):
        """Omitted inertia -> point-mass semantics: inertia_cg comes back as 0."""
        mass = torch.tensor([3.0])
        cg = torch.tensor([[1.0, 1.0, 1.0]])

        moments = override_to_moments(mass, cg, inertia=None)

        assert_close(moments.volume, mass)
        assert_close(moments.cg, cg)
        assert_close(moments.inertia_cg, torch.zeros(1, 3, 3))

    def test_batched(self):
        mass = torch.tensor([1.0, 2.0])
        cg = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
        moments = override_to_moments(mass, cg, inertia=None)
        assert moments.V.shape == (2,)
        assert moments.M1.shape == (2, 3)
        assert moments.S.shape == (2, 3, 3)

    def test_frame_label(self):
        mass = torch.tensor([1.0])
        cg = torch.tensor([[0.0, 0.0, 0.0]])
        moments = override_to_moments(mass, cg, frame="local")
        assert moments.frame == "local"


# ─── TestParseMassProperties ─────────────────────────────────────────────────


class TestParseMassProperties:
    def test_mass_only(self):
        override = parse_mass_properties({"mass": 0.5}, batch_size=1)
        assert isinstance(override, MassOverride)
        assert_close(override.mass, torch.tensor([0.5]))
        assert override.cg is None
        assert override.inertia is None

    def test_full_block_diagonal_inertia(self):
        raw = {"mass": 2.0, "cg": [1.0, 2.0, 3.0], "inertia": [0.1, 0.2, 0.3]}
        override = parse_mass_properties(raw, batch_size=1)
        assert_close(override.mass, torch.tensor([2.0]))
        assert_close(override.cg, torch.tensor([[1.0, 2.0, 3.0]]))
        assert_close(
            override.inertia, torch.diag(torch.tensor([0.1, 0.2, 0.3])).unsqueeze(0)
        )

    def test_full_block_3x3_inertia(self):
        raw = {
            "mass": 1.0,
            "cg": [0.0, 0.0, 0.0],
            "inertia": [[1.0, 0.1, 0.0], [0.1, 2.0, 0.0], [0.0, 0.0, 3.0]],
        }
        override = parse_mass_properties(raw, batch_size=1)
        expected = torch.tensor([[[1.0, 0.1, 0.0], [0.1, 2.0, 0.0], [0.0, 0.0, 3.0]]])
        assert_close(override.inertia, expected)

    def test_batch_broadcasts(self):
        override = parse_mass_properties({"mass": 1.5}, batch_size=4)
        assert override.mass.shape == (4,)
        assert torch.allclose(override.mass, torch.full((4,), 1.5))

    def test_not_a_mapping(self):
        with pytest.raises(TypeError):
            parse_mass_properties(1.0, batch_size=1)

    def test_missing_mass(self):
        with pytest.raises(ValueError, match="missing required 'mass'"):
            parse_mass_properties({}, batch_size=1)

    def test_negative_mass(self):
        with pytest.raises(ValueError, match="must be > 0"):
            parse_mass_properties({"mass": -1.0}, batch_size=1)

    def test_zero_mass(self):
        with pytest.raises(ValueError, match="must be > 0"):
            parse_mass_properties({"mass": 0.0}, batch_size=1)

    def test_non_numeric_mass(self):
        with pytest.raises(TypeError):
            parse_mass_properties({"mass": "heavy"}, batch_size=1)

    def test_unknown_subkey(self):
        with pytest.raises(ValueError, match="unknown key"):
            parse_mass_properties({"mass": 1.0, "bogus": 1}, batch_size=1)

    def test_bad_cg_length(self):
        with pytest.raises(ValueError, match="cg"):
            parse_mass_properties({"mass": 1.0, "cg": [1.0, 2.0]}, batch_size=1)

    def test_bad_cg_type(self):
        with pytest.raises(ValueError, match="cg"):
            parse_mass_properties({"mass": 1.0, "cg": "origin"}, batch_size=1)

    def test_inertia_wrong_length(self):
        with pytest.raises(ValueError, match="inertia"):
            parse_mass_properties({"mass": 1.0, "inertia": [1.0, 2.0]}, batch_size=1)

    def test_inertia_asymmetric_3x3(self):
        raw = {
            "mass": 1.0,
            "inertia": [[1.0, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }
        with pytest.raises(ValueError, match="symmetric"):
            parse_mass_properties(raw, batch_size=1)

    def test_inertia_malformed_rows(self):
        raw = {"mass": 1.0, "inertia": [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0]]}
        with pytest.raises(ValueError, match="inertia"):
            parse_mass_properties(raw, batch_size=1)


class TestInertiaPhysicalValidity:
    """audit item 7: finite values, PSD eigenvalues, principal triangle
    inequality on `mass_properties.inertia`."""

    def test_negative_diagonal_rejected(self):
        raw = {"mass": 1.0, "inertia": [-1.0, 1.0, 1.0]}
        with pytest.raises(ValueError, match="positive-semidefinite"):
            parse_mass_properties(raw, batch_size=1)

    def test_negative_off_diagonal_eigenvalue_rejected(self):
        # Diagonal entries all positive, but an off-diagonal term pushes an
        # eigenvalue negative -- not PSD despite looking fine at a glance.
        raw = {
            "mass": 1.0,
            "inertia": [[1.0, 5.0, 0.0], [5.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }
        with pytest.raises(ValueError, match="positive-semidefinite"):
            parse_mass_properties(raw, batch_size=1)

    def test_nan_rejected(self):
        raw = {"mass": 1.0, "inertia": [float("nan"), 1.0, 1.0]}
        with pytest.raises(ValueError, match="finite"):
            parse_mass_properties(raw, batch_size=1)

    def test_inf_rejected(self):
        raw = {"mass": 1.0, "inertia": [float("inf"), 1.0, 1.0]}
        with pytest.raises(ValueError, match="finite"):
            parse_mass_properties(raw, batch_size=1)

    def test_triangle_inequality_violation_rejected(self):
        raw = {"mass": 1.0, "inertia": [1.0, 1.0, 10.0]}
        with pytest.raises(ValueError, match="triangle inequality"):
            parse_mass_properties(raw, batch_size=1)

    def test_valid_datasheet_style_tensor_accepted(self):
        raw = {"mass": 0.09, "inertia": [1.2e-5, 1.2e-5, 2.0e-5]}
        override = parse_mass_properties(raw, batch_size=1)
        assert override.inertia is not None

    def test_valid_boundary_case_equal_moments_accepted(self):
        # I1 == I2 == I3 (a sphere-like body): I1+I2 == 2*I3 >= I3, fine.
        raw = {"mass": 1.0, "inertia": [2.0, 2.0, 2.0]}
        override = parse_mass_properties(raw, batch_size=1)
        assert override.inertia is not None

    def test_valid_3x3_full_tensor_accepted(self):
        raw = {
            "mass": 1.0,
            "inertia": [[2.0, 0.1, 0.0], [0.1, 1.8, 0.0], [0.0, 0.0, 1.5]],
        }
        override = parse_mass_properties(raw, batch_size=1)
        assert override.inertia is not None


class TestInertiaToleranceGenuinelyRelative:
    """Re-audit item 2: `_parse_inertia_block`'s old tolerance was
    `1e-6 * max(|entries|, 1.0)` -- the `1.0` floor let small-magnitude
    invalid tensors slip through (realistic kg*m^2 magnitudes for a small
    RC part). Fixed to a genuinely relative tolerance (`1e-6 *
    max_abs_eigenvalue`, no floor), with the all-zero tensor explicitly
    allowed (valid: zero inertia = point mass)."""

    def test_small_magnitude_negative_principal_moment_rejected(self):
        # Exact audit repro: diagonal [1e-8, 1e-8, -1e-8] -- with the old
        # floor, tol=1e-6 >> 1e-8, so this slipped through unrejected.
        raw = {"mass": 1.0, "inertia": [1e-8, 1e-8, -1e-8]}
        with pytest.raises(ValueError, match="positive-semidefinite"):
            parse_mass_properties(raw, batch_size=1)

    def test_small_magnitude_triangle_violation_rejected(self):
        # Exact audit repro: diagonal [1e-8, 1e-8, 3e-8] -- I1+I2 (2e-8) <
        # I3 (3e-8), violates the triangle inequality, but the old floor's
        # tol=1e-6 masked the 1e-8-scale violation.
        raw = {"mass": 1.0, "inertia": [1e-8, 1e-8, 3e-8]}
        with pytest.raises(ValueError, match="triangle inequality"):
            parse_mass_properties(raw, batch_size=1)

    def test_zero_tensor_explicitly_allowed(self):
        """The all-zero inertia tensor has no nonzero scale to be relative
        to -- explicitly allowed (point mass, physically valid) rather than
        hitting a division-by-zero-style tolerance."""
        raw = {"mass": 1.0, "inertia": [0.0, 0.0, 0.0]}
        override = parse_mass_properties(raw, batch_size=1)
        assert torch.equal(override.inertia, torch.zeros(1, 3, 3))

    def test_zero_tensor_full_3x3_allowed(self):
        raw = {
            "mass": 1.0,
            "inertia": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        }
        override = parse_mass_properties(raw, batch_size=1)
        assert torch.equal(override.inertia, torch.zeros(1, 3, 3))

    def test_near_boundary_valid_value_within_relative_tolerance_accepted(self):
        # A triangle-equality-boundary case at small magnitude: I1+I2 ==
        # I3 exactly at 1e-8 scale should still pass (equality is allowed,
        # matches test_valid_boundary_case_equal_moments_accepted at O(1)
        # scale) -- confirms the relative tolerance still has genuine slack
        # at small magnitudes, not an over-tightened zero-tolerance.
        raw = {"mass": 1.0, "inertia": [1e-8, 1e-8, 2e-8]}
        override = parse_mass_properties(raw, batch_size=1)
        assert override.inertia is not None

    def test_valid_tiny_datasheet_tensor_still_accepted(self):
        # Same case already covered by
        # TestInertiaPhysicalValidity.test_valid_datasheet_style_tensor_accepted
        # -- repeated here as an explicit "did the tightened tolerance break
        # legitimate small values" regression guard.
        raw = {"mass": 0.09, "inertia": [1.2e-5, 1.2e-5, 2.0e-5]}
        override = parse_mass_properties(raw, batch_size=1)
        assert override.inertia is not None
