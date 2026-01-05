"""Tests for torchcad.measure.materials (static material -> density lookup)."""

import pytest

from torchcad.measure.materials import MATERIALS, density_for, resolve_shape_density


class TestMaterialsDict:
    def test_has_expected_entries(self):
        # A handful of engineering-relevant materials spanning light foams to
        # metals should be present.
        for name in ("balsa", "cfrp", "pla", "aluminum_6061", "steel"):
            assert name in MATERIALS

    def test_at_least_ten_entries(self):
        assert len(MATERIALS) >= 10

    def test_all_densities_positive(self):
        assert all(v > 0 for v in MATERIALS.values())


class TestDensityFor:
    def test_known_material(self):
        assert density_for("steel") == MATERIALS["steel"]

    def test_unknown_material_lists_available(self):
        with pytest.raises(ValueError, match="Unknown material") as exc_info:
            density_for("unobtainium")
        msg = str(exc_info.value)
        # Error lists available materials so the caller can pick a valid one.
        for name in MATERIALS:
            assert name in msg


class TestResolveShapeDensity:
    def test_density_key(self):
        assert resolve_shape_density({"density": 1234.0}) == 1234.0

    def test_material_key(self):
        assert resolve_shape_density({"material": "pla"}) == MATERIALS["pla"]

    def test_neither_key_returns_none(self):
        assert resolve_shape_density({"type": "sphere", "radius": 1.0}) is None

    def test_both_keys_mutually_exclusive(self):
        with pytest.raises(ValueError, match="mutually exclusive"):
            resolve_shape_density({"density": 1.0, "material": "steel"})

    def test_negative_density_rejected(self):
        with pytest.raises(ValueError, match="must be > 0"):
            resolve_shape_density({"density": -5.0})

    def test_zero_density_rejected(self):
        with pytest.raises(ValueError, match="must be > 0"):
            resolve_shape_density({"density": 0.0})

    def test_non_numeric_density_rejected(self):
        with pytest.raises(TypeError):
            resolve_shape_density({"density": "heavy"})

    def test_unknown_material_propagates(self):
        with pytest.raises(ValueError, match="Unknown material"):
            resolve_shape_density({"material": "unobtainium"})
