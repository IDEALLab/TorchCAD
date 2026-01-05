"""Convergence tests for sdf_overlap_volume() — analytical verification.

Tests overlap volume accuracy across 7 cases from simple to complex,
verifying convergence with increasing refinement levels.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import math

import pytest

from torchcad import CADProgram


def _sphere_lens_volume(r1: float, r2: float, d: float) -> float:
    """Analytical sphere-sphere overlap volume (lens formula)."""
    if d >= r1 + r2:
        return 0.0
    if d <= abs(r1 - r2):
        return (4 / 3) * math.pi * min(r1, r2) ** 3
    return (
        math.pi
        * (r1 + r2 - d) ** 2
        * (d**2 + 2 * d * (r1 + r2) - 3 * (r1 - r2) ** 2)
        / (12 * d)
    )


# ============================================================================
# Test cases: simple → complex
# ============================================================================

CASES = [
    # ---- Simple: sphere-sphere ----
    {
        "id": "1_identical_spheres",
        "desc": "identical spheres (full overlap = sphere vol)",
        "pair": ("a", "b"),
        "shapes": {
            "a": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "b": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "result": {"type": "union", "shapes": ["a", "b"]},
        },
        "analytical": (4 / 3) * math.pi,
        "bounds": 2.0,
    },
    {
        "id": "2_spheres_d1",
        "desc": "equal spheres r=1 d=1 (lens formula)",
        "pair": ("a", "b"),
        "shapes": {
            "a": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "b": {"type": "sphere", "radius": 1.0, "center": [1, 0, 0]},
            "result": {"type": "union", "shapes": ["a", "b"]},
        },
        "analytical": _sphere_lens_volume(1.0, 1.0, 1.0),
        "bounds": 2.5,
    },
    {
        "id": "3_spheres_d05",
        "desc": "equal spheres r=1 d=0.5 (large overlap)",
        "pair": ("a", "b"),
        "shapes": {
            "a": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "b": {"type": "sphere", "radius": 1.0, "center": [0.5, 0, 0]},
            "result": {"type": "union", "shapes": ["a", "b"]},
        },
        "analytical": _sphere_lens_volume(1.0, 1.0, 0.5),
        "bounds": 2.0,
    },
    # ---- Medium: mixed primitives ----
    {
        "id": "4_sphere_in_box",
        "desc": "sphere r=0.5 inside box size=4",
        "pair": ("a", "b"),
        "shapes": {
            "a": {"type": "box_sharp", "size": [4, 4, 4], "center": [0, 0, 0]},
            "b": {"type": "sphere", "radius": 0.5, "center": [0, 0, 0]},
            "result": {"type": "union", "shapes": ["a", "b"]},
        },
        "analytical": (4 / 3) * math.pi * 0.5**3,
        "bounds": 3.0,
    },
    {
        "id": "5_box_box_partial",
        "desc": "box-box partial overlap via SDF path",
        "pair": ("a", "b"),
        "shapes": {
            # scale [1,1,1] forces SDF path (breaks AABB detection)
            "raw": {"type": "box_sharp", "size": [2, 2, 2], "center": [0, 0, 0]},
            "a": {"type": "scale", "shape": "raw", "factor": [1, 1, 1]},
            "b": {"type": "box_sharp", "size": [2, 2, 2], "center": [1, 0, 0]},
            "result": {"type": "union", "shapes": ["a", "b"]},
        },
        # Overlap: [0,1] x [-1,1] x [-1,1] = 4.0
        "analytical": 4.0,
        "bounds": 2.5,
    },
    # ---- Complex: rotated / composed shapes ----
    {
        "id": "6_rotated_box_45",
        "desc": "unit cube rotated 45° z vs axis-aligned cube",
        "pair": ("a", "b"),
        "shapes": {
            "raw": {"type": "box_sharp", "size": [1, 1, 1], "center": [0, 0, 0]},
            "a": {"type": "rotate", "shape": "raw", "axis": "z", "angle": 45},
            "b": {"type": "box_sharp", "size": [1, 1, 1], "center": [0, 0, 0]},
            "result": {"type": "union", "shapes": ["a", "b"]},
        },
        # Octagonal cross-section: area = 2√2 - 2, height = 1
        "analytical": 2 * math.sqrt(2) - 2,
        "bounds": 1.5,
    },
    {
        "id": "7_cylinder_in_sphere",
        "desc": "extruded circle (cylinder) fully inside sphere",
        "pair": ("cylinder", "sphere"),
        "shapes": {
            "circle": {
                "type": "circle",
                "radius": 0.3,
                "center": [0, 0],
                "plane": "xy",
            },
            "cylinder": {
                "type": "extrude",
                "shape": "circle",
                "axis": "z",
                "min": -0.3,
                "max": 0.3,
            },
            "sphere": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "result": {"type": "union", "shapes": ["cylinder", "sphere"]},
        },
        # Cylinder volume: π × 0.3² × 0.6
        "analytical": math.pi * 0.3**2 * 0.6,
        "bounds": 1.5,
    },
]

LEVELS_RANGE = [2, 3, 4, 5, 6]
BASE_RES = 8


def _make_prog(case: dict) -> CADProgram:
    r = case["bounds"]
    config = {
        "bounds": {
            "x": [-r, r],
            "y": [-r, r],
            "z": [-r, r],
            "resolution": 16,
            "batch_size": 1,
        },
        "shapes": case["shapes"],
        "output": "result",
    }
    return CADProgram(config, {})


def _run_sweep(case: dict) -> list[dict]:
    """Run overlap at each level, return list of {level, volume, uncertainty}."""
    prog = _make_prog(case)
    name_a, name_b = case["pair"]

    results = []
    for lvl in LEVELS_RANGE:
        res = prog.overlap_volume(name_a, name_b, base_res=BASE_RES, levels=lvl)
        assert res.uncertainty is not None  # populated for kind="volume"
        results.append(
            {
                "level": lvl,
                "volume": res.value.item(),
                "uncertainty": res.uncertainty.item(),
            }
        )
    return results


# ============================================================================
# Tests
# ============================================================================


@pytest.mark.parametrize("case", CASES, ids=lambda c: c["id"])
class TestConvergence:
    """Verify overlap volume converges to analytical values."""

    def test_final_volume_matches_analytical(self, case):
        """Volume at highest resolution matches analytical value."""
        sweep = _run_sweep(case)
        final = sweep[-1]
        analytical = case["analytical"]
        rel_err = abs(final["volume"] - analytical) / analytical

        assert rel_err < 0.02, (
            f"[{case['id']}] final volume {final['volume']:.6f} vs "
            f"analytical {analytical:.6f} (rel err {rel_err:.4f} > 0.02)"
        )

    def test_uncertainty_decreases(self, case):
        """Uncertainty decreases monotonically with more levels."""
        sweep = _run_sweep(case)
        for i in range(len(sweep) - 1):
            assert sweep[i]["uncertainty"] >= sweep[i + 1]["uncertainty"], (
                f"[{case['id']}] uncertainty increased: "
                f"level {sweep[i]['level']}={sweep[i]['uncertainty']:.6f} -> "
                f"level {sweep[i + 1]['level']}={sweep[i + 1]['uncertainty']:.6f}"
            )

    def test_uncertainty_bounds_error(self, case):
        """Uncertainty is an upper bound on actual error at every level."""
        sweep = _run_sweep(case)
        analytical = case["analytical"]

        for s in sweep:
            error = abs(s["volume"] - analytical)
            assert error <= s["uncertainty"] + 1e-6, (
                f"[{case['id']}] level {s['level']}: error {error:.6f} > "
                f"uncertainty {s['uncertainty']:.6f} — bound violated"
            )

    def test_error_decreases(self, case):
        """Error vs analytical generally decreases with more levels."""
        sweep = _run_sweep(case)
        analytical = case["analytical"]
        errors = [abs(s["volume"] - analytical) for s in sweep]

        # Final error should be much less than initial error
        assert errors[-1] < errors[0], (
            f"[{case['id']}] error didn't decrease: "
            f"level {sweep[0]['level']}={errors[0]:.6f} -> "
            f"level {sweep[-1]['level']}={errors[-1]:.6f}"
        )
