"""Batched sharp meshing: every slot (body x design) of one pipeline run equals its own single run, bit for bit."""

from dataclasses import fields

import pytest
import torch

from torchcad.program import CADProgram
from torchcad.sharp import FeatureMeshResult

from .scenes import BOUNDS, blended, smooth, two_boxes_cut

RES = 32
DT = torch.float64


def column(*values: float) -> torch.Tensor:
    return torch.tensor([[v] for v in values], dtype=DT)


def cst_clipped(params: dict[str, torch.Tensor]) -> CADProgram:
    """A CST wing clipped by a box (a cusp trailing edge, flat root and tip faces), CST coefficients as params."""
    config = {
        "bounds": {
            "x": [-0.9, 0.5],
            "y": [-0.2, 1.4],
            "z": [-0.4, 0.4],
            "resolution": RES,
            "batch_size": 1,
        },
        "params": {
            "u": [0.0] * 8,
            "l": [0.0] * 8,
            "le": 0.05,
            "te": 0.0,
            "center": [0.0, 0.0],
            "taper": 0.5,
            "span": 1.2,
            "lo": [-1.0, 0.1, -0.5],
            "hi": [0.6, 1.0, 0.5],
        },
        "shapes": {
            "airfoil": {
                "type": "cst_airfoil_2d",
                "upper_weights": "$u",
                "lower_weights": "$l",
                "leading_edge_weight": "$le",
                "te_thickness": "$te",
                "center": "$center",
                "plane": "xz",
            },
            "wing": {
                "type": "cst_wing",
                "airfoil": "airfoil",
                "span": "$span",
                "chord": "0.6 * (1 - eta*$taper)",
                "centerline_x": "-0.15",
                "centerline_z": "0.0",
                "twist": "0.0",
            },
            "clip": {"type": "box", "min": "$lo", "max": "$hi"},
            "body": {"type": "intersection", "shapes": ["wing", "clip"]},
        },
        "output": "body",
    }
    return CADProgram(config, params)


def cst_params() -> dict[str, torch.Tensor]:
    """Four designs: CST coefficients, leading edge weight and taper."""
    upper = torch.tensor([0.17, 0.16, 0.15, 0.14, 0.13, 0.12, 0.11, 0.10], dtype=DT)
    lower = -torch.tensor([0.12, 0.11, 0.10, 0.09, 0.08, 0.07, 0.06, 0.05], dtype=DT)
    scale = column(1.0, 0.9, 1.1, 0.95)
    return {
        "u": upper * scale,
        "l": lower * scale.flip(0),
        "le": column(0.05, 0.04, 0.06, 0.05),
        "te": column(0.0, 0.0, 0.0, 0.0),
        "center": torch.zeros(4, 2, dtype=DT),
        "taper": column(0.5, 0.4, 0.55, 0.45),
        "span": column(1.2, 1.2, 1.2, 1.2),
        "lo": torch.tensor([[-1.0, 0.1, -0.5]] * 4, dtype=DT),
        "hi": torch.tensor([[0.6, 1.0, 0.5]] * 4, dtype=DT),
    }


def two_bodies(params: dict[str, torch.Tensor]) -> CADProgram:
    """A blended body (radius and block size per design) and a cut box body, two designs."""
    shapes = {
        "block": {"type": "box", "size": "$block", "center": "$bc"},
        "plate": {"type": "box", "size": "$plate", "center": "$pc"},
        "blend": {
            "type": "blend_union",
            "kind": "cubic",
            "shapes": ["block", "plate"],
            "radius": "$r",
        },
        "a": {"type": "box", "size": [0.6, 0.6, 0.6], "center": [0.8, 0, 0]},
        "c": {"type": "box", "size": [0.3, 0.3, 0.3], "center": [0.6, 0, 0.3]},
        "cut": {"type": "difference", "shapes": ["a", "c"]},
    }
    config = {
        "bounds": BOUNDS,
        "params": {
            "r": 0.08,
            "block": [0.8, 0.4, 0.6],
            "plate": [1.0, 0.9, 0.12],
            "bc": [-0.6, 0, 0],
            "pc": [-0.6, 0, 0.36],
        },
        "shapes": shapes,
        "output": ["blend", "cut"],
    }
    return CADProgram(config, params)


def design(params: dict[str, torch.Tensor], d: int) -> dict[str, torch.Tensor]:
    """The params of design d."""
    return {k: v[d : d + 1] for k, v in params.items()}


def assert_same(a: FeatureMeshResult, i: int, b: FeatureMeshResult) -> None:
    """Design i of a equals the only design of b, bit for bit (mesh and labels)."""
    assert torch.equal(a.vertices[i], b.vertices[0])
    assert torch.equal(a.faces[i], b.faces[0])
    la, lb = a.labels[i], b.labels[0]
    for f in fields(la):
        x, y = getattr(la, f.name), getattr(lb, f.name)
        assert torch.equal(x, y) if isinstance(x, torch.Tensor) else x == y, f.name


CASES = {  # (program from params, params of four designs)
    "boxes_size": (
        lambda p: two_boxes_cut().with_params(**p),
        {"s": column(1.0, 0.9, 1.1, 0.95)},
    ),
    "blend_radius": (
        lambda p: blended().with_params(**p),
        {"r": column(0.08, 0.06, 0.1, 0.07)},
    ),
    "cst_coeffs": (cst_clipped, cst_params()),
}


def test_exp_blend_designs_match_single_runs() -> None:
    """blend_union kind exp, a different k (so a different effective radius) per design."""
    params = {"k": column(40.0, 25.0)}
    out = smooth("blend_union").with_params(**params).feature_mesh(resolution=RES)
    assert out.batch_size == 2
    for d in range(2):
        single = smooth("blend_union").with_params(**design(params, d))
        assert_same(out, d, single.feature_mesh(resolution=RES))


@pytest.mark.parametrize("case", list(CASES))
def test_designs_match_single_runs(case: str) -> None:
    make, params = CASES[case]
    out = make(params).feature_mesh(resolution=RES)
    assert out.batch_size == 4
    for d in range(4):
        assert_same(out, d, make(design(params, d)).feature_mesh(resolution=RES))


def test_two_bodies_match_single_runs() -> None:
    params = {
        "r": column(0.08, 0.06),
        "block": torch.tensor([[0.8, 0.4, 0.6], [0.7, 0.4, 0.6]], dtype=DT),
        "plate": torch.tensor([[1.0, 0.9, 0.12]] * 2, dtype=DT),
        "bc": torch.tensor([[-0.6, 0, 0]] * 2, dtype=DT),
        "pc": torch.tensor([[-0.6, 0, 0.36]] * 2, dtype=DT),
    }
    out = two_bodies(params).feature_mesh(resolution=RES)
    assert out["blend"].batch_size == out["cut"].batch_size == 2
    for d in range(2):
        single = two_bodies(design(params, d)).feature_mesh(resolution=RES)
        assert_same(out["blend"], d, single["blend"])
        assert_same(out["cut"], d, single["cut"])


def loft_morph(params: dict[str, torch.Tensor]) -> CADProgram:
    """A loft from a circle to a turned rectangle, radius and size per design: side faces are profile face pairs."""
    shapes = {
        "disk": {"type": "circle", "radius": "$r", "center": "$c", "plane": "xy"},
        "rect": {"type": "rectangle", "size": "$size", "center": "$c", "plane": "xy"},
        "body": {
            "type": "loft",
            "shape_start": "disk",
            "shape_end": "rect",
            "axis": "z",
            "min": "$lo",
            "max": "$hi",
            "rotation_end": "$turn",
        },
    }
    config = {
        "bounds": BOUNDS,
        "params": {
            "r": 0.5,
            "size": [1.2, 0.8],
            "c": [0, 0],
            "lo": -0.6,
            "hi": 0.6,
            "turn": 20,
        },
        "shapes": shapes,
        "output": "body",
    }
    return CADProgram(config, params)


def test_loft_two_profiles_match_single_runs() -> None:
    params = {
        "r": column(0.5, 0.4),
        "size": torch.tensor([[1.2, 0.8], [1.0, 0.9]], dtype=DT),
        "c": torch.zeros(2, 2, dtype=DT),
        "lo": column(-0.6, -0.6),
        "hi": column(0.6, 0.6),
        "turn": column(20.0, 20.0),
    }
    out = loft_morph(params).feature_mesh(resolution=RES)
    assert out.batch_size == 2
    for d in range(2):
        assert_same(out, d, loft_morph(design(params, d)).feature_mesh(resolution=RES))
