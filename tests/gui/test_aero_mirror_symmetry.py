"""Regression tests for GUI assembly symmetry inference."""

from pathlib import Path

import pytest
import torch

pytest.importorskip("torchcad.extralib.aero")

from torchcad import CADProgram
from torchcad.extralib.aero import (
    assemble_surfaces,
    collect_wing_shapes,
)
from torchcad.gui.aero import (
    ASSEMBLY_BODY,
    SOLVER_VLM,
    AeroRequest,
    _infer_assembly_symmetry,
    _solve_assembly,
)


def _mirror_pair_config() -> dict:
    """A lone half-wing plus two separately exported, mirror-paired fins."""
    return {
        "name": "gui_mirror_pair",
        "bounds": {
            "x": [-4.0, 1.0],
            "y": [-3.0, 3.0],
            "z": [-1.0, 3.0],
            "resolution": 32,
            "batch_size": 1,
        },
        "workplanes": {
            # These root frames are global-y mirror images on the zero-camber
            # surface: the fins rise together while spanning outboard.
            "right_mount": {
                "base": "xz",
                "offset": 0.4,
                "rotate": -150.0,
                "rotate_axis": "x",
            },
            "left_mount": {
                "base": "xz",
                "offset": -0.4,
                "rotate": -30.0,
                "rotate_axis": "x",
            },
        },
        "shapes": {
            "airfoil": {
                "type": "cst_airfoil_2d",
                "upper_weights": [0.15] * 8,
                "lower_weights": [-0.15] * 8,
                "leading_edge_weight": 0.0,
                "te_thickness": 0.0,
                "center": [0.0, 0.0],
                "plane": "xz",
            },
            "wing_half": {
                "type": "cst_wing",
                "airfoil": "airfoil",
                "span": 2.5,
                "chord": "1.0 - 0.3*eta",
                "centerline_x": "0.0",
                "centerline_z": "0.0",
                "twist": "0.0",
            },
            "right_fin": {
                "type": "cst_wing",
                "airfoil": "airfoil",
                "span": 1.6,
                "chord": "0.55 - 0.15*eta",
                "centerline_x": "-2.5 - 0.3*eta",
                "centerline_z": "0.0",
                "twist": "0.0",
                "workplane": "right_mount",
            },
            "left_fin": {
                "type": "cst_wing",
                "airfoil": "airfoil",
                "span": 1.6,
                "chord": "0.55 - 0.15*eta",
                "centerline_x": "-2.5 - 0.3*eta",
                "centerline_z": "0.0",
                "twist": "0.0",
                "workplane": "left_mount",
            },
        },
        "output": ["wing_half", "right_fin", "left_fin"],
    }


def _request() -> AeroRequest:
    return AeroRequest(
        version=1,
        yaml_path=Path("unused.yaml"),
        overrides={},
        text=None,
        solver=SOLVER_VLM,
        shape_name=ASSEMBLY_BODY,
        velocity=40.0,
        alpha_deg=5.0,
        beta_deg=0.0,
        n_span=5,
        n_chord=3,
        stability=False,
        x_cg=None,
    )


def _minimum_collocation_distance(outputs) -> float:
    return float(torch.pdist(outputs["collocation"][0]).min())


def test_pre_mirrored_exports_do_not_create_coincident_panels() -> None:
    prog = CADProgram(_mirror_pair_config(), {})
    wings = collect_wing_shapes(prog)

    old_symmetric = [not wing.wing_symmetric for wing in wings.values()]  # type: ignore[attr-defined]
    inferred = _infer_assembly_symmetry(wings)
    assert old_symmetric == [True, True, True]
    assert inferred == [True, False, False]

    # Only the panels of the old setup: its matrix is singular, and some LAPACK builds refuse to solve it.
    old_panels = assemble_surfaces(
        prog, mode="vlm", n_span=5, n_chord=3, symmetric=old_symmetric
    )
    fixed_result = _solve_assembly(prog, _request())
    old_min = _minimum_collocation_distance(old_panels["elements"])
    fixed_min = _minimum_collocation_distance(fixed_result.outputs)

    assert old_min < 1e-6
    assert fixed_min > 1e-3
    assert torch.isfinite(fixed_result.outputs["cp"]).all()
    assert fixed_result.outputs["cp"].abs().max() < 5.0


def test_centered_and_intrinsically_symmetric_wings_stay_unmirrored() -> None:
    config = _mirror_pair_config()
    config["workplanes"]["center_mount"] = {"base": "xy"}
    config["shapes"]["center_fin"] = {
        "type": "cst_wing",
        "airfoil": "airfoil",
        "span": 1.2,
        "chord": "0.4",
        "centerline_x": "-1.5",
        "centerline_z": "0.0",
        "twist": "0.0",
        "workplane": "center_mount",
    }
    config["shapes"]["full_span"] = {
        **config["shapes"]["wing_half"],
        "symmetric": True,
    }
    config["output"] = [
        "wing_half",
        "right_fin",
        "left_fin",
        "center_fin",
        "full_span",
    ]

    wings = collect_wing_shapes(CADProgram(config, {}))
    assert _infer_assembly_symmetry(wings) == [True, False, False, False, False]
