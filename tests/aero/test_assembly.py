"""Multi-surface aero assembly: collection, concat, per-surface breakdown.

Covers the assembly entry points (solve_assembly_vlm / _lifting_line /
_nonlinear_lifting_line) over both an explicit list of wing Shapes and a
CADProgram (auto-collected). Numerical fidelity vs upstream AeroSandbox lives in
test_asb_parity.py; here we check the wiring: single-surface equivalence,
per-surface contributions summing to the coupled total, and auto-collection.
"""

from pathlib import Path

import pytest
import torch

from torchcad import CADProgram
from torchcad.extralib.aero import (
    AssemblyResult,
    collect_wing_shapes,
    cst_airfoil_2d,
    cst_wing,
    solve_assembly_lifting_line,
    solve_assembly_nonlinear_lifting_line,
    solve_assembly_vlm,
    solve_wing_vlm,
    trapezoidal_cst_wing,
)

F64 = torch.float64
_YAML = (
    Path(__file__).parent.parent.parent
    / "tests/programs/aero/yaml/multiwing_aircraft.yaml"
)


def _airfoil(upper: float, lower: float):
    return cst_airfoil_2d(
        upper_weights=torch.full((1, 8), upper, dtype=F64),
        lower_weights=torch.full((1, 8), lower, dtype=F64),
        leading_edge_weight=torch.zeros(1, 1, dtype=F64),
        te_thickness=torch.full((1, 1), 0.01, dtype=F64),
        center=torch.zeros(1, 2, dtype=F64),
        plane="xz",
    )


def _t(x: float) -> torch.Tensor:
    return torch.tensor([[float(x)]], dtype=F64)


def _main():
    return trapezoidal_cst_wing(
        _airfoil(0.15, -0.10),
        _airfoil(0.10, -0.06),
        root_chord=_t(1.5),
        tip_chord=_t(0.6),
        span=_t(6.0),
        sweep_c4_deg=_t(15.0),
        dihedral_deg=_t(3.0),
        twist_tip_deg=_t(-2.0),
    )


def _tail():
    return cst_wing(
        _airfoil(0.12, -0.08),
        span=_t(2.0),
        chord="0.4",
        centerline_x="4.0",
        centerline_z="0.3",
        twist="0.0",
    )


def test_single_surface_assembly_matches_solve_wing():
    """A one-element assembly reproduces solve_wing_vlm exactly."""
    wing = _main()
    single = solve_wing_vlm(wing, velocity=50.0, alpha_deg=5.0, n_span=16, n_chord=8)
    asm = solve_assembly_vlm([wing], velocity=50.0, alpha_deg=5.0, n_span=16, n_chord=8)
    assert isinstance(asm, AssemblyResult)
    assert asm.CL == pytest.approx(single.CL, rel=1e-12, abs=1e-12)
    assert asm.CD == pytest.approx(single.CD, rel=1e-12, abs=1e-12)
    assert asm.CM == pytest.approx(single.CM, rel=1e-12, abs=1e-12)


def test_per_surface_sums_to_total_vlm():
    """Per-surface CL/CD/CM contributions sum to the coupled total."""
    asm = solve_assembly_vlm(
        [_main(), _tail()],
        velocity=50.0,
        alpha_deg=5.0,
        n_span=16,
        n_chord=8,
    )
    ps = asm.per_surface
    assert set(ps) == {"surface_0", "surface_1"}
    assert sum(s.CL for s in ps.values()) == pytest.approx(asm.CL, rel=1e-9, abs=1e-9)
    assert sum(s.CD for s in ps.values()) == pytest.approx(asm.CD, rel=1e-9, abs=1e-9)
    assert sum(s.CM for s in ps.values()) == pytest.approx(asm.CM, rel=1e-9, abs=1e-9)


def test_mutual_interference_changes_main_loading():
    """Adding a tail changes the main wing's loading (the surfaces see each other)."""
    main = _main()
    alone = solve_assembly_vlm([main], velocity=50.0, alpha_deg=5.0).CL
    coupled = (
        solve_assembly_vlm(
            [main, _tail()],
            velocity=50.0,
            alpha_deg=5.0,
        )
        .per_surface["surface_0"]
        .CL
    )
    assert abs(coupled - alone) > 1e-4  # the tail perturbs the main


def test_per_surface_sums_to_total_lifting_line():
    asm = solve_assembly_lifting_line(
        [_main(), _tail()],
        velocity=50.0,
        alpha_deg=5.0,
        n_span=24,
    )
    ps = asm.per_surface
    assert sum(s.CL for s in ps.values()) == pytest.approx(asm.CL, rel=1e-9, abs=1e-9)


def test_nonlinear_assembly_runs():
    asm = solve_assembly_nonlinear_lifting_line(
        [_main(), _tail()],
        velocity=50.0,
        alpha_deg=5.0,
        n_span=24,
    )
    assert asm.CL > 0 and torch.isfinite(torch.tensor(asm.CL))


def test_collect_wing_shapes_from_program():
    """Auto-collection pulls the two wings from a multi-body program, not the union."""
    prog = CADProgram.load_from_yaml(_YAML)
    wings = collect_wing_shapes(prog)
    assert set(wings) == {"main", "tail"}  # 'aircraft' union is excluded


def test_solve_assembly_from_program():
    """A CADProgram can be handed straight to the solver (auto-collect path)."""
    prog = CADProgram.load_from_yaml(_YAML)
    asm = solve_assembly_vlm(prog, velocity=50.0, alpha_deg=4.0, n_span=12, n_chord=6)
    assert asm.CL > 0
    assert set(asm.per_surface) == {"main", "tail"}


def test_symmetric_surface_adds_a_mirror_half():
    """symmetric=True adds the XZ mirror: two halves, one logical surface, no
    lift cancellation."""
    wing = _main()
    half = solve_assembly_vlm([wing], velocity=50.0, alpha_deg=5.0)
    full = solve_assembly_vlm([wing], velocity=50.0, alpha_deg=5.0, symmetric=True)

    assert len(full.half_slices) == 2  # right + mirrored left
    assert set(full.per_surface) == {"surface_0"}  # still one logical surface
    # Both halves lift the same way, so CL stays the same order as the half (area
    # and lift both ~double). A sign bug in the mirror would cancel lift instead.
    # The full wing lifts a bit *more* than the isolated half: mirroring removes
    # the spurious root tip-downwash, doubling the effective aspect ratio.
    assert full.CL > half.CL
    assert full.CL == pytest.approx(half.CL, rel=0.4)


def test_symmetric_list_per_surface():
    """A per-surface symmetric list mirrors only the flagged surfaces."""
    asm = solve_assembly_vlm(
        [_main(), _tail()],
        velocity=50.0,
        alpha_deg=5.0,
        symmetric=[True, False],
    )
    assert len(asm.half_slices) == 3  # main(2 halves) + tail(1)
    assert asm.CL > 0


def test_assembly_add_to_plotter(monkeypatch: pytest.MonkeyPatch) -> None:
    """The coupled result overlays every surface's panels off-screen."""
    pv = pytest.importorskip("pyvista")
    monkeypatch.setattr(pv, "OFF_SCREEN", True)
    asm = solve_assembly_vlm(
        [_main(), _tail()],
        velocity=50.0,
        alpha_deg=5.0,
        n_span=10,
        n_chord=4,
    )
    plotter = pv.Plotter(off_screen=True)
    asm.add_to_plotter(plotter, streamlines=False)
    # Two surfaces drawn -> at least two panel actors.
    assert len(plotter.renderer.actors) >= 2


def test_non_wing_shape_rejected():
    """Passing a plain (non-wing) Shape raises a clear error."""
    from torchcad.stdlib import sphere

    s = sphere(radius=torch.ones(1, 1, dtype=F64), center=torch.zeros(1, 3, dtype=F64))
    with pytest.raises(ValueError, match="not a wing"):
        solve_assembly_vlm([s], velocity=50.0, alpha_deg=5.0)
