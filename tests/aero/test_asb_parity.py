"""Numerical parity of our vendored VLM against upstream AeroSandbox.

These tests pin our torch port to the reference NumPy implementation. They are
skipped unless the real ``aerosandbox`` package is importable (it is a dev-only
dependency, not required to use TorchCAD).

Two rungs:

1. **Kernel** -- our ``calculate_induced_velocity_horseshoe`` vs ASB's, on random
   field/filament points. Proves the Biot-Savart port to ~1e-12.
2. **Single-wing VLM** -- run ASB's ``VortexLatticeMethod``, take the exact panel
   corners it solved on, reshape them into our structured grid, run our
   ``solve_vlm``, and compare circulations and coefficients. Identical panels in,
   so any disagreement is pure solver numerics. Matches to ~1e-10.
"""

import numpy as np
import pytest
import torch

# Our vendored VLM port (not the real aerosandbox package), so these are safe to
# import before the importorskip below.
from torchcad.extralib.aero.aerosandbox.aerodynamics.aero_3D.singularities.uniform_strength_horseshoe_singularities import (
    calculate_induced_velocity_horseshoe,
)
from torchcad.extralib.aero.aerosandbox.aerodynamics.aero_3D.vortex_lattice_method import (
    panelize,
    solve_panels,
    solve_vlm,
)

asb = pytest.importorskip("aerosandbox")

DTYPE = torch.float64


def test_horseshoe_kernel_matches_asb():
    """Our packed-tensor horseshoe kernel matches ASB's split-array ufunc."""
    from aerosandbox.aerodynamics.aero_3D.singularities.uniform_strength_horseshoe_singularities import (
        calculate_induced_velocity_horseshoe as asb_kernel,
    )

    rng = np.random.default_rng(0)
    n = 200
    field = rng.standard_normal((n, 3))
    left = rng.standard_normal((n, 3))
    right = rng.standard_normal((n, 3))
    trailing = np.array([1.0, 0.0, 0.0])
    gamma = rng.standard_normal(n)

    u, v, w = asb_kernel(
        x_field=field[:, 0],
        y_field=field[:, 1],
        z_field=field[:, 2],
        x_left=left[:, 0],
        y_left=left[:, 1],
        z_left=left[:, 2],
        x_right=right[:, 0],
        y_right=right[:, 1],
        z_right=right[:, 2],
        gamma=gamma,
        trailing_vortex_direction=trailing,
        vortex_core_radius=0.0,
    )
    asb_vel = np.stack([u, v, w], axis=-1)

    ours = calculate_induced_velocity_horseshoe(
        field=torch.tensor(field, dtype=DTYPE),
        left=torch.tensor(left, dtype=DTYPE),
        right=torch.tensor(right, dtype=DTYPE),
        trailing_dir=torch.tensor(trailing, dtype=DTYPE),
        gamma=torch.tensor(gamma, dtype=DTYPE),
        core_radius=0.0,
    ).numpy()

    np.testing.assert_allclose(ours, asb_vel, rtol=1e-12, atol=1e-12)


def _subgrid_from_vlm(vlm, offset: int, ns: int, nc: int) -> np.ndarray:
    """Reconstruct one wing's (ns+1, nc+1, 3) corner grid from a VLM instance.

    ASB stores per-panel corners flattened as p = i*nc + j (span i outer, chord
    j inner), with multiple wings concatenated in order. ``offset`` is the
    starting panel index of this wing's block. The four corner arrays tile the
    grid; assemble the full corner lattice from the front-left block plus the
    trailing row/column.
    """
    sl = slice(offset, offset + ns * nc)
    fl = np.asarray(vlm.front_left_vertices)[sl].reshape(ns, nc, 3)
    bl = np.asarray(vlm.back_left_vertices)[sl].reshape(ns, nc, 3)
    fr = np.asarray(vlm.front_right_vertices)[sl].reshape(ns, nc, 3)
    br = np.asarray(vlm.back_right_vertices)[sl].reshape(ns, nc, 3)

    grid = np.zeros((ns + 1, nc + 1, 3))
    grid[:ns, :nc] = fl  # front-left corners -> top-left block
    grid[:ns, nc] = bl[:, nc - 1]  # trailing-edge column from back-left
    grid[ns, :nc] = fr[ns - 1, :]  # tip span row from front-right
    grid[ns, nc] = br[ns - 1, nc - 1]  # tip TE corner
    return grid


def _grid_from_vlm(vlm, ns: int, nc: int) -> np.ndarray:
    """Single-wing corner grid (offset 0)."""
    return _subgrid_from_vlm(vlm, 0, ns, nc)


def test_single_wing_vlm_matches_asb():
    """Our solve_vlm on ASB's own panels reproduces ASB's gamma and CL/CD."""
    ns, nc = 8, 4
    velocity, alpha_deg = 50.0, 5.0
    s_ref, c_ref, b_ref = 4.0, 1.0, 4.0

    af = asb.Airfoil("naca0012")  # symmetric -> zero camber (flat plate)
    wing = asb.Wing(
        name="main",
        symmetric=False,
        xsecs=[
            asb.WingXSec(xyz_le=[0, 0, 0], chord=1.0, twist=0.0, airfoil=af),
            asb.WingXSec(xyz_le=[0, b_ref, 0], chord=1.0, twist=0.0, airfoil=af),
        ],
    )
    airplane = asb.Airplane(
        name="parity",
        wings=[wing],
        s_ref=s_ref,
        c_ref=c_ref,
        b_ref=b_ref,
    )
    op = asb.OperatingPoint(velocity=velocity, alpha=alpha_deg, beta=0.0)
    vlm = asb.VortexLatticeMethod(
        airplane=airplane,
        op_point=op,
        chordwise_resolution=nc,
        spanwise_resolution=ns,
        align_trailing_vortices_with_wind=False,
        vortex_core_radius=1e-8,
    )
    asb_res = vlm.run()

    grid = torch.tensor(_grid_from_vlm(vlm, ns, nc), dtype=DTYPE).unsqueeze(0)
    ours = solve_vlm(
        grid,
        velocity=torch.tensor([velocity], dtype=DTYPE),
        alpha_deg=torch.tensor([alpha_deg], dtype=DTYPE),
        beta_deg=0.0,
        s_ref=s_ref,
        c_ref=c_ref,
        b_ref=b_ref,
        xyz_ref=torch.zeros((1, 3), dtype=DTYPE),
        vortex_core_radius=1e-8,
        align_trailing_with_wind=False,
    )

    # Circulations: reference-independent, the core solver check.
    np.testing.assert_allclose(
        ours["gamma"][0].numpy(),
        np.asarray(vlm.vortex_strengths),
        rtol=1e-9,
        atol=1e-9,
    )
    # Force coefficients (depend only on s_ref, matched above).
    assert ours["CL"][0].item() == pytest.approx(asb_res["CL"], rel=1e-8, abs=1e-9)
    assert ours["CD"][0].item() == pytest.approx(asb_res["CD"], rel=1e-7, abs=1e-9)


def test_multiwing_vlm_matches_asb():
    """Concatenated main+tail panels through solve_panels reproduce ASB's coupled
    Airplane solve -- verifies our assembly concat == ASB's wing-loop concat."""
    ns, nc = 8, 4
    velocity, alpha_deg = 50.0, 4.0
    s_ref, c_ref, b_ref = 4.0, 1.0, 4.0  # normalized on the main wing

    af = asb.Airfoil("naca0012")
    main = asb.Wing(
        name="main",
        symmetric=False,
        xsecs=[
            asb.WingXSec(xyz_le=[0, 0, 0], chord=1.0, airfoil=af),
            asb.WingXSec(xyz_le=[0, 4.0, 0], chord=1.0, airfoil=af),
        ],
    )
    tail = asb.Wing(
        name="tail",
        symmetric=False,
        xsecs=[
            asb.WingXSec(xyz_le=[4.0, 0, 0.3], chord=0.5, airfoil=af),
            asb.WingXSec(xyz_le=[4.0, 1.0, 0.3], chord=0.5, airfoil=af),
        ],
    )
    airplane = asb.Airplane(
        name="parity2",
        wings=[main, tail],
        s_ref=s_ref,
        c_ref=c_ref,
        b_ref=b_ref,
    )
    op = asb.OperatingPoint(velocity=velocity, alpha=alpha_deg, beta=0.0)
    vlm = asb.VortexLatticeMethod(
        airplane=airplane,
        op_point=op,
        chordwise_resolution=nc,
        spanwise_resolution=ns,
        align_trailing_vortices_with_wind=False,
        vortex_core_radius=1e-8,
    )
    asb_res = vlm.run()

    # Per-wing grids from ASB's concatenated panel store, panelized + concatenated.
    panel_dicts = []
    for k in range(2):  # both wings have the same (ns, nc) here
        grid = torch.tensor(
            _subgrid_from_vlm(vlm, k * ns * nc, ns, nc), dtype=DTYPE
        ).unsqueeze(0)
        panel_dicts.append(panelize(grid))
    panels = {
        key: torch.cat([d[key] for d in panel_dicts], dim=1) for key in panel_dicts[0]
    }

    ours = solve_panels(
        panels,
        velocity=torch.tensor([velocity], dtype=DTYPE),
        alpha_deg=torch.tensor([alpha_deg], dtype=DTYPE),
        beta_deg=0.0,
        s_ref=s_ref,
        c_ref=c_ref,
        xyz_ref=torch.zeros((1, 3), dtype=DTYPE),
        vortex_core_radius=1e-8,
        align_trailing_with_wind=False,
    )

    np.testing.assert_allclose(
        ours["gamma"][0].numpy(),
        np.asarray(vlm.vortex_strengths),
        rtol=1e-9,
        atol=1e-9,
    )
    assert ours["CL"][0].item() == pytest.approx(asb_res["CL"], rel=1e-8, abs=1e-9)
    assert ours["CD"][0].item() == pytest.approx(asb_res["CD"], rel=1e-7, abs=1e-9)


def _wing_fin_vlm(velocity, alpha_deg, beta_deg, ns, nc, s_ref, c_ref, b_ref):
    """ASB main-wing + vertical-fin VLM, returned with its solved run() dict.

    The fin spans in +z (root aft at x=4), so panel normals point +/-y -- it
    produces side force and yaw, the lateral coefficients a planar wing cannot.
    """
    af = asb.Airfoil("naca0012")
    main = asb.Wing(
        name="main",
        symmetric=False,
        xsecs=[
            asb.WingXSec(xyz_le=[0, 0, 0], chord=1.0, airfoil=af),
            asb.WingXSec(xyz_le=[0, b_ref, 0], chord=1.0, airfoil=af),
        ],
    )
    fin = asb.Wing(
        name="fin",
        symmetric=False,
        xsecs=[
            asb.WingXSec(xyz_le=[4.0, 0, 0], chord=0.6, airfoil=af),
            asb.WingXSec(xyz_le=[4.0, 0, 1.5], chord=0.6, airfoil=af),
        ],
    )
    airplane = asb.Airplane(
        name="wingfin",
        wings=[main, fin],
        s_ref=s_ref,
        c_ref=c_ref,
        b_ref=b_ref,
        xyz_ref=[0, 0, 0],
    )
    op = asb.OperatingPoint(velocity=velocity, alpha=alpha_deg, beta=beta_deg)
    vlm = asb.VortexLatticeMethod(
        airplane=airplane,
        op_point=op,
        chordwise_resolution=nc,
        spanwise_resolution=ns,
        align_trailing_vortices_with_wind=False,
        vortex_core_radius=1e-8,
    )
    return vlm, vlm.run()


@pytest.mark.parametrize("alpha_deg", [0.0, 5.0])
@pytest.mark.parametrize("beta_deg", [-5.0, 0.0, 5.0])
def test_lateral_coefficients_match_asb(alpha_deg, beta_deg):
    """All six coefficients (CL,CD,CY,Cl,Cm,Cn) on a wing+vertical-fin reproduce
    ASB to eps on shared panels, over an (alpha, beta) grid.

    This is the decisive lateral-directional parity: feeding ASB's own panels to
    our solve_panels isolates the force/moment reduction (geom->body flip,
    geom->wind for side force, b_ref nondimensionalization of Cl/Cn) from any
    geometry-construction difference. The fin makes CY/Cl/Cn non-trivial."""
    ns, nc = 8, 4
    velocity = 50.0
    s_ref, c_ref, b_ref = 4.0, 1.0, 4.0  # normalized on the main wing

    vlm, asb_res = _wing_fin_vlm(
        velocity, alpha_deg, beta_deg, ns, nc, s_ref, c_ref, b_ref
    )

    panel_dicts = [
        panelize(
            torch.tensor(
                _subgrid_from_vlm(vlm, k * ns * nc, ns, nc), dtype=DTYPE
            ).unsqueeze(0)
        )
        for k in range(2)
    ]
    panels = {
        key: torch.cat([d[key] for d in panel_dicts], dim=1) for key in panel_dicts[0]
    }

    ours = solve_panels(
        panels,
        velocity=torch.tensor([velocity], dtype=DTYPE),
        alpha_deg=torch.tensor([alpha_deg], dtype=DTYPE),
        beta_deg=torch.tensor([beta_deg], dtype=DTYPE),
        s_ref=s_ref,
        c_ref=c_ref,
        b_ref=torch.tensor([b_ref], dtype=DTYPE),
        xyz_ref=torch.zeros((1, 3), dtype=DTYPE),
        vortex_core_radius=1e-8,
        align_trailing_with_wind=False,
    )

    # Forces (depend on s_ref / b_ref) to eps; CD a touch looser like CL/CD above.
    assert ours["CL"][0].item() == pytest.approx(asb_res["CL"], rel=1e-8, abs=1e-9)
    assert ours["CD"][0].item() == pytest.approx(asb_res["CD"], rel=1e-7, abs=1e-9)
    assert ours["CY"][0].item() == pytest.approx(asb_res["CY"], rel=1e-7, abs=1e-9)
    # Moments: roll/yaw on b_ref, pitch on c_ref.
    assert ours["Cl"][0].item() == pytest.approx(asb_res["Cl"], rel=1e-7, abs=1e-9)
    assert ours["Cm"][0].item() == pytest.approx(asb_res["Cm"], rel=1e-7, abs=1e-9)
    assert ours["Cn"][0].item() == pytest.approx(asb_res["Cn"], rel=1e-7, abs=1e-9)


@pytest.mark.slow
def test_assembly_nonlinear_lifting_line_cross_validates_asb():
    """Coupled main+tail nonlinear lifting line vs ASB's NonlinearLiftingLine.

    Unlike the VLM tests above this is a *cross-validation*, not an eps parity:
    the geometry is built independently in each framework (not shared panels),
    our lifting line is TorchCAD-original, and ASB's NonlinearLiftingLine runs
    the 'large' NeuralFoil while our port ships 'xlarge'. The point is that the
    multi-surface coupling -- the aft tail sitting in the main's induced field --
    lands in the same place as ASB (it agrees to well under a percent here).

    Axis convention: the SDF puts the leading edge at +x, so an *aft* surface
    sits at *negative* centerline_x; ASB uses x downstream, so its aft tail is at
    +x. camber_grid negates x, so the two are mirror images.
    """
    from torchcad.extralib.aero import (
        cst_airfoil_2d,
        cst_wing,
        solve_assembly_nonlinear_lifting_line,
    )

    velocity, alpha_deg, n_span = 50.0, 6.0, 12
    upper, lower = 0.15, -0.05
    s_ref, b_ref, c_ref = 6.0, 6.0, 1.0  # normalized on the main wing

    # --- ASB reference: main + aft tail, both symmetric rectangular wings ---
    af = asb.KulfanAirfoil(
        name="m",
        upper_weights=np.full(8, upper),
        lower_weights=np.full(8, lower),
        leading_edge_weight=0.0,
        TE_thickness=0.0,
    )

    def _rect(span, chord, x_le, name):
        return asb.Wing(
            name=name,
            symmetric=True,
            xsecs=[
                asb.WingXSec(xyz_le=[x_le, 0, 0], chord=chord, twist=0, airfoil=af),
                asb.WingXSec(
                    xyz_le=[x_le, span / 2, 0], chord=chord, twist=0, airfoil=af
                ),
            ],
        )

    airplane = asb.Airplane(
        wings=[_rect(6.0, 1.0, 0.0, "main"), _rect(2.5, 0.5, 3.0, "tail")],
        s_ref=s_ref,
        b_ref=b_ref,
        c_ref=c_ref,
        xyz_ref=[0, 0, 0],
    )
    op = asb.OperatingPoint(
        atmosphere=asb.Atmosphere(altitude=0),
        velocity=velocity,
        alpha=alpha_deg,
        beta=0,
    )
    ref = asb.NonlinearLiftingLine(
        airplane=airplane,
        op_point=op,
        spanwise_resolution=n_span,
        verbose=False,
    ).run()

    # --- ours: cst_wing half-wings (rooted at y=0) + symmetric=True; aft tail at
    # negative centerline_x. ASB c/4: main 0.25, tail 3.125; SDF c/4 = -(ASB). ---
    def _af():
        return cst_airfoil_2d(
            upper_weights=torch.full((1, 8), upper, dtype=DTYPE),
            lower_weights=torch.full((1, 8), lower, dtype=DTYPE),
            leading_edge_weight=torch.zeros(1, 1, dtype=DTYPE),
            te_thickness=torch.zeros(1, 1, dtype=DTYPE),
            center=torch.zeros(1, 2, dtype=DTYPE),
            plane="xz",
        )

    main = cst_wing(
        _af(),
        span=torch.tensor([[3.0]], dtype=DTYPE),
        chord="1.0",
        centerline_x="-0.25",
        centerline_z="0.0",
        twist="0.0",
    )
    tail = cst_wing(
        _af(),
        span=torch.tensor([[1.25]], dtype=DTYPE),
        chord="0.5",
        centerline_x="-3.125",
        centerline_z="0.0",
        twist="0.0",
    )
    res = solve_assembly_nonlinear_lifting_line(
        [main, tail],
        velocity=velocity,
        alpha_deg=alpha_deg,
        n_span=n_span,
        symmetric=True,
        s_ref=s_ref,
        c_ref=c_ref,
        b_ref=b_ref,
    )

    # Cross-validation tolerance (few %), not eps. Measured ~0.2% here.
    assert res.CL == pytest.approx(float(ref["CL"]), rel=0.05)
    assert res.CD == pytest.approx(float(ref["CD"]), rel=0.10)
    # Coupling is present and signed right: both surfaces lift, the main carries
    # the bulk, and the parts sum to the coupled total.
    ps = res.per_surface
    assert ps["surface_0"].CL > ps["surface_1"].CL > 0
    assert sum(s.CL for s in ps.values()) == pytest.approx(res.CL, rel=1e-9)


def test_symmetry_reflection_matches_asb():
    """Our _reflect_grid reproduces ASB's XZ mirror, and the coupled symmetric
    solve matches ASB's Wing(symmetric=True) total."""
    from torchcad.extralib.aero.assembly import _reflect_grid

    ns, nc = 8, 4
    velocity, alpha_deg = 50.0, 5.0
    s_ref, c_ref, b_ref = 8.0, 1.0, 8.0  # full (both-half) reference

    af = asb.Airfoil("naca0012")
    wing = asb.Wing(
        name="main",
        symmetric=True,  # right half defined; ASB mirrors it
        xsecs=[
            asb.WingXSec(xyz_le=[0, 0, 0], chord=1.0, airfoil=af),
            asb.WingXSec(xyz_le=[0, 4.0, 0], chord=1.0, airfoil=af),
        ],
    )
    airplane = asb.Airplane(
        name="sym",
        wings=[wing],
        s_ref=s_ref,
        c_ref=c_ref,
        b_ref=b_ref,
    )
    op = asb.OperatingPoint(velocity=velocity, alpha=alpha_deg, beta=0.0)
    vlm = asb.VortexLatticeMethod(
        airplane=airplane,
        op_point=op,
        chordwise_resolution=nc,
        spanwise_resolution=ns,
        align_trailing_vortices_with_wind=False,
        vortex_core_radius=1e-8,
    )
    asb_res = vlm.run()  # ASB stores right-half panels then left-half panels

    right_t = torch.tensor(_subgrid_from_vlm(vlm, 0, ns, nc), dtype=DTYPE).unsqueeze(0)
    left_t = _reflect_grid(right_t)  # [1, ns+1, nc+1, 3]
    our_left = left_t[0].numpy()

    # Our mirror is the same point cloud as ASB's mirrored half. Compare the raw
    # corner clouds (winding-independent: ASB's left half uses reversed winding,
    # so a raster reconstruction would scramble -- a point-set match is the
    # invariant that matters).
    sl = slice(ns * nc, 2 * ns * nc)
    asb_left = np.vstack(
        [
            np.asarray(vlm.front_left_vertices)[sl],
            np.asarray(vlm.back_left_vertices)[sl],
            np.asarray(vlm.front_right_vertices)[sl],
            np.asarray(vlm.back_right_vertices)[sl],
        ]
    )

    def _uniq(p):
        p = np.round(p.reshape(-1, 3), 9)
        p = np.unique(p, axis=0)
        return p[np.lexsort((p[:, 2], p[:, 1], p[:, 0]))]

    np.testing.assert_allclose(_uniq(our_left), _uniq(asb_left), atol=1e-9)

    # Full coupled solve using our reflection reproduces ASB's symmetric total.
    pr, pl = panelize(right_t), panelize(left_t)
    panels = {k: torch.cat([pr[k], pl[k]], dim=1) for k in pr}
    ours = solve_panels(
        panels,
        velocity=torch.tensor([velocity], dtype=DTYPE),
        alpha_deg=torch.tensor([alpha_deg], dtype=DTYPE),
        beta_deg=0.0,
        s_ref=s_ref,
        c_ref=c_ref,
        xyz_ref=torch.zeros((1, 3), dtype=DTYPE),
        vortex_core_radius=1e-8,
        align_trailing_with_wind=False,
    )
    assert ours["CL"][0].item() == pytest.approx(asb_res["CL"], rel=1e-8, abs=1e-9)
    assert ours["CD"][0].item() == pytest.approx(asb_res["CD"], rel=1e-7, abs=1e-9)
