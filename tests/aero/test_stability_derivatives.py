"""Stability derivatives (CLa, Cma, Cnb, ...), neutral point, static margin.

Two rungs, mirroring ``test_asb_parity``:

1. **Eps parity on shared panels** -- replicate AeroSandbox's exact
   finite-difference stability-derivative scheme (forward difference, 1e-3 deg,
   scaled to per-radian) by feeding ASB's own panels through our ``solve_panels``
   at the base and perturbed flow angles. Pins our derivatives, neutral point,
   and lateral neutral point to ASB's ``run_with_stability_derivatives`` to ~1e-6.
2. **End-to-end cross-validation** -- run the public ``stability_derivatives``
   on a TorchCAD ``cst_wing`` wing+vertical-fin (built with the V-tail recipe:
   the fin's workplane origin sits at *negative* x so the chord x-mirror lands it
   aft) and check the signs and ballpark magnitudes against ASB. Geometry is
   built independently in each framework, so this is a few-percent cross-check of
   the wiring + the recipe, not an eps parity.
"""

import numpy as np
import pytest
import torch

from torchcad.extralib.aero.aerosandbox.aerodynamics.aero_3D.vortex_lattice_method import (
    panelize,
    solve_panels,
)

asb = pytest.importorskip("aerosandbox")

from test_asb_parity import _subgrid_from_vlm, _wing_fin_vlm  # noqa: E402

from torchcad.extralib.aero import (  # noqa: E402
    cst_airfoil_2d,
    cst_wing,
    stability_derivatives,
)

DTYPE = torch.float64
_RAD2DEG = float(np.degrees(1))  # 57.29578, ASB's per-deg -> per-rad scale


def _solve_shared(panels, velocity, alpha_deg, beta_deg, s_ref, c_ref, b_ref):
    return solve_panels(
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


def test_stability_derivatives_match_asb_shared_panels():
    """Our FD derivatives + neutral points on ASB's panels match ASB to ~1e-6."""
    ns, nc = 8, 4
    velocity, alpha_deg, beta_deg = 50.0, 3.0, 0.0
    s_ref, c_ref, b_ref = 4.0, 1.0, 4.0
    fd = 1e-3  # deg, ASB's default step

    vlm, _ = _wing_fin_vlm(velocity, alpha_deg, beta_deg, ns, nc, s_ref, c_ref, b_ref)
    asb_d = vlm.run_with_stability_derivatives(alpha=True, beta=True)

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

    base = _solve_shared(panels, velocity, alpha_deg, beta_deg, s_ref, c_ref, b_ref)
    pa = _solve_shared(panels, velocity, alpha_deg + fd, beta_deg, s_ref, c_ref, b_ref)
    pb = _solve_shared(panels, velocity, alpha_deg, beta_deg + fd, s_ref, c_ref, b_ref)

    def da(key):
        return float((pa[key][0] - base[key][0]) / fd) * _RAD2DEG

    def db(key):
        return float((pb[key][0] - base[key][0]) / fd) * _RAD2DEG

    # The full derivative matrix (all six coefficients, both flow angles) to eps
    # against ASB -- identical forward-difference scheme, so nothing should drift.
    for coeff in ("CL", "CD", "CY", "Cl", "Cm", "Cn"):
        assert da(coeff) == pytest.approx(asb_d[f"{coeff}a"], rel=1e-5, abs=1e-6), (
            f"{coeff}a"
        )
        assert db(coeff) == pytest.approx(asb_d[f"{coeff}b"], rel=1e-5, abs=1e-6), (
            f"{coeff}b"
        )

    cla, cma = da("CL"), da("Cm")
    cyb, cnb = db("CY"), db("Cn")

    # Neutral points (same formulas ASB uses): x_np = x_ref - Cma*c_ref/CLa.
    x_np = 0.0 - cma * (c_ref / cla)
    x_np_lat = 0.0 - cnb * (b_ref / cyb)
    assert x_np == pytest.approx(asb_d["x_np"], rel=1e-6, abs=1e-6)
    assert x_np_lat == pytest.approx(asb_d["x_np_lateral"], rel=1e-6, abs=1e-6)


# NACA-0012-like symmetric Kulfan weights (flat camber -> matches ASB's naca0012
# flat-plate VLM panels closely).
_UP = [0.1716, 0.1473, 0.1611, 0.1383, 0.1606, 0.1289, 0.1654, 0.1322]


def _cst_af():
    return cst_airfoil_2d(
        upper_weights=torch.tensor([_UP], dtype=DTYPE),
        lower_weights=torch.tensor([[-w for w in _UP]], dtype=DTYPE),
        leading_edge_weight=torch.zeros(1, 1, dtype=DTYPE),
        te_thickness=torch.zeros(1, 1, dtype=DTYPE),
        center=torch.zeros(1, 2, dtype=DTYPE),
        plane="xz",
    )


def _wing_fin_cst(fin_span):
    """TorchCAD cst_wing main (symmetric, half-span 2) + vertical fin via the
    V-tail recipe: workplane origin at *negative* x so the chord x-mirror in
    camber_grid lands the fin aft (ASB LE at x=4). centerline_x is the negated
    ASB c/4 (SDF leading edge at +x)."""
    from torchcad.stdlib.workplane import Workplane

    main = cst_wing(
        _cst_af(),
        span=torch.tensor([[2.0]], dtype=DTYPE),
        chord="1.0",
        centerline_x="-0.25",
        centerline_z="0.0",
        twist="0.0",
    )
    wp = Workplane(
        origin=torch.tensor([[-4.0, 0.0, 0.0]], dtype=DTYPE),  # negative -> aft
        u=torch.tensor([[1.0, 0.0, 0.0]], dtype=DTYPE),  # chord -> +x
        v=torch.tensor([[0.0, 1.0, 0.0]], dtype=DTYPE),  # => span normal = +z (up)
    )
    fin = cst_wing(
        _cst_af(),
        span=fin_span,
        chord="0.6",
        centerline_x="-0.15",
        centerline_z="0.0",
        twist="0.0",
        workplane=wp,
    )
    return [main, fin]


def test_public_stability_derivatives_cross_validate_asb():
    """The public stability_derivatives on a cst_wing wing+fin reproduces ASB's
    run_with_stability_derivatives end to end (exercises the assembly build, the
    FD scheme, and the V-tail recipe). Geometry is built independently per
    framework; for these flat-camber sections it lands within a few 1e-3."""
    velocity, alpha_deg = 50.0, 3.0
    ns, nc = 12, 6
    s_ref, c_ref, b_ref = 4.0, 1.0, 4.0

    # ASB reference.
    af = asb.Airfoil("naca0012")
    main = asb.Wing(
        name="main",
        symmetric=True,
        xsecs=[
            asb.WingXSec(xyz_le=[0, 0, 0], chord=1.0, airfoil=af),
            asb.WingXSec(xyz_le=[0, 2.0, 0], chord=1.0, airfoil=af),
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
    ap = asb.Airplane(
        wings=[main, fin], s_ref=s_ref, c_ref=c_ref, b_ref=b_ref, xyz_ref=[0, 0, 0]
    )
    op = asb.OperatingPoint(velocity=velocity, alpha=alpha_deg, beta=0.0)
    ref = asb.VortexLatticeMethod(
        airplane=ap,
        op_point=op,
        chordwise_resolution=nc,
        spanwise_resolution=ns,
        align_trailing_vortices_with_wind=False,
        vortex_core_radius=1e-8,
    ).run_with_stability_derivatives(alpha=True, beta=True)

    out = stability_derivatives(
        _wing_fin_cst(torch.tensor([[1.5]], dtype=DTYPE)),
        velocity=velocity,
        alpha_deg=alpha_deg,
        beta_deg=0.0,
        n_span=ns,
        n_chord=nc,
        symmetric=[True, False],
        s_ref=s_ref,
        c_ref=c_ref,
        b_ref=b_ref,
        xyz_ref=torch.zeros(1, 3, dtype=DTYPE),
    )

    for key in ("CLa", "Cma", "CYb", "Cnb", "Clb"):
        assert float(getattr(out, key)) == pytest.approx(
            ref[key], rel=5e-3, abs=5e-3
        ), key
    assert float(out.x_np) == pytest.approx(ref["x_np"], rel=5e-3, abs=5e-3)
    assert float(out.x_np_lateral) == pytest.approx(
        ref["x_np_lateral"], rel=5e-3, abs=5e-3
    )
    # Physical sanity: aft fin is directionally stable, weathervanes into yaw.
    assert float(out.Cnb) > 0
    assert float(out.CYb) < 0
    # Tail-heavy pitch stiffness: neutral point behind the c/4.
    assert float(out.Cma) < 0


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_geometry_gradient_matches_finite_difference():
    """The geometry gradient of CL, Cm, Cn, and static_margin (autograd through
    the FD-in-flow-angle stability path) matches a central difference -- the
    proof that finite-differencing the flow angles preserves a clean,
    correct first-order gradient w.r.t. the shape (no double-backward needed)."""

    def run(fin_span):
        return stability_derivatives(
            _wing_fin_cst(fin_span),
            velocity=50.0,
            alpha_deg=4.0,
            beta_deg=6.0,  # nonzero beta so Cn (and its gradient) are nonzero
            n_span=10,
            n_chord=4,
            symmetric=[True, False],
            s_ref=4.0,
            c_ref=1.0,
            b_ref=4.0,
            xyz_ref=torch.zeros(1, 3, dtype=DTYPE),
            x_cg=torch.tensor([0.1], dtype=DTYPE),
        )

    span0 = 1.5
    leaf = torch.tensor([[span0]], dtype=DTYPE, requires_grad=True)
    out = run(leaf)

    eps = 1e-6
    op_plus = run(torch.tensor([[span0 + eps]], dtype=DTYPE))
    op_minus = run(torch.tensor([[span0 - eps]], dtype=DTYPE))

    for key in ("CL", "Cm", "Cn", "static_margin"):
        grad = torch.autograd.grad(getattr(out, key)[0], leaf, retain_graph=True)[0][
            0, 0
        ]
        fd = (float(getattr(op_plus, key)[0]) - float(getattr(op_minus, key)[0])) / (
            2 * eps
        )
        assert float(grad) == pytest.approx(fd, rel=1e-3, abs=1e-4), key


def _wing_tail_cst():
    """cst_wing main + aft horizontal tail (both symmetric half-wings, aft tail
    at negative centerline_x). Mirrors the geometry of the ASB reference below."""
    up, lo = 0.15, -0.05
    af = cst_airfoil_2d(
        upper_weights=torch.full((1, 8), up, dtype=DTYPE),
        lower_weights=torch.full((1, 8), lo, dtype=DTYPE),
        leading_edge_weight=torch.zeros(1, 1, dtype=DTYPE),
        te_thickness=torch.zeros(1, 1, dtype=DTYPE),
        center=torch.zeros(1, 2, dtype=DTYPE),
        plane="xz",
    )
    main = cst_wing(
        af,
        span=torch.tensor([[3.0]], dtype=DTYPE),
        chord="1.0",
        centerline_x="-0.25",
        centerline_z="0.0",
        twist="0.0",
    )
    tail = cst_wing(
        af,
        span=torch.tensor([[1.25]], dtype=DTYPE),
        chord="0.5",
        centerline_x="-3.125",
        centerline_z="0.0",
        twist="0.0",
    )
    return [main, tail]


@pytest.mark.slow
def test_lifting_line_longitudinal_stability_cross_validates_asb():
    """Lifting-line longitudinal stability (CLa, Cma, x_np). The nonlinear path
    (solver="nll") cross-validates ASB's NonlinearLiftingLine, finite-differenced
    the same way (a few percent, like the base-coefficient cross-val -- geometry
    and the NeuralFoil size differ per framework). The linear path (solver="ll")
    is smoke-checked for correct signs and a neutral point in the same ballpark.

    Lateral stability through lifting line (a vertical fin, whose load is side
    force from sideslip rather than lift from alpha) is intentionally out of
    scope -- use solver="vlm" for Cnb / Clb / x_np_lateral."""
    velocity, alpha_deg, n_span = 50.0, 4.0, 12
    s_ref, c_ref, b_ref = 6.0, 1.0, 6.0
    up, lo, fd = 0.15, -0.05, 1e-3

    # ASB NonlinearLiftingLine, finite-differenced in alpha for the reference.
    af = asb.KulfanAirfoil(
        name="m",
        upper_weights=np.full(8, up),
        lower_weights=np.full(8, lo),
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

    def _asb_run(a):
        op = asb.OperatingPoint(
            atmosphere=asb.Atmosphere(altitude=0), velocity=velocity, alpha=a, beta=0
        )
        return asb.NonlinearLiftingLine(
            airplane=airplane, op_point=op, spanwise_resolution=n_span, verbose=False
        ).run()

    r0, r1 = _asb_run(alpha_deg), _asb_run(alpha_deg + fd)
    ref_CLa = (float(r1["CL"]) - float(r0["CL"])) / fd * _RAD2DEG
    ref_Cma = (float(r1["Cm"]) - float(r0["Cm"])) / fd * _RAD2DEG
    ref_xnp = 0.0 - ref_Cma * (c_ref / ref_CLa)

    src = _wing_tail_cst()
    common = {
        "velocity": velocity,
        "alpha_deg": alpha_deg,
        "beta_deg": 0.0,
        "beta_derivatives": False,
        "n_span": n_span,
        "symmetric": True,
        "s_ref": s_ref,
        "c_ref": c_ref,
        "b_ref": b_ref,
        "xyz_ref": torch.zeros(1, 3, dtype=DTYPE),
    }

    nll = stability_derivatives(src, solver="nll", **common)
    assert float(nll.CLa) == pytest.approx(ref_CLa, rel=0.05)
    assert float(nll.Cma) == pytest.approx(ref_Cma, rel=0.05)
    assert float(nll.x_np) == pytest.approx(ref_xnp, rel=0.05)

    ll = stability_derivatives(src, solver="ll", **common)
    assert float(ll.CLa) > 0
    assert float(ll.Cma) < 0  # aft tail -> statically stable
    assert float(ll.x_np) == pytest.approx(ref_xnp, rel=0.20)  # ballpark vs nonlinear


def test_x_cg_requires_alpha():
    """x_cg without alpha_derivatives=True is a usage error (static margin needs
    the longitudinal neutral point), not a silently dropped field."""
    with pytest.raises(ValueError, match="alpha_derivatives=True"):
        stability_derivatives(
            _wing_fin_cst(torch.tensor([[1.5]], dtype=DTYPE)),
            velocity=50.0,
            alpha_deg=3.0,
            beta_deg=4.0,
            alpha_derivatives=False,
            beta_derivatives=True,
            x_cg=torch.tensor([0.1], dtype=DTYPE),
            n_span=6,
            n_chord=2,
            symmetric=[True, False],
            s_ref=4.0,
            c_ref=1.0,
            b_ref=4.0,
            xyz_ref=torch.zeros(1, 3, dtype=DTYPE),
        )


def _base_common():
    return {
        "velocity": 50.0,
        "alpha_deg": 4.0,
        "beta_deg": 2.0,
        "n_span": 6,
        "n_chord": 2,
        "symmetric": [True, False],
        "s_ref": 4.0,
        "c_ref": 1.0,
        "b_ref": 4.0,
        "xyz_ref": torch.zeros(1, 3, dtype=DTYPE),
    }


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_base_result_always_returned_and_drawable():
    """``base`` is always populated with the unperturbed solve as a drawable
    result whose coefficients match the StabilityResult's base coefficients."""
    out = stability_derivatives(
        _wing_fin_cst(torch.tensor([[1.5]], dtype=DTYPE)), **_base_common()
    )
    assert out.base is not None
    assert callable(out.base.add_to_plotter)
    assert "cp" in out.base.outputs  # the field the GUI overlay colors by
    # The drawable's base coefficient equals the StabilityResult's, same solve.
    assert float(out.base.CL) == pytest.approx(float(out.CL), rel=1e-9, abs=1e-9)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_base_only_no_derivatives():
    """With both derivative switches off, no perturbed solve runs: the base
    coefficients and ``base`` come back, every derivative field is ``None``."""
    out = stability_derivatives(
        _wing_fin_cst(torch.tensor([[1.5]], dtype=DTYPE)),
        alpha_derivatives=False,
        beta_derivatives=False,
        **_base_common(),
    )
    assert out.base is not None
    assert out.CL is not None  # base coefficients still present
    for key in ("CLa", "Cma", "CYb", "Cnb", "x_np", "x_np_lateral", "static_margin"):
        assert getattr(out, key) is None, key
