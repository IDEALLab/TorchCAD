"""Tests for the cst_wing primitive (span-function CST wing).

cst_wing sweeps a single constant CST airfoil along arbitrary functions of the
span fraction eta = y/span: chord(eta), centerline_x/z(eta) (the quarter-chord
line) and twist(eta). Providers are expression strings, callables, or [B, 1]
constants. Geometry conventions match trapezoidal_cst_wing: x = chord (LE at
+x), y = span (root y=0, tip y=span), z = thickness/dihedral.

Run with: python -m pytest tests/aero/test_cst_wing.py -v
"""

import math
import os
import sys
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pytest
import torch

from torchcad.expression import parse_span_expression
from torchcad.extralib.aero import (
    cst_airfoil_2d,
    cst_wing,
    solve_wing_lifting_line,
    solve_wing_nonlinear_lifting_line,
    solve_wing_vlm,
    trapezoidal_cst_wing,
)
from torchcad.measure import mesh_summary
from torchcad.mesh import sdf_to_mesh


def _airfoil(tw: float = 0.15, plane: str = "xz", dtype=torch.float32):
    """A symmetric CST airfoil with constant Bernstein weights."""
    w = torch.full((1, 8), tw, dtype=dtype)
    return cst_airfoil_2d(
        upper_weights=w,
        lower_weights=-w,
        leading_edge_weight=torch.zeros(1, 1, dtype=dtype),
        te_thickness=torch.zeros(1, 1, dtype=dtype),
        center=torch.zeros(1, 2, dtype=dtype),
        plane=plane,
    )


def _t(x, dtype=torch.float32):
    return torch.tensor([[float(x)]], dtype=dtype)


def _equivalent_pair(dtype=torch.float64):
    """A trapezoidal wing and the cst_wing that reproduces it (linear providers,
    constant twist). Returns (trapezoidal, cst_wing)."""
    af = _airfoil(0.12, dtype=dtype)
    c_r, c_t, span = 1.0, 0.5, 4.0
    sweep, dih, twist = 18.0, 4.0, -2.0
    trap = trapezoidal_cst_wing(
        af,
        af,
        root_chord=_t(c_r, dtype),
        tip_chord=_t(c_t, dtype),
        span=_t(span, dtype),
        sweep_c4_deg=_t(sweep, dtype),
        dihedral_deg=_t(dih, dtype),
        twist_root_deg=_t(twist, dtype),
        twist_tip_deg=_t(twist, dtype),
    )
    tan_sw = math.tan(math.radians(sweep))
    tan_dih = math.tan(math.radians(dih))
    new = cst_wing(
        af,
        span=_t(span, dtype),
        chord=lambda e: c_r * (1 - e) + c_t * e,
        centerline_x=lambda e: -span * tan_sw * e,
        centerline_z=lambda e: span * tan_dih * e,
        twist=lambda e: torch.as_tensor(twist, dtype=e.dtype, device=e.device),
    )
    return trap, new


# --------------------------------------------------------------------------- #
# SDF behavior
# --------------------------------------------------------------------------- #


def test_inside_outside():
    af = _airfoil()
    wing = cst_wing(
        af,
        span=_t(4.0),
        chord=_t(1.0),
        centerline_x=_t(0.0),
        centerline_z=_t(0.0),
    )
    pts = torch.tensor(
        [
            [
                [0.0, 0.2, 0.0],  # on the chord near the root -> inside
                [0.0, 2.0, 0.0],  # mid-span on the chord -> inside
                [0.0, 0.2, 0.4],  # above the thin airfoil -> outside
                [0.0, 5.0, 0.0],  # beyond the tip (y > span) -> outside
                [0.0, -1.0, 0.0],  # before the root (y < 0) -> outside
            ]
        ]
    )
    sdf = wing(pts)[0]
    assert sdf.shape == (5,)
    assert (sdf[:2] < 0).all(), sdf.tolist()
    assert (sdf[2:] > 0).all(), sdf.tolist()


@pytest.mark.slow
@pytest.mark.xfail(
    strict=True,
    reason="octree and sparse-dmc leave open edges along the thin trailing edge",
)
def test_watertight_mesh():
    af = _airfoil(0.13, dtype=torch.float64)
    wing = cst_wing(
        af,
        span=_t(4.0, torch.float64),
        chord="1.0 * (1 - 0.6*eta)",
        centerline_x="-0.7 * eta",
        centerline_z="0.8 * eta^2",
        twist="-3.0 * eta",
    )
    mr = sdf_to_mesh(
        wing, (-1.6, -0.4, -0.5), (0.4, 4.4, 1.0), 96, "octree", batch_size=1
    )
    summ = mesh_summary(mr.vertices[0], mr.faces[0])
    assert summ["topology"]["watertight"], summ["topology"]


# --------------------------------------------------------------------------- #
# Parity: cst_wing reproduces trapezoidal_cst_wing, and the string and callable
# provider paths agree.
# --------------------------------------------------------------------------- #


def test_parity_with_trapezoidal_sdf():
    trap, new = _equivalent_pair()
    g = torch.rand(1, 5000, 3, dtype=torch.float64)
    g[..., 0] = g[..., 0] * 4.0 - 2.2
    g[..., 1] = g[..., 1] * 5.0 - 0.5
    g[..., 2] = g[..., 2] * 1.4 - 0.7
    assert (trap(g) - new(g)).abs().max().item() < 1e-7


def test_string_provider_matches_callable():
    af = _airfoil(dtype=torch.float64)
    span = 4.0
    callable_wing = cst_wing(
        af,
        span=_t(span, torch.float64),
        chord=lambda e: 1.5 * (1 - 0.65 * e),
        centerline_x=lambda e: -1.05 * e,
        centerline_z=lambda e: 1.2 * e**2,
        twist=lambda e: -3.0 * e,
    )
    string_wing = cst_wing(
        af,
        span=_t(span, torch.float64),
        chord="1.5 * (1 - 0.65*eta)",
        centerline_x="-1.05 * eta",
        centerline_z="1.2 * eta^2",
        twist="-3.0 * eta",
    )
    g = torch.rand(1, 5000, 3, dtype=torch.float64)
    g[..., 0] = g[..., 0] * 4.5 - 2.7
    g[..., 1] = g[..., 1] * 5.0 - 0.5
    g[..., 2] = g[..., 2] * 2.0 - 0.7
    assert (callable_wing(g) - string_wing(g)).abs().max().item() < 1e-9


def test_solver_cl_parity_with_trapezoidal():
    trap, new = _equivalent_pair()
    kw = {"velocity": 25.0, "alpha_deg": 5.0}
    vt = solve_wing_vlm(trap, n_span=10, n_chord=6, **kw)
    vn = solve_wing_vlm(new, n_span=10, n_chord=6, **kw)
    assert abs(vt.CL - vn.CL) < 1e-9, (vt.CL, vn.CL)

    lt = solve_wing_lifting_line(trap, n_span=12, **kw)
    ln = solve_wing_lifting_line(new, n_span=12, **kw)
    assert abs(lt.CL - ln.CL) < 1e-9, (lt.CL, ln.CL)

    nt = solve_wing_nonlinear_lifting_line(trap, n_span=12, **kw)
    nn = solve_wing_nonlinear_lifting_line(new, n_span=12, **kw)
    assert abs(nt.CL - nn.CL) < 1e-7, (nt.CL, nn.CL)


# --------------------------------------------------------------------------- #
# Span-expression provider semantics
# --------------------------------------------------------------------------- #


def test_span_expression_trig_is_in_degrees():
    """sin/cos take degrees (the shared formula convention), so a half sine wave
    over the span is sin(eta*180): 0 at root, peak mid-span, 0 at tip."""
    provider = parse_span_expression("sin(eta*180)")
    v = provider(torch.tensor([[0.0, 0.5, 1.0]]))
    assert abs(v[0, 0].item()) < 1e-6
    assert abs(v[0, 1].item() - 1.0) < 1e-6
    assert abs(v[0, 2].item()) < 1e-6


def test_span_expression_interpolation_helpers():
    provider = parse_span_expression("lerp(2, 6, smoothstep(0.2, 0.8, eta))")
    eta = torch.tensor([[0.0, 0.2, 0.5, 0.8, 1.0]])
    assert torch.allclose(provider(eta), torch.tensor([[2.0, 2.0, 4.0, 6.0, 6.0]]))


def test_empty_expression_raises():
    with pytest.raises(ValueError, match="empty"):
        parse_span_expression("")


# --------------------------------------------------------------------------- #
# Input validation
# --------------------------------------------------------------------------- #


def test_python_float_provider_rejected():
    af = _airfoil()
    with pytest.raises(TypeError, match="expression string"):
        cst_wing(
            af, span=_t(4.0), chord=1.5, centerline_x=_t(0.0), centerline_z=_t(0.0)
        )


def test_negative_span_rejected():
    af = _airfoil()
    with pytest.raises(ValueError, match="span > 0"):
        cst_wing(
            af, span=_t(-1.0), chord=_t(1.0), centerline_x=_t(0.0), centerline_z=_t(0.0)
        )


def test_batch_mismatch_rejected():
    af = _airfoil()
    bad_chord = torch.tensor([[1.0], [0.8]])  # batch 2 vs span batch 1
    with pytest.raises(ValueError, match="batch size"):
        cst_wing(
            af,
            span=_t(4.0),
            chord=bad_chord,
            centerline_x=_t(0.0),
            centerline_z=_t(0.0),
        )


def test_airfoil_without_cst_params_rejected():
    not_an_airfoil = cst_wing  # any object lacking cst_params
    with pytest.raises((ValueError, AttributeError, TypeError)):
        cst_wing(
            not_an_airfoil,
            span=_t(4.0),
            chord=_t(1.0),
            centerline_x=_t(0.0),
            centerline_z=_t(0.0),
        )


# --------------------------------------------------------------------------- #
# YAML round-trip
# --------------------------------------------------------------------------- #


def test_yaml_example_loads_and_is_finite():
    from torchcad.program import CADProgram

    path = (
        Path(__file__).parent.parent.parent / "tests/programs/aero/yaml/cst_wing.yaml"
    )
    prog = CADProgram.load_from_yaml(path)
    prog._build_shapes()
    wing = prog.get_shape("wing")
    pts = torch.rand(1, 200, 3) * 5.0 - 1.0
    sdf = wing(pts)
    assert torch.isfinite(sdf).all()
    # The provider attributes are wired (so VLM/LL would work on the loaded wing).
    assert hasattr(wing, "_sample_sections")
    assert hasattr(wing, "wing_span")


# --------------------------------------------------------------------------- #
# $param-driven span functions (program params -> span expressions)
# --------------------------------------------------------------------------- #


def _param_wing_config(batch_size: int = 1) -> dict:
    """A cst_wing config whose span functions reference $taper / $sweep_amp so
    they can be driven from program params (plain load or with_params)."""
    return {
        "name": "param_wing",
        "bounds": {
            "x": [-3.0, 1.0],
            "y": [-0.5, 4.5],
            "z": [-1.0, 1.5],
            "resolution": 32,
            "batch_size": batch_size,
        },
        "params": {"taper": 0.65, "sweep_amp": 1.05},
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
            "wing": {
                "type": "cst_wing",
                "airfoil": "airfoil",
                "span": 4.0,
                "chord": "1.5 * (1 - eta*$taper)",
                "centerline_x": "-$sweep_amp * eta",
                "centerline_z": "0.0",
                "twist": "0.0",
            },
        },
        "output": "wing",
    }


def test_parse_span_expression_with_params():
    """parse_span_expression resolves $name from a params dict alongside eta."""
    params = {"c0": torch.tensor([[1.5]]), "taper": torch.tensor([[0.65]])}
    provider = parse_span_expression("$c0 * (1 - $taper*eta)", params)
    eta = torch.tensor([[0.0, 0.5, 1.0]])
    expect = 1.5 * (1 - 0.65 * eta)
    assert torch.allclose(provider(eta), expect)


def test_yaml_param_span_function_matches_literal():
    """A $param-driven span function loaded from a program reproduces the wing
    built with the equivalent numeric-literal expression (B=1)."""
    from torchcad.program import CADProgram

    cfg = _param_wing_config()
    prog = CADProgram(cfg, cfg["params"])
    wing = prog.get_shape("wing")

    af = _airfoil(0.15)
    ref = cst_wing(
        af,
        span=_t(4.0),
        chord="1.5 * (1 - eta*0.65)",
        centerline_x="-1.05 * eta",
        centerline_z="0.0",
        twist="0.0",
    )
    g = torch.rand(1, 3000, 3) * 4.0 - 1.0
    assert (wing(g) - ref(g)).abs().max().item() < 1e-6


def test_with_params_drives_span_functions_batched():
    """CADProgram.with_params([B,1] coeffs) drives span-function coefficients;
    each row matches a single-row reference wing built from that row's values."""
    from torchcad.program import CADProgram

    cfg = _param_wing_config()
    prog = CADProgram(cfg, cfg["params"])
    rows = [(0.65, 1.05), (0.40, 0.50)]
    batched = prog.with_params(
        taper=torch.tensor([[rows[0][0]], [rows[1][0]]]),
        sweep_amp=torch.tensor([[rows[0][1]], [rows[1][1]]]),
    )
    wing = batched.get_shape("wing")

    g = torch.rand(1, 2000, 3) * 4.0 - 1.0
    out = wing(g)
    assert out.shape[0] == 2  # span functions made the wing batched

    af = _airfoil(0.15)
    for i, (tp, sw) in enumerate(rows):
        ref = cst_wing(
            af,
            span=_t(4.0),
            chord=f"1.5 * (1 - eta*{tp})",
            centerline_x=f"-{sw} * eta",
            centerline_z="0.0",
            twist="0.0",
        )
        assert (out[i : i + 1] - ref(g)).abs().max().item() < 1e-6, i


# --------------------------------------------------------------------------- #
# Spanwise-varying airfoil (inline per-coefficient CST inputs)
# --------------------------------------------------------------------------- #


def _cst_af(up, lo, le=0.0, te=0.0, dtype=torch.float64):
    """A cst_airfoil_2d from explicit weight lists (plane xz)."""
    return cst_airfoil_2d(
        upper_weights=torch.tensor([up], dtype=dtype),
        lower_weights=torch.tensor([lo], dtype=dtype),
        leading_edge_weight=torch.tensor([[le]], dtype=dtype),
        te_thickness=torch.tensor([[te]], dtype=dtype),
        center=torch.zeros(1, 2, dtype=dtype),
        plane="xz",
    )


def test_inline_constant_matches_airfoil_reference():
    """All-constant inline CST inputs reproduce the equivalent airfoil-reference
    wing bit-for-bit (the constant fast path is shared)."""
    dt = torch.float64
    up = [0.17, 0.16, 0.17, 0.16, 0.17, 0.16, 0.17, 0.16]
    lo = [-v for v in up]
    af = _cst_af(up, lo, le=0.0, te=0.0021, dtype=dt)
    ref = cst_wing(
        af,
        span=_t(4.0, dt),
        chord=_t(1.0, dt),
        centerline_x=_t(0.0, dt),
        centerline_z=_t(0.0, dt),
    )
    inline = cst_wing(
        span=_t(4.0, dt),
        chord=_t(1.0, dt),
        centerline_x=_t(0.0, dt),
        centerline_z=_t(0.0, dt),
        upper_weights=torch.tensor([up], dtype=dt),
        lower_weights=torch.tensor([lo], dtype=dt),
        leading_edge_weight=torch.zeros(1, 1, dtype=dt),
        te_thickness=_t(0.0021, dt),
    )
    g = torch.rand(1, 4000, 3, dtype=dt)
    g[..., 0] = g[..., 0] * 2.4 - 1.4
    g[..., 1] = g[..., 1] * 4.5 - 0.25
    g[..., 2] = g[..., 2] * 1.0 - 0.5
    assert (ref(g) - inline(g)).abs().max().item() == 0.0


def test_paired_airfoil_blend_matches_inline_expressions():
    """The concise paired-airfoil API is identical to explicit coefficient
    interpolation using the same spanwise blend expression."""
    dt = torch.float64
    root_up = [0.12 + 0.005 * i for i in range(8)]
    tip_up = [0.20 - 0.004 * i for i in range(8)]
    root_lo = [-0.10 - 0.003 * i for i in range(8)]
    tip_lo = [-0.18 + 0.002 * i for i in range(8)]
    root = _cst_af(root_up, root_lo, le=0.0, te=0.0, dtype=dt)
    tip = _cst_af(tip_up, tip_lo, le=0.01, te=0.006, dtype=dt)
    blend = "smoothstep(0.15, 0.7, eta)"
    common = {
        "span": _t(4.0, dt),
        "chord": "1.2 - 0.4*eta",
        "centerline_x": "-0.5*eta",
        "centerline_z": "0.1*eta",
        "twist": "-2.0*eta",
    }

    paired = cst_wing(
        root_airfoil=root,
        tip_airfoil=tip,
        airfoil_blend=blend,
        **common,
    )
    inline = cst_wing(
        upper_weights=[
            f"lerp({a}, {b}, {blend})" for a, b in zip(root_up, tip_up, strict=True)
        ],
        lower_weights=[
            f"lerp({a}, {b}, {blend})" for a, b in zip(root_lo, tip_lo, strict=True)
        ],
        leading_edge_weight=f"lerp(0.0, 0.01, {blend})",
        te_thickness=f"lerp(0.0, 0.006, {blend})",
        **common,
    )

    stations = torch.tensor([0.0, 0.15, 0.4, 0.7, 1.0], dtype=dt)
    paired_sections = paired._sample_sections(stations)
    inline_sections = inline._sample_sections(stations)
    for key in (
        "upper_weights",
        "lower_weights",
        "leading_edge_weight",
        "te_thickness",
    ):
        assert torch.allclose(paired_sections[key], inline_sections[key])

    points = torch.rand(1, 4000, 3, dtype=dt)
    points[..., 0] = points[..., 0] * 2.5 - 1.5
    points[..., 1] = points[..., 1] * 4.5 - 0.25
    points[..., 2] = points[..., 2] * 1.0 - 0.4
    assert (paired(points) - inline(points)).abs().max().item() < 1e-12


def test_paired_airfoil_blend_loads_from_yaml():
    from torchcad.program import CADProgram

    section = {
        "type": "cst_airfoil_2d",
        "upper_weights": [0.15] * 8,
        "lower_weights": [-0.15] * 8,
        "leading_edge_weight": 0.0,
        "te_thickness": 0.0,
        "center": [0.0, 0.0],
        "plane": "xz",
    }
    config = {
        "name": "paired_blend",
        "params": {"blend_start": 0.2, "blend_end": 0.8},
        "bounds": {
            "x": [-1, 1],
            "y": [0, 4],
            "z": [-1, 1],
            "resolution": 32,
            "batch_size": 1,
        },
        "shapes": {
            "root": section,
            "tip": {**section, "upper_weights": [0.20] * 8},
            "wing": {
                "type": "cst_wing",
                "root_airfoil": "root",
                "tip_airfoil": "tip",
                "airfoil_blend": "smoothstep($blend_start, $blend_end, eta)",
                "span": 4.0,
                "chord": "1.0",
                "centerline_x": "0.0",
                "centerline_z": "0.0",
            },
        },
        "output": "wing",
    }
    program = CADProgram(config, config["params"])
    wing = program.get_shape("wing")
    sections = wing._sample_sections(torch.tensor([0.0, 0.5, 1.0]))
    assert torch.allclose(
        sections["upper_weights"][0, :, 0], torch.tensor([0.15, 0.175, 0.20])
    )


def test_partial_paired_airfoil_source_raises():
    with pytest.raises(ValueError, match="paired-airfoil.*Missing"):
        cst_wing(
            span=_t(4.0),
            chord=_t(1.0),
            centerline_x=_t(0.0),
            centerline_z=_t(0.0),
            root_airfoil=_airfoil(),
            airfoil_blend="eta",
        )


def _blend(r, t):
    """A clamped-linear eta blend expression from r (eta=0) to t (eta=1)."""
    ramp = "min(max((eta - 0.0) / (1.0 - 0.0), 0.0), 1.0)"
    return f"(1 - {ramp}) * ({r}) + {ramp} * ({t})"


def test_eta_expression_wing_matches_per_station_sections():
    """A wing whose airfoil blends root section R -> tip section T along eta
    reproduces, on each constant-y plane, the constant wing whose airfoil is the
    section blended at that eta (root, mid, tip)."""
    dt = torch.float64
    span = 4.0
    ru = [0.12] * 8
    tu = [0.20] * 8
    rl = [-0.12] * 8
    tl = [-0.20] * 8
    te_r, te_t = 0.0, 0.01
    common = {
        "chord": _t(1.0, dt),
        "centerline_x": _t(0.0, dt),
        "centerline_z": _t(0.0, dt),
        "twist": _t(0.0, dt),
    }
    varying = cst_wing(
        span=_t(span, dt),
        upper_weights=[_blend(ru[i], tu[i]) for i in range(8)],
        lower_weights=[_blend(rl[i], tl[i]) for i in range(8)],
        leading_edge_weight="0.0",
        te_thickness=_blend(te_r, te_t),
        **common,
    )

    def s(e):  # clamped-linear ramp over [0, 1]
        return min(max(e, 0.0), 1.0)

    for e in (0.0, 0.5, 1.0):
        w = s(e)
        bu = [(1 - w) * ru[i] + w * tu[i] for i in range(8)]
        bl = [(1 - w) * rl[i] + w * tl[i] for i in range(8)]
        bte = (1 - w) * te_r + w * te_t
        ref = cst_wing(_cst_af(bu, bl, 0.0, bte, dt), span=_t(span, dt), **common)
        # Points on the y = e*span plane (eta = e exactly).
        pts = torch.rand(1, 1500, 3, dtype=dt)
        pts[..., 0] = pts[..., 0] * 2.0 - 1.2
        pts[..., 1] = e * span
        pts[..., 2] = pts[..., 2] * 0.8 - 0.4
        assert (varying(pts) - ref(pts)).abs().max().item() < 1e-9, e


def test_eta_expression_mid_section_lies_between():
    """The blended thickness at mid-span lies strictly between the root and tip
    section thicknesses (sanity that the blend interpolates)."""
    dt = torch.float64
    span = 4.0
    varying = cst_wing(
        span=_t(span, dt),
        chord=_t(1.0, dt),
        centerline_x=_t(0.0, dt),
        centerline_z=_t(0.0, dt),
        twist=_t(0.0, dt),
        upper_weights=[_blend(0.10, 0.20)] * 8,
        lower_weights=[_blend(-0.10, -0.20)] * 8,
        leading_edge_weight="0.0",
        te_thickness="0.0",
    )
    st = varying._sample_sections(torch.tensor([0.0, 0.5, 1.0], dtype=dt))
    u = st["upper_weights"][0, :, 0]  # [3]
    assert u[0].item() < u[1].item() < u[2].item()


def test_preflight_crossing_surfaces_raises_with_eta():
    """A varying section whose upper surface dips below the lower raises at build
    time, naming the offending eta."""
    with pytest.raises(ValueError, match=r"eta=.*thickness"):
        cst_wing(
            span=_t(4.0),
            chord=_t(1.0),
            centerline_x=_t(0.0),
            centerline_z=_t(0.0),
            upper_weights=["-0.2 + 0.1*eta"] * 8,  # varying, stays below lower
            lower_weights=["0.2"] * 8,
            leading_edge_weight="0.0",
            te_thickness="0.0",
        )


def test_preflight_exempts_constant_inline():
    """An all-constant inline section that crosses is NOT preflighted (the
    constant path is exempt); it builds like a user-specified airfoil."""
    dt = torch.float64
    # Constant [B,K] tensors -> constant fast path, no preflight.
    w = cst_wing(
        span=_t(4.0, dt),
        chord=_t(1.0, dt),
        centerline_x=_t(0.0, dt),
        centerline_z=_t(0.0, dt),
        upper_weights=-0.2 * torch.ones(1, 8, dtype=dt),
        lower_weights=0.2 * torch.ones(1, 8, dtype=dt),
        leading_edge_weight=torch.zeros(1, 1, dtype=dt),
        te_thickness=torch.zeros(1, 1, dtype=dt),
    )
    assert hasattr(w, "_sample_sections")


def test_airfoil_and_inline_mutually_exclusive():
    af = _airfoil()
    with pytest.raises(ValueError, match="not both|EITHER"):
        cst_wing(
            af,
            span=_t(4.0),
            chord=_t(1.0),
            centerline_x=_t(0.0),
            centerline_z=_t(0.0),
            upper_weights=["0.15"] * 8,
            lower_weights=["-0.15"] * 8,
            leading_edge_weight="0.0",
            te_thickness="0.0",
        )


def test_no_section_source_raises():
    with pytest.raises(ValueError, match="section source"):
        cst_wing(
            span=_t(4.0),
            chord=_t(1.0),
            centerline_x=_t(0.0),
            centerline_z=_t(0.0),
        )


def test_partial_inline_inputs_raise():
    with pytest.raises(ValueError, match="all four"):
        cst_wing(
            span=_t(4.0),
            chord=_t(1.0),
            centerline_x=_t(0.0),
            centerline_z=_t(0.0),
            upper_weights=["0.15"] * 8,
            lower_weights=["-0.15"] * 8,
            leading_edge_weight="0.0",  # te_thickness missing
        )


def test_bwb_eta_example_loads_and_vlm_smoke():
    """The worked BWB example loads, passes the preflight, exposes varying
    per-station weights, and runs a VLM solve to a finite CL."""
    from torchcad.program import CADProgram

    path = (
        Path(__file__).parent.parent.parent
        / "tests/programs/aero/yaml/bwb_eta_wing.yaml"
    )
    prog = CADProgram.load_from_yaml(path)
    prog._build_shapes()
    wing = prog.get_shape("wing")

    pts = torch.rand(1, 300, 3) * torch.tensor([2.9, 8.8, 1.6]) + torch.tensor(
        [-2.3, -4.4, -0.8]
    )
    assert torch.isfinite(wing(pts)).all()

    # Per-station upper weights vary from the body to the outboard section.
    st = wing._sample_sections(torch.tensor([0.0, 1.0]))
    assert (st["upper_weights"][0, 0] - st["upper_weights"][0, 1]).abs().max() > 1e-3

    res = solve_wing_vlm(wing, n_span=10, n_chord=6, velocity=25.0, alpha_deg=3.0)
    assert math.isfinite(res.CL)
