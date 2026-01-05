"""Tests for sdf_overlap_integral_swept."""

import pytest
import torch

from torchcad.measure.overlap import (
    _path_translations_batch,
    _path_v_max,
    _trapezoidal_weights,
    sdf_overlap_integral_swept,
)
from torchcad.stdlib.primitives import box
from torchcad.transform.paths import CubicBezierPath, LinearPath

DEVICE = "cpu"
BAND = 0.002


def tv(*vals: float) -> torch.Tensor:
    return torch.tensor([list(vals)], dtype=torch.float32, device=DEVICE)


def bnd(*vals: float) -> torch.Tensor:
    return torch.tensor(list(vals), dtype=torch.float32, device=DEVICE)


# ─── Fixture shapes ───────────────────────────────────────────────────────────


def box_in_box():
    """Battery [-0.2,0.4]^3 fully inside cavity [-0.5,0.5]^3. No protrusion."""
    bat = box(min=tv(-0.2, -0.2, -0.2), max=tv(0.4, 0.4, 0.4))
    cav = box(min=tv(-0.5, -0.5, -0.5), max=tv(0.5, 0.5, 0.5))
    return bat, cav


def box_protrude():
    """Battery [0,0.8]x[-0.3,0.3]^2 protruding through x=0.5 face of cavity."""
    bat = box(min=tv(0.0, -0.3, -0.3), max=tv(0.8, 0.3, 0.3))
    cav = box(min=tv(-0.5, -0.5, -0.5), max=tv(0.5, 0.5, 0.5))
    return bat, cav


# ─── Basic tests ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("mode", ["grid", "hexadecatree"])
def test_zero_cost_fully_inside(mode):
    """Battery fully inside cavity for all t → swept cost ≈ 0."""
    bat, cav = box_in_box()
    path = LinearPath(translate_by=tv(0.0, 0.0, 0.0))
    result = sdf_overlap_integral_swept(
        bat,
        cav,
        path,
        bnd(-0.5, -0.5, -0.5),
        bnd(0.5, 0.5, 0.5),
        n_frames=8,
        mode=mode,
        band=BAND,
    )
    assert result.value.shape == (1,)
    assert result.value.item() < 1e-6, f"Expected ~0, got {result.value.item()}"


def test_monotone_convergence():
    """Grid mode: value is nonneg and runs without error for increasing n_frames."""
    bat, cav = box_protrude()
    path = LinearPath(translate_by=tv(-0.3, 0.0, 0.0))
    bounds_min = bnd(-0.5, -0.5, -0.5)
    bounds_max = bnd(0.8, 0.5, 0.5)
    for n in [4, 8, 16, 32]:
        result = sdf_overlap_integral_swept(
            bat,
            cav,
            path,
            bounds_min,
            bounds_max,
            n_frames=n,
            mode="grid",
            band=BAND,
        )
        val = result.value.item()
        assert val >= 0, f"Negative cost at n={n}: {val}"


def test_velocity_weight_effect():
    """velocity_weight=True/False differ for a non-uniform-speed Bezier path."""
    bat, cav = box_protrude()
    path = CubicBezierPath(
        p1=tv(0.0, 0.0, 0.1),
        p2=tv(-0.1, 0.0, 0.3),
        p3=tv(-0.3, 0.0, 0.0),
    )
    bounds_min = bnd(-0.5, -0.5, -0.5)
    bounds_max = bnd(0.8, 0.5, 0.5)
    r_w = sdf_overlap_integral_swept(
        bat,
        cav,
        path,
        bounds_min,
        bounds_max,
        n_frames=16,
        mode="grid",
        band=BAND,
        velocity_weight=True,
    )
    r_u = sdf_overlap_integral_swept(
        bat,
        cav,
        path,
        bounds_min,
        bounds_max,
        n_frames=16,
        mode="grid",
        band=BAND,
        velocity_weight=False,
    )
    assert abs(r_w.value.item() - r_u.value.item()) > 1e-7


def test_grid_vs_hexa_agree_large_protrusion():
    """Grid and hexadecatree give nonzero cost for a path with large sustained protrusion."""
    bat, cav = box_protrude()
    # Battery stays protruding throughout: translate slightly but remains outside cavity
    path = LinearPath(translate_by=tv(-0.1, 0.0, 0.0))
    bounds_min = bnd(0.0, -0.3, -0.3)
    bounds_max = bnd(0.8, 0.3, 0.3)
    r_g = sdf_overlap_integral_swept(
        bat,
        cav,
        path,
        bounds_min,
        bounds_max,
        n_frames=32,
        mode="grid",
        base_res=31,
        band=BAND,
    )
    r_h = sdf_overlap_integral_swept(
        bat,
        cav,
        path,
        bounds_min,
        bounds_max,
        n_frames=8,
        mode="hexadecatree",
        base_res=9,
        levels=4,
        band=BAND,
    )
    vg = r_g.value.item()
    vh = r_h.value.item()
    assert vg > 0, f"Expected nonzero grid value, got {vg}"
    assert vh > 0, f"Expected nonzero hexa value, got {vh}"
    rel = abs(vg - vh) / (abs(vg) + 1e-12)
    assert rel < 0.20, (
        f"Grid/hexa disagree: grid={vg:.4e}, hexa={vh:.4e}, rel={rel:.1%}"
    )


def test_gradient_flows():
    """Autograd: gradient w.r.t. path parameters is nonzero when overlap exists."""
    bat, cav = box_protrude()
    # Small motion: battery stays protruding throughout; gradient flows via sdf_b(centers + trans*t)
    trans = torch.tensor([[0.05, 0.0, 0.0]], dtype=torch.float32, requires_grad=True)
    path = LinearPath(translate_by=trans)
    bounds_min = bnd(0.0, -0.3, -0.3)
    bounds_max = bnd(0.8, 0.3, 0.3)
    result = sdf_overlap_integral_swept(
        bat,
        cav,
        path,
        bounds_min,
        bounds_max,
        n_frames=8,
        mode="grid",
        base_res=15,
        band=BAND,
    )
    result.value.sum().backward()
    assert trans.grad is not None
    assert trans.grad.abs().sum().item() > 1e-8, "Expected nonzero gradient"


def test_zero_gradient_when_inside():
    """Fully inside: cost=0 → gradient ≈ 0."""
    bat, cav = box_in_box()
    trans = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32, requires_grad=True)
    path = LinearPath(translate_by=trans)
    result = sdf_overlap_integral_swept(
        bat,
        cav,
        path,
        bnd(-0.5, -0.5, -0.5),
        bnd(0.5, 0.5, 0.5),
        n_frames=8,
        mode="grid",
        base_res=15,
        band=BAND,
    )
    result.value.sum().backward()
    grad_norm = trans.grad.abs().sum().item() if trans.grad is not None else 0.0
    assert grad_norm < 1e-4, f"Expected near-zero gradient, got {grad_norm}"


def test_linear_path_uniform_weights():
    """LinearPath: interior velocity weights are all equal (uniform speed)."""
    path = LinearPath(translate_by=tv(1.0, 0.0, 0.0))
    t_vals = torch.linspace(0, 1, 16)
    all_trans = _path_translations_batch(path, t_vals)  # [1, 16, 3]
    w = _trapezoidal_weights(all_trans)  # [1, 16]
    inner = w[0, 1:-1]
    assert torch.allclose(inner, inner[0].expand_as(inner), rtol=1e-4), (
        "Interior weights not uniform for LinearPath"
    )


# ─── Audit correction tests ───────────────────────────────────────────────────


def test_worst_overlap_at_t0():
    """Overlap only at t=0 → cost must be nonzero (A1 quadrature trapezoidal fix)."""
    bat, cav = box_protrude()
    # Battery starts protruding at t=0, translate -0.5 in x to go inside by t=1
    path = LinearPath(translate_by=tv(-0.5, 0.0, 0.0))
    bounds_min = bnd(-0.5, -0.5, -0.5)
    bounds_max = bnd(0.8, 0.5, 0.5)
    result = sdf_overlap_integral_swept(
        bat,
        cav,
        path,
        bounds_min,
        bounds_max,
        n_frames=16,
        mode="grid",
        base_res=21,
        band=BAND,
    )
    assert result.value.item() > 1e-5, (
        f"Expected nonzero cost (overlap at t=0), got {result.value.item()}"
    )


def test_cost_increases_with_protrusion():
    """Cost increases as battery protrudes further (A2 sign check).

    bounds = battery body AABB so more protrusion -> more cells in violated region.
    Moving path keeps arc-length nonzero.
    """
    cav = box(min=tv(-0.5, -0.5, -0.5), max=tv(0.5, 0.5, 0.5))
    path = LinearPath(
        translate_by=tv(-0.05, 0.0, 0.0)
    )  # small motion, stays protruding
    vals = []
    for protrusion in [0.05, 0.15, 0.30]:
        max_x = 0.5 + protrusion
        bat = box(min=tv(-0.3, -0.3, -0.3), max=tv(max_x, 0.3, 0.3))
        r = sdf_overlap_integral_swept(
            bat,
            cav,
            path,
            bnd(-0.3, -0.3, -0.3),
            bnd(max_x, 0.3, 0.3),
            n_frames=8,
            mode="grid",
            base_res=21,
            band=BAND,
        )
        vals.append(r.value.item())
    assert vals[0] < vals[1] < vals[2], f"Cost not monotone in protrusion: {vals}"


def test_vmax_control_polygon_bound():
    """Control-polygon v_max >= brute-force sampled max for curvy Bezier (A3)."""
    path = CubicBezierPath(
        p1=tv(0.3, 0.0, 0.5),
        p2=tv(0.8, 0.0, 0.2),
        p3=tv(0.5, 0.0, 0.9),
    )
    v_max_bound = _path_v_max(path).item()

    # Brute-force derivative of B(t) = 3(1-t)^2*t*p1 + 3(1-t)*t^2*p2 + t^3*p3
    # B'(t) = [3(1-t)^2 - 6(1-t)*t]*p1 + [6(1-t)*t - 3*t^2]*p2 + 3*t^2*p3
    t = torch.linspace(0, 1, 10000)
    omt = 1 - t
    p1 = path.p1[0]  # [3]
    p2 = path.p2[0]
    p3 = path.p3[0]
    w1 = 3 * omt**2 - 6 * omt * t  # [N]
    w2 = 6 * omt * t - 3 * t**2
    w3 = 3 * t**2
    deriv = (
        w1[:, None] * p1[None, :]
        + w2[:, None] * p2[None, :]
        + w3[:, None] * p3[None, :]
    )
    v_max_brute = deriv.norm(dim=-1).max().item()

    assert v_max_bound >= v_max_brute * 0.99, (
        f"Control-polygon bound {v_max_bound:.4f} < brute-force {v_max_brute:.4f}"
    )


def test_rotation_guard():
    """Path with rotation raises NotImplementedError (E1)."""
    bat, cav = box_in_box()
    path = LinearPath(
        translate_by=tv(0.1, 0.0, 0.0),
        rotate_by_axis="z",
        rotate_by_angle=torch.tensor([[10.0]]),
    )
    with pytest.raises(NotImplementedError):
        sdf_overlap_integral_swept(
            bat,
            cav,
            path,
            bnd(-0.5, -0.5, -0.5),
            bnd(0.5, 0.5, 0.5),
        )


def test_batch_size_3():
    """B=3 batch: output shape [3] (B1 bounds shape check)."""
    B = 3
    bat = box(
        min=torch.tensor([[-0.2, -0.2, -0.2]] * B),
        max=torch.tensor([[0.8, 0.3, 0.3]] * B),
    )
    cav = box(
        min=torch.tensor([[-0.5, -0.5, -0.5]] * B),
        max=torch.tensor([[0.5, 0.5, 0.5]] * B),
    )
    path = LinearPath(translate_by=torch.zeros(B, 3))
    result = sdf_overlap_integral_swept(
        bat,
        cav,
        path,
        bnd(-0.5, -0.5, -0.5),
        bnd(0.8, 0.5, 0.5),
        n_frames=8,
        mode="grid",
        base_res=9,
        band=BAND,
    )
    assert result.value.shape == (B,), f"Expected ({B},), got {result.value.shape}"


def test_keepout_relation():
    """relation='keepout': cost > 0 when shapes overlap."""
    shape_a = box(min=tv(0.0, 0.0, 0.0), max=tv(1.0, 1.0, 1.0))
    shape_b = box(min=tv(0.5, 0.5, 0.5), max=tv(1.5, 1.5, 1.5))
    path = LinearPath(translate_by=tv(0.01, 0.0, 0.0))
    r = sdf_overlap_integral_swept(
        shape_a,
        shape_b,
        path,
        bnd(0.0, 0.0, 0.0),
        bnd(1.0, 1.0, 1.0),
        n_frames=8,
        mode="grid",
        base_res=15,
        band=BAND,
        relation="keepout",
    )
    assert r.value.item() > 1e-6, f"Expected keepout cost > 0, got {r.value.item()}"


def test_hexadecatree_accuracy_large_protrusion():
    """Hexadecatree: <15% error vs reference for large protrusion swept path."""
    bat = box(min=tv(0.0, -0.3, -0.3), max=tv(0.8, 0.3, 0.3))
    cav = box(min=tv(-0.5, -0.5, -0.5), max=tv(0.5, 0.5, 0.5))
    path = LinearPath(translate_by=tv(-0.5, 0.0, 0.0))
    bounds_min = bnd(0.0, -0.3, -0.3)
    bounds_max = bnd(0.8, 0.3, 0.3)
    ref = sdf_overlap_integral_swept(
        bat,
        cav,
        path,
        bounds_min,
        bounds_max,
        n_frames=64,
        mode="grid",
        base_res=51,
        band=BAND,
    )
    hexa = sdf_overlap_integral_swept(
        bat,
        cav,
        path,
        bounds_min,
        bounds_max,
        n_frames=8,
        mode="hexadecatree",
        base_res=9,
        levels=4,
        band=BAND,
    )
    ref_v = ref.value.item()
    hexa_v = hexa.value.item()
    rel_err = abs(hexa_v - ref_v) / (abs(ref_v) + 1e-12)
    assert ref_v > 1e-5, f"Reference should be nonzero, got {ref_v}"
    assert rel_err < 0.15, (
        f"Hexadecatree error {rel_err:.1%} > 15% (ref={ref_v:.5f}, hexa={hexa_v:.5f})"
    )


def test_hexadecatree_finds_subgrid_protrusion():
    """Hexadecatree finds sub-grid protrusion that dense grid at base_res=9 misses."""
    bat = box(min=tv(0.0, 0.0, 0.0), max=tv(1.0, 0.3, 0.5))
    cav = box(min=tv(-5.0, -5.0, -5.0), max=tv(0.99, 5.0, 5.0))
    path = LinearPath(translate_by=tv(0.0, 0.0, 0.0))
    bounds_min = bnd(0.0, 0.0, 0.0)
    bounds_max = bnd(1.0, 0.3, 0.5)

    r_dense = sdf_overlap_integral_swept(
        bat,
        cav,
        path,
        bounds_min,
        bounds_max,
        n_frames=4,
        mode="grid",
        base_res=9,
        band=BAND,
        velocity_weight=False,
    )
    r_hexa = sdf_overlap_integral_swept(
        bat,
        cav,
        path,
        bounds_min,
        bounds_max,
        n_frames=8,
        mode="hexadecatree",
        base_res=9,
        levels=4,
        step=1,
        band=BAND,
        velocity_weight=False,
    )
    assert r_dense.value.item() == 0.0, (
        f"Expected dense grid to miss, got {r_dense.value.item()}"
    )
    assert r_hexa.value.item() > 1e-8, (
        f"Expected hexa to find protrusion, got {r_hexa.value.item()}"
    )


# ─── Hexadecatree t_worst ───────────────────────────────────────────────────


@pytest.mark.parametrize("mode", ["grid", "hexadecatree"])
def test_t_worst_returned_both_modes(mode):
    """Both modes report a t_worst in [0, 1] (hexadecatree previously None)."""
    bat, cav = box_protrude()
    path = LinearPath(translate_by=tv(-0.5, 0.0, 0.0))
    result = sdf_overlap_integral_swept(
        bat,
        cav,
        path,
        bnd(-0.5, -0.5, -0.5),
        bnd(0.8, 0.5, 0.5),
        n_frames=16,
        mode=mode,
        base_res=21,
        levels=4,
        band=BAND,
    )
    assert result.t_worst is not None
    tw = result.t_worst.item()
    assert 0.0 <= tw <= 1.0, f"t_worst out of range: {tw}"


def test_hexadecatree_t_worst_tracks_protrusion_end():
    """Battery starts inside (t=0), protrudes by t=1 → worst t near the end."""
    cav = box(min=tv(-0.5, -0.5, -0.5), max=tv(0.5, 0.5, 0.5))
    bat = box(min=tv(-0.3, -0.3, -0.3), max=tv(0.3, 0.3, 0.3))  # inside at t=0
    path = LinearPath(translate_by=tv(0.6, 0.0, 0.0))  # slides out +x → protrudes
    result = sdf_overlap_integral_swept(
        bat,
        cav,
        path,
        bnd(-0.3, -0.3, -0.3),
        bnd(0.3, 0.3, 0.3),
        mode="hexadecatree",
        relation="contain",  # A must stay inside B; protruding out costs
        base_res=11,
        levels=3,
        n_t_init=6,
        band=BAND,
    )
    assert result.t_worst.item() > 0.5, (
        f"Worst overlap should be late (protrusion grows), got {result.t_worst.item()}"
    )


def test_hexadecatree_t_worst_batched_independent():
    """B=2 with obstacles at different positions → independent per-batch t_worst.

    Stack two static obstacles into the batch dim (the pattern the sequence-aware
    swept solve uses): a near obstacle is hit early, a far one late.
    """
    from torchcad.core import Shape

    O = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32)
    moving = box(min=tv(-0.2, -0.2, -0.2), max=tv(0.2, 0.2, 0.2))
    near = box(min=tv(0.1, -0.3, -0.3), max=tv(0.5, 0.3, 0.3))  # hit early
    far = box(min=tv(0.7, -0.3, -0.3), max=tv(1.1, 0.3, 0.3))  # hit late
    _ = O

    b_stack = Shape(
        lambda p: torch.cat([near(p[0:1]), far(p[1:2])], dim=0), batch_size=2
    )

    def a_bcast(p):
        b, k, _ = p.shape
        return moving(p.reshape(1, b * k, 3)).reshape(b, k)

    a_stack = Shape(a_bcast, batch_size=2)
    path = LinearPath(translate_by=tv(1.0, 0.0, 0.0).repeat(2, 1))
    result = sdf_overlap_integral_swept(
        a_stack,
        b_stack,
        path,
        bnd(-0.2, -0.2, -0.2),
        bnd(0.2, 0.2, 0.2),
        mode="hexadecatree",
        relation="keepout",
        base_res=11,
        levels=3,
        n_t_init=6,
        band=BAND,
    )
    tw = result.t_worst
    assert tw[0] < tw[1], f"Near obstacle should peak earlier than far: {tw.tolist()}"


# ─── Program-level sequence-aware swept overlap ─────────────────────────────


def _disassembly_program():
    """mover sweeps +z; 'early' (declared first) is held at its own t=1 → [0,0,3],
    landing dead in the mover's +z sweep corridor (deep overlap near t=0.5)."""
    from torchcad.program import CADProgram

    config = {
        "bounds": {
            "x": [-2.0, 7.0],
            "y": [-2.0, 2.0],
            "z": [-2.0, 7.0],
            "resolution": 16,
            "batch_size": 1,
        },
        "shapes": {
            "mover": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "early": {"type": "sphere", "radius": 1.0, "center": [6, 0, 3]},
        },
        "paths": {
            "early_path": {
                "type": "linear",
                "shape": "early",
                "translate_by": [-6.0, 0.0, 0.0],
            },
            "extract": {
                "type": "linear",
                "shape": "mover",
                "translate_by": [0.0, 0.0, 6.0],
            },
        },
        "output": ["mover", "early"],
    }
    return CADProgram(config, {})


@pytest.mark.parametrize("mode", ["grid", "hexadecatree"])
def test_swept_sequence_poses_earlier_step_at_t1(mode):
    """Sequence-aware swept CHOMP: 'early' posed at t=1 collides with the sweep."""
    from torchcad.measure.overlap import SweptOverlapSequenceResult

    prog = _disassembly_program()
    res = prog.overlap_integral_swept_sequence(
        "extract",
        mode=mode,
        relation="keepout",
        kind="depth",
        base_res=15,
        levels=3,
        n_t_init=8,
    )
    assert isinstance(res, SweptOverlapSequenceResult)
    assert res.bodies == ["early"]  # only other body; posed at its t=1
    body, value, t_star = res.worst()
    assert body == "early"
    assert value > 0.0, f"expected nonzero keepout overlap, got {value}"
    # mover (+z sweep) and the posed 'early' at [0,0,3] coincide near t=0.5.
    assert abs(t_star - 0.5) < 0.1, f"worst t should be mid-sweep, got {t_star}"


def test_swept_sequence_empty_when_no_other_bodies():
    """A lone moving body has no statics → empty result (no .worst())."""
    from torchcad.program import CADProgram

    config = {
        "bounds": {
            "x": [-2.0, 2.0],
            "y": [-2.0, 2.0],
            "z": [-2.0, 7.0],
            "resolution": 16,
            "batch_size": 1,
        },
        "shapes": {"mover": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}},
        "paths": {
            "extract": {
                "type": "linear",
                "shape": "mover",
                "translate_by": [0.0, 0.0, 6.0],
            }
        },
        "output": ["mover"],
    }
    prog = CADProgram(config, {})
    res = prog.overlap_integral_swept_sequence("extract")
    assert res.bodies == []
    with pytest.raises(ValueError):
        res.worst()


def test_swept_sequence_unknown_path_raises():
    prog = _disassembly_program()
    with pytest.raises(ValueError):
        prog.overlap_integral_swept_sequence("nope")


def test_sequence_at_t_overlap_peaks_midsweep():
    """Single-pose sequence overlap: mover meets 'early' (at [0,0,3]) near t=0.5.

    At t=0 the mover is at the origin, 3 units clear of 'early' → keepout cost 0;
    at t=0.5 it sits on top of 'early' → large keepout overlap. Confirms posing
    propagates into the static measure (the GUI 'Compute' button's metric).
    """
    from torchcad.measure.overlap import SweptOverlapSequenceResult

    prog = _disassembly_program()
    r0 = prog.overlap_sequence_at_t(
        "extract", 0.0, relation="keepout", kind="depth", band=0.01, base_res=15
    )
    rmid = prog.overlap_sequence_at_t(
        "extract", 0.5, relation="keepout", kind="depth", band=0.01, base_res=15
    )
    assert isinstance(r0, SweptOverlapSequenceResult)
    assert r0.bodies == ["early"]
    # t_worst is the frozen pose parameter for every body.
    assert pytest.approx(0.5) == float(rmid.t_worst[0])
    assert float(r0.value.sum()) < 1e-3, f"clear at t=0, got {float(r0.value.sum())}"
    assert float(rmid.value.sum()) > float(r0.value.sum())


def test_sequence_at_t_empty_when_no_other_bodies():
    """A lone moving body has no statics → empty result."""
    from torchcad.program import CADProgram

    config = {
        "bounds": {
            "x": [-2.0, 2.0],
            "y": [-2.0, 2.0],
            "z": [-2.0, 7.0],
            "resolution": 16,
            "batch_size": 1,
        },
        "shapes": {"mover": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}},
        "paths": {
            "extract": {
                "type": "linear",
                "shape": "mover",
                "translate_by": [0.0, 0.0, 6.0],
            }
        },
        "output": ["mover"],
    }
    prog = CADProgram(config, {})
    res = prog.overlap_sequence_at_t("extract", 0.5)
    assert res.bodies == []
    assert res.value.numel() == 0


def test_sequence_at_t_unknown_path_raises():
    prog = _disassembly_program()
    with pytest.raises(ValueError):
        prog.overlap_sequence_at_t("nope", 0.5)
