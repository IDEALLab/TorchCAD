#!/usr/bin/env python3
"""Benchmark: grid vs hexadecatree for sdf_overlap_integral_swept.

3 cases x 2 modes x swept configs. Reference: dense grid n_frames=64, base_res=51.

Usage:
    python scripts/benchmark_overlap_swept.py
"""

import time
from dataclasses import dataclass

import torch

from torchcad.measure.overlap import sdf_overlap_integral_swept
from torchcad.stdlib.primitives import box
from torchcad.transform.paths import CubicBezierPath, LinearPath

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BAND = 0.002
N_WARMUP = 3
N_TIMING = 5


def tv(*vals):
    return torch.tensor([list(vals)], dtype=torch.float32, device=DEVICE)


def bnd(*vals):
    return torch.tensor(list(vals), dtype=torch.float32, device=DEVICE)


@dataclass
class Case:
    label: str
    shape_a: object
    shape_b: object
    path: object
    bounds_min: torch.Tensor
    bounds_max: torch.Tensor
    note: str = ""


def make_cases():
    # Case 1: static path, large protrusion (30% face)
    c1_bat = box(min=tv(-0.2, -0.5, -0.5), max=tv(0.8, 0.5, 0.5))
    c1_cav = box(min=tv(-0.5, -0.5, -0.5), max=tv(0.5, 0.5, 0.5))
    c1_path = LinearPath(translate_by=tv(0.0, 0.0, 0.0))

    # Case 2: linear path moving from protrusion to safe
    c2_bat = box(min=tv(0.0, -0.3, -0.3), max=tv(0.8, 0.3, 0.3))
    c2_cav = box(min=tv(-0.5, -0.5, -0.5), max=tv(0.5, 0.5, 0.5))
    c2_path = LinearPath(translate_by=tv(-0.5, 0.0, 0.0))

    # Case 3: curvy Bezier path
    c3_bat = box(min=tv(0.0, -0.3, -0.3), max=tv(0.8, 0.3, 0.3))
    c3_cav = box(min=tv(-0.5, -0.5, -0.5), max=tv(0.5, 0.5, 0.5))
    c3_path = CubicBezierPath(
        p1=tv(-0.1, 0.0, 0.05),
        p2=tv(-0.3, 0.0, 0.1),
        p3=tv(-0.5, 0.0, 0.0),
    )

    # Bounds MUST be A's body-frame AABB (not world-space union of A+B).
    # The hexadecatree prunes to A's interior via prune_2; the grid mode integrates
    # the full bounds region.  Using A's AABB makes them agree.
    return [
        Case(
            "static-30pct",
            c1_bat,
            c1_cav,
            c1_path,
            bnd(-0.2, -0.5, -0.5),
            bnd(0.8, 0.5, 0.5),
            "static path; 30% protrusion all frames",
        ),
        Case(
            "linear-sweep",
            c2_bat,
            c2_cav,
            c2_path,
            bnd(0.0, -0.3, -0.3),
            bnd(0.8, 0.3, 0.3),
            "linear path: starts protruding, ends safe",
        ),
        Case(
            "bezier-sweep",
            c3_bat,
            c3_cav,
            c3_path,
            bnd(0.0, -0.3, -0.3),
            bnd(0.8, 0.3, 0.3),
            "curvy Bezier path",
        ),
    ]


def run_timed(case, **kwargs):
    def call():
        return sdf_overlap_integral_swept(
            case.shape_a,
            case.shape_b,
            case.path,
            case.bounds_min,
            case.bounds_max,
            **kwargs,
        ).value.item()

    for _ in range(N_WARMUP):
        call()
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    val = None
    for _ in range(N_TIMING):
        val = call()
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    elapsed = (time.perf_counter() - t0) / N_TIMING * 1000
    return val, elapsed


def run_grad_timed(case, **kwargs):
    """Time fwd+bwd w.r.t. the grad-bearing path control point."""
    if hasattr(case.path, "p3"):
        p_opt = case.path.p3.detach().clone().requires_grad_(True)

        def make_path():
            return CubicBezierPath(
                p1=case.path.p1.detach(),
                p2=case.path.p2.detach(),
                p3=p_opt,
            )
    else:
        p_opt = case.path.translate_by.detach().clone().requires_grad_(True)

        def make_path():
            return LinearPath(translate_by=p_opt)

    def call():
        path_g = make_path()
        r = sdf_overlap_integral_swept(
            case.shape_a,
            case.shape_b,
            path_g,
            case.bounds_min,
            case.bounds_max,
            **kwargs,
        )
        r.value.sum().backward()
        if p_opt.grad is not None:
            p_opt.grad.zero_()

    for _ in range(N_WARMUP):
        call()
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(N_TIMING):
        call()
    if DEVICE == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / N_TIMING * 1000


def main():
    print(f"device={DEVICE}  band={BAND}  N_warmup={N_WARMUP}  N_timing={N_TIMING}")
    ref_kw = {"n_frames": 64, "mode": "grid", "base_res": 51, "band": BAND}
    print(f"ref: {ref_kw}")
    print()

    cases = make_cases()
    configs = [
        ("grid-n8-r21", {"n_frames": 8, "mode": "grid", "base_res": 21, "band": BAND}),
        (
            "grid-n16-r21",
            {"n_frames": 16, "mode": "grid", "base_res": 21, "band": BAND},
        ),
        (
            "grid-n32-r21",
            {"n_frames": 32, "mode": "grid", "base_res": 21, "band": BAND},
        ),
        (
            "grid-n32-r31",
            {"n_frames": 32, "mode": "grid", "base_res": 31, "band": BAND},
        ),
        (
            "hexa-l3-n8",
            {
                "n_frames": 8,
                "mode": "hexadecatree",
                "base_res": 9,
                "levels": 3,
                "band": BAND,
            },
        ),
        (
            "hexa-l4-n8",
            {
                "n_frames": 8,
                "mode": "hexadecatree",
                "base_res": 9,
                "levels": 4,
                "band": BAND,
            },
        ),
        (
            "hexa-l4-s2-n8",
            {
                "n_frames": 8,
                "mode": "hexadecatree",
                "base_res": 9,
                "levels": 4,
                "step": 2,
                "band": BAND,
            },
        ),
    ]

    grad_kw = {"n_frames": 32, "mode": "grid", "base_res": 31, "band": BAND}

    for case in cases:
        print(f"{'=' * 68}")
        print(f"  {case.label}  -  {case.note}")
        print(f"{'=' * 68}")
        ref_val, ref_ms = run_timed(case, **ref_kw)
        print(f"  REF   value={ref_val:.6f}  ({ref_ms:.0f}ms)")
        print()
        hdr = f"  {'config':<18} {'value':>10} {'rel_err%':>9} {'ms':>7}"
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))
        for label, kw in configs:
            try:
                val, ms = run_timed(case, **kw)
                ref = abs(ref_val)
                rel = abs(val - ref_val) / (ref + 1e-12) * 100
                marker = " v" if rel < 5.0 else (" !" if rel > 20.0 else "")
                print(f"  {label:<18} {val:>10.6f} {rel:>8.1f}%{marker:<2} {ms:>7.2f}")
            except Exception as exc:
                print(f"  {label:<18} ERROR: {exc}")

        # gradient timing for grid-n32-r31
        try:
            grad_ms = run_grad_timed(case, **grad_kw)
            _, fwd_ms = run_timed(case, **grad_kw)
            print(
                f"\n  grad (grid-n32-r31): fwd={fwd_ms:.2f}ms  fwd+bwd={grad_ms:.2f}ms"
            )
        except Exception as exc:
            print(f"\n  grad (grid-n32-r31): ERROR: {exc}")
        print()


if __name__ == "__main__":
    main()
