#!/usr/bin/env python3
"""
Benchmark: dense uniform grid vs Lipschitz-guided octree for sdf_overlap_integral.

4 static-overlap test cases:
  1. box-in-box, 30% face protrusion    – basic; flat SDF boundary
  2. sphere-in-sphere, partial overlap  – curved SDF boundary
  3. near-tangent, protrusion=band/2    – band-straddling stress; many cells refine
  4. tiny protrusion (0.01), large dom  – dense-miss: protrusion < cell_size@base9; octree finds it

2 metric kinds per case:
  depth/mean/contain  – CHOMP path (production metric)
  volume/mean/contain – GUI sigmoid path

Reference truth: levels=1, base_res=201.

Usage:
    python scripts/benchmark_overlap_grid.py
    python scripts/benchmark_overlap_grid.py --csv /path/to/out.csv
"""

import argparse
import csv
import os
import time
from dataclasses import dataclass
from typing import Any

import torch

from torchcad.core import Shape
from torchcad.measure.overlap import sdf_overlap_integral
from torchcad.stdlib.primitives import box, sphere

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BAND = 0.002  # production CHOMP band from battery-fit
STANDOFF = 0.0
LIPSCHITZ = 1.0
REF_BASE_RES = 201
N_WARMUP = 3
N_TIMING = 7


def tv(*vals: float) -> torch.Tensor:
    """[1, len(vals)] float32 tensor on DEVICE."""
    return torch.tensor([list(vals)], dtype=torch.float32, device=DEVICE)


def bnd(*vals: float) -> torch.Tensor:
    """[3] bound tensor on DEVICE."""
    return torch.tensor(list(vals), dtype=torch.float32, device=DEVICE)


@dataclass
class Case:
    label: str
    shape_a: Shape  # battery (inner body, A)
    shape_b: Shape  # cavity  (outer body, B); A should be inside B
    bounds_min: torch.Tensor
    bounds_max: torch.Tensor
    note: str = ""


def make_cases() -> list[Case]:
    # ── Case 1: box-in-box, 30% face protrusion ────────────────────────────
    # Battery [-0.2, 0.8]³ inside cavity [-0.5, 0.5]³.
    # Right face protrudes: x ∈ [0.5, 0.8], width 0.3.
    # Analytic CHOMP mean ≈ ∫₀^0.3 (u + band/2) du / 1.0 ≈ 0.0453
    c1_bat = box(min=tv(-0.2, -0.5, -0.5), max=tv(0.8, 0.5, 0.5))
    c1_cav = box(min=tv(-0.5, -0.5, -0.5), max=tv(0.5, 0.5, 0.5))

    # ── Case 2: sphere-in-sphere, partial overlap ───────────────────────────
    # Inner sphere r=0.8, center=(0.3,0,0) protruding from outer sphere r=1, center=(0,0,0).
    c2_bat = sphere(radius=tv(0.8), center=tv(0.3, 0.0, 0.0))
    c2_cav = sphere(radius=tv(1.0), center=tv(0.0, 0.0, 0.0))

    # ── Case 3: near-tangent, protrusion = band/2 ──────────────────────────
    # Battery right face at x=0.501, cavity right wall at x=0.500.
    # Protrusion = 0.001 = band/2 → nearly all boundary cells straddle the
    # CHOMP quadratic ramp [-band, 0]; octree refines aggressively.
    c3_bat = box(min=tv(-0.499, -0.5, -0.5), max=tv(0.501, 0.5, 0.5))
    c3_cav = box(min=tv(-0.5, -0.5, -0.5), max=tv(0.5, 0.5, 0.5))

    # ── Case 4: tiny protrusion, large integration domain ──────────────────
    # Battery [0,1]×[0,0.3]×[0,0.5]. Cavity right wall at x=0.99 → protrusion 0.01.
    # At base_res=9: cell_x ≈ 0.111 >> 0.01. Last cell center at x=0.944;
    # sdf_cavity(0.944,*,*) = -(0.99-0.944) = -0.046 < -band → cost=0 → COMPLETE MISS.
    # Octree: half_diag ≈ 0.065 → z+r = 0.019 > 0 → straddles → refines → finds it.
    c4_bat = box(min=tv(0.0, 0.0, 0.0), max=tv(1.0, 0.3, 0.5))
    c4_cav = box(min=tv(-5.0, -5.0, -5.0), max=tv(0.99, 5.0, 5.0))

    return [
        Case(
            "box-in-box-30pct",
            c1_bat,
            c1_cav,
            bnd(-0.2, -0.5, -0.5),
            bnd(0.8, 0.5, 0.5),
            "flat boundary; 30% protrusion; analytic CHOMP ≈ 0.0453",
        ),
        Case(
            "sphere-in-sphere",
            c2_bat,
            c2_cav,
            bnd(-0.5, -0.8, -0.8),
            bnd(1.1, 0.8, 0.8),
            "curved SDF; inner sphere cap protrudes from outer",
        ),
        Case(
            "near-tangent-band-half",
            c3_bat,
            c3_cav,
            bnd(-0.499, -0.5, -0.5),
            bnd(0.501, 0.5, 0.5),
            "protrusion=band/2=0.001; octree stress (many straddling cells)",
        ),
        Case(
            "tiny-protrusion-1pct",
            c4_bat,
            c4_cav,
            bnd(0.0, 0.0, 0.0),
            bnd(1.0, 0.3, 0.5),
            "protrusion=0.01 < cell_size@base9=0.11; dense returns 0 (miss)",
        ),
    ]


@dataclass
class Config:
    label: str
    levels: int
    base_res: int
    step: int


def make_configs() -> list[Config]:
    cfgs = []
    # Dense: levels=1, sweep base_res
    for r in [9, 15, 21, 31, 51, 101]:
        cfgs.append(Config(f"dense-r{r:>3}", levels=1, base_res=r, step=1))
    # Octree: base_res=9, sweep levels × step
    for levels in [2, 3, 4, 5]:
        for step in [1, 2]:
            if levels == 5 and step == 2:
                continue  # 64^5 children worst-case — skip
            cfgs.append(
                Config(
                    f"oct-l{levels}-s{step}",
                    levels=levels,
                    base_res=9,
                    step=step,
                )
            )
    return cfgs


def run_timed(case: Case, cfg: Config, kind: str) -> tuple[float, float]:
    """Run sdf_overlap_integral, return (value, time_ms)."""
    kwargs: dict[str, Any] = {
        "kind": kind,
        "reduce": "mean",
        "relation": "contain",
        "band": BAND,
        "standoff": STANDOFF,
        "lipschitz": LIPSCHITZ,
        "levels": cfg.levels,
        "base_res": cfg.base_res,
        "step": cfg.step,
    }

    def call() -> float:
        return sdf_overlap_integral(
            case.shape_a,
            case.shape_b,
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

    assert val is not None  # N_TIMING >= 1 guarantees the loop ran
    return val, elapsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--csv",
        default="benchmark_overlap_grid.csv",
        help="output CSV path (default: benchmark_overlap_grid.csv)",
    )
    args = parser.parse_args()

    print(f"device={DEVICE}  band={BAND}  N_warmup={N_WARMUP}  N_timing={N_TIMING}")
    print(f"ref config: levels=1  base_res={REF_BASE_RES}")
    print()

    cases = make_cases()
    configs = make_configs()
    ref_cfg = Config("ref", levels=1, base_res=REF_BASE_RES, step=1)
    kinds = ["depth", "volume"]

    rows: list[dict] = []

    for case in cases:
        print(f"{'=' * 72}")
        print(f"  {case.label}")
        print(f"  {case.note}")
        print(f"{'=' * 72}")

        refs: dict[str, float] = {}
        for kind in kinds:
            val, ms = run_timed(case, ref_cfg, kind)
            refs[kind] = val
            print(f"  REF {kind:<8} value={val:.7f}  ({ms:.0f}ms)")
        print()

        hdr = f"  {'config':<16} {'kind':<8} {'value':>10} {'abs_err':>10} {'rel_err%':>9} {'ms':>7}"
        print(hdr)
        print("  " + "-" * (len(hdr) - 2))

        for cfg in configs:
            for kind in kinds:
                val, ms = run_timed(case, cfg, kind)
                ref = refs[kind]
                abs_err = abs(val - ref)
                rel_err = abs_err / (abs(ref) + 1e-12) * 100
                marker = " ✓" if rel_err < 1.0 else (" !" if rel_err > 20.0 else "")
                print(
                    f"  {cfg.label:<16} {kind:<8} {val:>10.6f} "
                    f"{abs_err:>10.6f} {rel_err:>8.1f}%{marker:<2} {ms:>7.2f}"
                )
                rows.append(
                    {
                        "case": case.label,
                        "config": cfg.label,
                        "kind": kind,
                        "levels": cfg.levels,
                        "base_res": cfg.base_res,
                        "step": cfg.step,
                        "value": val,
                        "ref_value": ref,
                        "abs_err": abs_err,
                        "rel_err_pct": rel_err,
                        "time_ms": ms,
                    }
                )
        print()

    out = os.path.abspath(args.csv)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"CSV → {out}")


if __name__ == "__main__":
    main()
