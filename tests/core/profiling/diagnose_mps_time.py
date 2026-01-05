#!/usr/bin/env python3
"""Diagnose where MPS GPU time is spent in batched loft+neural SDF.

Inserts torch.mps.synchronize() barriers between phases to isolate
actual GPU time per phase (not just CPU dispatch time).

Usage:
    python tests/core/profiling/diagnose_mps_time.py
"""

import os

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

import torch

from torchcad import CADProgram

YAML_PATH = (
    Path(__file__).parent.parent.parent.parent
    / "examples"
    / "core"
    / "neural2d_airfoil"
    / "loft_swept_wing.yaml"
)
BATCH_SIZE = 256
GRID_N = 16


def sync():
    torch.mps.synchronize()


def timed(label, fn):
    """Run fn with sync barriers before/after, print elapsed."""
    sync()
    t0 = time.perf_counter()
    result = fn()
    sync()
    t1 = time.perf_counter()
    print(f"  {label:.<50s} {(t1 - t0) * 1000:8.1f} ms")
    return result


def make_grid(bounds, n, device):
    x = torch.linspace(bounds["x"][0], bounds["x"][1], n, device=device)
    y = torch.linspace(bounds["y"][0], bounds["y"][1], n, device=device)
    z = torch.linspace(bounds["z"][0], bounds["z"][1], n, device=device)
    gx, gy, gz = torch.meshgrid(x, y, z, indexing="ij")
    return torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)


def main():
    device = "mps"
    print(f"Device: {device}")
    print(f"Batch: {BATCH_SIZE}, Grid: {GRID_N}^3 = {GRID_N**3} pts")
    print(f"Total evals: {BATCH_SIZE * GRID_N**3:,}\n")

    # Load program
    prog = CADProgram.load_from_yaml(str(YAML_PATH), device=device)

    # Make batched params (just vary Ma/Cl slightly)
    params = {
        "Ma": torch.empty(BATCH_SIZE, 1, device=device).uniform_(0.4, 0.6),
        "Re": torch.full((BATCH_SIZE, 1), 5e7, device=device),
        "Cl": torch.empty(BATCH_SIZE, 1, device=device).uniform_(0.9, 1.1),
        "span": torch.full((BATCH_SIZE, 1), 5.0, device=device),
        "aoa": torch.full((BATCH_SIZE, 1), 10.0, device=device),
        "tip_twist": torch.full((BATCH_SIZE, 1), -20.0, device=device),
        "sweep_deg": torch.full((BATCH_SIZE, 1), 15.0, device=device),
        "tip_scale": torch.full((BATCH_SIZE, 1), 0.3, device=device),
    }
    prog_batched = prog.with_params(**params)

    bounds = prog_batched.config["bounds"]
    points = make_grid(bounds, GRID_N, device)

    # Build shape tree
    prog_batched._build_shapes()
    shape = prog_batched._shape

    # Warmup
    print("Warmup...")
    _ = shape(points)
    sync()

    # ── Phase 1: Full end-to-end ──
    print("\n=== End-to-end ===")
    sdf = timed("shape(points) full", lambda: shape(points))
    print(f"  Output shape: {sdf.shape}")

    # ── Phase 2: Break down the loft internals ──
    print("\n=== Loft internals breakdown ===")

    loft_sdf_fn = shape.sdf_fn

    # Find the neural airfoil shape via closure inspection
    airfoil_shape = None
    closure_vars = loft_sdf_fn.__code__.co_freevars
    closure_cells = loft_sdf_fn.__closure__
    if closure_cells:
        for name, cell in zip(closure_vars, closure_cells):
            try:
                val = cell.cell_contents
                if isinstance(val, type(shape)) and getattr(val, "is_neural", False):
                    airfoil_shape = val
                    print(f"  Found neural shape in closure var '{name}': {val}")
                    break
            except ValueError:
                pass

    if airfoil_shape is None:
        # Fallback: rebuild shapes dict
        prog_batched._shape = None  # force rebuild
        prog_batched._shapes = None
        prog_batched._build_shapes()
        # Walk _build_single_shape cache
        for name in prog_batched.config.get("shapes", {}):
            try:
                s = prog_batched._build_single_shape(
                    name, prog_batched.config["shapes"]
                )
                if getattr(s, "is_neural", False):
                    airfoil_shape = s
                    print(f"  Found neural shape '{name}' via rebuild")
                    break
            except Exception:
                pass
        # Re-get the loft shape
        shape = prog_batched._shape
        loft_sdf_fn = shape.sdf_fn

    # Prepare input like Shape.__call__ does
    p = points.unsqueeze(0).expand(BATCH_SIZE, -1, -1)  # [B, N, 3]
    p = p.to(shape.device)
    print(f"  Input: {p.shape} on {p.device}")

    # Time just the loft sdf_fn (bypassing Shape.__call__)
    timed("loft sdf_fn only", lambda: loft_sdf_fn(p))

    # Time the neural shape eval alone
    if airfoil_shape is not None:
        # Build synthetic 3D points (zeros — content doesn't matter for timing)
        synth = torch.zeros(BATCH_SIZE, GRID_N**3, 3, device=device)
        timed("neural shape eval x1", lambda: airfoil_shape(synth))
        timed(
            "neural shape eval x2 (same shape, same input)",
            lambda: airfoil_shape(synth),
        )

        # Neural eval with varied input
        synth2 = torch.randn_like(synth) * 0.5
        timed("neural shape eval (random input)", lambda: airfoil_shape(synth2))

    # ── Phase 3: Isolate non-neural parts ──
    print("\n=== Non-neural overhead estimate ===")

    # Just the tensor math (no neural eval)
    from torchcad.stdlib.operations import (
        AXIS_TO_INDEX,
        LOFT_PLANE_AXES,
        _rotate_2d_points,
    )

    axis = "y"
    ax1, ax2 = LOFT_PLANE_AXES["xz"]  # plane for axis=y
    axis_idx = AXIS_TO_INDEX[axis]

    min_t = torch.zeros(BATCH_SIZE, 1, device=device)
    max_t = torch.full((BATCH_SIZE, 1), 5.0, device=device)

    def loft_interpolation():
        p_axis = p[..., axis_idx]
        p_2d = torch.stack([p[..., ax1], p[..., ax2]], dim=-1)
        t = ((p_axis - min_t) / (max_t - min_t)).clamp(0, 1)
        t_2d = t.unsqueeze(-1)

        # Interpolate position
        pos_start = torch.zeros(BATCH_SIZE, 2, device=device)
        pos_end = torch.ones(BATCH_SIZE, 2, device=device)
        pos = pos_start.unsqueeze(1) + t_2d * (pos_end - pos_start).unsqueeze(1)

        # Rotation
        angle = t * 0.1  # small angle
        local = p_2d - pos
        local = _rotate_2d_points(local, -angle)

        # Scale
        sc = torch.ones(BATCH_SIZE, GRID_N**3, 2, device=device)
        local = local / sc

        # Build synth
        synth = torch.zeros(BATCH_SIZE, GRID_N**3, 3, device=device)
        synth[:, :, ax1] = local[:, :, 0]
        synth[:, :, ax2] = local[:, :, 1]
        return synth

    timed("loft interpolation + synth build", loft_interpolation)

    def just_blend():
        sdf_a = torch.randn(BATCH_SIZE, GRID_N**3, device=device)
        t = torch.rand(BATCH_SIZE, GRID_N**3, device=device)
        blended = (1 - t) * sdf_a + t * sdf_a
        lo = min_t
        hi = max_t
        p_axis = p[..., axis_idx]
        result = torch.maximum(p_axis - hi, torch.maximum(lo - p_axis, blended))
        return result

    timed("blending + bounds clipping", just_blend)

    # ── Phase 4: Scaling test ──
    print("\n=== Scaling: vary B and N ===")
    if airfoil_shape is not None:
        for B in [1, 16, 64, 256]:
            for N in [512, 4096, 16384]:
                synth = torch.zeros(B, N, 3, device=device)
                timed(
                    f"neural eval B={B:>3}, N={N:>5}", lambda s=synth: airfoil_shape(s)
                )

    print("\nDone.")


if __name__ == "__main__":
    os.chdir(Path(__file__).parent.parent.parent.parent)
    main()
