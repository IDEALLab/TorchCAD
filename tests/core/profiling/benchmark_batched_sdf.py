#!/usr/bin/env python3
"""Benchmark batched SDF evaluation on complex_boolean_extrude.yaml.

Evaluates 256 geometry variants (uniform +/-20% param perturbation)
on an NxNxN grid. Profiles SDF eval with cProfile (snakeviz) and
torch.profiler (Chrome trace).

Usage:
    python tests/core/profiling/benchmark_batched_sdf.py
"""

import os

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import cProfile
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

import torch
from torch.profiler import ProfilerActivity, profile

from torchcad import CADProgram

# ---------- Configuration ----------

# YAML_PATH = Path(__file__).parent.parent.parent.parent / 'examples' / 'core' / 'yaml' / 'complex_boolean_extrude.yaml'
# YAML_PATH = Path(__file__).parent.parent.parent.parent / 'examples' / 'core' / 'neural2d_airfoil' / 'loft_swept_wing.yaml'
YAML_PATH = (
    Path(__file__).parent.parent.parent.parent
    / "examples"
    / "core"
    / "yaml"
    / "bezier_surface_ruled.yaml"
)


BATCH_SIZE = 256
GRID_N = 16  # NxNxN grid
PERTURBATION = 0.20  # +/-20%

# Default param values from complex_boolean_extrude.yaml
DEFAULTS = {
    "outer_radius": 2.0,
    "inner_radius": 1.0,
    "notch_size": 0.4,
    "notch_offset_pos": 1.5,
    "notch_offset_neg": -1.5,
    "extrude_height": 3.0,
    "hole_radius": 0.6,
    "hole1_x": 1.2,
    "hole2_x": -1.2,
}


def detect_device() -> str:
    """Pick best available device."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def make_batched_params(batch_size: int, device: str) -> dict:
    """Create batched param tensors with uniform +/-20% perturbation."""
    params = {}
    for name, default in DEFAULTS.items():
        a = default * (1.0 - PERTURBATION)
        b = default * (1.0 + PERTURBATION)
        low, high = min(a, b), max(a, b)  # handle negative defaults
        # [B, 1] tensor — required format for with_params
        values = torch.empty(batch_size, 1, device=device).uniform_(low, high)
        params[name] = values
    return params


def make_grid(bounds: dict, n: int, device: str) -> torch.Tensor:
    """Create uniform NxNxN grid of query points. Returns [N^3, 3]."""
    x = torch.linspace(bounds["x"][0], bounds["x"][1], n, device=device)
    y = torch.linspace(bounds["y"][0], bounds["y"][1], n, device=device)
    z = torch.linspace(bounds["z"][0], bounds["z"][1], n, device=device)
    gx, gy, gz = torch.meshgrid(x, y, z, indexing="ij")
    points = torch.stack([gx, gy, gz], dim=-1).reshape(-1, 3)
    return points


def get_shape(prog: CADProgram):
    """Force shape tree build and return the output Shape object."""
    prog._build_shapes()
    if prog._shape is not None:
        return prog._shape
    # Multi-body: return first
    if prog._shapes is None:
        raise RuntimeError("Undefined shapes in multi-body mode")
    return next(iter(prog._shapes.values()))


def print_sdf_stats(sdf: torch.Tensor) -> None:
    """Print % positive/negative distribution across geometries.

    Args:
        sdf: [B, N] tensor of signed distances
    """
    B, N = sdf.shape
    positive_counts = (sdf > 0).sum(dim=1).float()  # [B]
    negative_counts = (sdf < 0).sum(dim=1).float()  # [B]
    zero_counts = (sdf == 0).sum(dim=1).float()  # [B]

    pct_pos = positive_counts / N * 100
    pct_neg = negative_counts / N * 100
    pct_zero = zero_counts / N * 100

    print(f"\n{'=' * 60}")
    print(f"SDF DISTRIBUTION across {B} geometries ({N} points each)")
    print(f"{'=' * 60}")
    print(f"  {'Metric':<20} {'Min':>8} {'Max':>8} {'Mean':>8} {'Std':>8}")
    print(f"  {'-' * 52}")
    print(
        f"  {'% positive (outside)':<20} {pct_pos.min():.1f}% {pct_pos.max():>7.1f}% {pct_pos.mean():>7.1f}% {pct_pos.std():>7.1f}%"
    )
    print(
        f"  {'% negative (inside)':<20} {pct_neg.min():.1f}% {pct_neg.max():>7.1f}% {pct_neg.mean():>7.1f}% {pct_neg.std():>7.1f}%"
    )
    print(
        f"  {'% zero (surface)':<20} {pct_zero.min():.1f}% {pct_zero.max():>7.1f}% {pct_zero.mean():>7.1f}% {pct_zero.std():>7.1f}%"
    )

    # SDF value stats
    print(f"\n  SDF value range: [{sdf.min():.4f}, {sdf.max():.4f}]")
    print(f"  SDF mean: {sdf.mean():.4f}, std: {sdf.std():.4f}")

    # Histogram of % inside across geometries
    print(f"\n  Distribution of % inside (histogram across {B} geometries):")
    inside_pct = pct_neg.cpu().numpy()
    bins = [0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    counts, _ = __import__("numpy").histogram(inside_pct, bins=bins)
    for i in range(len(bins) - 1):
        bar = "#" * counts[i]
        print(f"    {bins[i]:>3}-{bins[i + 1]:>3}%: {counts[i]:>3} {bar}")


def mps_memory_mb() -> float:
    """Get current MPS allocated memory in MB, or 0 if unavailable."""
    if torch.backends.mps.is_available():
        try:
            return torch.mps.current_allocated_memory() / 1024 / 1024
        except Exception:
            pass
    return 0.0


def main():
    device = detect_device()
    print(f"Device: {device}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Grid: {GRID_N}x{GRID_N}x{GRID_N} = {GRID_N**3} points")
    print(f"Total SDF evals: {BATCH_SIZE * GRID_N**3:,}")

    # --- Load and batch ---
    prog = CADProgram.load_from_yaml(str(YAML_PATH), device=device)
    batched_params = make_batched_params(BATCH_SIZE, device)
    prog_batched = prog.with_params(**batched_params)

    # --- Build grid ---
    bounds = prog_batched.config["bounds"]
    points = make_grid(bounds, GRID_N, device)  # [N^3, 3]
    print(f"Grid points shape: {points.shape}")

    # --- Build shape tree ---
    shape = get_shape(prog_batched)
    print(f"Shape batch_size: {shape.batch_size}")

    # --- Warmup ---
    print("\nWarmup run...")
    _ = shape(points)
    if device == "mps":
        torch.mps.synchronize()

    # --- MPS memory before ---
    mem_before = mps_memory_mb()

    # --- cProfile: SDF eval only ---
    print("\n--- cProfile (SDF eval) ---")
    profiler = cProfile.Profile()

    profiler.enable()
    sdf = shape(points)  # [B, N^3]
    if device == "mps":
        torch.mps.synchronize()
    profiler.disable()

    mem_after = mps_memory_mb()

    print(f"  SDF output shape: {sdf.shape}")
    print(
        f"  MPS memory: {mem_before:.1f} MB -> {mem_after:.1f} MB (delta: {mem_after - mem_before:.1f} MB)"
    )

    # Save cProfile
    profile_dir = Path(__file__).parent / "profiles"
    profile_dir.mkdir(exist_ok=True)
    cprofile_path = str(profile_dir / f"batched_sdf_{BATCH_SIZE}x{GRID_N}cube.prof")
    profiler.dump_stats(cprofile_path)
    print(f"  Saved cProfile to {cprofile_path}")

    # --- torch.profiler: SDF eval only ---
    print("\n--- torch.profiler (SDF eval) ---")
    trace_path = str(profile_dir / f"batched_sdf_{BATCH_SIZE}x{GRID_N}cube_trace.json")

    activities = [ProfilerActivity.CPU]
    # MPS profiling not yet supported in torch.profiler; CPU activity covers dispatch

    with profile(
        activities=activities,
        record_shapes=True,
        profile_memory=True,
        with_stack=True,
    ) as prof:
        if device == "mps":
            torch.mps.synchronize()

    prof.export_chrome_trace(trace_path)
    print(f"  Saved Chrome trace to {trace_path}")
    print("  Open in browser: chrome://tracing  (load the .json file)")

    # Print torch.profiler summary (top 20 ops by CPU time)
    print("\n  Top 20 ops by CPU time:")
    print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=20))

    # --- SDF statistics ---
    print_sdf_stats(sdf)

    # --- Launch snakeviz ---
    print("\n--- Launching snakeviz ---")
    venv_snakeviz = (
        Path(__file__).parent.parent.parent.parent / ".venv" / "bin" / "snakeviz"
    )
    snakeviz_cmd = str(venv_snakeviz) if venv_snakeviz.exists() else "snakeviz"

    port = 8090
    subprocess.Popen([snakeviz_cmd, cprofile_path, "-p", str(port)])
    print(f"  snakeviz: http://127.0.0.1:{port}")

    print("\nSnakeviz server running. Press Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nDone.")


if __name__ == "__main__":
    os.chdir(Path(__file__).parent.parent.parent.parent)
    main()
