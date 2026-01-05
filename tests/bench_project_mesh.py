"""
Benchmark project_mesh vs full sparse DMC.

Prints a markdown table comparing wall-clock time for full DMC
vs project_mesh across different resolutions and batch sizes.
"""

import os
import sys
import time
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch

from torchcad.mesh import project_mesh, sdf_to_mesh

# =============================================
#              Parameters
# =============================================

RESOLUTIONS = [16, 32]
BATCH_SIZES = [1, 8, 64, 256]
N_WARMUP = 2
N_RUNS = 5
SPHERE_RADIUS = 0.5
TARGET_RADIUS = 0.55
BOUNDS = (-1.5, -1.5, -1.5)
BOUNDS_MAX = (1.5, 1.5, 1.5)


def sphere_sdf_batched(batch_size, radius=SPHERE_RADIUS):
    """Returns sdf_fn: [N, 3] -> [B, N] for identical spheres."""
    r = radius

    def sdf_fn(points):
        if points.dim() == 2:
            d = torch.norm(points, dim=-1)
            return (d - r).unsqueeze(0).expand(batch_size, -1)
        d = torch.norm(points, dim=-1)
        return d - r

    return sdf_fn


def bench_one(resolution, batch_size):
    """Benchmark full DMC vs project_mesh for given resolution and batch_size."""
    sdf_fn = sphere_sdf_batched(batch_size, radius=SPHERE_RADIUS)

    # Warmup
    for _ in range(N_WARMUP):
        mesh = sdf_to_mesh(
            sdf_fn,
            BOUNDS,
            BOUNDS_MAX,
            resolution,
            mesher="sparse-dmc",
            batch_size=batch_size,
        )
        _ = project_mesh(mesh, sphere_sdf_batched(batch_size, radius=TARGET_RADIUS))

    # Benchmark full DMC
    dmc_times = []
    for _ in range(N_RUNS):
        t0 = time.perf_counter()
        mesh = sdf_to_mesh(
            sdf_fn,
            BOUNDS,
            BOUNDS_MAX,
            resolution,
            mesher="sparse-dmc",
            batch_size=batch_size,
        )
        dmc_times.append(time.perf_counter() - t0)

    # Benchmark project_mesh (starting from an existing mesh)
    mesh = sdf_to_mesh(
        sdf_fn,
        BOUNDS,
        BOUNDS_MAX,
        resolution,
        mesher="sparse-dmc",
        batch_size=batch_size,
    )
    target_sdf = sphere_sdf_batched(batch_size, radius=TARGET_RADIUS)

    proj_times = []
    for _ in range(N_RUNS):
        t0 = time.perf_counter()
        _ = project_mesh(mesh, target_sdf)
        proj_times.append(time.perf_counter() - t0)

    v_count = sum(v.shape[0] for v in mesh.vertices)

    return {
        "resolution": resolution,
        "batch_size": batch_size,
        "dmc_ms": min(dmc_times) * 1000,
        "proj_ms": min(proj_times) * 1000,
        "speedup": min(dmc_times) / max(min(proj_times), 1e-9),
        "total_vertices": v_count,
    }


def main():
    results = []
    for res in RESOLUTIONS:
        for bs in BATCH_SIZES:
            print(f"Benchmarking res={res}, B={bs}...", flush=True)
            r = bench_one(res, bs)
            results.append(r)
            print(
                f"  DMC: {r['dmc_ms']:.1f}ms, project: {r['proj_ms']:.1f}ms, "
                f"speedup: {r['speedup']:.1f}x, vertices: {r['total_vertices']}"
            )

    # Print markdown table
    print("\n## Results\n")
    print("| Resolution | Batch | DMC (ms) | project_mesh (ms) | Speedup | Vertices |")
    print("|------------|-------|----------|-------------------|---------|----------|")
    for r in results:
        print(
            f"| {r['resolution']} | {r['batch_size']} | {r['dmc_ms']:.1f} | "
            f"{r['proj_ms']:.1f} | {r['speedup']:.1f}x | {r['total_vertices']} |"
        )


if __name__ == "__main__":
    os.chdir(Path(__file__).parent.parent)
    main()
