"""
Benchmark: DMC optimization with truly batched wing params.

Measures wall time, VRAM peak, mesh stats. Supports torch.compile, TF32,
auto-chunking, NVTX markers for nsys profiling.

Usage:
    # Wall-time benchmark:
    python scripts/benchmark_dmc_optim.py \
        --batch 64 --res 128 --chunk-size 4096 \
        --compile-target none --tf32 --warmup 2 --repeat 3

    # Nsight Systems profiling:
    nsys profile -t cuda,nvtx,osrt -o baseline \
        python scripts/benchmark_dmc_optim.py \
        --batch 64 --res 64 --chunk-size 4096 --compile-target none --repeat 1

    # Quick stats from .nsys-rep:
    nsys stats --report cuda_gpu_kern_sum --force-export=true baseline.nsys-rep
    nsys stats --report cuda_api_sum --force-export=true baseline.nsys-rep
"""

import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pathlib import Path

import torch
import yaml as _yaml
from torch.cuda import nvtx

from torchcad.program import CADProgram
from torchcad.sparsedmc.core import octree_sdf_eval, sparse_dual_marching_cubes

# ── Constants ────────────────────────────────────────────────────────────
YAML_PATH = os.path.join(
    os.path.dirname(__file__),
    "../../GLUE2/glue1_torchcad/wing_airfoil_sdf.yaml",
)

# Neural net arch: 6 layers x 512 wide, Fourier encoding
HIDDEN_DIM = 512
OVERHEAD_FACTOR = 4  # input + 2 layers + skip connection


def auto_chunk_size(batch: int, memory_budget_gb: float) -> int:
    """Compute chunk_N from VRAM budget for neural net activations.

    chunk_N = memory_budget / (B * hidden_dim * 4_bytes * overhead_factor)
    """
    budget_bytes = memory_budget_gb * 1024**3
    chunk_n = int(budget_bytes / (batch * HIDDEN_DIM * 4 * OVERHEAD_FACTOR))
    return max(chunk_n, 64)  # floor at 64 to avoid degenerate chunks


def load_prog_batched(
    yaml_path: str,
    batch_size: int,
    device: torch.device,
    resolution: int,
    metadata_overrides: dict | None = None,
) -> CADProgram:
    """Load wing program with truly batched params (all vary per batch element)."""
    with open(yaml_path) as f:
        cfg = _yaml.safe_load(f)

    cfg["bounds"]["batch_size"] = batch_size
    cfg["bounds"]["resolution"] = resolution

    params = {}
    dev = device

    # Truly batched: every param varies across batch via linspace
    param_ranges = {
        "Ma": (0.3, 0.8),  # Mach number
        "Re": (1e7, 1e8),  # Reynolds number
        "Cl": (0.2, 1.5),  # Lift coefficient
        "span": (3.0, 7.0),  # Wing span
        "chord": (0.3, 0.7),  # Chord length
    }

    for name, (lo, hi) in param_ranges.items():
        vals = torch.linspace(lo, hi, batch_size, device=dev).unsqueeze(-1)  # [B, 1]
        params[name] = vals

    prog = CADProgram(cfg, params, yaml_path=Path(yaml_path), device=dev)
    prog._build_shapes()
    return prog


def wrap_sdf_with_nvtx(sdf_fn):
    """Wrap sdf_fn with NVTX markers for each call."""
    state = {"call_idx": 0, "total_points": 0}

    def instrumented(points):
        idx = state["call_idx"]
        n = points.shape[0] if points.dim() == 2 else points.shape[1]
        nvtx.range_push(f"sdf_call_{idx}_N={n}")
        result = sdf_fn(points)
        nvtx.range_pop()
        state["call_idx"] += 1
        state["total_points"] += n
        return result

    return instrumented, state


def run_mesh(sdf_fn, prog, resolution, batch_size, device, chunk_size):
    """Run full sparse_sdf_to_mesh pipeline with NVTX markers around each phase."""
    nvtx.range_push("octree_sdf_eval")
    cell_coords, corner_sdf, corner_positions = octree_sdf_eval(
        sdf_fn,
        prog.xyz_min,
        prog.xyz_max,
        resolution,
        batch_size,
        device=device,
    )
    nvtx.range_pop()

    nvtx.range_push("sparse_dual_marching_cubes")
    vertices_list, faces_list = sparse_dual_marching_cubes(
        cell_coords,
        corner_sdf,
        corner_positions,
        resolution,
    )
    nvtx.range_pop()

    # Triangulate
    tri_faces_list = []
    for faces in faces_list:
        if faces.shape[0] == 0:
            tri_faces_list.append(
                torch.zeros(0, 3, dtype=torch.long, device=faces.device)
            )
        else:
            tri1 = faces[:, [0, 1, 2]]
            tri2 = faces[:, [0, 2, 3]]
            tri_faces_list.append(torch.cat([tri1, tri2], dim=0))

    return vertices_list, tri_faces_list


def correctness_check(sdf_fn_a, sdf_fn_b, device, batch_size, n_points=1000):
    """Compare SDF values at random points between two sdf_fns."""
    pts = torch.randn(n_points, 3, device=device) * 2.0
    with torch.no_grad():
        sdf_a = sdf_fn_a(pts)  # [B, N]
        sdf_b = sdf_fn_b(pts)  # [B, N]
    max_diff = (sdf_a - sdf_b).abs().max().item()
    mean_diff = (sdf_a - sdf_b).abs().mean().item()
    close = torch.allclose(sdf_a, sdf_b, atol=1e-4)
    return {"max_diff": max_diff, "mean_diff": mean_diff, "allclose_1e4": close}


def fmt_mem(b):
    if b < 1024**2:
        return f"{b / 1024:.1f} KB"
    if b < 1024**3:
        return f"{b / 1024**2:.1f} MB"
    return f"{b / 1024**3:.2f} GB"


def main():
    parser = argparse.ArgumentParser(description="DMC optimization benchmark")
    parser.add_argument("--batch", type=int, default=64, help="batch size")
    parser.add_argument("--res", type=int, default=64, help="grid resolution")
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=None,
        help="manual chunk size (overrides --memory-budget)",
    )
    parser.add_argument(
        "--memory-budget",
        type=float,
        default=4.0,
        help="VRAM budget in GB for neural net activations (default 4.0)",
    )
    parser.add_argument(
        "--precision",
        choices=["fp32", "fp16", "bf16"],
        default="fp32",
        help="neural net precision (overrides METADATA)",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="torch.compile the neural net (overrides METADATA)",
    )
    parser.add_argument("--tf32", action="store_true", help="enable TF32 matmul")
    parser.add_argument("--warmup", type=int, default=2, help="warmup iterations")
    parser.add_argument("--repeat", type=int, default=3, help="timed iterations")
    parser.add_argument("--json", type=str, default=None, help="JSON output path")
    parser.add_argument(
        "--no-correctness",
        action="store_true",
        help="skip correctness check",
    )
    parser.add_argument(
        "--yaml",
        type=str,
        default=YAML_PATH,
        help="path to wing YAML",
    )
    args = parser.parse_args()

    device = torch.device("cuda")
    assert torch.cuda.is_available(), "CUDA required"

    # ── TF32 setup ────────────────────────────────────────────────────
    tf32_before = torch.backends.cuda.matmul.allow_tf32
    print(f"TF32 matmul default: {tf32_before}")

    if args.tf32:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print("TF32 enabled (set_float32_matmul_precision='high')")
    else:
        # Force TF32 OFF for clean baseline comparison
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        print("TF32 disabled for baseline")

    # ── METADATA overrides for neural primitives ─────────────────────
    from torchcad.stdlib import neural_primitives

    neural_primitives._metadata_overrides = {
        "precision": args.precision,
        "compile": args.compile,
    }
    print(f"METADATA overrides: precision={args.precision}, compile={args.compile}")

    # ── Chunk size ────────────────────────────────────────────────────
    if args.chunk_size is not None:
        chunk_size = args.chunk_size
    else:
        chunk_size = auto_chunk_size(args.batch, args.memory_budget)
    print(f"chunk_size={chunk_size} (B={args.batch}, budget={args.memory_budget}GB)")

    # ── Load program ──────────────────────────────────────────────────
    nvtx.range_push("setup")
    print(
        f"\nLoading wing program: B={args.batch}, res={args.res}, "
        f"precision={args.precision}, compile={args.compile}"
    )
    prog = load_prog_batched(args.yaml, args.batch, device, args.res)
    sdf_fn_raw = prog._shape.sdf_fn
    nvtx.range_pop()

    # ── Warmup ────────────────────────────────────────────────────────
    nvtx.range_push("warmup")
    print(f"Warmup ({args.warmup} iterations)...")
    for i in range(args.warmup):
        vl, fl = run_mesh(sdf_fn_raw, prog, args.res, args.batch, device, chunk_size)
        torch.cuda.synchronize()
    nvtx.range_pop()

    # Print mesh stats from warmup
    total_v = sum(v.shape[0] for v in vl)
    total_f = sum(f.shape[0] for f in fl)
    print(f"Mesh: {total_v:,} verts, {total_f:,} faces (sum over B={args.batch})")

    # ── Timed runs ────────────────────────────────────────────────────
    print(f"Timing ({args.repeat} iterations)...")
    torch.cuda.reset_peak_memory_stats()
    mem_before = torch.cuda.memory_allocated()

    times_ms = []
    for i in range(args.repeat):
        sdf_fn_inst, st = wrap_sdf_with_nvtx(sdf_fn_raw)

        # cudaProfilerApi: capture only the timed run
        if i == 0:
            torch.cuda.cudart().cudaProfilerStart()

        nvtx.range_push(f"total_mesh_iter_{i}")
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        vl, fl = run_mesh(sdf_fn_inst, prog, args.res, args.batch, device, chunk_size)

        torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000
        nvtx.range_pop()

        if i == 0:
            torch.cuda.cudart().cudaProfilerStop()

        times_ms.append(elapsed_ms)
        print(
            f"  iter {i}: {elapsed_ms:.1f} ms  "
            f"({st['call_idx']} sdf calls, {st['total_points']:,} pts)"
        )

    mem_peak = torch.cuda.max_memory_allocated()
    vram_used = mem_peak - mem_before

    # ── Results ───────────────────────────────────────────────────────
    median_ms = statistics.median(times_ms)
    min_ms = min(times_ms)
    max_ms = max(times_ms)

    print(f"\n{'=' * 60}")
    print(
        f"Config: B={args.batch} res={args.res} chunk={chunk_size} "
        f"precision={args.precision} compile={args.compile} tf32={args.tf32}"
    )
    print(f"Time: {median_ms:.1f} ms median  [{min_ms:.1f}, {max_ms:.1f}]")
    print(f"VRAM peak: {fmt_mem(mem_peak)}  (delta: {fmt_mem(vram_used)})")
    print(f"Mesh: {total_v:,} verts, {total_f:,} faces")
    print(f"{'=' * 60}")

    # ── Correctness check ─────────────────────────────────────────────
    corr = None
    if not args.no_correctness and (args.precision != "fp32" or args.compile):
        print("\nCorrectness check (optimized vs fp32 eager)...")
        # Load a fresh fp32 eager program for comparison
        neural_primitives._metadata_overrides = {"precision": "fp32", "compile": False}
        prog_eager = load_prog_batched(args.yaml, args.batch, device, args.res)
        corr = correctness_check(
            prog._shape.sdf_fn, prog_eager._shape.sdf_fn, device, args.batch
        )
        print(
            f"  max_diff={corr['max_diff']:.2e}  "
            f"mean_diff={corr['mean_diff']:.2e}  "
            f"allclose(1e-4)={corr['allclose_1e4']}"
        )

    # ── JSON output ───────────────────────────────────────────────────
    result = {
        "batch": args.batch,
        "resolution": args.res,
        "chunk_size": chunk_size,
        "precision": args.precision,
        "compile": args.compile,
        "tf32": args.tf32,
        "warmup": args.warmup,
        "repeat": args.repeat,
        "times_ms": times_ms,
        "median_ms": median_ms,
        "min_ms": min_ms,
        "max_ms": max_ms,
        "vram_peak_bytes": mem_peak,
        "vram_delta_bytes": vram_used,
        "total_verts": total_v,
        "total_faces": total_f,
        "correctness": corr,
        "tf32_default_was": tf32_before,
        "gpu": torch.cuda.get_device_name(0),
    }

    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=2)
        print(f"\nResults written to {args.json}")

    return result


if __name__ == "__main__":
    main()
