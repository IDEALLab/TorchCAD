"""Mesh timing benchmark for a TorchCAD YAML file.

Usage:
    python bench_mesh.py examples/aero/yaml/bwb_cst.yaml [--resolution 128]

Runs one warmup pass + one timed pass on each available device (cpu, mps, cuda).
Reports per-body wall time so results are directly comparable across machines.
"""

import argparse
import sys
import time
from pathlib import Path
from typing import Literal

import torch

# Must run from repo root with venv active
sys.path.insert(0, str(Path(__file__).parent))
from torchcad import CADProgram

BACKEND: Literal["skimage", "sparse-dmc"] = "sparse-dmc"


def sync(device: torch.device) -> None:
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def run_mesh(yaml_path: str, device_str: str, resolution: int | None) -> dict:
    device = torch.device(device_str)
    prog = CADProgram.load_from_yaml(yaml_path, device=device)
    if resolution is not None:
        prog.resolution = resolution

    # Warmup — ensures JIT / Metal shader compilation is excluded from timing
    print(f"  [{device_str}] warmup ...", flush=True)
    _ = prog.mesh(mesher=BACKEND)
    sync(device)

    # Timed pass
    print(f"  [{device_str}] timed ...", flush=True)
    t0 = time.perf_counter()
    result = prog.mesh(mesher=BACKEND)
    sync(device)
    elapsed = time.perf_counter() - t0

    # Collect per-body stats
    body_stats = {}
    if isinstance(result, dict):
        for name, mr in result.items():
            body_stats[name] = {
                "vertices": mr.vertices[0].shape[0],
                "faces": mr.faces[0].shape[0],
            }
    else:
        body_stats["<single>"] = {
            "vertices": result.vertices[0].shape[0],
            "faces": result.faces[0].shape[0],
        }

    return {
        "device": device_str,
        "elapsed_s": elapsed,
        "bodies": body_stats,
        "resolution": prog.resolution,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("yaml_path")
    parser.add_argument(
        "--resolution",
        "-r",
        type=int,
        default=None,
        help="Override YAML resolution (must be power of 2)",
    )
    args = parser.parse_args()

    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")
    if torch.cuda.is_available():
        devices.append("cuda")

    print(f"\nBenchmark: {args.yaml_path}")
    print(f"Backend:   {BACKEND}")
    print(f"Devices:   {devices}\n")

    results = []
    for dev in devices:
        try:
            r = run_mesh(args.yaml_path, dev, args.resolution)
            results.append(r)
        except Exception as e:
            print(f"  [{dev}] FAILED: {e}")

    # Summary table
    print("\n" + "=" * 60)
    print(f"{'Device':<8}  {'Res':>4}  {'Time (s)':>10}  Bodies (V / F)")
    print("-" * 60)
    for r in results:
        body_lines = []
        for name, stats in r["bodies"].items():
            body_lines.append(f"  {name}: {stats['vertices']:,}V / {stats['faces']:,}F")
        first = body_lines[0] if body_lines else ""
        print(
            f"{r['device']:<8}  {r['resolution']:>4}  {r['elapsed_s']:>10.2f}s{first}"
        )
        for line in body_lines[1:]:
            print(f"{'':>26}{line}")
    print("=" * 60)


if __name__ == "__main__":
    main()
