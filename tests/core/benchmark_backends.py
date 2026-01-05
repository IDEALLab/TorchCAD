#!/usr/bin/env python3
"""
Benchmark mesh extraction backends.

Run on euler (CUDA machine):
    python tests/benchmark_backends.py

Outputs timing, memory stats, and mesh visualizations for each backend.
"""

import os
import sys
from pathlib import Path

# Enable MPS fallback for torch.unique on Apple Silicon
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import argparse
import time
import tracemalloc
from dataclasses import dataclass

import pyvista as pv
import torch

from torchcad import CADProgram
from torchcad.core import Backend
from torchcad.mesh import MeshResult


@dataclass
class BenchmarkResult:
    backend: Backend
    shape: str
    resolution: int
    time_ms: float
    num_vertices: int
    num_faces: int
    cpu_memory_mb: float
    gpu_memory_mb: float
    mesh: MeshResult


def benchmark_shape(
    prog: CADProgram,
    backend: Backend,
    resolution: int,
    warmup: int = 0,
    runs: int = 3,
) -> BenchmarkResult | None:
    """Benchmark a single shape with a specific backend."""

    # Clear CUDA cache to prevent OOM from previous backends
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Override resolution for benchmark
    prog.config["bounds"]["resolution"] = resolution
    prog.resolution = resolution

    print(f"  {backend:12s}: ", end="", flush=True)

    # Warmup
    if warmup > 0:
        print(f"warmup({warmup})...", end="", flush=True)
    for _ in range(warmup):
        try:
            mesh = prog.mesh(mesher=backend)
        except RuntimeError as e:
            print(f"\n    ERROR during {backend}: {e}")
            if "requires CUDA" in str(e) or "No CUDA device available" in str(e):
                return None  # Skip CUDA-only backends on CPU
            raise

    # Clear memory tracking
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    tracemalloc.start()

    # Timed runs
    print(f"timing({runs})...", end="", flush=True)
    times = []
    for i in range(runs):
        if torch.cuda.is_available():
            torch.cuda.synchronize()

        start = time.perf_counter()
        mesh = prog.mesh(mesher=backend)

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        end = time.perf_counter()
        times.append((end - start) * 1000)  # ms
        print(f"{i + 1}", end="", flush=True)

    # Get memory usage
    _cpu_current, cpu_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    cpu_memory_mb = cpu_peak / 1024 / 1024

    gpu_memory_mb = 0.0
    if torch.cuda.is_available():
        gpu_memory_mb = torch.cuda.max_memory_allocated() / 1024 / 1024

    avg_time = sum(times) / len(times)

    # Move mesh to CPU to free GPU memory for next backend
    mesh_cpu = MeshResult(
        vertices=[v.cpu() for v in mesh.vertices],
        faces=[f.cpu() for f in mesh.faces],
        batch_size=mesh.batch_size,
        backend=mesh.backend,
        xyz_min=mesh.xyz_min,
        xyz_max=mesh.xyz_max,
        resolution=mesh.resolution,
    )
    del mesh
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return BenchmarkResult(
        backend=backend,
        shape=prog.config.get("name", "unknown"),
        resolution=resolution,
        time_ms=avg_time,
        num_vertices=mesh_cpu.vertices[0].shape[0],
        num_faces=mesh_cpu.faces[0].shape[0],
        cpu_memory_mb=cpu_memory_mb,
        gpu_memory_mb=gpu_memory_mb,
        mesh=mesh_cpu,
    )


def save_mesh_plot(
    results: list[BenchmarkResult],
    shape_name: str,
    output_dir: Path,
):
    """Save a comparison plot of meshes from different backends."""
    if not results:
        return

    n_backends = len(results)

    # Create plotter with subplots
    plotter = pv.Plotter(
        shape=(1, n_backends),
        off_screen=True,
        window_size=[400 * n_backends, 400],
    )

    for i, result in enumerate(results):
        plotter.subplot(0, i)

        # Convert to pyvista mesh
        verts = result.mesh.vertices[0].cpu().numpy()
        faces = result.mesh.faces[0].cpu().numpy()

        # pyvista needs face count prepended
        pv_faces = []
        for face in faces:
            pv_faces.extend([3, face[0], face[1], face[2]])

        pv_mesh = pv.PolyData(verts, pv_faces)

        plotter.add_mesh(pv_mesh, color="lightblue", show_edges=True)
        plotter.add_text(
            f"{result.backend}\n{result.time_ms:.1f}ms\nV={result.num_vertices}",
            font_size=10,
        )
        plotter.camera_position = "iso"

    output_path = output_dir / f"{shape_name}_backends.png"
    plotter.screenshot(output_path)
    plotter.close()
    print(f"  Saved: {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark mesh backends")
    parser.add_argument("--resolution", type=int, default=64)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument(
        "--output-dir",
        type=str,
        default="benchmark_output",
        help="Directory for output plots",
    )
    args = parser.parse_args()

    examples_dir = Path(__file__).parent.parent.parent / "examples" / "core" / "yaml"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)

    # Shapes to benchmark
    shapes = [
        ("revolve_complex", examples_dir / "revolve_complex.yaml"),
        ("formula_torus", examples_dir / "formula_torus.yaml"),
    ]

    # Filter to existing shapes
    shapes = [(name, path) for name, path in shapes if path.exists()]

    if not shapes:
        print("No example shapes found!")
        return

    backends: list[Backend] = ["skimage", "sparse-dmc"]

    print(f"Benchmarking at resolution {args.resolution}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"Output directory: {output_dir}")
    print()

    all_results: dict[str, list[BenchmarkResult]] = {}

    for shape_name, yaml_path in shapes:
        print(f"\n{'=' * 60}")
        print(f"Shape: {shape_name}")
        print(f"{'=' * 60}")

        prog = CADProgram.load_from_yaml(yaml_path)
        shape_results = []

        for backend in backends:
            result = benchmark_shape(prog, backend, args.resolution, runs=args.runs)

            if result:
                shape_results.append(result)
                print(
                    f" -> {result.time_ms:8.2f}ms  "
                    f"V={result.num_vertices:6d}  F={result.num_faces:6d}  "
                    f"CPU={result.cpu_memory_mb:6.1f}MB  GPU={result.gpu_memory_mb:6.1f}MB"
                )
            else:
                print(" -> SKIPPED (see error above)")

        all_results[shape_name] = shape_results

        # Save mesh comparison plot
        save_mesh_plot(shape_results, shape_name, output_dir)

    # Summary table
    print(f"\n{'=' * 60}")
    print("SUMMARY")
    print(f"{'=' * 60}")

    for shape_name, shape_results in all_results.items():
        if not shape_results:
            continue

        print(f"\n{shape_name}:")
        baseline = next((r for r in shape_results if r.backend == "skimage"), None)

        for r in shape_results:
            speedup = ""
            if baseline and r.backend != "skimage":
                speedup = f" ({baseline.time_ms / r.time_ms:.1f}x vs skimage)"
            print(f"  {r.backend:12s}: {r.time_ms:8.2f}ms{speedup}")


if __name__ == "__main__":
    main()
