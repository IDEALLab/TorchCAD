#!/usr/bin/env python3
"""Benchmark meshing backends on revolve_complex.yaml"""

import os

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"  # Apple Silicon compatibility

import cProfile
import subprocess
import sys
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

import numpy as np
import pyvista as pv
import torch

from torchcad import CADProgram
from torchcad.core import Backend


def get_memory_mb():
    """Get current memory usage in MB (CPU and MPS if available)."""
    # CPU memory via tracemalloc
    _current, peak = tracemalloc.get_traced_memory()
    cpu_mb = peak / 1024 / 1024

    # MPS memory if available
    mps_mb = 0
    if torch.backends.mps.is_available():
        try:
            # MPS doesn't have direct memory query, but we can check allocated
            mps_mb = torch.mps.current_allocated_memory() / 1024 / 1024
        except:  # noqa: E722
            pass

    return cpu_mb, mps_mb


def load_program_with_resolution(yaml_path: str, resolution: int) -> CADProgram:
    """Load a CAD program and override resolution."""
    prog = CADProgram.load_from_yaml(yaml_path)

    # Override resolution in config
    config = prog.config.copy()
    config["bounds"]["resolution"] = resolution

    return CADProgram(config, params=prog.params)


def get_single_mesh(result):
    """Extract single MeshResult from possibly batched/multi-body result."""
    if isinstance(result, dict):
        # Multi-body - get first
        return next(iter(result.values()))
    if isinstance(result, list):
        # Batched - get first
        return result[0]
    return result


def get_verts_faces(mesh_result):
    """Extract vertices and faces as numpy arrays from MeshResult."""
    # MeshResult uses list-based format: vertices/faces are List[Tensor]
    verts_tensor = (
        mesh_result.vertices[0]
        if isinstance(mesh_result.vertices, list)
        else mesh_result.vertices
    )
    faces_tensor = (
        mesh_result.faces[0]
        if isinstance(mesh_result.faces, list)
        else mesh_result.faces
    )

    # Convert to numpy (move to CPU first if on GPU/MPS)
    verts_np = verts_tensor.detach().cpu().numpy()
    faces_np = faces_tensor.detach().cpu().numpy()

    return verts_np, faces_np


def benchmark_backend(prog: CADProgram, backend: Backend, device: str = "cpu") -> tuple:
    """Benchmark a single backend, return (mesh_result, time_seconds, cpu_mb, mps_mb)."""
    # Force device by setting default
    if device == "cpu":
        torch.set_default_device("cpu")

    # Warmup run (skip for timing)
    try:
        _ = prog.mesh(mesher=backend)
    except Exception as e:
        print(f"  Warmup failed for {backend}: {e}")
        return None, float("inf"), 0, 0

    # Clear memory tracking
    tracemalloc.reset_peak()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()

    # Timed run with memory tracking
    tracemalloc.start()
    start = time.perf_counter()
    try:
        result = prog.mesh(mesher=backend)
        elapsed = time.perf_counter() - start

        # Get memory usage
        cpu_mb, mps_mb = get_memory_mb()
        tracemalloc.stop()

        # Extract single mesh from potentially batched result
        mesh = get_single_mesh(result)
        return mesh, elapsed, cpu_mb, mps_mb
    except Exception as e:
        tracemalloc.stop()
        print(f"  Benchmark failed for {backend}: {e}")
        return None, float("inf"), 0, 0


def profile_backend(prog: CADProgram, backend: Backend, output_file: str):
    """Profile a backend and save to file."""
    profiler = cProfile.Profile()
    profiler.enable()

    _ = prog.mesh(mesher=backend)

    profiler.disable()
    profiler.dump_stats(output_file)
    print(f"  Saved profile to {output_file}")


def create_grid_plot(results: dict, resolutions: list, backends: list[Backend]):
    """Create a grid plot of all meshes with timing info."""

    pl = pv.Plotter(shape=(len(resolutions), len(backends)), window_size=[1800, 900])

    for i, res in enumerate(resolutions):
        for j, backend in enumerate(backends):
            pl.subplot(i, j)

            mesh_result, elapsed, cpu_mb, mps_mb = results[(res, backend)]

            if mesh_result is not None:
                # Convert to PyVista mesh
                verts_np, faces_np = get_verts_faces(mesh_result)

                # PyVista format: [n_verts, v0, v1, v2, ...]
                n_faces = faces_np.shape[0]
                pv_faces = np.hstack(
                    [np.full((n_faces, 1), 3, dtype=np.int64), faces_np]
                ).flatten()

                pv_mesh = pv.PolyData(verts_np, pv_faces)
                pv_mesh.compute_normals(inplace=True)

                pl.add_mesh(pv_mesh, color="lightblue", smooth_shading=True)
                mem_str = f"{cpu_mb:.0f}MB" + (
                    f"+{mps_mb:.0f}MB MPS" if mps_mb > 0 else ""
                )
                pl.add_text(
                    f"{backend} @ {res}\n{elapsed:.3f}s | {mem_str}\n{len(verts_np)} verts, {n_faces} faces",
                    font_size=10,
                    position="upper_left",
                )
            else:
                pl.add_text(
                    f"{backend} @ {res}\nFAILED", font_size=10, position="upper_left"
                )

            pl.view_isometric()  # type: ignore[call-arg]

    pl.link_views()
    pl.show()


def main() -> None:
    yaml_path = str(
        Path(__file__).parent.parent.parent.parent
        / "examples"
        / "core"
        / "yaml"
        / "revolve_complex.yaml"
    )
    resolution = 128

    # Test configurations: (backend, device, label)
    configs: list[tuple[Backend, str, str]] = [
        ("skimage", "cpu", "skimage (CPU)"),
    ]

    print("=" * 70)
    print(f"MESHING BENCHMARK: revolve_complex.yaml @ {resolution} resolution")
    print("=" * 70)

    results = {}

    prog = load_program_with_resolution(yaml_path, resolution)

    for backend, device, label in configs:
        print(f"\n  Benchmarking {label}...")

        # Reset device before each test
        if device == "mps" and torch.backends.mps.is_available():
            torch.set_default_device("mps")
        else:
            torch.set_default_device("cpu")

        mesh_result, elapsed, cpu_mb, mps_mb = benchmark_backend(prog, backend, device)
        results[label] = (mesh_result, elapsed, cpu_mb, mps_mb)

        if mesh_result is not None:
            verts_np, faces_np = get_verts_faces(mesh_result)
            mem_str = f"CPU: {cpu_mb:.1f}MB"
            if mps_mb > 0:
                mem_str += f", MPS: {mps_mb:.1f}MB"
            print(
                f"    Time: {elapsed:.3f}s, Verts: {len(verts_np)}, Faces: {len(faces_np)}, {mem_str}"
            )
        else:
            print("    FAILED")

    # Print summary table
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"{'Configuration':<22} {'Time (s)':<12} {'CPU MB':<12} {'MPS MB':<12}")
    print("-" * 58)

    for backend, device, label in configs:
        if label in results:
            _, elapsed, cpu_mb, mps_mb = results[label]
            print(f"{label:<22} {elapsed:<12.3f} {cpu_mb:<12.1f} {mps_mb:<12.1f}")

    # Profile all backends on CPU
    print("\n--- Profiling (CPU only) ---")

    profile_dir = Path(__file__).parent.parent.parent.parent / "profiles"
    profile_dir.mkdir(exist_ok=True)

    torch.set_default_device("cpu")

    profile_files = []
    backends: list[Backend] = ["skimage"]
    for backend in backends:
        profile_file = str(profile_dir / f"profile_{backend}_128_cpu.prof")
        print(f"  Profiling {backend}...")
        profile_backend(prog, backend, profile_file)
        profile_files.append((backend, profile_file))

    # Open snakeviz
    print("\n--- Opening snakeviz ---")
    for idx, (backend, profile_file) in enumerate(profile_files):
        port = 8080 + idx
        subprocess.Popen(
            [
                str(
                    Path(__file__).parent.parent.parent.parent
                    / ".venv"
                    / "bin"
                    / "snakeviz"
                ),
                profile_file,
                "-p",
                str(port),
            ]
        )
        print(f"  {backend}: http://127.0.0.1:{port}")
        time.sleep(1)

    print("\nSnakeviz servers running. Press Ctrl+C to stop.")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nDone.")


if __name__ == "__main__":
    os.chdir(Path(__file__).parent.parent.parent.parent)
    main()
