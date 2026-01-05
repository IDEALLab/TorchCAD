"""
Benchmark bezier_surface (control_net mode) with B=256, resolution=16, on MPS.

Uses torch.profiler to report top 20 ops by self_cpu_time_total.
Measures wall time, MPS memory, and mesh output statistics.
"""

import sys

sys.path.insert(0, ".")

import time

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from torchcad.sparsedmc import sparse_sdf_to_mesh
from torchcad.stdlib.surface import bezier_surface

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
B = 256
RESOLUTION = 16
BBOX_MIN = (-2.5, -2.5, -2.5)
BBOX_MAX = (2.5, 2.5, 2.5)


def build_control_net(B: int, device: torch.device) -> torch.Tensor:
    """
    Build a [B, 4, 4, 3] control net with per-batch variation.

    Base shape: a smooth arch / saddle surface spanning [-2, 2] in x and y,
    with z heights controlled by the control points.  Each batch element gets
    a different z-offset on the interior control points, producing B distinct
    surface shapes.
    """
    # Base grid: 4x4 control points in (x, y) plane
    # u direction -> x:  [-2, -0.67, 0.67, 2]
    # v direction -> y:  [-2, -0.67, 0.67, 2]
    xs = torch.tensor([-2.0, -0.67, 0.67, 2.0], device=device)
    ys = torch.tensor([-2.0, -0.67, 0.67, 2.0], device=device)

    # [4, 4, 3] base net
    base = torch.zeros(4, 4, 3, device=device)
    for i in range(4):
        for j in range(4):
            base[i, j, 0] = xs[i]
            base[i, j, 1] = ys[j]
            base[i, j, 2] = 0.0

    # Expand to [B, 4, 4, 3]
    net = base.unsqueeze(0).expand(B, -1, -1, -1).clone()

    # Per-batch variation: offset the 4 interior control points in z
    # This creates B different arch/dome/saddle shapes
    offsets = torch.linspace(-1.5, 1.5, B, device=device)  # [B]
    for i in [1, 2]:
        for j in [1, 2]:
            net[:, i, j, 2] = offsets  # dome height varies per batch

    return net


def get_mps_mem():
    """Return current MPS memory in bytes (0 if not available)."""
    if hasattr(torch.mps, "current_allocated_memory"):
        return torch.mps.current_allocated_memory()
    return 0


def main():
    # Device selection
    if torch.backends.mps.is_available():
        device = torch.device("mps")
        device_name = "MPS"
    elif torch.cuda.is_available():
        device = torch.device("cuda")
        device_name = "CUDA"
    else:
        device = torch.device("cpu")
        device_name = "CPU"

    print("Bezier Surface Benchmark")
    print(f"  B={B}, resolution={RESOLUTION}, device={device_name}")
    print(f"  bbox: {BBOX_MIN} -> {BBOX_MAX}")
    print(f"  PyTorch: {torch.__version__}")
    print()

    # Build control net
    net = build_control_net(B, device)
    print(f"  Control net shape: {list(net.shape)}")
    print(f"  Control net device: {net.device}")

    # Build shape
    shape = bezier_surface(control_net=net)
    print(f"  Shape batch_size: {shape.batch_size}")
    print(f"  Shape device: {shape.device}")
    print()

    # Track SDF call stats
    total_points = [0]
    total_calls = [0]

    def counting_sdf_fn(points):
        """Wrapper that counts query points and calls."""
        total_points[0] += points.shape[0]
        total_calls[0] += 1
        return shape(points)

    # -----------------------------------------------------------------------
    # Warmup run (exclude from timing)
    # -----------------------------------------------------------------------
    print("  Warmup run...")
    _ = sparse_sdf_to_mesh(
        counting_sdf_fn,
        BBOX_MIN,
        BBOX_MAX,
        RESOLUTION,
        B,
        device=device,
        triangulate=True,
    )
    total_points[0] = 0
    total_calls[0] = 0
    print("  Warmup done.\n")

    # -----------------------------------------------------------------------
    # Profiled run
    # -----------------------------------------------------------------------
    mem_before = get_mps_mem()

    activities = [ProfilerActivity.CPU]
    # MPS profiling is not supported by torch.profiler; we profile CPU ops
    # which include the dispatched MPS kernels

    print("  Running profiled benchmark...")
    with (
        profile(
            activities=activities,
            record_shapes=True,
            with_stack=False,
        ) as prof,
        record_function("bezier_surface_mesh"),
    ):
        t0 = time.perf_counter()
        verts_list, faces_list, _ = sparse_sdf_to_mesh(
            counting_sdf_fn,
            BBOX_MIN,
            BBOX_MAX,
            RESOLUTION,
            B,
            device=device,
            triangulate=True,
        )
        # Synchronize MPS before measuring time
        if device.type == "mps":
            torch.mps.synchronize()
        elif device.type == "cuda":
            torch.cuda.synchronize()
        elapsed_ms = (time.perf_counter() - t0) * 1000

    mem_after = get_mps_mem()
    mem_delta = mem_after - mem_before

    # -----------------------------------------------------------------------
    # Results
    # -----------------------------------------------------------------------
    print(f"\n{'=' * 70}")
    print("  RESULTS")
    print(f"{'=' * 70}")

    print(f"\n  Wall time:        {elapsed_ms:.1f} ms")
    print(f"  Device:           {device_name}")
    if device.type in ("mps", "cuda"):
        print(f"  Memory before:    {mem_before / 1024 / 1024:.1f} MB")
        print(f"  Memory after:     {mem_after / 1024 / 1024:.1f} MB")
        print(f"  Memory delta:     {mem_delta / 1024 / 1024:.1f} MB")

    print(f"\n  SDF calls:        {total_calls[0]}")
    print(f"  Total points:     {total_points[0]:,}")

    # Mesh stats
    n = len(verts_list)
    total_v = sum(v.shape[0] for v in verts_list)
    total_f = sum(f.shape[0] for f in faces_list)
    print(f"\n  Batches:          {n}")
    print(f"  Total vertices:   {total_v:,}")
    print(f"  Total faces:      {total_f:,}")
    print(f"  Avg verts/batch:  {total_v / n:.0f}")
    print(f"  Avg faces/batch:  {total_f / n:.0f}")

    # Sample a few batches
    print(f"\n  {'Batch':<16s}  {'Verts':>8s}  {'Faces':>8s}")
    print(f"  {'-' * 36}")
    for label, idx in [
        ("first (0)", 0),
        (f"mid ({n // 2})", n // 2),
        (f"last ({n - 1})", n - 1),
    ]:
        nv = verts_list[idx].shape[0] if idx < len(verts_list) else 0
        nf = faces_list[idx].shape[0] if idx < len(faces_list) else 0
        print(f"  {label:<16s}  {nv:>8d}  {nf:>8d}")

    # Throughput: for bezier surface, no neural net => report SDF evals/s
    # Actually total_points is already the cumulative count
    evals_per_sec = total_points[0] / (elapsed_ms / 1000)
    print(f"\n  SDF throughput:   {evals_per_sec:,.0f} points/s")
    print(f"                    {evals_per_sec * B:,.0f} (point x batch)/s")
    print("  (No neural net -- TFLOP/s not applicable for bezier surface)")

    # -----------------------------------------------------------------------
    # Profiler: top 20 ops
    # -----------------------------------------------------------------------
    print(f"\n{'=' * 70}")
    print("  TOP 20 OPS BY self_cpu_time_total")
    print(f"{'=' * 70}\n")

    print(
        prof.key_averages().table(
            sort_by="self_cpu_time_total",
            row_limit=20,
        )
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
