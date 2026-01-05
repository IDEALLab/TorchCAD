"""Benchmark sparse-dmc with batched SDFs (batch_size=256, resolution=16)."""

import sys

sys.path.insert(0, ".")

import time
import tracemalloc

import torch
from torchcad.mesh_metrics import (
    _compute_surface_area_and_flux_from_mesh,
    _compute_volume_from_mesh,
    _is_watertight,
)

from torchcad.sparsedmc import sparse_sdf_to_mesh

B = 256
RESOLUTION = 16
BBOX = (-1.5, -1.5, -1.5)
BBOX_MAX = (1.5, 1.5, 1.5)


def make_sphere_sdf(radii):
    def sdf_fn(points):
        dist = torch.norm(points, dim=-1)  # [N]
        return dist.unsqueeze(0) - radii.view(B, 1)  # [B, N]

    return sdf_fn


def make_box_sdf(half_sizes):
    def sdf_fn(points):
        q = points.abs().unsqueeze(0) - half_sizes.view(B, 1, 1)  # [B, N, 3]
        outside = torch.norm(q.clamp(min=0.0), dim=-1)  # [B, N]
        inside = q.max(dim=-1).values.clamp(max=0.0)  # [B, N]
        return outside + inside

    return sdf_fn


def _get_device_allocated(device_type):
    """Return current device memory allocated in bytes."""
    if device_type == "mps" and hasattr(torch.mps, "current_allocated_memory"):
        return torch.mps.current_allocated_memory()
    if device_type == "cuda" and torch.cuda.is_available():
        return torch.cuda.memory_allocated()
    return 0


def _reset_device_mem(device_type):
    """Reset peak memory tracking."""
    if device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def report(
    name,
    verts_list,
    faces_list,
    elapsed_ms,
    cpu_peak=0,
    device_peak=0,
    device_type="cpu",
):
    n = len(verts_list)
    total_v = sum(v.shape[0] for v in verts_list)
    total_f = sum(f.shape[0] for f in faces_list)

    mem_str = f"cpu {cpu_peak / 1024 / 1024:.1f}MB"
    if device_type != "cpu":
        mem_str += f", {device_type} {device_peak / 1024 / 1024:.1f}MB"

    print(f"\n  {name}  ({elapsed_ms:.1f} ms, {mem_str})")
    print(f"  {'Batch':<18s}  {'Verts':>8s}  {'Faces':>8s}")
    print(f"  {'-' * 38}")
    for label, idx in [
        ("first (0)", 0),
        (f"mid ({n // 2})", n // 2),
        (f"last ({n - 1})", n - 1),
    ]:
        print(
            f"  {label:<18s}  {verts_list[idx].shape[0]:>8d}  {faces_list[idx].shape[0]:>8d}"
        )
    print(f"  {'total':<18s}  {total_v:>8,}  {total_f:>8,}")
    print(f"  {'avg/batch':<18s}  {total_v / n:>8.0f}  {total_f / n:>8.0f}")

    # watertight check on 5 samples
    samples = sorted({0, n // 4, n // 2, 3 * n // 4, n - 1})
    wt = [
        _is_watertight(faces_list[i].cpu()) if faces_list[i].shape[0] > 0 else None
        for i in samples
    ]
    print(f"  Watertight ({len(samples)} samples): {wt}")

    # quality on batch 0
    if verts_list[0].shape[0] > 0 and faces_list[0].shape[0] > 0:
        v0, f0 = verts_list[0].cpu(), faces_list[0].cpu()
        area, flux = _compute_surface_area_and_flux_from_mesh(v0, f0)
        vol = _compute_volume_from_mesh(v0, f0)
        print(
            f"  Batch 0: area={area.item():.4f}  vol={vol.item():.4f}  flux={flux.item():.6f}"
        )


def bench(name, sdf_fn, bbox, bbox_max, res, batch_size, device_type="cpu"):
    """Run sparse_sdf_to_mesh and measure time + memory."""
    dev = torch.device(device_type) if device_type != "cpu" else None

    _reset_device_mem(device_type)
    tracemalloc.start()
    dev_before = _get_device_allocated(device_type)

    t0 = time.perf_counter()
    vl, fl, _ = sparse_sdf_to_mesh(sdf_fn, bbox, bbox_max, res, batch_size, device=dev)
    elapsed = (time.perf_counter() - t0) * 1000

    _, cpu_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    dev_after = _get_device_allocated(device_type)
    dev_peak = dev_after - dev_before  # delta = net allocation during bench

    report(name, vl, fl, elapsed, cpu_peak, dev_peak, device_type)
    return elapsed, cpu_peak, dev_peak


def main():
    print(f"Sparse-DMC Batch Benchmark  (B={B}, res={RESOLUTION})")

    results = []

    # Sphere (CPU)
    radii = torch.linspace(0.2, 0.8, B)
    t, cp, dp = bench(
        "Sphere (256 radii)", make_sphere_sdf(radii), BBOX, BBOX_MAX, RESOLUTION, B
    )
    results.append(("Sphere (256 radii)", t, cp, dp, "cpu"))

    # Box (CPU)
    half_sizes = torch.linspace(0.2, 0.8, B)
    t, cp, dp = bench(
        "Box (256 half-sizes)", make_box_sdf(half_sizes), BBOX, BBOX_MAX, RESOLUTION, B
    )
    results.append(("Box (256 half-sizes)", t, cp, dp, "cpu"))

    # YAML shape benchmark
    yaml_path = None
    yaml_res = RESOLUTION
    yaml_B = B
    if len(sys.argv) > 1:
        yaml_path = sys.argv[1]
    if len(sys.argv) > 2:
        yaml_res = int(sys.argv[2])
    if len(sys.argv) > 3:
        yaml_B = int(sys.argv[3])

    if yaml_path:
        from pathlib import Path

        import yaml as _yaml

        from torchcad.program import CADProgram

        dev = (
            "mps"
            if torch.backends.mps.is_available()
            else "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )
        with open(yaml_path) as f:
            cfg = _yaml.safe_load(f)
        cfg["bounds"]["batch_size"] = yaml_B
        cfg["bounds"]["resolution"] = yaml_res
        params = cfg.pop("params", {})
        prog = CADProgram(cfg, params, yaml_path=Path(yaml_path), device=dev)
        prog._build_shapes()
        shape = prog._shape

        # Wrap sdf_fn to count total query points
        total_points = [0]
        total_calls = [0]
        raw_sdf_fn = shape.sdf_fn

        def counting_sdf_fn(points):
            total_points[0] += points.shape[0]
            total_calls[0] += 1
            return raw_sdf_fn(points)

        label = yaml_path.split("/")[-1]
        t, cp, dp = bench(
            f"{label} (B={yaml_B}, res={yaml_res})",
            counting_sdf_fn,
            prog.xyz_min,
            prog.xyz_max,
            yaml_res,
            yaml_B,
            device_type=dev,
        )
        results.append((label, t, cp, dp, dev))

        # Estimate FLOP/s from model architecture
        # SDF trunk: Linear(45,512) + 2*Linear(512,512) + Linear(557,512) + 2*Linear(512,512) + Linear(512,1)
        # FLOPs per Linear(in, out) = 2 * in * out (multiply-add)
        flops_per_point = (
            2 * 45 * 512
            + 2 * 512 * 512
            + 2 * 512 * 512  # block1
            + 2 * 557 * 512
            + 2 * 512 * 512
            + 2 * 512 * 512  # block2
            + 2 * 512 * 1  # head
        )  # ~2.71M per point
        # Total: B * N_total_unique_points * flops_per_point
        # N_total_unique_points summed across all sdf_fn calls
        total_flops = yaml_B * total_points[0] * flops_per_point
        tflops = total_flops / 1e12
        tflops_per_s = tflops / (t / 1000)
        print("\n  FLOP estimate (neural SDF only):")
        print(
            f"    SDF calls: {total_calls[0]}, total unique points: {total_points[0]:,}"
        )
        print(
            f"    FLOPs/point: {flops_per_point:,} x B={yaml_B} = {flops_per_point * yaml_B:,}"
        )
        print(f"    Total: {tflops:.3f} TFLOP  ({tflops_per_s:.3f} TFLOP/s)")

        # Also run B=1 for comparison
        cfg2 = dict(cfg)  # shallow copy (bounds already modified)
        cfg2["bounds"] = dict(cfg2["bounds"])
        cfg2["bounds"]["batch_size"] = 1
        prog2 = CADProgram(cfg2, params, yaml_path=Path(yaml_path), device=dev)
        prog2._build_shapes()
        shape2 = prog2._shape

        total_points_1 = [0]
        total_calls_1 = [0]
        raw_sdf_fn_1 = shape2.sdf_fn

        def counting_sdf_fn_1(points):
            total_points_1[0] += points.shape[0]
            total_calls_1[0] += 1
            return raw_sdf_fn_1(points)

        t1, cp1, dp1 = bench(
            f"{label} (B=1, res={yaml_res})",
            counting_sdf_fn_1,
            prog2.xyz_min,
            prog2.xyz_max,
            yaml_res,
            1,
            device_type=dev,
        )
        results.append((f"{label} (B=1)", t1, cp1, dp1, dev))

        total_flops_1 = 1 * total_points_1[0] * flops_per_point
        tflops_1 = total_flops_1 / 1e12
        tflops_per_s_1 = tflops_1 / (t1 / 1000)
        print("\n  FLOP estimate (B=1):")
        print(
            f"    SDF calls: {total_calls_1[0]}, total unique points: {total_points_1[0]:,}"
        )
        print(f"    Total: {tflops_1:.6f} TFLOP  ({tflops_per_s_1:.6f} TFLOP/s)")
        print(f"\n  Speedup B={yaml_B} vs B=1: {t1 / t * yaml_B:.1f}x throughput")

    # Summary
    print("\n  Summary:")
    print(f"    {'Shape':<35s}  {'Time':>8s}  {'CPU mem':>10s}  {'Device mem':>10s}")
    print(f"    {'-' * 69}")
    for name, t, cp, dp, dev in results:
        dev_str = f"{dp / 1024 / 1024:.1f}MB" if dev != "cpu" else "n/a"
        print(
            f"    {name:<35s}  {t:>7.0f}ms  {cp / 1024 / 1024:>9.1f}MB  {dev_str:>10s}"
        )


if __name__ == "__main__":
    main()
