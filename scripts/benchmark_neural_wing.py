"""
Benchmark: neural airfoil wing — B=256 sparse-dmc on MPS at res=16/32/64.
Measures wall time, peak MPS memory, estimates TFLOP/s, and profiles MPS ops.
"""

import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pathlib import Path

import torch
import yaml as _yaml
from torch.profiler import ProfilerActivity, profile
from torchcad.mesh_metrics import _is_watertight

from torchcad.program import CADProgram
from torchcad.sparsedmc import sparse_sdf_to_mesh

# ── Config ────────────────────────────────────────────────────────────
YAML_PATH = os.path.join(
    os.path.dirname(__file__), "../../GLUE2/glue1_torchcad/wing_airfoil_sdf.yaml"
)
RESOLUTIONS = [16, 32, 64]
B_BATCH = 256
DEVICE = "mps"

# Neural SDF architecture FLOPs per point:
#   Linear(45,512) + 2×Linear(512,512) + Linear(557,512) + 2×Linear(512,512) + Linear(512,1)
FLOPS_PER_POINT = (
    2 * 45 * 512
    + 2 * 512 * 512
    + 2 * 512 * 512
    + 2 * 557 * 512
    + 2 * 512 * 512
    + 2 * 512 * 512
    + 2 * 512 * 1
)  # ~2.71M


def load_prog(yaml_path, batch_size, device, res):
    with open(yaml_path) as f:
        cfg = _yaml.safe_load(f)
    cfg["bounds"]["batch_size"] = batch_size
    cfg["bounds"]["resolution"] = res
    params = cfg.pop("params", {})
    dev = torch.device(device) if isinstance(device, str) else device
    defaults = {"Ma": 0.5, "Re": 5e7, "Cl": 1.0, "span": 5.0, "chord": 0.5}
    for k, v in defaults.items():
        if k not in params:
            params[k] = torch.tensor([[v]], device=dev)
    for k, v in params.items():
        if isinstance(v, torch.Tensor):
            v = v.to(dev)
            if v.shape[0] < batch_size:
                v = v.expand(batch_size, -1).contiguous()
            params[k] = v
    prog = CADProgram(cfg, params, yaml_path=Path(yaml_path), device=dev)
    prog._build_shapes()
    return prog


def wrap_counting(sdf_fn):
    state = {"points": 0, "calls": 0}

    def fn(points):
        state["points"] += points.shape[0]
        state["calls"] += 1
        return sdf_fn(points)

    return fn, state


def fmt_mem(b):
    if b < 1024**2:
        return f"{b / 1024:.1f} KB"
    return f"{b / 1024**2:.1f} MB"


def run_bench(res, do_profile=False):
    """Run B=256 sparse-dmc on MPS at given resolution. Returns dict of results."""
    prog = load_prog(YAML_PATH, B_BATCH, DEVICE, res)
    sdf_fn, st = wrap_counting(prog._shape.sdf_fn)

    # warmup
    _ = sdf_fn(torch.zeros(10, 3, device=DEVICE))
    if hasattr(torch.mps, "synchronize"):
        torch.mps.synchronize()

    mem_before = (
        torch.mps.current_allocated_memory()
        if hasattr(torch.mps, "current_allocated_memory")
        else 0
    )
    st["points"] = 0
    st["calls"] = 0

    def mesh_run():
        return sparse_sdf_to_mesh(
            sdf_fn,
            prog.xyz_min,
            prog.xyz_max,
            res,
            B_BATCH,
            device=torch.device(DEVICE),
        )

    if do_profile:
        with profile(activities=[ProfilerActivity.CPU], record_shapes=True) as prof:
            t0 = time.perf_counter()
            vl, fl, _ = mesh_run()
            if hasattr(torch.mps, "synchronize"):
                torch.mps.synchronize()
            elapsed = (time.perf_counter() - t0) * 1000
    else:
        t0 = time.perf_counter()
        vl, fl, _ = mesh_run()
        if hasattr(torch.mps, "synchronize"):
            torch.mps.synchronize()
        elapsed = (time.perf_counter() - t0) * 1000
        prof = None

    mem_after = (
        torch.mps.current_allocated_memory()
        if hasattr(torch.mps, "current_allocated_memory")
        else 0
    )

    total_v = sum(v.shape[0] for v in vl)
    total_f = sum(f.shape[0] for f in fl)
    total_flops = B_BATCH * st["points"] * FLOPS_PER_POINT
    tflops = total_flops / 1e12
    tflops_s = tflops / (elapsed / 1000) if elapsed > 0 else 0

    samples = [0, B_BATCH // 4, B_BATCH // 2, 3 * B_BATCH // 4, B_BATCH - 1]
    wt = [_is_watertight(fl[i].cpu()) if fl[i].shape[0] > 0 else None for i in samples]

    return {
        "res": res,
        "elapsed": elapsed,
        "mem_delta": mem_after - mem_before,
        "total_v": total_v,
        "total_f": total_f,
        "sdf_calls": st["calls"],
        "sdf_points": st["points"],
        "tflops": tflops,
        "tflops_s": tflops_s,
        "watertight": wt,
        "prof": prof,
    }


# ── Main ──────────────────────────────────────────────────────────────
print(f"Neural Airfoil Wing — B={B_BATCH} sparse-dmc on MPS")
print(f"{'=' * 70}")

# B=1 skimage baseline (CPU, res=16 for reference)
prog1 = load_prog(YAML_PATH, 1, "cpu", 16)
prog1._shape.sdf_fn(torch.zeros(1, 3))  # warmup
t0 = time.perf_counter()
mesh1 = prog1.mesh(mesher="skimage")
t_sk = (time.perf_counter() - t0) * 1000
print(
    f"\nBaseline: B=1 skimage CPU res=16 → {t_sk:.1f} ms  "
    f"({mesh1.vertices[0].shape[0]} v, {mesh1.faces[0].shape[0]} f)"
)

results = []
for res in RESOLUTIONS:
    # Profile only the highest resolution
    do_prof = res == RESOLUTIONS[-1]
    r = run_bench(res, do_profile=do_prof)
    results.append(r)

    print(
        f"\nres={res:>3d}  |  {r['elapsed']:>7.1f} ms  |  "
        f"mem {fmt_mem(r['mem_delta']):>10s}  |  "
        f"{r['tflops_s']:.3f} TFLOP/s"
    )
    print(
        f"         |  {r['total_v']:>7,} v  {r['total_f']:>7,} f  |  "
        f"SDF: {r['sdf_calls']} calls, {r['sdf_points']:,} pts  |  "
        f"WT: {r['watertight']}"
    )

# ── Summary table ─────────────────────────────────────────────────────
print(f"\n{'=' * 70}")
print(
    f"{'Res':>5s}  {'Time':>8s}  {'MPS mem':>10s}  {'TFLOP/s':>9s}  "
    f"{'SDF pts':>10s}  {'Verts':>8s}  {'Faces':>8s}  {'vs serial':>10s}"
)
print(f"{'-' * 70}")
for r in results:
    serial_est = t_sk * B_BATCH  # ms
    speedup = serial_est / r["elapsed"] if r["elapsed"] > 0 else 0
    print(
        f"{r['res']:>5d}  {r['elapsed']:>7.1f}ms  {fmt_mem(r['mem_delta']):>10s}  "
        f"{r['tflops_s']:>8.3f}  {r['sdf_points']:>10,}  "
        f"{r['total_v']:>8,}  {r['total_f']:>8,}  {speedup:>9.1f}×"
    )

# ── MPS Profile (highest res) ────────────────────────────────────────
prof_result = results[-1]
if prof_result["prof"] is not None:
    print(f"\n{'=' * 70}")
    print(
        f"MPS Profile (res={prof_result['res']}, B={B_BATCH})  — top 30 ops by CPU time"
    )
    print(f"{'=' * 70}")
    print(
        prof_result["prof"].key_averages().table(sort_by="cpu_time_total", row_limit=30)
    )

    # Also show self CPU time
    print("\n— top 30 ops by self CPU time")
    print(
        prof_result["prof"]
        .key_averages()
        .table(sort_by="self_cpu_time_total", row_limit=30)
    )
