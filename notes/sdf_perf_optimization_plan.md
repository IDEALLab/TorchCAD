# SDF Pipeline Performance Optimization Plan

**Date**: 2026-03-09
**Context**: GLUE2 forward pass profiling on RTX 4090, B=32, fus_res=16, wing_res=32

**Note (2026-03-15)**: Phases 1-6 of this plan are superseded by `warp_port_plan.md`, which targets the same flattening/compilation approach but using NVIDIA Warp kernels instead of `torch.compile` + CUDA Graphs. Strategies E, F, G, M from `dmc-optimization-ideas.md` remain independent and complementary.

---

## Current Performance

| Metric | Value |
|--------|-------|
| Wall time/epoch | 0.45s (no profiling overhead) |
| GPU utilization | ~0.5 TFLOP/s of 90 TFLOP/s (**0.5%**) |
| CUDA kernels/epoch | ~98k |
| Avg kernel duration | 2.25 us |
| GPU active time | ~37% of wall clock |
| Peak memory (B=32, wing=32) | ~6.1 GB |
| Peak memory (B=32, wing=64) | ~21.5 GB (OOM at B=32) |

## Phase Breakdown (B=32, fus=16, wing=32)

| Phase | Time | % |
|-------|------|---|
| box_placement_sdf | 149ms | 20% |
| octree_final_sdf (w/ grad) | 114ms | 15% |
| octree_level_{0,1,2}_sdf_eval | ~104ms each | 42% total |
| wing_meshing | 98ms | 13% |
| internals_gd_cleanup | 25ms | 3% |
| triangulate + DMC | ~35ms | 5% |
| neural inference (all) | <10ms | <2% |

## Root Cause: Kernel Launch Overhead

GPU is starved by **~98k tiny kernel launches/epoch** (avg 2.25us). The CSG tree recurses through Python, launching separate CUDA kernels for each transform/primitive/boolean.

Top kernels (nsight): elementwise binary 15.5%, torch.cat 9.6%, small sgemm 8.4%, elementwise unary 8%, reduce 7.9%, GeLU 5.7%.

**Note on neural primitives**: `neural2d`/`neural3d` (e.g. the airfoil SDF MLP) are the exception — they launch properly batched matmuls (fp16 gemm at ~263us avg) and make more efficient use of the GPU. The poor overall utilization comes from the CSG/transform ops surrounding them.

### SDF tree (fuselage.yaml)

10 nodes: 6 bezier_surface + 1 box + intersection(7) + mirror + union(2). Each octree level walks the full tree. 4 levels × full tree = ~40 recursive SDF traversals per fuselage mesh.

### Octree query points (fus_res=16, B=4)

| Level | Points | Notes |
|-------|--------|-------|
| 0 | 27 | coarse 3^3 |
| 1 | 125 | |
| 2 | 729 | |
| Final (w/ grad) | 4,369 | near-surface only |

Wing octree (res=32): final level ~28k points.

## Memory Analysis

**Autograd overhead is zero** — `requires_grad=True` vs `False` adds <1 MB. All memory is in the sparse-dmc mesh data: octree cells, corner SDFs `[B,K,8]`, vertex/face buffers.

| Config | Peak | Per-sample |
|--------|------|-----------|
| B=32, wing=32 | 6.1 GB | ~191 MB |
| B=32, wing=64 | 21.5 GB | ~673 MB |
| B=64, wing=32 | 12.4 GB | ~193 MB |
| B=64, wing=64 | OOM (~43 GB) | ~673 MB |
| B=128, wing=32 | OOM (~25 GB) | ~193 MB |
| B=128, wing=64 | OOM (~86 GB) | ~673 MB |

Memory scales linearly with B. Wing res 32→64 is ~3.5x (octree sparsity helps vs naive 8x). Gradient checkpointing won't help — the cost is data, not autograd graph.

---

## Optimization Phases

### Phase 1: Pre-compose Affine Transforms

**Goal**: collapse transform chains (mirror + translate + scale) into single 4x4 affine per leaf primitive.

**What**: at build time, walk CSG tree and pre-multiply affine matrices. At eval time: one batched matmul transforms all query points, then eval leaf SDF directly.

**Where**: `torchcad/stdlib/operations.py` — `translate()`, `scale()`, `mirror()`, `rotate()`.

**Expected gain**: ~10-15% kernel count reduction. Eliminates elementwise ops from chained transforms.

**Memory impact**: negligible (saves a few `[B,N,3]` temporaries per transform).

**Effort**: 1-2 days

---

### Phase 2: Vectorized (Flat) SDF Tree Evaluation

**Goal**: eliminate Python-level CSG tree recursion.

**What**: flatten evaluation into 3 stages:
1. Apply all affine transforms in one batched matmul: `[N_leaves, B, N_pts, 3]`
2. Evaluate all leaf SDFs in parallel (fixed-count loop or batched call)
3. Reduce via pre-built schedule: min/max/negate ops in tree order

Needs a "compilation" step that walks tree once and produces:
- `affines: [N_leaves, 4, 4]` — pre-composed affine per leaf
- `leaf_fns: list[Callable]` — leaf SDF functions
- `reduce_schedule: list[tuple]` — (op, left_idx, right_idx)

Neural leaf SDFs (neural2d/3d) are already efficiently batched — they stay as-is in the leaf_fns list. The flattening targets the CSG reduction + affine chains around them.

**Where**: new module `torchcad/flat_eval.py` or method on `CADProgram`.

**Expected gain**: ~40-50% of fuselage SDF time (~25% total). Eliminates Python dispatch overhead.

**Memory impact**: moderate reduction — reuse 2 scratch buffers for tree reduce instead of N intermediate tensors.

**Effort**: 3-5 days

**Risks**: heterogeneous leaf SDF signatures, batched params, autograd preservation.

---

### Phase 3: torch.compile the Flat SDF

**Goal**: fuse remaining small kernels in flattened SDF.

**What**: wrap flat eval in `torch.compile(mode="reduce-overhead")`. After Phase 2, the eval is pure tensor ops with static shapes → no graph breaks.

**Prerequisites**: Phase 2 complete. No `.item()`, no data-dependent control flow, fixed tensor shapes.

**Expected gain**: additional 20-30% of SDF eval time. Fuses elementwise + reduce into fewer large kernels.

**Memory impact**: positive — compiler eliminates intermediate allocations from fused ops.

**Effort**: 1-2 days (if Phase 2 is clean)

**Risks**: bezier_surface internals may contain graph breaks. Recompilation on shape changes.

---

### Phase 4: Octree Infrastructure Optimization

**Goal**: eliminate dynamic shapes in octree refinement.

**What**:
- Replace `torch.unique()` with pre-allocated hash tables or dense grids
- Replace boolean mask indexing with scatter/gather on padded buffers
- Remove `.item()` calls — compute Lipschitz threshold as tensor ops
- Fixed-size buffers with valid-count tensor

**Where**: `torchcad/sparsedmc/core.py` — `octree_sdf_eval()`

**Expected gain**: 5-10% total. Enables compiling the full octree.

**Memory impact**: slight increase from padding, but predictable allocation (no fragmentation).

**Effort**: 2-3 days

---

### Phase 5: CUDA Graphs

**Goal**: eliminate kernel launch overhead entirely.

**What**: capture forward pass as CUDA graph after Phases 2-4 make everything static. Replay eliminates CPU-GPU sync + launch latency.

**Prerequisites**: Phases 2-4. All shapes deterministic. Fixed batch size, padded octree levels.

**Expected gain**: additional 10-15%.

**Memory impact**: CUDA graphs pre-allocate all memory — no runtime allocation overhead.

**Effort**: 1 day

---

### Phase 6: Custom Triton Kernels (Optional)

**Goal**: maximum fusion for leaf SDF + CSG reduce.

**What**: Triton kernels for bezier_surface SDF eval + tree reduction in one fused kernel.

**Expected gain**: diminishing returns. Only if Phases 1-5 insufficient.

**Effort**: 3-5 days

---

## Expected Cumulative Impact

| After Phase | Est. time/epoch | Speedup | GPU util |
|-------------|----------------|---------|----------|
| Current | 0.45s | 1x | 0.5% |
| Phase 1 | ~0.40s | 1.1x | ~0.6% |
| Phase 2 | ~0.25s | 1.8x | ~2% |
| Phase 3 | ~0.18s | 2.5x | ~4% |
| Phase 4 | ~0.15s | 3x | ~5% |
| Phase 5 | ~0.10-0.12s | 3.5-4x | ~8-10% |
| Phase 6 | ~0.08s | ~5x | ~12% |

GPU utilization stays moderate even at max optimization because the workload is fundamentally small (5k-30k query points). The 4090 is designed for million-element matmuls.

## Profiling Artifacts

- nsight trace: `/cluster/scratch/taebersold/logs/glue1_nsys.nsys-rep`
- SDF call profiler: `~/projects/GLUE2/glue1_torchcad/profile_sdf_calls.py`
- Memory profiler: `~/projects/GLUE2/glue1_torchcad/profile_memory2.py`
- PhaseTimer + MeshTimer results: `glue1_prof3` job logs
