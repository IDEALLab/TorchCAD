# DMC Meshing Optimization Ideas

Goal: B=256, res=16 in <250ms.
Current: ~1.5s (neural wing), ~1.15s (bezier surface) on MPS M4 Max.

## Where time goes

- Neural net inference: **70-80%** of total time
- Composition overhead (closures, CSG, transforms): **negligible** (~3-5%)
- Octree management + GPU-CPU syncs: ~10-15%
- DMC mesh extraction: ~2-3%
- Per-batch output compaction (torch.unique loop): variable, 256 syncs

Call chain for neural wing SDF:

```
union(right_wing, left_wing)
  right_wing = loft(scale(neural2d), axis=y, same_shape=True)
  left_wing  = mirror(right_wing, plane=xz)
```

Per SDF call: union evaluates both branches = 2 full neural net forward passes.
With 4 octree levels, that's 8 neural evals total.

---

## Strategy M — mirror+union domain folding

**Problem**: `union(shape, mirror(shape))` evaluates the neural net twice per SDF call.

**Solution**: Replace with `abs()` domain folding:

```python
# instead of: sdf = min(shape(x,y,z), shape(x,-y,z))  — 2 evals
# do:         sdf = shape(x, |y|, z)                    — 1 eval
```

Folding the mirror axis via `abs()` is mathematically equivalent. For any point
at negative y, `|y|` maps it to the positive side, giving the mirrored SDF.

**Impact**: 2x speedup on the dominant cost (neural inference). Applies to every
symmetric geometry (wings, tails, twin boom fuselage).

**Implementation options**:
1. Detect mirror+union pattern in program.py and auto-fold
2. New `symmetric_union` / `mirror_union` primitive
3. Optimize `mirror` itself when offset=0

**Test on MPS**: pure algorithmic change, device-independent. Verify SDF values match.

**Combined with dense mode (A)**: 8 neural evals -> 1.
(4 octree levels x 2 union branches -> 1 dense x 1 folded)

## Strategy A — dense mode for res<=16

**Problem**: at res=16, octree does 4 SDF calls with tiny tensors (27, ~60, ~300,
~2000 points). GPU is barely utilized at early levels.

**Solution**: skip octree entirely. Dense grid = 17^3 = 4913 unique corners.
Single SDF call.

**Why it's better**: 4913 points in one matmul vs ~2400 points spread across four
matmuls. Single large matmul has much better GPU utilization. The [256, 27, 512]
matmul at octree level 0 barely warms the GPU.

**Tradeoffs**:
- Dense evaluates ~2x more total points (4913 vs ~2400)
- But 1 kernel launch vs 4, no octree overhead (dedup, Lipschitz, subdivision)
- Break-even: res=32 is borderline (35937 dense pts vs ~8000 octree pts)

**Effort**: ~30 lines in `octree_sdf_eval()`.

## Strategy B — eliminate per-batch torch.unique loop

**Problem**: `core.py:689` loops `for b in range(B)` calling `torch.unique()`
per element. Each unique causes a GPU-CPU sync (data-dependent output size).
256 syncs.

**Solution**: replace with scatter + cumsum + argsort + gather (all fixed-shape
ops, zero syncs):

1. **scatter_**: mark used vertices per batch -> `used [B, V]` bool (1 kernel)
2. **cumsum**: build contiguous remapping -> `new_idx [B, V]` (1 kernel)
3. **gather**: remap face indices -> `remapped [B, Q, 4]` (1 kernel)
4. **argsort**: pack used vertices to front of array (1 kernel, stable sort)
5. **gather**: compact vertices -> `[B, max_v, 3]` (1 kernel)
6. final: 1 bulk `.cpu()` transfer + python slicing to `List[Tensor]`

**Why not torch.unique**:
- CUDA unique uses Thrust sort internally, always syncs to report output size
- Cannot be vmapped (data-dependent shapes)
- Cannot be captured in CUDA Graphs
- No batched variant exists in PyTorch or third-party libs

**Why scatter+cumsum works**:
- All ops have fixed known output shapes -> zero syncs
- All fully batched on CUDA (single kernel per op)
- CUDA Graph compatible (prerequisite for CUDA Graphs later)
- O(B*V) vs O(B*N*log(N))
- [256, 8001] bool mask = ~2MB, negligible

**Test on CUDA**: sync cost is device-specific, profile with Nsight.

## Strategy E — torch.compile + TF32

**What**: Inductor backend generates fused Triton kernels. Only works at the
`nn.Module` level — compiling the full SDF closure fails because Dynamo can't
trace dynamically loaded inference modules.

**Scope**: compiles only the neural net forward pass (the `nn.Linear` layers +
GELU). Does NOT touch loft, CSG, octree, or DMC code.

**TF32**: `torch.set_float32_matmul_precision('high')` enables TF32 tensor
cores for fp32 matmuls. Free 29% speedup on neural SDF. PyTorch 2.7 defaults
`allow_tf32=False` — must explicitly enable.

**Benchmark (2026-03-05, RTX 4090, B=64, truly batched params, chunk=4096)**:

| config | res=64 (ms) | res=128 (ms) | vs baseline |
|--------|-------------|--------------|-------------|
| fp32 eager | 3240 | 12438 | — |
| fp32 + tf32 | 2328 | — | **1.39x** |
| fp32 + compile + tf32 | 2161 | 8126 | **1.50x** |

- TF32 = 29% free (uses TF32 tensor cores for fp32 matmuls)
- compile = +7% on top of TF32 (fuses GELU into matmul Triton kernels)
- TF32 only affects neural net matmuls, not DMC or analytical SDF

**nsys profile (B=64, res=64)**:
- Baseline: 67% SGEMM, 25% GELU (1652 instances), 15539 kernel launches
- compile+tf32: GELU fused into Triton kernels, kernel count −26%
- 345 cudaStreamSynchronize (octree) unchanged

**TF32 is a good fallback if fp16 isn't viable** — see Strategy F.

**Also**: `mode="reduce-overhead"` uses CUDA Graphs to eliminate kernel launch
overhead entirely (~5-10us per launch x hundreds of launches). Requires fixed
tensor shapes. Strategy B (scatter+cumsum) is prerequisite — torch.unique blocks
CUDA Graph capture.

**Test on CUDA only.**

## Strategy F — fp16 neural inference

**What**: `torch.autocast("cuda", dtype=torch.float16)` around the neural net
forward pass. autocast is smart: matmuls in fp16, reductions + sin/cos in fp32.

**METADATA-driven**: model declares `"precision": "fp16"` in METADATA,
TorchCAD wraps the forward call with autocast. Model also declares
`"compile": true` for torch.compile. See `neural_primitives.py`.

**Benchmark (2026-03-05, RTX 4090, B=64, truly batched params, chunk=4096)**:

| config | res=64 (ms) | VRAM | vs fp32 baseline | max SDF err |
|--------|-------------|------|------------------|-------------|
| fp32 eager | 3240 | 1.91GB | — | — |
| **fp16** | **1362** | **1.48GB** | **2.38x** | 7.1e-3 |
| **fp16 + compile** | **1125** | **1.37GB** | **2.88x** | 8.2e-3 |
| fp16 + compile + tf32 | 1125 | 1.37GB | 2.88x | 8.4e-3 |

res=128: fp16+compile = 4205ms vs fp32 12438ms = **2.96x**.

- **fp16 alone = 2.38x** — single biggest win
- **fp16 + compile = 2.88x** — compile adds 17% on top (GELU fusion)
- **TF32 irrelevant with fp16** — autocast already uses fp16 tensor cores
- VRAM drops 28% (1.91→1.37GB) — fp16 activations are half size
- Max SDF error ~8e-3, mean ~7e-4 — negligible for meshing
- fp16 vs bf16: fp16 gives better precision (10 vs 7 bits mantissa), same
  throughput on RTX 4090. SDF values bounded, no overflow risk. Use fp16.

**Recommended default**: `"precision": "fp16", "compile": true` in METADATA.

## Strategy G — no chunking on CUDA

**Problem**: `_chunked_sdf_eval` in `core.py:19` splits points into chunks to
stay within the MPS matmul element limit (~4.6B elements). This Python loop +
`torch.cat` accounted for **27% of time** on MPS at B=256.

**Solution**: on CUDA, there is no such limit. Set `max_points_per_chunk=None`
and evaluate all points in a single call. Zero loop overhead, zero cat overhead.

**Impact**: eliminates 27% overhead that exists only due to MPS workaround.
Trivial — just don't pass a chunk size on CUDA.

**Note**: might want to keep chunking as a fallback for very high resolutions
where GPU memory is tight. But for res=16 (4913 pts) or res=32 (35937 pts) at
B=256, a single unchunked call should fit easily in CUDA VRAM.

## Strategy C — branchless SDF (remove .any() syncs)

**What**: replace `.any()`-based Python branches with `torch.where()`:
- `surface.py:466` — `is_degen.any()` -> always compute both paths, select with torch.where
- `core.py` ambiguity resolution — remove early-exit `.any()` checks

**Impact**: removes several GPU-CPU syncs per SDF call.

---

## Combined estimate (updated 2026-03-05)

Based on real benchmarks (RTX 4090, B=64, truly batched params):

| strategy | speedup | status |
|----------|---------|--------|
| F: fp16 autocast | **2.38x** | **done** — METADATA `"precision": "fp16"` |
| E: torch.compile (model) | **+17%** | **done** — METADATA `"compile": true` |
| E: TF32 (fallback for fp32) | 1.39x | done — `set_float32_matmul_precision('high')` |
| F+E combined | **2.88x** | **done** |
| M: mirror fold | ~2x (neural) | not started |
| A: dense mode res<=16 | ~1.5x | not started |
| B: scatter+cumsum | ~1.2x (DMC) | not started |
| G: no chunking on CUDA | unclear | blocked by VRAM (B=64 OOMs at res>=64) |

Current best: fp16+compile = **1125ms** (B=64, res=64) vs 3240ms fp32 eager.

Main remaining bottlenecks:
1. Chunking overhead — Python loop over 4096-pt chunks, many kernel launches
2. 345 octree sync calls — data-dependent refinement
3. 2x redundant neural eval from union(wing, mirror(wing)) — Strategy M

## Benchmarking

Benchmark script: `scripts/benchmark_dmc_optim.py`

```bash
# wall-time:
python scripts/benchmark_dmc_optim.py \
    --batch 64 --res 64 --chunk-size 4096 \
    --precision fp16 --compile --warmup 2 --repeat 3

# nsys profile:
nsys profile -t cuda,nvtx,osrt \
    --capture-range=cudaProfilerApi --capture-range-end=stop \
    -o profile_name \
    python scripts/benchmark_dmc_optim.py \
    --batch 64 --res 64 --chunk-size 4096 --precision fp16 --compile --repeat 1

# quick stats:
nsys stats --report cuda_gpu_kern_sum --force-export=true profile_name.nsys-rep
nsys stats --report cuda_api_sum --force-export=true profile_name.nsys-rep
```

nsys-rep files and JSON results: `/cluster/scratch/taebersold/TorchCAD/benchmark/`

---

## Other notes

- MPS matmul limit (~4.6B elements) forces chunking at B=256. Not an issue on CUDA.
- Neural arch: AirfoilSDFNet = 6 layers x 512 wide, GELU, Fourier encoding
  (10 bands), skip connection at layer 3. ~0.8M params. ~2.71M FLOPs per point.
- BWBSDFNet (3D) supports GELU or SIREN activation (configurable).
- Union evaluates ALL children on ALL points — no spatial pruning.
- Loft's `same_shape` optimization already skips redundant neural eval when
  shape_start is shape_end.
