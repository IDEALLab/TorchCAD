# Differentiable QEF Mesher

Research evaluation for a differentiable dual-contouring mesher with QEF-based sharp edge finding, GPU acceleration, and stable gradient flow.

**Date**: 2026-02-23
**Status**: Research / Future Work
**References**: fidget (Rust DC), libfive (C++ DC), diso (CUDA DiffMC/DiffDMC)

---

## Motivation

TorchCAD currently uses diso (DiffMC / DiffDMC) for differentiable mesh extraction. diso provides gradient flow from mesh vertices back to SDF grid values via linear interpolation on edges, but **cannot capture sharp features** — it rounds all edges and corners. libfive and fidget both solve this with Dual Contouring + QEF (Quadratic Error Function) vertex placement, but are non-differentiable and CPU-only.

**Goal**: Combine DC+QEF (sharp edges) with differentiability (gradients w.r.t. SDF parameters) on GPU (CUDA + pure-PyTorch fallback for MPS/CPU).

---

## Reference Codebase Summary

| | **fidget** | **libfive** | **diso** |
|---|---|---|---|
| **Algorithm** | Manifold DC + QEF (SVD) | DC + QEF (eigenvalue decomp) | Differentiable MC / Dual MC |
| **Sharp edges** | NaN gradient snap | Eigenvalue rank detection + multi-normal | None |
| **GPU** | None (CPU, Rust) | None (CPU, C++) | CUDA-only (custom kernels) |
| **Differentiable** | No | No | Yes (vertex interpolation) |
| **Gradient flow** | N/A | N/A | `dvertex/dSDF` via edge linear interp |

### fidget (Rust, CPU)
- Manifold Dual Contouring (Schaefer et al. 2006)
- QEF via SVD with adaptive rank selection (eigenvalue cutoff 1e-3 relative to max)
- 4-stage N-ary binary search (16 samples/stage) for edge intersections
- Sharp features: NaN gradient detection → snap to intersection point
- Multi-threaded (rayon work-stealing), no GPU
- Key files: `fidget-mesh/src/{octree.rs, qef.rs, dc.rs}`

### libfive (C++, CPU)
- DC + QEF with eigenvalue decomposition
- Constrained QEF solving to keep vertices in cell bounds (walks down dimensionality: cell → face → edge → corner)
- Sharp features via eigenvalue rank detection: rank 1 = surface, rank 2 = edge, rank 3 = corner
- Multiple normals at ambiguous points (`eval->features()`)
- Manifoldness checks (Ju et al. 2002): corner, leaf, and child predicates
- Neighbor sharing for watertight meshes
- Gradient normalization for numerical stability (all constraints weighted equally)
- Key files: `src/render/brep/dc/dc_tree.inl`, `include/libfive/render/brep/simplex/qef.hpp`, `src/render/brep/dc/dc_mesher.cpp`

### diso (CUDA, differentiable)
- DiffMC and DiffDMC with custom CUDA kernels
- Differentiability via `torch.autograd.Function`: forward computes mesh, backward flows `adj_verts → adj_grid` through edge linear interpolation
- Key gradient: `dt/d(f0,f1)` where `t = (iso - f0)/(f1 - f0)` is the edge interpolation parameter
- Topology treated as non-differentiable (re-execute forward in backward, fix connectivity)
- Sparse computation: prefix sums (CUB) to identify active cells
- CUDA-only, no CPU/MPS fallback
- Key files: `diso/__init__.py`, `src/cumc.cu`, `src/cudualmc.cu`

---

## Architecture: Grid-Based Differentiable DC

```
Forward Pass:
  1. Evaluate SDF on grid corners          → [N^3] values     (PyTorch, on device)
  2. Identify active cells (sign change)   → sparse cell list (prefix sum)
  3. Find edge intersections               → bisection/Newton (non-differentiable, precise)
  4. Compute normals at intersections       → torch.autograd.grad (exact SDF gradients)
  5. Per-cell QEF solve (soft SVD)         → vertex positions  (differentiable)
  6. DC face extraction                    → triangle indices  (non-differentiable topology)

Backward Pass:
  6. Topology fixed (no gradient)
  5. dvertex/d(normals, positions) via SVD backward or IFT
  4. dnormals/d(SDF params) via autograd second-order
  3. dintersection/d(SDF params) via IFT: dx*/dtheta = -(df/dx)^-1 * df/dtheta
  2. No gradient (discrete)
  1. dSDF/dparams via autograd
```

Sharp features emerge from QEF eigenvalue structure: when normals at edge intersections are nearly orthogonal, QEF naturally places vertices on the sharp edge. No explicit feature detection tables needed.

---

## The Three Hard Problems

### 1. Differentiable QEF Solve

QEF minimizes `||Ax - b||^2` where A = normals, b = position-dot-normal terms. Solution: `x = (A^T A)^-1 A^T b`.

**Problem**: libfive/fidget threshold eigenvalues to detect features (rank truncation). This is a discrete decision — when an eigenvalue crosses the cutoff, vertex positions jump discontinuously and gradients explode or vanish.

**Mitigations**:
- **Tikhonov regularization**: Solve `(A^T A + lambda*I)x = A^T b`. Prevents singular systems, biases toward mass point. Lambda controls sharpness vs. stability.
- **Soft rank truncation**: Weight eigenvalues through smooth sigmoid instead of hard threshold: `w_i = sigmoid((sigma_i - threshold) / temperature)`. Makes rank "decision" differentiable. Temperature can be annealed.
- **Lorentzian perturbation**: `sigma_i → sigma_i + epsilon` in SVD backward to prevent infinite gradients at repeated eigenvalues.

### 2. Differentiable Edge Intersection Finding

Binary search (fidget/libfive) is non-differentiable. Two options:

- **Linear interpolation** (diso approach): `t = (iso - f0) / (f1 - f0)`. Simple, differentiable, but imprecise for sharp features near edges.
- **Implicit Function Theorem** (recommended): Find intersection with bisection/Newton in forward pass (precise), compute gradients analytically in backward: `dx*/dtheta = -(df/dx)^-1 * df/dtheta` where `f(x*, theta) = 0`. Standard trick in differentiable physics. Exact and stable when `df/dx != 0` (non-grazing intersections).

**Recommendation**: Use IFT. Precise forward, exact backward, well-understood numerically.

### 3. GPU Parallelism

Octrees are inherently recursive and hard to parallelize on GPU. For v1, use **uniform grid** (like diso):
- All QEF solves are embarrassingly parallel (independent per cell)
- 3x3 SVD has closed-form solutions (Jacobi rotations for tiny matrices)
- Active cell identification via prefix sums (CUB or PyTorch cumsum)
- DC face extraction via lookup tables (like diso's MC tables)

Adaptive octree is a v2+ feature (hash-based linear octree, much more complex).

---

## Gradient Stability Assessment

| Component | Stability | Risk | Mitigation |
|---|---|---|---|
| SDF evaluation | Stable | Low | PyTorch autograd, well-tested |
| SDF gradients (normals) | Stable | Low | `torch.autograd.grad`, first-order |
| Edge intersection (IFT) | Moderate | Medium | Degenerate when `df/dx ~ 0` (grazing) — clamp/regularize denominator |
| QEF solve | **Fragile** | **High** | Near-singular A^T A at features — soft rank truncation + Tikhonov |
| SVD backward | **Fragile** | **High** | Repeated eigenvalues → infinite gradient — Lorentzian perturbation |
| Second-order SDF grads | Moderate | Medium | Needed for QEF backward w.r.t. normals — costly but PyTorch handles it |

**The QEF solve is the main battleground.** The tension between sharp features and smooth gradients is fundamental — sharp edges require near-singular systems, which are exactly the ones that cause gradient instability.

---

## Device Support Plan

| Backend | Feasibility | Notes |
|---|---|---|
| **CUDA** | High | Custom kernels for prefix sums, batched 3x3 SVD. Or Triton for QEF accumulation |
| **MPS** | Medium | Pure PyTorch path works. SVD works on MPS. No custom kernels needed |
| **CPU** | High | Pure PyTorch fallback. Slow but correct. Good for testing |

**Strategy**: Write core in pure PyTorch first (all devices). Optimize with custom CUDA/Triton kernels for hot paths. Better than diso's CUDA-only approach.

---

## Relevant Literature

- **Self-Supervised Dual Contouring (CVPR 2024)**: Explicitly notes QEF-based vertex positioning has poor gradient convergence. Proposes alternatives to QEF that are more optimization-friendly.
- **Occupancy-Based Dual Contouring (SIGGRAPH Asia 2024)**: Replaces QEF with iterative search to avoid instability. Uses occupancy functions instead of SDFs.
- **DeepMesh: Differentiable Iso-Surface Extraction**: Survey/method for differentiable mesh extraction in learning pipelines.
- **Dual Contouring of Hermite Data (Ju et al. 2002)**: Original DC paper. Manifoldness predicates used by fidget/libfive.
- **Manifold Dual Contouring (Schaefer et al. 2006)**: Manifold-guaranteed variant used by fidget.

---

## Integration with TorchCAD

### Current meshing interface (`torchcad/mesh.py`)

New backend registers as `'dc'` alongside existing `'skimage'`, `'diso-mc'`, `'diso-dmc'`:

```python
# In sdf_to_mesh():
if backend == "dc":
    return _mesh_dc(sdf_fn, xyz_min, xyz_max, resolution, batch_size, device)
```

Must return `MeshResult(vertices=List[Tensor], faces=List[Tensor], ...)`.

### SDF evaluation contract
- Input: `sdf_fn: [N, 3] → [B, N]` (batched) or `[N] `(unbatched)
- Normals: `torch.autograd.grad(sdf_fn(x).sum(), x)` — requires `x.requires_grad_(True)`
- Second-order (for QEF backward): `torch.autograd.grad` twice, or `torch.func.jacrev`

### Batch support
- Evaluate SDF per batch element, extract mesh per element
- QEF solves are per-cell, embarrassingly parallel within and across batch elements

---

## Phased Implementation Plan

### Phase 1 — Grid-Based DC, Pure PyTorch, All Devices
- Uniform grid SDF evaluation
- Linear interpolation for edge intersections (like diso, simplest start)
- QEF with Tikhonov regularization for vertex placement
- Differentiable forward/backward via autograd
- DC face extraction with lookup tables
- **Deliverable**: Sharp-edge mesher that works on CPU/MPS/CUDA, with gradient flow

### Phase 2 — Performance
- Custom CUDA kernels for active cell identification (prefix sums)
- Batched 3x3 SVD kernel (closed-form Jacobi for tiny matrices)
- Triton kernels for QEF accumulation
- Benchmark against diso

### Phase 3 — Quality
- IFT-based edge intersections (replace linear interpolation)
- Soft rank truncation with annealing schedule
- Multi-normal detection for ambiguous features (like libfive's `eval->features()`)
- Manifoldness checks (from fidget/libfive)
- Constrained QEF solving (keep vertices in cell bounds)

### Phase 4 — Adaptive Resolution
- Hash-based octree or multi-resolution grid
- Interval arithmetic for early pruning (like fidget)
- Adaptive refinement near sharp features
- This is research-grade difficulty for differentiable + adaptive

---

## Feasibility Summary

| Aspect | Difficulty | Confidence |
|---|---|---|
| Grid-based DC with QEF (non-differentiable) | Medium | Very high |
| Making vertex placement differentiable | Medium-Hard | High |
| Sharp edge quality matching libfive | Hard | Medium — soft rank truncation degrades sharpness |
| Stable gradient flow end-to-end | **Hard** | Medium — QEF near-singularity is a real problem |
| CUDA acceleration | Medium | High — embarrassingly parallel |
| MPS/CPU fallback | Easy | Very high — pure PyTorch path |
| Adaptive octree (v2+) | Very Hard | Low — GPU octree + differentiable tree is research-grade |

**Verdict**: Buildable, with real research-grade challenges around QEF gradient stability. Phase 1 (grid-based, pure PyTorch) is very achievable. The hard open question is whether soft rank truncation can preserve sharp features well enough while maintaining stable gradients — the CVPR 2024 paper suggests this is genuinely difficult and may require alternatives to classical QEF.
