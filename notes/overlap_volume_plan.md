# Plan: `overlap_volume` — Hierarchical SDF Overlap with Sigmoid Weighting

## Context

TorchCAD currently has `CADProgram.overlap()` which only works for unrotated axis-aligned boxes (AABB intersection). This is too limited — we need overlap volume computation between **any** SDF shapes, optimized for GPU with high batch counts (B >> 1).

The approach combines:
- **Hierarchical uniform grid** with user-defined refinement levels
- **Lipschitz-1 property** of SDFs for efficient cell classification (1 center eval per cell)
- **Sigmoid weighting** for differentiable volume (enables gradient-based overlap optimization)
- **Absolute error bounds** from Lipschitz classification

This replaces the existing `overlap()` method.

## Files to Modify

| File | Action |
|------|--------|
| `torchcad/overlap.py` | Rewrite — add `OverlapResult`, `sdf_overlap_volume()`, `_make_grid()`, `_subdivide_cells()`. Keep `aabb_overlap_volume()` as internal fast-path utility. |
| `torchcad/program.py` | Replace `overlap()` at line 1549 with `overlap_volume()`. Auto-detect AABB fast path, otherwise delegate to `sdf_overlap_volume()`. |
| `tests/core/test_overlap_volume.py` | New test file. |

## Data Structure

```python
@dataclass
class OverlapResult:
    volume: Tensor  # [B] sigmoid-weighted overlap volume (differentiable)
    uncertainty: (
        Tensor  # [B] Lipschitz error bound (absolute, same cubic units as volume)
    )
```

## Core Algorithm — `sdf_overlap_volume()`

```python
def sdf_overlap_volume(
    shape1: Shape, shape2: Shape,
    bounds_min: Tensor, bounds_max: Tensor,  # [3]
    base_res: int = 8,
    levels: int = 4,
    lipschitz: float = 1.0,
    epsilon: float = 0.01,
) -> OverlapResult:
```

### Per-level loop

1. **Evaluate** both SDFs at active cell centers -> `[B, N_active]`
2. **Sigmoid weight**: `w = sigma(-sdf1/eps) * sigma(-sdf2/eps)` -> `[B, N_active]` (differentiable)
3. **Lipschitz classify** (for refinement decisions only, NOT for volume):
   - `r = lipschitz * half_diagonal`
   - **Inside both**: `sdf1 < -r AND sdf2 < -r` -> resolved (sigmoid ~ 1.0)
   - **Outside either**: `sdf1 > r OR sdf2 > r` -> resolved (sigmoid ~ 0.0)
   - **Mixed**: needs refinement
4. **Accumulate**: `volume += (w * resolved_mask).sum(-1) * cell_vol`
5. **Subdivide** mixed cells -> 8 subcells each, propagate per-batch active mask
6. **Final level**: accumulate mixed cells with sigmoid weight, set `uncertainty = mixed_count * cell_vol`

### Differentiability

Refinement decisions use bool comparisons (no grad). Gradient flows through `w = sigma(...)` only. This is correct: refinement is geometric, volume computation is differentiable. Inside cells have near-zero gradient (sigmoid saturated), gradient signal concentrates on mixed cells near boundaries — exactly the cells refined to finest level.

### Batching strategy

All B geometry variants share the same grid. At each level, subdivide cells that are mixed for ANY batch element (union of mixed). Batch elements where a cell is already resolved carry `active=False` — still evaluated (wasted but cheap, keeps tensors regular) but sigmoid is ~0/~1 and doesn't affect their uncertainty.

Shape evaluation: pass `cells` as `[N, 3]`, Shape auto-unsqueezes to `[1, N, 3]`, broadcasts with `[B, ...]` params to produce `[B, N]`.

### Grid and subdivision

```python
def _make_grid(bounds_min, bounds_max, resolution):
    """Uniform grid cell centers. Returns [R^3, 3] tensor."""
    # linspace per axis from min+half_step to max-half_step
    ...


def _subdivide_cells(centers, half_size):
    """Split each cell into 8 subcells. [M, 3] -> [M*8, 3]."""
    quarter = half_size / 2
    signs = tensor([[-1, -1, -1], [-1, -1, 1], ..., [1, 1, 1]])  # [8, 3]
    offsets = signs * quarter  # [8, 3]
    return (centers[:, None, :] + offsets[None, :, :]).reshape(-1, 3)
```

### Complexity

For `base_res=8, levels=4`: effective resolution = 128^3 ~ 2M cells equivalent, but typically evaluating only 5-10% (mixed shell). Per level: 1 batched SDF call per shape. Memory: `O(B * N_mixed)`. No GPU sync points, no irregular data structures.

## CADProgram Method

```python
def overlap_volume(
    self, name_a: str, name_b: str,
    bounds: dict | None = None,   # defaults to program bounds
    base_res: int = 8,
    levels: int = 4,
    lipschitz: float = 1.0,
    epsilon: float = 0.01,
) -> OverlapResult:
```

- Builds both shapes via `self.build(name_a)`, `self.build(name_b)`
- Extracts `bounds_min/max` from `bounds` arg or `self.config['bounds']`
- Auto-detects unrotated boxes -> AABB fast path (returns `OverlapResult` with `uncertainty=0`)
- Otherwise -> `sdf_overlap_volume()`

Reuses existing:
- `_resolve_box_params()` from `overlap.py` for AABB detection
- `aabb_overlap_volume()` from `overlap.py` for fast path
- `Shape.__call__` batching contract from `core.py`

## Analytical Test Cases

### 1. Box-box overlap (axis-aligned)

```
Box A: center=(0,0,0), size=(2,2,2)  ->  [-1,1]^3
Box B: center=(1,0,0), size=(2,2,2)  ->  [0,2] x [-1,1] x [-1,1]
Overlap: [0,1] x [-1,1] x [-1,1] = 1 * 2 * 2 = 4.0
```

Also test: no overlap (gap), full containment (smaller box inside larger), edge-touching (volume=0).

### 2. Sphere-sphere overlap (lens formula)

```
V = pi * (r1 + r2 - d)^2 * (d^2 + 2d(r1+r2) - 3(r1-r2)^2) / (12d)
```

Test cases:
- Equal spheres r=1, d=1.0: V = 1.3090 (5*pi/12)
- Equal spheres r=1, d=0.5: V = 3.2725
- Unequal r1=1, r2=0.5, d=1.0: V = 0.1636
- Concentric (d=0): V = volume of smaller sphere = (4/3)*pi*r_small^3

### 3. Sphere fully inside box

Sphere r=0.5 centered in box size=4. Overlap = sphere volume = (4/3)*pi*(0.5)^3 = 0.5236.

### 4. Half-overlap by translation

Box A at origin, Box B translated so exactly half of A is inside B. Overlap = half of A's volume. Easy to construct and verify.

### 5. No overlap

Two shapes placed far apart. Volume should be ~0 (within epsilon tolerance from sigmoid tails). Uncertainty should also be ~0.

## Full Test Plan

| Test | Verifies |
|------|----------|
| Box-box: partial overlap | Matches analytical value within tolerance |
| Box-box: no overlap | volume ~ 0 |
| Box-box: full containment | volume = smaller box volume |
| Box-box: AABB auto-detect | uses fast path, uncertainty = 0 |
| Sphere-sphere: equal, d=1 | Matches lens formula within tolerance |
| Sphere-sphere: equal, d=0.5 | Matches lens formula within tolerance |
| Sphere-sphere: concentric | volume = smaller sphere volume |
| Sphere-box: sphere inside box | volume = sphere volume |
| Batched B>1 varying overlap | Per-element volumes differ correctly |
| Convergence: more levels -> less uncertainty | uncertainty monotonically decreases |
| Convergence: more levels -> volume stabilizes | volume change < uncertainty at each level |
| Lipschitz > 1 | Larger uncertainty but still correct bounds (volume in [vol, vol+unc]) |
| Differentiability | `result.volume.sum().backward()` produces non-zero gradients on shape params |
| Gradient correctness | Finite-difference check vs autograd for translated sphere |
| Epsilon sensitivity | Smaller epsilon -> volume closer to hard counting |
| Empty domain | bounds don't contain either shape -> volume = 0 |

### Tolerance strategy

SDF overlap volume is approximate. Tolerance depends on effective resolution:
- `base_res=8, levels=4` -> 128^3 effective -> cell size ~ domain/128
- For domain [-2,2]^3, cell size ~ 0.03, cell_vol ~ 3e-5
- Expect ~1% relative error for smooth shapes (sphere, box)

Tests should use `rtol=0.02` (2% relative tolerance) for analytical comparisons at reasonable resolution (base_res=8, levels=4-5).

## Implementation Order

1. `OverlapResult` dataclass in `overlap.py`
2. `_make_grid()` and `_subdivide_cells()` helpers in `overlap.py`
3. `sdf_overlap_volume()` core algorithm in `overlap.py`
4. `overlap_volume()` method in `program.py` (replacing `overlap()`)
5. Tests: analytical box-box and sphere-sphere first, then batched/differentiability
