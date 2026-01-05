# Overlap & Auto-Bounding-Box Plan

## Goal

Compute differentiable intersection volume between shapes, with automatic per-body bounding boxes. No manual `xyz_min`/`xyz_max` needed.

## Prior Work (branch `feature/overlap-v1`)

A working v1 implementation exists on branch `feature/overlap-v1` (commit `8b10247`). It implements the core grid+sigmoid method but requires manually specified bounding boxes.

### V1 Architecture

**Core method** (`torchcad/overlap.py`):
1. Create uniform 3D grid in bounding box
2. Evaluate both SDFs on all grid points: `sdf_fn(points: [N, 3]) -> [B, N]`
3. Sigmoid indicators: `sigma(x) = sigmoid(-sdf(x) / epsilon)`
4. Intersection volume: `V = V_bbox * mean(sigma_a * sigma_b)`

**Epsilon** (sigmoid temperature): auto-default `max_extent / 50`. Controls boundary sharpness — larger = smoother gradients for optimization, smaller = more accurate volume.

**Program-level API** (`torchcad/program.py`):
```python
prog = CADProgram.load_from_yaml("overlap_two_spheres.yaml")  # output: [body_a, body_b]
vol = prog.compute_intersection_volume("sphere_a", "sphere_b")
```

**Direct API** (`torchcad/overlap.py`):
```python
from torchcad import compute_intersection_volume

vol = compute_intersection_volume(shape_a, shape_b, xyz_min, xyz_max, resolution=64)
```

### V1 Test Suite (`tests/test_overlap.py`)

- Analytical validation: two overlapping spheres (volume ~1.309), containment, non-overlapping, sphere-box bounds
- Differentiability: gradient existence, gradient direction (dV/d(distance) < 0), optimization convergence
- Edge cases: identical shapes, epsilon sensitivity, batched parameters, 2D shape rejection
- Program API: multi-body YAML, error messages for single-body/invalid names

### V1 Benchmark Results (`tests/benchmark_overlap.py`)

**Resolution scaling (batch=1, two unit spheres at distance 1):**

| Resolution | Time | Est. Memory | Error % | vs Mesh Extraction |
|-----------|------|------------|---------|-------------------|
| 16 | 0.12 ms | 0.2 MB | 11.6% | 1.4x faster |
| 32 | 0.38 ms | 1.4 MB | 2.3% | 1.4x faster |
| 64 | 1.3 ms | 11 MB | 2.5% | 1.5x faster |
| 128 | 3.2 ms | 88 MB | 5.0% | 3.4x faster |

Error at res=128 > res=64 because auto-epsilon overestimates at fine grids. A smaller epsilon fixes this.

**Batch throughput (resolution=64):**

| Batch | Total | Per Instance |
|------:|------:|------------:|
| 1 | 1.1 ms | 1.05 ms |
| 8 | 3.4 ms | 0.43 ms |
| 32 | 9.3 ms | 0.28 ms |
| 128 | 32 ms | 0.25 ms |
| 512 | 121 ms | 0.24 ms |

**Headline**: batch=512 at resolution=128 completes in 3.7s (7.3 ms/instance), no OOM on 36 GB machine.

### V1 Limitations

1. **Manual bounding box** — user must specify `xyz_min`/`xyz_max`
2. **Full-domain grid** — wastes points when intersection is small relative to domain
3. **Thin shell problem** — grid can miss thin intersections entirely
4. **Memory bottleneck** — SDF broadcasts to `[B, N, 3]` where N = resolution^3

---

## V2 Plan: Auto-Bounding-Box + Tight Overlap Domain

### Feature 1: Per-Body Bounding Boxes

Automatically compute axis-aligned bounding boxes (AABBs) for each shape. Two tiers:

**Tier 1 — Analytical (primitives + standard ops):**
- Sphere: `center +/- radius` per axis
- Box: `center +/- size/2` per axis
- Union: union of child AABBs
- Intersection: intersection of child AABBs
- Difference: AABB of base shape
- Translate: shift AABB by offset
- Rotate: AABB of rotated AABB (8 corners -> transform -> re-AABB, conservative)
- Mirror: reflect and union
- Extrude: extend 2D AABB along extrusion axis
- Revolve: compute from max radial distance of profile

**Tier 2 — Numerical (formula, neural, complex CSG):**
- Evaluate SDF on a coarse 16^3 grid (4096 points) over a conservative initial domain
- Per batch element, find the AABB of points where `SDF < 0`
- Add one grid-cell of padding
- Initial domain comes from YAML bounds or a conservative default

**Shape class addition:**
```python
class Shape:
    def bbox(self) -> Tuple[Tensor, Tensor]:
        """Returns (bbox_min, bbox_max) as [B, 3] tensors."""
```

### Feature 2: Auto-Bounds for Meshing

Remove the need for manual `xyz_min`/`xyz_max` in common operations:
```python
# Current (v1)
mesh = shape.get_mesh((-2, -2, -2), (2, 2, 2), resolution=64, backend="skimage")

# Proposed (v2)
mesh = shape.get_mesh(resolution=64, backend="skimage")  # auto-bounds from bbox
```

### Feature 3: Tight Overlap Domain

When computing intersection volume, use the intersection of both shapes' AABBs:

```python
def compute_intersection_volume(shape_a, shape_b, resolution=64):
    bbox_a_min, bbox_a_max = shape_a.bbox()  # [B, 3]
    bbox_b_min, bbox_b_max = shape_b.bbox()  # [B, 3]

    # AABB early-out
    overlap_min = torch.max(bbox_a_min, bbox_b_min)  # [B, 3]
    overlap_max = torch.min(bbox_a_max, bbox_b_max)  # [B, 3]
    no_overlap = (overlap_min >= overlap_max).any(dim=-1)  # [B]
    # Return 0 for non-overlapping elements

    # Grid only in the overlap region
    ...
```

### Feature 4: Per-Batch-Element Bounding Boxes with Normalized Grid

Different batch elements can have different AABBs. Use a normalized grid:

```python
grid = linspace(-1, 1, resolution)  # [N, 3] normalized
scale = (overlap_max - overlap_min) / 2  # [B, 3]
offset = (overlap_max + overlap_min) / 2  # [B, 3]
world_points = grid.unsqueeze(0) * scale.unsqueeze(1) + offset.unsqueeze(1)  # [B, N, 3]
```

The SDF broadcast already handles `[B, N, 3]` — the subtraction `[B, N, 3] - [B, 1, 3]` works without code changes in the primitives. The only change is that `compute_intersection_volume` passes `[B, N, 3]` instead of `[N, 3]`.

The volume formula becomes: `V[b] = bbox_volume[b] * mean(product[b])` where `bbox_volume` is now a `[B]` tensor since each element has a different domain size.

### Future: Mesh-Based Penetration (Thin Shell Case)

For thin shells intersecting solid bodies, grid-based volume doesn't work (shell has near-zero volume in 3D). A separate function:

```python
def compute_penetration(thin_shape, solid_shape, resolution=64):
    """Fraction of thin_shape's surface inside solid_shape."""
    mesh = thin_shape.get_mesh(resolution=resolution, backend="skimage")
    sdf_values = solid_shape(mesh.vertices)  # [N] or [B, N]
    penetration = torch.sigmoid(-sdf_values / eps)
    return penetration.mean()  # differentiable with flexicubes/diso
```

This is a different metric (surface penetration fraction, not volume) but more useful for collision avoidance with thin bodies. Deferred — implement after auto-bbox is working.

---

## Implementation Order

1. **Per-body AABB** — Add `bbox()` to Shape, implement for all primitives + operations
2. **Auto-bounds for overlap** — Update `compute_intersection_volume` to use bbox intersection + normalized grid
3. **Auto-bounds for meshing** — Make `xyz_min`/`xyz_max` optional in `get_mesh()`
4. **Tests + benchmarks** — Port v1 tests (from `feature/overlap-v1`), add bbox tests, re-run benchmarks

## Files to Create/Modify

- `torchcad/core.py` — Add `bbox()` method to Shape
- `torchcad/stdlib/primitives.py` — Return bbox info from each primitive
- `torchcad/stdlib/operations.py` — Propagate bbox through CSG/transforms
- `torchcad/overlap.py` — Port from v1, add auto-bbox + normalized grid
- `torchcad/program.py` — Port `compute_intersection_volume` wrapper from v1
- `torchcad/__init__.py` — Export `compute_intersection_volume`
- `tests/test_overlap.py` — Port from v1 + new bbox tests
- `tests/test_bbox.py` — Dedicated bbox tests (per primitive, per operation, batched)
- `documentation/overlap_design.md` — Port from v1, update with auto-bbox details
- `examples/core/yaml/overlap_two_spheres.yaml` — Port from v1
- `CLAUDE.md` — Update overlap section
- `README.md` — Update overlap section
