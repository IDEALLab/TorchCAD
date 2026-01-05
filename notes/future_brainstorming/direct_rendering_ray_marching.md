# Direct Rendering via Ray Marching — Brainstorming

## Motivation

TorchCAD currently renders SDFs by:
1. Evaluating SDF on a dense 3D grid (512³ = 134M points)
2. Extracting a mesh (marching cubes / FlexiCubes / diso)
3. Rendering the mesh with PyVista

This is expensive. For quick previews, we don't need a mesh at all — we just need an image. Inspired by [fidget](https://github.com/mkeeter/fidget)'s meshless rendering, we can **ray march (sphere trace) directly through the SDF** to produce a shaded image without mesh extraction.

## How It Would Work

```
Camera setup (position, look-at, FOV)
  → Generate ray origins + directions (one per pixel, e.g. 512×512)
  → Sphere trace loop (64-128 steps):
      For each active ray:
        eval SDF at current position → distance d
        advance ray by d
        if d < epsilon: mark as hit
  → For hit pixels: compute normal via autograd (∂SDF/∂x, ∂SDF/∂y, ∂SDF/∂z)
  → Apply Phong/Lambert shading
  → Output image (matplotlib or save PNG)
```

## Why This Suits TorchCAD

### Normals Are Free via Autograd
Unlike fidget (which needs a separate gradient evaluator), TorchCAD can compute exact surface normals with `torch.autograd.grad(sdf_values, positions)`. No finite differences, no mesh normals — just automatic differentiation through the SDF computation graph. This is a genuine advantage of being PyTorch-native.

### No Changes to Existing SDFs
The SDF callable `fn(points: [N, 3]) -> [B, N]` works as-is. Ray marching just calls it repeatedly with different point sets. Zero refactoring of primitives or operations.

### Massively Fewer Evaluations
A 512×512 preview image = 262K rays × 64 steps = ~17M SDF evaluations.
Compare to 512³ grid = 134M evaluations for mesh extraction.
That's roughly **8x fewer evaluations**, plus no mesh extraction overhead.

### GPU-Parallel
All rays are evaluated simultaneously per step. Each step is a single batched PyTorch SDF call on ~262K points — exactly the kind of large-batch GPU work PyTorch is optimized for.

## Estimated Performance

| Resolution | Rays   | Steps | Total Evals | Est. GPU  | Est. CPU  |
|-----------|--------|-------|-------------|-----------|-----------|
| 256×256   | 65K    | 64    | 4.2M        | ~15ms     | ~200ms    |
| 512×512   | 262K   | 64    | 16.8M       | ~50ms     | ~800ms    |
| 1024×1024 | 1M     | 64    | 67M         | ~150ms    | ~3s       |

Compare: mesh extraction at 512³ + marching cubes + PyVista render = 1-5 seconds total. Ray marching at 512×512 on GPU would be **10-100x faster** for a preview.

## Comparison: Fidget vs What We'd Build

| Aspect | Fidget | TorchCAD Ray Marching |
|--------|--------|-----------------------|
| Language | Rust + hand-written JIT assembly | Python + PyTorch |
| SDF eval | Native SIMD (NEON/AVX2) | PyTorch tensor ops (CUDA/CPU) |
| Spatial accel | Interval arithmetic + tape simplification | None (sphere tracing is naturally adaptive) |
| Normals | Separate gradient evaluator | Free via torch.autograd |
| Rendering method | Hierarchical voxel rasterization (column-based) | Sphere tracing (ray marching) |
| Per-pixel cost | Evaluate along Z-column at fixed spacing | Evaluate along ray with adaptive step size |
| Output | Depth + normals buffer | Depth + normals buffer |
| Interactivity | Must re-evaluate per viewpoint | Must re-evaluate per viewpoint |

Key difference: Fidget's approach is **voxel rasterization** (walk columns at fixed spacing, accelerated by interval arithmetic). Ours would be **sphere tracing** (walk rays at adaptive spacing, no interval arithmetic needed). Sphere tracing is simpler to implement and naturally adaptive — it takes big steps in empty space and tiny steps near surfaces.

## Fidget Techniques We Can't Use (and Why)

### Interval Arithmetic
Fidget evaluates SDFs over spatial intervals `[x_lo, x_hi]` to prove entire regions empty/full. This requires every SDF operation to have an interval-aware version. TorchCAD's SDFs are opaque closures — we can't inspect or modify their internals. Implementing this would require rewriting every primitive and operation with dual codepaths. **Not worth it.**

### Tape Simplification
Fidget records which min/max branches are taken during interval evaluation, then prunes dead code for child tiles. This requires an expression tree representation. TorchCAD's SDFs are compiled Python closures — no expression tree to simplify. **Not applicable.**

### JIT to Native SIMD
Fidget compiles SDF expressions to hand-written aarch64/x86_64 assembly. TorchCAD relies on PyTorch's kernel dispatch, which adds per-op overhead but benefits from CUDA parallelism. **Different tradeoff** — we're slower per-element but process more elements in parallel.

## Known Challenges

### 1. Lipschitz Violations
Sphere tracing assumes `|∇SDF| ≤ 1` — each step safely advances by the SDF value. TorchCAD SDFs that may violate this:

- **`smooth_union` / `smooth_intersection`**: logsumexp-based, gradient can exceed 1 near blend regions
- **`formula2d` / `formula3d`**: arbitrary user expressions, no gradient guarantee
- **Neural SDFs**: no Lipschitz constraint during training
- **NACA airfoil**: known bad SDF (gradient magnitude ~0.06 on centerline — under-steps, causing very slow convergence rather than overshoot)

**Mitigation options:**
- **Safety factor**: multiply step size by 0.5-0.8. Costs more steps but handles most violations.
- **Step clamping**: `step = min(sdf_value * safety, max_step)` to prevent huge jumps
- **Relaxed sphere tracing** (Keinert et al. 2014): allows overshooting with backtracking
- **Per-shape Lipschitz estimate**: tag shapes with their Lipschitz constant, divide step accordingly

### 2. Sequential Step Dependency
Each sphere tracing step depends on the previous position. This means ~64 sequential PyTorch kernel launches. Each launch has ~10-50μs overhead on GPU → 0.6-3.2ms just in dispatch overhead. This is the main bottleneck — the actual SDF evaluation may be faster than the launch overhead.

**Mitigation**: Use `torch.compile()` (PyTorch 2.0+) to fuse the tracing loop into a single kernel. Or write a custom CUDA kernel for the tracing loop. Or accept the overhead — 50-150ms per frame is still much faster than mesh extraction.

### 3. Thin Features
If a shape has features thinner than the minimum step size, sphere tracing can miss them entirely. Rays step right through thin walls.

**Mitigation**: Binary search refinement when a sign change is detected (step went from positive SDF to negative → bisect to find surface).

### 4. No Mesh Output
Ray marching produces an image, not a mesh. Can't export to STL/OBJ, can't compute volume/surface area, can't do FEM.

**This is fine** — ray marching is a preview mode, not a replacement for mesh extraction. The existing mesh pipeline stays for export and analysis.

### 5. Batch Dimension
TorchCAD SDFs return `[B, N]` for B parameter variants. For preview with B=1, just squeeze. For previewing all B variants, render B separate images (naturally parallel — multiply ray count by B, or render sequentially).

## Rough API Sketch

```python
# New function in core.py or a new direct_render.py
from torchcad.direct_render import render_sdf

shape = CADProgram.load_from_yaml("my_shape.yaml")
sdf_fn = shape.sdf  # or shape.get_sdf()

image = render_sdf(
    sdf_fn,
    bounds=(-2, 2, -2, 2, -2, 2),  # world-space bounding box
    resolution=(512, 512),  # image resolution
    camera_position=(5, 5, 5),  # eye position
    look_at=(0, 0, 0),  # target
    up=(0, 0, 1),  # up vector
    fov=45,  # field of view (degrees)
    max_steps=64,  # sphere tracing steps
    epsilon=1e-4,  # convergence threshold
    safety_factor=0.8,  # Lipschitz safety margin
    light_dir=(1, 1, 1),  # directional light
    device="cuda",  # or 'cpu', 'mps'
)

# image is a dict with:
#   'rgb': [H, W, 3] numpy array (shaded)
#   'depth': [H, W] numpy array
#   'normals': [H, W, 3] numpy array
#   'hit_mask': [H, W] bool array

# Display
import matplotlib.pyplot as plt

plt.imshow(image["rgb"])
plt.show()

# Or save
plt.imsave("preview.png", image["rgb"])
```

### YAML integration (future)
```yaml
# In the YAML file
render:
  mode: direct          # 'direct' or 'mesh' (default)
  resolution: [512, 512]
  camera: [5, 5, 5]
  look_at: [0, 0, 0]
```

## Key Implementation Components

1. **Camera / ray generation**: Given position, look-at, FOV → generate ray origins and directions for each pixel. Standard pinhole camera model. ~50 lines.

2. **Sphere tracing loop**: The core algorithm. For all rays in parallel, step forward by SDF value. Mask out converged rays. ~80 lines.

3. **Normal computation**: `torch.autograd.grad(sdf(hit_points), hit_points)` → surface normals. ~20 lines.

4. **Shading**: Phong or Lambert shading given normals and light direction. Optional SSAO. ~40 lines.

5. **Bounding box clipping**: Intersect rays with bounding box to find valid [t_near, t_far] range. Prevents marching into infinity. ~30 lines.

## What This Is NOT

- **Not a replacement for mesh extraction** — mesh is still needed for STL export, volume computation, FEM, etc.
- **Not interactive** (initially) — each viewpoint requires re-tracing. Could become interactive with torch.compile or a live matplotlib/pygame loop.
- **Not as fast as fidget** — PyTorch overhead per step is higher than native Rust/JIT. But it's much faster than the current mesh pipeline for previews.
- **Not interval arithmetic** — we skip fidget's core innovation because it would require rewriting all SDF operations. Sphere tracing gives us "good enough" spatial adaptivity for free.

## Open Questions

1. **torch.compile compatibility**: Can the tracing loop be compiled? Would need to test with TorchCAD's SDF closures — dynamic control flow (masking converged rays) might not compile cleanly.

2. **MPS support**: Apple Silicon GPU via MPS. `torch.autograd.grad` should work on MPS, but some ops fall back to CPU. Need to test.

3. **Anti-aliasing**: Single ray per pixel gives aliased edges. Options: supersampling (2x2 rays per pixel), or post-process edge detection + blur.

4. **Transparency / cutaway views**: Could implement by continuing ray marching after first hit (for cross-sections, x-ray views). Useful for inspecting internal structure.

5. **Shadow rays**: Cast secondary rays toward light source for self-shadowing. Doubles the cost but dramatically improves visual quality.

6. **Ambient occlusion**: Approximate by evaluating SDF at points offset along the normal (cheap AO). Fidget does SSAO in post-processing.

## References

- [fidget](https://github.com/mkeeter/fidget) — Rust SDF evaluation with JIT, interval arithmetic, hierarchical rasterization
- [Inigo Quilez - SDF ray marching](https://iquilezles.org/articles/distfunctions/) — definitive reference for SDF sphere tracing
- [Keinert et al. 2014 - Enhanced Sphere Tracing](https://erleuchtet.org/~cupe/permanent/enhanced_sphere_tracing.pdf) — relaxed sphere tracing with over-relaxation
- [Hart 1996 - Sphere Tracing](https://graphics.stanford.edu/courses/cs348b-20-spring-content/uploads/hart.pdf) — original sphere tracing paper
