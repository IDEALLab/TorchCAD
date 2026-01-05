# Differentiable CAD - Initial Ideas

Notes from exploring libfive and planning a JAX/PyTorch implementation.

## Source: libfive

- **Repository:** `/Users/taebersold/Code/libfive`
- **Author:** Matthew Keeter
- **License:** MPL 2.0 (core library, stdlib, Python bindings) — commercial-friendly
- **Language:** C++ with Python/Guile bindings

### Core Architecture
- ~5,600 LOC for core f-rep evaluation
- 33 opcodes (arithmetic, transcendentals, min/max)
- 92 stdlib functions (23 shapes, 14 CSG ops, 40+ transforms)
- Forward-mode autodiff (first derivatives only)
- Interval arithmetic for spatial pruning during meshing
- Current parallelization: SIMD via Eigen (no GPU)

### Key Insight: Tape Specialization
libfive uses dynamic "tape specialization" — at runtime, it prunes dead branches based on min/max interval decisions. This is an *optimization*, not a requirement. A naive implementation that evaluates all branches still works, and parallel GPU evaluation can outperform clever single-threaded pruning anyway.

---

## Critical Realization: Skip Tree/Tape Entirely

**We don't need to port libfive's Tree/Tape architecture. PyTorch builds this behind the scenes.**

libfive's architecture exists to solve problems PyTorch already solves:

| libfive | PyTorch |
|---------|---------|
| Tree (DAG of ops) | Python function calls → computation graph |
| Tape (linearized ops) | Autograd builds this automatically |
| Forward-mode autodiff | Reverse-mode autodiff (more powerful) |
| SIMD batching | Native tensor ops, GPU |

**The entire "kernel" is just ~50 lines:**

```python
# This IS the kernel. No tree. No tape.
def sphere(r, center):
    def sdf(p):  # p: [N, 3]
        return torch.norm(p - center, dim=-1) - r

    return sdf


def union(a, b):
    return lambda p: torch.minimum(a(p), b(p))
```

When you call `my_shape(points)`, PyTorch dynamically builds the computation graph. When you call `.backward()`, it traces back through it. **The function IS the tree. The execution IS the tape.**

### Autodiff: We Get More Than libfive

libfive: forward-mode, gradients w.r.t. spatial coords (x, y, z) only.

PyTorch: reverse-mode, gradients w.r.t. **anything**:
```python
radius = torch.tensor(5.0, requires_grad=True)
loss = sdf(points).sum()
loss.backward()
print(radius.grad)  # ∂loss/∂radius — libfive can't do this!
```

### Caveat: min/max Gradients

`torch.minimum(a, b)` has zero gradient for the non-selected branch. At exact ties, gradient is arbitrary. For smooth gradients everywhere, use soft-min:

```python
def soft_min(a, b, k=32):
    return -torch.logsumexp(torch.stack([-k * a, -k * b]), dim=0) / k
```

### Important Open Question

- How to handle CAD tree structure, keep track of solids, parts, assembly. Tree?
- What of this is handled in Python binding, what is handled inside the Kernel?

---

## Target Use Cases

1. **Geometric queries (differentiable)**
   - Collision detection: "do these bodies touch?"
   - Contact surface area
   - Intersection volume
   - Proximity queries: "are these next to each other?"
   - Topology extraction: geometry arrangement → graph

2. **Mesh export**
   - Pass meshes to physics simulators

---

## Architecture Decision: Hybrid Approach

```
┌─────────────────────────────────────────┐
│  Custom PyTorch code (~1-2 weeks)       │
│  - SDF primitives (sphere, box, etc.)   │
│  - CSG ops (union, intersection, diff)  │
│  - Transforms (translate, rotate, scale)│
│  - Geometric queries (Monte Carlo)      │
└─────────────────┬───────────────────────┘
                  │ SDF function
                  ▼
┌─────────────────────────────────────────┐
│  Existing library (0 weeks)             │
│  - Kaolin (NVIDIA)                      │
│  - PyTorch3D (Meta)                     │
│  - FlexiCubes (NVIDIA, 2023)            │
│  - DMTet                                │
└─────────────────┬───────────────────────┘
                  │ mesh
                  ▼
┌─────────────────────────────────────────┐
│  Simulator / Export                     │
└─────────────────────────────────────────┘
```

---

## What to Build vs. Reuse

### Build (PyTorch)
- [ ] SDF primitives (port from libfive stdlib)
- [ ] CSG operations (min/max, smooth blends)
- [ ] Transforms (coordinate math)
- [ ] Monte Carlo geometric queries:
  - Intersection volume: sample points, count inside both
  - Contact detection: sample surface, check distance
  - Contact area: integrate over intersection

### Reuse (existing libraries)
- **Mesh extraction:** Kaolin, FlexiCubes, PyTorch3D marching cubes
- **Differentiable rendering:** nvdiffrec (if needed)

---

## Interval Arithmetic — Do We Need It?

**For point sampling / training:** No. Just evaluate SDF at points.

**For efficient meshing:** Helpful but not required. Options:
1. Use existing meshing libraries (they handle this)
2. Batch interval evaluation in PyTorch, prune in Python
3. Skip pruning entirely — GPU parallelism compensates

**For geometric queries:** Monte Carlo approximations work well and are naturally differentiable.

---

## Existing PyTorch SDF/Mesh Libraries

| Library | Method | Differentiable | Notes |
|---------|--------|----------------|-------|
| Kaolin (NVIDIA) | Marching cubes, DMTet | Yes | Production-ready |
| PyTorch3D (Meta) | Marching cubes | Yes | Good mesh ops |
| FlexiCubes (NVIDIA 2023) | Adaptive dual MC | Yes | State-of-art quality |
| DMTet | Marching tetrahedra | Yes | Good for optimization |
| nvdiffrec | Various | Yes | Full rendering pipeline |

---

## Rendering / Meshing Strategy

**Key discovery: FlexiCubes is now part of Kaolin (v0.15.0+).**

This means we get libfive-quality meshing (adaptive, dual-contouring-style, sharp features) in a fully differentiable PyTorch-native library.

### Recommended Stack

```
PyTorch SDF kernel (our code, ~50 lines)
         │
         ▼ evaluate on grid
   SDF values [N, N, N]
         │
         ▼ Kaolin FlexiCubes (differentiable!)
   Mesh (verts, faces)
         │
         ▼ pyvista / trimesh / matplotlib
   Visualization / Export
```

### Why Not libfive's Renderer?

libfive's mesher is tightly coupled to its Tree/Tape/Evaluator. Can't plug in a PyTorch function. Would need to:
1. Evaluate PyTorch SDF on grid
2. Convert to libfive Tree (awkward, loses differentiability)
3. Run libfive mesher

**Not worth it.** Kaolin + FlexiCubes gives comparable quality and is native PyTorch.

### Mesh Quality Comparison

| Aspect | libfive | Kaolin + FlexiCubes |
|--------|---------|---------------------|
| Sharp features | Excellent | Good (FlexiCubes) |
| Adaptive resolution | Yes (octree) | Partial |
| Differentiable | No | Yes |
| GPU | No | Yes |
| Integration | Awkward | Native PyTorch |

### For Quick Prototyping

scikit-image marching cubes is fine for visualization:
```python
from skimage.measure import marching_cubes

verts, faces, _, _ = marching_cubes(sdf_grid.numpy(), level=0)
```

---

## Estimated Timeline (with Claude Code)

| Phase | Effort |
|-------|--------|
| Port primitives + CSG to PyTorch | 1 week |
| Transforms + smooth blends | 0.5 week |
| Geometric query functions | 1 week |
| Integration with Kaolin/FlexiCubes | 0.5 week |
| Testing against libfive reference | 1 week |
| **Total** | **~4 weeks** |

---

## Related Work

- **mpr** (github.com/mkeeter/mpr) — Matthew Keeter's GPU implementation of f-rep rendering
- **libfive Python bindings** — can use directly for non-differentiable ops

---

## Testing Ideas (Rough Notes)

*Just brainstorming — to be refined later.*

Possible approach: use libfive Python bindings as a reference oracle to validate our implementation.

- Test batch=1 against libfive first, then check batch>1 consistency
- Parametrize over shape parameters (radii, centers, etc.)
- Test gradients via `libfive_tree_eval_d` FFI
- Point categories to consider: random, axis-aligned, near-zero, large values, grid

Might structure tests like:
```
tests/
├── conftest.py          # shared fixtures
├── test_primitives/
└── test_csg/
```

---

## Open Questions

1. ~~Which meshing library to standardize on?~~ → **Kaolin (includes FlexiCubes since v0.15.0)**
2. ~~Do we need interval arithmetic at all?~~ → **No. GPU brute force + Kaolin handles meshing.**
3. How to handle the geometry → graph conversion efficiently?
4. Integration path to specific simulators?
5. Do we need soft-min everywhere, or only where smooth gradients matter?
