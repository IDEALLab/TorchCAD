# project_mesh — Lightweight Mesh Update via SDF Projection

## Overview

`project_mesh` updates existing mesh vertices to lie on a new isosurface without full remeshing. Each vertex is projected along its normal: `v_new = v - sdf(v) * n_vertex`.

## When to use

- **Training loops** where SDF changes slightly between iterations (e.g., neural SDF optimization)
- **Parameter sweeps** where shape changes are small and incremental
- **Interactive editing** where responsiveness matters more than topological accuracy

Use full `sdf_to_mesh()` when:
- Topology changes (holes appear/disappear)
- Shape changes are large (>10% of feature size)
- Periodic refresh is needed (every N iterations)

## Algorithm

1. Compute per-vertex normals via `scatter_add` of face cross products
2. Pad vertices to `[B, V_max, 3]` for batched SDF call
3. One batched SDF eval: `sdf_fn([B, V_max, 3]) -> [B, V_max]`
4. Unpad, project: `v_new = v - sdf(v) * normal`
5. Optional: clamp displacement magnitude via `max_displacement`

## API

```python
from torchcad.mesh import project_mesh

new_mesh = project_mesh(
    mesh,  # existing MeshResult
    sdf_fn,  # Shape or callable [B, N, 3] -> [B, N]
    max_displacement=None,  # optional float clamp
)
```

Returns a new `MeshResult` with updated vertices, same faces and metadata.

## Design decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| Differentiable | Yes | Gradients flow through `sdf(v)` to network weights |
| Normals | Recompute each call | Trivial cost vs SDF eval; avoids stale normals |
| Padding | Internal pad/unpad | Single batched SDF call; negligible overhead |
| MeshResult format | Keep List[Tensor] | Consistent with existing API; defer padded redesign |
| max_displacement | Per-vertex clamp | Prevents explosion on large SDF deltas |

## Limitations

- **No topology changes**: Cannot add/remove holes, handles, or disconnected components
- **Assumes good normals**: Degenerate triangles produce bad normals → bad projection
- **Accuracy degrades over many steps**: Vertex distribution drifts from optimal; periodic full remesh recommended
- **Not exact SDF projection**: Single Newton step; for exact, would need iterative projection

## Files

| File | Purpose |
|------|---------|
| `torchcad/mesh.py` | `project_mesh()`, `_compute_vertex_normals()` |
| `tests/core/test_project_mesh.py` | 7 tests |
| `tests/viz_project_mesh.py` | Side-by-side PyVista comparison |
| `tests/bench_project_mesh.py` | Wall-clock timing benchmarks |
