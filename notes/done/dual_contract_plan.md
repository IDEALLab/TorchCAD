# Single-Contract Batched SDF: Eliminate B^2 Memory in TorchCAD

## Problem

TorchCAD's current SDF contract is `shape([N,3]) -> [B,N]` — same N points evaluated under B param sets. When transforms have batched params, they create per-batch points `[B,N,3]`, flatten to `[B*N,3]`, the child returns `[B, B*N]`, and we extract the diagonal. This is O(B^2*N) memory — B=16 OOMs on a 4090.

## Solution

**Single contract: `[B,N,3] → [B,N]`, always.** No dual dispatch, no `sdf_fn_batched`, no fallback loops.

### Why the dual contract is unnecessary

The shared-point path (`[N,3] → [B,N]`) only saves input memory by avoiding B copies of the same points. But:
- Every primitive already broadcasts `[B,N,3] - [B,1,3]` — compute is identical either way
- Transforms need per-batch points by definition
- In exchange for marginal memory savings, you maintain two methods per node, dispatch logic, and a fallback loop

Callers with shared points just do `points.unsqueeze(0).expand(B, -1, -1)` — one line at the call site versus dual methods on every node.

### Convenience wrapper

For interactive use where B=1 is common, `__call__` auto-unsqueezes `[N,3]` to `[1,N,3]` and squeezes the output back. This is shape normalization at the boundary, not a dual contract:

```python
def __call__(self, points):
    if points.dim() == 2:  # [N, 3] convenience
        return self.sdf_fn(points.unsqueeze(0)).squeeze(0)  # [N]
    return self.sdf_fn(points)  # [B, N, 3] -> [B, N]
```

## Phase 1: Core Shape class (`torchcad/core.py`)

- Change `__call__` to expect `[B,N,3]` input, return `[B,N]`
- Add the 3-line convenience wrapper for `[N,3]` → auto-unsqueeze to `[1,N,3]`, squeeze output back to `[N]`
- No `sdf_fn_batched`, no dispatch logic, no fallback loop

## Phase 2: Primitives (`torchcad/stdlib/primitives.py`)

For each primitive (sphere, box, circle, rectangle, rectangle_sharp, box_sharp, bezier_halfplane, formula2d/3d):
- Change `sdf_fn` to accept `[B,N,3]` directly
- Remove internal `p.unsqueeze(0)` — input already carries B
- Broadcasting `[B,N,3] - [B,1,3]` works identically to before

## Phase 3: Transform ops (`torchcad/stdlib/operations.py`)

Remove the flatten+diagonal pattern from all 4 transforms. Input is already `[B,N,3]`, just transform and pass through:

- **translate** (~line 752): `p - offset.unsqueeze(1)` → `[B,N,3]` → `shape(result)`
- **rotate** (~line 858): rotation math produces `[B,N,3]` directly → `shape(p_rotated)`
- **scale** (~line 1062): `p / factor.unsqueeze(1)` → `[B,N,3]` → `shape(result) * min_f`
- **mirror** (~line 940): reflect produces `[B,N,3]` → `shape(p_reflected)`

No per-transform `sdf_fn_batched` needed — each transform's `sdf_fn` takes `[B,N,3]`, transforms, calls child with `[B,N,3]`.

## Phase 4: Boolean ops (`torchcad/stdlib/operations.py`)

union, intersection, difference, smooth_* — `sdf_fn` calls each child with the same `[B,N,3]`:
```python
def sdf_fn(p):  # [B, N, 3]
    return reduce(torch.minimum, [s(p) for s in shapes])
```

## Phase 5: Loft (`torchcad/stdlib/operations.py` ~line 1332)

Loft builds synthetic 3D points `[B,N,3]` from interpolated transforms. Remove flatten-to-`[B*N,3]` + diagonal extraction — call `shape_start(synth_3d)` and `shape_end(synth_3d)` directly with `[B,N,3]`.

## Phase 6: Extrude & Revolve (`torchcad/stdlib/operations.py`)

- **Extrude:** Accept `[B,N,3]` — extract axis component as `p[:,:,axis_idx]` instead of `p[:,axis_idx]`, eval 2D child with `[B,N,2]`.
- **Revolve:** Accept `[B,N,3]` — compute radial distance per-batch, eval 2D child with `[B,N,2]`.

## Phase 7: Neural primitives (`torchcad/stdlib/neural_primitives.py`)

Already take `[B,N,K]` internally. Remove the `unsqueeze(0).expand()` step — input already carries B.

## Phase 8: Callers / entry points

Anywhere the codebase currently calls `shape(points)` with `[N,3]` shared points, add `points.unsqueeze(0).expand(B, -1, -1)` before the call. Key locations:
- `interactive.py` (grid eval)
- `program.py` (top-level dispatch)
- Meshing / marching cubes entry points

The convenience wrapper in `__call__` handles B=1 cases automatically.

## Phase 9: Tests

New file `tests/core/test_batched_contract.py`:
1. Each primitive: `shape([B,N,3])` matches per-batch reference
2. Each transform with B>1: batched result matches sequential reference
3. Nested transforms: `translate(rotate(sphere))` with B=4
4. Boolean inside transform: `rotate(union(sphere, box))` with B=4
5. Loft with B=4: batched matches reference
6. Memory: B=16 doesn't OOM (manual/benchmark test)

## Phase 10: Integration test in GLUE2

Run `test_forward.py` with B=16 on 4090 to verify the OOM is fixed.

## Files to modify

| File | Change |
|------|--------|
| `torchcad/core.py` | `__call__` expects `[B,N,3]`, convenience wrapper for `[N,3]` |
| `torchcad/stdlib/primitives.py` | All `sdf_fn` accept `[B,N,3]` directly |
| `torchcad/stdlib/operations.py` | Transforms: remove flatten+diagonal. Booleans, loft, extrude, revolve: accept `[B,N,3]` |
| `torchcad/stdlib/neural_primitives.py` | Remove `unsqueeze(0).expand()` |
| `torchcad/program.py` | Top-level callers expand shared points |
| `tests/core/test_batched_contract.py` | New test file |

## Implementation order

Phase 1 → 2 → 3 unlocks B>4. Then 4 → 5 → 6 → 7 → 8 → 9 → 10.

Phase 1+2+3 alone eliminate B^2. The rest is cleanup for consistency.

## Design decisions

- **Single contract `[B,N,3] → [B,N]`**: One path through every node. No dual methods, no dispatch, no fallback loops.
- **Convenience wrapper, not dual contract**: `__call__` auto-unsqueezes `[N,3]` to `[1,N,3]` for interactive use. 3 lines of shape normalization at the boundary.
- **Caller expands shared points**: `points.unsqueeze(0).expand(B, -1, -1)` is one line at the call site, replacing dual methods on every node.
