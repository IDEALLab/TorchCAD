# Single-Contract Batched SDF: `[B,N,3] → [B,N]`

## Context

TorchCAD's current SDF contract is `shape([N,3]) → [B,N]`. When transforms have batched params, they expand points to `[B,N,3]`, flatten to `[B*N,3]`, child returns `[B, B*N]`, and we extract the diagonal. This is O(B²·N) memory — B=16 OOMs on a 4090.

**Fix:** Single contract `[B,N,3] → [B,N]` everywhere. No dual dispatch. Callers with shared points provide `[1,N,3]` (auto-unsqueezed by convenience wrapper in `__call__`).

## Key Design Decision: Convenience Wrapper

`__call__` auto-unsqueezes `[N,3]` → `[1,N,3]` then calls `sdf_fn`. Output stays `[B,N]` (no squeeze). This means:
- All existing callers (tests, mesh.py, render.py) keep working without changes
- Output contract is unchanged: always `[B,N]`
- The wrapper handles the input normalization only

## Changes by File

### 1. `torchcad/core.py` — Shape.__call__

Add input normalization:
```python
def __call__(self, points):
    if points.dim() == 2:
        points = points.unsqueeze(0)  # [N,3] → [1,N,3]
    return self.sdf_fn(points)
```

### 2. `torchcad/stdlib/primitives.py` — 5 sdf_fn closures

**Pattern:** Remove `p.unsqueeze(0)` / `p_2d.unsqueeze(0)`. Input `p` is already `[B,N,3]`.

- **circle** (line 215): Remove `p_exp = p_2d.unsqueeze(0)`, use `p_2d` directly (from `_get_2d_coords` which already handles `[B,N,3]`)
- **rectangle** (line 281): Same — remove `p_exp = p_2d.unsqueeze(0)`, use `p_2d`
- **sphere** (line 418): Remove `p_exp = p.unsqueeze(0)`, use `p` directly
- **box** (line 478): Same — remove `p_exp = p.unsqueeze(0)`, use `p`
- **bezier_halfplane** (line 912): No changes needed — `workplane.project()` already handles `[B,N,3]`

Update docstrings: `[N, 3] -> [B, N]` → `[B, N, 3] -> [B, N]`

### 3. `torchcad/stdlib/operations.py` — Transforms (remove flatten+diagonal)

**translate** (line 752-774):
- Remove `p_exp = p.unsqueeze(0)` (line 757)
- `translated = p - off.unsqueeze(1)` (broadcasts `[B_in,N,3] - [B,1,3]` → `[B,N,3]`)
- Replace flatten+diagonal block with: `return shape(translated)`

**rotate** (line 858-889):
- Remove `p_exp = p.unsqueeze(0)` (line 864)
- Extract coords: `x = p[..., 0]`, `y = p[..., 1]`, `z = p[..., 2]`
- Replace flatten+diagonal block with: `return shape(p_rotated)`

**scale** (line 1062-1082):
- Remove `p_exp = p.unsqueeze(0)` (line 1068)
- `scaled = p / f.unsqueeze(1)` (broadcasts `[B_in,N,3] / [B,1,3]` → `[B,N,3]`)
- Replace flatten+diagonal block with: `return shape(scaled) * min_f.unsqueeze(1)`
- Note: `min_f` is `[B]`, `unsqueeze(1)` → `[B,1]`, broadcasts with `[B,N]`

**mirror** (line 940-956):
- Remove B==1 special case and B>1 flatten+diagonal
- Unified path:
  ```python
  p_reflected = p.expand(batch_size, -1, -1).clone()
  p_reflected[..., axis_idx] = 2 * off - p_reflected[..., axis_idx]
  return shape(p_reflected)
  ```
  - `off` is `[B,1]`, `p_reflected[..., axis_idx]` is `[B,N]`, broadcast works

### 4. `torchcad/stdlib/operations.py` — Booleans

**No changes needed.** union/intersection/difference/inverse/smooth_* all just call `shape(p)` pass-through. Input `p` is now `[B,N,3]` and children handle it.

### 5. `torchcad/stdlib/operations.py` — Extrude (line 682-705)

- Change `p_axis = p[:, axis_idx]` → `p_axis = p[..., axis_idx]` (gives `[B,N]` instead of `[N]`)
- Remove `p_axis_exp = p_axis.unsqueeze(0)` — `p_axis` is already `[B,N]`
- `mn`/`mx` are `[B,1]`, broadcast with `[B,N]` directly
- `shape(p)` passes `[B,N,3]` through to child — works

### 6. `torchcad/stdlib/operations.py` — Revolve (line 1253-1310)

- Change `p[:, idx]` → `p[..., idx]` for all coordinate extractions
- `r`, `p_h`, synthetic points become `[B,N]` / `[B,N,3]`
- `shape(p_pos)` / `shape(p_neg)` pass `[B,N,3]` to child

Key changes:
- `p_r1 = p[..., radial_idx1]`  (was `p[:, radial_idx1]`)
- `p_r2 = p[..., radial_idx2]`
- `p_h = p[..., height_idx]`
- Synthetic points: `torch.stack(coords, dim=-1)` gives `[B,N,3]`
- Partial revolution angular constraints: `d_start`, `d_end` become `[B,N]`, need to verify broadcasting with return value

### 7. `torchcad/stdlib/operations.py` — Loft (line 1648-1733)

- `N = p.shape[-2]` (was `p.shape[0]`)
- `p_axis = p[..., axis_idx]` (was `p[:, axis_idx]`)
- `p_2d = p[..., [ax1, ax2]]` (was `p[:, [ax1, ax2]]`)
- Remove `p_axis_b = p_axis.unsqueeze(0)` / `p_2d_b = p_2d.unsqueeze(0)` — already `[B,N]` / `[B,N,2]` via broadcast
- Remove `synth_flat = synth.reshape(B * N, 3)` — pass `synth` directly
- `sdf_a = shape_start(synth)` / `sdf_b = shape_end(synth)` — returns `[B,N]` directly
- Remove diagonal extraction block (lines 1709-1716)
- `p_axis` broadcasts: `[B_in,N]` with `[B,1]` params → `[B,N]`

### 8. `torchcad/expression.py` — Formula SDF (line 494-518)

- Change coordinate extraction from:
  ```python
  x = p[:, 0].unsqueeze(0)  # [1, N]
  y = p[:, 1].unsqueeze(0)  # [1, N]
  z = p[:, 2].unsqueeze(0)  # [1, N]
  ```
  to:
  ```python
  x = p[..., 0]  # [B, N]
  y = p[..., 1]  # [B, N]
  z = p[..., 2]  # [B, N]
  ```
- Broadcasting with `[B, 1]` params still produces `[B, N]`

### 9. `torchcad/stdlib/neural_primitives.py`

**neural3d** (line 422-454):
- Remove `p_batched = p.unsqueeze(0).expand(B, -1, -1)` — `p` is already `[B,N,3]`
- `N = p.shape[-2]` (was `p.shape[0]`)
- Pass `p` directly to `inference_module.forward()`
- Chunking: `p[:, start:end, :]` instead of `p_batched[:, start:end, :]`

**neural2d** (line 544-578):
- Same pattern — need to check how `_get_2d_coords` is called (it already handles `[B,N,3]`)
- Remove expand step

### 10. `torchcad/stdlib/surface.py` — Bezier Surface (line 429)

- Remove the `if p.dim() == 2` check and `p.unsqueeze(0).expand()` (lines 435-439)
- `p` is already `[B,N,3]` from the convenience wrapper
- Rest of code works with `[B,N,3]` already

### 11. Callers — No changes needed!

- **`mesh.py`** (lines 173, 234): Creates `[N,3]` grid → convenience wrapper handles it
- **`render.py`** (line 688): Creates `[N,3]` slice → convenience wrapper handles it
- **`program.py`** (lines 1582, 1585): Calls `shape(points)` → wrapper handles it
- **All tests**: Pass `[N,3]` → wrapper handles it

## Implementation Order

1. **core.py** — convenience wrapper (2 lines)
2. **primitives.py** — all 5 primitives (remove unsqueeze)
3. **operations.py transforms** — translate, rotate, scale, mirror (remove flatten+diagonal)
4. **operations.py composite** — extrude, revolve, loft (update indexing)
5. **expression.py** — formula coordinate extraction
6. **neural_primitives.py** — remove expand
7. **surface.py** — remove dim check
8. **Run full test suite** (`python -m pytest tests/`)

Steps 1-2 can be validated independently (all tests should pass after each step because the convenience wrapper feeds `[1,N,3]` which the updated primitives handle). Steps 3-7 build on each other but can also be validated incrementally since booleans/callers don't need changes.

## Verification

### Existing tests (628+ tests)
```bash
cd /Users/taebersold/Code/TorchCAD && python -m pytest tests/ -x
```
All should pass unchanged — the convenience wrapper auto-unsqueezes `[N,3]` → `[1,N,3]`, and `[1,N,3]` broadcasts correctly with `[B,1,K]` params to produce `[B,N]` output.

### New tests (`tests/core/test_batched_contract.py`)

1. **Primitives with `[B,N,3]`**: sphere, box, circle, rectangle — verify `shape(points_BN3)` matches per-batch `shape(points_1N3)[b]`
2. **Transforms with B>1**: translate, rotate, scale, mirror — batched result matches sequential reference
3. **Nested transforms**: `translate(rotate(sphere))` with B=4
4. **Boolean inside transform**: `rotate(union(sphere, box))` with B=4
5. **Loft with B=4**: batched matches reference
6. **Extrude/revolve with B>1**: verify correct batch propagation
7. **Neural shapes (if available)**: `[B,N,3]` input vs `[1,N,3]` expanded
8. **Memory regression**: B=8 or B=16 doesn't OOM (mark as slow/optional)
9. **Edge cases**: B_input=1 with B_params>1 (broadcasting), B_input=B_params (matched)
