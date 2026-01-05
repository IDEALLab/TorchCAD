# Bezier Surface SDF Degeneracy

## Problem

When a bicubic Bezier surface tapers to a point or thin line, the tangent-plane SDF breaks down.

**Root cause**: `dS/du` and `dS/dv` → 0 at degenerate regions → `cross(dSdu, dSdv)` → 0 → normalized normal is random noise → SDF sign flips randomly.

## What's been fixed (retracted normal)

When `|cross|² < 1e-8`, the sdf_fn in `surface.py` retracts (u*, v*) 5% toward (0.5, 0.5), re-evaluates derivatives there to get a stable normal. Double-degeneracy fallback uses `diff` direction. Zero cost for non-degenerate surfaces (`if is_degen.any()` guard).

This fixes the **sign-flip** problem (was 22% sign flip rate, now 0%).

## What's NOT fixed (near-degeneracy noise)

The retracted normal stabilizes the sign, but the **tangent-plane projection** `dot(diff, normal)` still has residual noise for two reasons:

1. **The retracted normal's minor component wobbles**: The retracted normal at the tip is ~(-0.82, -0.57, ±0.05). The z-component varies depending on the (arbitrary) u* found by the search. For diff vectors with significant z, this causes ~0.03 SDF variation between adjacent grid points.

2. **Tangent-plane distance ≠ true distance at degenerate points**: The retracted tangent plane is tilted ~55° from the query-to-surface vector. `dot(diff, normal)` gives a projection distance (0.01-0.12) that's much smaller than `|diff|` (0.15-0.39). This compression amplifies the effect of small normal perturbations.

**Visually**: the mesh is smooth where the surface is well-defined, but squiggly near collapsed regions.

## Known fix (not yet implemented)

For degenerate points, use **unsigned distance with retracted-normal sign** instead of tangent-plane projection:

```python
# When is_degen:
sign = torch.sign((diff * ret_normal).sum(dim=-1))
result = sign * diff.norm(dim=-1)
```

This gives correct magnitude (distance to closest surface point) and stable sign.

**Trade-off**: introduces a discontinuity at the threshold boundary between tangent-plane mode and unsigned mode. Could be smoothed with a blend.

## Which surfaces are affected

Surfaces where the cross-section collapses:
- **Nose tip**: all 3 patches (upper, BB, lower) converge to a single point at v=1
- **BB patch** (worst case): u-variation exists only at v=0 column. v=1,2,3 columns all have identical u-control points (sharp edge). |dS/du| drops as (1-v)³. Only 6% triggers the 1e-8 threshold, but 19% has |cross| < 0.01.
- **Any surface tapering to a point or line**

## Best practice for now

Construct Bezier surfaces so that the degenerate region is as small as possible:
- Keep the control net "spread" in both u and v as long as possible
- Avoid collapsing more than the tip column (v=3) — if v=1,2 also collapse, the near-degeneracy extends much further
- For thin features like BB edges: accept some mesh roughness near the collapsed end, or clip the bounding box to exclude the degenerate region

## Diagnostic tests

- `tests/core/test_surface_degeneracy.py` — tip point degeneracy diagnostics + regression tests
- `tests/core/test_bb_patch_diagnostic.py` — BB patch near-degeneracy analysis (cross magnitude map, dSdu decay, SDF grid, closest-uv consistency, detailed trace, normal sweep)
