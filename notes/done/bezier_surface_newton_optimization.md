# Bezier Surface: Newton + bmm optimization

**Date**: 2026-03-04
**Status**: Implemented

## What changed

Replaced the closest-point search in `surface.py` (`_closest_uv`):

- **Before**: coarse 16×16 grid + 8×8 softmin fine grid
- **After**: coarse 8×8 grid + 2 Gauss-Newton iterations with backtracking line search

Also replaced `_eval_surface` and `_eval_surface_derivs` internals:

- **Before**: 5D broadcast `[B, N, 4, 4, 3]` intermediate
- **After**: two-step `bmm` contraction (u-basis via `bmm`, v-basis via broadcast-sum)

## Why

MPS profiling (with sync barriers) showed the fine pass dominated at 409ms/525ms total. The 5D broadcast in `_eval_surface` allocated ~12 GB at fine-pass sizes. At B=512 the old approach took 57 seconds due to memory thrashing.

## Results (B=256, N=4096, MPS)

| Metric | Before | After |
|---|---|---|
| Time | 525 ms | 58 ms (9×) |
| SDF mean error vs reference | 0.00143 | 0.00007 (20×) |
| SDF max error vs reference | 0.089 | 0.005 (19×) |
| Peak memory | ~15 GB | ~0.8 GB (18×) |

Newton is more precise because softmin with τ=0.01 computes a biased weighted average, not the true closest point.

## Newton divergence fix

Vanilla Gauss-Newton diverges because 65% of query points have closest parametric coordinates at patch boundary — `clamp(0,1)` truncates the step, causing oscillation. Backtracking line search (alphas 1.0, 0.5, 0.25, 0.125) fixes this: converges in 2-3 iterations, mean step size ~0.85-0.89 of full Newton step.

## Profiling details

Full profiling scripts and results on branch `profiling/bezier-surface-newton`.

---

## Bezier Halfplane (`_closest_t`): Newton does NOT help in 1D

**Date**: 2026-03-04
**Status**: Tested and rejected — softmin kept

### What was tried

Same pattern as the 2D surface: replace the softmin fine pass in `_closest_t` (primitives.py) with scalar Newton-Raphson (g'(t)/g''(t)) + backtracking line search. Added `_eval_bezier_second_deriv_at` helper. Reduced n_coarse from 16→12.

### Why it doesn't help

The 1D fine grid is only **8 samples** (vs 64 in 2D), so softmin is already cheap. Newton does 3 iterations × 6 eval calls = 18 effective evaluations — much more work for marginal precision gain.

### Results

**CPU (B=16, N=4096):**

| | Newton | Softmin | Ratio |
|---|---|---|---|
| Forward | 16.8 ms | 4.3 ms | **4× slower** |

**MPS (B=256, N=4096):**

| | Newton | Softmin | Ratio |
|---|---|---|---|
| Forward | 31.0 ms | 29.0 ms | 1.07× slower |
| Forward + backward | 42.5 ms | 35.0 ms | 1.21× slower |

**MPS (B=64, N=8192):**

| | Newton | Softmin | Ratio |
|---|---|---|---|
| Forward | 15.6 ms | 14.8 ms | 1.06× slower |
| Forward + backward | 22.0 ms | 18.0 ms | 1.23× slower |

### Far-field discontinuities

Newton also introduces visible stepped contour lines in far-field SDF slices. Root cause: the coarse hard argmin snaps neighboring query points to different basins, and Newton converges faithfully to different local minima. Softmin naturally smooths over basin boundaries via its weighted average, masking the medial-axis discontinuity.

### Conclusion

For 1D closest-t on cubic Bezier curves, the softmin fine pass (n_coarse=16, n_fine=8, τ=0.01) is the better trade-off: faster, lower memory, smoother far-field. Newton wins in 2D (surface) because the fine grid scales as K² (64 samples), but in 1D it's only K (8 samples) — not worth replacing.
