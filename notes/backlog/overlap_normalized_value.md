# TODO: add `value_normalized` to `OverlapIntegralResult`

**Origin:** prototype in `TC-Experiments/examples/bwb-cst/battery_extract_logdim.py`
(commit 1c5a0a6, 2026-06-24). Marked experimental there; merge here when validated.

## What to do

Add `value_normalized: Tensor | None` field to `OverlapIntegralResult`
(`torchcad/measure/overlap.py`). Compute it inside the integral functions from
the bounds already in scope — no extra SDF evals required.

**Formula (from bounds):**

| function | reduce | dim | normalizer | formula |
|---|---|---|---|---|
| `sdf_overlap_integral` | `"mean"` | L | `L_ref = cbrt(V_bounds)` | `value / L_ref` |
| `sdf_overlap_integral_swept` | `"sum"` | L⁵ | `V_bounds^(5/3)` | `1e6 * value / V_bounds^(5/3)` |
| other reduce modes | — | varies | — | `None` (not defined) |

`V_bounds = (bounds_max - bounds_min).prod()` is already computed or trivially
available inside both functions.

## Why frozen bounds, not live obstacle/part sizes

Any design-dependent denominator reintroduces the reward-hack class (diary
TC-Experiments 2026-06-22: overlap-fraction gradient vanishes; overlap-volume
shrink-collapses outside cavity). Bounds are passed in as fixed tensors and are
never design variables.

## Validation status

Tested on two problems (BWB battery unit-scale, screw-pocket mm-scale):
- `ext_norm` (swept keepout): BWB oversize 0.75, screw 0.16 — both O(0.1–1). ✅
- `fit_norm` (static contain): BWB violating 0.003, feasible 0. Small but monotone.
- Residual cross-problem difference (~5×) is real physics (thin shell vs solid block),
  not an artefact.

## Caveats (carry forward)

- `1e6` cosmetic factor on swept is hardcoded; may want it as a kwarg.
- `fit_norm` has narrow dynamic range at small `band` on unit-scale geometry;
  consider a `×1e3` cosmetic factor or document the expected range.
- Formula assumes `velocity_weight=True` (default) for swept; different weight
  mode changes the L⁵ dimension claim.
- `value_normalized` should be `None` for `reduce="max"` (certificate mode,
  different semantics).
