# Plan: Unified Keep-Out / Overlap Metric (CHOMP-style depth integral)

**Branch:** `feat/unified-overlap-chomp` (off `feat/sdf-containment`)
**Status:** proposed, for review (Codex round 2 folded in)
**Owner:** tim
**Scope:** Phase 1 = keep-out/overlap (symmetric) **+ a minimal asymmetric `contain`
relation** (`relation="contain"`, A inside B). NOTE — supersedes the earlier "defer contain"
decision (§7.6): validation (below) PROVED the symmetric keep-out CANNOT reproduce the proven
battery metric. `clearance_chomp` is an asymmetric one-body region-integral of the obstacle SDF;
the negation reframe (§3.6) fails because the symmetric `min(-sdf_battery, sdf_cavity)` picks the
battery's OWN face at ~82% of protruding samples (collapses depth 5×). The minimal `contain` mode
(D = sdf_B over AABB(A), no `min`, no posed/rotated sampler) recovers `clearance_chomp` to machine
epsilon (1e-17). User decision 2026-06-23.
**Validation target:** `relation="contain"` depth+mean reproduces the proven BWB battery
`clearance_chomp` exactly (verified at 4 poses, |Δ| ≤ 1e-16; `tmp/validate_keepout_reframe.py`).
The old §3.6 negation reframe is retained below only as the falsified hypothesis that motivated this.

---

## 1. Context & Motivation

TorchCAD's collision/overlap code is currently **three fragmented species**, and the example
(`TC-Experiments/examples/bwb-cst/battery_fit_pose_logdim.py`) re-implements a fourth locally:

| species | where | what | issue |
|---|---|---|---|
| integral (indicator) | `measure/overlap.py` `sdf_overlap_volume` | ∫ σ(−sdf₁/ε)σ(−sdf₂/ε) dV → volume | sigmoid **saturates** for deep penetration → size-gradient dies; depth-blind |
| witness localizer | `measure/intersection.py` `sdf_intersection_min`, `sdf_containment`, `_along_path`, `_along_sequence` | multi-start LM finds single deepest point; `mode∈{hard,soft,hybrid}` STE | **jagged** (witness-jump / Danskin), slow (135 LM restarts), no global guarantee |
| example-local | battery script | `clearance_overlap` / `clearance_corner` / `clearance`(STE) / `clearance_chomp` | duplicated; only `chomp` proven to work |

**Proven (TC-Experiments diary, 2026-06-22):** the CHOMP-style **depth integral** — mean of a C¹
per-sample cost `c(d)` over a grid — is the robust training metric. It beats the indicator (no
saturation), the witness localizers (smooth, not jagged), and the corner hinge (no face-bulge
weakness). Aggregation is **mean(c)**, *not* `mean(c)·box_vol` (the latter re-couples size and chokes
growth — diary L67-68, L127-128).

**Goal:** collapse all of the above into **one shared sampler + two integrands (depth, volume) + three
reductions (mean / sum / max)**, living in `measure/overlap.py`, and delete `measure/intersection.py`
once its callers are ported (Phase 2). Phase 1 covers **symmetric keep-out** only.

### Scope decision (SUPERSEDED — `contain` IS in Phase 1)
Earlier drafts deferred a `relation="contain"` mode (asymmetric "A inside B"), reasoning it forced a
much harder design (body-local / transform-local sampling, surface dilution, point construction,
Shape-transform metadata). **That defer was reversed (user decision 2026-06-23):** validation PROVED
the symmetric keep-out / field-negation reframe CANNOT reproduce the proven battery `clearance_chomp`
(the symmetric `min(−sdf_battery, sdf_cavity)` picks the battery's OWN face at ~82% of protruding
samples). A **minimal** `contain` mode sidesteps the hard design: D = `sdf_B` over `AABB(A)` (caller
passes bounds; axis-aligned body; no `min`, no posed/rotated sampler), recovering `clearance_chomp` to
machine epsilon (1e-17 value; 6e-8/6.6e-7 value/grad at B=32 fp32). So Phase 1 ships **keep-out
(symmetric) + minimal contain (asymmetric)**. The harder full-contain design (rotated body, smooth
membership) remains future work (§7.6).

### Literature grounding (CHOMP IJRR 2013, Zucker et al. + citation sweep)
- Our `c(d)` matches CHOMP Eq. 21 (modulo their D<0-inside sign convention). C¹ at both seams.
- CHOMP's swept obstacle term is an **arc-length (velocity-magnitude) weighted integral** (Eq. 23):
  `∫ c(x) ‖dx/dt‖ du dt` — invariant to re-timing the path. We adopt this for swept (Phase 2).
- CHOMP uses a **static precomputed 3-D voxel SDF sampled at trajectory waypoints — no 4-D tree.**
  Our octree-over-AABB∩ is our analog acceleration structure (we eval analytic/neural SDFs on the fly).
- Citation sweep verdict: the "better" successor metrics (DCOL min-scaling; Borrelli OBCA convex
  duality) are **convex-primitive only** — they don't fit a non-convex curved cavity, which is exactly
  where chomp's arbitrary-SDF generality wins. No drop-in replacement found. Stealable *orthogonal*
  tricks: multigrid coarse-to-fine octree, parallel multi-seed (CuRobo), covariant A⁻¹ preconditioner
  (path opt), velocity-weighting (swept). DCOL kept in back pocket *iff* we ever convex-decompose.
- NB: the arxiv cite `2009.14524` for CHOMP is **wrong** (that's a 3D-detection paper); correct ref is
  Zucker et al., IJRR 32(9-10):1164-1193, 2013. It appears in BOTH the diary AND `clearance_chomp`'s
  docstring (battery script:509) — fix both (diary edit + during the §3.5 rewiring; audit M2).

---

## 2. Core Design

### 2.1 The two-distances problem → symmetric keep-out (settles the integrand)

At a sample `p` in an overlap we have **two** signed distances `sdf_A(p)`, `sdf_B(p)`. Picking one
solid as "penetrator" and integrating `c(sdf_other)` over it is **not symmetric** —
`∫_{A} c(sdf_B)` ≠ `∫_{B} c(sdf_A)` in general (tiny-deep-sphere-in-big-block counterexample).

**Resolution — combine, don't choose (symmetric, no designation):** penetration depth
`D(p) = min(d_A, d_B) = −max(sdf_A, sdf_B)` = distance from `p` to the **nearest** of the two surfaces
(a point leaves the overlap the instant it crosses *either* surface). Use the smooth
`−smoothmax(sdf_A, sdf_B)`. Symmetric in A↔B by construction → unit-tested (`F(A,B)==F(B,A)`, §4.2).

*(In addition to this symmetric keep-out, Phase 1 ships a minimal asymmetric `relation="contain"`:
D = `sdf_B` over `AABB(A)` — no `min`, no smoothmax. See the superseded-scope note above and §7.6.)*

### 2.2 Two integrands sharing one sampler (`kind`)

Per-sample integrand `g(p)`, evaluated on the sampler (§2.4). **The two `kind`s are genuinely
different integrands** (audit C1): depth is a function of the *combined* min-depth `D`; volume is a
*product of per-surface* indicators. They share only the sampler + reductions, **not** an integrand form.

| `kind` | `g(p)` | meaning |
|---|---|---|
| `"depth"` (chomp) | `c(D(p))` with band `ε`, `D = min(d_A,d_B) = −smoothmax(sdf_A,sdf_B)` | C¹ penetration-depth cost (the proven metric) |
| `"volume"` | `σ(−sdf_A(p)/ε)·σ(−sdf_B(p)/ε)` (**product** of two sigmoids) | overlap volume integrand — *exactly the existing `sdf_overlap_volume`* (overlap.py:249) |

**C1 — why volume keeps the product form, not `σ(D/ε)`:** `σ(min(a,b)) ≠ σ(a)·σ(b)` (differ up to
~0.24 on the boundary layer). Using `σ(D)` would silently change `sdf_overlap_volume`'s numbers, so
**volume retains its product-of-sigmoids integrand verbatim** → the back-compat shim stays numerically
faithful (§2.6, §4.8). `kind="depth"`'s `c(·)` is the C¹ CHOMP cost — exact formula in §2.3.

### 2.3 Exact cost & sign convention (single source of truth)

Use **penetration depth** `D` with `D > 0 = violating` (overlapping), `D < 0 = clear/separated`,
band `ε > 0`, optional `standoff s ≥ 0` (require separation ≥ s, i.e. shift `D → D + s`):

```
Let z = D + s                      # effective violation (>0 = overlapping or within s of contact)
c(z) =  z + ε/2                    z >  0          # linear, slope 1, no saturation
        (z + ε)^2 / (2ε)          -ε ≤ z ≤ 0       # quadratic ramp
        0                          z < -ε           # clear by ≥ ε: compact support, exactly 0
```
C¹ at both seams: at `z=0` value `ε/2`, slope `1` from both sides; at `z=-ε` value `0`, slope `0`
(audit-verified). **Require `band > 0`** (validate, raise otherwise; the `band→0` ReLU hinge is a
documented limiting case, §4.7, not a supported runtime value).

**C2 — standoff vs `clearance_chomp`:** the proven `clearance_chomp` uses **raw `d` with band only — NO
standoff shift** (the band plays both clearance and smoothing roles, diary L190-192). So `c(z)`
reproduces the proven metric **only at `standoff s = 0`**, where `z ≡ D`. **`standoff > 0` is NEW
behaviour** (required keep-out separation between parts) — the regression (§3.6, §4.8) MUST use
`standoff=0`. **Clear-point (Codex):** cost is exactly 0 only when separation `> s + ε` (i.e.
`z < −ε ⇔ D < −(s+ε)`), not merely `> s`. Tests/docs state `s+ε`.

`kind="volume"` does **not** use `c(z)` at all — product-of-sigmoids integrand (§2.2/C1).

### 2.4 Sampler (shared, reuses existing octree machinery)

Region `Ω` (the integration domain):
- `Ω = AABB(A) ∩ AABB(B)`. Empty → return 0 with **no SDF evals** (early-out, §4.7).
- `region="auto"` derives AABBs analytically where available (box/box_sharp/translate via existing
  helper, extended — §5); falls back to passed `bounds_min/max` when a shape has no analytic AABB
  (neural / BWB cavity). `region="bounds"` forces the passed bounds. **AABB lookup lives program-level**
  (Codex #5): the bare `sdf_overlap_integral` takes explicit `bounds_min/max` or optional
  `aabb_a/aabb_b` tensors; `region="auto"` config/name resolution is in `CADProgram.overlap_integral`.
- **Per-row AABB (Codex):** with `region="auto"`, `Ω` is **per batch row** (depends on each row's
  params). Build a per-row grid `[B,G³,3]` (broadcast row bounds through `linspace`), and **normalize
  per row** by that row's `V_Ω`. Sharing one grid across the batch (current overlap.py:189) is only
  valid when bounds are shared (`region="bounds"`). Test TG6 / §4.6.

Grid: reuse `_make_grid` + `_subdivide_cells`. `levels=1` → **fixed uniform grid** (matches the proven
example). `levels>1` → **octree refine** (Lipschitz culling, existing scheme). Both selectable → A/B-able.

**Refinement criterion differs from `sdf_overlap_volume`:** the volume code early-resolves
"inside-both" cells with weight 1.0. For `kind="depth"` an inside cell still has depth-dependent cost,
so we **cannot** drop it. Instead refine cells **straddling the band joints** (`z≈0` and `z≈−ε`), where
`c` has a curvature kink. A cell is "active" (refine) iff its Lipschitz interval `[z_c − r, z_c + r]`
(r = lipschitz·half_diag) intersects `[−ε, 0]`. Cells fully in `z>0` or `z<−ε` are resolved without
refinement; evaluate `c` at their center × cell_vol. For `kind="volume"` keep the existing
inside/outside resolution.

**C4 — NOT exact, midpoint-accurate (O(h²)).** `c(z)` is affine in `z` on the linear branch, but `D(p)`
(a curved SDF) is **not** affine across a cell, so `c(D(p))` is not affine in `p` and midpoint×cell_vol
carries `O(curvature·h²)` quadrature bias (exact only for locally-planar SDFs, e.g. box faces).
Acceptable for a loss. §4.4's "deep region not over-refined" test must tolerate this bias.

### 2.5 Reductions

| `reduce` | returns | use |
|---|---|---|
| `"mean"` | `Σ g(p)·cell_vol / V_Ω` (octree-correct mean; = `mean(c)` on a uniform grid) | **depth: optimization loss.** volume: AABB-∩ fill fraction → **warn** (§2.6) |
| `"sum"`  | `Σ g(p)·cell_vol` (unnormalized integral) | **volume: the overlap volume (shim).** depth: raw depth integral (available) |
| `"max"`  | depth only — see below | **certificate** |

`mean` is the proven training metric for depth (size-independent — diary). **`volume+mean` is rarely
useful** (it's the fraction of the AABB-∩ region that is inside both — ≈1 for axis-aligned boxes where
AABB-∩ ≈ the overlap itself) → **emit a warning** steering to `sum`. `volume+max` → **raise** (§7.3).

**`reduce="max"` (depth only) — per-leaf certificate (Codex #7):** report
- `value = max_leaf center_depth_leaf` (deepest sampled penetration; `witness_point` = that cell center)
- `uncertainty = certified_max − value`, where **`certified_max = max_leaf (center_depth_leaf +
  lipschitz·half_diag_leaf)`** — the rigorous upper bound, taken over **all** leaves (a coarse leaf
  resolved as "deep" still contributes `center + L·its_half_diag`; **not** just `L·max_active_half_diag`
  as in the old draft).
- **certifiably clear** iff `certified_max < 0` (i.e. `value + uncertainty < 0`).

`max` is **not** for training (witness-jump jaggedness — the very thing chomp's mean fixes); cert-only.

### 2.6 Public API

```python
# torchcad/measure/overlap.py


@dataclass
class OverlapIntegralResult:
    value: Tensor  # [B]  mean cost (mean) | integral (sum) | max depth (max)
    witness_point: (
        Tensor | None
    )  # [B,3] argmax cell center (reduce="max" only), else None
    uncertainty: Tensor | None  # [B]  max -> certified_max - value (sub-grid slack);
    #      mean/sum -> unresolved-cell volume bound (as today)


def sdf_overlap_integral(
    shape_a: Shape,
    shape_b: Shape,
    bounds_min: Tensor,  # [3] or [B,3] fallback region (region="bounds" / no AABB)
    bounds_max: Tensor,  # [3] or [B,3]
    *,
    kind: str = "depth",  # "depth" (chomp) | "volume"
    reduce: str = "mean",  # "mean" | "sum" | "max"
    relation: str = "keepout",  # "keepout" (symmetric, D=−smoothmax(sdf_a,sdf_b)) |
    # "contain" (A⊂B, D=sdf_b over AABB(A); reproduces clearance_chomp)
    band: float = 0.01,  # ε  (chomp band / sigmoid sharpness); must be > 0
    standoff: float = 0.0,  # s  required separation (shift D -> D+s); s=0 reproduces proven
    base_res: int = 8,
    levels: int = 1,  # 1 = fixed grid; >1 = octree refine
    step: int = 1,
    lipschitz: float = 1.2,  # >1 = conservative: true SDF is 1-Lipschitz, but CSG smooth-min /
    # non-uniform scale / neural SDFs exceed it. Widens culling band and
    # the cert bound. (shim keeps 1.0 for compat.)
    smooth_max_tau: float = 0.001,  # scale of -smoothmax(sdf_a,sdf_b); bias-corrected (−τ·log2).
    # MUST be ≪ band (audit D1): the −τ·log2 bias over-reports D by up
    # to τ·log2, warping the seam non-uniformly; default 1e-3 < band 1e-2.
    region: str = "auto",  # "auto" | "bounds"
    aabb_a: tuple[Tensor, Tensor]
    | None = None,  # optional explicit per-shape AABB (program-level)
    aabb_b: tuple[Tensor, Tensor] | None = None,
) -> OverlapIntegralResult: ...
```

Valid `(kind, reduce)` combos:

| | mean | sum | max |
|---|---|---|---|
| **depth** | loss (proven) | raw depth integral | certificate |
| **volume** | ⚠ warn (fill-fraction) | overlap volume (shim) | ✗ raise (§7.3) |

Thin convenience wrapper (readability; delegates):
```python
def sdf_overlap_volume(
    shape1,
    shape2,
    bounds_min,
    bounds_max,
    *,
    base_res=8,
    levels=4,
    step=1,
    lipschitz=1.0,
    epsilon=0.01,
) -> OverlapIntegralResult:
    """Compat shim. = sdf_overlap_integral(kind='volume', reduce='sum', ...).
    Same call signature as before, but returns OverlapIntegralResult (.value = volume). Because volume
    keeps the product-of-sigmoids integrand verbatim (§2.2/C1) and reduce='sum' (no normalization), it
    is numerically faithful to the old implementation within float tol (NOT bit-identical — refactor
    reorders accumulation); regression §4.8. Shim keeps lipschitz=1.0 (not the new 1.2 default)."""
```
**`OverlapResult` is dropped** (decision §7.5): the shim returns `OverlapIntegralResult`; all callers
reading `.volume` migrate to `.value`.

### 2.7 Differentiability contract
- `value` differentiable w.r.t. shape params (pose/size) via SDF evals + C¹ `c`. **Keep-out gradient
  flows through `sdf_A(p)`/`sdf_B(p)` values at fixed grid points** — moving a shape changes the SDF
  value at fixed `p`. So the `_make_grid` `.item()` autograd-detach (Codex #4) is **not** a problem for
  keep-out and for the minimal `contain` (axis-aligned body, fixed grid over AABB(A) — points are built
  from caller bounds, not body-local rotated sampling). Points are still built cleanly.
- Octree culling / membership thresholds are boolean (no grad) — they only gate *which* cells
  contribute; gradient flows through active cells' SDF evals. (Same as current `sdf_overlap_volume`.)
- `reduce="max"`: value = `D[argmax]` carries grad through the selected cell (straight-through index);
  expected jagged across witness jumps → certificate-only, never a loss.
- **No NaN/Inf** in fwd or bwd, including deep penetration (the saturation→nan regression the old
  fraction metric hit; chomp's linear branch must stay finite-grad).

---

## 3. Phasing

### Phase 1 — static keep-out unification (this branch, first PR)
1. `measure/overlap.py`: add `OverlapIntegralResult`, `sdf_overlap_integral`, helpers
   (`_aabb`, `_region`, `_smooth_max` (local copy — §5), `_chomp_cost`, depth-aware refinement,
   per-row grid). Reimplement `sdf_overlap_volume` as the back-compat shim.
2. `measure/__init__.py`: export `sdf_overlap_integral`, `OverlapIntegralResult`.
3. `program.py`: add `CADProgram.overlap_integral(...)` (mirror `overlap()`; holds `region="auto"`
   AABB-from-config). **D2:** `OverlapResult` is dropped (§7.5) → migrate `program.py:overlap_volume`
   return type (AABB fast-path ~L2402 + SDF path) and every `.volume` reader to `.value` in this PR.
   (intersection methods stay untouched until Phase 2.)
4. Tests (§4).
5. **bwb-cst rewiring** (TC-Experiments, separate commit there): hard-delete `clearance_overlap`,
   `clearance_corner`, `clearance` (STE) + CLI flags (`--overlap-*`, `--corner-*`, `--fit-mode`,
   `--fit-tau`, `--fit-softmin-beta`, legacy `--grid/--standoff`). `--fit-metric` → calls the new API
   in keep-out form (§3.6). Keep `--chomp-band`→band; add `--fit-levels` (default 1). Also fix the wrong
   arXiv cite in `clearance_chomp`'s docstring (battery script:509) (audit M2).
6. **Regression gate** (§3.6).

### 3.6 Regression: battery-fit as keep-out via field negation (validation target)
Containment(battery ⊂ cavity) ≡ **keep-out(battery, E)** where `E` = exterior solid, `sdf_E = −sdf_cavity`
(inside-E ⟺ outside-cavity). Violation = battery points outside the cavity.
- Construct `E` by negating the cavity field (torchcad complement/`invert` op — **verify it exists,
  else add a thin wrapper**; §5).
- Region: `AABB(E)` is unbounded → `AABB(A)∩AABB(E) = AABB(battery)`; for the axis-aligned battery this
  is the battery box → samples coincide with `clearance_chomp`'s grid. Use `region="bounds"` with the
  battery's bounds (or `auto` with battery AABB).
- Metric: `sdf_overlap_integral(battery, E, kind="depth", reduce="mean", band=CHOMP_BAND, standoff=0.0,
  levels=args.fit_levels)`. Depth `D = min(−sdf_battery, sdf_cavity)`.
- **Expect ~0.502, NOT exact:** the symmetric metric down-weights a thin shell at the battery's *own*
  surface (where `−sdf_battery` is the smaller distance), unlike `clearance_chomp` which only saw
  `sdf_cavity`. In the protrusion bulk the two agree (`−sdf_battery` large → `min = sdf_cavity`). So the
  optimum lands near 0.502; the §4.8 golden test asserts **closeness within the surface-shell tolerance
  + an analytic keep-out oracle**, not bit-equality to `clearance_chomp`.
- Run at `standoff=0`, `levels=1` for the gate; `levels>1` octree is the A/B candidate (gated by §4.4).

### Phase 2 — swept + full nuke of `intersection.py` (second PR) ✓ SHIPPED (2026-06-23)

> `sdf_overlap_integral_swept` landed on `feat/unified-overlap-chomp`. Grid mode (folded
> single-kernel, body-frame semantics) + hexadecatree (4D Lipschitz, resolve-at-each-level).
> `relation=` param supports both contain and keepout. `intersection.py` NOT yet nuked —
> `sdf_intersection_min_along_path` / `sdf_containment` remain (still have active callers).
> The items below reflect what was planned but not yet done.


1. Swept: **time axis as a batched tensor dim** (dense parallel 4-D — *not* a Python loop): points
   `[B,T,G³,3]`, body posed by `path(t)`, one fused obstacle-SDF call. **Velocity-weight** each sample
   by `‖dx/dt‖` (finite-diff along t) → retiming-invariant (CHOMP Eq. 23). **F2:** endpoints use
   one-sided diff (open path, no wraparound). **F1 — memory:** dense 4-D is ~7 GB at B=512,T=20,G=31 →
   OOM on 24 GB. **Chunk over T (and/or B)** by default; `chunk_t`/`chunk_batch` knobs.
2. `reduce="max"` over (space×time) → swept certificate + (point, t) witness.
3. **Hexadeca-tree** (2⁴=16-children) as the certificate/high-res mode. **F3 — the Lipschitz t-rescale
   is the load-bearing risk; rework before claiming the cert.** A global t-axis rescale by `‖dx/dt‖` is
   valid only at constant speed; our Bézier `path` has varying speed → global rescale gives an INVALID
   bound. Two fixes: (a) reparametrize to arc-length, or (b) **per-cell local rescale** by max `‖dx/dt‖`
   over the cell's t-extent. **Velocity-weighting (the CHOMP integral) and Lipschitz-rescale (the 4-D
   cert) are separate concerns (Codex):** weighting does not make the 4-D field 1-Lipschitz —
   **rotation** adds an angular-velocity term `‖ω×r‖` to the spatial Lipschitz constant too. Until
   resolved, hexadeca-tree is a high-res *estimator*, not a certified bound. Dense-parallel = default.
4. Optional: covariant A⁻¹ preconditioner (A = KᵀK) for extraction-*path* optimization.
5. **Port then nuke** (census §6): replace `Program.intersection_min` / `_along_path` / `_along_sequence`
   with `sdf_overlap_integral` (swept, `reduce="max"`); old signatures removed (§7.2); update
   `gui/app.py`, `render/intersection_path.py`, `scripts/optimize_extraction_path.py`; migrate
   `tests/core/test_intersection*.py`, `test_containment.py`; port the TC-Experiments scripts that import
   `measure.intersection`. Then delete `measure/intersection.py` + its `__init__` exports.

**Phase 2 is gated on Phase 1 landing + the §3.6 regression passing.** Each phase its own PR.

---

## 4. Tests (`tests/core/test_overlap_integral.py`, + integration in TC-Experiments)

Philosophy: every test asserts at least one of — **correctness vs analytic oracle**, **no NaN/Inf
(fwd+bwd)**, **monotonicity** (deeper→higher), **compact support** (clear→exactly 0), **certificate
never under-reports**. float64 + small grids for exactness where possible.

### 4.1 Analytic-oracle correctness
- **volume vs `aabb_overlap_volume`:** random overlapping axis-aligned box pairs; assert
  `sdf_overlap_integral(kind="volume", reduce="sum")` → closed-form V (octree `levels≥4`) within tol.
  Sweep overlap fractions 0..1. (M4: passes regardless of C1 because boundary cells shrink under
  refinement; not the bit-compat test — that's §4.8/TG1.)
- **depth, separated:** two boxes/spheres clear by > ε → cost exactly 0, grad 0 (compact support).
- **depth, known overlap:** two spheres, penetration `r₁+r₂−dist`; `reduce="max"` recovers it within
  `band + cell_diag`; `reduce="mean"` matches a hand-computed uniform-grid value (`levels=1`).

### 4.2 Symmetry (the §2.1 invariant)
- `F(A,B) == F(B,A)` to tol, for asymmetric pairs (tiny sphere in big block; offset boxes). This is the
  test that *proves* we combined the two distances correctly (not arbitrarily picked one).

### 4.3 Reduction semantics
- `max` ≥ depth that `mean`/`sum` integrate; `max` recovers known deepest penetration.
- `sum` = `mean · V_Ω` on a uniform grid (cross-check normalization).
- **volume+mean → warns** (assert a warning is emitted); **volume+max → raises** (assert error).
- **Certificate safety (KEY, per-leaf):** construct a thin overlap *between* coarse `levels=1` samples
  so the grid under-reports the true max. Assert `certified_max (= max_leaf center+L·half_diag) ≥
  true_max` **always** (sweep grid offsets/resolutions). A failure here = unsafe certificate. Also
  assert the bound uses the **per-leaf** form (a coarse "deep" leaf still contributes), not
  `L·max_active_half_diag`.

### 4.4 Octree vs fixed-grid
- `levels=1` (dense ref at high `base_res`) vs `levels=4` octree → same value within tol **(tol absorbs
  the O(h²) midpoint bias on deep curved cells, C4 — do not assert exactness)**.
- Octree reaches target accuracy with **fewer SDF evals** (count eval calls; assert reduction).
- Depth-aware refinement only refines band-straddling cells: assert a deep-overlap region is *not*
  over-refined (eval-count check).

### 4.5 Differentiability
- `torch.autograd.gradcheck` (float64) on `value` w.r.t. box pose+size, depth+mean (smoothmax path).
- Finite-diff vs autograd within tol.
- **Live gradient when overlapping** (‖∇‖>0) and **exactly-zero gradient when clear beyond band**
  (compact support) — the chomp property that fixed the old saturation/nan runaway.
- Deep penetration: forward finite, backward finite (no NaN/Inf). Regression for diary 2026-06-22.
- **TG7 — `reduce="max"` straight-through gradient:** backward finite, flows through the argmax cell's
  SDF (jagged/cert-only, but must not NaN or detach silently).

### 4.6 Batching (torchcad strict-batch rules)
- B=1 and B>1; permuting batch permutes output (rows independent — guards the `sdf_containment`
  batch-coupling bug, TC-Experiments `tmp/probe_forward.py`).
- `shape_a` B₁ vs `shape_b` B₂: follow existing `overlap.py` `max(B1,B2)` convention; test it.
- **Per-row AABB (Codex):** `region="auto"` batch where rows have different AABBs → assert each row's
  value equals its solo (B=1) value (per-row grid + per-row `V_Ω` normalization; not a shared grid).
- Batch-size mismatch where disallowed → clear error message.

### 4.7 Edge cases (explicit)
- **Empty AABB∩ (disjoint):** value 0, `witness=None`, **no SDF evals** (assert early-out via eval
  counter), grad 0.
- **Exactly touching (D=0):** cost = `ε/2` contribution, C¹, no NaN.
- **Zero-/near-zero-size box** (degenerate AABB → `V_Ω→0`): `mean = 0/0` guarded → define as 0; assert
  no NaN. Test `l=0` and `l=1e-8`.
- **band ≤ 0 → raise** a clear error. (The `band→0` ReLU hinge is tested as a *limit* — small band, not
  zero — for finite subgradient at `z=0`.)
- **standoff>0:** two boxes clear by exactly `s` → cost > 0 (still within band); cost = 0 only when
  separation `> s + ε` (Codex clear-point). Assert both.
- **Lipschitz assumption:** with correct `lipschitz` the §4.3 cert holds; with a too-small `lipschitz`
  (non-uniformly-scaled shape) the bound *can* fail — **negative test** documents that certificates
  require valid Lipschitz (CSG/smooth-min/neural SDFs out of scope for the cert).
- **Device/dtype:** cpu and (if available) cuda; float32 + float64. cpu-shape + cuda-design → clear
  error (guards the device-mismatch in old `sdf_containment`, TC-Experiments `penalty_fixed.py:77`).
- **AABB unavailable → `region="auto"` falls back to bounds:** assert fallback path taken (mock a shape
  with no analytic AABB, e.g. neural).

### 4.8 Regression / parity
- **TG1 — Back-compat (shim):** new `sdf_overlap_volume` shim vs current impl on random box pairs →
  match **within float tol** (NOT bit-identical — accumulation reorders; C1). Also pin the *integrand
  choice*: assert the shim uses product-of-sigmoids (catch a regression to `σ(combined-depth)`), and a
  **surface-tie test** (Codex): at a point exactly on one surface, integrand = `σ(0)·σ(other) = 0.5·…`,
  NOT `σ(min)` — guards the C1 distinction at/near both surfaces.
- **Golden value (keep-out reframe):** new `depth+mean` battery-vs-negated-cavity (`standoff=0`,
  `levels=1`) vs old `clearance_chomp` on a fixed `x` → **close within the §3.6 surface-shell tolerance**
  + cross-checked against a hand-computed keep-out oracle. (TC-Experiments integration test, slow; needs
  neuralfoil venv.) NOT asserted bit-equal — the metrics differ in the battery-surface shell.
- **End-to-end:** short BWB training run reproduces `vol mean ≈ 0.502` (manual gate, not CI).

### 4.10 Audit-driven additions
- **TG2 — depth correctness as `smooth_max_tau→0`:** sphere-sphere with known penetration → depth →
  true `min(d_A,d_B)`; confirms the `−τ·log2` bias (D1) vanishes and `τ` sits below `band`.
- **TG5 — mean denominator = full region volume:** large box + small overlap with many `z<−ε` clear
  cells; assert `mean` is correctly *diluted* by them — guards the likeliest bug (denominator from
  accumulated/active cells instead of `V_Ω`, audit D3).
- **TG6 — mixed-design batch under octree:** batch where row 0 needs refinement and row 1 doesn't
  (refinement uses `any(dim=0)` over cells); assert each row's value equals its solo (B=1) value —
  catches per-row bias from shared refinement + the D3 denominator bug together.

### 4.9 Phase-2 tests (swept)
- Dense 4-D vs an explicit t-loop reference → equal.
- **Retiming invariance:** reparametrize path speed (same geometric path) → `F_obs` unchanged (tol)
  *with* velocity-weighting; *changes* without it (shows the weighting works).
- Moving sphere through static wall: known collision t-interval → integral matches; `max` recovers
  deepest (point,t).
- **Tunneling (KEY):** thin wall + coarse Δt → dense misses (document gap); hexadeca-tree + Lipschitz
  certificate catches it — **only after the F3 per-cell/arc-length rescale is in** (else estimator-only).
- Hexadeca-tree vs dense convergence; eval-count win at high res.
- Ported `optimize_extraction_path.py` still converges to a collision-free path.

---

## 5. Implementation notes / gotchas
- **`_smooth_max`:** `intersection.py` will be deleted (Phase 2) — copy a local bias-corrected
  `_smooth_max(a,b,τ) = τ·logsumexp([a/τ,b/τ]) − τ·log2` into `overlap.py` (don't import the doomed
  module). Keep the `math.log(2.0)` form (not `torch.log`) per commit `72fb3a5` (avoid CPU-pin).
- **Smoothmax bias — D1:** `−τ·log2` over-reports `D` by up to `τ·log2`, varying from 0 on the A=B ridge
  to `τ·log2` off it (non-uniform seam warp). Keep `τ ≪ band` (default `1e-3 < 1e-2`); test τ→0 (TG2).
- **AABB helper:** extend the existing box/box_sharp/translate helper to return `(min,max)|None`;
  `None` → fall back to bounds. Do *not* attempt sampled AABB estimation (unsafe, non-conservative —
  the GUI mesh-bbox is *not* a valid conservative bound; do not reuse it).
- **Field negation for §3.6:** verify torchcad has a complement/`invert` op for `sdf_E = −sdf_cavity`;
  if not, add a thin wrapper shape. Needed only for the regression reframe, not core.
- **Normalization for octree mean — D3, likeliest bug:** divide by `V_Ω = (region_max−region_min).prod()`
  (full region volume, **per row**), **NOT** the sum of accumulated/active cell volumes. The depth path
  drops `z<−ε` cells (c=0) from accumulation; if the denominator is built from accumulated cells, those
  clear cells vanish and the mean is inflated. Assert/test (TG5).
- **Per-row grid:** with `region="auto"`, build grids per batch row (broadcast row bounds through
  `linspace`) and normalize per row; only share a grid when `region="bounds"` (Codex / §2.4).
- Follow torchcad style: type hints, Args/Returns docstrings, ruff-clean, `[B,N,3]→[B,N]` SDF contract,
  strict batching, no magic defaults.

## 6. Migration census (Phase 2, from grep)
- **TorchCAD:** `program.py` (`intersection_min`, `intersection_min_along_path`,
  `intersection_min_along_sequence`), `gui/app.py:902`, `render/intersection_path.py`,
  `scripts/optimize_extraction_path.py`; tests `test_intersection.py`, `test_containment.py`,
  `test_intersection_along_path.py`, `interactive.py`; `measure/__init__.py` exports.
- **TC-Experiments:** `battery_fit.py`, `battery_fit_simple.py`, `battery_fit_pose.py`,
  `battery_extract.py`, `containment_toy.py`, `penalty_fixed.py`, `battery_fit_pose_logdim.py`,
  + `tmp/` diagnostics. (Most superseded by `logdim`; triage port vs archive.)

## 7. Resolved decisions (reviewed)
1. **AABB → bounds fallback only.** box/box_sharp/translate get analytic AABBs (cheap param arithmetic,
   zero SDF kernels); all other shapes (incl. BWB cavity) use passed `bounds`. No sampled/mesh AABB
   estimation (unsafe, non-conservative). `region="auto"` AABB-from-config lives program-level (Codex #5).
2. **Phase-2 swept methods → deprecate outright.** Drop old `intersection_min` / `_along_path` /
   `_along_sequence`; migrate every caller to `sdf_overlap_integral`. Cleaner one-time port (§6).
3. **`kind="volume"` + `reduce="max"` → raise.** `volume+mean` → warn. Meaningful combos: `depth+mean`
   (loss), `depth+sum` (raw integral), `depth+max` (cert), `volume+sum` (overlap volume).
4. **Multigrid → defer.** Phase 1 ships fixed-grid + octree (`levels`) only.
5. **Drop `OverlapResult`; migrate all to `OverlapIntegralResult`.** Shim keeps its call signature but
   returns `OverlapIntegralResult`; `.volume` readers → `.value`. One result type repo-wide.
6. **Minimal `contain` ADDED to Phase 1 (rev 2026-06-23, supersedes the earlier defer).** Field
   negation was FALSIFIED (symmetric `min` picks the body's own face → 5× depth collapse), so Phase 1
   ships `relation="contain"`: D = `sdf_B` over `AABB(A)`, axis-aligned body, caller-passed bounds, no
   `min`/smoothmax — reproduces `clearance_chomp` to machine epsilon. The HARDER full asymmetric
   `contain` (body-local / transform-local rotated sampling, smooth membership, Shape-transform
   metadata) remains future work, only if a use case needs a rotated/posed contained body.

## 8. Codex round-2 + adversarial audit — findings & resolutions

| # | finding | resolution (this rev) |
|---|---|---|
| **Cx-1** | volume not back-compat (σ(D) vs product) | already fixed pre-audit — product-of-sigmoids kept verbatim (§2.2/C1) |
| **Cx-2** | mean conflicts with volume (.value=volume but mean=Σg/V_Ω) | **`reduce="sum"` added** for the integral; shim uses `sum`; `volume+mean` warns (§2.5, §2.6, §7.3) |
| **Cx-3** | containment sampler wrong for posed/rotated body | **`contain` deferred** entirely (§7.6); Phase 1 keep-out only → moot |
| **Cx-4** | `_make_grid` `.item()` detaches sample locations | non-issue for keep-out (grad flows through SDF *values* at fixed points, §2.7); was contain-only |
| **Cx-5** | `region="auto"` can't work with bare Shape | AABB-from-config lives program-level; bare fn takes `bounds`/optional `aabb_a/aabb_b` (§2.4, §7.1) |
| **Cx-6** | "linear branch exact" too strong | already midpoint O(h²) (C4, §2.4, §4.4) |
| **Cx-7** | cert uncertainty must be per-leaf | **per-leaf `certified_max = max_leaf(center+L·half_diag)`** (§2.5, §4.3) |
| Cx-sm | standoff zero-point, reject band≤0, per-batch AABB, surface-tie volume test, swept rotation | folded: clear-point `s+ε` (§2.3/§4.7); band≤0 raises (§4.7); per-row grid+norm (§2.4/§4.6/TG6); surface-tie (§4.8/TG1); rotation→`‖ω×r‖` Lipschitz (§3 P2.3) |
| **C1** | "bit-compatible volume shim" impossible | volume integrand verbatim; shim "within tol, not bit-identical" (§2.6, §4.8/TG1) |
| **C2** | standoff ≠ clearance_chomp | reproduce only at `standoff=0`; `s>0` = NEW keep-out separation (§2.3, §3.6) |
| **C4** | curved-SDF quadrature | midpoint O(h²); §4.4 tolerates bias (§2.4) |
| **D1** | smoothmax `−τ·log2` bias | `τ≪band` (default 1e-3); τ→0 test TG2 (§5) |
| **D2** | drop `OverlapResult` migration | Phase-1 migrates `program.py:overlap_volume` + `.volume` readers (§3.3) |
| **D3** | octree-mean denominator footgun | explicit per-row `V_Ω`, assert/test TG5 (§5, §4.10) |
| **D4** | octree vs `levels=1` optimum unproven | regression at `levels=1`; octree gated by §4.4 (§3.6) |
| **F1/F2/F3** | swept 4-D OOM / endpoint diff / Lipschitz rescale | chunk T/B; one-sided diff; arc-length-or-per-cell rescale before cert (§3 P2) |
| **M2** | wrong arXiv cite | fix diary + docstring (§1, §3.5) |

**Audit-confirmed correct (no change):** C¹ cost at both seams; mean-not-×box_vol; symmetric keep-out
math; max-certificate bound direction (never false-safe for true 1-Lipschitz).

## 9. GUI integration — swept CHOMP into the Assembly tab (2026-06-24)

Wired the sequence-aware swept CHOMP metric into the GUI and retired the
deprecated penetration-depth surfaces. Decisions:

- **Where**: the **Assembly tab** (not the Measure tab). The "Worst case" button
  now drives `CADProgram.overlap_integral_swept_sequence(active_path, ...)` —
  the active body sweeps its path, checked against every other body posed by its
  disassembly-sequence place; worst static body + time reported, slider jumps,
  body tinted (cost>0 → tomato, else green), value+t_worst drawn as a readout.
- **Multi-obstacle = batch-stack** (matches the deprecated
  `intersection_min_along_sequence`): N posed statics stacked into the batch dim,
  moving body + path broadcast, ONE batched swept solve → `value[N]`,
  `t_worst[N]`, take max. Per-body attribution kept; no union ambiguity.
  Generic helpers (`_stack_static_shapes`, `_broadcast_shape`, `_repeat_path`)
  copied into `overlap.py` so the keeper module does not depend on the
  pending-deletion `intersection.py`.
- **t_worst for hexadecatree**: the hexadecatree previously returned
  `t_worst=None` (grid-only). Added per-batch tracking of the `t_c` of the
  max single-leaf contribution (`best_cost`/`best_t`, updated at both the
  resolve-at-level and final-level accumulation points). Approximate (adaptive
  leaves), detached — drives UI / worst-case inspection, not gradients.
- **Full param exposure** in the Assembly toolbar: `mode` (default
  **hexadecatree**), `relation` (default **keepout** — disassembly bodies must
  stay clear), `kind`, `reduce`, `band`, `standoff`, `lipschitz`, `levels`,
  `base_res`, `n_t_init`, `n_frames`, `velocity_weight`. All shown always (the
  kernel ignores `n_frames` in hexa and `n_t_init` in grid).
- **Removed as redundant** (replaced by CHOMP depth): the Measure-tab
  **"Min clearance"** metric (`METRIC_CLEARANCE` → deprecated
  `prog.intersection_min`) and its `mode`/`grid_size`/`softmin_beta` controls;
  the old min-clearance sign-based worst-case tint/readout logic.
- **Threading**: the worst-case solve runs synchronously on the button press
  (hexadecatree can take ~1s); the button shows "…" via `processEvents` and is
  re-enabled in a `finally`. Live drag is unaffected (slider only re-poses).

New tests: `tests/measure/test_overlap_swept.py` — hexadecatree `t_worst`
returned + in range (both modes), tracks protrusion to late t, batched
per-element independence; program-level `overlap_integral_swept_sequence` poses
earlier step at t=1, empty-result + unknown-path guards.
