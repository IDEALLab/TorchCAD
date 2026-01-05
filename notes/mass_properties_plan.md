# Mass Properties Plan (mass / CG / inertia)

**Date**: 2026-07-16
**Status**: ALL 5 PHASES IMPLEMENTED 2026-07-17; ADVERSARIAL-AUDIT FIX PASS DONE 2026-07-17 (see Progress) — uncommitted, awaiting user review
**Worktree**: `~/Code/torchcad-mass`, branch `feat/mass-properties` (based on origin/main f15eb3b1)
**Context**: first Artifex-motivated TorchCAD feature (DBF scoring is weight-dominated; CG drives stability). Propeller work parked separately (see memory `project-torchcad-propeller-plan`).

## Method decision (settled by experiment, 2026-07-16)

**v1 backend: signed-tet moments on the sparse-DMC surface mesh.** No tet mesh —
each surface triangle (a, b, c) pairs with the origin as a virtual tetrahedron;
signed `det = a·(b×c)` handles inclusion/exclusion, non-convexity, cavities.
Requires watertight + consistently oriented mesh (checker exists in `summary.py`).

Verified in scratchpad experiments:
- Values: V, CG, inertia vs analytic sphere — inertia rel err 1.7e-4 at 200×400 UV
  mesh, same order as volume err (pure surface-discretization error).
- **Gradients flow through `sdf_to_mesh(backend="sparse-dmc")`**: dV/dr within 0.1%
  of 4πr², dI_xx/dr within 0.25% of (8/3)πr⁴, dCG/dc ≈ identity, and with leading-B
  batch (two radii) cross-batch gradient leakage is exactly 0.0. Shape gradients are
  a.e. correct (topology flips are discrete events — standard level-set caveat).
- Octree alternative benchmarked: sigmoid-weighted boundary cells are already O(h²)
  (odd-symmetry cancellation), PLIC/gradient-corrected cells only ~2× better constant
  and lose on the octree-leaf cost exchange vs one extra refinement level. Conclusion:
  **octree moment backend is a valid alternative, deferred — not in v1.** If revived:
  sigmoid weights, band ∝ leaf cell size (fixed absolute band ⇒ error floor). Entry
  case: batched [B] shape optimization where per-element meshing dominates.

### Per-triangle formulas (float-tensor pass, one gather, reuse det)

```
det = (a · cross(b, c))            # 6 × signed tet volume
V   = Σ det / 6
M1  = Σ det · (a + b + c) / 24     # ∫ x dV
S_ij = Σ det · (a_i a_j + b_i b_j + c_i c_j
       + ½(a_i b_j + a_j b_i + a_i c_j + a_j c_i + b_i c_j + b_j c_i)) / 60   # ∫ x_i x_j dV
cg = M1 / V ;  S_cg = S − V·cg·cgᵀ ;  I = tr(S_cg)·𝟙 − S_cg
```

fp32/MPS safety: subtract part bbox center before accumulating, parallel-axis back
after (two-pass recentering). Tree reductions (`sum`), not atomics.

## Representation (the frame-bug killer)

Pass around **raw moments `(V, M1, S)` tagged with a frame**, never `(m, cg, I)`.
- Compose by addition (density-weighted).
- Transform EXACTLY under any affine x' = Ax + t (incl. non-uniform scale — lofts):
  `V' = |det A|·V`
  `M1' = |det A|·(A·M1 + t·V)`
  `S' = |det A|·(A·S·Aᵀ + A·M1·tᵀ + t·M1ᵀ·Aᵀ + V·t·tᵀ)`
- CG / inertia-about-CG are derived views at the reporting boundary only, in ONE
  tested choke point (`Moments` properties).

Key consequence: compute part moments once in the part's LOCAL frame; pose enters
via the analytic transform → polynomial in (A, t) → exact autograd pose gradients
with zero re-meshing. Pose-only optimization does no geometry work at all.

## Phases

### Phase 1 — core: `torchcad/measure/moments.py` (new)
- `Moments` dataclass: raw `(V, M1, S)` tensors + `frame` tag, leading `[B]` batch.
  `__add__`, `transform(A, t)`, `.volume/.cg/.inertia_cg`, `.scaled(density)`.
  Backend-agnostic contract: `mesh_moments(...)` now, future `sdf_moments(...)` slots
  in beside it with no API change.
- `mesh_moments(vertices, faces) -> Moments`: single fused pass per formulas above,
  bbox recentering. Extends the `_compute_volume_from_mesh` pattern (`metrics.py`).
- Tests `tests/measure/test_moments.py`:
  - analytic sphere / box / disjoint two-sphere union (values);
  - transform-then-measure == measure-then-transform (random affines incl.
    non-uniform scale);
  - assembly-sum == moments-of-union-mesh;
  - gradient checks through `sdf_to_mesh` vs analytic dV/dr, dI/dr, dCG/dc
    (promote the session's verified script);
  - batched-B: per-element grads, zero cross-batch leakage.

### Phase 2 — YAML schema + loader
- Per-shape `density:` (float) and `material:` (name → density via small static dict,
  `measure/materials.py`, ~10 entries: balsa, ply, CFRP, PLA, foam, aluminum, …).
  Wire through `loader.py` alongside the `color` precedent (allowed-keys set,
  ~line 901). `density` and `material` mutually exclusive.
- Per-shape override block (key name **TBD — pending user decision**, working name
  `mass_properties:`): `mass:` (required), `cg:` (optional, default geometric),
  `inertia:` (optional). Declared in the shape's own frame; loader converts to a raw
  `Moments` at parse time.
- **Open design point**: where the shape's "own frame" anchors in the graph. Rule:
  overrides ride the same transform pipeline as the geometry they're attached to.
  Ground against how `transform:` composes in `graph.py`; document the choice in the
  module docstring. (COTS-part semantics: datasheet mass/CG must follow the part
  when a placement param moves it.)

### Phase 3 — program API + aggregation
- `prog.mass_properties(shapes=None, resolution=..., backend="sparse-dmc")
  -> MassReport` next to `overlap_volume` (`program.py` ~line 2484): per-part
  `Moments` (override if present, else density × mesh moments) + assembly total.
  Parts without density: geometric-only, excluded from totals, listed in a warning
  field.
- Caching: per-part local-frame moments keyed by `params_io` fingerprint. Detached
  cache ONLY for shape-frozen / overridden parts; parts under active shape
  optimization stay live (cached values would detach shape grads).
- Assembly hot path: concat mesh soup + part-id `index_add` segment reduction (no
  per-part Python loop); no `.item()` before formatting.

### Phase 4 — surfacing
- GUI measure tab (`gui/measure.py`): "Mass properties" line per body (mass, CG,
  principal inertias) through the existing coalescing worker. **Pending user
  decision: same PR or split** (user usually tries GUI before more lands on top).
- `mesh_summary` (`summary.py`): add `centroid` + `inertia` when watertight
  (geometric, density-free).
- CLI: expose through the existing inspect/measure path (LLM skill queryable).

### Phase 5 — docs + example
- Short docs page; example YAML: small assembly, mixed `material:` parts + one
  COTS-style override (motor), CG shift demo under a pose param.

## Out of scope (v1)
- Octree moment backend (deferred, valid — see above).
- Materials beyond a static dict; tolerances; drawings/BOM.

## Workflow constraints
- Implementer: **Sonnet subagent** in the worktree (never Fable subagents — session
  rule). Main-thread tests between phases. No commits without explicit user
  permission in-thread.
- Benchmark artifacts from the decision phase: session scratchpad
  `moments_bench.py` (octree sigmoid-vs-PLIC study) — formulas above are
  self-sufficient if it's gone.

## User decisions (resolved 2026-07-17)
1. Override key name: **`mass_properties:`** (confirmed).
2. Phase 4 GUI line: **same PR** as phases 1–3.

## Progress
- Phase 2 DONE 2026-07-17: `measure/materials.py` (12-entry dict + `density_for` +
  `resolve_shape_density`), loader validation for `density`/`material`/
  `mass_properties` on any node (color precedent, also covers schema-None types),
  `MassOverride` + `override_to_moments` (`S_cg = ½tr(I)·𝟙 − I`; inertia omitted →
  point mass) + `parse_mass_properties` in moments.py, `CADProgram.shape_densities`
  / `.mass_property_overrides` + `.density`/`.mass_override` on built Shapes.
  Deviation (justified): loader does NOT eagerly build Moments — cg omitted means
  geometric CG, only known at measurement time.
- Phase 3 DONE 2026-07-17: `MassDatum` (moments.py:216, probe-and-compose
  push_forward), attachment in `_build_single_shape` (program.py:~820, key
  `__mass__/<node>`), `mass_properties()` (program.py:2643) + `MassReport`
  (measure/mass_report.py), `mesh_moments_soup` index_add segment reduction
  (batch_size==1 multi-part path only; B>1 falls back to mesh_moments_list),
  cache keyed (name, resolution, backend) — safe because `self.params` is
  immutable per instance (`with_params` returns new instance ⇒ fresh cache);
  cached only when part moments are grad-free. Drop-policy protection came free:
  pre-existing `ensure_no_datums` raises at BUILD time (datum.py:244, message
  generalized). Instancing → ValueError. Pose grads verified: d(total_cg)/d(offset)
  = 1.0 exactly, mesh built once across two calls. Full suite 1758 passed.
- Phase 3 DESIGN DECIDED 2026-07-17: transforms bake inverse maps into opaque
  closures (translate.py:47, rotate.py:78, scale.py:96) — node→world affine NOT
  recoverable from a built Shape directly. Solution: **`MassDatum` rides the
  existing Datum push-forward chain** (`DATUM_POLICY`: propagate on all affine ops,
  merge on booleans, drop on loft/extrude/revolve/wing). `push_forward` probes
  `point_map(0)` / `vec_map(eᵢ)` to recover the op's exact affine and composes;
  exact + autograd-transparent for pose params. Drop-policy ops ⇒ detectable error
  (datum missing at output) instead of silent wrongness. Density parts need this
  too (not just overrides): a density node meshed in its declared frame can be
  moved by later transform nodes. Instanced massive parts (same node via two
  branches) = v1 error. Boolean-clipping of massive parts NOT re-clipped
  (documented rigid-part semantics).
- Phase 1 DONE 2026-07-17: `torchcad/measure/moments.py` + `tests/measure/test_moments.py`
  (17 tests), exports wired. S identity used: `S = Σ det·(P+Q)/120` with
  `P = aaᵀ+bbᵀ+ccᵀ`, `Q = ssᵀ`, `s = a+b+c`. Full repo suite green (1631 passed).
  Notes for later phases: `mesh_moments` needs shared topology ([B,V,3] + one faces);
  varying topology goes through `mesh_moments_list` (Python loop) — Phase 3 assembly
  hot path still needs the concat + `index_add` segment reduction. No watertight check
  inside `mesh_moments` (same contract as `_compute_volume_from_mesh`, but unsigned);
  consider wiring `_is_watertight` as debug check in Phase 3.
- Phase 4 DONE 2026-07-17: GUI `gui/measure.py` — new `METRIC_MASS`, whole-program
  (no body pick), dispatched through `MeasureWorker` like section/overlap (not the
  main-thread mesh-cache path volume/area use, since `mass_properties()` re-meshes
  each massive part in ITS OWN local frame, not the rendered output-body mesh);
  `_measure()` calls `prog.mass_properties()`, formats total mass/CG/principal
  inertias (`torch.linalg.eigvalsh(total_inertia_cg[0])`) + a per-part mass/CG line
  + `report.warnings`. `gui/app.py` wires a new "Mass properties" combo entry,
  `_WHOLE_KINDS` group, `_compute_mass()` (submits like `_section_compute`), and
  auto-resubmits on remesh in `_measure_refresh_live` (cheap: `CADProgram` caches
  local-part moments). A `ValueError` (no massive parts etc.) surfaces as the
  existing inline error line via `MeasureWorker._process`'s try/except — no new
  error-handling code needed, verified directly (no Qt) in
  `tests/gui/test_measure.py`. `mesh_summary()` (`measure/summary.py`) adds
  `centroid`/`inertia` keys via `mesh_moments(...).cg`/`.inertia_cg` when watertight
  (density=1); deviation from the plan text's "consistent with how volume behaves" —
  grounded against the code, `volume` is actually computed unconditionally
  (divergence theorem) even for non-watertight meshes, so centroid/inertia's
  watertight-gating is a NEW, stricter behavior, not a precedent match. CLI: added
  `torchcad measure mass-properties <yaml>` (new subcommand under the existing
  `measure` Typer group alongside `min_clearance`) — this IS "the existing
  inspect/measure path," so no separate LLM-facing surface was invented.
- Phase 5 DONE 2026-07-17: `examples/core/yaml/mass_properties.yaml` (fuselage
  `material: cfrp`, payload `density:` override, motor `mass_properties:` COTS
  override under a `translate` with pose param `motor_x`); verified CG shift
  end-to-end. `documentation/mass_properties_guide.md` (matches the
  `documentation/*_guide.md` convention, not `docs/` — `docs/` only holds
  `DEPENDENCIES.md`), linked from README. Tests: `tests/gui/test_measure.py`
  (worker dispatch, error-not-crash, version bump — headless, no Qt, mirrors
  `test_aero.py`), `tests/measure/test_summary.py` (analytic box centroid/inertia +
  non-watertight omission), `tests/cli/test_measure_mass_properties.py`
  (CliRunner smoke tests), two tests appended to `tests/core/test_mass_properties_yaml.py`
  for the example YAML (loads + runs, CG shifts with `motor_x`).
- Adaptation pass DONE 2026-07-17 (post-survey, user-approved items): (1) docs
  -- short "Mass Properties" key-summary section in `documentation/
  shapes_guide.md` (after Structural Section Properties, pointer to the full
  guide, no duplication); `torchcad/skill/SKILL.md` fixed the stale
  `summary.json` one-liner (now notes centroid/inertia when watertight) and
  added a `mass_properties_guide.md` pointer next to the shapes_guide.md one.
  (2) Import gap fix -- `mass_properties()` previously only scanned
  `self.config['shapes']`, so massive parts declared inside an `import:`-ed
  sub-program file were invisible ("no massive parts" even with density set
  in the component file). Grounded: `_resolve_imports()` (program.py ~1105)
  extracts each sub-program's OUTPUT-level shapes as `ns.name -> Shape`; a
  sub-program's own `MassDatum` (attached at its declaring node, `__mass__/
  <local_name>` key, `.name` = the LOCAL node name) rides into the parent's
  graph on that same Shape object -- datums DO propagate through import
  embedding, they just weren't namespaced, so two files each declaring e.g.
  a `body` node would collide on `MassDatum.name` (`program.py` -- datum
  matching is by `.name`, not dict key; see `torchcad.datum.merge_datums`).
  Fix: (a) `_namespace_import_mass_datums()` renames un-namespaced
  `MassDatum.name` -> `ns.name` at the exact point sub-program shapes enter
  `_resolve_imports()`'s `imported` dict (idempotent, both the fresh-load and
  the with_bindings/with_params-cached-reuse branches); (b) `CADProgram.
  _merge_imported_massive_parts()` extends the parent's `shape_densities`/
  `mass_property_overrides` dicts (local copies, not the cached properties)
  with each retained sub-program's own massive parts under `ns.node_name`,
  after `self._build_shapes()` resolves imports; raises a clear ValueError
  for a nested import (a sub-program that itself imports a file declaring
  massive parts -- "grandchild", checked via `sub_prog._sub_programs`) and
  for a batch_size/device mismatch (defensive -- `_resolve_imports` already
  forces both onto sub-programs at load time, so this should not trigger in
  normal use); (c) `_local_part_moments_for()` meshes a namespaced part via
  its OWNING sub-program's build path (`sub_prog._build_single_shape` +
  `sub_prog.xyz_min`/`xyz_max` + `sub_prog.resolution` as the un-overridden
  default) instead of the parent's bounds -- a sub-part's local-frame
  geometry is authored relative to its own file's bounds, which need not
  overlap the parent assembly's; verified with a stress test where the
  parent's bounds were too tiny/coarse to contain the part at all and the
  correct mass still came out. Namespaced parts skip the `batch_size==1`
  soup-fusion optimization (always the simple per-part loop -- no
  shared-bounds win to fuse for). `documentation/mass_properties_guide.md`
  gained a "Multi-file assemblies" section + error mode #4. Tests: `tests/
  measure/test_mass_import.py` (flat two-import assembly incl. total==sum
  and posed world CG, same-inner-name collision across two imports, a
  sub-part meshing correctly under deliberately-wrong parent bounds, nested
  import raises / doesn't over-trigger when the grandchild has no massive
  parts, unknown namespaced shape name). Full suite green (see report).
  (3) CLI: no change (`mass-properties` hyphenated subcommand kept per user
  decision). (4) XS bonus: `loader.py`'s "unexpected keys" error (~line 968)
  built its `Allowed:` hint from `schema.params | shape_refs` only, dropping
  the universal `type`/`color`/`density`/`material`/`mass_properties` keys
  that are actually accepted on every node -- now uses the full `allowed`
  set. No test asserted the old (incomplete) message text.
- **Adversarial-audit fix pass DONE 2026-07-17** (9-item audit, see the
  driving task for the full findings list). All 9 items fixed; no silent
  deviations, one supporting fix outside the original file set (flagged
  below). Full repo suite green (`tests/ -q`), ruff clean.
  1. **Lazy `MassDatum` chain** (`measure/moments.py`): `MassDatum` now
     stores the CHAIN of `(point_map, vec_map)` pairs instead of an eagerly
     composed `(A, t)`; `push_forward` just appends (cheap). New
     `resolve(batch_size, device)` probes-and-composes FRESH every call --
     `mass_properties()` calls it per part per invocation, so (a) an
     in-place pose-param mutation is picked up on the next call (no rebuild
     needed), (b) every call gets its own autograd graph (no more
     graph-freed crash on a second `.backward()`), (c) dtype comes from
     what the closures actually return, promoted via `torch.promote_types`
     (`_promote_dtype` helper) at each compose step in `resolve()` AND
     inside `Moments.transform`/`__add__` (so a float64 pose param upgrades
     the whole downstream report consistently). **Supporting fix outside
     the mass-properties files**: `torchcad/stdlib/operations/rotate.py`
     precomputed `cos`/`sin` of the angle ONCE outside its closures (a
     real, non-view computation) -- this is what actually caused the
     "nonlinear op crashes / goes stale" bug, independent of MassDatum
     entirely (verified: a bare SDF eval through `rotate()`, backwarded
     twice with no mass properties involved, already crashed the same way
     before this fix). Moved the trig computation inside `_rotate_forward`/
     `sdf_fn` so it recomputes fresh per call -- negligible cost (two
     [B,1] trig ops), fixes staleness+graph-reuse for BOTH the SDF path and
     the datum path. `scale`/`mirror` were NOT touched: `scale`'s pose
     tensor (`factor.expand(-1,3)`) is a VIEW, so in-place mutation already
     worked without any fix; `scale`/`mirror` still share the generic
     "backward twice on an UNCHANGED graph without `retain_graph=True`"
     PyTorch limitation, which is not mass-properties-specific and out of
     this pass's scope (documented in the guide's Gradients section).
     Tests: `tests/measure/test_mass_datum_chain.py` (in-place mutation,
     rotate double-backward, SGD optimizer loop with mesh-build-count
     monkeypatch, float64 pose param).
  2. **`shell`/`inverse` reject `MassDatum`** (`torchcad/datum.py`,
     `stdlib/operations/shell.py`, `.../inverse.py`): new
     `MassDatum.solid_bound = True` class attribute, checked generically by
     a new `torchcad.datum.reject_solid_bound_datums(datums, op_name)`
     helper (avoids `torchcad.datum` importing `torchcad.measure` -- the
     wrong import direction) -- called by both ops right before they copy
     datums onto the result. `Port` (no `solid_bound` attribute) is
     unaffected. Tests: `tests/measure/test_shell_inverse_mass_reject.py`.
  3. **`Moments.ref`-based representation** (`measure/moments.py`): added
     `ref: Tensor [B,3]`; `S` is now the second moment ABOUT `ref` (not the
     origin), `M1` stays raw-about-origin (linear growth is benign).
     `transform`: `ref' = A ref + t`, `S' = |det A| A S Aᵀ` (no translation
     terms -- covariant since `ref` co-transforms). `__add__`: new ref is
     the V-weighted mean of both operands' refs (associative -- verified N
     parts summed in any pairwise order converge to the same total, see
     `Moments._shift_ref`'s docstring for the derivation); each operand's
     `S` is shifted to that common ref via the exact parallel-axis identity
     `S_new = S + V(d mᵀ + m dᵀ + d dᵀ)`, `d = ref_old - ref_new`,
     `m = cg - ref_old` (derived by substituting `x - ref_new = (x -
     ref_old) + (ref_old - ref_new)` into `S = ∫(x-ref)(x-ref)ᵀdV` and
     expanding). `.inertia_cg`: `S_cg = S - V(cg-ref)(cg-ref)ᵀ` (small
     vector when `ref` is near the centroid -- the actual conditioning
     fix). `mesh_moments`/`mesh_moments_soup`: the existing bbox-center /
     per-segment-centroid recentering directly BECOMES `ref` -- the old
     "shift back to origin" step is gone entirely for `S` (kept only for
     `M1`). `override_to_moments`: `ref = cg`, so `S` IS the about-CG value
     directly with NO parallel-axis addition (simpler than before, and a
     bonus: a COTS part placed far from the origin gets a well-conditioned
     `S` right from construction). Public API (`.volume`/`.cg`/
     `.inertia_cg`/`.scaled`/`.transform`/`__add__`) unchanged; existing
     tests that compared raw `.S` across DIFFERENT computations (different
     `mesh_moments` calls, sums, soup-vs-list) were updated to compare
     `.inertia_cg` instead, since two `Moments` objects built independently
     generally have different `ref` and raw `S` is only comparable about a
     common ref (`test_transform_composition`, which chains transforms of
     the SAME starting `Moments`, keeps its raw `.S`/exact-composition
     check unchanged -- refs provably match there). Tests:
     `tests/measure/test_moments.py::TestRefConditioning` (far-offset fp32
     inertia matches analytic within 1e-3 rel at x=1e4 -- previously ~2x
     off; float64 randomized cross-checks of `.transform`/`.__add__`
     against the OLD raw-origin formulas, reproduced verbatim in the test
     as independent ground truth, parametrized over multiple seeds).
  4. **Local mesh bounds from the part's pose** (`program.py`): new
     `_local_bounds_for_part(datum, xyz_min, xyz_max, batch_size, device)`
     -- AABB of the 8 world-bound corners mapped through the part's
     DETACHED inverse resolved affine (`A⁻¹(corner - t)`), falls back to
     the raw world bounds when the affine is (near-)identity. Wired into
     both `_local_part_moments_for` meshing branches (soup-fusion and
     per-part loop) for LOCAL part names only (namespaced/imported parts
     keep their existing, separately-reasoned `sub_prog.xyz_min/xyz_max`
     fallback -- out of this item's scope, noted in the method's
     docstring). Empty mesh (0 vertices/faces) now raises a clear
     `ValueError` naming the part + computed local bounds + likely causes,
     instead of a bare `IndexError` from inside `mesh_moments`. Tests:
     `tests/measure/test_local_mesh_bounds.py` (exact audit repro: r=0.5
     sphere at the local origin translated to [100,100,100] with program
     bounds [99,101]^3; a scale+rotate+translate chain; genuinely
     out-of-bounds -> actionable error; identity-affine fast path
     unaffected).
  5. **Validation tightening** (`loader.py`, `program.py`): (a)
     `density`/`material` + `mass_properties` on one node is now a
     `ValueError` ("REPLACES density-based measurement... pick one"), both
     in `loader._validate_mass_metadata` (YAML `validate_shapes()`, which
     `CADProgram.__init__` always calls -- so the Python API is NOT
     actually a bypass in practice) and as a defense-in-depth check inside
     `mass_properties()` itself (covers a config mutated in place after
     construction). The old silent "override wins" precedence in the
     per-part loop is now unreachable (both keys on one node is caught
     earlier) rather than literally dead code to delete. (b) Double-count
     guard (USER DECISION: hard error): new
     `CADProgram._massive_subtree_conflict(massive_names)` walks each
     massive node's `shape`/`shapes` config refs recursively (its own
     "built from" subtree, including one level of `import:` via `ns.x`
     refs into the owning sub-program's own graph) and raises if it
     contains another massive node. Tests:
     `tests/measure/test_mass_validation.py` (YAML validate + Python API +
     defense-in-depth for 5a; union+child / disjoint-siblings / massive
     parent over a massive import for 5b). Two PRE-EXISTING Phase-2 test
     fixtures in `tests/core/test_mass_properties_yaml.py` declared both
     `density` and `mass_properties` on one node (valid under the old
     "override wins" precedence) -- split into separate nodes to preserve
     each test's original intent under the new hard error.
  6. **Inverted winding = hard error** (`program.py`, `measure/summary.py`):
     `_local_part_moments_for`'s `_record` helper now raises a `ValueError`
     (part named, signed volume shown) when a meshed part's `Moments.V <=
     0` -- checked at the PART-measurement choke point for every meshing
     branch (soup-fusion, per-part loop, namespaced), NOT inside
     `mesh_moments`/`mesh_moments_soup` themselves (their contract: stay
     raw/signed, composable via plain addition -- documented, unchanged).
     `mesh_summary()` (ground-truth check confirmed the audit's claim: its
     `volume` was already `abs()`'d via the divergence theorem while
     `centroid`/`inertia` came from the SIGNED `mesh_moments` -- for a
     reversed mesh `cg` happens to survive by cancellation but `inertia`
     comes back sign-flipped) now omits `centroid`/`inertia` and adds an
     explicit `orientation_warning` key for a `watertight and
     raw_signed_volume <= 0` mesh, instead of reporting a self-consistent-
     looking positive volume alongside silently-wrong inertia. Tests:
     `tests/measure/test_inverted_winding.py` (reversed-winding cube
     through the part path via a monkeypatched `Shape.get_mesh`; correct
     winding does not raise; `mesh_summary` orientation-consistency for
     both windings).
  7. **Physical validity of inertia overrides** (`measure/moments.py`):
     `_parse_inertia_block` now requires finite values, checks
     `torch.linalg.eigvalsh` on the single `[3,3]` matrix for
     positive-semidefiniteness (`lam1 >= -tol`) and the principal triangle
     inequality (`lam1 + lam2 >= lam3 - tol`), `tol` scaled to the
     matrix's own magnitude (`1e-6 * max(|entries|, 1.0)`) rather than a
     fixed absolute tolerance. Tests appended to
     `tests/measure/test_mass_override.py::TestInertiaPhysicalValidity`
     (negative diagonal, a negative EIGENVALUE from off-diagonal terms
     despite positive diagonal entries, NaN, Inf, triangle-violating
     `[1,1,10]`, valid datasheet-style + boundary-equal-moments +
     full-3x3 cases).
  8. **GUI batch element** (`gui/measure.py`, `gui/app.py`): grounded
     against the Params browser -- `AppState.batch_index` already exists
     but only ever selects a ROW of a loaded `[B,N]` params tensor (which
     changes what scalar-param program gets built), not a literal batch
     dimension of a result tensor; no other measure display (`_scalar` in
     measure.py, `_aero_scalar` in app.py) respects any batch selector
     either -- all hard-code element 0. USER DECISION: follow the params
     browser -- new `_format_mass_report(report, batch_index)` (extracted
     from the inline `METRIC_MASS` formatting block) uses `batch_index`
     (clamped to `[0, B-1]`) for every indexed value, with an explicit
     `"(batch i of N)"` header suffix whenever `B > 1`. `MeasureRequest`/
     `MeasureWorker.submit` gained a `batch_index: int = 0` field/kwarg;
     `app.py`'s `_compute_mass()` passes `state.batch_index`. Tests:
     `tests/gui/test_measure.py` (non-zero index selection, out-of-range
     clamping, no suffix at B=1, `submit()` plumbing).
  9. **Docs/example accuracy** (`documentation/mass_properties_guide.md`,
     `examples/core/yaml/mass_properties.yaml`): guide gained a units note
     (density is mass per unit^3 of the coordinate space; `material:`
     values are kg/m^3, so kg output requires meter coordinates), a
     `shell`/`inverse` non-propagation note, and error modes #5-8 for
     items 2/4/5/6. Example YAML: fixed the wrong "payload denser than the
     CFRP shell" comment (payload is a sphere at 300 kg/m^3, ~1.26 kg;
     fuselage is a solid box at 1600 kg/m^3, ~28.5 kg -- fuselage is both
     denser-shaped and 20x heavier, not the reverse) and made the
     `motor_x` CG-shift demonstrably meaningful: slimmed the fuselage
     cross-section (0.15x0.15 -> 0.1x0.1 m, mass 64.8 -> 28.5 kg) and
     increased the motor override mass (0.09 -> 3.0 kg, ~9% of assembly
     mass); `motor_x: 0.2 -> 1.3` (already the range used by
     `tests/gui/test_measure.py`/`tests/core/test_mass_properties_yaml.py`)
     now shifts total CG_x by ~0.10 m, ~5.6% of the fuselage's 1.8 m
     length (verified numerically, both numbers now in the YAML comment).

- **Verification re-audit fix pass DONE 2026-07-17** (3 MAJOR findings from a
  second, independent audit pass over the already-merged adversarial-audit
  fixes). All 3 fixed; full suite green (`tests/ -q`), ruff clean.
  1. **Moments cache bypassed pose-dependent local bounds**
     (`torchcad/program.py`, `_local_part_moments_for` /
     `_mass_moments_cache`): the per-part LOCAL-moments cache was still
     keyed only by `(name, resolution, backend)`, but item-4's fix (local
     mesh bounds derived from the part's pose via
     `_local_bounds_for_part`) means the meshing WINDOW is now
     pose-dependent -- an in-place pose-param mutation that moves a part
     outside the program's world bounds changed what a fresh instance would
     mesh (an actionable "empty surface" error) without changing the cache
     key, so a REUSED instance silently kept returning the stale
     pre-mutation mass. DEVIATION from the literal fix text ("key on
     `(name, resolution, backend, bounds_key)`", exact rounded bounds
     tuple): tried this first and it broke an ALREADY-PASSING adversarial-
     audit regression test
     (`tests/measure/test_mass_datum_chain.py::TestOptimizerLoop::test_sgd_converges_with_minimal_remeshing`,
     which asserts <=1 mesh build across 4 SGD pose-optimization steps) --
     exact-bounds keying invalidates the cache on ANY nonzero pose change
     under a translate-style datum (the local window shifts by exactly the
     pose delta every step), defeating the "pose gradients flow with zero
     re-meshing" design goal the cache exists for in the first place.
     Implemented instead as a **bbox-containment validity check**: each
     cache entry now also stores the ACTUAL meshed vertex bounding box;
     `_mass_moments_cache` value is `(Moments, watertight, bbox_min,
     bbox_max)`, still keyed `(name, resolution, backend)`. A hit is
     honored only if that stored bbox still lies within the CURRENTLY
     re-derived local bounds window (`_bounds_contain`, `program.py`); this
     is exact, not approximate -- re-meshing over any window that still
     contains the same vertex extent would find the identical surface,
     since the local mesh itself is pose-independent and only the window
     used to look at it changed. Satisfies both constraints: a pose change
     that keeps the part inside its meshing window (the common
     pose-optimization case) still hits the cache; one that moves the
     cached mesh's extent outside the newly-derived window invalidates it
     and re-meshes (or raises the same actionable empty-mesh error a fresh
     instance at that pose would). Tests:
     `tests/measure/test_local_mesh_bounds.py::TestCacheBoundsInvalidation`
     (exact repro: in-place mutation to a wildly out-of-bounds pose raises
     the same error a fresh instance does; a modest in-place move that
     stays in-bounds hits the cache -- mesh-build counter stays 1 -- while
     reporting the correctly-shifted world CG); re-ran the full existing
     suite to confirm no regression on the pre-existing SGD/gradient tests.
  2. **Inertia validation tolerance had an absolute floor**
     (`torchcad/measure/moments.py`, `_parse_inertia_block`): `tol = 1e-6 *
     max(|entries|, 1.0)` let small-magnitude invalid tensors slip through
     validation -- e.g. a realistic small-RC-part diagonal `[1e-8, 1e-8,
     -1e-8]` (negative principal moment) or `[1e-8, 1e-8, 3e-8]` (triangle
     violation) both passed because the `1.0` floor made `tol=1e-6`, far
     above the 1e-8-scale violation. Fixed to a genuinely relative
     tolerance with no floor: `tol = 1e-6 * max_abs_eigenvalue`, with the
     all-zero tensor explicitly short-circuited as valid (point mass --
     it has no nonzero scale to be relative to, so "relative tolerance"
     doesn't apply). Tests:
     `tests/measure/test_mass_override.py::TestInertiaToleranceGenuinelyRelative`
     (both exact slip-through repros now raise; all-zero tensor -- vector
     and full 3x3 forms -- still passes; a small-magnitude boundary-equal
     case still passes, confirming the tightened tolerance isn't
     over-tightened to zero; the pre-existing tiny-datasheet-tensor test
     re-asserted as an explicit regression guard).
  3. **Fixed mass override was scaled by `\|det A\|`**
     (`torchcad/measure/moments.py`, `Moments.transform`;
     `torchcad/program.py`, `mass_properties()`): `Moments.transform`
     applied volume-measure semantics (`V' = \|det A\| V`) to ALL moments,
     including override-derived MASS moments -- `mass_properties: {mass:
     2}` wrapped in `scale: [2, 3, 4]` reported mass 48 instead of the
     declared 2. Datasheet/COTS semantics (already stated in this plan's
     "Representation" section, and in `override_to_moments`'s docstring)
     require the declared mass to be a fixed physical fact, conserved
     under ANY pose affine -- scaling a motor's enclosing geometry or
     placement doesn't change how much the motor itself weighs. **API
     chosen**: a `conserve: str = "volume"` keyword argument on
     `Moments.transform` (not a `kind` field on the dataclass -- a
     `Moments` instance doesn't know in advance which semantics a FUTURE
     transform call should use, and the same instance is legitimately
     transformed differently depending on context; keeping it a call-site
     argument matches how the ONE call site,
     `CADProgram.mass_properties()`, already decides per-part based on
     `override is not None`). Default stays `"volume"` (existing behavior,
     unchanged for every pre-existing call site) so this is purely
     additive; `"mass"` mode drops the `\|det A\|` factor entirely: `V' =
     V`, `M1' = A M1 + t V`, `S' = A S Aᵀ` (formulas + rationale in the
     docstring). `mass_properties()` passes `conserve="mass"` for override
     parts and the default `"volume"` for density parts. Verified the
     density-path ordering question (`.scaled(density)` THEN
     `.transform()`, vs. the reverse) algebraically and via
     `TestConserveMassTransform.test_default_is_volume_semantics`:
     density-scaling and the transform's volume scaling are both scalar
     multiplications on `(V, M1, S)`, which commute exactly -- no reorder
     needed, current order was already correct. `Moments.__add__` needed
     no change: by the time parts are summed (after each part's own
     `.transform(..., frame="world")` call), BOTH density-derived and
     override-derived `Moments` are already mass moments in a common
     frame, regardless of which `conserve` mode produced them. Tests:
     `tests/measure/test_moments.py::TestConserveMassTransform` (default ==
     explicit `"volume"`; mass-conserving non-uniform scale matches the
     exact no-det formulas directly; `\|det A\|==1` transforms -- pure
     rotate/translate -- agree between both modes; invalid `conserve`
     value raises);
     `tests/measure/test_mass_report.py::TestOverrideMassConservation`
     (override mass 2 under `scale: [2,3,4]` -> total mass exactly 2, CG at
     the scaled location; override under rotate+translate+mirror chain
     unchanged; density part under uniform `scale: [2,2,2]` -> mass = 8x
     unscaled, confirming volume semantics are undisturbed; a mixed
     density+override assembly under a shared scale sums correctly, each
     part keeping its own semantics; pose gradient through a scale-factor
     param feeding only an override part's placement is finite and exact).
