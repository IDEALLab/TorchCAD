# cst_wing spanwise-varying airfoil (per-parameter eta expressions)

Status: planned 2026-07-19, implementing on `feat/cst-wing-eta-airfoil` (worktree `~/Code/torchcad-cst-eta`).

## Motivation

BWB-style aircraft need a fuselage-like section over the body and a
conventional airfoil outboard, from a single `cst_wing`. The March 2026
assessment (kept airfoil constant "for now") already established the kernel is
ready: `cst_signed_distance_varying` (`torchcad/extralib/aero/cst.py`) takes
per-query-point 18-param sets, and `trapezoidal_cst_wing` uses it for root/tip
linear blending. `cst_wing` merely `.expand()`s constants.

Chosen API (user decision, 2026-07-19): **per-parameter eta expressions**, not
root/tip+blend and not N-sections. Rationale: TorchCAD is LLM-first — YAMLs are
authored by agents that handle 18 coordinated expressions fine and can close
the loop visually; per-param spans the full design space (independent spanwise
schedules per coefficient). Rejected alternatives: root/tip + scalar blend (1D
line in weight space per station), N sections at eta stations (user: adds a
section-library indirection they don't want).

## API

`cst_wing` gains optional per-parameter spanwise CST inputs, mutually
exclusive with `airfoil:`:

```yaml
bwb:
  type: cst_wing
  # EITHER (existing, unchanged):
  airfoil: some_cst_airfoil_2d_ref
  # OR (new): 18 params, each a number or an eta-expression string
  upper_weights:
    - "(1 - smoothstep($eta_body, $eta_blend_end, eta)) * 0.2401 + smoothstep($eta_body, $eta_blend_end, eta) * 0.1700"
    - ...   # 8 entries
  lower_weights:
    - ...   # 8 entries
  leading_edge_weight: "0.0"
  te_thickness: "0.0021 * (1 - eta)"
  # rest unchanged: span, chord, centerline_x/z, twist, symmetric, ...
```

- Each entry: float (constant, existing behavior semantics) or string
  expression in `eta` with `$name` refs resolved from `span_params` (same
  grammar as `chord=` etc., `parse_span_expression`).
- `airfoil:` XOR inline params — clear error if both or neither.
- Python API mirrors this: `upper_weights` may be `Tensor [B,8]` (constant,
  today) or `Sequence[float | str | Callable]` per coefficient.
- Constant-only inputs keep the current fast path (`.expand()`, and the
  constant-airfoil `sample_sections` shape) — zero behavior change for
  existing YAMLs/tests.

## Implementation steps

1. **Expression grammar** (`torchcad/expression.py`): add to
   `ALLOWED_FUNCTIONS` + codegen:
   - `clamp(x, lo, hi)` (3 args)
   - `smoothstep(edge0, edge1, x)` (3 args, GLSL semantics: cubic
     3t²−2t³ on the clamped ramp)
   Both vectorized + differentiable like existing ops. Unit tests alongside
   existing expression tests.

   **smoothstep/clamp additions REVERTED per user 2026-07-20 — schedules use
   clamped-linear ramps via existing min/max; no grammar change ships with
   this feature.**
2. **Weight providers** (`torchcad/extralib/aero/wing.py`): a
   `_vector_span_provider(entries, span_params, n_expected, name)` helper
   that compiles each of the 8 (or 1) entries into a provider and returns
   `f(eta [B,N]) -> [B,N,K]` (stack + broadcast). Constants become
   broadcast tensors. Reuse `SpanProvider` machinery per element.
3. **`cst_wing` wiring**: when inline params given, replace the constant
   `.expand()` block (wing.py ~line 797) with per-point evaluated weights into
   `cst_signed_distance_varying` (same call `trapezoidal_cst_wing` makes).
   The affine/sigma_min logic is untouched.
4. **`sample_sections`**: evaluate the same providers at the station etas so
   the `[B, ns, K]` contract carries true per-station params (VLM/LL/camber
   consume unchanged — verify with a test, not by assumption).
5. **Section-validity preflight** (build time, once): evaluate all 18 params
   at ~33 etas, reconstruct each section's y_u/y_l on a coarse t grid (reuse
   existing CST eval helpers), and `raise ValueError` naming the offending
   eta if y_u < y_l anywhere (surfaces cross / negative thickness) or
   te_thickness < 0. Error message must be actionable (which eta, which
   check, suggestion to inspect the expressions there).
6. **Loader** (`torchcad/loader.py`): `NODE_SCHEMA` entry for `cst_wing`
   extended with the new keys (or stays `None` if it already skips — check);
   YAML plumbing passes the string/number lists through; `span_params`
   injection already exists.
7. **Docs**: `documentation/aero_guide.md` (new subsection: spanwise-varying
   airfoil with a worked BWB snippet) and `documentation/shapes_guide.md`
   (cst_wing entry: new params). NOTE: `shapes_guide.md` has uncommitted
   edits in the main worktree — edit only our branch's copy; conflict at
   merge time is expected and fine.
8. **Example**: `examples/aero/yaml/bwb_eta_wing.yaml` — new file (do NOT
   touch `symmetric_cst_wing.yaml`, dirty in main worktree). Root = fitted
   fuselage section, outboard = NACA-0012-like, plateau+smoothstep schedules,
   `symmetric: true`, twist schedule leveling the fuselage deck at the root
   (root incidence ≈ 5.77°, sign to be verified visually) washing out to 0
   outboard. Params block carries provenance comment (fuselage fitter,
   Tooling repo).

   Fuselage section (from `~/Code/Tooling/cst_airfoil_viz/fuselage_param.py`
   baseline, belly_weight=4): deck-level incidence 5.77 deg, chord 1.0051 L,
   - upper: [0.2401, 0.2808, 0.1585, 0.1226, 0.1479, 0.1144, 0.1040, 0.1040]
   - lower: [-0.1000, -0.2878, -0.0911, -0.0900, -0.5383, -0.3256, -0.1147, -0.3009]
   Outboard (NACA-0012-like, from `cst_airfoil_2d.yaml`):
   - upper: [0.170, 0.160, 0.170, 0.160, 0.170, 0.160, 0.170, 0.160]
   - lower: negated; le_weight 0, te_thickness 0.0021.
9. **Lipschitz audit** (explore-before-formalize; NOT a sigma_min fix):
   small script `examples/aero/bwb_eta_lipschitz_audit.py` sampling
   ‖∇f‖ via autodiff on shells near the surface of the example wing,
   reporting the max (and where). Decides whether the known sigma_min
   spanwise-variation gap needs a real fix (separate task). Document the
   number in this plan when measured.

   **Measured (2026-07-20, `examples/aero/bwb_eta_lipschitz_audit.py`,
   20k points in the shell `|f| < 0.05 * span`, CPU, ~1.5 s):**
   - max ‖∇f‖ = 1.0897 at (x, y, z) = (-0.5333, -2.5527, 0.0293)
   - 99.9th percentile = 1.0886
   - median = 1.0012

   The field stays essentially unit-Lipschitz (max ~9% over 1.0, median ~1.0),
   so the sigma_min spanwise-variation gap is mild for this example and does NOT
   warrant a dedicated correction now. Revisit only if a section with a much
   sharper spanwise shape schedule pushes the max materially above ~1.1.
10. **Tests** (`tests/aero/test_cst_wing.py` + expression tests):
    - grammar: clamp/smoothstep values + grads
    - constant path unchanged (existing tests keep passing untouched)
    - inline-constant == equivalent `airfoil:` reference (same SDF)
    - eta-expression wing: SDF at root plane matches the pure root section,
      tip plane matches outboard section, mid-blend section lies between
    - preflight: crossing-surfaces expression raises with eta in message
    - sample_sections: per-station weights vary; VLM smoke on the example
    - XOR validation errors (both / neither airfoil source)

## Out of scope (explicit)

- sigma_min spanwise-Lipschitz correction (audit only, fix is its own task)
- N-section / section-library API
- expression macros / named subexpressions (schedules are inlined 18×;
  revisit only if authoring pain shows up in practice)
- GUI exposure

## Verification gate

`source .venv/bin/activate`; ruff clean; full `tests/aero` + expression tests
pass; example meshes without preflight errors; visual check of the BWB mesh
(level deck over body, clean outboard section) by the user before any commit.
