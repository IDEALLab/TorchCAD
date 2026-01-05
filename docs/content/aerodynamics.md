---
title: Aerodynamics
description: Differentiable CST wing geometry, VLM, lifting line, NeuralFoil, stability derivatives
---

Differentiable airfoil and wing aerodynamics in `torchcad.extralib.aero`. Build CST geometry as SDF shapes and run airfoil and wing solvers. Gradients flow from geometry and flow conditions through to forces.

```bash
pip install "torchcad[aero]"
```

```python
from torchcad.extralib.aero import (
    cst_airfoil_2d,
    trapezoidal_cst_wing,
    cst_wing,
    camber_grid,
    solve_wing_vlm,
    solve_wing_lifting_line,
    solve_wing_nonlinear_lifting_line,
    solve_assembly_vlm,
    solve_assembly_lifting_line,
    solve_assembly_nonlinear_lifting_line,
    AssemblyResult,
    predict_aero,
    NeuralFoil,
    isa,
    speed_of_sound,
    dynamic_viscosity,
    flight_conditions,
    stability_derivatives,
    StabilityResult,
)
```

**Conventions:** Strict batching: every parameter is a `[B, K]` tensor. Solvers run in float64. Geometry uses SDF chord sign (leading edge at `+x`). VLM/LL solvers use aerosandbox axes (x downstream, y span, z up), so `camber_grid` returns the wing mirrored in x.

**Provenance:** The VLM and the NeuralFoil network are torch ports of Peter Sharpe's AeroSandbox and NeuralFoil (both MIT). The CST geometry and the lifting line are TorchCAD-original. See `torchcad/extralib/README.md` (the vendoring boundary) and `THIRD_PARTY_NOTICES.md`.

---

## Geometry

### cst_airfoil_2d

2D Kulfan CST airfoil SDF (unit chord, LE at origin). The 18 CST parameters match NeuralFoil's input layer.

```python
cst_airfoil_2d(
    *, upper_weights,       # [B, 8]
    lower_weights,          # [B, 8]
    leading_edge_weight,    # [B, 1]
    te_thickness,           # [B, 1]
    center,                 # [B, 2]
    plane,                  # 'xy', 'xz', or 'yz'
) -> Shape
```

### trapezoidal_cst_wing

Straight-tapered wing lofted between a root and tip CST airfoil, placed on the quarter-chord line.

```python
trapezoidal_cst_wing(
    root_airfoil, tip_airfoil,
    root_chord, tip_chord, span,  # [B, 1]
    sweep_c4_deg=None,            # [B, 1]
    dihedral_deg=None,            # [B, 1]
    twist_root_deg=None,          # [B, 1]
    twist_tip_deg=None,           # [B, 1]
) -> Shape
```

### cst_wing

Generalizes `trapezoidal_cst_wing` to a wing swept along arbitrary functions of span fraction `η = y/span`. Chord, sweep, dihedral, and twist can be expressions in `η`.

```python
cst_wing(
    airfoil, span,           # [B, 1]
    *, chord,                # str | callable | [B, 1]
    centerline_x,            # str | callable | [B, 1]  (negative = aft sweep)
    centerline_z,            # str | callable | [B, 1]
    twist=None,              # str | callable | [B, 1], degrees about c/4
) -> Shape
```

In expression strings, `sin`/`cos`/`tan` take **degrees** (e.g., a half-sine is `sin(eta*180)`).

**Supported:** `+`, `-`, `*`, `/`, `^` (power), `sqrt`, `abs`, `min`, `max`, `clamp`, `lerp`, `smoothstep`, `tanh`, `sigmoid`, `sin`, `cos`, `tan`, `atan`, `atan2`, `softmin`, `softmax`, `softabs`. The only variable is `eta`. `$name` refers to `params`.

```yaml
wing:
  type: cst_wing
  airfoil: airfoil
  span: 6.0
  chord: "1.5 * (1 - 0.65*eta)"
  centerline_x: "-1.05 * eta"      # c/4 aft sweep
  centerline_z: "1.2 * eta^2"      # quadratic dihedral curl
  twist: "-3.0 * eta"              # washout
```

**Aft is −x.** `camber_grid` negates x, so placing a surface aft means negative `centerline_x`.

`chord`, `centerline_x`, `centerline_z`, and `twist` are **providers**: an expression string in `eta` (the YAML form), a callable `eta -> Tensor`, or a `[B, 1]` constant. This covers sweep, taper, twist schedules and gradual (B787-style) dihedral curl that the straight-spine `trapezoidal_cst_wing` can't. It assumes a moderate-dihedral graph-over-y model (ribs stay in `y=const` planes), so near-vertical winglets degenerate.

The section can be a single constant airfoil (`airfoil`), a paired-airfoil blend, or fully independent inline per-coefficient schedules:

```python
cst_wing(
    airfoil, span, *, chord, centerline_x, centerline_z, twist=None,
    root_airfoil=None, tip_airfoil=None, airfoil_blend=None,
    upper_weights=None, lower_weights=None,
    leading_edge_weight=None, te_thickness=None,
) -> Shape
```

### Spanwise-varying airfoil

Reference two `cst_airfoil_2d` shapes and give one `airfoil_blend(eta)` provider. A blend weight of 0 selects `root_airfoil`, 1 selects `tip_airfoil`, and intermediate values linearly interpolate all 18 CST parameters. `clamp` creates endpoint plateaus. `smoothstep(edge0, edge1, eta)` additionally gives zero slope at both ends.

```yaml
wing:
  type: cst_wing
  root_airfoil: body_section       # cst_airfoil_2d shapes
  tip_airfoil: outboard_section
  airfoil_blend: "smoothstep($eta_body, $eta_blend_end, eta)"
  span: 4.0
  symmetric: true
  chord: "1.0 - 0.65 * clamp((eta - $eta_body) / (1.0 - $eta_body), 0.0, 1.0)"
  centerline_x: "-1.4 * eta"
  centerline_z: "0.12 * eta^2"
  twist: "$twist_root * (1 - smoothstep(0.0, $eta_blend_end, eta))"
```

For advanced morphs where coefficients follow different schedules, the inline `upper_weights` / `lower_weights` / `leading_edge_weight` / `te_thickness` forms remain available. Each entry may be a number, tensor, callable, or `eta` expression. Every varying-section path is validated at build time for surface crossover and negative trailing-edge thickness. See `examples/aero/yaml/bwb_eta_wing.yaml` and `transport_bwb_eta_wing.yaml` for worked blended-wing-body planforms, and `examples/aero/bwb_eta_lipschitz_audit.py` for the ‖∇f‖ shell audit.

### camber_grid

Mean-camber panel grid for a `trapezoidal_cst_wing` or `cst_wing`, the input of the solvers. Usually called for you by the wing solvers.

```python
camber_grid(wing, n_span=16, n_chord=8, spacing='cosine')
    -> [B, n_span+1, n_chord+1, 3]
```

---

## Airfoil Analysis (NeuralFoil)

`predict_aero` is a single NeuralFoil forward pass: CL, CD, CM and boundary-layer fields from Kulfan parameters, alpha, Re.

```python
results = predict_aero(
    kulfan,  # {'upper_weights': [B,8], 'lower_weights': [B,8],
    #  'leading_edge_weight': [B], 'TE_thickness': [B]}
    alpha,  # [B]
    Re,  # [B]
    n_crit=9.0,
    xtr_upper=1.0,
    xtr_lower=1.0,
    model_size="xlarge",
)  # → dict with 198 keys, matches NeuralFoil 1:1
```

`NeuralFoil` is the reusable `nn.Module` form. It loads the weights once and supports `.to(device)`. Ships the `xlarge` architecture only.

---

## Wing Solvers

All three solvers take a `trapezoidal_cst_wing` or `cst_wing` shape and return a result object with `.CL`, `.CD`, `.CM`, `.L` and `.D`. The two lifting-line solvers also split the drag into `.CDi` (induced) and `.CDp` (profile).

### solve_wing_vlm

Inviscid vortex-lattice method.

```python
result = solve_wing_vlm(
    wing, *,
    velocity,       # m/s
    alpha_deg,      # [B] or scalar
    beta_deg=0.0,
    rho=1.225,
    n_span=16, n_chord=8, spacing='cosine',
) -> VLMResult
```

### solve_wing_lifting_line

Viscous-coupled linear lifting line (NeuralFoil section polars, CLα pinned to 2π). Good for attached flow.

```python
result = solve_wing_lifting_line(
    wing, *,
    velocity, alpha_deg, beta_deg=0.0,
    rho=..., altitude=0.0,
    n_span=16, spacing='cosine',
) -> LiftingLineResult
```

### solve_wing_nonlinear_lifting_line

Nonlinear lifting line: a per-section residual against NeuralFoil CL(α), solved with a batched Newton method. Captures stall onset. Gradients are exact via the implicit function theorem.

```python
result = solve_wing_nonlinear_lifting_line(
    wing, *,
    velocity, alpha_deg, ...,
    max_iter=30, tol=1e-5, damping=1.0,
) -> LiftingLineResult
```

---

## Multi-Surface Assembly

Capture mutual induction between surfaces (main wing + tail in downwash, mirrored halves) by solving all panels as one coupled system.

```python
asm = solve_assembly_vlm(
    source,         # list of wing Shapes OR a CADProgram
    *, velocity, alpha_deg, beta_deg=0.0, rho=1.225,
    n_span=16, n_chord=8, spacing='cosine',
    symmetric=False,    # True, or per-surface [True, False, ...]
    s_ref=None, c_ref=None, b_ref=None,
) -> AssemblyResult
```

`AssemblyResult.CL/.CD/.CM` are the coupled whole-aircraft totals. `.per_surface` splits contributions.

**Declare each lifting surface as its own export.** A `union(...)` drops `wing_params`, so solvers can't read it. Export each wing individually and, if you want a watertight mesh, also export a union. The solvers ignore it.

```yaml
shapes:
  main: { type: cst_wing, airfoil: airfoil, span: 2.0, chord: "1.0", ... }
  tail: { type: cst_wing, airfoil: airfoil, span: 1.25, chord: "0.5",
          centerline_x: "-3.0", ... }
  aircraft: { type: union, shapes: [main, tail] }
output: [main, tail, aircraft]
```

All panels go into a single AIC, so every surface sees every other surface's induced velocity in one solve (the same concat-then-solve-once convention AeroSandbox uses). `source` is either a **list of wing Shapes** (explicit, for a subset or debug) or a **`CADProgram`** (auto-collect: every wing-bearing export is gathered and solved together). `.per_surface` contributions sum to the total. `.add_to_plotter(...)` overlays every surface and traces streamlines through the *combined* field.

**Symmetry:** `cst_wing` is a half-wing rooted at `y=0`. Pass `symmetric=True` (or a per-surface `[True, False, ...]` list) to mirror each half across the XZ plane. The mirrored half is a separate panel block that still couples through the one AIC. The flag only mirrors the aero panels. For the *mesh* to show both halves, mirror the geometry in YAML too (`type: mirror, plane: xz` + a `union`).

**Reference quantities** (`s_ref`/`c_ref`/`b_ref`) default to the largest-planform surface. Override them per call to match an external reference.

**Fidelity:** the VLM assembly is an exact AeroSandbox port: coupled multi-wing and `symmetric=True` totals match `asb.VortexLatticeMethod` / `asb.Wing(symmetric=True)` to ~1e-8. The lifting line is TorchCAD-original, so it is *cross-validated* (not eps-matched) against ASB's `NonlinearLiftingLine` on a coupled main+tail, with an agreement of about 0.2%.

### Vertical fin / V-tail

Roll and yaw need a surface with side force, so a fin must span vertically and must **not** use `symmetric=True` (the XZ mirror cancels its side force). Build it as a non-mirrored `cst_wing` posed by a workplane whose normal points up (`+z`):

```python
from torchcad.stdlib.workplane import Workplane

wp = Workplane(
    origin=torch.tensor([[-4.0, 0.0, 0.0]]),  # negative x -> aft (!)
    u=torch.tensor([[1.0, 0.0, 0.0]]),  # chord -> +x
    v=torch.tensor([[0.0, 1.0, 0.0]]),
)  # => normal = span = +z
fin = cst_wing(
    airfoil,
    span=...,
    chord="0.6",
    centerline_x="-0.15",
    centerline_z="0.0",
    workplane=wp,
)
res = solve_assembly_vlm(
    [main, fin], ..., beta_deg=6, symmetric=[True, False]
)  # mirror the main, NOT the fin
```

Two gotchas, both from the SDF chord sign (leading edge at `+x`):

- **Aft fin → negative workplane origin x.** `camber_grid` x-mirrors the chord, so to place a fin a distance *d* aft, set the workplane origin x to **−*d***. A positive origin x puts the fin forward and flips the sign of `Cn`.
- **A lone fin needs an explicit `b_ref`.** A z-spanning fin has zero y-extent, so the auto `b_ref` (tip-to-tip span) is 0 and `Cn` diverges. In a wing+fin assembly the main wing sets `b_ref` automatically, so this only bites a fin-only solve.

A correctly-placed aft fin gives `Cnb > 0` (directional stability) and an `x_np_lateral` behind the CG.

---

## Stability Derivatives

```python
out = stability_derivatives(
    source, *,
    velocity, alpha_deg, beta_deg=0.0, rho=1.225,
    x_cg=None,                    # [B] or scalar, in aerosandbox x frame
    alpha_derivatives=True,
    beta_derivatives=True,
    solver="vlm",                 # 'vlm', 'll', or 'nll'
    fd_alpha_deg=1e-3, fd_beta_deg=1e-3,
    n_span=16, n_chord=8,
    s_ref=None, c_ref=None, b_ref=None,
    xyz_ref=None,
) -> StabilityResult
```

One call builds the assembly once and finite-differences the flow angles. `StabilityResult` has **always-present** fields: the base `CL, CD, CY, Cl, Cm, Cn` and `base` (the unperturbed solve as a drawable `AssemblyResult`, carrying the pressure / span-loading field). The derivative `[B]` tensors are `None` when not requested:

- longitudinal `CLa, CDa, CYa, Cla, Cma, Cna` and `x_np` (when `alpha_derivatives=True`)
- lateral-directional `CLb, …, Cnb` and `x_np_lateral` (when `beta_derivatives=True`)
- `static_margin` (when `x_cg` given)

Derivatives are per radian. `solver` is `"vlm"`, `"ll"`, or `"nll"`. The lifting-line paths are validated for **longitudinal** stability only. Use `"vlm"` for the lateral (`Cnb`/`Clb`/`x_np_lateral`) terms.

`x_cg` and `xyz_ref` share the **aerosandbox geometry-x frame** (downstream positive). The neutral point needs no CG. The static margin is `SM = (x_np - x_cg) / c_ref`, returned only when `x_cg` is given (which requires `alpha_derivatives=True`).

**Neutral-point frame:** `x_np` and `x_np_lateral` are in aerosandbox geometry x (larger = further aft), consistent with `xyz_ref`/`x_cg`. On a degenerate config (`CLa` or `CYb` near zero) the matching neutral point is inf/NaN, as in AeroSandbox. Guard against this if your optimizer may visit such shapes.

---

## Full Six-Coefficient Set

Every solver and assembly result carries `CY` (side force), `Cl` (roll), and `Cn` (yaw) alongside `CL/CD/Cm`:

```python
res = solve_assembly_vlm(source, velocity=50, alpha_deg=4, beta_deg=6, ...)
res.CY, res.Cl, res.Cn       # scalar accessors on AssemblyResult
res.outputs["Cn"]            # [B] differentiable tensor (any solver result)
```

---

## Atmosphere Helpers

```python
T, p, rho = isa(altitude)  # ISA standard atmosphere
a = speed_of_sound(T)
mu = dynamic_viscosity(T)
Ma, Re, rho, a = flight_conditions(V, alt, chord)
```

---

## Differentiability

Every returned quantity is a differentiable tensor. Geometry gradients flow through ordinary first-order autograd, without `create_graph` or a double backward pass. The stability derivative path finite-differences only the flow angles. Geometry gradients flow through full autograd forward passes at each perturbed angle.

---

## Validation

- VLM assembly eps-matches AeroSandbox (`tests/aero/test_asb_parity.py`)
- Lifting line cross-validated against ASB `NonlinearLiftingLine`, agreement within about 0.2%
- Stability derivatives matched against ASB `run_with_stability_derivatives` to ~1e-6

---

## See Also

- `tests/aero/`: API usage examples, one file per solver
