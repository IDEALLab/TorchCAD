# AeroSandbox Simulation Methods Reference

Reference for AeroSandbox's simulation solvers, their fidelity levels, geometry handling, and PyTorch portability. Source: `/Users/taebersold/Code/AeroSandbox/`.

Relevant to both **TorchCAD** (PyTorch porting target) and **GLUE2** (MDO pipeline components).

---

## Geometry Representation

All 3D methods use the same `Wing` / `WingXSec` / `Airfoil` classes.

**Wing** = ordered list of `WingXSec` cross-sections, lofted between them.

```
WingXSec:
  xyz_le: [x, y, z]   # leading edge position (arbitrary 3D point)
  chord: float         # local chord length
  twist: float         # local twist angle (degrees)
  airfoil: Airfoil     # airfoil object (can differ per station)
```

**Airfoil** = Nx2 coordinate array (upper TE -> nose -> lower TE). Sources: NACA analytical, UIUC database, custom coords, blended between two airfoils.

All 3D methods support: variable chord (taper), arbitrary sweep, variable twist, different airfoil per spanwise station.

---

## 3D Aerodynamic Methods

### Vortex Lattice Method (VLM)

- **File**: `aerosandbox/aerodynamics/aero_3D/vortex_lattice_method.py`
- **Class**: `VortexLatticeMethod(ExplicitAnalysis)`
- **Fidelity**: Low-medium. Inviscid, linear, incompressible potential flow
- **Input geometry**: Wing params -> auto-generated panel mesh on camber surface. **No thickness** -- airfoil shape only matters via camber line
- **Output**: CL, CDi (induced only), CM, Cp per panel, stability derivatives
- **Physics**: Horseshoe vortex singularities, Biot-Savart for influence coefficients, linear system solve (Ag = b)
- **Limitations**: No viscous drag, no compressibility, no stall, linear only

### Lifting Line (Linear)

- **File**: `aerosandbox/aerodynamics/aero_3D/lifting_line.py`
- **Class**: `LiftingLine(ExplicitAnalysis)`
- **Fidelity**: Low-medium. 3D induced effects + 2D viscous data
- **Input geometry**: Wing params. Airfoil aerodynamics queried via NeuralFoil (full coords -> CL, CD, CM)
- **Output**: CL, CD_total (induced + profile), CM
- **Physics**: Lifting line for spanwise circulation, NeuralFoil for sectional aero (alpha, Re, Ma dependent). Airfoils blended 50-50 between adjacent xsecs
- **Limitations**: Linear 3D formulation

### Nonlinear Lifting Line

- **File**: `aerosandbox/aerodynamics/aero_3D/nonlinear_lifting_line.py`
- **Class**: `NonlinearLiftingLine(ImplicitAnalysis)`
- **Fidelity**: Medium. Handles stall, high-alpha, viscous effects
- **Input geometry**: Same as lifting line
- **Output**: CL, CDi, CDp (separated), CM
- **Physics**: Implicit nonlinear solve for circulation distribution. NeuralFoil for 2D data. Iterates to satisfy force balance
- **Limitations**: Requires iterative solver (CasADi/IPOPT in AeroSandbox)

### AeroBuildup (Semi-Empirical)

- **File**: `aerosandbox/aerodynamics/aero_3D/aero_buildup.py`
- **Class**: `AeroBuildup(ExplicitAnalysis)`
- **Fidelity**: Low. Workbook/handbook engineering method
- **Input geometry**: Wing params + fuselage params. NeuralFoil for 2D data. No mesh
- **Output**: CL, CD breakdown by component (parasite, induced, wave), CM
- **Physics**: Empirical corrections for AR, sweep, compressibility, Oswald efficiency. Component-based drag buildup
- **Limitations**: Correlations-based, less accurate for unusual configurations

### AVL (External)

- **File**: `aerosandbox/aerodynamics/aero_3D/avl.py`
- **Class**: `AVL(ExplicitAnalysis)`
- **Fidelity**: Same as VLM (it is a VLM)
- **Note**: Wraps Mark Drela's external AVL binary. Not portable

---

## 2D Aerodynamic Methods

### 2D Inviscid Panel Method

- **File**: `aerosandbox/aerodynamics/aero_2D/airfoil_inviscid.py`
- **Class**: `AirfoilInviscid(ImplicitAnalysis)`
- **Fidelity**: Low. Inviscid, no drag (d'Alembert's paradox)
- **Input geometry**: Airfoil coordinates (Nx2 array) -- **full shape with thickness**
- **Output**: Cp(s) pressure distribution around airfoil, CL
- **Physics**: Source + vortex panels on airfoil surface, linear system solve. Ground effect support
- **Key difference from VLM**: Models actual airfoil shape (thickness + camber), gives pressure distribution. VLM uses only camber on a 3D wing

### XFoil (External)

- **File**: `aerosandbox/aerodynamics/aero_2D/xfoil.py`
- **Fidelity**: Medium-high. Viscous-inviscid interaction
- **Input**: Airfoil coords, Re, Ma, alpha
- **Output**: Cp, Cf, CL, CD, BL params, transition location
- **Note**: Wraps external binary. Complex BL equations -- major rewrite to port

### MSES (External)

- **File**: `aerosandbox/aerodynamics/aero_2D/mses.py`
- **Fidelity**: High. Euler + integral BL, multi-element, transonic
- **Note**: External binary. Even harder than XFoil to port

---

## Structural Methods

### Tube Spar Beam

- **File**: `aerosandbox/structures/tube_spar_bending.py`
- **Class**: `TubeSparBendingStructure(ImplicitAnalysis)`
- **Fidelity**: Medium for simple beams. Euler-Bernoulli (no shear deformation)
- **Input**: Spar geometry params (diameter, thickness vs y), material E, load distribution q(y)
- **Output**: Displacement field u(y), stress sigma(y), buckling margins
- **Physics**: Solves (EI u'')'' = q(y) with cantilever BCs

No full FEM (shell/solid elements). Beam-only.

---

## Flight Dynamics

- **3D Rigid Body** (Euler angles) -- 6DOF, `dynamics/rigid_body/`
- **Point Mass** (1D, 2D, 3D) -- trajectory analysis, `dynamics/point_mass/`
- **Stability Modes** -- phugoid, short-period, dutch roll, roll subsidence, `dynamics/flight_dynamics/`

---

## Supporting Physics Libraries

Location: `aerosandbox/library/aerodynamics/`

- `viscous.py` -- skin friction, form drag, BL models
- `transonic.py` -- wave drag, transonic corrections
- `inviscid.py` -- Prandtl-Mert corrections, induced drag
- `unsteady.py` -- unsteady aero, dynamic stall
- `normal_shock_relations.py` -- compressible flow

---

## VLM vs 2D Panel Method

Both are inviscid potential flow, but solve different problems:

| Aspect | 2D Panel Method | VLM |
|--------|----------------|-----|
| Dimension | 2D (airfoil cross-section) | 3D (wing planform) |
| Thickness | Modeled (panels on surface) | Ignored (flat camber sheet) |
| Singularities | Source + vortex on airfoil surface | Horseshoe vortices on camber surface |
| Drag | None (2D inviscid = no drag) | CDi (induced drag from 3D tip vortices) |
| Cp output | Full distribution around airfoil | Per-panel on camber surface |
| BC | Flow tangent to airfoil surface | Flow tangent to camber surface |

In a combined approach (what lifting line does): VLM/lifting line gives 3D induced angle at each span station, 2D method gives sectional CL/CD at that local angle.

---

## PyTorch Portability Assessment

### Excellent (straightforward linear algebra, GPU-friendly)

| Method | Core Math | Effort |
|--------|-----------|--------|
| **VLM** | Build influence matrix A (Biot-Savart), solve Ag=b | ~500-1000 lines |
| **Lifting Line** | 1D spanwise discretization + NeuralFoil (already a NN) | ~300-500 lines |
| **2D Panel** | Build influence matrix, solve linear system | ~200-400 lines |
| **AeroBuildup** | Pure algebraic formulas | ~200 lines |
| **Tube Spar Beam** | 1D FEM/finite-diff, small linear system | ~200-300 lines |

### Moderate (needs iterative solve)

| Method | Challenge | Approach |
|--------|-----------|----------|
| **Nonlinear Lifting Line** | Fixed-point or Newton iteration | Unrolled iterations, implicit diff, or DEQ |

### Not feasible / not worth it

| Method | Reason |
|--------|--------|
| **XFoil** | Complex coupled viscous-inviscid BL equations. Use NeuralFoil as surrogate instead |
| **MSES** | Even more complex than XFoil |
| **AVL** | External binary, same physics as VLM anyway |

### Architecture notes for PyTorch port

- Use fixed panel counts for batching (or pad + mask for variable)
- Influence matrix construction is embarrassingly parallel (GPU-friendly)
- Linear solves: `torch.linalg.solve` for small systems (100-1000 panels)
- NeuralFoil is already a neural network -- trivial to integrate as a PyTorch module
- For nonlinear methods: consider implicit layers (`torch.autograd.Function`) for memory efficiency

---

## Airfoil Handling Summary

| Method | What airfoil data is used | Arbitrary shapes? |
|--------|--------------------------|-------------------|
| VLM | Camber line only | Yes, but only camber matters |
| Lifting Line | Full aero via NeuralFoil | Yes (coords -> NN) |
| Nonlinear LL | Full aero via NeuralFoil | Yes (coords -> NN) |
| AeroBuildup | Full aero via NeuralFoil | Yes (coords -> NN) |
| 2D Panel | Full coordinate geometry | Yes (direct surface) |
| XFoil | Full coordinate geometry | Yes (direct surface) |

NeuralFoil accuracy on truly unusual shapes depends on training distribution coverage.

---

## Verification Strategy: Testing PyTorch Ports Against AeroSandbox

A port is worthless without proof of correctness. For each method, the strategy is:
1. Run identical inputs through both AeroSandbox (CasADi/NumPy) and PyTorch implementation
2. Compare outputs at multiple levels (intermediates + final)
3. Also verify against analytical solutions where they exist

Tolerances: expect ~1e-6 relative error for linear methods (floating point differences only). Iterative methods may need looser tolerances (~1e-4) depending on convergence criteria.

### NeuralFoil: The Shared Dependency

NeuralFoil is a **separate pip package** (`neuralfoil>=0.3.0`). It's already a neural network.

- **Interface**: `nf.get_aero_from_kulfan_parameters(kulfan_parameters, alpha, Re, n_crit, model_size)`
- **Inputs**: 8 CST (Kulfan) coefficients per surface, alpha, Re, Ma, transition params
- **Outputs**: CL, CD, CM, Cpmin, transition locations, BL edge velocities

**For verification**: use NeuralFoil as a shared black box called by both implementations. Don't reimplement it -- just call the same package from PyTorch side. This isolates the 3D integration logic as the thing being tested.

If eventually NeuralFoil itself needs to be a pure PyTorch module (for end-to-end GPU), that's a separate porting task with its own verification.

---

### VLM Verification

**Existing AeroSandbox tests** (in `aerosandbox/aerodynamics/aero_3D/test_aero_3D/test_vortex_lattice_method.py`):
- `test_conventional()` -- conventional airplane
- `test_vanilla()` -- vanilla airplane
- `test_flat_plate()` -- flat plate wing
- `test_flat_plate_mirrored()` -- mirrored flat plate

**Verification levels:**

1. **Influence matrix A**: Given identical panel geometry, the Biot-Savart influence coefficients must match element-by-element. This is the most granular check -- if A matches, the rest follows from linear algebra.

2. **Circulation vector gamma**: After solving Ag=b, compare gamma. Should match to machine precision if A and b match.

3. **Force coefficients**: CL, CDi, CM. Compare on:
   - Flat plate at small alpha (simplest case)
   - Tapered/swept wing
   - Multi-wing configuration

4. **Stability derivatives**: dCL/dalpha, dCM/dalpha, etc. Compare via finite-difference or direct computation.

**Analytical baselines** (no AeroSandbox needed):
- Elliptic wing: CDi = CL^2 / (pi * AR) exactly
- Flat plate, high AR: CL -> 2*pi*alpha * AR/(AR+2) (Prandtl correction)
- Symmetric wing at alpha=0: CL = 0, CDi = 0 exactly

**Test matrix**: Vary AR (2, 5, 10, 20), taper ratio (0.3, 0.5, 1.0), sweep (0, 15, 30 deg), alpha (-5 to 15 deg). Run both implementations on each, compare all outputs.

---

### Lifting Line Verification

**Existing AeroSandbox tests**: `test_lifting_line.py` exists but is currently disabled.

**Verification levels:**

1. **Spanwise discretization**: Confirm identical panel geometry (control points, chord, local alpha) between implementations.

2. **NeuralFoil calls**: Log the (alpha, Re, Ma) queries sent to NeuralFoil at each span station. Must match between implementations. If queries match and NeuralFoil is shared, sectional CL/CD/CM match by definition.

3. **Induced angle distribution**: The 3D induced alpha at each station. This is the core lifting-line calculation.

4. **Integrated forces**: CL, CD_total, CM.

**Cross-validation**: Compare against VLM on the same wing at small alpha (where both should agree on CL, CDi). The lifting line additionally gives profile drag from NeuralFoil.

**Analytical baseline**: High-AR untwisted elliptic wing -- lifting line should give elliptic circulation distribution and CDi = CL^2/(pi*AR).

---

### Nonlinear Lifting Line Verification

**Existing AeroSandbox tests**: None dedicated. Used in tutorial notebooks (Flying Wing, Glider).

**Verification levels:**

1. **Low-alpha convergence**: At small alpha, nonlinear LL should converge to linear LL results. Compare against linear lifting line on a simple wing at alpha=2 deg -- should agree closely.

2. **Converged solution**: Run both implementations to convergence on same wing at alpha=12 deg (where nonlinearity matters). Compare final CL, CDi, CDp, CM.

3. **Iteration trajectory**: Log the circulation distribution at each iteration. Both should follow similar convergence paths (though not necessarily identical due to different solver internals).

**Challenge**: AeroSandbox uses CasADi/IPOPT implicit solve. PyTorch port would use fixed-point iteration or Newton. The converged answer should match even if the path differs. Use tighter convergence tolerances on both sides to ensure they agree.

**Test cases**:
- Wing at alpha=2 (linear regime, should match linear LL)
- Wing at alpha=12 (moderate nonlinearity)
- Wing at alpha=18 (near/post-stall, NeuralFoil-dependent)

---

### AeroBuildup Verification

**Existing AeroSandbox tests** (most comprehensive test suite):
- `test_basic.py` -- sanity check
- `test_wing_moment_and_derivatives.py` -- high-AR limit converges to 2D
- `test_fuselage_moment_and_derivatives.py` -- slender body theory comparison
- `test_low_ar_wings_validation/` -- experimental data (Polhamus 1966, NASA TN D-3767)
- `test_trefftz_plane_wake_continuity.py` -- agreement with VLM

**Verification levels:**

1. **Component-by-component**: AeroBuildup computes CD broken into parasite, induced, wave per component (wing, fuselage, tail). Compare each sub-calculation.

2. **Empirical corrections**: Each correction factor (Oswald efficiency, sweep factor, compressibility) should match individually. These are pure formulas -- easy to test in isolation.

3. **Integrated forces**: CL, CD, CM on full aircraft configuration.

**Analytical baselines**:
- High-AR limit: 3D results should converge to NeuralFoil 2D values (existing test does this)
- Slender body theory for fuselage moments

**Experimental baseline**: Polhamus low-AR swept wing data is already in the repo at `test_low_ar_wings_validation/data/wpd_datasets.csv`. Port should match same experimental comparison.

---

### 2D Inviscid Panel Method Verification

**Existing AeroSandbox tests** (`test_airfoil_inviscid.py`):
- `test_airfoil_with_TE_gap()` -- NACA 4408, CL ~ 1.0754 (XFoil reference)
- `test_airfoil_symmetric_NACA()` -- NACA 0012 at alpha=0, CL ~ 0
- `test_airfoil_without_TE_gap()` -- E423, CL ~ 1.9304 (XFoil reference)
- `test_airfoil_multielement()` -- multi-element with flap
- `test_airfoil_ground_effect()` -- ground effect

**Verification levels:**

1. **Influence matrix**: Source and vortex influence coefficients at each panel. Most granular check.

2. **Cp distribution**: Point-by-point Cp around the airfoil. Plot both on same axes -- should overlap exactly.

3. **Integrated CL**: Scalar comparison.

**Analytical baselines** (no AeroSandbox needed):
- Circular cylinder: Cp = 1 - 4*sin^2(theta) exactly
- Thin symmetric airfoil at small alpha: CL = 2*pi*alpha (thin airfoil theory)
- Joukowski airfoil: exact conformal mapping solution exists

**Test airfoils**: NACA 0012 (symmetric), NACA 4412 (cambered), E423 (high-lift), custom weird shape. At multiple alpha values.

---

### Tube Spar Beam Verification

**Existing AeroSandbox tests**: None dedicated. Used indirectly in aerostructural optimization.

**Verification levels:**

1. **Displacement field u(y)**: Point-by-point comparison along span.

2. **Stress field sigma(y)**: Point-by-point.

3. **Reaction forces**: At the cantilever root.

**Analytical baselines** (textbook solutions, no AeroSandbox needed):
- Uniform cantilever, point load P at tip: u(L) = PL^3/(3EI)
- Uniform cantilever, distributed load q: u(L) = qL^4/(8EI)
- Uniform cantilever, linearly varying load: known closed-form solution
- Compare stress: sigma_max = M*c/I at root

These are exact solutions. PyTorch output should match to machine precision.

**Variable property test**: Non-uniform diameter/thickness along span (no closed-form). Compare both implementations on same discretization.

---

### Recommended Test Harness Design

```
tests/
  test_vlm_vs_aerosandbox.py
  test_lifting_line_vs_aerosandbox.py
  test_nonlinear_ll_vs_aerosandbox.py
  test_aerobuildup_vs_aerosandbox.py
  test_panel2d_vs_aerosandbox.py
  test_beam_vs_aerosandbox.py
  test_analytical_baselines.py    # no AeroSandbox dependency
```

Each `*_vs_aerosandbox.py` test:
1. Constructs geometry using AeroSandbox Wing/Airfoil objects
2. Runs AeroSandbox solver, captures all outputs
3. Converts same geometry to PyTorch format
4. Runs PyTorch solver
5. Asserts `torch.allclose(pytorch_result, aerosandbox_result, atol=..., rtol=...)`

`test_analytical_baselines.py` tests the PyTorch solvers standalone against known solutions (no AeroSandbox import needed). This is the most valuable long-term -- survives even if AeroSandbox API changes.

### Tolerance Guidelines

| Method | Expected Tolerance | Why |
|--------|--------------------|-----|
| VLM | rtol=1e-6 | Same linear algebra, just float differences |
| Lifting Line | rtol=1e-5 | NeuralFoil shared, small integration differences |
| Nonlinear LL | rtol=1e-4 | Different iterative solvers, convergence path may differ |
| AeroBuildup | rtol=1e-6 | Pure formulas, should match tightly |
| 2D Panel | rtol=1e-6 | Same linear algebra |
| Tube Spar Beam | rtol=1e-6 | Same linear algebra |
| Analytical baselines | rtol=1e-3 to 1e-5 | Theory vs discretized numerical, depends on resolution |

---

## VLM Deep Dive: Source Code Analysis (Feb 2025)

Detailed analysis of AeroSandbox VLM source at `aerosandbox/aerodynamics/aero_3D/vortex_lattice_method.py` (~814 lines).

### Algorithm Pipeline (all in `run()`)

1. **Mesh generation** — `wing.mesh_thin_surface()` → quad panels with 4 corner vertices per panel
2. **Panel geometry** — Cross products of diagonals → normals + areas. Bound vortex at 0.75c, collocation at 0.25c
3. **Freestream velocity** — V∞ + ω×r (rotation from p, q, r rates) at each collocation point
4. **AIC matrix** — Call `calculate_induced_velocity_horseshoe()` with unit γ, project onto normals → NxN matrix. AIC[i,j] = influence of vortex j on collocation point i
5. **Linear solve** — `np.linalg.solve(AIC, -freestream_influences)` → circulation strengths γ. **Single solve, no iterations**
6. **Forces** — Kutta-Joukowski: F = ρ(V × l)γ per panel, sum for CL/CDi/CM

### Biot-Savart Implementation (~276 lines)

Located at `aerosandbox/aerodynamics/aero_3D/singularities/uniform_strength_horseshoe_singularities.py`.

Each horseshoe vortex = 1 bound leg + 2 semi-infinite trailing legs. Math is all cross products, dot products, norms — purely algebraic, fully vectorized via NumPy broadcasting. Uses Kaufmann vortex core regularization (`x / (x^2 + rc^2)`) to avoid singularities.

### Stability Derivatives

Currently computed via **finite differences** (ε=0.001) with loops + `copy.copy()`. A PyTorch port would replace this with autograd for exact gradients in one backward pass — huge win.

### Key Dependency

Uses `aerosandbox.numpy` — a wrapper providing NumPy/CasADi dual compatibility. The VLM itself only uses: `np.cross`, `np.linalg.solve`, `np.linalg.norm`, basic arithmetic. No CasADi-specific features.

### VLM Mesh Limitation for TorchCAD

**VLM requires a camber-line quad mesh (zero-thickness sheet from LE to TE).** This is fundamental to the theory, not an implementation choice. Horseshoe vortices are placed on a thin lifting surface — no mechanism for thickness.

This creates a hard problem for TorchCAD's SDF-based geometry: extracting a structured camber-line mesh from a general SDF field requires either (a) parametric wing definition that generates both SDF and VLM mesh, or (b) ray-marching to find upper/lower surfaces and averaging — fragile and slow. Even if you have upper/lower surface meshes from marching cubes, establishing point correspondence (which upper point maps to which lower point) requires structured spanwise/chordwise indexing that marching cubes doesn't provide.

**Conclusion: VLM is a poor fit for TorchCAD's unstructured mesh output.** A solver that accepts the full surface mesh directly would be much more natural.

---

## Alternative Solvers: Full Surface Mesh Compatibility

### The Problem

TorchCAD extracts triangle meshes from SDF fields via marching cubes. We need a solver that:
1. Takes unstructured triangle meshes directly (not camber-line quads)
2. Single linear solve (no iterative convergence)
3. Fully differentiable (PyTorch autograd compatible)
4. Can handle full 3D bodies with thickness (wings, fuselages, full aircraft)

### Winner: 3D Source-Doublet Panel Method (Morino/Dirichlet Formulation)

**This is the natural upgrade from VLM that solves all the mesh problems.**

#### How It Works

Places constant-strength source (σ) and doublet (μ) distributions on every surface panel:

1. **Source strength is known**: σ_j = n_j · V∞ (freestream component normal to panel j). Not an unknown.
2. **Doublet strength μ_j is the only unknown**, determined by Dirichlet BC: internal perturbation potential = 0.
3. **Single NxN linear solve**: [B]{μ} = {RHS}, where B_ij is doublet influence of panel j on control point i, RHS includes known source contributions.
4. For lifting bodies: **Kutta condition** at trailing edge relates upper/lower doublet strengths to wake.

#### Why It Fits TorchCAD Perfectly

| Property | VLM | 3D Panel Method |
|----------|-----|-----------------|
| **Mesh type** | Structured quads on camber line | **Unstructured triangles on full surface** |
| **Marching cubes compatible?** | No | **Yes — directly** |
| **Thickness** | Ignored | **Modeled** |
| **Non-lifting bodies** | Cannot handle | **Yes (fuselages, nacelles)** |
| **Solver** | Single linear solve | **Single linear solve** |
| **Differentiable** | Yes | **Yes** |
| **Physics** | Inviscid, incompressible | Inviscid, incompressible |
| **Output** | CL, CDi, CM | **Cp distribution on full surface**, CL, CD, CM |

#### Influence Coefficient Math

For a flat polygonal panel with constant source/doublet, the influence at field point P is a sum over panel edges using **closed-form** `atan2` and `log` terms. All differentiable — no quadrature, no branching.

#### Implementation Estimate (~600 LOC PyTorch)

```
Mesh preprocessing (normals, areas, neighbors):       ~100 lines
Influence coefficients (source + doublet, per edge):   ~200 lines
System assembly (Dirichlet BC + optional Kutta):       ~100 lines
Solve (torch.linalg.solve):                             ~5 lines
Post-processing (surface velocity, Cp, forces):        ~100 lines
Wake model (fixed flat wake for lifting bodies):        ~50 lines
```

#### Implementation Phases

**Phase 1 — Non-lifting bodies (~400 LOC):**
- Influence coefficients for constant source + doublet on triangular panels
- Dirichlet BC assembly
- `torch.linalg.solve`
- Cp from surface doublet gradient
- Test: flow over sphere (analytical: Cp = 1 - 9/4 sin²θ)

**Phase 2 — Lifting bodies (~200 additional LOC):**
- Trailing edge identification on marching-cubes mesh
- Fixed wake model (flat wake panels extending downstream)
- Kutta condition (μ_wake = μ_upper - μ_lower)
- Test: wing at angle of attack vs VLM / experimental data

**Phase 3 — Enhancements:**
- Iterative wake roll-up
- Viscous coupling via integral BL (strip theory)
- FMM acceleration if panel count > ~10,000

### Other Candidates Considered

#### Neural Surrogates (FNO, DeepONet, GNN, PointNet++)

All require **hundreds of CFD simulations as training data** — a non-starter for a general-purpose tool. Interesting as a future acceleration layer on top of the panel method (train on panel method output for ~10ms inference), but not a primary solver.

| Surrogate | Mesh from MC? | Training data needed |
|-----------|:---:|---|
| FNO | No (needs uniform grid) | 100s of CFD runs |
| DeepONet | Partial | 100s of CFD runs |
| GNN (MeshGraphNet) | **Yes** | 100s of CFD runs |
| PointNet++ | **Yes** (point cloud) | 100s of CFD runs |

GNN and PointNet++ are the most compatible with marching cubes output, but the training data barrier is too high for now.

#### Lattice Boltzmann (LBM)

Volumetric grid, iterative time-stepping (100s-1000s of steps). Not a single-solve method. Too expensive.

### Key References

**Panel Method Theory:**
- Katz & Plotkin, "Low-Speed Aerodynamics" — Chapter 10 (constant source-doublet panels)
- [SDPM Theory Manual (Dec 2024)](https://orbi.uliege.be/bitstream/2268/324280/1/qrgSDPM_120_202412.pdf) — most recent, complete formulas
- NASA TP-2995: Panel Methods — An Introduction

**Differentiable BEM Precedent:**
- [arXiv:2501.06988 (Jan 2025)](https://arxiv.org/abs/2501.06988) — Fully differentiable BEM in Julia with Zygote, proves panel methods work with reverse-mode AD

**Open Source Panel Methods (reference implementations):**
- [Apame](https://github.com/DanielCro/Apame) — C++, GPL, supports unstructured triangles
- [LovelacePM](https://github.com/pedrosecchi67/LovelacePM) — Python 3D vortex panel method
- [parabem](https://github.com/booya-at/parabem) — Python/C++ 2D/3D panel method
- [PanelAero (DLR)](https://github.com/DLR-AE/PanelAero) — VLM + Doublet Lattice Method

**No existing PyTorch/JAX 3D panel method exists.** A TorchCAD implementation would be novel.
