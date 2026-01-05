# 3D Panel Method Solver for TorchCAD

Differentiable aerodynamic solver that takes surface meshes directly from TorchCAD's marching cubes output. Target application: fixed-wing UAVs at low speed (~150 km/h, Mach ~0.12).

---

## Why Panel Method (Not VLM)

VLM requires a **camber-line quad mesh** (zero-thickness sheet from LE to TE). This is fundamental to VLM theory — horseshoe vortices on a thin lifting surface. Extracting a structured camber mesh from TorchCAD's SDF-based geometry is hard:
- Marching cubes gives unstructured triangles with no "upper" vs "lower" or "spanwise" vs "chordwise" structure
- Establishing point correspondence between upper/lower surfaces to compute the midline requires re-imposing parametric structure
- You'd be going parametric → SDF → marching cubes → re-extract structure → camber — fighting the representation

The **3D panel method (source-doublet, Morino/Dirichlet formulation)** solves this by taking the **full closed surface mesh directly**:
- Unstructured triangles from marching cubes work as-is
- Models the actual surface with thickness
- Handles full aircraft (wings + fuselage + tail + nacelles) in one solve
- Same physics level as VLM (inviscid, incompressible) but with thickness effects and full-body capability

---

## Method Overview

### Formulation (Morino/Dirichlet)

Places constant-strength source (σ) and doublet (μ) on every surface panel:

1. **Source strength is known a priori**: σ_j = n_j · V∞ (freestream normal to panel). Not an unknown.
2. **Doublet strength μ_j is the only unknown**, determined by Dirichlet BC: internal perturbation potential = 0.
3. **Single NxN linear solve**: [B]{μ} = {RHS}, where B_ij is doublet influence of panel j on control point i, RHS includes known source contributions.
4. For lifting bodies: **Kutta condition** at trailing edge relates upper/lower doublet strengths to wake doublet.

### Influence Coefficient Math

For a flat triangular panel with constant source/doublet, the influence at field point P is computed as a **sum over panel edges** using closed-form `atan2` and `log` terms (Hess-Smith formulas). All operations are differentiable — no quadrature, no branching.

### What It Gives You

| Quantity | Accuracy | Notes |
|---|---|---|
| **Cp distribution** | Good | On every panel of the full aircraft surface |
| **CL (lift)** | Good | Pre-stall, attached flow |
| **CM (pitching moment)** | Good | Pressure-dominated |
| **Stability derivatives** | Good | dCL/dα, dCM/dα via autograd |
| **Induced drag (CDi)** | Reasonable | Wake model dependent |
| **Interference effects** | Yes | Wing-fuselage, tail-in-downwash fall out naturally |
| **Viscous/friction drag** | Zero | Must add separately (see Phase 2) |
| **Separation drag** | Missing | Needs BL coupling or CFD |
| **Stall prediction** | No | Inviscid limitation |

For a UAV at 150 km/h (Mach ~0.12) at moderate alpha, flow is mostly attached. Total drag ≈ CDi (panel method) + CDf (boundary layer estimate). Good enough for design comparison and gradient-based optimization.

---

## Solver Pipeline

```
SDF → marching cubes → panel method (Cp, CL, CM, CDi) → strip BL (Cf, CD_friction)
         triangle mesh      single linear solve              1D ODE integration
```

All differentiable. All surface-only. No volume mesh anywhere.

---

## Implementation Plan

### Phase 1: Non-Lifting Bodies (~400 LOC)

Core panel method on closed triangle meshes without wake/Kutta condition.

**What to build:**
- Mesh preprocessing: compute panel normals, areas, centroids from triangle vertices
- Influence coefficients: constant source + constant doublet on triangular panels (edge-by-edge formulas using atan2 + log)
- System assembly: Dirichlet BC → NxN matrix
- Solve: `torch.linalg.solve(B, rhs)`
- Post-processing: surface velocity from doublet gradient (finite differences between neighboring panels), Cp from Bernoulli, force integration

**Validation:**
- Sphere in uniform flow: Cp = 1 - 9/4 sin²θ (exact analytical solution)
- Ellipsoid: closed-form solution (Lamb 1932)
- Cross-check against MachLine on same meshes

### Phase 2: Lifting Bodies (~200 additional LOC)

Add wake model and Kutta condition for wings/tails.

**What to build:**
- Trailing edge identification (user-defined in YAML, see below)
- Fixed wake model: flat wake panels extending downstream from TE
- Kutta condition: μ_wake = μ_upper - μ_lower at trailing edge
- Modify system assembly to include wake panel contributions

**Trailing edge detection — three options:**

Option A (recommended for v1): **User-defined in YAML.** The user marks which edges are trailing edges as part of the aero problem definition:
```yaml
aero:
  trailing_edge:
    - surface: wing
      location: {x_rule: "max_x_per_spanwise_station"}
```

Option B: **Geometric heuristic.** Detect mesh edges where the dihedral angle between adjacent triangles is very sharp (near 0°). Thin trailing edges produce near-zero angles. Essentially "find sharp creases in the mesh."

Option C: **SDF gradient.** At the TE, SDF gradient direction flips rapidly (opposing normals). Detect TE in SDF field before meshing, map to nearest mesh edges.

**Validation:**
- Rectangular NACA 0012 wing vs MachLine
- Compare CL, CDi, Cp against VLM at small alpha (should agree closely for thin wings)
- Compare against experimental data if available

### Phase 3: Boundary Layer / Viscous Drag (~200 LOC)

Strip-theory integral BL method using Cp output from Phase 2.

**How it works:**
1. Panel method gives Cp on every panel
2. Cp → edge velocity: V_e/V∞ = sqrt(1 - Cp)
3. Slice wing at span stations, extract chordwise Cp/V_e distribution per strip
4. Integrate Thwaites' method (laminar BL) along each strip — one ODE
5. Detect transition (Michel's criterion or e^N method)
6. Switch to Head's method (turbulent BL) — another ODE
7. Get Cf at every point, integrate for total friction drag

**All differentiable:** Thwaites is a simple integral, Head is a simple ODE, both smooth algebraic operations.

**Validation:**
- Flat plate: Cf = 1.328/√Re (laminar) or 0.074/Re^0.2 (turbulent) — exact
- Compare total CD against flat-plate + form factor estimates
- Compare against SU2 RANS on a simple wing (one-time volume mesh for reference)

### Phase 4: Future Enhancements

- Iterative wake roll-up (improves CDi accuracy)
- Compressibility corrections (Prandtl-Glauert, Karman-Tsien) for higher Mach
- FMM acceleration if panel count > ~10,000
- Neural surrogate: train GNN/PointNet++ on panel method results for ~10ms inference

---

## Batched Evaluation

`torch.linalg.solve` supports batched solves: A of shape [B, N, N], b of shape [B, N].

**Requirement:** all B meshes must have the same panel count N (pad + mask if different).

**Memory budget (float32):**

| Panels (N) | Per geometry | Batch of 256 |
|---|---|---|
| 1,000 | 4 MB | 1 GB |
| 3,000 | 36 MB | 9 GB |
| 5,000 | 100 MB | 25 GB |
| 10,000 | 400 MB | 102 GB |

256 geometries at 3,000 panels = ~9 GB → fits on a single A100.

Influence matrix construction is embarrassingly parallel (each of N² panel pairs is independent). The full pipeline — batched marching cubes → batched panel method → batched forces — is differentiable end-to-end.

---

## What Moments and Stability Actually Depend On

**Pressure forces (from panel method) dominate:**
- Pitching moment (CM)
- Yaw moment, roll moment
- Stability derivatives (dCM/dα, dCL/dα, etc.)
- Center of pressure, neutral point, static margin

**Friction forces (from BL) are mostly a drag correction:**
- Friction is tangential, roughly uniform, nearly symmetric between upper/lower surfaces
- Net moment contribution largely cancels out
- Important for total drag (CD) but not for stability analysis

**Implication:** Phase 1+2 (panel method alone) is sufficient for stability analysis and control surface sizing. Phase 3 (BL) mainly improves total drag estimation.

---

## Benchmarking References

### Primary: MachLine (USU AeroLab)

- **Repository**: [github.com/usuaero/MachLine](https://github.com/usuaero/MachLine)
- **Formulation**: Dirichlet source-doublet on unstructured triangular panels — **exact same formulation**
- Fortran core + Python scripting, MIT license
- Reads STL/VTK, outputs Cp on every panel
- Peer-reviewed: Journal of Aircraft (2024)
- Actively maintained (Feb 2025, US Air Force funded)
- Same author has **python-panel-method-starter** — pure Python teaching implementation (MIT), ideal for comparing influence coefficient math line-by-line

### Secondary

| Tool | Use For | Notes |
|---|---|---|
| **parabem** | Python API validation | C++ + pybind11, Dirichlet S-D on tri panels, GPL-3.0 |
| **SDPM (ULiege)** | Theory reference | Morino formulation, tri+quad, theory manual (Dec 2024), Apache 2.0 |
| **Bempp-cl** | BIE math validation | `pip install bempp-cl`, same Laplace BIE on tri meshes, MIT |
| **KatzPlotkinPy** | Formula verification | Python ports of textbook programs |

### Validation Test Cases

| Test | Reference | What It Tests |
|---|---|---|
| **Sphere** | Cp = 1 - 9/4 sin²θ (exact) | Basic correctness, no Kutta |
| **Ellipsoid** | Lamb (1932) closed-form | Non-uniform panels, curvature |
| **Rectangular wing** | MachLine output | Kutta condition, wake, CL |
| **Flat plate BL** | Cf = 1.328/√Re (exact) | Phase 3 BL integration |

---

## Key References

### Theory
- Katz & Plotkin, "Low-Speed Aerodynamics" — Chapter 10 (constant source-doublet panels)
- [SDPM Theory Manual (Dec 2024)](https://orbi.uliege.be/bitstream/2268/324280/1/qrgSDPM_120_202412.pdf) — complete formulas for source-doublet on tri/quad panels
- NASA TP-2995: Panel Methods — An Introduction

### Differentiability Precedent
- [arXiv:2501.06988 (Jan 2025)](https://arxiv.org/abs/2501.06988) — Fully differentiable BEM in Julia with reverse-mode AD. Proves panel methods work with autograd.

### Open Source Implementations
- [MachLine](https://github.com/usuaero/MachLine) — Fortran, MIT, unstructured tri, Dirichlet S-D
- [python-panel-method-starter](https://github.com/corygoates/python-panel-method-starter) — Pure Python, MIT, same author as MachLine
- [parabem](https://github.com/booya-at/parabem) — C++/Python, GPL-3.0, Dirichlet S-D on tri panels
- [Apame](https://github.com/DanielCro/Apame) — C++, GPL, S-D on quad panels
- [PanelAero (DLR)](https://github.com/DLR-AE/PanelAero) — Python, BSD-3, VLM + DLM (not S-D, but good reference)

### No existing PyTorch/JAX 3D panel method exists. A TorchCAD implementation would be novel.
