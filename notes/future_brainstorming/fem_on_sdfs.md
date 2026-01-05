# FEM on SDFs — Research Notes & Implementation Plan

Brainstorming session: April 2026. Goal: differentiable, batched structural FEM (and thermal) that
operates directly on TorchCAD SDF functions, without requiring a surface or volume mesh as input.
Backprop should reach all the way back to TorchCAD YAML parameters (CSG dims, neural latents, loft
params, etc.) so you can minimize compliance, max stress, tip deflection, etc. w.r.t. design params.

---

## Core Idea

Instead of meshing the geometry first, evaluate the SDF on a fixed background Cartesian hex grid
and use the SDF values to define integration weights. Two modes:

- **FCM (Finite Cell Method)** — volumetric FEM for solid/thick parts. SDF → Heaviside density
  field → scaled element stiffness.
- **TraceFEM** — surface/shell FEM for thin-walled parts (wing skin, sheet metal). SDF → Dirac
  delta weights → integration over the implicit iso-surface SDF=0. Shell geometry (normal, surface
  projector, curvature) is computed entirely from the SDF gradient.

Both share the same background grid, same basis functions, and the same assembly/solve pipeline.
They differ only in two lines: the quadrature weight formula and the strain operator.

---

## Method Family

These methods all belong to the "unfitted / immersed FEM" family. The mesh does **not** conform to
the domain boundary.

| Method | Key paper | Core trick |
|---|---|---|
| **FCM** | Parvizian, Düster, Rank — *Comp. Mech.* 2007 | Extend PDE beyond boundary with α≪1; high-order quadrature on background cells |
| **CutFEM** | Burman, Claus, Hansbo, Larson, Massing — *IJNME* 2015, DOI: `10.1002/nme.4823` | Standard poly spaces + ghost penalty stabilization; explicit cut-cell geometry |
| **TraceFEM** | Olshanskii, Reusken, Grande — *SIAM J. Numer. Anal.* 2009, DOI: `10.1137/080717602` | PDEs on implicit surfaces; volume basis functions restricted to SDF=0 |
| **Nitsche's method** | Nitsche 1971 | Weakly impose Dirichlet BCs without nodal constraints — underpins all of the above |

**For TorchCAD: FCM = volumetric parts, TraceFEM = thin-shell parts.** CutFEM proper requires
explicit cut-cell geometry — harder to differentiate through topology changes.

---

## FCM: Volumetric FEM

### Quadrature weights

```python
sdf_vals = sdf_fn(gauss_pts)  # [B, M]
alpha = torch.sigmoid(-sdf_vals / epsilon)  # [B, M]  →  1 inside, 0 outside
weights = gauss_weights * alpha  # [B, M]
```

`epsilon` controls the smearing width at the boundary (~1 voxel). Only the SDF sign matters here —
no gradient needed.

### Stiffness assembly

Standard Voigt B-matrix on background hex elements, scaled by `alpha` at each Gauss point:

```
K_elem = Σ_gauss  Bᵀ C B · dV · alpha
```

`C` is the 6×6 linear elastic constitutive tensor. For thermal: replace with scalar conductivity κ,
scalar temperature field T instead of displacement u.

### FCM vs naive SIMP

Naive SIMP uses one density per element. FCM evaluates `alpha` at each Gauss point individually,
capturing sub-element boundary geometry. This gives sharper boundaries and better stress accuracy
near surfaces without increasing grid resolution.

---

## TraceFEM: Shell FEM on Implicit Surfaces

### The surface integral trick

Convert a surface integral to a volume integral via a smooth Dirac delta:

```
∫_Γ f dS  =  ∫_Ω f · δ(φ) · |∇φ| dV
```

where `δ_ε(φ) = sigmoid(φ/ε) · sigmoid(-φ/ε) / ε` (derivative of sigmoid).

```python
phi = sdf_fn(gauss_pts)  # [B, M]
grad_phi = autograd(phi, gauss_pts)  # [B, M, 3]  — free from TorchCAD
delta = sigmoid(phi / ε) * sigmoid(-phi / ε) / ε  # [B, M]
weights = gauss_weights * delta * grad_phi.norm(dim=-1)  # [B, M]
```

Only cells in a narrow band around SDF=0 contribute. Active cell detection is identical to sparse
DMC — the octree can be reused directly.

### Surface geometry from SDF gradient

All shell geometry comes from `∇φ` — no parameterization needed:

```python
n = grad_phi / grad_phi.norm(dim=-1, keepdim=True)  # shell normal  [B, M, 3]
P = I - einsum("...i,...j", n, n)  # surface projector  [B, M, 3, 3]
```

### Tangential strain operator

Background hex basis functions `ψ_i(x)` are projected onto the tangent plane:

```python
grad_psi = hex_basis_gradients(gauss_pts)  # [M, n_dof, 3]
tang_grad_psi = einsum("...ij,...kj->...ki", P, grad_psi)  # [B, M, n_dof, 3]
```

This is the "Trace" in TraceFEM — the trace of volume basis functions on the surface.

### Shell stiffness (Kirchhoff-Love, isotropic)

```
K_mem  = Σ_gauss  (tang_grad ψ_i)ᵀ C_mem (tang_grad ψ_j) · w    # membrane (in-plane)
K_bend = Σ_gauss  (tang_grad² ψ_i)ᵀ C_bend (tang_grad² ψ_j) · w  # bending (2nd deriv)
```

### TraceFEM stabilization (essential)

Background basis functions can be nearly linearly dependent when restricted to the surface. Add a
normal gradient penalty over the active cells:

```python
normal_grad = einsum("...i,...ji", n, grad_psi)  # n · ∇ψ_i
S = h * einsum("m, mi, mj -> ij", cell_vols, normal_grad, normal_grad)
K_total = K_mem + K_bend + S
```

This is TraceFEM's analog of CutFEM's ghost penalty — prevents ill-conditioning regardless of how
the surface slices through cells.

---

## Unified Implementation

FCM and TraceFEM share one code path, differing only in:

```python
def quadrature_weights(sdf, grad_sdf_norm, gauss_w, epsilon, mode):
    if mode == "volume":  # FCM
        return gauss_w * sigmoid(-sdf / epsilon)
    elif mode == "surface":  # TraceFEM
        return gauss_w * (sigmoid(sdf / ε) * sigmoid(-sdf / ε) / ε) * grad_sdf_norm


def strain_operator(grad_psi, normal, mode):
    if mode == "volume":  # FCM — standard Voigt B-matrix
        return voigt_B(grad_psi)
    elif mode == "surface":  # TraceFEM — project onto tangent plane first
        P = I - outer(normal, normal)
        return voigt_B(einsum("ij,kjl->kil", P, grad_psi))
```

Everything else — background grid, basis functions, COO assembly, sparse solve, adjoint backward,
BCs via Nitsche — is identical.

---

## Batching

TorchCAD's SDF contract is `[B, N, 3] → [B, N]`. The background grid topology is fixed across the
batch, so the COO sparsity pattern is **shared** while only the values differ:

```python
indices  # [2, nnz]    — shared across batch
values  # [B, nnz]    — one set per batch item
```

SDF evals, weight computation, assembly, solve, and backprop all vectorize naturally over B.

---

## Load Case Specification

Simplest approach: fixed-grid coordinate system. Define BCs relative to the SDF bounding box faces:

```yaml
fem:
  grid_res: [32, 32, 32]
  material: {E: 200e9, nu: 0.3}
  boundary_conditions:
    - face: z_min
      type: fixed
    - face: z_max
      type: traction
      value: [0, 0, -1000]   # N/m²
```

Face names: `x_min`, `x_max`, `y_min`, `y_max`, `z_min`, `z_max` in the bounding box.

More expressive alternative: define BC regions as implicit SDFs themselves (composable with
TorchCAD's CSG). E.g. `fixed_region: sphere(center=[0,0,0], r=0.05)`. Nodes within the region
get the constraint applied.

For aerodynamic pressure loads on a shell: `pressure(x)` is a spatial function (from CFD or a
panel method) applied as the TraceFEM surface RHS via the Dirac delta integral.

---

## Differentiable Linear Solve

For `K u = f`, the backward uses the **adjoint / implicit function theorem**:

```
Forward:   K(θ) u = f(θ)
Backward:  λ = K(θ)ᵀ⁻¹ (∂L/∂u)      [one extra linear solve]
           ∂L/∂θ = λᵀ ∂f/∂θ - λᵀ (∂K/∂θ · u)
```

- **Dense K** (small grids ≤ 16³): `torch.linalg.solve` already implements this adjoint in its
  backward. Use directly.
- **Sparse K** (larger grids): implement a custom `torch.autograd.Function` where the backward
  calls CG once more for the adjoint solve.

See `torch-fem/src/torchfem/sparse.py:330-527` for a production-quality implementation of exactly
this pattern — this is the hardest piece and it's already done.

---

## Coupled Shell + Volume (Wing Skin + Spar)

Since both TraceFEM and FCM use **the same 3D displacement DOFs on the same background grid**,
coupling is natural:

```
K_total = K_skin (TraceFEM)  +  K_spar (FCM)  [+  K_interface if needed]
```

At cells where skin and spar overlap, stiffness contributions superimpose automatically at shared
nodes. For non-overlapping geometries joined at a boundary, add a **Nitsche interface term** —
the interface is implicitly defined as the intersection of the two SDFs, integrated with the same
Dirac delta trick.

Full aero-structural example — pressure load on skin, stress in spar, gradients to both:

```python
# Surface load (aerodynamic pressure on wing skin)
f = einsum("bm, bm, bmi -> bi", weights_surface, pressure(gauss_pts), psi)

# Monolithic solve over skin + spar
u = solve(K_skin + K_spar, f)

# Objective
compliance = einsum("bi, bi", u, f)
compliance.backward()  # ∂/∂θ_skin  AND  ∂/∂θ_spar  simultaneously
```

---

## Grid Resolution vs. SDF Evaluation Cost

A naive uniform voxel grid at 64³ costs ~2M SDF evaluations (O(N³)). For neural implicits (e.g.
the airfoil SDF net) this is expensive — comparable to or worse than just running sparse DMC and
getting a mesh. Solutions:

1. **Octree FCM** — refine only near SDF=0. Cost drops to O(N² log N). TorchCAD already has the
   octree from sparse DMC; the same active-cell set is exactly what TraceFEM needs.
2. TraceFEM is inherently narrow-band (delta ≈ 0 away from surface), so for shell problems the
   cost is already O(N²) regardless of grid resolution.

---

## Proposed API Sketch

```python
from torchcad.fem import FEMDomain, LinearElastic, BoundaryCondition

fem = FEMDomain(
    bounds=[[-1, 1], [-1, 1], [-1, 1]],
    resolution=[32, 32, 32],
    mode="volume",  # 'volume' (FCM) or 'surface' (TraceFEM)
    material=LinearElastic(E=200e9, nu=0.3),
    boundary_conditions=[
        BoundaryCondition("fixed", face="z_min"),
        BoundaryCondition("traction", face="z_max", value=[0, 0, -1e6]),
    ],
    epsilon=0.05,  # interface smearing width (fraction of cell size)
)

# cad_program is a batched TorchCAD CADProgram, params [B, ...]
result = fem.solve(cad_program.sdf_fn)  # fully differentiable

loss = result.compliance.mean()
loss.backward()  # ∂loss/∂cad_program params
```

---

## Scope

| Physics | Mode | Notes |
|---|---|---|
| Linear elasticity, solid | FCM (volume) | Core case, ~500 lines |
| Thermal diffusion | FCM (volume) | Same structure, scalar field, ~+50 lines |
| Linear elasticity, thin shell | TraceFEM (surface) | ~+300 lines on top of FCM |
| Shell + volume coupled | Both | Monolithic on shared grid |

---

## Related Repos

| Repo | What's useful |
|---|---|
| [torch-fem](https://github.com/meyer-nils/torch-fem) | PyTorch, differentiable, has shell elements, **adjoint backward already implemented** in `sparse.py:330-527`. Best starting point. |
| [jax-fem](https://github.com/deepmodeling/jax-fem) | JAX (not PyTorch), no shells. Has SIMP + clean adjoint via `jax.custom_vjp`. |
| [ngsxfem](https://github.com/ngsxfem/ngsxfem) | Reference implementation for CutFEM + TraceFEM numerics. NGSolve-based, not differentiable. Read for quadrature and stabilization details. |
| [CutFEMx](https://github.com/sclaus2/CutFEMx) | FEniCSx + CutFEM on level-set domains. Ghost penalty, cut-element quadrature. |
| [customquad](https://github.com/augustjohansson/customquad) | Runtime custom quadrature rules in FEniCSx for FCM/TraceFEM. |
| [dl4to](https://github.com/dl4to/dl4to) | PyTorch SIMP topology opt with neural nets. Shows density-field → FEM pipeline cleanly. |

---

## Full Gradient Chain

```
θ  (TorchCAD params: CSG dims / neural latents / loft params / ...)
 └→ sdf_fn(x) = φ                   [autograd through TorchCAD graph]
      ├→ sigmoid(-φ/ε)               [FCM: Heaviside → volume quadrature weights]
      └→ δ_ε(φ) · |∇φ|              [TraceFEM: Dirac delta → surface quadrature weights]
           │
           ├→ K assembly             [batched COO scatter, differentiable]
           └→ ∇φ/|∇φ| = n           [shell normal → projector P → tangential strain]
                └→ K assembly
           │
K u = f                              [adjoint backward: one extra linear solve]
 └→ u  (displacements)
      └→ compliance / von Mises / max deflection / thermal gradient / ...
           └→ loss.backward()        → ∂loss/∂θ
```

---

## Open Questions

- **Nitsche penalty parameter**: `α = C · E / h` with `C ≈ 10`. Needs to be large enough for
  stability but not so large it ill-conditions K. Auto-calibration from element size is standard.
- **Mixed shell+solid DOFs at joints**: TraceFEM on a background grid uses 3D displacement DOFs
  only (rotations are implicit in the tangential strain). This makes coupling clean but means no
  explicit rotational DOF for applying moment loads directly.
- **Octree reuse**: TorchCAD's sparse DMC octree activates exactly the cells TraceFEM needs.
  Sharing the octree would make FEM setup essentially free after a DMC pass.
- **Thin-feature resolution for FCM**: if a solid part has a feature thinner than ~2 voxels, FCM
  misses it entirely. Either increase resolution locally (octree) or switch to TraceFEM for that
  feature.
