# Differentiable FEM on SDFs — Implementation Plan

## Context

TorchCAD needs structural analysis that operates directly on SDF-defined geometry without meshing first. Two methods on one shared background hex grid:
- **FCM** (Finite Cell Method) — volumetric FEM, SDF → sigmoid Heaviside → density-weighted stiffness
- **TraceFEM** — membrane FEM on implicit surface SDF=0, SDF → Dirac delta → surface integration

Backprop reaches TorchCAD YAML parameters through the full chain: `θ → sdf_fn → weights → K → u → loss`.

Brainstorm doc: `~/projects/TorchCAD/documentation/future_brainstorming/fem_on_sdfs.md`

## Decisions

| Decision | Choice |
|---|---|
| Location | `torchcad/fem/` subpackage |
| Packaging | Optional extra: `pip install torchcad[fem]` |
| **MVP scope** | **v1 = FCM only (Phases 0-2). v2 = TraceFEM scalar surface ops. v3 = TraceFEM membrane.** |
| Quadrature | Sigmoid smearing first, subcell decomposition later |
| Solver | GPU from start (cupy on CUDA, scipy on CPU) |
| Borrowed code | Vendor from torch-fem (MIT) + adapt; attribute all sources |
| Tensor convention | **Always `[B, ...]`** — no unbatched mode, use `B=1` for single |
| Tensor ops | **`torch.matmul`/`bmm` only** — no einsum on hot paths (4x slower measured) |
| **FCM BCs** | **Strong Dirichlet on box faces only for v1. Test geometries must touch box faces.** |
| **SDF interface** | **`prog(points)` (CADProgram is callable), not `prog.sdf_fn`** |
| **Resolution** | **Scalar int (power-of-two) matching `octree_sdf_eval` convention** |

### MVP Versioning

- **v1** (Phases 0+1+2): FCM volumetric FEM, fully validated, differentiable. Box-aligned test geometries only (body touches bounding box faces). This is the main deliverable.
- **v2** (Phase 3a): TraceFEM scalar surface integration. Laplace-Beltrami, surface area, Poisson on cut domain. Validates the surface quadrature/stabilization machinery without membrane mechanics.
- **v3** (Phase 3b): TraceFEM membrane elasticity with explicit thickness `t` and surface constitutive law. Requires `MembraneMaterial(E, nu, t)` separate from `LinearElastic`.

## What We Borrow and From Where

### torch-fem (MIT) — [github.com/meyer-nils/torch-fem](https://github.com/meyer-nils/torch-fem)

| What | Source file | How |
|---|---|---|
| `Solve` autograd.Function (adjoint backward) | `src/torchfem/sparse.py:63-160` | Vendor + extend for batched GPU |
| `sparse_solve` dispatcher (scipy/cupy/pardiso/minres/cg) | `src/torchfem/sparse.py:188-360` | Vendor + simplify |
| `CachedSolve` warm-start | `src/torchfem/sparse.py:37-60` | Vendor |
| Hexa1 shape functions `N(xi)`, `B(xi)`, Gauss points | `src/torchfem/elements.py:834-941` | Vendor + strip to pure functions |
| `IsotropicElasticity3D` stiffness tensor (Lamé → C) | `src/torchfem/materials.py:105-185` | Vendor + simplify |
| COO assembly: `glob_idx` + `k_map` + `index_add_` scatter | `src/torchfem/base.py:50-67, 281-309` | Reimplemented for batched case |
| Dirichlet BC: zero rows/cols + diagonal=1 | `src/torchfem/base.py:297-302` | Pattern reused |

### jax-fem (GPL v3) — [github.com/deepmodeling/jax-fem](https://github.com/deepmodeling/jax-fem)

**Concept only — no code copied (GPL).**

| What | Source file | How |
|---|---|---|
| Residual-based kernel (autodiff K_e from weak form) | `jax_fem/problem.py:get_laplace_kernel()` | Concept for future constitutive models |
| `set_params` → `internal_vars` per-quad density | `jax_fem/problem.py:set_params()` | Architecture pattern |
| `implicit_vjp` adjoint differentiation | `jax_fem/solver.py:935-988` | Pattern (same math as torch-fem) |
| `ad_wrapper` with `custom_vjp` | `jax_fem/solver.py:991-1021` | Inspired our `BatchedSolve` design |
| Quiet-element active-cell masking | `applications/quiet_element/example.py` | FCM density mask concept |
| Convergence rate L2/H1 error computation | `applications/convergence_rate/example.py` | Validation test pattern |

### ngsxfem (LGPL) — [github.com/ngsxfem/ngsxfem](https://github.com/ngsxfem/ngsxfem)

**Formulas + algorithm reimplementation in PyTorch.**

| What | Source file | How |
|---|---|---|
| TraceFEM bilinear form: `P(∇u)·P(∇v)` on surface | `demos/tracefem.py:101-104` | Formula reimplemented |
| Normal-gradient stabilization: `(∇u·n)(∇v·n)` over narrow band | `demos/tracefem.py:104` | Formula reimplemented |
| Stabilization parameter: `diff_cf/h + reac_cf*h` | `demos/tracefem.py:104` | Constant values |
| Nitsche penalty parameter: `λ = C·p²/h`, C≈10 | `demos/fictdom.py:125-127` | Formula |
| Ghost penalty: `γ_stab/h² · (u-u.Other)(v-v.Other)` | `demos/fictdom.py:129` | Formula, `γ=0.1` |
| Facet selection: `GetFacetsWithNeighborTypes(a=hasneg, b=hasif)` | `xfem/cutinfo.cpp:476`, `python_xfem.cpp:346` | Algorithm reimplemented |
| Simplex decomposition for cut-cell quadrature | `cutint/straightcutrule.cpp:131-196` | Future phase — algorithm reference |
| Cut point interpolation: `p = v0 + φ0/(φ0-φ1)·(v1-v0)` | `cutint/straightcutrule.cpp:50` | Future phase |
| Surface weight scaling: `w_surf = w_vol · |∇φ| / |∂_n φ|` | `cutint/straightcutrule.cpp:285-298` | Formula |

### CutFEMx (MIT) — [github.com/sclaus2/CutFEMx](https://github.com/sclaus2/CutFEMx)

**Concept + algorithm.**

| What | Source file | How |
|---|---|---|
| Ghost penalty facet selection (intersected neighbor pairs) | `cpp/cutfemx/level_set/ghost_penalty_facets.h:90-187` | Algorithm reimplemented |
| Cell classification by level-set sign at DOFs | `cpp/cutfemx/quadrature/generation.h:74-341` (via `classify_cell_domain`) | Concept |
| DOF deactivation (identity rows for exterior) | `cpp/cutfemx/fem/deactivate.h` | Pattern |
| Runtime quadrature injection pattern | `cpp/cutfemx/quadrature/generation.h:113-316` | Architecture reference |

### dl4to (Apache 2.0) — [github.com/dl4to/dl4to](https://github.com/dl4to/dl4to)

**Concept + pattern.**

| What | Source file | How |
|---|---|---|
| SIMP density weighting: `E_min + θ^p·(E-E_min)` | `dl4to/pde.py:706-711` | Formula |
| `AutogradLinearSolver` adjoint pattern | `dl4to/pde.py:19-75` | Pattern (same math as torch-fem) |
| Adjoint trick: `expr = y·(b - A_op(x,θ))` for `dL/dθ` | `dl4to/pde.py:56-75` | Pattern |
| Radial density filter (Conv3d kernel) | `dl4to/density_filters.py:131-156` | Future phase |
| Heaviside binarizer: `tanh(βη)+tanh(β(θ-η))/...` | `dl4to/density_representers.py:47-52` | Future phase |

### customquad / Algoim (LGPL) — [github.com/augustjohansson/customquad](https://github.com/augustjohansson/customquad)

**Reference for future subcell quadrature phase.**

| What | Source file | How |
|---|---|---|
| Algoim calling convention: `quadGen(phi, rect, dim, side, degree)` | `demo/algoim_utils.hpp:92-143` | Future phase reference |
| Weight scaling: physical→reference `w/=vol`, `pt=(pt-xmin)/dx` | `demo/algoim_utils.hpp:126-143` | Formula |
| Normal computation at surface quad points: `phi.grad(pt)` | `demo/algoim_utils.hpp:107-113` | Formula |
| Cell classification: cut vs inside vs outside by `phi(midpoint)` | `demo/algoim_utils.hpp:98, 148` | Concept |

All attribution also recorded in `torchcad/fem/ATTRIBUTION.md`.

## File Structure

```
torchcad/fem/
    __init__.py          # exports: FEMDomain, LinearElastic, BoundaryCondition, FEMResult
    ATTRIBUTION.md       # per-file credit for all borrowed code/concepts
    grid.py              # uniform hex grid construction
    elements.py          # vendored Hexa1 shape functions + Gauss points
    materials.py         # IsotropicElasticity3D → 6×6 Voigt C matrix
    quadrature.py        # FCM sigmoid weights + TraceFEM Dirac delta weights
    assembly.py          # batched COO stiffness assembly (shared indices, [B,nnz] values)
    solver.py            # vendored Solve autograd.Function + batched sparse solve
    boundary.py          # Dirichlet (row elimination) + face traction
    domain.py            # FEMDomain high-level API
    results.py           # FEMResult dataclass
    render.py            # PyVista hex grid + deformed mesh + stress fields
    _utils.py            # voigt_B, compute_sdf_gradient

tests/fem/
    test_grid.py                 # Phase 1
    test_elements.py             # Phase 1
    test_assembly.py             # Phase 1
    test_solver.py               # Phase 1
    test_fcm.py                  # Phase 2 (box-aligned geometries only)
    test_tracefem.py             # Phase 3a (scalar surface ops)
    test_membrane.py             # Phase 3b (vector membrane elasticity)
    test_domain.py               # Phase 4
    test_validation.py           # Phase 5a — analytical benchmarks (@pytest.mark.slow)
    test_validation_numerical.py # Phase 5a/5b — vs scikit-fem + ngsxfem (@pytest.mark.slow)
    reference/
        generate_skfem_reference.py      # pip install scikit-fem → fitted-mesh reference solutions
        generate_ngsxfem_reference.py    # pip install ngsolve xfem → TraceFEM reference solutions
        problems/                        # YAML problem specs (shared between reference + our solver)
        data/                            # stored reference .pt files (git-tracked)
```

---

## Tensor Convention

**All tensors are `[B, ...]` — no exceptions.** Single shapes use `B=1`. This matches TorchCAD's SDF contract `[B, N, 3] → [B, N]` and avoids dual-mode branching everywhere.

| Tensor | Shape | Notes |
|---|---|---|
| SDF values at Gauss pts | `[B, K, M]` | K=cells, M=8 Gauss pts |
| Quadrature weights | `[B, K, M]` | Batch-varying (SDF-dependent) |
| Element stiffness | `[B, K, 24, 24]` | 8 nodes × 3 DOFs = 24 |
| COO indices | `[2, nnz]` | Shared across batch (topology fixed) |
| COO values | `[B, nnz]` | Batch-varying |
| RHS vector | `[B, n_dof]` | |
| Solution | `[B, n_dof]` | |
| Compliance | `[B]` | Scalar per batch item |

## Performance: No Einsum on Hot Paths

Measured on CPU: `torch.einsum` is **4.3x slower** than `torch.matmul` for the B^T C B stiffness contraction (7ms vs 1.6ms for K=1000 elements). On GPU the gap typically widens.

**Rule**: Use `torch.matmul`/`torch.bmm` for all assembly and solve operations. Einsum allowed only in one-time setup or non-critical code for readability.

Key contraction patterns (matmul equivalents):
```python
# B^T C B stiffness:  instead of einsum('kmgi,gj,kmjl->kmil', B, C, B)
CB = torch.matmul(C, B_mat)  # [6,6] x [K,M,6,24] → [K,M,6,24]
k_elem = torch.matmul(
    B_mat.transpose(-2, -1), CB
)  # [K,M,24,6] x [K,M,6,24] → [K,M,24,24]

# Tangential projection:  instead of einsum('...ij,...jk->...ik', P, dN)
tang_grad = torch.matmul(P, dN_phys)  # [B,K,M,3,3] x [K,M,3,8] → [B,K,M,3,8]

# Outer product n⊗n:  instead of einsum('...i,...j->...ij', n, n)
P = torch.eye(3) - n.unsqueeze(-1) * n.unsqueeze(-2)  # [B,K,M,3,1] * [B,K,M,1,3]
```

---

## Phase 0 — Reference Data Generation (can run in parallel with Phase 1)

Generate ground-truth solutions from established FEM libraries. This defines the exact problem specs (geometry, BCs, material params) that all later phases must match. Forces us to nail down test cases upfront.

**Deliverable**: `tests/fem/reference/data/*.pt` files checked into git, plus the scripts that generated them.

### 0a. scikit-fem references (`generate_skfem_reference.py`)

```bash
pip install scikit-fem
```

Generate fitted-mesh reference solutions for FCM validation:

| Problem | Geometry | BCs | Output saved |
|---|---|---|---|
| Cube compression | 1×1×1 box | fixed z=0, traction z=1 | compliance, u at (0.5,0.5,1), σ_zz |
| Timoshenko cantilever | 10×1×1 beam | fixed x=0, tip load P at x=10 | u_tip, compliance, σ_xx at midpoint |
| Plate with hole (Kirsch) | 10×10 plate, r=1 hole | uniaxial tension | max σ_θθ at hole edge (expect 3×σ_∞) |
| Lamé cylinder | r_inner=1, r_outer=2 | internal pressure p | u_r(r) at 5 radial points |

Each script saves a `.pt` dict: `{"problem": ..., "params": {E, nu, ...}, "probe_points": [...], "values": {...}}`.

### 0b. ngsxfem references (`generate_ngsxfem_reference.py`)

```bash
pip install ngsolve xfem
```

Generate TraceFEM reference solutions:

| Problem | Geometry | Output saved |
|---|---|---|
| Surface area integration | Unit sphere SDF | integrated area (expect 4π) at res 16,32,64 |
| Laplace-Beltrami eigenvalue | Unit sphere | first eigenvalue (expect 2.0), L2 error |
| Poisson on cut domain | Circle r=0.5 in [0,1]² | u at 5 probe points, L2 error vs manufactured soln |

### 0c. Problem spec YAML

Each reference problem also gets a YAML file in `tests/fem/reference/` defining the exact geometry + BCs, so our FEM solver uses identical parameters:

```yaml
# tests/fem/reference/problems/cantilever.yaml
name: timoshenko_cantilever
geometry: {type: box, size: [10, 1, 1], center: [5, 0.5, 0.5]}
material: {E: 200.0e9, nu: 0.3}
boundary_conditions:
  - {type: fixed, face: x_min}
  - {type: traction, face: x_max, value: [0, -1.0e6, 0]}
probe_points: [[10, 0.5, 0.5]]
expected: {u_y_tip: -0.00667}  # PL³/3EI for reference
```

---

## Phase 1 — Foundation (~710 LOC)

Grid, elements, material, assembly, solver. No SDF yet — pure hex FEM.

**Deliverable**: Solve a uniform-material box under uniaxial load. Get correct displacement and compliance. Gradient flows from compliance to material E. All tests in `test_grid.py`, `test_elements.py`, `test_assembly.py`, `test_solver.py` pass.

**Exit criterion**: `python -m pytest tests/fem/test_grid.py tests/fem/test_elements.py tests/fem/test_assembly.py tests/fem/test_solver.py -v` all green.

### 1a. `grid.py` (~120 LOC)

```python
def build_hex_grid(xyz_min, xyz_max, resolution, device)
    -> (cell_coords [K,3], node_coords [N,3], cell_nodes [K,8], cell_size [3])

def build_gauss_points_world(cell_nodes, node_coords, ipoints, iweights)
    -> (gauss_pts [K,8,3], gauss_weights [K,8], detJ [K,8])
```

- Node count: `(Nx+1)(Ny+1)(Nz+1)`. Cell count: `Nx*Ny*Nz`.
- Corner ordering matches `sparsedmc/tables.py` for future octree reuse.
- For uniform grids, `J = diag(cell_size/2)`, `detJ = prod(cell_size)/8` — optimize.

### 1b. `elements.py` (~100 LOC)

Vendor from `torch-fem/src/torchfem/elements.py:834-941` (Hexa1). Strip to:

```python
HEXA1_IPOINTS: Tensor   # [8, 3] at ±1/√3
HEXA1_IWEIGHTS: Tensor  # [8] all ones

def hexa1_shape(xi: [M, 3]) -> [M, 8]        # trilinear N(xi)
def hexa1_grad_shape(xi: [M, 3]) -> [M, 3, 8] # dN/dxi
def hexa1_physical_grad(dN_ref, node_coords) -> (dN_phys [K,M,3,8], detJ [K,M])
```

### 1c. `materials.py` (~80 LOC)

Vendor from `torch-fem/src/torchfem/materials.py:105-185`. Simplify to:

```python
class LinearElastic:
    def __init__(self, E: float|Tensor, nu: float|Tensor)
    C: Tensor          # [3,3,3,3] — always [B,...] internally
    def voigt_C(self) -> Tensor  # [6,6] or [B,6,6]
```

Lamé: `λ = Eν/((1+ν)(1-2ν))`, `μ = E/(2(1+ν))`, `C = λ I⊗I + μ (I⊗I + I⊗I)_sym`.

### 1d. `_utils.py` (~80 LOC)

```python
def voigt_strain_operator(dN_phys: [K,M,3,8]) -> [K,M,6,24]   # Voigt B-matrix
def compute_sdf_gradient(sdf_fn, points, batch_size) -> (phi [B,M], grad_phi [B,M,3])
```

`compute_sdf_gradient` uses `torch.autograd.grad(phi.sum(), pts, create_graph=True)`.

### 1e. `assembly.py` (~150 LOC)

```python
def build_dof_mapping(cell_nodes [K,8], n_nodes, n_dof_per_node=3)
    -> (coo_rows [nnz], coo_cols [nnz], k_map [K*24*24])

def assemble_stiffness(k_elem [B,K,24,24], coo_rows, coo_cols, k_map, n_dof)
    -> sparse K with [B, nnz] values

def assemble_rhs(f_elem [B,K,24], cell_nodes, n_dof) -> F [B, n_dof]
```

Key pattern (from torch-fem `base.py:50-67`): precompute `(coo_rows, coo_cols, k_map)` once at grid setup. `k_map` maps flat element DOF pairs to COO positions via `torch.unique`. Values accumulated with `index_add_`.

### 1f. `solver.py` (~180 LOC)

Vendor from `torch-fem/src/torchfem/sparse.py:63-255`. Extend for batch:

```python
class BatchedSolve(torch.autograd.Function):
    """K shared [n,n] COO, F is [B, n]. Returns U [B, n]."""
    forward:  loop over B, sparse_solve each
    backward: adjoint K^T λ_b = grad_u_b per batch, grad_K = -Σ_b λ_b[row]*u_b[col]

def sparse_solve(K, b, method="auto", tol=1e-10) -> x
    # auto: cupy on CUDA, scipy on CPU
```

Adjoint pattern: forward saves `(K, U)`. Backward solves `K^T λ = ∂L/∂u`, then `∂L/∂K[i,j] = -λ[i]*u[j]` scattered at COO positions. Same math as torch-fem but batched.

### Phase 1 Tests

- `test_grid.py`: node/cell counts, positions within bounds, Gauss points inside cells
- `test_elements.py`: partition of unity `Σ N = 1`, Gauss integration of constant = reference vol
- `test_assembly.py`: 2-element bar known solution, K symmetry, gradient to K values
- `test_solver.py`: small known system, gradient flows to K and F, batched solve

---

## Phase 2 — FCM Volumetric FEM (~280 LOC)

SDF → sigmoid Heaviside → density-weighted stiffness → differentiable solve.

**Deliverable**: Given a TorchCAD SDF function (e.g. sphere), solve linear elasticity on the interior. `compliance.backward()` produces gradients w.r.t. SDF parameters (e.g. radius). All tests in `test_fcm.py` pass.

**Exit criterion**: `python -m pytest tests/fem/test_fcm.py -v` all green. Sphere compliance gradient is finite and correct sign.

### 2a. `quadrature.py` — FCM weights (~40 LOC)

```python
def fcm_weights(sdf_vals [B,K,M], gauss_w [B,K,M], epsilon, alpha_void=1e-6) -> [B,K,M]
    # w = gauss_w * (alpha_void + (1-alpha_void) * sigmoid(-phi/eps))
```

`epsilon = 1.5 * max(cell_size)` default. `alpha_void` prevents singular K for exterior elements (from dl4to SIMP pattern: `E_min + θ^p(E-E_min)`).

### 2b. `assembly.py` — FCM element stiffness (~60 LOC)

```python
def compute_fcm_element_stiffness(dN_phys, C_voigt, weights [B,K,M]) -> k_elem [B,K,24,24]
    # B_voigt = voigt_strain_operator(dN_phys)  [K,M,6,24]
    # CB = matmul(C_voigt, B_voigt)             [K,M,6,24]
    # k_unweighted = matmul(B^T, CB)            [K,M,24,24]
    # k_elem = (k_unweighted * weights[...,None,None]).sum(dim=2)  [B,K,24,24]
```

### 2c. `boundary.py` (~120 LOC)

```python
@dataclass
class BoundaryCondition:
    bc_type: Literal["fixed", "traction", "symmetry"]
    face: Literal["x_min", "x_max", "y_min", "y_max", "z_min", "z_max"]
    value: list[float] | None = None

def get_face_nodes(node_coords, xyz_min, xyz_max, face) -> node_indices
def apply_dirichlet(K, F, constrained_dofs) -> (K_mod, F_mod)  # zero rows/cols, diag=1
def apply_face_traction(F, face_cells, traction, N_face, weights) -> F_mod
```

Strong Dirichlet (row elimination) for MVP. Nitsche BCs deferred to coupled phase.

### 2d. FCM end-to-end pipeline

```python
gauss_pts = build_gauss_points_world(...)
sdf_vals = sdf_fn(gauss_pts.reshape(-1, 3)).reshape(B, K, 8)
weights = fcm_weights(sdf_vals, gauss_w, epsilon)
k_elem = compute_fcm_element_stiffness(dN_phys, C_voigt, weights)
K = assemble_stiffness(k_elem, coo_rows, coo_cols, k_map, n_dof)
K, F = apply_dirichlet(K, F, constrained_dofs)
U = BatchedSolve.apply(K, F)
compliance = (U * F).sum(dim=-1)  # [B]
```

### Phase 2 Tests (`test_fcm.py`)

**Note**: All test geometries must touch bounding box faces (strong Dirichlet limitation). No "floating sphere inside a box" until Nitsche BCs.

- Box SDF filling domain: should match Phase 1 uniform result exactly
- Cylinder spanning z_min to z_max: fixed z_min, traction z_max → tip displacement
- `d(compliance)/d(radius)` on cylinder: finite and correct sign
- Batched: B cylinders of different radii → B compliances
- Void region: near-zero stiffness outside SDF

---

## Phase 3a — TraceFEM Scalar Surface Ops (v2, ~180 LOC)

Surface integration and scalar PDEs on SDF=0. Validates the narrow-band detection, Dirac delta quadrature, tangential projection, and normal-gradient stabilization — without membrane mechanics.

**Deliverable**: Scalar Laplace-Beltrami solve on unit sphere surface. Surface area integral ≈ 4π. Poisson on cut domain converges. All tests in `test_tracefem.py` pass.

**Exit criterion**: `python -m pytest tests/fem/test_tracefem.py -v` all green. Sphere surface area within 1%. Laplace-Beltrami first eigenvalue within 5% of 2.0.

### 3a-1. Narrow-band detection

```python
from torchcad.sparsedmc import octree_sdf_eval
# Returns cells near SDF=0 — exactly the TraceFEM active set
# Note: resolution is scalar int (power-of-two), matching octree convention
```

### 3a-2. `quadrature.py` — TraceFEM weights (~40 LOC)

```python
def tracefem_weights(sdf_vals [B,K,M], grad_sdf_norms [B,K,M], gauss_w [B,K,M], epsilon)
    -> [B,K,M]
    # delta_eps = sigmoid(phi/eps) * sigmoid(-phi/eps) / eps
    # w = gauss_w * delta_eps * |∇φ|
```

### 3a-3. Surface geometry from `_utils.py`

```python
phi, grad_phi = compute_sdf_gradient(sdf_fn, gauss_pts, batch_size)
n = grad_phi / grad_phi.norm(dim=-1, keepdim=True)  # [B,K,M,3]
P = torch.eye(3) - n.unsqueeze(-1) * n.unsqueeze(-2)  # [B,K,M,3,3]  (no einsum)
```

Formulas from ngsxfem `demos/tracefem.py:101-104`.

### 3a-4. `assembly.py` — TraceFEM scalar stiffness (~80 LOC)

Scalar Laplace-Beltrami: `∫_Γ P(∇u) · P(∇v) dS + stabilization`

```python
def compute_tracefem_scalar_stiffness(
    dN_phys [K,M,3,8], P [B,K,M,3,3], weights [B,K,M],
    n [B,K,M,3], cell_size: float
) -> k_elem [B,K,8,8]   # scalar: 1 DOF per node, not 3
```

Two terms (all via `matmul`, no einsum):
1. **Surface diffusion**: `tang_grad = matmul(P, dN_phys)`, then `k = matmul(tang_grad^T, tang_grad) * w`
2. **Stabilization** (from ngsxfem): `n_grad = matmul(n, dN_phys)`, `k_stab = γ*h * matmul(n_grad^T, n_grad) * vol_w`
   - `γ ≈ 0.1`, `h = cell_size`

### Phase 3a Tests (`test_tracefem.py`)

- Normal is unit: `|n| == 1`
- Projector idempotent: `P @ P == P`, `P @ n == 0`
- Surface area integral: `Σ weights ≈ 4π` for unit sphere
- Stabilized K is invertible (condition number check)
- Laplace-Beltrami first eigenvalue on sphere ≈ 2.0
- Compare vs ngsxfem reference (Phase 0 data)

---

## Phase 3b — TraceFEM Membrane Mechanics (v3, ~150 LOC)

Vector membrane elasticity on SDF=0 with explicit thickness. Builds on Phase 3a infrastructure.

**Deliverable**: Spherical membrane under uniform pressure → `u_r ≈ pR/(2Et)`. Gradient flows to SDF params.

**Exit criterion**: `python -m pytest tests/fem/test_membrane.py -v` all green.

### 3b-1. `materials.py` — MembraneMaterial

```python
class MembraneMaterial:
    """Thin membrane with explicit thickness."""
    def __init__(self, E: float|Tensor, nu: float|Tensor, thickness: float|Tensor)
    C_membrane: Tensor   # [3,3] plane stress constitutive (NOT 3D)
```

This is a **plane stress** constitutive law (σ_33 = 0), distinct from `LinearElastic` which is full 3D. The membrane stiffness per unit area is `t * C_plane_stress`.

### 3b-2. `assembly.py` — TraceFEM membrane stiffness (~100 LOC)

```python
def compute_tracefem_membrane_stiffness(
    dN_phys [K,M,3,8], C_membrane [3,3], P [B,K,M,3,3], weights [B,K,M],
    n [B,K,M,3], cell_size: float, thickness: float
) -> k_elem [B,K,24,24]   # vector: 3 DOFs per node
```

Membrane term: project 3D displacement gradient onto tangent plane, apply plane-stress C, integrate with thickness.

### Phase 3b Tests (`test_membrane.py`)

- Spherical membrane under pressure: `u_r ≈ pR/(2Et)`
- Gradient flows to radius and thickness
- Cylindrical membrane under axial tension

---

## Phase 4 — Coupled API (~300 LOC)

**Deliverable**: Clean `FEMDomain` API wrapping Phase 2 (FCM). User can `from torchcad.fem import FEMDomain` and call `fem.solve(sdf_fn)`. YAML loading works. TraceFEM modes added in v2/v3.

**Exit criterion**: `python -m pytest tests/fem/test_domain.py -v` all green. End-to-end smoke test from plan runs without error.

### `domain.py` — FEMDomain class

```python
class FEMDomain:
    def __init__(self, bounds, resolution, material, mode, boundary_conditions, epsilon=None, ...)
    def solve(self, sdf_fn, batch_size=1, device=None) -> FEMResult
    @classmethod
    def from_yaml(cls, path) -> FEMDomain
```

- `mode='volume'` → FCM pipeline (v1)
- `mode='surface'` → TraceFEM scalar surface ops (v2, added in Phase 3a)
- `mode='membrane'` → TraceFEM membrane elasticity (v3, added in Phase 3b)
- `mode='coupled'` → `K_fcm + K_membrane` on shared grid (v3+)

### `results.py` — FEMResult dataclass

```python
@dataclass
class FEMResult:
    u: Tensor  # [B, n_dof]
    compliance: Tensor  # [B]
    von_mises: Tensor | None  # [B, K, M]
    domain: FEMDomain
    sdf_fn: Callable | None
```

### YAML Interface

Sim YAMLs are **separate files** that reference geometry via the existing `import:` + dot-notation pattern (same as `assembly_demo.yaml`).

**v1 — single body, box-face BCs:**

```yaml
# sim/cantilever_bending.yaml
name: cantilever_bending

import:
  beam: ../examples/core/yaml/box.yaml

fem:
  geometry: beam.my_box          # dot-notation ref to imported shape
  resolution: 32                 # scalar int, power-of-two
  mode: volume
  material: {E: 200e9, nu: 0.3}
  boundary_conditions:
    - {type: fixed, face: x_min}
    - {type: traction, face: x_max, value: [0, -1e6, 0]}

output:
  compliance: fem.compliance
  tip_u: {fem.displacement: [10, 0.5, 0.5]}   # probe point
  stress: fem.von_mises                         # full field
```

**Future (v3+) — multi-body, per-body material + mode:**

```yaml
# sim/wing_structure.yaml
name: wing_aerostructural

import:
  wing: wing_skin.yaml
  spar: spar.yaml

fem:
  resolution: 32
  bodies:
    skin:
      geometry: wing.skin
      mode: membrane
      material: {E: 72e9, nu: 0.33, t: 0.002}
    spar:
      geometry: spar.box
      mode: volume
      material: {E: 72e9, nu: 0.33}
  boundary_conditions:
    - {type: fixed, body: spar, face: z_min}
    - {type: pressure, body: skin, surface: true, value: 1e4}

output:
  compliance: fem.compliance
  spar_stress: fem.von_mises
  skin_displacement: fem.displacement
```

**Design notes:**
- v1 uses `fem.geometry:` (single body). Multi-body uses `fem.bodies:` (named dict). Loader detects which.
- `output:` uses `fem.*` dot notation for FEM results, matching assembly pattern.
- BC format designed to extend: `face:` for box-face BCs now, `surface:` / `region:` keywords reserved for future Nitsche/SDF-region BCs.
- Output types: scalar metrics (`compliance`), probe points (`{fem.displacement: [x,y,z]}`), full fields (`fem.von_mises`). All planned, implemented incrementally.

---

## Phase 5 — Validation (~500 LOC)

Two tiers: analytical benchmarks + numerical comparison against mature FEM libraries.

**Deliverable**: All analytical benchmarks pass within tolerance. Numerical comparison against Phase 0 reference data passes. Convergence rate verified.

**Exit criterion**: `python -m pytest tests/fem/test_validation.py tests/fem/test_validation_numerical.py -v` all green.

### 5a. Analytical Benchmarks (`test_validation.py`, `@pytest.mark.slow`)

| Benchmark | Method | Reference | Target |
|---|---|---|---|
| Timoshenko cantilever | FCM | `u_tip = PL³/3EI` | < 5% error at res=32 |
| Lamé thick cylinder | FCM | `u_r(r)` exact | < 5% error |
| Sphere surface area | TraceFEM weights | `4π` | < 1% error |
| Sphere membrane pressure | TraceFEM | `u_r = pR/2Et` | < 10% error |
| Convergence rate | FCM | O(h¹) sigmoid | Verify rate |
| Gradient correctness | FCM + TraceFEM | Finite difference | < 1e-3 relative |

### 5b. Numerical Comparison (`test_validation_numerical.py`, `@pytest.mark.slow`)

Compare against external FEM solvers on identical problems. Reference solutions pre-generated and stored in `tests/fem/reference/data/`.

**Important**: Use `pip install` production packages for benchmarking, NOT cloned source repos. The source file paths in the attribution section are for understanding what we borrowed during development.

**vs scikit-fem** (`pip install scikit-fem`, primary FCM baseline — 614 stars, JOSS paper, pure Python):
- Timoshenko cantilever: fitted hex mesh → compliance, tip displacement, stress at midpoint
- Plate with hole (Kirsch): fitted mesh vs FCM, compare max stress at hole edge
- Lamé cylinder: fitted mesh, compare radial displacement profile
- 3D cube compression: simplest sanity check

```python
# tests/fem/reference/generate_skfem_reference.py
# Requires: pip install scikit-fem
import skfem
# ... solve on fitted mesh, save u, compliance, stress at probe points to .pt
```

**vs ngsxfem** (`pip install ngsolve xfem`, TraceFEM gold standard):
- Laplace-Beltrami on sphere: eigenvalue convergence, compare L2 error at multiple resolutions
- Poisson on cut domain (circle): convergence rate comparison
- Surface area integration accuracy at multiple resolutions

```python
# tests/fem/reference/generate_ngsxfem_reference.py
# Requires: pip install ngsolve xfem
from ngsolve import *
from xfem import *
# ... solve TraceFEM problems, export solution at probe points to .pt
```

**Test structure**:
```python
class TestVsSkfem:
    """Compare FCM results against scikit-fem fitted mesh solutions."""

    def test_cantilever_compliance():
        ref = torch.load("tests/fem/reference/data/skfem_cantilever.pt")
        result = fem.solve(box_sdf, batch_size=1)
        assert abs(result.compliance - ref["compliance"]) / ref["compliance"] < 0.05


class TestVsNgsxfem:
    """Compare TraceFEM results against ngsxfem reference."""

    def test_laplace_beltrami_eigenvalue():
        ref = torch.load("tests/fem/reference/data/ngsxfem_sphere_laplacian.pt")
        # compare eigenvalue and L2 error
```

---

## Phase 6 — Visualization (~200 LOC)

`torchcad/fem/render.py` following existing `torchcad/render/` package patterns:

```python
def render_hex_grid(node_coords, cell_nodes, scalar_field=None, ...)  # pv.UnstructuredGrid
def render_deformed(result, scale=1.0, field="u_mag", ...)           # warp_by_vector
def render_boundary_conditions(domain, ...)                          # arrows + cones
def render_surface_tracefem(result, field="u_mag", ...)              # isosurface extraction
```

All return `plotter` for chaining, matching the existing pattern.

---

## Phase 7 — Packaging

`pyproject.toml` additions:
```toml
fem = ["scipy>=1.10", "torchcad[meshing]"]
fem-gpu = ["torchcad[fem]", "cupy-cuda12x"]
all = ["torchcad[meshing,graph,dev,fem]"]
```

---

## Dependency Graph

```
v1 (FCM MVP):
  Phase 0  (References)        ← independent, parallel with Phase 1
  Phase 1  (Foundation)        ← no TorchCAD deps, pure PyTorch
  Phase 2  (FCM)               ← Phase 1
  Phase 4  (API)               ← Phase 2
  Phase 5a (FCM Validation)    ← Phase 0 + Phase 4

v2 (TraceFEM scalar):
  Phase 3a (Surface ops)       ← Phase 1 + sparsedmc.octree_sdf_eval

v3 (TraceFEM membrane):
  Phase 3b (Membrane)          ← Phase 3a
  Phase 5b (TraceFEM Validation) ← Phase 0 + Phase 3b

Any time:
  Phase 6  (Viz)               ← Phase 4 + PyVista
  Phase 7  (Packaging)         ← any time
```

**v1 is the main deliverable.** Phases 0 and 1 run in parallel. v2 and v3 follow after v1 ships.

## Total: ~2,700 LOC across 13 source files + 9 test files + 2 reference generators

## Verification

After each phase, run:
```bash
cd ~/projects/TorchCAD
python -m pytest tests/fem/ -v                   # unit tests
python -m pytest tests/fem/ -v -m slow           # + validation benchmarks (needs GPU)
```

End-to-end smoke test (after Phase 2, using box-aligned geometry):
```python
from torchcad.fem import FEMDomain, LinearElastic, BoundaryCondition
from torchcad import CADProgram

# Use a cylinder that spans z_min to z_max (touches both faces)
prog = CADProgram.load_from_yaml("examples/core/yaml/cylinder.yaml")
sdf_fn = prog  # CADProgram is callable: prog(points) -> SDF values

fem = FEMDomain(
    bounds=((-2, 2), (-2, 2), (-2, 2)),
    resolution=16,  # scalar int, power-of-two
    material=LinearElastic(E=200e9, nu=0.3),
    mode="volume",
    boundary_conditions=[
        BoundaryCondition("fixed", face="z_min"),
        BoundaryCondition("traction", face="z_max", value=[0, 0, -1e6]),
    ],
)
result = fem.solve(sdf_fn, batch_size=1)
print(f"compliance = {result.compliance.item():.6e}")
result.compliance.backward()
```
