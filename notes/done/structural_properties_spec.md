# Sparse 2D Quadtree — Plan

## Goal

General-purpose 2D adaptive SDF evaluation on a slice plane. Given a 3D shape and a slice through it, produce a set of classified rectangular cells (inside / outside / boundary) at varying sizes via quadtree refinement. This is a standalone utility — structural section properties will consume it later.

## Why standalone

The quadtree is useful beyond structural properties (visualization, adaptive sampling, 2D area computation). Building and testing it in isolation keeps the surface area small before layering moment computations on top.

## Algorithm

1. Choose a slice plane from `axis` ('x', 'y', or 'z'). The two remaining axes form the 2D grid (u, v). For `axis='y'`, u=x, v=z.
2. Fix the slicing coordinate to the station value. All query points are 3D with that coordinate pinned.
3. Start with a coarse uniform grid (e.g., `base_res × base_res` cells).
4. Evaluate 3D SDF at cell centers → `[B, N_cells]`.
5. Lipschitz classify each cell:
   - `|sdf| > L × half_diagonal` → **resolved** (inside if sdf < 0, outside if sdf > 0)
   - Otherwise → **mixed** (near the boundary)
6. Subdivide each mixed cell into 4 children (quadtree split).
7. Repeat steps 4–6 for `levels` iterations.
8. After final level, mixed cells remain as **boundary** cells (finest resolution).

Effective finest resolution = `base_res × 2^(levels-1)`.

## Output

```python
@dataclass
class QuadtreeResult:
    """Classified cells from adaptive 2D SDF evaluation on a slice plane.

    Cells come in three categories at varying sizes:
    - inside:   fully inside the shape (hard occupancy = 1)
    - outside:  fully outside the shape (hard occupancy = 0)
    - boundary: near the surface at finest resolution (need sigmoid for soft occupancy)
    """

    # Inside cells (resolved, various sizes)
    inside_centers: Tensor  # [M_in, 2]   cell centers in (u, v)
    inside_half_sizes: Tensor  # [M_in, 2]   half-width per cell (can vary)

    # Boundary cells (finest level, uniform size)
    boundary_centers: Tensor  # [M_bnd, 2]  cell centers in (u, v)
    boundary_sdf: Tensor  # [B, M_bnd]  SDF values at centers
    boundary_half_size: float  # scalar — all boundary cells are same size

    # Metadata
    axis: str  # slicing axis
    station: float  # position along axis
    axis_u: str  # first in-plane axis name
    axis_v: str  # second in-plane axis name
```

Outside cells are not stored (they contribute nothing).

## Batching

All B batch elements share the same quadtree structure (same cell decomposition). A cell is subdivided if it is mixed for ANY batch element. This means some batch elements may have unnecessarily fine cells in regions that are resolved for them, but it avoids maintaining B separate trees.

SDF evaluation for all stations can be stacked into one call per level: query points for all stations concatenated into `[N_total, 3]`, then reshaped back per station.

## Inputs

```python
def quadtree_sdf_eval(
    shape: Shape,
    axis: str,                     # 'x', 'y', or 'z'
    station: float,                # position along axis
    bounds_min: tuple[float, ...], # 3D bounding box min (from YAML)
    bounds_max: tuple[float, ...], # 3D bounding box max (from YAML)
    base_res: int = 8,             # coarse grid resolution
    levels: int = 4,               # refinement levels
    lipschitz: float = 1.0,        # Lipschitz constant
) -> QuadtreeResult:
```

Slice bounds are derived from the 3D bounding box: for `axis='y'`, use `(x_min, x_max)` and `(z_min, z_max)`.

## File location

`torchcad/measure/quadtree.py` — self-contained, no shared code with `overlap.py` or `sparsedmc/`.

## Testing — Analytical Cases

Shapes with known cross-sections to validate the quadtree classification (area from cell sums) and later the structural properties.

### Rectangle (box cross-section)

Slice a `box(size=[w, L, h])` along y at any station within `[-L/2, L/2]`.

| Property | Analytical value |
|----------|-----------------|
| A | `w × h` |
| u_cg, v_cg | `(0, 0)` (centered box) |
| I_uu | `w × h³ / 12` |
| I_vv | `h × w³ / 12` |
| I_uv | `0` (symmetric) |
| I_1, I_2 | `max(I_uu, I_vv)`, `min(I_uu, I_vv)` |
| theta_p | `0` or `π/2` |
| r_u | `h / √12` |
| r_v | `w / √12` |

Test with non-square aspect ratio (e.g., w=2, h=0.5) so I_uu ≠ I_vv.

### Circle (sphere or cylinder cross-section)

Slice a `sphere(radius=r)` along y at y=0, or a cylinder (circle extruded along y).

| Property | Analytical value |
|----------|-----------------|
| A | `π r²` |
| u_cg, v_cg | `(0, 0)` |
| I_uu = I_vv | `π r⁴ / 4` |
| I_uv | `0` |
| I_1 = I_2 | `π r⁴ / 4` |
| r_u = r_v | `r / 2` |

### Ellipse (scaled circle)

Slice a sphere scaled by `[a, 1, b]` at y=0. Semi-axes a (in u) and b (in v).

| Property | Analytical value |
|----------|-----------------|
| A | `π a b` |
| I_uu | `π a b³ / 4` |
| I_vv | `π b a³ / 4` |
| I_uv | `0` |

### Off-center rectangle (translated box)

Box centered at `(u₀, v₀)` — tests centroid computation and parallel axis theorem.

| Property | Analytical value |
|----------|-----------------|
| u_cg | `u₀` |
| v_cg | `v₀` |
| I_uu | `w × h³ / 12` (about centroid, translation-invariant) |

### Rotated rectangle

Box rotated by angle α about the slicing axis — tests product of inertia and principal angle.

| Property | Analytical value |
|----------|-----------------|
| I_uv | `(I_vv₀ - I_uu₀) × sin(2α) / 2` where I_uu₀, I_vv₀ are unrotated |
| theta_p | `α` |
| I_1, I_2 | same as unrotated I_uu₀, I_vv₀ (rotation doesn't change principal moments) |

### Hollow rectangle (difference of two boxes)

`difference(outer_box, inner_box)` — tests non-trivial topology.

| Property | Analytical value |
|----------|-----------------|
| A | `W×H - w×h` |
| I_uu | `(W H³ - w h³) / 12` |

### I-beam (union of three rectangles)

Top flange + web + bottom flange — tests composite section with parallel axis theorem.

Known analytical I_uu via: `Σ (b_i h_i³/12 + b_i h_i d_i²)` for each rectangle.

### Annulus (hollow circle)

`difference(sphere(R), sphere(r))` sliced at y=0.

| Property | Analytical value |
|----------|-----------------|
| A | `π (R² - r²)` |
| I_uu = I_vv | `π (R⁴ - r⁴) / 4` |

---

# Structural Section Properties — Spec

## Goal

Given a TorchCAD shape (defined in YAML or code), compute cross-section structural properties at arbitrary slice planes. Batched, differentiable.

## Decisions (from design discussion)

- **Slice orientation**: `axis='y'` style — stations step along the named axis, grid lives in the two remaining axes
- **Stations**: Explicit list only, e.g., `stations=[0.0, 0.5, 1.0]`
- **Slice bounds**: Derived from the 3D meshing bounds in the YAML config (the two in-plane axes)
- **Properties computed**: Full inertia tensor — A, centroid (u_cg, v_cg), I_uu, I_vv, I_uv, principal moments (I_1, I_2), principal angle (theta_p), radii of gyration (r_u, r_v)
- **Axis naming**: Generic (u, v) with metadata fields `axis_u`, `axis_v` mapping to actual axis names
- **Sparse evaluation**: 2D quadtree (see plan above). Built and tested as a standalone utility first.
- **API**: Both standalone function (in `torchcad/measure/`) and CADProgram convenience method

## Open design question — moment accumulation strategy

Two approaches for computing moments from the quadtree:

**Option A: Accumulate during quadtree traversal.** Each resolved inside cell contributes its moments directly: area = `w × h`, and moment of inertia uses the parallel axis theorem `I_cell = (w h³/12) + (w h) d²` where d is distance from cell center to the global centroid. Challenge: centroid isn't known until all cells are classified, so this requires two passes — one to get A and centroid, one to get moments.

**Option B: Quadtree produces classified cells, then compute moments on the output.** The quadtree hands back `QuadtreeResult`. A separate function iterates over inside cells (with their varying sizes) and boundary cells (with sigmoid weights at fine resolution) to compute all moments. Same parallel axis math, but cleanly separated from the tree traversal.

Either way, the parallel axis correction `I_self = w h³/12` is needed for large resolved cells. This is NOT negligible — a cell at level 0 (coarsest) has 1/(base_res²) of the total area, and its self-moment scales as h³.

Decision deferred to implementation phase.

## API

```python
from torchcad.measure import structural_properties

props = structural_properties(
    shape,  # Shape object
    axis="y",  # step along y → grid in xz
    stations=[0.0, 0.5, 1.0],  # positions along axis
    bounds_min=(-2, -2, -2),  # 3D bounding box (from YAML)
    bounds_max=(2, 2, 2),
    base_res=8,  # coarse quadtree resolution
    levels=4,  # refinement levels
    epsilon=1e-3,  # sigmoid sharpness for boundary cells
)
```

```python
# CADProgram convenience method
prog = load_from_yaml("wing.yaml")
props = prog.structural_properties(
    axis="y",
    stations=[0.0, 0.5, 1.0],
    base_res=8,
    levels=4,
    epsilon=1e-3,
)
```

## Result

```python
@dataclass
class SectionProperties:
    A: Tensor  # [B, S] cross-section area
    u_cg: Tensor  # [B, S] centroid in u
    v_cg: Tensor  # [B, S] centroid in v
    I_uu: Tensor  # [B, S] 2nd moment about centroidal u-axis
    I_vv: Tensor  # [B, S] 2nd moment about centroidal v-axis
    I_uv: Tensor  # [B, S] product of inertia (about centroid)
    I_1: Tensor  # [B, S] max principal moment
    I_2: Tensor  # [B, S] min principal moment
    theta_p: Tensor  # [B, S] principal angle [rad]
    r_u: Tensor  # [B, S] radius of gyration about u
    r_v: Tensor  # [B, S] radius of gyration about v
    axis: str  # slicing axis name
    axis_u: str  # in-plane u axis name
    axis_v: str  # in-plane v axis name
    stations: Tensor  # [S] station positions
```

## Method

1. Build quadtree for each station (see quadtree plan above)
2. From classified cells, compute section properties:
   - A, centroid from zeroth/first moments (one pass over all cells)
   - I_uu, I_vv, I_uv from second moments (second pass, needs centroid)
   - For inside cells: use parallel axis theorem with cell self-inertia
   - For boundary cells: sigmoid-weighted point contributions at finest resolution
3. Derive principal moments, angle, radii of gyration from I_uu, I_vv, I_uv

## Stage 3 — Torsion constant J via Poisson solve (implemented)

**Status**: Implemented. Gated behind `compute_torsion=True` (default False).

**The PDE:**
```
∇²φ = -2    (inside the section)
  φ = 0     (on the boundary)
  J = 2 ∫∫ φ dA
```

φ is the Prandtl stress function — physically, the height of a pressurized membrane
stretched over the cross-section shape. Steeper slope = higher shear stress. Total
volume under the membrane ∝ J. Boundary pinned at edges (φ = 0).

**Implementation:**
1. Rasterize quadtree to uniform grid at finest level (`_rasterize_quadtree`)
2. Red-Black SOR solver with near-optimal ω (`_solve_poisson_sor`)
3. J = 2 × sum(φ × cell_area), detached from computation graph

**Performance:** ~0.1s at 64×64, ~3s at 256×256 (CPU).

**NOT differentiable.** The iterative PDE solver and hard binary rasterization do not
propagate gradients. J output is explicitly detached. Attempting to backprop through J
will raise RuntimeError. Making it differentiable would require:
1. Soft-boundary rasterization (sigmoid occupancy weights instead of hard threshold)
2. Implicit differentiation (adjoint PDE solve) via custom `torch.autograd.Function`

**Known limitation — thin features:** J accuracy for cross-sections with features
thinner than ~10 grid cells can be non-monotonic with resolution. Cause: the hard
binary rasterization (`sigmoid > 0.5` threshold) quantizes thickness to integer cell
counts. Since J ∝ h³ for thin strips, a ±1 cell error in thickness produces outsized
J error. Example: thin strip (h=0.2 in [-2,2] domain):
- 256×256 (12.8 cells → 12 cells): J error = 1.78%
- 512×512 (25.6 cells → 26 cells): J error = 9.81% (overshoots)

Fix would be soft-boundary Poisson (same work as differentiability item 1 above).
Recommended workaround: use `levels=6` (256×256) which is generally the sweet spot.

**What J unlocks (future):**
- Shear center x_sc, v_sc (elastic axis) — from the warping function, same φ
- Warping constant C_w — from the warping function

## Properties NOT computed (deferred beyond stage 3)

None currently — all planned properties are implemented or have a concrete plan.
