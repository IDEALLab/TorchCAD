# TorchCAD Assembly System — Implementation Plan

## Context

TorchCAD currently defines geometry in single YAML files via `CADProgram`. Multi-component assemblies (e.g., aircraft with fuselage + wing + internals) are coordinated in ad-hoc Python code (see GLUE2's `forward.py`). This plan adds a declarative assembly layer: load multiple component YAMLs, apply transforms, combine via CSG, evaluate SDF-based constraints and raw objectives — all with session-scoped caching to avoid redundant mesh/sample computation.

**Design choice (Option C from discussion):** YAML declares components + constraints + objectives. Python controls execution via a session context with explicit caching. Physics constraints (lift, aero) stay in Python.

**Objectives return raw values** (volume in m³, surface area in m²). Python decides what to minimize/maximize.

## Files Overview

| Action | File | Purpose |
|--------|------|---------|
| **Create** | `torchcad/assembly.py` | `CADAssembly`, `AssemblySession`, bounds/resolution helpers |
| **Create** | `torchcad/constraints.py` | Constraint type registry + dispatch (no concrete types yet) |
| **Create** | `torchcad/objectives.py` | Objective type registry + dispatch (no concrete types yet) |
| **Modify** | `torchcad/__init__.py` | Export `CADAssembly` |
| **Create** | `tests/core/test_assembly.py` | Tests for all phases |
| **Create** | `examples/core/yaml/assembly_two_boxes.yaml` | Simple test assembly |
| **Create** | `examples/core/yaml/assembly_csg.yaml` | CSG test assembly |

Existing files referenced but not modified:
- `torchcad/program.py` — `CADProgram` (components are instances of this)
- `torchcad/loader.py` — `load_yaml`, `substitute_params`, `_extract_binding_params`, `_eval_binding_derived`
- `torchcad/core.py` — `Shape` class
- `torchcad/mesh.py` — `sdf_to_mesh`, `MeshResult`
- `torchcad/mesh_metrics.py` — `_compute_volume_from_mesh`, `_compute_surface_area_from_mesh`
- `torchcad/stdlib/operations.py` — `translate`, `rotate`, `union`, `intersection`, `difference`, `smooth_union`, `smooth_intersection`, `smooth_difference`
- `torchcad/utils/utils.py` — `tensorify_shape_def`

---

## Phase 1: CADAssembly class + YAML loader

### Assembly YAML format

```yaml
name: two_box_assembly

params:
  gap: 3.0

components:
  big_box:
    file: box_big.yaml          # relative to assembly YAML
    params: { size_x: 4.0 }     # override component defaults
  small_box:
    file: box_small.yaml
    transform:
      translate: [0, "$gap", 0]
      rotate: { axis: z, angle: 15 }  # applied BEFORE translate

bindings:                        # route assembly-level bind() calls to components
  fuselage_vae:
    component: big_box
    binding: fuselage_vae        # must exist in big_box.yaml's bindings section

constraints: { ... }            # Phase 4
objectives: { ... }             # Phase 5

output: [big_box, small_box]    # which components/ops to mesh by default
```

### CADAssembly class (`torchcad/assembly.py`)

```python
class CADAssembly:
    def __init__(self, config, params, yaml_path=None, device=None)

    @classmethod
    def load(cls, path, device=None) -> CADAssembly

    def with_params(self, **overrides) -> CADAssembly     # new assembly with updated params
    def bind(self, **tensors) -> CADAssembly               # route bindings to components

    @property
    def components(self) -> Dict[str, CADProgram]          # access component programs
    @property
    def output_names(self) -> List[str]

    def sdf(self, name) -> Shape                           # transformed SDF for component or op
    def bounds_for(self, name) -> Tuple                    # (xyz_min, xyz_max) for meshing
    def resolution_for(self, name) -> int                  # resolution for meshing
    def mesh(self, backend) -> Dict[str, MeshResult]       # mesh output components/ops
    def session(self, backend="skimage", ...) -> AssemblySession
```

Key behaviors:
- `load()` reads assembly YAML, loads each component via `CADProgram.load_from_yaml(yaml_dir / file)`
- Component `params:` overrides are applied via `prog.with_params(**overrides)` after `substitute_params` resolves `$assembly_param` references
- `bind()` looks up assembly `bindings:` to route tensors to the correct component's `with_bindings()`
- `sdf(name)` builds component shape, then wraps with `operations.rotate` + `operations.translate` from the transform spec
- Transform order: rotate first, then translate (YAML dict order is irrelevant — always rotate then translate)
- `with_params()` and `bind()` return new instances (immutable pattern, matching CADProgram)
- **Do NOT substitute params on `file:` field** (avoids the `/` as division operator gotcha)

### Batch size handling — STRICT

All components must have **identical** batch sizes after `bind()`. No silent broadcasting.
- `bind()` validates: all components end up with the same `batch_size`. If component A has B=4 and component B has B=8 after binding, raise `ValueError` with both names and sizes.
- `samples()` returns `[B, N, 3]` — B must match the assembly's batch size.

### Validation

At load time, validate:
- All component `file:` paths exist
- Binding routes reference valid components and valid component binding names
- `output:` names exist in `components:` or `ops:`
- `$param` references in transforms/param overrides resolve
- No name collision between `components:` and `ops:` keys

### Test example: `assembly_two_boxes.yaml`

Two simple box components (one translated by `$gap`). No bindings, no constraints. Tests loading, param override, transform, meshing.

---

## Phase 2: Assembly-level CSG (`ops:` section)

### YAML syntax

```yaml
ops:
  fuse_with_spar:
    type: union
    shapes: [fuselage, spar]

  blended:
    type: smooth_union
    shapes: [fuselage, spar]
    k: 5.0

  # Chaining — ops can reference other ops or components
  final:
    type: union
    shapes: [fuse_with_spar, wing]

output: [fuselage, wing, final]  # mix components and ops
```

Supported types: `union`, `intersection`, `difference`, `smooth_union`, `smooth_intersection`, `smooth_difference` — same names as `CADProgram` shape types, dispatching to existing `operations.*` functions.

`shapes:` can reference `components:` names or other `ops:` names (full composability). Assembly ops can be used anywhere components can: `output:`, constraints, objectives, and as inputs to other assembly ops.

### Build path

Recursive resolution with memoization (same pattern as `CADProgram._build_single_shape`):

```python
def _build_assembly_op(self, name: str) -> Shape:
    if name in self._op_cache:
        return self._op_cache[name]
    spec = self._ops_config[name]
    operands = [self._resolve_name(n) for n in spec["shapes"]]
    result = _dispatch_op(spec["type"], operands, spec.get("k", 0.0))
    self._op_cache[name] = result
    return result


def _resolve_name(self, name: str) -> Shape:
    if name in self._op_cache:
        return self._op_cache[name]
    if name in self._ops_config:
        return self._build_assembly_op(name)
    if name in self._components:
        return self.sdf(name)  # transformed component shape
    raise ValueError(f"'{name}' not found in components or ops")
```

Cycle detection via `_building: Set[str]` — checked before recursion, cleared after.

### Bounding boxes for ops

Auto-computed from operand bounds:

| Op type | Bound rule |
|---|---|
| `union` / `smooth_union` | Element-wise min of mins, max of maxes (outer AABB) |
| `intersection` / `smooth_intersection` | Element-wise max of mins, min of maxes (inner AABB) |
| `difference` / `smooth_difference` | First operand's bounds |

For component bounds with transforms: transform the 8 AABB corners by rotate+translate, take element-wise min/max of the transformed corners. This gives a conservative (axis-aligned) outer bound for rotated components.

Resolution for ops: `mesh.resolution` from assembly YAML, defaulting to `max(component resolutions)`.

```yaml
mesh:
  resolution: 256    # used for ops; components use their own YAML resolution
```

### Validation

- `type` must be in the 6 supported op types
- `shapes` must be a list of >= 2 names
- All names in `shapes` must resolve to `components:` or `ops:` keys
- No name collision between `components:` and `ops:`
- Cycle detection (DFS traversal)
- `smooth_*` types require `k > 0`

### Test example: `assembly_csg.yaml`

Two overlapping boxes. `ops:` with `union`, `intersection`, `difference`. Verify SDF values at known points match manual `operations.union(a, b)`.

---

## Phase 3: AssemblySession with caching

### AssemblySession class (in `torchcad/assembly.py`)

```python
class AssemblySession:
    def __init__(self, assembly, backend, mesh_resolution=None)
    def __enter__(self) -> self
    def __exit__(self, ...) -> clear all caches

    def sdf(self, name) -> Shape              # cached transformed SDF or op SDF
    def mesh(self, name) -> MeshResult        # cached mesh
    def samples(self, name, n=5000) -> Tensor # cached surface samples [B, N, 3]

    @property
    def meshes(self) -> Dict[str, MeshResult] # mesh all output components/ops

    def eval_constraints(self) -> Dict[str, Tensor]   # Phase 4
    def eval_objectives(self) -> Dict[str, Tensor]    # Phase 5
```

### Caching strategy

```
_shapes:  Dict[str, Shape]                # name -> transformed Shape (cheap)
_meshes:  Dict[str, MeshResult]           # name -> MeshResult (expensive, cached)
_samples: Dict[Tuple[str,int], Tensor]    # (name, n) -> [B, N, 3] (derived from mesh)
```

- `sdf()` always available (just wraps component shape + transform, or builds op)
- `mesh()` calls `sdf(name).get_mesh(bounds, resolution, backend)` once, caches
- `samples()` calls `mesh()` (cached), then samples N vertices uniformly per batch element
- Multiple constraints referencing the same component share cached mesh/samples
- Caches cleared on `__exit__` (each optimization step gets fresh session)

### Meshing approach

**Components:** meshed in component-local coords using component's own `xyz_min/xyz_max/resolution`, then assembly transform (rotate+translate) applied to mesh vertices afterward.

**Ops:** meshed in world coords using auto-computed bounds + assembly resolution (from `mesh.resolution`).

For SDF evaluation in constraints, the transformed SDF is used (world-space points query the translated/rotated SDF).

### Surface sampling

Start simple: sample mesh vertices uniformly (random permutation). If constraint accuracy is a problem later, upgrade to face-area-weighted sampling. Vertex sampling is fine for initial version since marching cubes produces roughly uniform meshes.

---

## Phase 4: Constraint infrastructure

### New file: `torchcad/constraints.py`

**Registry + dispatch only.** No concrete constraint types implemented yet — those will be added later as separate work items.

```python
CONSTRAINT_REGISTRY: Dict[str, Callable[[AssemblySession, dict], Tensor]] = {}


def register_constraint(name: str):
    """Decorator to register a constraint evaluator."""

    def decorator(fn):
        CONSTRAINT_REGISTRY[name] = fn
        return fn

    return decorator
```

Each evaluator signature: `(session: AssemblySession, spec: dict) -> Tensor [B]`

### YAML schema (for future constraint types)

```yaml
constraints:
  my_constraint:
    type: contained_in    # must be in CONSTRAINT_REGISTRY
    inner: spar
    outer: fuselage
    weight: 1.0           # optional multiplier
    # ... type-specific fields
```

### Integration with session

```python
def eval_constraints(self) -> Dict[str, Tensor]:
    from .constraints import CONSTRAINT_REGISTRY

    results = {}
    for name, spec in self._assembly._config.get("constraints", {}).items():
        ctype = spec["type"]
        if ctype not in CONSTRAINT_REGISTRY:
            raise ValueError(
                f"Unknown constraint type '{ctype}' in constraint '{name}'. "
                f"Available: {sorted(CONSTRAINT_REGISTRY.keys())}"
            )
        weight = spec.get("weight", 1.0)
        results[name] = weight * CONSTRAINT_REGISTRY[ctype](self, spec)
    return results
```

---

## Phase 5: Objective infrastructure

### New file: `torchcad/objectives.py`

**Registry + dispatch only.** No concrete objective types implemented yet.

```python
OBJECTIVE_REGISTRY: Dict[str, Callable[[AssemblySession, dict], Tensor]] = {}


def register_objective(name: str):
    """Decorator to register an objective evaluator."""
    ...
```

Each evaluator signature: `(session: AssemblySession, spec: dict) -> Tensor [B]`

Objectives return **raw values**, not losses. Python decides how to use them.

### YAML schema (for future objective types)

```yaml
objectives:
  fuselage_volume:
    type: volume          # must be in OBJECTIVE_REGISTRY
    shape: fuselage
    # ... type-specific fields
```

### Integration with session

```python
def eval_objectives(self) -> Dict[str, Tensor]:
    from .objectives import OBJECTIVE_REGISTRY

    results = {}
    for name, spec in self._assembly._config.get("objectives", {}).items():
        otype = spec["type"]
        if otype not in OBJECTIVE_REGISTRY:
            raise ValueError(
                f"Unknown objective type '{otype}' in objective '{name}'. "
                f"Available: {sorted(OBJECTIVE_REGISTRY.keys())}"
            )
        results[name] = OBJECTIVE_REGISTRY[otype](self, spec)
    return results
```

---

## End-to-end usage

```python
from torchcad import CADAssembly

asm = CADAssembly.load("aircraft.yaml", device="cuda")
asm = asm.bind(fuselage_vae=z_F, wing_conditions=z_W)

with asm.session(backend="sparse-dmc") as s:
    # Declarative (from YAML)
    constraints = s.eval_constraints()  # {"spar_inside": [B], ...}
    objectives = s.eval_objectives()  # {"fuselage_volume": [B], ...}

    # Escape hatch (custom Python)
    wing_sdf = s.sdf("wing")
    fuse_samples = s.samples("fuselage", n=3000)  # uses cached mesh
    custom_loss = my_physics_constraint(wing_sdf, fuse_samples)

    # Assembly-level CSG (from YAML ops:)
    body_mesh = s.mesh("fused_body")  # union of fuselage + wing, auto-bounded

    # Combine
    total = sum(constraints.values()) + custom_loss
    total.backward()

    # Visualization (meshes already cached from constraint eval)
    meshes = s.meshes
```

---

## Verification

1. **Phase 1**: Load `assembly_two_boxes.yaml`, verify two components accessible, `sdf("box")(points)` returns correct values, `mesh()` returns `Dict[str, MeshResult]`, transforms shift SDF/mesh correctly, `with_params(gap=5.0)` changes translation. Verify batch size mismatch raises `ValueError`.
2. **Phase 2**: Load `assembly_csg.yaml`, verify `sdf("union_op")(points)` matches manual `operations.union(a, b)(points)`, auto-computed bounds are correct, chained ops resolve, cycle detection raises `ValueError`.
3. **Phase 3**: Open session, call `s.mesh("box")` twice — verify same object returned (caching). Call `s.samples("box", 1000)` — verify shape `[B, 1000, 3]`. Verify mesh vertices are transform-adjusted. Verify ops mesh using auto-computed bounds.
4. **Phase 4**: Verify `eval_constraints()` returns empty dict when no constraints declared. Verify unknown constraint type raises `ValueError`. (Concrete constraint types tested separately when implemented.)
5. **Phase 5**: Verify `eval_objectives()` returns empty dict when no objectives declared. Verify unknown objective type raises `ValueError`.

Run full test suite: `python -m pytest tests/core/test_assembly.py -v`

---

## Known limitations / trade-offs

- **Session caches clear per-step** — no cross-step mesh reuse. Each optimization step creates a fresh session. Acceptable for now; optimize later if profiling shows it's a bottleneck.
- **Vertex sampling bias** — marching cubes produces more vertices at high curvature. Constraint evaluation may miss violations on large flat regions. Upgrade to face-area-weighted sampling if needed.
- **No assembly-of-assemblies** — components are `CADProgram` instances, not nested `CADAssembly`. Intentional simplicity; add if needed.
