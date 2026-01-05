# Warp Backend Port Plan

**Date**: 2026-03-15
**Branch**: `feature/warp-backend` (implementation PR against `main`)
**Scope**: Add NVIDIA Warp as an optional backend alongside existing PyTorch backend

**Relationship to `sdf_perf_optimization_plan.md`**: This plan supersedes Phases 1-6 of the SDF perf optimization plan. Both plans identify the same root cause (kernel launch overhead from nested Python closures) and propose the same solution (flatten the CSG tree into a compiled representation). The difference is the target: the perf plan targets PyTorch (`torch.compile` + CUDA Graphs), while this plan targets NVIDIA Warp (JIT-compiled GPU kernels). The Warp approach goes further — instead of fusing PyTorch ops, it replaces them entirely with a single Warp kernel that interprets the flattened instruction buffer.

---

## Motivation

PyTorch is the wrong tool for the spatial computing parts of TorchCAD:

- **78% of bezier surface time** is `.item()` GPU-CPU syncs (PyTorch operator dispatch forces these)
- **21% of DMC time** is `nonzero`/`where` syncs (GPU-CPU roundtrip for conditional logic)
- **~98k tiny kernel launches/epoch** at 2.25us avg, GPU utilization 0.5% on a 4090
- No native spatial queries, no kernel fusion across the CSG tree

Warp solves these: per-thread branching, zero syncs, kernel fusion, JIT compilation to CUDA/x86.

## Design Principles

1. **Additive, not replacing.** PyTorch backend stays untouched. Warp is selected via `backend='warp'` on `mesh()` and other entry points. All existing code paths remain as-is with `if backend == 'warp':` dispatch.
2. **Same contract.** Warp backend produces identical results (within float tolerance) to PyTorch backend. Same batching contract `[B, N, 3] -> [B, N]`, same differentiability, same `MeshResult` output.
3. **Tests are the contract.** Existing tests are NOT modified in spirit. They run on both backends. Only syntactic changes allowed (e.g., parametrize with `backend` fixture). No weakening tolerances, no skipping tests, no changing what's being tested.
4. **CPU development, CUDA performance.** During implementation, only CPU may be available. All tests run with PyTorch + Warp on CPU (Warp supports x86 CPU backend). Performance benchmarking is deferred to CUDA GPUs.
5. **Full differentiability.** The Warp backend must support `torch.autograd` gradient flow, same as PyTorch. Implemented via `torch.autograd.Function` wrapping Warp adjoint kernels. Reference: Kaolin's `_EnergyPotential` pattern in `losses_warp.py`.
6. **Neural nets stay in PyTorch.** `neural2d`/`neural3d` primitives are the only PyTorch islands. Everything else (all primitives, all operations, all transforms, loft, bezier surface, formulas) runs in Warp when `backend='warp'`.

---

## Phases

Phases are implemented sequentially. The full test suite runs after each phase — all tests must pass on both PyTorch and Warp backends before proceeding.

### Phase 0: SDF DAG Compiler

**Goal**: Flatten the nested-closure SDF evaluation into a linear instruction buffer that a single Warp kernel can interpret. This is the foundation for all other phases.

**Problem**: Currently each primitive/operation is a Python closure. Evaluating a 10-node CSG tree triggers 10+ recursive Python function calls, each launching separate PyTorch kernels. The Warp backend needs a compiled representation.

#### Instruction Buffer Format

**Stack-based bytecode.** Post-order traversal of the CSG DAG produces a linear instruction sequence. A per-thread value stack holds intermediate SDF results. A per-thread point register (with save/restore) handles transforms.

Each instruction: `(opcode: int32, param_offset: int32, aux: int32)`.

Opcode categories:

| Category | Examples | Stack effect |
|----------|----------|-------------|
| Leaf primitives | `OP_SPHERE`, `OP_BOX`, `OP_CIRCLE`, `OP_BEZIER_SURFACE` | push 1 |
| Unary ops | `OP_INVERSE`, `OP_SHELL` | pop 1, push 1 |
| Binary/N-ary | `OP_MIN` (union), `OP_MAX` (intersection) | pop N, push 1 |
| Smooth ops | `OP_SMOOTH_MIN`, `OP_SMOOTH_MAX` | pop N, push 1 |
| Transform begin | `OP_TRANSLATE_BEGIN`, `OP_ROTATE_BEGIN`, `OP_SCALE_BEGIN` | save point, modify |
| Transform end | `OP_TRANSLATE_END`, `OP_ROTATE_END`, `OP_SCALE_END` | restore point |
| Control flow | `OP_CALL addr`, `OP_RETURN` | jump/return |
| Neural escape | `OP_NEURAL slot_id` | push pre-computed value |
| Loft | `OP_LOFT_BEGIN`, `OP_LOFT_END` | transform + blend |
| Formula | `OP_FORMULA func_id` | push 1 |

#### Parameter Storage

Separate flat parameter buffer: `wp.array [B, total_params]` (2D, float32).

Each instruction's `param_offset` indexes into this buffer. Thread `(b, n)` reads `params[b, offset]` for batch-specific values. Unbatched params stored as `[1, K]` with broadcast flag.

**Key property**: The instruction buffer encodes tree topology only. Parameter values and batch size B live in the param array. `with_params()` rebuilds only the param array, never the instruction buffer.

#### DAG Introspection Layer

Add `dag_node: SDFNode | None` attribute to `Shape`:

```python
@dataclass
class SDFNode:
    opcode: str  # "sphere", "union", "translate", etc.
    params: dict  # {"center": Tensor, "radius": Tensor, ...}
    children: list[Shape]  # child shapes (for operations)
    metadata: dict  # plane, axis, flags, etc.
```

Each primitive/operation factory attaches an `SDFNode` to the returned `Shape`. Non-breaking: existing code that doesn't set `dag_node` gets `None`, compiler falls back to closure eval.

#### Call/Return for Shared Subexpressions

The instruction buffer supports `OP_CALL addr` and `OP_RETURN`. Shared subtrees in the DAG become subroutines called from multiple sites. Benefits:

- **Revolve**: calls child twice with different points (+r and -r)
- **Loft**: calls `shape_start` and `shape_end` subroutines
- **DAG sharing**: `union(translate(A, ...), translate(A, ...))` calls A once if inputs match (`OP_DUP_STACK`)

The compiler detects same-input calls at compile time and emits `OP_CALL` + `OP_DUP_STACK` to skip redundant evaluation.

#### Neural Escape Hatch

A Warp kernel cannot call PyTorch mid-execution. Neural SDFs require PyTorch. This is solved with **two-pass execution** and **static slot assignment**.

**Compile time — slot assignment:**

The compiler traces all execution paths through the instruction buffer (following `OP_CALL`/`OP_RETURN`). Each time it encounters an `OP_NEURAL`, it assigns a unique `neural_slot_id`. The total slot count is a compile-time constant because the instruction buffer is fixed and TorchCAD has no conditional operations (all children are always evaluated).

Example for `union(wing, mirror(wing))` where wing contains `neural2d`:
```
Path 1: OP_CALL wing -> transforms -> OP_NEURAL slot=0
Path 2: OP_MIRROR_BEGIN -> OP_CALL wing -> transforms -> OP_NEURAL slot=1
total_neural_slots = 2
```

Buffer allocation (known at compile time):
- `neural_query_points: [total_slots, B, N, 3]` — transformed query points per slot
- `neural_results: [total_slots, B, N]` — neural SDF values per slot

**Eval time — two-pass execution:**

```
Pass 1 — "collect neural query points" (Warp kernel):
  Run the full instruction buffer.
  Non-neural opcodes execute normally (results are discarded).
  At OP_NEURAL slot_id:
    Write current transformed point to neural_query_points[slot_id, b, n].
    Push 0.0 to the SDF stack (placeholder).
  Output is garbage — discarded.

PyTorch interlude:
  For each slot, evaluate the corresponding neural net:
    neural_results[slot] = net(neural_query_points[slot])  # [B, N]
  Zero-copy via wp.from_torch() / wp.to_torch() on matching devices.

Pass 2 — "full evaluation" (Warp kernel):
  Run the full instruction buffer again.
  Non-neural opcodes execute normally (producing correct SDF values).
  At OP_NEURAL slot_id:
    Read neural_results[slot_id, b, n], push to SDF stack.
  Output is the correct final SDF: [B, N].
```

**Why two passes are cheap:** Pass 1 executes the same arithmetic opcodes as pass 2, but the results don't matter — only the point-register state (transforms) matters for writing the correct query points. For a tree with 20 nodes and 2 neural leaves, each pass is ~20 cheap GPU arithmetic ops. The expensive neural net inference happens once between passes. Total overhead: one extra instruction buffer traversal (~microseconds on GPU).

**Edge case — same neural node called with same inputs:** When `OP_CALL` reaches a shared subtree with a neural node, and the point register hasn't changed since a previous call, the compiler can detect this at compile time and reuse the same slot (emit `OP_DUP_STACK` instead of a second `OP_NEURAL`). This avoids redundant neural evaluations for the `loft(shape, shape, same_shape=True)` pattern.

**Trees with zero neural nodes:** Both passes collapse to a single pass. The compiler detects `total_neural_slots == 0` and skips pass 1 and the PyTorch interlude entirely.

#### Formula Compilation

`formula2d`/`formula3d` expressions are compiled to Warp `@wp.func` source at DAG-compile time. The expression AST maps 1:1 to Warp builtins (`sqrt`, `abs`, `sin`, `cos`, `+`, `-`, `*`, `/`). Each unique expression gets a generated `@wp.func` and a unique opcode.

#### Stack Depth

Fixed per-thread stack of 64 floats (256 bytes). Named constant `MAX_STACK_DEPTH = 64` in `torchcad/warp/evaluator.py`.

If a CSG tree exceeds this depth, the compiler emits:
```
CompileError: CSG tree depth (N) exceeds MAX_STACK_DEPTH (64).
This limit corresponds to the maximum nesting depth of your shape tree.
Increase MAX_STACK_DEPTH in torchcad/warp/evaluator.py to accommodate deeper trees.
```

#### Compilation Trigger

**Explicit.** `backend='warp'` on `mesh()` triggers compilation. Direct `shape(points)` calls always use PyTorch closures. No implicit/lazy compilation.

```python
# PyTorch (default, unchanged)
prog.mesh(backend='sparse-dmc', ...)

# Warp (new)
prog.mesh(backend='warp', ...)
```

#### Autograd Bridge

Warp kernel wrapped in `torch.autograd.Function`:

```python
class WarpSDFEval(torch.autograd.Function):
    @staticmethod
    def forward(ctx, points, param_array, program):
        # wp.from_torch() -> launch Warp kernel -> wp.to_torch()
        ...

    @staticmethod
    def backward(ctx, grad_output):
        # wp.Tape replay -> adjoint kernel -> wp.to_torch(grad)
        ...
```

Gradients flow through the Warp kernel identically to PyTorch closures. Reference: Kaolin `_EnergyPotential` in `kaolin/physics/simplicits/losses_warp.py`.

#### New Files

| File | Purpose |
|------|---------|
| `torchcad/warp/__init__.py` | Lazy import guard (`try: import warp`) |
| `torchcad/warp/compiler.py` | DAG walk -> instruction buffer + param layout |
| `torchcad/warp/evaluator.py` | Warp kernel: instruction buffer interpreter |
| `torchcad/warp/autograd.py` | `torch.autograd.Function` bridge |

#### Modified Files

| File | Change |
|------|--------|
| `torchcad/core.py` | Add `dag_node: SDFNode` attribute to `Shape` |
| `torchcad/stdlib/primitives.py` | Attach `SDFNode` to each returned `Shape` |
| `torchcad/stdlib/operations.py` | Attach `SDFNode` to each returned `Shape` |
| `torchcad/stdlib/surface.py` | Attach `SDFNode` to each returned `Shape` |
| `torchcad/stdlib/neural_primitives.py` | Attach `SDFNode` to each returned `Shape` |
| `torchcad/program.py` | Add `backend='warp'` dispatch in `mesh()` |

#### Verification

Run full test suite after Phase 0. All tests must pass on both backends:

```bash
pytest tests/ -x                          # PyTorch (existing, must still pass)
pytest tests/ -x --backend=warp           # Warp (new, must also pass)
```

The `--backend` fixture parametrizes SDF evaluation. Tests that call `mesh()` or `shape(points)` run on both backends.

---

### Phase 1: Sparse-DMC in Warp

**Goal**: Port the existing sparse-dmc meshing algorithm to Warp kernels. Same algorithm, same octree, same output format. No quality regression.

**Depends on**: Phase 0 (instruction buffer for SDF evaluation inside the octree loop).

#### Architecture

The current `sparsedmc/core.py` has two main functions:
- `octree_sdf_eval()`: hierarchical octree refinement with Lipschitz cell culling
- `sparse_dual_marching_cubes()`: DMC table lookup, vertex interpolation, face emission

Both are ported to Warp kernels. The Warp SDF evaluator from Phase 0 is called at each octree level to evaluate SDF at cell corners.

#### Octree in Warp

Each refinement level is one Warp kernel launch (Python loop over levels, Warp kernel per level):

1. **Generate cell corners**: Warp kernel, `dim=K_cells * 8` threads
2. **Deduplicate corners**: Warp kernel (replaces `_unique_int_coords` MPS workaround)
3. **Evaluate SDF**: Phase 0 instruction buffer kernel, `dim=(B, N_corners)`
4. **Lipschitz culling**: Warp kernel, `dim=K_cells`. Per-cell: `min(|sdf|) < L * diag` -> active flag
5. **Subdivide active cells**: Warp kernel, write 8 children per active cell

The octree state (cell coordinates, corner SDFs, active masks) lives in Warp arrays throughout. No PyTorch tensors until final output conversion.

#### DMC in Warp

After octree converges:

1. **Case index**: Warp kernel, `dim=(B, K_active)`. Sign pattern -> 8-bit case index
2. **Ambiguity resolution**: Warp kernel (replaces `_resolve_ambiguous_cases_batched`)
3. **Edge crossings**: Warp kernel, `dim=(B, K_active, 12)`. Linear interpolation on active edges
4. **Vertex + face emission**: Warp kernel, `dim=(B, K_active)`. Table lookup, write vertices/faces
5. **Per-batch compaction**: Warp kernel using scatter+cumsum (replaces serial `torch.unique` loop — Strategy B from `dmc-optimization-ideas.md`)

#### Differentiability

Octree culling runs inside `wp.Tape` with gradients disabled (same as current `torch.no_grad()`). Final vertex interpolation has gradients enabled — the Warp adjoint propagates through the interpolation back to SDF values, and through the Phase 0 autograd bridge back to shape parameters.

#### New Files

| File | Purpose |
|------|---------|
| `torchcad/warp/sparse_dmc.py` | Warp octree + DMC kernels |
| `torchcad/warp/tables.py` | DMC tables as `wp.array` (thin wrapper around existing `sparsedmc/tables.py`) |

#### Modified Files

| File | Change |
|------|--------|
| `torchcad/mesh.py` | Add `'warp'` to `valid_backends`, dispatch to `torchcad/warp/sparse_dmc.py` |

#### Verification

```bash
pytest tests/ -x                          # PyTorch (must still pass)
pytest tests/ -x --backend=warp           # Warp (must also pass)
```

Special attention to `tests/core/test_sparse_dmc.py` (49 tests) — these are the primary correctness contract for meshing.

---

### Phase 2: Warp SDF Primitives and Operations

**Goal**: Implement all SDF primitives and operations as Warp `@wp.func` device functions. These are the "opcodes" that the Phase 0 instruction buffer interpreter calls.

**Depends on**: Phase 0 (instruction buffer defines how these functions are invoked).

#### Primitive Inventory

| Primitive | Params (floats) | Complexity | Notes |
|-----------|----------------|------------|-------|
| `sphere` | 4 (center, radius) | Trivial | `wp.length(p - center) - radius` |
| `box` | 6 (center, half_size) | Simple | IQ exact box SDF |
| `box_sharp` | 6 | Simple | Chebyshev distance |
| `circle` | 3 + plane enum | Simple | 2D via `get_2d_coords()` |
| `rectangle` | 4 + plane enum | Simple | 2D IQ rectangle |
| `rectangle_sharp` | 4 + plane enum | Simple | 2D Chebyshev |
| `bezier_halfplane` | 17 (4 CPs + workplane) + flip | Hard | Softmin closest-t + cross product sign |
| `bezier_surface` | 48 (4x4 control net) + flip | Very hard | 8x8 coarse + Gauss-Newton, ~2400 FLOPs/pt |
| `formula2d/3d` | variable | Hard | AST -> Warp `@wp.func` codegen |

#### Operation Inventory

| Operation | Stack effect | Params | Notes |
|-----------|-------------|--------|-------|
| `union` (N-ary) | pop N, push 1 | 0 | `wp.min` chain |
| `intersection` (N-ary) | pop N, push 1 | 0 | `wp.max` chain |
| `difference` | pop N, push 1 | 0 | `wp.max(base, -sub)` |
| `inverse` | pop 1, push 1 | 0 | negate |
| `smooth_union` | pop N, push 1 | 1 (k) | `logsumexp` via `wp.exp`/`wp.log` |
| `smooth_intersection` | pop N, push 1 | 1 (k) | `-smooth_min(-a, -b, k)` |
| `smooth_difference` | pop N, push 1 | 1 (k) | `smooth_max(base, -sub, k)` |
| `shell` | pop 1, push 1 | 1 (thickness) + mode | 3 modes: inward/outward/symmetric |
| `translate` | point transform | 3 (offset) | begin/end pair |
| `rotate` | point transform | 2 (cos_neg, sin_neg) + axis | begin/end pair |
| `mirror` | point transform | 1 (offset) + axis | begin/end pair |
| `scale` | point transform + SDF correction | 3 (inv_factor) + 1 (min_factor) | begin/end pair |
| `extrude` | pop 1 (2D child), push 1 | 2 (min, max) + axis | `max(sdf_2d, d_axis)` |
| `revolve` | calls child 2x | start_rad, end_rad, config | +r and -r synthetic points |
| `loft` | calls 2 children | 12 (min,max,pos,rot,scale) + config | interpolated frame + blend |

#### Key Design Decisions (settled)

- **Bezier closest-point**: softmin in Warp (preserves differentiability). `wp.exp`/`wp.log` available.
- **Formula codegen**: AST -> Warp `@wp.func` source at DAG-compile time. Expression whitelist maps 1:1 to Warp builtins.
- **2D coordinate extraction**: `@wp.func get_2d_coords(p: wp.vec3, plane: int) -> wp.vec2` shared by all 2D primitives.
- **Revolve/loft**: use `OP_CALL`/`OP_RETURN` for child evaluation (no subtree duplication).

#### Warp Type Mapping

| TorchCAD | Warp | Notes |
|----------|------|-------|
| `float` / `[B, 1]` | `wp.float32` | Per-batch indexed |
| `[B, 2]` | `wp.vec2` | circle center, loft pos |
| `[B, 3]` | `wp.vec3` | sphere center, translate offset |
| `[B, 3, 3]` | `wp.mat33` | precomputed rotation matrix |
| plane/axis enum | `wp.int32` | 0=xy, 1=xz, 2=yz / 0=x, 1=y, 2=z |

#### Bezier Surface Detail

The most complex single function. Per query point:
1. Coarse 8x8 grid search (64 surface evaluations via Bernstein basis)
2. 2 Gauss-Newton iterations with backtracking (4 step sizes)
3. Normal computation with degeneracy retraction

All expressible as Warp loops + arithmetic. No `torch.bmm` needed — each thread handles one point, so surface eval is simple nested loops over the 4x4 control net. The 48 control-point floats are read from the param buffer.

Bernstein basis:
```python
@wp.func
def bernstein3(t: float) -> wp.vec4:
    s = 1.0 - t
    return wp.vec4(s * s * s, 3.0 * s * s * t, 3.0 * s * t * t, t * t * t)
```

#### New Files

| File | Purpose |
|------|---------|
| `torchcad/warp/primitives.py` | `@wp.func` for all leaf primitives |
| `torchcad/warp/operations.py` | `@wp.func` for boolean, smooth boolean, shell |
| `torchcad/warp/transforms.py` | Point-transform functions |
| `torchcad/warp/loft.py` | Loft interpolation and blending |
| `torchcad/warp/surface.py` | Bezier surface Gauss-Newton solver |
| `torchcad/warp/bezier_helpers.py` | Shared: `eval_bezier`, `bernstein3`, `closest_t`, etc. |
| `torchcad/warp/blend.py` | Bezier blend |
| `torchcad/warp/formula.py` | Expression AST -> Warp codegen |
| `torchcad/warp/opcodes.py` | Opcode constants, param layout definitions |

#### Verification

```bash
pytest tests/ -x                          # PyTorch (must still pass)
pytest tests/ -x --backend=warp           # Warp (must also pass)
```

All 680+ tests must pass on both backends.

---

### Phase 3: Batched Evaluation

**Goal**: Wire up the batched `[B, N, 3] -> [B, N]` evaluation contract in Warp. This is the integration layer that connects Phases 0-2 into a working system.

**Depends on**: Phases 0, 1, 2.

#### Kernel Launch

The main Warp kernel is launched with `dim=(B, N)`:

```python
@wp.kernel
def eval_sdf_tree(
    points: wp.array2d(dtype=wp.vec3),  # [B_pts, N]
    params: wp.array2d(dtype=wp.float32),  # [B, total_params]
    opcodes: wp.array(dtype=wp.int32),  # instruction buffer
    neural_sdf: wp.array2d(dtype=wp.float32),  # [B, N] pre-computed neural values
    output: wp.array2d(dtype=wp.float32),  # [B, N]
    B_pts: wp.int32,  # 1 or B (broadcasting)
):
    b, n = wp.tid()
    pt_b = wp.min(b, B_pts - 1)  # broadcast: [1,N] -> all B read same point
    p = points[pt_b, n]
    # interpret instruction buffer, read params[b, ...], write output[b, n]
```

#### Broadcasting

Single pattern: points are either `[B, N, 3]` (matched) or `[1, N, 3]` (broadcast). Handled by `B_pts` parameter + `wp.min(b, B_pts - 1)`.

#### Parameter Array Lifecycle

1. **Compilation** (once per tree topology): DAG walk produces instruction buffer + `ParamLayout` (maps each node's params to offsets)
2. **Param packing** (on `with_params()` or first eval): walk `ParamLayout`, pack all `[B, K]` tensors into `[B, total_params]` Warp array
3. **Kernel launch**: instruction buffer (constant) + param array (per-call) + points -> output

The instruction buffer is never recompiled on `with_params()`. Only the param array is rebuilt.

#### `with_params()` Fast Path

When `with_params()` only changes values (same tree topology), the instruction buffer is reused:

```python
def with_params(self, **overrides):
    new_prog = ...  # existing logic
    # Inherit compiled instruction buffer from parent
    new_prog._warp_instruction_buffer = self._warp_instruction_buffer
    new_prog._warp_param_layout = self._warp_param_layout
    # Param array will be rebuilt on next eval (lazy)
    new_prog._warp_param_array = None
    return new_prog
```

#### Neural SDF Integration

For trees with neural leaves:

1. Compiler identifies neural nodes and their positions in the instruction buffer
2. Before kernel launch, run a "pre-pass" Warp kernel that evaluates non-neural transforms up to each neural leaf, writing transformed query points to a buffer
3. PyTorch evaluates neural nets on those transformed points: `neural_results[slot] = net(transformed_pts)`
4. Main kernel uses `OP_NEURAL slot_id` to read from the pre-computed results

Zero-copy interop via `wp.from_torch()` / `wp.to_torch()` on matching devices.

#### Modified Files

| File | Change |
|------|--------|
| `torchcad/program.py` | `with_params()` inherits instruction buffer; `_compile_warp()`, `_build_warp_params()`, `_eval_warp()` methods |
| `torchcad/warp/evaluator.py` | Main batched kernel (extends Phase 0 skeleton) |
| `torchcad/warp/compiler.py` | `ParamLayout` class, param packing logic |
| `torchcad/warp/autograd.py` | `WarpSDFEval(torch.autograd.Function)` with batched forward/backward |

#### Verification

```bash
pytest tests/ -x                          # PyTorch (must still pass)
pytest tests/ -x --backend=warp           # Warp (must also pass)
```

Full suite, both backends. Special attention to:
- `tests/core/test_mvp.py` — end-to-end shape evaluation
- `tests/core/test_sparse_dmc.py` — batched meshing
- Any test using `with_params()` — verify instruction buffer reuse

---

## Wishlist (Future Phases)

Not in scope for this PR, documented for future reference.

### Mesh-to-SDF Import (former Phase 5a)

Import external STL/OBJ meshes as SDF primitives using `wp.mesh_query_point_sign_normal()`. Enables CSG between imported meshes and analytical shapes. CUDA-only. Non-differentiable (mesh is fixed geometry).

### SharpMC in Warp (former Phase 4)

Port QEF dual contouring to Warp. Blocked on SharpMC itself being production-ready. Revisit when SharpMC stabilizes.

### Overlap Volume in Warp (former Phase 6)

Once Phase 0 is in place, overlap volume benefits automatically (SDF evals run in Warp). A full Warp port of the grid management adds <10% speedup. Low priority.

---

## Development Workflow

### Dependencies

```toml
# pyproject.toml — optional dependency
[project.optional-dependencies]
warp = ["warp-lang>=1.0"]
```

Warp is imported lazily. `import warp` only happens when `backend='warp'` is requested. Clear error if not installed:

```
RuntimeError: backend='warp' requires warp-lang. Install with: pip install warp-lang
```

### Testing Strategy

Tests run on CPU during development (Warp supports x86 CPU backend). CUDA performance testing is separate and deferred.

```bash
# Development: both backends on CPU
pytest tests/ -x                          # PyTorch on CPU
pytest tests/ -x --backend=warp           # Warp on CPU

# Performance (later, on CUDA machine)
python scripts/benchmark_warp.py --device cuda --batch 256 --res 32
```

The `--backend` flag is implemented as a pytest fixture that sets the default backend for all `mesh()` and SDF evaluation calls within each test. Tests that explicitly specify a backend (e.g., `backend='skimage'`) are not affected.

### Implementation Branch

All implementation happens on `feature/warp-backend`. The full test suite runs after every phase. A single PR is created against `main` after all 4 phases are complete and passing:

| Checkpoint | Requirement |
|------------|-------------|
| After Phase 0 | All tests pass on PyTorch. All tests pass on Warp (SDF evaluation only — instruction buffer + autograd bridge). |
| After Phase 1 | All tests pass on PyTorch. All tests pass on Warp (SDF eval + sparse-dmc meshing). |
| After Phase 2 | All tests pass on PyTorch. All tests pass on Warp (all primitives + operations as Warp device functions). |
| After Phase 3 | All tests pass on PyTorch. All tests pass on Warp (full batched pipeline). PR ready for review. |

### Test Modification Policy

Existing tests define the correctness contract. Allowed changes:

- Add `@pytest.mark.parametrize("backend", ["pytorch", "warp"])` to run on both backends
- Add test infrastructure (fixtures, conftest.py hooks) to support the `--backend` flag
- Fix imports or syntax if APIs change (e.g., new `backend` parameter on `mesh()`)

NOT allowed:

- Changing what a test is testing
- Weakening tolerances
- Skipping tests for the Warp backend
- Removing assertions
