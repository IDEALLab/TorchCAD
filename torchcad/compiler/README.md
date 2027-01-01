# Compiler internals

Notes for people who work on `torchcad/compiler`. The user page is `docs/content/compiler.md`.

`CADProgram(points)` compiles the program to one fused kernel per device and runs that kernel.
Field values and gradients (to points and to params) match eager TorchCAD bit for bit where
practical. The known small differences are listed in the tests (`tests/compiler/`).

## How it works

1. **Trace.** The eager program runs once under an op recorder (`frontend/record.py`, the graph
   `make_fx` would give, much cheaper). Numeric params
   (numbers, flat lists of numbers, float `[B, K]` tensors) are inputs of the trace.
2. **Lower.** Every aten op becomes scalar instructions of a *tape* (one value per point and design).
3. **Passes.** Merge equal instructions and move param-only values into a per-design prologue.
   While lowering, `loop_detect` rolls repeated loop items (loops over cable segments) into one loop,
   and marked fixed-count solver iterations (`fixed_iterations`) become one `iterate` instruction.
   There is no search for repeats in finished tapes.
4. **Emit and compile.** CUDA C++ through NVRTC. CUDA is the only compiled backend: CPU and MPS run eager TorchCAD.
5. **Run.** The kernel is a torch custom op (`torch.ops.torchcad_compiler.eval`) with autograd:
   backward and double backward (`create_graph=True`) run compiled kernels too.

Params never trigger a recompile: `with_params(...)`, `with_bindings(...)` and tensors with
`requires_grad` reuse the kernel. Only a new *tree* compiles again: a changed non-numeric param
(an axis name, a nested list), or other imported sub-programs.

```python
prog = CADProgram.load_from_yaml("part.yaml", device="cuda")
radius = torch.tensor([[1.0], [1.2]], device="cuda", requires_grad=True)
sdf = prog.with_params(radius=radius)(points)  # [2, N], compiled
sdf.square().mean().backward()  # compiled backward kernel
```

Param checks (for example "radius must be positive") run in the kernel. They do not wait for the
GPU: a failed check raises the eager error at the **next** call.

## Templates and `prog.compile()` (CUDA)

On CUDA a new program tree first evaluates through per-primitive templates: each costly leaf (a bezier
surface, a CST airfoil or wing, ...: forward cost at least `templates.registry.INLINE_MAX_COST`) is compiled
once per process as a device function, and a tree only compiles a small glue kernel (CSG operations,
transforms, cheap leaves) that calls them. A new tree or a YAML edit is then evaluated after about a second.

`prog.compile()` builds the fused kernel of the tree (one kernel, everything inlined: the same tape as the
glue with no leaf called) and swaps it in. It runs faster, especially gradients. The call blocks. With
`prog.compile(background=True)` it returns a thread at once and calls switch to the fused kernel when it is
ready. A changed tree starts on templates again until `compile()` is called for it.

```python
prog = CADProgram.load_from_yaml("part.yaml", device="cuda")
sdf = prog(points)  # templates: short compile
prog.compile(background=True)  # fused kernel builds meanwhile
```

Templates give the fused kernel's field bits and param gradients. Point gradients can differ by an ulp
where several leaves read the same transformed points. A leaf's tensors that do not depend on the params
are baked into its template (as in the fused tape), so leaves with other constants get their own template.

## Compile time

The first call of a new tree traces, lowers and compiles. Later calls reuse the kernels. What keeps it short:

- Fixed-count solver loops written with `torchcad.utils.iteration.fixed_iterations` (the Newton
  solves of `bezier_surface` and CST) are traced as one step and become one `iterate` instruction.
  Eager TorchCAD runs the same plain Python loop as before. An unmarked Python loop is unrolled on
  the tape.
  **The step must do the same ops every time.** The compiler records one step and repeats it, and
  Python branches are not recorded: an early stop (`if residual < tol: return t`) or a branch on the
  step number runs the branch of the traced step in every compiled step. The compiled field then
  differs from eager with no error. Write a converged step as a no-op with tensor ops
  (`torch.where`), not as an `if`.
- Each distinct iterate body is one `noinline` function in the kernel source (constants are
  arguments), so NVRTC compiles it once. Loop bodies (min over items) stay inline: a call per item
  costs runtime.
- A named node that several bodies call at the same points is traced once (each body's own tape
  is unchanged, so are its gradients).
- No Python garbage collection while tracing and building tapes.

There is no on-disk cache for CUDA kernels: an edited tree compiles from scratch.

## Registers

Big trees need many registers per thread. Above 255 the kernel spills to local memory. Two rules
keep the CUDA forward kernel (`prog(points)`) small, and both keep every bit:

- **Order.** Before codegen the forward tape is reordered so that each value comes right before its
  first use (`torchcad/compiler/schedule.py`, a depth-first walk from the outputs). Ops are pure, and
  the kernel compiles with `--fmad=false`, so the order does not change any value.
- **Register cap.** If the reordered tape still keeps more than 128 values live at once
  (`schedule.max_live`), the kernel gets `__maxnreg__(128)`: two blocks of 256 threads per SM
  instead of one, at the cost of some spills. Smaller kernels keep the compiler's choice (a cap that
  does not bind made a small kernel slower).

Measured on an RTX 4090, 1M points, warm forward: lidar_module -22% (157 -> 61 registers),
bwb_analytical and stingray_uav -25% (capped), bezier_pods unchanged. Compile time is unchanged
(the reorder costs < 60 ms in a compile thread).

Not applied to the backward kernels: their reverse part needs most forward values anyway, the
reorder made them slower, and no single register cap was faster for all fixtures.

## Backend switch and fallback

| How | Effect |
|---|---|
| `prog(points)` | compiled on CUDA, eager on the CPU and MPS (default) |
| `prog(points, backend="eager")` / `backend="compiled"` | eager / compiled for this call (compiled on CUDA only: on the CPU and MPS it runs eager with one warning) |
| `TORCHCAD_BACKEND=eager` / `compiled` | eager / compiled for the whole process (tests, debugging; compiled on CUDA only) |

There is no compiled CPU or Metal backend: a CPU kernel took 2-40 s to build per tree and ran at most about 1.5x
faster than eager.

If a program cannot be compiled, the **whole program** runs eager and one warning names the reason
(once per reason). Typical reasons: an aten op without a lowering rule, points of shape `[B, N, 3]`,
an unsupported dtype, a device other than CUDA (`backend="compiled"` on the CPU or MPS), or a missing
toolchain: NVRTC needs CUDA headers. They are found in `CUDA_HOME` or in the installed nvidia pip packages
(`nvidia/cu13`, `nvidia/cuda_runtime`).

`prog.compile(strict=True)` turns the fallback off for this program and its `with_params` copies:
`compile()` and every later call that would run eager raise a `RuntimeError` with the reason.
`backend="eager"` still runs eager.

In the process, each compile cache (kernels, part kernels, template modules, octree programs and their learned
pruning state) keeps at most `TORCHCAD_COMPILE_CACHE_SIZE` entries (default 512, `0`: no cap) and drops the least
recently used one beyond that (`torchcad/compiler/cache_limits.py`). A dropped entry compiles again when needed.
Only these kernel and compile objects are capped. Other per-tree state is not: traced tapes, `torch_ops` kernel
handles and the compile entries kept on each program (`prog._compiled`) grow with the number of trees.

Eager TorchCAD stays the reference and the place to prototype new primitives. A new primitive
compiles if its aten ops have lowering rules (`torchcad/compiler/frontend/`). Otherwise its
programs fall back to eager until a rule is added.

## What runs compiled

| Call | Field evaluation |
|---|---|
| `prog(points)`, `prog.taps(points, names)` | compiled |
| `prog.mesh(...)` (octree, the default mesher) | compiled: one indexed field for every body and design (see `docs/content/octree_mesher.md`) |
| `prog.mesh(mesher="sparse-dmc")`, `prog.volume_mesh(...)`, `prog.point_cloud(...)` | compiled, one kernel per body |
| `compute_volume`, `compute_surface_area`, `is_watertight` | no field calls: they measure the mesh they get. Without a mesh, `compute_volume` and `compute_surface_area` call `prog.mesh()` |
| `prog.point_cloud(...)` with batch size B > 1 | eager (each design is queried at its own points) |
| sparse-dmc mesh vertex gradients (params with `requires_grad`) with batch size B > 1 | eager (each design is queried at its own vertices). With octree: compiled |
| `prog.mass_properties(...)` | eager (meshes each massive part in its local frame, not the bodies). With a given mesh: no field calls |
| `prog.visualize(sdf_slice=...)` | eager |
| `torchcad.measure` functions (`sdf_overlap_volume`, `min_clearance`, ...) | eager: they take `Shape`s, often at `[B, N, 3]` points |

The mesh methods take `backend="compiled" | "eager"` as `prog(points, backend=...)` does. The mesher is `mesher=`.
The default is `TORCHCAD_BACKEND`, else compiled on CUDA and eager on the CPU and MPS. Meshes from the compiled field
equal the eager meshes up to the field's rounding differences (tests: `tests/compiler/test_mesh.py`).

## Known differences to eager

- Params given as Python numbers: eager evaluates derived YAML expressions (`"180 + $cant"`) in
  float64 Python math. The kernel computes them in the point dtype (as eager does with tensor params).
  Fields can differ by about 1 ulp of the param (lidar_module, fp32: at most 1.8e-5).
- `bezier_surface` in float32: eager's own bmm order depends on the number of points (cuBLAS picks
  another kernel), and the surface solve amplifies it where it has not converged. Parity, not bits.
- Gradients to params are sums over points in another order than eager autograd: parity, not bits.
- `fillet` needs face normals. Eager they come from autograd, compiled from forward mode on the tape
  (`torchcad/utils/point_gradient.py`, `frontend/gradient_region.py`): equal up to rounding, not in the last bits. A
  face with a `fixed_iterations` loop has no tangent rule and uses central differences in both.
- Param checks raise at the next call (see above).
- The trace runs the program on `N_TRACE` = 4099 points. A program whose Python code branches on the
  number of query points (`points.shape[0]`) is compiled with the branch of 4099 points for every N:
  program behavior must not depend on the number of points.

## Named taps

A tap is the value that a named node returns to its parent, per point and design:

```python
taps = prog.taps(points, ["lobes", "part/body/hole"])  # {name: [B, N]}, differentiable
```

Names are node paths (`body/child/leaf`) or YAML names used by exactly one call. Each tap set
compiles its own kernel from one shared trace. `torchcad.compiler.margin` and `burial` compute
face margins from child taps (`margin_taps` lists the taps a face needs).

## Lower-level API

`torchcad.compiler.compile(prog, device, dtype, taps=None)` returns a function
`fn(points [N, 3], **params [B, K]) -> {body: [B, N]}` (with taps also `"taps": [n_taps, B, N]`).
