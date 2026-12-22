---
title: Compiled Evaluation
description: How CADProgram evaluation compiles to a CUDA kernel, and when it runs eager
---

On CUDA, `prog(points)` compiles the program to one fused kernel and runs that kernel. Field values and
gradients (to points and to params) match eager TorchCAD. The CPU and MPS run eager TorchCAD.

```python
prog = CADProgram.load_from_yaml("part.yaml", device="cuda")
radius = torch.tensor([[1.0], [1.2]], device="cuda", requires_grad=True)
sdf = prog.with_params(radius=radius)(points)  # [2, N], compiled
sdf.square().mean().backward()  # compiled backward kernel
```

Params never trigger a recompile: `with_params(...)`, `with_bindings(...)` and tensors with `requires_grad`
reuse the kernel. Only a new tree compiles again: a changed non-numeric param (an axis name, a nested list)
or other imported sub-programs.

## Fast start, then `prog.compile()`

A new tree is evaluated after about a second: costly leaves (a bezier surface, a CST wing) are compiled once
per process, and the tree only compiles a small kernel that calls them. `prog.compile()` builds the fused
kernel of the whole tree, which runs faster, especially for gradients.

```python
sdf = prog(points)  # short compile
prog.compile(
    background=True
)  # the fused kernel builds meanwhile and takes over when it is ready
```

Without `background=True` the call blocks until the kernel is ready.

## Backend switch and fallback

| How | Effect |
|---|---|
| `prog(points)` | compiled on CUDA, eager on the CPU and MPS (default) |
| `prog(points, backend="eager")` / `backend="compiled"` | eager / compiled for this call |
| `TORCHCAD_BACKEND=eager` / `compiled` | eager / compiled for the whole process |

If a program cannot be compiled, the whole program runs eager and one warning names the reason. Typical
reasons: an operation without a compile rule, points of shape `[B, N, 3]`, an unsupported dtype, a device
other than CUDA, or missing CUDA headers (looked for in `CUDA_HOME` and in the installed nvidia pip packages).

`prog.compile(strict=True)` turns the fallback off: every call that would run eager raises a `RuntimeError`
with the reason.

## What runs compiled

| Call | Field evaluation |
|---|---|
| `prog(points)`, `prog.taps(points, names)` | compiled |
| `prog.mesh(...)` (octree, the default mesher) | compiled ([Meshing](octree_mesher.md)) |
| `prog.mesh(mesher="sparse-dmc")`, `prog.volume_mesh(...)`, `prog.point_cloud(...)` | compiled, one kernel per body |
| `prog.point_cloud(...)` with batch size B > 1 | eager |
| `prog.mass_properties(...)`, `prog.visualize(sdf_slice=...)` | eager |
| `torchcad.measure` functions (`sdf_overlap_volume`, `min_clearance`, ...) | eager |

The mesh methods take `backend="compiled" | "eager"` as `prog(points, backend=...)` does.

## Differences to eager

- Param checks (for example "radius must be positive") run in the kernel and raise at the **next** call.
- The program is traced once, so its Python code must not branch on the number of query points.
- Gradients to params are sums over points in another order than eager autograd: equal up to rounding.

## Named taps

A tap is the value that a named node returns to its parent, per point and design:

```python
taps = prog.taps(points, ["lobes", "part/body/hole"])  # {name: [B, N]}, differentiable
```

Names are node paths (`body/child/leaf`) or YAML names used by exactly one call.

The internals (tape, passes, registers, caches) are described in `torchcad/compiler/README.md`.
