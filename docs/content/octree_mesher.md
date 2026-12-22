---
title: Meshing
description: The meshers of TorchCAD, their options and gradients, and how the default octree mesher works
---

A TorchCAD program is an implicit field F. A mesher extracts the zero-level set F = 0 as triangles, or fills the solid
with tets. All meshers read the `bounds` of the program.

## Meshers

| Call | Result | Sharp edges | Devices | Differentiable |
|---|---|---|---|---|
| `prog.mesh()`<br>(`mesher="octree"`, `surface="dc"`, **default**) | triangles | yes, from the surface normals | CPU, MPS, CUDA | yes |
| `prog.mesh(surface="dmc")` | triangles | no, edges are beveled | CPU, MPS, CUDA | yes |
| `prog.mesh(mesher="sparse-dmc")` | triangles, the same mesh as `surface="dmc"` | no, edges are beveled | CPU, CUDA, MPS up to resolution 128 | yes |
| [`prog.feature_mesh()`](feature_meshing.md) | triangles with face, edge and corner labels | yes, solved onto the exact edge | CPU, CUDA | yes |
| [`prog.volume_mesh()`](shapes.md#volume-meshes) | tets for finite element analysis | no, edges are chamfered | CPU, MPS, CUDA | yes, at the surface nodes |

Use `prog.mesh()` for rendering, export, volume and area. Use `feature_mesh` when you need to select a face or an edge.
Use `volume_mesh` for a simulation in the solid.

The same meshers are available on the command line, where `octree` is also the default:

```bash
torchcad snapshot part.yaml out/ --mesher octree
torchcad volume-mesh part.yaml part.vtu --spacing 0.1
```

## Options of `prog.mesh`

```python
mesh = prog.mesh(resolution=128)  # MeshResult, or {body: MeshResult} for several bodies
mesh.vertices[0]  # [V, 3] of design 0
mesh.faces[0]  # [F, 3] of design 0
```

| Argument | Meaning |
|---|---|
| `mesher` | `"octree"` (default) or `"sparse-dmc"` |
| `surface` | octree only: `"dc"` (default, dual contouring) or `"dmc"` (dual marching cubes) |
| `resolution` | cells across the largest extent of the bounds, rounded up to a power of 2. Default: `bounds.resolution` |
| `spacing` | cell size in model units, instead of `resolution` |
| `bodies` | `"render"` (default: the bodies under `render:` in the YAML, else all outputs) or `"all"` |
| `backend` | how the field is evaluated: `"compiled"` or `"eager"` (see [Compiled Evaluation](compiler.md)) |
| `timer` | sparse-dmc only: a `MeshTimer` for profiling |

An option that the chosen mesher does not use raises a `ValueError`. The octree mesher extracts every body and every
design of a batch in one call.

A plain SDF function can be meshed without a program:

```python
import torch
from torchcad.mesh import sdf_to_mesh


def sphere(points):  # [N, 3] -> [B, N]
    return (points.norm(dim=-1) - 1.0).reshape(1, -1)


mesh = sdf_to_mesh(sphere, (-2, -2, -2), (2, 2, 2), resolution=32)
```

## Gradients

The mesh is extracted without gradients, which are then attached to the final vertices. The vertices keep their values,
and a loss on the vertices backpropagates to every parameter with `requires_grad`.

A vertex follows the surface planes around it. Each plane i has a unit normal n_i and moves with the normal speed
V_i = -(∂F/∂θ) / |∇F|. The vertex velocity v is the least-squares solution of n_i · v = V_i over all planes, with a
small minimum-norm term. This is exact for flat faces, sharp edges and corners. Sliding along a curved surface is not
part of the gradient, because it does not change the shape.

- `octree` uses the planes at the points where the surface crosses the cell edges.
- `sparse-dmc`, `volume_mesh` and `feature_mesh` use the planes of the mesh facets around the vertex.

## How the octree mesher works

The mesher refines an octree only where a cell can contain the surface, finds the points where the surface crosses the
edges of the finest cells, and places one vertex per surface patch in a cell. `surface="dc"` puts that vertex on the
point that lies best on all tangent planes, which gives sharp edges and corners. `surface="dmc"` takes the mean of the
crossings, which bevels them. On CUDA all stages run as GPU kernels with the compiled field inlined.

## Limits

- The CUDA kernels compute in float32. Float64 parameters give one warning.
- Parts thinner than a cell can be missed. When the mesher detects this, a `ThinFaceWarning` gives the region and
  the resolution to use.
- A shape that reaches past the `bounds` is cut off there, with a `ClippingWarning`.
- For an eager field with a large fixed cost per call, `octree` can be slower than `sparse-dmc`, because it makes more
  field calls.
