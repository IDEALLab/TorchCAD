---
title: Quick Start
description: Write a program, extract a mesh, change parameters and take gradients
---

A TorchCAD program is a tree of shapes, declared in YAML. Its numbers can be parameters, which you override with
PyTorch tensors.

```
YAML program
    ↓
CADProgram                       (tree of shapes, parameters)
    ↓
prog(points [N, 3]) → [B, N]     (signed distance field of B designs)
    ↓
prog.mesh()                      (octree mesher)
    ↓
vertices [V, 3], faces [F, 3]    (one mesh per design, differentiable)
```

## Write a program

Every program needs `bounds` (with `batch_size`), `shapes` and `output`. Save this as `sphere.yaml`:

```yaml
name: my_first_shape
bounds:
  x: [-2.0, 2.0]
  y: [-2.0, 2.0]
  z: [-2.0, 2.0]
  resolution: 64
  batch_size: 1
params:
  radius: 1.0
shapes:
  ball:
    type: sphere
    radius: $radius
    center: [0, 0, 0]
output: ball
```

## Extract a mesh

```python
from torchcad import CADProgram

prog = CADProgram.load_from_yaml("sphere.yaml")  # device="cuda" for a GPU
mesh = prog.mesh()

vertices, faces = mesh.vertices[0], mesh.faces[0]  # design 0
print(f"{vertices.shape[0]} vertices, {faces.shape[0]} faces")
```

`mesh.vertices` and `mesh.faces` are lists with one tensor per design, because the designs of a batch have meshes of
different size.

## Visualize

```python
prog.visualize(mesh)  # returns a pyvista plotter, needs "torchcad[meshing]"
```

## Change parameters

`with_params` overrides parameters with batched tensors:

```python
import torch

radii = torch.linspace(0.5, 1.5, 8).unsqueeze(1)  # [8, 1]
batch = prog.with_params(radius=radii)

meshes = batch.mesh()  # one MeshResult with batch_size 8
volumes = batch.compute_volume(meshes)  # [8]
```

## Take gradients

```python
radius = torch.tensor([[1.0]], requires_grad=True)
design = prog.with_params(radius=radius)

volume = design.compute_volume(design.mesh())
volume.sum().backward()
print(radius.grad)  # close to 4 pi, the area of the sphere
```

## Launch the GUI

```bash
torchcad gui                          # opens the file tree of the current folder
python -m torchcad.gui sphere.yaml    # opens a file
```

The GUI needs `"torchcad[gui]"`. It previews the mesh live while you edit the YAML. See [GUI](../gui.md).

## Next steps

- [Shapes Reference](../shapes.md): all primitives, booleans and transforms
- [Constraints](../constraints.md): face-to-face constraints and interference
- [Batching](../batching.md): how `[B, K]` tensors work
- [Tutorials](../tutorials/index.md)
