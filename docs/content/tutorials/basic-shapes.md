---
title: Basic Shapes
description: Write a first program, evaluate its field, and mesh the basic primitives
---

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IDEALLab/TorchCAD/blob/main/notebooks/01-basic-shapes.ipynb)

A TorchCAD program is a YAML file that describes a solid. This page is the short version of the notebook.

## A program

```yaml
# sphere.yaml
bounds:
  x: [-1.5, 1.5]
  y: [-1.5, 1.5]
  z: [-1.5, 1.5]
  resolution: 32
  batch_size: 1
shapes:
  ball: {type: sphere, radius: 1.0, center: [0, 0, 0]}
output: ball
```

- `bounds` is the region of space to mesh. `resolution` is the number of grid cells per axis. `batch_size` is the number of designs that are evaluated in parallel.
- `shapes` declares named shapes. Each shape is a primitive or an operation on other shapes.
- `output` names the shape that the program returns. A list returns several shapes.

## The field

The program maps points in space to the signed distance to the surface. The value is negative inside the solid, zero on the surface, and positive outside.

```python
import torch
from torchcad import CADProgram

prog = CADProgram.load_from_yaml("sphere.yaml")
points = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.5, 0.0, 0.0]])  # [N, 3]
prog(points)  # [B, N]: [[-1.0, 0.0, 0.5]]
```

## The mesh

```python
mesh = prog.mesh()
mesh.vertices[0], mesh.faces[0]  # [V, 3] and [F, 3], one pair per design
```

With several outputs, `prog.mesh()` returns a dictionary with one mesh per name. `prog.visualize(mesh)` opens a PyVista window on a local machine. The notebook draws the mesh with matplotlib, which needs no display.

## Primitives

```yaml
cube: {type: box, size: [1.6, 1.6, 1.6], center: [0, 0, 0]}
slab: {type: box, min: [-1.2, -0.8, 0.0], max: [1.2, 0.8, 0.4]}
```

`circle` and `rectangle` are 2D shapes and need a `plane`. `extrude` pushes a profile along the axis normal to its plane. `revolve` turns a profile around an axis that lies in its plane.

```yaml
disk: {type: circle, radius: 0.6, center: [0, 0], plane: xy}
cylinder: {type: extrude, shape: disk, axis: z, min: -0.8, max: 0.8}

wire: {type: circle, radius: 0.3, center: [1.0, 0], plane: xz}
torus: {type: revolve, shape: wire, axis: z, start_angle: 0, end_angle: 360}
```

The [Shapes Reference](../shapes.md) lists all primitives.

## Next

[CSG Operations](csg-operations.md) combines these shapes into parts.
