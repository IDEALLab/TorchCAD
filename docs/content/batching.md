---
title: Batching Reference
description: How [B, K] tensor parameters work across TorchCAD operations
---

TorchCAD evaluates B designs in one call. For this, every parameter is a `[B, K]` tensor.

## Rules

1. **All parameters are `[B, K]` tensors.** B is the batch size, K the number of components.
2. **No conversion in Python.** Floats and lists raise a `TypeError`.
3. **No broadcasting.** All batch sizes must match exactly.
4. **YAML converts.** The loader turns numbers and lists into `[batch_size, K]` tensors.

## YAML Batch Size

Every program must give a `batch_size` in its bounds:

```yaml
bounds:
  x: [-2.0, 2.0]
  y: [-2.0, 2.0]
  z: [-2.0, 2.0]
  resolution: 64
  batch_size: 1     # REQUIRED
```

`with_params` with tensors of another batch size changes the batch size of the program.

## Quick Reference

| Operation | Batched parameters |
|-----------|-------------------|
| `sphere`, `circle` | `radius` `[B, 1]`, `center` `[B, 3]` or `[B, 2]` |
| `box`, `rectangle` | `size`, `center`: `[B, 3]` or `[B, 2]` |
| `translate` | `offset` `[B, 3]` |
| `rotate` | `angle` `[B, 1]` or `rotation_vector` `[B, 3]` |
| `scale` | `factor` `[B, 1]` or `[B, 3]` |
| `mirror` | `offset` `[B, 1]` |
| `extrude` | `min`, `max`: `[B, 1]` |
| `revolve` | `start_angle`, `end_angle`: `[B, 1]` |
| `blend_union` | `k` or `radius`: float or `[B, 1]` |
| `smooth_intersection`, `smooth_difference` | `k`: float or `[B, 1]` |
| `fillet` | `radius` `[B, 1]` |

All shapes of a boolean operation must have the same batch size.

---

## Python Examples

### Primitives

```python
import torch
from torchcad.stdlib import sphere

# One design
s = sphere(
    radius=torch.tensor([[1.0]]),  # [1, 1]
    center=torch.tensor([[0.0, 0.0, 0.0]]),  # [1, 3]
)

# Five designs with different radii
radii = torch.linspace(0.5, 1.5, 5).unsqueeze(1)  # [5, 1]
s_batch = sphere(radius=radii, center=torch.zeros(5, 3))  # batch_size 5
```

### Transforms

```python
from torchcad.stdlib import rotate, translate

moved = translate(s, offset=torch.tensor([[2.0, 0.0, 0.0]]))

angles = torch.linspace(0, 90, 5).unsqueeze(1)  # [5, 1], one angle per design
rotated = rotate(s_batch, axis="z", angle=angles)
```

### Boolean Operations

```python
from torchcad.stdlib import blend_union, union

combined = union(s, moved)
blended = blend_union(s, moved, kind="exp", k=25.0)
```

### with_params()

Override YAML parameters with batched tensors:

```python
from torchcad import CADProgram

prog = CADProgram.load_from_yaml("sphere.yaml")  # the program of the Quick Start

radii = torch.linspace(0.5, 1.5, 10).unsqueeze(1)  # [10, 1]
batch = prog.with_params(radius=radii)  # batch_size 10

mesh = batch.mesh()  # one MeshResult
mesh.vertices[3]  # [V_3, 3], the vertices of design 3
```

---

## Mesh Metrics with Batching

| Method | One body | Several bodies |
|--------|----------|----------------|
| `compute_volume(mesh)` | `[B]` | dict of `[B]` |
| `compute_surface_area(mesh)` | `[B]` | dict of `[B]` |
| `compute_surface_area(mesh, return_flux=True)` | `([B], [B])` | two dicts |
| `is_watertight(mesh)` | `bool`, or a list of B `bool` | dict |

With one design, `compute_volume` and `compute_surface_area` return a scalar tensor. Without a mesh, both call
`prog.mesh()` with its default settings and print a warning.

`return_flux=True` also returns the length of the area vector sum. It is zero for a closed mesh and differentiable,
unlike `is_watertight`:

```python
areas, fluxes = batch.compute_surface_area(mesh, return_flux=True)  # [10], [10]
```

---

## Error Messages

```
TypeError: radius must be a Tensor with shape [B, 1], got float
ValueError: radius must be [B, 1] format, got shape [3]
ValueError: Batch size mismatch: radius=1, center=5. All parameters must have the same batch size.
ValueError: Missing required 'batch_size' in bounds section.
```

---

## Utilities

```python
from torchcad.utils import get_batch_size, tensorify_shape_def, validate_tensor

# Check type and shape
radius = validate_tensor(torch.tensor([[1.0]]), vec_size=1, name="radius")

# The common batch size of several tensors or shapes
batch_size = get_batch_size(
    torch.ones(2, 1), torch.ones(2, 3), names=["radius", "center"]
)

# The conversion of the YAML loader
shape_def = {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]}
tensors = tensorify_shape_def(shape_def, batch_size=5)  # radius [5, 1], center [5, 3]
```
