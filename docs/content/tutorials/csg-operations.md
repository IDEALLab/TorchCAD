---
title: CSG Operations
description: Combine shapes with booleans, smooth booleans, transforms and shell
---

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IDEALLab/TorchCAD/blob/main/notebooks/02-csg-operations.ipynb)

Constructive solid geometry (CSG) builds a part from simple shapes. The program is a tree. The leaves are primitives. Every other node is an operation on its children, such as a boolean or a transform. This page is the short version of the notebook.

## Booleans

```yaml
joined: {type: union, shapes: [cube, ball]}
common: {type: intersection, shapes: [cube, ball]}
cut: {type: difference, shapes: [cube, ball]}
```

- `union` is the minimum of the fields. A point is inside if it is inside any child.
- `intersection` is the maximum. A point is inside if it is inside all children.
- `difference` subtracts all later shapes from the first one.

## Smooth booleans

Smooth booleans round the edge where two shapes meet.

```yaml
cubic: {type: blend_union, kind: cubic, shapes: [cube, ball], radius: 0.8}
exp: {type: blend_union, kind: exp, shapes: [cube, ball], k: 6.0}
smooth_common: {type: smooth_intersection, shapes: [cube, ball], k: 6.0}
smooth_cut: {type: smooth_difference, shapes: [cube, ball], k: 6.0}
```

- `kind: cubic` joins two shapes with a blend of width `radius`. Away from the blend the surface does not change.
- `kind: exp` joins any number of shapes. A larger `k` gives a sharper edge. `smooth_intersection` and `smooth_difference` also take `k`.

## Transforms

```yaml
moved: {type: translate, shape: part, offset: [0, 0, 0.6]}
turned: {type: rotate, shape: part, axis: z, angle: 90}
reflected: {type: mirror, shape: part, plane: yz, offset: 0}
stretched: {type: scale, shape: part, factor: [1, 2.5, 1]}
```

`angle` is in degrees. `mirror` returns only the reflected copy. `factor` is one number or one number per axis.

## Shell

```yaml
hollow: {type: shell, shape: block, thickness: 0.15}
```

By default the wall grows inward, so the outer surface stays in place.

## A bracket

This is the bracket from the TorchCAD paper. Parameters such as `boss_r` are referenced with `$`.

```yaml
# bracket.yaml
bounds:
  x: [-1.4, 1.4]
  y: [-1.0, 1.0]
  z: [-0.4, 0.8]
  resolution: 64
  batch_size: 1
params: {boss_r: 0.5}
shapes:
  plate: {type: box, size: [2.4, 1.6, 0.4]}
  boss_circle: {type: circle, radius: $boss_r, center: [0.35, 0], plane: xy}
  boss: {type: extrude, shape: boss_circle, axis: z, min: -0.2, max: 0.6}
  bracket: {type: union, shapes: [plate, boss]}
output: bracket
```

`with_params` returns a new program with other parameter values.

```python
from torchcad import CADProgram

bracket = CADProgram.load_from_yaml("bracket.yaml")
mesh = bracket.with_params(boss_r=0.7).mesh()
```

The [Shapes Reference](../shapes.md) lists all operations.
