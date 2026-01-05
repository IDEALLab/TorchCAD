---
title: Getting Started
description: What TorchCAD is and how a YAML program becomes a differentiable mesh
---

TorchCAD is a differentiable implicit geometry (F-rep) CAD kernel in PyTorch. You declare parametric geometry in YAML,
evaluate it as a batched signed distance field (SDF), and extract meshes. Gradients flow through all steps.

## Core concept

A program is a tree of **shapes**: primitives (boxes, spheres, profiles), combined by boolean operations (union,
intersection, difference) and moved by transforms (translate, rotate, extrude). Its numbers can be **parameters**, which
you override with PyTorch tensors.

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

## Why YAML?

LLMs, scripts and people can write a program without Python code. The format is declarative, with no loops and no
conditionals, so programs are easy to version, compare and generate.

## Features

- **Primitives**: box, sphere, circle, rectangle, Bezier curves and surfaces, cables, imported STEP and STL parts, neural
  SDFs
- **Operations**: hard and smooth booleans, extrude, revolve, loft, shell, rigid transforms, scale, mirror
- **[Batching](../batching.md)**: B designs are evaluated in one call
- **[Meshing](../octree_mesher.md)**: surface meshes, tet meshes, and [feature meshes](../feature_meshing.md) with named
  faces and edges
- **[Constraints](../constraints.md)**: face-to-face constraints and interference between bodies as differentiable
  residuals
- **[Mass properties](../mass_properties.md)**: mass, center of gravity and inertia
- **[Aerodynamics](../aerodynamics.md)**: CST wings, vortex lattice, lifting line, airfoil polars
- **[Graph format](../graph.md)**: programs as PyTorch Geometric graphs
- **[GUI](../gui.md)**: live preview, analysis tools, design browser

## Next steps

- [Installation](installation.md)
- [Quick Start](quick_start.md): load a shape and extract a mesh
- [Shapes Reference](../shapes.md): every primitive and operation
