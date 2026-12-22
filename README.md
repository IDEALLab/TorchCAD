<!-- arXiv id not known yet: replace every XXXX.XXXXX in this file (badge image, [arxiv] link, BibTeX). -->
[arxiv]: https://arxiv.org/abs/XXXX.XXXXX

# TorchCAD: A Differentiable Implicit Geometry Kernel

[![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b)][arxiv]
[![Version](https://img.shields.io/badge/version-v0.1.0-blue)](https://github.com/IDEALLab/TorchCAD/releases)
[![PyPI](https://img.shields.io/pypi/v/torchcad)](https://pypi.org/project/torchcad/)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue)](https://github.com/IDEALLab/TorchCAD/blob/main/pyproject.toml)
[![License](https://img.shields.io/badge/license-LGPL--3.0--or--later-blue)](https://github.com/IDEALLab/TorchCAD/blob/main/LICENSE)
[![Docs](https://img.shields.io/badge/docs-torchcad.ideal.ethz.ch-blue)](https://torchcad.ideal.ethz.ch/)
[![Tests](https://img.shields.io/github/actions/workflow/status/IDEALLab/TorchCAD/test.yaml?branch=main&label=tests)](https://github.com/IDEALLab/TorchCAD/actions/workflows/test.yaml)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/IDEALLab/TorchCAD/main/docs/assets/readme/gallery-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/IDEALLab/TorchCAD/main/docs/assets/readme/gallery-light.png">
  <img src="https://raw.githubusercontent.com/IDEALLab/TorchCAD/main/docs/assets/readme/gallery-light.png" alt="Gallery of assemblies created in TorchCAD" width="100%">
</picture>

TorchCAD is a code-driven, GPU-accelerated F-Rep kernel that identifies faces and edges by tracing their descent in the CSG tree with a continuous, differentiable metric. It provides differentiable face-to-face mates, mesh extraction with sharp edges and persistent face and edge labels, and solid-to-solid interference checking.

[Documentation](https://torchcad.ideal.ethz.ch/) · [Tutorials](https://torchcad.ideal.ethz.ch/tutorials/) · [Paper][arxiv]

## Installation

```bash
pip install torchcad          # kernel, Python API and CLI
pip install "torchcad[gui]"   # with the GUI
```

From source:

```bash
git clone https://github.com/IDEALLab/TorchCAD.git && cd TorchCAD
pip install -e ".[gui]"
```

### Open the GUI

```bash
torchcad gui                          # opens empty, pick a YAML from the file tree of the current folder
python -m torchcad.gui assembly.yaml  # opens a file directly
```

The GUI re-meshes on every edit of the file.

## Declaring Geometry in Code

In TorchCAD, geometry is an executable program, which is defined using a DSL in YAML files. It declares parameters and shapes, where each shape is either a primitive or an operation on other shapes. For example:

```yaml
# bracket.yaml
bounds: {x: [-2, 2], y: [-2, 2], z: [-2, 2],
         resolution: 128, batch_size: 1}
params: {boss_r: 0.5}
shapes:
  plate: {type: box,
          size: [2.4, 1.6, 0.4]}
  boss_circle: {type: circle, radius: $boss_r,
                center: [0.35, 0], plane: xy}
  boss: {type: extrude, shape: boss_circle,
         axis: z, min: -0.2, max: 0.6}
  bracket: {type: union, shapes: [plate, boss],
            density: 2700}
output: bracket
```

Parameters such as `boss_r` are referenced with `$` and can later be overridden with PyTorch tensors. Programs can import other programs as components in assemblies. For example, placing [`cap.yaml`](https://github.com/IDEALLab/TorchCAD/blob/main/examples/quickstart/cap.yaml) on the bracket:

```yaml
# assembly.yaml
import: {bracket: bracket.yaml, cap: cap.yaml}
bounds: {x: [-2, 2], y: [-2, 2], z: [-2, 2],
         resolution: 128, batch_size: 1}
params: {b_x: 0.0, b_z: 0.4}
shapes:
  a: {type: translate, shape: bracket.bracket,
      offset: [0, 0, 0]}
  b: {type: translate, shape: cap.cap,
      offset: [$b_x, 0, $b_z]}
output: [a, b]
constraints:
  b_on_a: {type: touch,
           face_a: plate/top, face_b: block/bottom}
  b_clear: {type: interference, bodies: [b, a],
            resolution: 32}
```

Then, in python, the YAML-defined program is loaded once.

```python
import torch
from torchcad import CADProgram

prog = CADProgram.load_from_yaml('assembly.yaml')
```

It can then be evaluated for a batch of `B` parameter values at `N` query points, which evaluates `B` different geometries in parallel in a single call:

```python
b_z = torch.linspace(0.3, 0.7, 8).unsqueeze(1)  # [B, 1]
x = torch.rand(1000, 3)  # [N, 3]
F = prog.with_params(b_z=b_z)(x)  # F['a']: [B, N]
```

## Face-to-Face constraints

Constraints such as touch, distance or angle can be declared in YAML, as `b_on_a` above in [`assembly.yaml`](https://github.com/IDEALLab/TorchCAD/blob/main/examples/quickstart/assembly.yaml):

```yaml
constraints:
  b_on_a: {type: touch,
           face_a: plate/top, face_b: block/bottom}
```

Each face is referenced by a path `shape/face`. Primitives and operations name faces by default (e.g. `top` and `bottom` for a box, or `start` and `end` for an extrude).

Then, all constraints are evaluated jointly with a single call of `prog.evaluate_constraints()`. This call does not solve the constraints. It returns differentiable residuals: `equalities` (satisfied at 0) and `inequalities` (satisfied at or below 0). They are well-defined even when a referenced face is buried, because each face is referenced by its leaf in the CSG tree.

## Interference checking

Interference is declared in the same way, as `b_clear` above in [`assembly.yaml`](https://github.com/IDEALLab/TorchCAD/blob/main/examples/quickstart/assembly.yaml):

```yaml
  b_clear: {type: interference, bodies: [b, a],
            resolution: 32}
```

Here, entire solids are referenced. `prog.evaluate_interferences()` returns a metric that is zero when the bodies do not interfere and positive when they do. The optional key `clearance` is an extra gap to maintain between the bodies.

Interference can also be checked along a motion path, e.g. for the insertion of a part during assembly:

```yaml
paths:
  slide: {type: linear, shape: b,
          translate_by: [1, 0, 0]}
constraints:
  b_slides: {type: interference, bodies: [b, a],
             resolution: 32, path: slide}
```

## Optimization and Training

All geometric checks are evaluated for the whole batch 'B' and can be used directly in optimization or training:

```python
import torch
from torchcad import CADProgram

prog = CADProgram.load_from_yaml('assembly.yaml')
b_x = torch.linspace(-0.3, 0.3, 8).unsqueeze(1).requires_grad_()  # [B, 1]
b_z = torch.linspace(0.3, 0.7, 8).unsqueeze(1).requires_grad_()

optimizer = torch.optim.Adam([b_x, b_z], lr=0.02)
for step in range(100):
    design = prog.with_params(b_x=b_x, b_z=b_z)
    R = design.evaluate_constraints()
    Q = design.evaluate_interferences()
    loss = R['b_on_a'].equalities.square().sum() \
        + Q['b_clear'].inequalities.sum()
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
```

## Meshing

Sharp-feature meshing resolves edges sharply and labels faces and edges by the leaves they descend from. These labels persist under parameter and topology changes.

<!-- update after shape-velocity merge -->
The mesh from `prog.mesh()` is differentiable with respect to the parameters, and so are quantities derived from it:

```python
from torchcad import CADProgram

prog = CADProgram.load_from_yaml('assembly.yaml')
labeled = prog.feature_mesh(resolution=48)  # labeled['a'].labels

MeshResult = prog.mesh()  # one mesh per body
m = prog.mass_properties()  # m.total_mass, m.total_cg
V = prog.compute_volume(MeshResult)  # per body
A = prog.compute_surface_area(MeshResult)
```

## Citation

```bibtex
@misc{aebersold2026torchcad,
  title         = {TorchCAD: A Differentiable Implicit Geometry Kernel},
  author        = {Aebersold, Tim and Br{\"a}unlich, Gerhard and Fuge, Mark},
  year          = {2026},
  eprint        = {XXXX.XXXXX},
  archivePrefix = {arXiv}
}
```

## License

© 2026 ETH Zurich. TorchCAD is dual-licensed. It is distributed under the [LGPL-3.0-or-later](https://github.com/IDEALLab/TorchCAD/blob/main/LICENSE).

Commercial licensing is available for organisations that wish to distribute modified versions of TorchCAD without releasing their changes under the LGPL. To enquire, contact the authors or the [ETH Zurich Technology Transfer Office](https://transfer.ethz.ch) at [transfer@sl.ethz.ch](mailto:transfer@sl.ethz.ch). 
