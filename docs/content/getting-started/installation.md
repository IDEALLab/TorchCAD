---
title: Installation
description: Requirements and install steps for TorchCAD
---

## Requirements

- Python 3.11 or later
- PyTorch 2.14 or later. For a CUDA GPU, install the PyTorch build for your platform first
  ([pytorch.org](https://pytorch.org/get-started/locally/)).

## Install

```bash
pip install torchcad
```

With the GUI:

```bash
pip install "torchcad[gui]"
```

## Optional extras

```bash
pip install "torchcad[meshing]"   # pyvista, matplotlib: visualize(), torchcad snapshot, VTU export
pip install "torchcad[gui]"       # pyvista, pyvistaqt, PySide6, watchdog: the GUI
pip install "torchcad[aero]"      # neuralfoil: aerodynamics
pip install "torchcad[graph]"     # torch-geometric, pydot, matplotlib: graph format
pip install "torchcad[import]"    # gmsh, point-cloud-utils, trimesh, rtree: STEP and STL import
```

Extras can be combined, for example `"torchcad[meshing,aero]"`. `"torchcad[all]"` installs all of them.

## From source

```bash
git clone https://github.com/IDEALLab/TorchCAD.git
cd TorchCAD
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[all,dev]"
pytest tests/core/test_mvp.py
```

The example programs in `examples/` are part of the repository and not of the pip package.

## Check the install

```python
import torch
from torchcad.mesh import sdf_to_mesh

device = "cuda" if torch.cuda.is_available() else "cpu"
mesh = sdf_to_mesh(
    lambda points: (points.norm(dim=-1) - 1.0).reshape(1, -1),
    (-2, -2, -2),
    (2, 2, 2),
    resolution=32,
    device=torch.device(device),
)
print(device, mesh)
```

On Apple Silicon, `torch.backends.mps.is_available()` tells whether PyTorch can use the GPU.
