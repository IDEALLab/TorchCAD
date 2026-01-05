---
title: GUI
description: Live mesh preview, analysis tools, and design parameter browser
---

TorchCAD has a Qt GUI with a live mesh preview next to the YAML editor.

```bash
pip install "torchcad[gui]"
```

## Launching

```bash
torchcad gui                          # opens the file tree of the current folder
python -m torchcad.gui my_part.yaml   # opens a file
```

The mesh updates when the YAML changes, in the editor or on disk.

## Features

- **View**: view cube, outlines, coloring by normals, light and dark background. Three display modes: Mesh, Points and
  Feature mesh. In the last one, a click on a face, edge or corner shows its name (see
  [Feature Meshing](feature_meshing.md))
- **Assembly**: show the constraints of the program with their residuals, solve them, and check the interference of
  moving bodies (see [Constraints](constraints.md))
- **Routing**: route cables between ports
- **Aero**: solve wings with the vortex lattice or lifting line method (see [Aerodynamics](aerodynamics.md))
- **Measure**: volume, surface area, watertightness, bounding box, section properties, overlap and
  [mass properties](mass_properties.md)
- **Import** and **Export**: convert STEP and STL files to an SDF, save meshes and images
- **Params**: browse a batch of designs

---

## Design Parameter Browser

Browse a batch of designs without editing the YAML.

A **param batch** is a `[B, N]` tensor. Row `k` holds the parameters of one design. Column `j` belongs to the `j`-th name
in the `params:` block of the YAML.

### Saving a param batch

```python
import torch
from torchcad import CADProgram, params_io

yaml_path = "my_design.yaml"
names = list(CADProgram.load_from_yaml(yaml_path).params)

designs = torch.stack([design_0, design_1])  # [B, N]

params_io.save_param_batch(
    "my_designs.safetensors",
    designs,
    yaml_path=yaml_path,
    param_names=names,
)
```

`.safetensors` is the recommended format. `.pt` and `.pth` also work, as a dict `{"params": tensor, "meta": {...}}` or as
a bare tensor.

The tensor needs one column for every parameter in the YAML. If an optimizer varies only some of them, add the other
columns before saving.

### Loading in the GUI

Open the YAML, go to the **Params** tab, click **Load params…** and pick the file.

- The editor shows the resolved values of the selected design, read-only.
- The slider moves through the batch.
- Every analysis tool uses the selected design.
- **Exit params mode** restores the editor.

### YAML fingerprint

`save_param_batch` stores a fingerprint of the parsed YAML in the file. It ignores comments and formatting, and changes
when a parameter is renamed, moved or gets another value. On load the GUI compares it with the open YAML:

- **Match**: the batch loads.
- **Mismatch**: the batch is refused, because it belongs to another version of the YAML.
- **No fingerprint**: the batch loads and is marked *unverified*.

### Loading in Python

```python
tensor, meta = params_io.load_param_batch("my_designs.safetensors")
# meta: {"format", "yaml_fingerprint", "yaml_name", "param_names"} or None

prog = CADProgram.load_from_yaml("my_design.yaml")
row = tensor[0]
design = prog.with_params(
    **{name: float(row[j]) for j, name in enumerate(meta["param_names"])}
)
```
