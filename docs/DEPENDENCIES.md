# Third-Party Dependencies and Licenses

TorchCAD is distributed under LGPL-3.0-or-later. The packages below are installed by pip and are not part of the
TorchCAD package. All core dependencies have permissive licenses. Two optional packages are under copyleft licenses:
PySide6 (`[gui]`) and gmsh (`[import]`).

## Core dependencies

| Package | License | Notes |
|---|---|---|
| torch ≥ 2.14 | BSD-3-Clause | PyTorch |
| numpy | BSD-3-Clause | |
| pyyaml | MIT | |
| typer ≥ 0.16 | MIT | |
| rich ≥ 13 | MIT | |
| safetensors | Apache-2.0 | |
| psutil | BSD-3-Clause | |

## Optional: `[meshing]`

| Package | License | Notes |
|---|---|---|
| pyvista | MIT | |
| matplotlib | Matplotlib license (based on PSF) | |

## Optional: `[graph]`

| Package | License | Notes |
|---|---|---|
| torch-geometric ≥ 2.7 | MIT | |
| pydot | MIT | Needs the graphviz system package (not distributed) |
| matplotlib | Matplotlib license (based on PSF) | |

## Optional: `[gui]`

| Package | License | Notes |
|---|---|---|
| pyvista | MIT | |
| pyvistaqt | MIT | |
| PySide6 | LGPL-3.0 OR GPL-2.0 OR GPL-3.0 | Qt bindings, used under LGPL-3.0, dynamically linked |
| watchdog | Apache-2.0 | |

## Optional: `[aero]`

| Package | License | Notes |
|---|---|---|
| neuralfoil | MIT | Source of the network weights, loaded at runtime |

## Optional: `[import]`

| Package | License | Notes |
|---|---|---|
| gmsh < 5 | GPL-2.0-or-later with a linking exception | Pinned because 5.x is AGPL-3.0-or-later. Reads STEP and IGES files. Loaded only by the import of a B-rep file |
| point-cloud-utils | MIT | |
| trimesh | MIT | |
| rtree | MIT | Wraps libspatialindex (MIT) |

## Optional: `[dev]`

| Package | License | Notes |
|---|---|---|
| pytest | MIT | |
| tqdm | MIT AND MPL-2.0 | |
| snakeviz | BSD-3-Clause | |
| types-PyYAML | Apache-2.0 | |
| zensical | MIT | |
| mkdocstrings-python | ISC | |

## Vendored and ported code

| Source | License | Location |
|---|---|---|
| AeroSandbox (port) | MIT | `torchcad/extralib/aero/aerosandbox/` |
| NeuralFoil (port) | MIT | `torchcad/extralib/aero/neuralfoil/` |
| dualmc (tables) | BSD-3-Clause | `torchcad/sparsedmc/tables.py` |
| qpax (port) | Apache-2.0 | `torchcad/constraints/qp.py` |
| qpth (port) | Apache-2.0 | `torchcad/constraints/qp.py` |
| Lucide icons | ISC | `torchcad/gui/icons/` |

See `THIRD_PARTY_NOTICES.md` for the full license texts.

## Blender

`save_mesh_image(..., backend="blender")` starts a Blender that is installed on the machine as a separate program.
Blender (GPL) is not distributed with TorchCAD.
