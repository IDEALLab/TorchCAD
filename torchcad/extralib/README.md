# torchcad.extralib

Domain-specific extensions to the TorchCAD core. Currently this is the
differentiable aerodynamics stack under `aero/`. User-facing API docs live in
[`docs/content/aerodynamics.md`](../../docs/content/aerodynamics.md); this file
documents the **vendoring boundary** — what is a port of a third-party project
versus what is TorchCAD-original.

Everything here is pure, batched (`[B, K]`), autograd-friendly torch.

## Ported from third-party projects

These follow upstream algorithms (and, for NeuralFoil, load upstream-trained
weights at runtime). Both upstream projects are MIT-licensed; the full license
texts are in [`THIRD_PARTY_NOTICES.md`](../../THIRD_PARTY_NOTICES.md) and each
file carries an attribution header.

| Path | Upstream | Notes |
|------|----------|-------|
| `aero/aerosandbox/` | [AeroSandbox](https://github.com/peterdsharpe/AeroSandbox) (MIT, © 2019-2023 Peter Sharpe) | Vortex-lattice method + horseshoe singularity. Mirrors AeroSandbox's package layout. |
| `aero/neuralfoil/` | [NeuralFoil](https://github.com/peterdsharpe/NeuralFoil) (MIT, © 2023 Peter Sharpe) | Torch port of the forward pass. Weights are **not** vendored — loaded at runtime from the installed `neuralfoil` package (`pip install torchcad[aero]`). |

## TorchCAD-original

Written for TorchCAD (covered by the top-level [`LICENSE`](../../LICENSE)),
drawing on standard published methods (Kulfan CST, Prandtl lifting line) rather
than porting third-party code.

| Path | What it is |
|------|------------|
| `aero/cst.py` | Kulfan CST airfoil SDF (`cst_airfoil_2d`). |
| `aero/wing.py` | Trapezoidal and span-function CST wings + camber-surface sampling (`trapezoidal_cst_wing`, `cst_wing`, `camber_grid`). |
| `aero/lifting_line.py` | Viscous-coupled linear and nonlinear lifting line (`solve_wing_lifting_line`, `solve_wing_nonlinear_lifting_line`). Uses the ported VLM geometry/singularity helpers and NeuralFoil section polars. |
| `aero/vlm.py` | Thin wrapper that builds a wing's camber grid and calls the ported VLM (`solve_wing_vlm`, `VLMResult`). |
| `aero/assembly.py` | Multi-surface coupling: concatenate several wings' panels into one AIC and solve them together, with XZ-mirror symmetry and per-surface force breakdown (`solve_assembly_vlm`/`_lifting_line`/`_nonlinear_lifting_line`, `AssemblyResult`). Uses the same ported VLM concat convention as AeroSandbox; the coupling/symmetry plumbing is TorchCAD-original. |
| `aero/atmosphere.py` | ISA atmosphere and flight-condition helpers. |
