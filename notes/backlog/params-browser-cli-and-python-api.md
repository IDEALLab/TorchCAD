# Params Browser: CLI + Python API gaps

The GUI Params mode (load a `[B, N]` design tensor, scrub batch rows, apply each
row's params to the open YAML via `with_params`, and analyze it with the Measure
/ path-extract / Aero tools) currently has **no non-GUI surface**. Both the CLI
and the Python API for this parameter-substitution workflow are deferred.

## Gap 1 — CLI

No way to drive param substitution from the command line. Intended (not built):

- `python -m torchcad.gui <yaml> --params <tensor.pt|.safetensors> [--design k]`
  to launch the GUI directly in Params mode with the tensor loaded (optionally at
  row `k`).
- Optionally a headless variant to mesh/export one chosen design without a window
  (e.g. `--params <file> --design k -o out.stl`).

## Gap 2 — Python API

The per-design substitution itself is just `CADProgram.with_params(**overrides)`,
but there is no batch/tensor helper. Intended (not built):

- A `params_io` module to save/load the stamped `[B, N]` artifact
  (`save_param_batch` / `load_param_batch`), carrying the YAML fingerprint +
  ordered param names as metadata (see the GUI's load-time validation).
- A convenience to apply one tensor row positionally against a YAML's `params:`
  order, e.g. `CADProgram.with_param_row(row, names)`, so a batch of designs can
  be meshed/measured programmatically without the GUI.

## Why deferred

The GUI workflow is still being shaped; the non-GUI surface should be designed
against whatever the GUI's load/validate/substitute contract settles into (column
→ name mapping, fingerprint compatibility check) rather than guessed ahead of it.
