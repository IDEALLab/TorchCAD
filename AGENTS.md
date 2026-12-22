# Notes for coding agents and contributors

TorchCAD is a differentiable implicit geometry (F-rep) CAD kernel in PyTorch. Shapes are defined in YAML or Python,
evaluated as signed distance fields, and meshed. The YAML reference is `docs/content/shapes.md` (constraints:
`docs/content/constraints.md`), example programs are in `examples/`.

## Coding style

- Type hints on function signatures, docstrings with Args and Returns.
- Short, focused functions and descriptive names. Start with the simplest solution that works.
- Explicit over implicit: required inputs such as bounds have no default.
- Errors say what is wrong and what to do about it.
- `ruff check` and `ruff format --check` must pass (configured in `pyproject.toml`).
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/), e.g. `fix(loader): ...`.

## Strict batching

- Shape parameters are `[B, K]` tensors (B = batch size, K = vector size). The Python API does not convert Python
  numbers, the YAML loader does.
- No broadcasting: all batch sizes must be equal.
- A shape's SDF function maps `[B, N, 3]` to `[B, N]`. Calling a shape with `[N, 3]` points adds the batch dimension.
- Exception: `k` of the smooth booleans is a `float` or a `[B, 1]` tensor.
- `bounds.batch_size` is required in every YAML program.

## Adding a primitive or operation

1. Primitives go in `torchcad/stdlib/primitives.py`, operations in their own file in `torchcad/stdlib/operations/`.
2. Validate inputs with the helpers in `torchcad/utils/`: `validate_tensor` (one `[B, K]` tensor), `get_batch_size`
   (equal batch sizes) and `validate_batch_sizes` (operations on several shapes).
3. Register the factory with `@loadable_shape` (`torchcad/loader.py`). It derives the YAML schema from the function
   signature. `bezier_surface` is the only type built by hand in `torchcad/program.py`.
4. Export it in `torchcad/stdlib/__init__.py`.
5. Add a program that uses it in `tests/programs/core/yaml/` and a section in `docs/content/shapes.md`.
6. Add tests in `tests/core/`. `tests/core/test_examples.py` loads every program in `tests/programs/*/yaml/`
   and `examples/`.

## 2D shapes

| Operation | Rule |
|---|---|
| `rotate` | the axis is perpendicular to the plane of the shape (xy: z, xz: y, yz: x) |
| `translate` | the offset lies in the plane of the shape |
| `union`, `intersection`, `difference` | all 2D shapes lie in the same plane |
| `revolve` | the plane of the shape contains the axis |

## What not to do

- No operator overloading for shapes: use explicit function calls.
- No implicit broadcasting or mixed batch sizes.
- No reads of tensor values in Python (`float(t)`, `if t > 0`) on the SDF path: the compiler cannot trace them.
- A step of a `fixed_iterations` solver loop does the same ops every time: no early stop, no branch on the step
  number. The compiler records one step and repeats it (`torchcad/compiler/README.md`).

## Tests

```bash
pip install -e '.[all,dev]'
pytest -m "not slow" tests/core
```
