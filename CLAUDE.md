# Claude Code Instructions for TorchCAD

**IMPORTANT RULES**
1) Never implement without asking user for opinions first.
2) Always give multiple options for solving something.
3) The user will only answer questions when asked with the AskUserQuestion tool for questions and options.
4) Always ask if there are open questions.
5) Always make a plan before implementing. 
6) The user will only answer questions when asked with the AskUserQuestion tool for questions and options.
7) Be terse. Direct answer first, no preamble, no recap, no trailing menus. Bullets only when there are genuinely multiple items.

## Project Context

TorchCAD is a PyTorch-based SDF library inspired by libfive. The goal is LLM-friendly CAD: define shapes in YAML, evaluate with PyTorch, extract meshes.

Key files:
- `notes/plan.md` - Design decisions and rationale (read this first)
- `notes/research_notes.md` - Alternatives considered with pros/cons
- `examples/core/yaml/*.yaml` - Example CAD programs
- `CLAUDE_ALPS.md` - Running TorchCAD GPU jobs on CSCS Alps/Clariden (gitignored, local-only). **ONLY use account `a0105`, always pass `--account=a0105`** — never the `a0225` grant.

## Coding Style

### Python
- Type hints for function signatures
- Docstrings with Args/Returns sections
- Keep functions focused and short
- Prefer explicit over implicit (no magic defaults)
- Comply with the [ruff](https://docs.astral.sh/ruff/) rules configured with our [pyproject.toml](pyproject.toml)

### Naming
- Prefer clear names over mirroring external projects
- Example: We use `core.py` and `primitives.py`, not `shape.py` and `shapes.py`
- Use descriptive variable names, not single letters (except loop indices)

### Error Handling
- Raise clear errors with actionable messages
- Include what's wrong AND what to do about it
- Example: `"CUDA meshing not implemented. Use mesher='skimage' for CPU."`

## Design Preferences

### Simplicity First
- Start with the simplest solution that works
- Avoid over-engineering for hypothetical future needs
- If unsure between complex and simple, choose simple

### Document Decisions
- Major design decisions should be documented with rationale
- Use pros/cons tables when comparing alternatives
- Record what was rejected and why

### Strict Batching
- All parameters must be `[B, K]` tensors where B = batch size, K = vector dimension
- No auto-conversion from Python types in the Python API (YAML does auto-convert)
- No broadcasting - all batch sizes must match exactly
- Shape internal signature: `sdf_fn([B, N, 3]) -> [B, N]`
- `__call__` auto-unsqueezes `[N, 3]` → `[1, N, 3]`, output always `[B, N]`
- Exception: smooth boolean `k` may be a scalar `float` or a `[B, 1]` tensor (tensor: traceable, one k per design, differentiable)

### Explicit over Implicit
- Required parameters should be required (no defaults for things like bounds)
- Simple value substitution over expression evaluation
- File-based API over inline Python for CAD definitions

## Development Workflow

### Environment
```bash
source .venv/bin/activate
```

### Running Tests
```bash
python tests/...
```

### Git Commits — Conventional Commits
Follow the [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/) spec:
- Format: `<type>(<optional scope>): <description>`
- Types: `feat`, `fix`, `docs`, `style`, `refactor`, `perf`, `test`, `build`, `chore`, `ci`
- Breaking changes: append `!` after type/scope, e.g. `feat!: remove old API`
- Scope is optional, use to specify affected area, e.g. `fix(loader): ...`
- Description: lowercase, imperative mood, no period
- No "Co-Authored-By" lines

### Adding New Primitives

1. Add to `torchcad/stdlib/primitives.py`
2. Support both batched and unbatched parameters
3. Register with `@loadable_shape` (its schema is auto-derived from the factory
   signature). Explicit dispatch in `torchcad/program.py:_build_single_shape()`
   is legacy, only kept for special cases like `bezier_surface`.
4. Export in `torchcad/stdlib/__init__.py`
5. Create example YAML in `examples/core/yaml/`
6. Add tests in `tests/core/test_mvp.py`

### Adding New Operations (CSG, transforms, etc.)

1. Add to `torchcad/stdlib/operations.py`
2. Import shared utilities from `torchcad/utils.py`:
   - `validate_tensor(x, vec_size, name)` - validate input is `[B, K]` tensor (no conversion)
   - `get_batch_size(*items, names)` - get batch size from tensors/shapes (strict matching)
   - `validate_batch_sizes(shapes, op_name)` - enforce strict batch matching for multi-shape ops
3. Register with `@loadable_shape` (its schema is auto-derived from the factory
   signature). Explicit dispatch in `torchcad/program.py:_build_single_shape()`
   is legacy, only kept for special cases like `bezier_surface`.
4. Export in `torchcad/stdlib/__init__.py`
5. Create example YAML in `examples/core/yaml/` (must include `batch_size: 1` in bounds)
6. Add tests in `tests/core/test_mvp.py` (use tensor format for all parameters)

**YAML syntax for boolean operations:**
```yaml
bounds:
  x: [-2.0, 2.0]
  y: [-2.0, 2.0]
  z: [-2.0, 2.0]
  resolution: 512
  batch_size: 1  # REQUIRED
shapes:
  prim1: { type: sphere, radius: 1.0, center: [0, 0, 0] }
  prim2: { type: box, size: [1, 1, 1], center: [0.5, 0, 0] }
  result:
    type: union  # or intersection, difference
    shapes: [prim1, prim2]  # references to other shapes
output: result
```

**YAML syntax for transform operations:**
```yaml
bounds:
  x: [-2.0, 2.0]
  y: [-2.0, 2.0]
  z: [-2.0, 2.0]
  resolution: 512
  batch_size: 1  # REQUIRED
shapes:
  base: { type: sphere, radius: 1.0, center: [0, 0, 0] }
  moved:
    type: translate
    shape: base
    offset: [2, 0, 0]
  rotated:
    type: rotate
    shape: base
    axis: z
    angle: 45  # degrees
  reflected:
    type: mirror
    shape: base
    plane: yz
    offset: 0  # REQUIRED
output: moved
```

**YAML syntax for revolve operations:**
```yaml
bounds:
  x: [-3.0, 3.0]
  y: [-3.0, 3.0]
  z: [-1.0, 1.0]
  resolution: 512
  batch_size: 1  # REQUIRED
shapes:
  profile:
    type: circle
    radius: 0.5
    center: [2, 0]
    plane: xy
  torus:
    type: revolve
    shape: profile
    axis: y
    start_angle: 0    # REQUIRED: degrees
    end_angle: 360    # REQUIRED: degrees (360 for full revolution)
output: torus
```

## 2D Shape Validation

TorchCAD enforces strict validation for 2D shapes:

| Operation | Rule |
|-----------|------|
| `rotate(2D, axis)` | Axis must be perpendicular to plane (XY→Z, XZ→Y, YZ→X) |
| `translate(2D, offset)` | Offset must be in-plane (perpendicular component = 0) |
| `union/intersection/difference` | All 2D shapes must be in the same plane |
| `revolve(2D, axis)` | Plane must contain the axis letter (axis='y' → plane='xy' or 'yz') |

## Config Validation

`validate_shapes()` in `torchcad/loader.py` checks YAML configs before runtime. It uses `NODE_SCHEMA` — a dict mapping each node type to its allowed `params` and `shape_refs`. Types set to `None` (formula, neural, loft, etc.) skip validation.

**When adding a new node type:**
1. Register with `@loadable_shape`. This auto-derives the `NODE_SCHEMA` entry
   from the factory signature (Shape/Curve args become refs, everything else a
   param), so you do not hand-write one. Explicit dispatch in
   `program.py:_build_single_shape()` and a hand-written `NODE_SCHEMA` entry are
   legacy, only kept for special cases like `bezier_surface`.
2. The Python API is NOT schema-validated — `validate_shapes` only runs on config dicts

**3 checks performed:**
1. Per-node schema — unknown keys rejected
2. Structural refs — `shape`/`shapes` refs must exist
3. Orphan detection — shapes not reachable from `output` are ignored with an `OrphanShapeWarning` (not an error)

## What NOT to Do

- Don't add operator overloading for shapes (use explicit function calls)
- Don't allow mixed batched/unbatched in operations (strict validation)
- Don't allow 2D shapes to be rotated around in-plane axes
- Don't allow 2D shapes to be translated out of their plane

## When Extending

Before adding new features:
1. Check if it aligns with the LLM-friendly goal
2. Consider if it needs batching support
3. Document the decision in `notes/plan.md` or `notes/research_notes.md`
4. Analyze if something similar already exists in the codebase. If yes, remind the user to build the codebase in modules. 
5. Add tests before or alongside implementation
