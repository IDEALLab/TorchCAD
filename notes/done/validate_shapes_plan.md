# Plan: Centralized Config Validation (`validate_shapes`)

## Context

GNN-generated graphs are converted to CAD programs via `graph_to_yaml` → `CADProgram`. Currently there is no validation that nodes receive only their allowed inputs. Wrong param types (e.g., `angle` on a `translate`), duplicate params, orphan subtrees, and variables feeding mixed param types all pass silently — producing garbage shapes or cryptic runtime errors. We need validation to filter GNN training data and give clear errors.

New node types (curves, bezier halfplanes, blend, loft) are excluded for now — set to `None` in schema (skip validation, same as formula/neural). `naca_wing` (aerospace) is also `None`. `inverse` is omitted because it has no YAML dispatch yet.

## Design Decisions

- **Schema location**: `loader.py` (alongside existing `validate_config`)
- **Split `validate_config`** into `validate_bounds()` + `validate_shapes()`, keep `validate_config()` as backwards-compat wrapper calling both
- **All validation on config dict level** — covers YAML path and GNN→graph→yaml path
- **Python API not validated for now** — document in docstrings that stdlib functions trust caller input

## Schema Definition

Add to `loader.py`:

```python
NODE_SCHEMA = {
    # 3D Primitives
    "sphere": {"shape_refs": [], "params": {"radius", "center"}},
    "box": {"shape_refs": [], "params": {"size", "center", "min", "max"}},
    "box_sharp": {"shape_refs": [], "params": {"size", "center", "min", "max"}},
    # 2D Primitives
    "circle": {"shape_refs": [], "params": {"radius", "center", "plane"}},
    "rectangle": {
        "shape_refs": [],
        "params": {"size", "center", "min", "max", "plane"},
    },
    "rectangle_sharp": {
        "shape_refs": [],
        "params": {"size", "center", "min", "max", "plane"},
    },
    # Boolean ops (min_children only enforced for 'shapes' ref)
    "union": {"shape_refs": ["shapes"], "params": set()},
    "intersection": {"shape_refs": ["shapes"], "params": set()},
    "difference": {"shape_refs": ["shapes"], "params": set()},
    "smooth_union": {"shape_refs": ["shapes"], "params": {"k"}},
    "smooth_intersection": {"shape_refs": ["shapes"], "params": {"k"}},
    "smooth_difference": {"shape_refs": ["shapes"], "params": {"k"}},
    # Transforms
    "translate": {"shape_refs": ["shape"], "params": {"offset"}},
    "rotate": {"shape_refs": ["shape"], "params": {"axis", "angle"}},
    "mirror": {"shape_refs": ["shape"], "params": {"plane", "offset"}},
    "extrude": {"shape_refs": ["shape"], "params": {"axis", "min", "max"}},
    "revolve": {
        "shape_refs": ["shape"],
        "params": {"axis", "start_angle", "end_angle"},
    },
    # NOTE: inverse exists in operations.py but has no YAML dispatch — omitted until wired up
    # Skip validation for these types (dynamic params or not graph-supported)
    "formula3d": None,
    "formula2d": None,
    "neural3d": None,
    "neural2d": None,
    # Aerospace (dynamic params, not graph-generated)
    "naca_wing": None,
    # New types (not yet in graph format — skip for now)
    "bezier_halfplane": None,
    "loft": None,
    "curve": None,
}
```

- `shape_refs`: keys that reference other shapes (`'shape'` = single ref, `'shapes'` = list ref)
- `params`: all other allowed keys (excluding `type`)
- `None`: skip validation entirely

## Functions

### 1. `validate_bounds(config)` — extracted from current `validate_config`

No logic change, just moved. Checks bounds/resolution/batch_size.

### 2. `validate_shapes(config)` — NEW

```python
def validate_shapes(config: Dict[str, Any]) -> None:
```

Performs 4 checks:

#### a) Per-node schema check
For each shape in `config['shapes']`:
- `type` key must exist
- `type` must be in `NODE_SCHEMA` (unknown type → error)
- If `NODE_SCHEMA[type]` is `None` → skip remaining checks for this node
- Every remaining key (minus `type`) must be in `schema['params'] | set(schema['shape_refs'])`
- Extra keys → error: `"'translate' got unexpected keys: {'angle'}. Allowed: offset, shape"`

#### b) Structural child validation
- Nodes with `shape_refs: ['shape']` → `shape` key must exist and its value must be a string referencing a name in `config['shapes']`
- Nodes with `shape_refs: ['shapes']` → `shapes` key must exist, be a list with ≥2 entries, each referencing a name in `config['shapes']`

#### c) Orphan shape detection
- Walk from `config['output']` (string or list) through all `shape`/`shapes` references recursively
- Any shape defined in `config['shapes']` but not visited → error: `"Orphan shape(s) not reachable from output: {'unused_box'}"`

#### d) Variable consistency
- Scan all shapes for `$var` references
- Track which param key each `$var` appears under, mapped to a role:

| Context | Role |
|---------|------|
| `radius: $v` | `scalar_param` |
| `angle: $v`, `k: $v`, `min: $v`, `max: $v`, `start_angle: $v`, `end_angle: $v` | `scalar_param` |
| `offset: $v` (when schema says `offset` is a param and value is a string, i.e. scalar context like mirror) | `scalar_param` |
| `offset: [$v, ...]`, `center: [..., $v, ...]`, `size: [$v, ...]` | `vector_component` |

- If a `$var` appears in both `scalar_param` and `vector_component` roles → error: `"Variable '$v' used as both scalar param and vector component"`
- Note: same `$var` used as `angle` on one shape and `angle` on another is fine (same role)

### 3. `validate_config(config)` — backwards-compat wrapper

```python
def validate_config(config: Dict[str, Any]) -> None:
    validate_bounds(config)
    validate_shapes(config)
```

Existing callers don't need to change.

### 4. `validate_no_orphan_params(config)` — unchanged

Already exists, checks params defined but never `$ref`'d. Called from within `validate_shapes` (move the call from `validate_config`).

## Call Site Changes

### `program.py` — `CADProgram.__init__` (line 75)
No change. `validate_config(config)` still called, now includes shape validation.

### `program.py` — `CADProgram.load_from_graph` (line 188)
Add `validate_shapes(config)` after `graph_to_yaml`, before adding bounds:
```python
config = graph_to_yaml(data)
validate_shapes(config)  # NEW — catches invalid GNN output
if "bounds" not in config:
    config["bounds"] = {...}
```
(Can't call full `validate_config` here because bounds aren't present yet.)

## Files Modified

| File | Changes |
|------|---------|
| `torchcad/loader.py` | Add `NODE_SCHEMA`. Add `validate_shapes()`. Refactor `validate_config()` → `validate_bounds()` + `validate_shapes()`. |
| `torchcad/program.py` | Import `validate_shapes`. Add call in `load_from_graph()`. |

## Documentation

### Docstrings to add/update
- `validate_shapes()` — full docstring explaining all 4 checks
- `validate_bounds()` — note that this was extracted from `validate_config`
- `NODE_SCHEMA` — inline comments explaining structure

### Update `CLAUDE.md`
- Add section: "### Config Validation" explaining the schema and how to extend it for new node types
- Mention that Python API is not schema-validated

### Update `documentation/graph_guide.md`
- Document that `load_from_graph` now validates GNN output
- List what gets checked and the error messages to expect

## Testing

### New test file: `tests/core/test_validate_shapes.py`

Following existing patterns: pytest, `pytest.raises(ValueError, match=...)`, config dict fixtures.

#### Per-node schema tests
```python
def test_reject_translate_with_angle():
    """translate with 'angle' key is rejected."""
    config = {
        "shapes": {
            "s": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "t": {"type": "translate", "shape": "s", "offset": [1, 0, 0], "angle": 45},
        },
        "output": "t",
    }
    with pytest.raises(ValueError, match="unexpected key.*angle"):
        validate_shapes(config)


def test_reject_sphere_with_offset():
    """sphere with 'offset' key is rejected."""
    config = {
        "shapes": {
            "s": {
                "type": "sphere",
                "radius": 1.0,
                "center": [0, 0, 0],
                "offset": [1, 0, 0],
            }
        },
        "output": "s",
    }
    with pytest.raises(ValueError, match="unexpected key.*offset"):
        validate_shapes(config)


def test_reject_rotate_with_offset():
    """rotate with 'offset' key is rejected."""
    config = {
        "shapes": {
            "s": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "r": {
                "type": "rotate",
                "shape": "s",
                "axis": "z",
                "angle": 45,
                "offset": [1, 0, 0],
            },
        },
        "output": "r",
    }
    with pytest.raises(ValueError, match="unexpected key.*offset"):
        validate_shapes(config)


def test_reject_union_with_k():
    """non-smooth union with 'k' key is rejected."""
    config = {
        "shapes": {
            "a": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "b": {"type": "sphere", "radius": 1.0, "center": [1, 0, 0]},
            "u": {"type": "union", "shapes": ["a", "b"], "k": 5.0},
        },
        "output": "u",
    }
    with pytest.raises(ValueError, match="unexpected key.*k"):
        validate_shapes(config)


def test_accept_valid_translate():
    """Valid translate config passes."""
    config = {
        "shapes": {
            "s": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "t": {"type": "translate", "shape": "s", "offset": [1, 0, 0]},
        },
        "output": "t",
    }
    validate_shapes(config)  # Should not raise


def test_accept_valid_smooth_union():
    """Valid smooth_union config passes."""
    config = {
        "shapes": {
            "a": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "b": {"type": "sphere", "radius": 1.0, "center": [1, 0, 0]},
            "su": {"type": "smooth_union", "shapes": ["a", "b"], "k": 5.0},
        },
        "output": "su",
    }
    validate_shapes(config)  # Should not raise
```

#### Structural child tests
```python
def test_reject_translate_missing_shape():
    """translate without 'shape' key is rejected."""
    config = {
        "shapes": {"t": {"type": "translate", "offset": [1, 0, 0]}},
        "output": "t",
    }
    with pytest.raises(ValueError, match="requires 'shape'"):
        validate_shapes(config)


def test_reject_union_one_child():
    """union with only 1 child is rejected."""
    config = {
        "shapes": {
            "a": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "u": {"type": "union", "shapes": ["a"]},
        },
        "output": "u",
    }
    with pytest.raises(ValueError, match="requires at least 2"):
        validate_shapes(config)


def test_reject_shape_ref_to_nonexistent():
    """Reference to nonexistent shape is rejected."""
    config = {
        "shapes": {
            "t": {"type": "translate", "shape": "ghost", "offset": [1, 0, 0]},
        },
        "output": "t",
    }
    with pytest.raises(ValueError, match="ghost.*not found"):
        validate_shapes(config)
```

#### Orphan shape tests
```python
def test_reject_orphan_shape():
    """Shape defined but not reachable from output is rejected."""
    config = {
        "shapes": {
            "used": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "orphan": {"type": "box", "size": [1, 1, 1], "center": [0, 0, 0]},
        },
        "output": "used",
    }
    with pytest.raises(ValueError, match="[Oo]rphan.*orphan"):
        validate_shapes(config)


def test_accept_all_shapes_reachable():
    """All shapes used transitively passes."""
    config = {
        "shapes": {
            "a": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "b": {"type": "box", "size": [1, 1, 1], "center": [0, 0, 0]},
            "u": {"type": "union", "shapes": ["a", "b"]},
        },
        "output": "u",
    }
    validate_shapes(config)  # Should not raise
```

#### Variable consistency tests
```python
def test_reject_variable_mixed_roles():
    """Variable used as scalar param AND vector component is rejected."""
    config = {
        "params": {"v": 1.0},
        "shapes": {
            "s": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "r": {"type": "rotate", "shape": "s", "axis": "z", "angle": "$v"},
            "t": {"type": "translate", "shape": "r", "offset": ["$v", 0, 0]},
        },
        "output": "t",
    }
    with pytest.raises(ValueError, match="Variable.*mixed"):
        validate_shapes(config)


def test_accept_variable_same_role_multiple_shapes():
    """Same variable as 'angle' on two rotates is fine."""
    config = {
        "params": {"a": 45.0},
        "shapes": {
            "s": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "r1": {"type": "rotate", "shape": "s", "axis": "z", "angle": "$a"},
            "r2": {"type": "rotate", "shape": "r1", "axis": "y", "angle": "$a"},
        },
        "output": "r2",
    }
    validate_shapes(config)  # Should not raise


def test_accept_variable_in_vector_multiple_shapes():
    """Same variable as vector component in two translates is fine."""
    config = {
        "params": {"dx": 1.0},
        "shapes": {
            "a": {"type": "sphere", "radius": 1.0, "center": [0, 0, 0]},
            "t1": {"type": "translate", "shape": "a", "offset": ["$dx", 0, 0]},
            "t2": {"type": "translate", "shape": "t1", "offset": ["$dx", 0, 0]},
        },
        "output": "t2",
    }
    validate_shapes(config)  # Should not raise
```

#### Skip-validation tests
```python
def test_skip_validation_for_formula():
    """formula3d shapes skip schema check."""
    config = {
        "shapes": {
            "f": {"type": "formula3d", "expression": "x*x - 1", "arbitrary_key": True}
        },
        "output": "f",
    }
    validate_shapes(config)  # Should not raise


def test_skip_validation_for_neural():
    """neural3d shapes skip schema check."""
    config = {
        "shapes": {"n": {"type": "neural3d", "path": "./model", "custom_param": 5}},
        "output": "n",
    }
    validate_shapes(config)  # Should not raise
```

#### Regression: existing YAML examples all pass
```python
_EXAMPLES_ROOT = Path(__file__).parent.parent.parent / "examples"
_ALL_YAMLS = sorted(
    list(_EXAMPLES_ROOT.glob("core/yaml/*.yaml"))
    + list(_EXAMPLES_ROOT.glob("aerospace/yaml/*.yaml"))
)


@pytest.mark.parametrize("yaml_path", _ALL_YAMLS, ids=lambda p: p.name)
def test_existing_yaml_passes_validation(yaml_path):
    """All existing YAML examples must pass validate_shapes."""
    config = load_yaml(yaml_path)
    validate_shapes(config)  # Should not raise
```

### Run commands
```bash
# New validation tests
python -m pytest tests/core/test_validate_shapes.py -v

# Existing tests still pass (regression)
python -m pytest tests/core/test_mvp.py -v
python -m pytest tests/core/test_graph.py -v
```
