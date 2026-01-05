# Strict Batching Implementation Plan

**Goal:** Enforce strict `[B, K]` tensor format for ALL inputs to primitives and operations.
- No auto-conversion of Python types (except in YAML preprocessing via `tensorify_shape_def()`)
- No broadcasting (all batch sizes must match exactly)
- Single-source-of-truth validation utilities
- YAML batch_size support

---

## User Decisions

- **No helpers**: Pure tensors only, auto-conversion via YAML ingestion
- **No defaults**: All parameters required (explicit over implicit)
- **Test strategy**: Update tests as we go, not in separate phase
- **YAML batch_size**: Include in this task - definable in bounds section
- **2D validation helpers**: Validate tensors inside helper functions too
- **Batch params in YAML**: Scalar values repeat to match batch_size

---

## Current State Analysis

### Input Paths
1. **YAML Path:** YAML → `substitute_params()` (Python types) → `tensorify_shape_def()` (tensors) → primitives
2. **Python API Path:** User passes tensors directly → primitives (NO auto-conversion)

### Current Functions (7 - redundant)
| Function | Auto-converts | Broadcasting | Used By |
|----------|---------------|--------------|---------|
| `ensure_tensor()` | Yes | N/A | misc |
| `ensure_batched_tensor()` | Yes | N/A | primitives, transforms |
| `tensorify_shape_def()` | Yes | N/A | YAML preprocessing |
| `get_batch_size()` | N/A | Yes | primitives, translate |
| `get_batch_size_from_tensors()` | N/A | Yes | formula primitives |
| `broadcast_to_batch_size()` | N/A | N/A | primitives |
| `validate_batch_sizes()` | N/A | No (strict) | boolean ops |

### Target Functions (3 core)
| Function | Auto-converts | Broadcasting |
|----------|---------------|--------------|
| `validate_tensor()` | **NO** | N/A |
| `get_batch_size()` | N/A | **NO** (strict) |
| `tensorify_shape_def()` | Yes (YAML only) | N/A |

---

## Phase 1: Refactor utils.py

### 1.1 Create `validate_tensor()` (NEW - replaces ensure_batched_tensor)

```python
def validate_tensor(x, vec_size: int, name: str = "parameter") -> Tensor:
    """
    Validate that input is a [B, K] tensor. NO auto-conversion.

    Args:
        x: Input (must be Tensor)
        vec_size: Expected K dimension
        name: Parameter name for error messages

    Returns:
        The input tensor unchanged (if valid)

    Raises:
        TypeError: If x is not a Tensor
        ValueError: If tensor shape is not [B, K]
    """
    if not isinstance(x, Tensor):
        raise TypeError(
            f"{name} must be a Tensor with shape [B, {vec_size}], "
            f"got {type(x).__name__}.\n"
            f"For single value, use: torch.tensor([[value]])\n"
            f"For batched values, use: torch.tensor([[v1], [v2], ...])"
        )

    if x.dim() != 2:
        raise ValueError(
            f"{name} must be [B, {vec_size}] format, got shape {list(x.shape)}.\n"
            f"For single value, use: torch.tensor([[value]])\n"
            f"For batched values, use: values.unsqueeze(1)"
        )

    if x.shape[1] != vec_size:
        raise ValueError(
            f"{name} must have K={vec_size}, got shape {list(x.shape)}.\n"
            f"Expected [B, {vec_size}] format."
        )

    return x
```

### 1.2 Refactor `get_batch_size()` (MODIFY - remove broadcasting)

```python
def get_batch_size(*items, names: List[str] = None) -> int:
    """
    Get batch size from tensors and/or shapes. All must match EXACTLY.

    NO broadcasting - if one item has B=5, all must have B=5.

    Args:
        *items: Tensors [B, K] or Shape objects
        names: Optional param names for error messages

    Returns:
        Common batch size (int >= 1)

    Raises:
        ValueError: If batch sizes don't all match
    """
    from torchcad.core import Shape

    if not items:
        raise ValueError("No items provided")

    batch_sizes = []
    for item in items:
        if isinstance(item, Shape):
            if item.batch_size is None:
                raise ValueError("Shape has batch_size=None (internal error)")
            batch_sizes.append(item.batch_size)
        elif isinstance(item, Tensor):
            batch_sizes.append(item.shape[0])
        else:
            raise TypeError(f"Expected Tensor or Shape, got {type(item).__name__}")

    unique = set(batch_sizes)
    if len(unique) > 1:
        if names:
            details = ", ".join(f"{n}={b}" for n, b in zip(names, batch_sizes))
        else:
            details = str(batch_sizes)
        raise ValueError(
            f"Batch size mismatch: {details}. "
            f"All parameters must have the same batch size."
        )

    return batch_sizes[0]
```

### 1.3 Update `tensorify_shape_def()` (ADD batch_size parameter)

```python
def tensorify_shape_def(shape_def: Dict, batch_size: int = 1) -> Dict:
    """
    Convert Python types → [B, K] tensors in shape definition.

    This is the ONLY place where auto-conversion happens.
    Used by YAML loading path, not direct Python API.

    Args:
        shape_def: Shape definition dict (after substitute_params)
        batch_size: Target batch size (from YAML bounds section)

    Returns:
        Shape definition with all numerics converted to [batch_size, K] tensors

    Rules:
        - Scalars (int, float) → [batch_size, 1] tensor (value repeated)
        - Lists of numbers → [batch_size, K] tensor (values repeated)
        - Tensors → pass through unchanged (must already be [B, K])
    """

    def tensorify_value(x):
        if isinstance(x, Tensor):
            return x  # Already tensor, pass through

        elif isinstance(x, (int, float)):
            # Scalar → [batch_size, 1] with repeated value
            return torch.tensor([[float(x)]] * batch_size, dtype=torch.float32)

        elif isinstance(x, (list, tuple)):
            if all(isinstance(elem, (int, float)) for elem in x):
                # Pure numeric list → [batch_size, K] with repeated row
                row = [float(elem) for elem in x]
                return torch.tensor([row] * batch_size, dtype=torch.float32)
            # ... handle mixed lists (existing logic)

        elif isinstance(x, dict):
            return {k: tensorify_value(v) for k, v in x.items()}

        else:
            return x  # String, bool, None - pass through

    return tensorify_value(shape_def)
```

### 1.4 Functions to REMOVE

- `ensure_tensor()` - No longer needed
- `ensure_batched_tensor()` - Replaced by `validate_tensor()` + `tensorify_shape_def()`
- `get_batch_size_from_tensors()` - Merged into `get_batch_size()`
- `broadcast_to_batch_size()` - No longer needed (no broadcasting)

### 1.5 Keep `validate_batch_sizes()` for Shape-only validation

Rename to clarify purpose - used by boolean operations.

---

## Phase 1b: YAML batch_size Support

### YAML Format Change

```yaml
bounds:
  x: [-2.0, 2.0]
  y: [-2.0, 2.0]
  z: [-2.0, 2.0]
  resolution: 512
  batch_size: 1  # NEW - optional, defaults to 1

params:
  radius: 1.0  # Will become [batch_size, 1] tensor with value repeated
```

### loader.py Changes

```python
def validate_config(config: Dict[str, Any]) -> None:
    """Validate configuration has required fields."""
    # ... existing validation ...

    # Validate batch_size (optional, defaults to 1)
    bounds = config["bounds"]
    if "batch_size" in bounds:
        batch_size = bounds["batch_size"]
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError(
                f"batch_size must be a positive integer, got: {batch_size}"
            )
```

### program.py Changes

Pass batch_size through the shape building pipeline:

```python
def _build_single_shape(self, shape_def: dict, batch_size: int) -> Shape:
    # 1. Tensorify with batch_size from bounds
    shape_def = tensorify_shape_def(shape_def, batch_size=batch_size)
    # 2. Build shape (all values are now [B, K] tensors)
    return self._dispatch_shape(shape_def)
```

---

## Phase 2: Update primitives.py

### Pattern for ALL primitives

```python
def sphere(radius: Tensor, center: Tensor) -> Shape:
    """
    Create a sphere SDF.

    Args:
        radius: [B, 1] tensor - REQUIRED
        center: [B, 3] tensor - REQUIRED

    Returns:
        Shape with batch_size=B
    """
    # 1. Validate inputs are tensors with correct shape
    radius_t = validate_tensor(radius, vec_size=1, name="radius")
    center_t = validate_tensor(center, vec_size=3, name="center")

    # 2. Get batch size (strict - all must match)
    batch_size = get_batch_size(radius_t, center_t, names=["radius", "center"])

    # 3. Build SDF (unchanged)
    def sdf_fn(p: Tensor) -> Tensor:
        r = radius_t.to(p.device)
        c = center_t.to(p.device)
        p_exp = p.unsqueeze(0)  # [1, N, 3]
        c_exp = c.unsqueeze(1)  # [B, 1, 3]
        r_exp = r.unsqueeze(1)  # [B, 1, 1]
        dist = torch.norm(p_exp - c_exp, dim=-1) - r_exp.squeeze(-1)
        return dist  # [B, N]

    return Shape(sdf_fn, batch_size=batch_size)
```

### Primitives to Update

| Primitive | Parameters | Notes |
|-----------|------------|-------|
| `sphere` | `radius: [B,1]`, `center: [B,3]` | Remove default center |
| `box` | `size: [B,3]`, `center: [B,3]` OR `min: [B,3]`, `max: [B,3]` | |
| `box_sharp` | Same as box | |
| `circle` | `radius: [B,1]`, `center: [B,2]`, `plane: str` | |
| `rectangle` | `size: [B,2]`, `center: [B,2]`, `plane: str` OR min/max | |
| `rectangle_sharp` | Same as rectangle | |
| `formula3d` | `**params` where each param is `[B,1]` | |
| `formula2d` | Same + `plane: str` | |

---

## Phase 3: Update operations.py

### 3.1 Boolean Operations (union, intersection, difference)

Already use `validate_batch_sizes()` which is strict. **NO CHANGES NEEDED.**

### 3.2 Smooth Boolean Operations

Add tensor validation for `k` parameter:

```python
def smooth_union(*shapes: Shape, k: Tensor) -> Shape:
    """
    Args:
        k: Blend sharpness [1, 1] tensor (scalar, must be > 0)
    """
    # Validate k is a scalar tensor
    k_t = validate_tensor(k, vec_size=1, name="k")

    if k_t.shape[0] != 1:
        raise ValueError(
            f"smooth_union k must be [1, 1], got batch_size={k_t.shape[0]}. "
            f"Batched k values not supported."
        )

    if k_t.item() <= 0:
        raise ValueError(f"k must be > 0, got {k_t.item()}")

    # Validate shapes (existing logic)
    batch_size = validate_batch_sizes(list(shapes), "smooth_union")
    # ... rest unchanged
```

Same pattern for `smooth_intersection()` and `smooth_difference()`.

### 3.3 Transform Operations

| Operation | Parameters | Batching Support |
|-----------|------------|------------------|
| `translate` | `offset: [B, 3]` | Full - must match shape.batch_size |
| `rotate` | `angle: [1, 1]` | Scalar only |
| `mirror` | `offset: [1, 1]` | Scalar only |
| `extrude` | `min: [B, 1]`, `max: [B, 1]` | Full - must match shape.batch_size |
| `revolve` | `start_angle: [1, 1]`, `end_angle: [1, 1]` | Scalar only |

#### translate()

```python
def translate(shape: Shape, offset: Tensor) -> Shape:
    # Validate 2D shape translation constraint
    _validate_2d_translation(shape, offset)  # This also validates tensor

    offset_t = validate_tensor(offset, vec_size=3, name="offset")

    # Strict batch matching
    if shape.batch_size != offset_t.shape[0]:
        raise ValueError(
            f"translate batch mismatch: shape.batch_size={shape.batch_size}, "
            f"offset batch_size={offset_t.shape[0]}"
        )

    batch_size = shape.batch_size
    # ... rest unchanged
```

#### 2D Validation Helpers

Update `_validate_2d_translation()` to validate tensor:

```python
def _validate_2d_translation(shape: Shape, offset: Tensor) -> None:
    """Validate 2D shape is translated within its plane."""
    if shape.plane is None:
        return  # 3D shape

    # Validate offset is a tensor
    offset_t = validate_tensor(offset, vec_size=3, name="offset")

    perpendicular = PLANE_PERPENDICULAR_AXIS[shape.plane]
    perp_idx = AXIS_TO_INDEX[perpendicular]

    # Check all batch items have zero perpendicular component
    perp_values = offset_t[:, perp_idx].abs()
    if perp_values.max() > 1e-6:
        raise ValueError(
            f"Cannot translate {shape.plane.upper()}-plane shape in "
            f"{perpendicular.upper()} direction."
        )
```

---

## Phase 4: Update program.py

### YAML Loading Flow

```
YAML file
    ↓ yaml.safe_load()
Python dict with literals
    ↓ validate_config() - validates batch_size
    ↓ substitute_params()
Python dict with param values
    ↓ tensorify_shape_def(batch_size=B)  ← CONVERSION HAPPENS HERE
Dict with [B, K] tensors
    ↓ _build_single_shape()
Shape object
```

### Key Changes

1. Extract `batch_size` from `config['bounds']` (default 1)
2. Pass `batch_size` to `tensorify_shape_def()`
3. Ensure all shapes are built with correct batch dimension

### Python API

```python
# Users must use explicit tensors - no auto-conversion
import torch

s = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0, 0.0]]))

# Batched example
s_batch = sphere(
    radius=torch.tensor([[1.0], [1.5], [2.0]]),
    center=torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]]),
)
```

---

## Phase 5: Testing

### Strategy: Update tests as we go

After modifying each file, immediately update its tests.

### Test Categories

**1. Positive tests (valid tensor inputs)**
```python
def test_sphere_valid():
    s = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0, 0.0]]))
    assert s.batch_size == 1
```

**2. Negative tests (invalid inputs rejected)**
```python
def test_sphere_rejects_float():
    with pytest.raises(TypeError, match="must be a Tensor"):
        sphere(radius=1.0, center=torch.tensor([[0.0, 0.0, 0.0]]))


def test_sphere_rejects_wrong_shape():
    with pytest.raises(ValueError, match="must be.*format"):
        sphere(
            radius=torch.tensor([1.0]),  # [1] not [1,1]
            center=torch.tensor([[0.0, 0.0, 0.0]]),
        )


def test_sphere_rejects_batch_mismatch():
    with pytest.raises(ValueError, match="Batch size mismatch"):
        sphere(
            radius=torch.tensor([[1.0], [2.0]]),  # B=2
            center=torch.tensor([[0.0, 0.0, 0.0]]),  # B=1
        )
```

**3. YAML integration tests**
```python
def test_yaml_with_batch_size():
    # YAML with batch_size: 3
    prog = CADProgram.load("examples/core/yaml/batched_sphere.yaml")
    assert prog._batch_size == 3
    mesh = prog.mesh(backend="skimage")
    assert len(mesh) == 3  # 3 meshes
```

**4. Boolean operation tests**
```python
def test_union_strict_batch_sizes():
    s1 = sphere(
        radius=torch.tensor([[1.0], [2.0]]),
        center=torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]),
    )  # B=2

    s2 = sphere(
        radius=torch.tensor([[0.5]]), center=torch.tensor([[0.0, 0.0, 0.0]])
    )  # B=1

    with pytest.raises(ValueError, match="same batch size"):
        union(s1, s2)
```

---

## Phase 6: Documentation Updates

### Files to Update

1. **batching_reference.md** - Update all examples to tensor format, document strict rules
2. **CLAUDE.md** - Update "Adding New Primitives" section
3. **README.md** - Update usage examples
4. Docstrings in `utils.py`, `primitives.py`, `operations.py`

---

## Critical Files

| File | Changes |
|------|---------|
| `torchcad/utils.py` | Replace 7 functions with 3 core, add batch_size to tensorify |
| `torchcad/loader.py` | Add batch_size validation in bounds |
| `torchcad/stdlib/primitives.py` | All primitives use `validate_tensor()` + `get_batch_size()` |
| `torchcad/stdlib/operations.py` | Add validation to smooth booleans, transforms, 2D helpers |
| `torchcad/program.py` | Pass batch_size through pipeline |
| `tests/test_mvp.py` | Update all tests to use tensor format |

---

## Verification

1. **Unit tests pass:** `python -m pytest tests/`
2. **YAML examples work:** `python -c "from torchcad import CADProgram; p = CADProgram.load('examples/core/yaml/sphere.yaml'); p.mesh(backend='skimage')"`
3. **Batch validation works:** Test that mismatched batch sizes raise clear errors
4. **Python API rejects non-tensors:** `sphere(radius=1.0, ...)` raises TypeError
5. **YAML batch_size works:** Load YAML with `batch_size: 5`, verify shapes have B=5

---

## Summary

| Before | After |
|--------|-------|
| 7 util functions | 3 core functions |
| Auto-conversion everywhere | Only in `tensorify_shape_def()` |
| Broadcasting (B=1 → B=N) | Strict matching only |
| Mixed validation patterns | Single `validate_tensor()` + `get_batch_size()` |
| No YAML batch_size | `batch_size` in bounds section |

## Breaking Changes

| Area | Before | After |
|------|--------|-------|
| Primitive params | `radius=1.0` allowed | Must be `torch.tensor([[1.0]])` |
| Default values | `center=(0,0,0)` default | All params required |
| Broadcasting | B=1 broadcasts to B=N | All must match exactly |
| Smooth boolean k | `k=5.0` allowed | Must be `torch.tensor([[5.0]])` |
| Transform params | `offset=[1,0,0]` allowed | Must be tensor |

---

## Additional Implementation Details

### Test Files to Update

| File | Description |
|------|-------------|
| `tests/test_mvp.py` | Main test file (60KB, most tests) |
| `tests/test_formula.py` | Formula primitive tests |
| `tests/test_utils_batched.py` | Utils batching tests - **may need significant changes** |
| `tests/test_flexicubes.py` | FlexiCubes backend tests |
| `tests/test_volume_surface_area.py` | Geometry computation tests |
| `tests/differentiability_tests.py` | Gradient tests |

### Example YAML Files (30 files in `/examples/core/yaml/`)

All existing YAML files should continue working because `tensorify_shape_def()` handles conversion. No YAML changes needed unless adding `batch_size`.

Key examples:
- `sphere.yaml`, `box.yaml` - Basic primitives
- `union.yaml`, `intersection.yaml`, `difference.yaml` - Boolean ops
- `smooth_union.yaml`, `smooth_intersection.yaml`, `smooth_difference.yaml` - Smooth booleans
- `translate.yaml`, `rotate.yaml`, `mirror.yaml` - Transforms
- `cylinder.yaml`, `revolve_*.yaml` - 2D→3D operations
- `formula_*.yaml` - Formula primitives (8 files)

### expression.py (Formula Parser)

File: `torchcad/expression.py`

The formula parser uses `ensure_batched_tensor()` internally for params. This needs updating:
- Change to expect tensors are already [B, K] format (from `tensorify_shape_def`)
- Or keep internal conversion since it's called from primitives

**Recommendation:** Since `formula3d`/`formula2d` receive pre-tensorified params from YAML path, expression.py should expect [B, K] tensors.

### __init__.py Exports

Current exports: `CADProgram`, `MeshResult`

No changes needed - utils functions are not in public API.

### Edge Cases to Handle

1. **Mixed lists in tensorify**: Lists containing tensors + literals (already handled)
2. **Nested shape references**: Shapes referencing other shapes in YAML
3. **with_params() method**: `CADProgram.with_params()` for runtime param override - needs tensor input
4. **Visualization**: `prog.visualize()` should work unchanged

### Migration Guide for Users

```python
# BEFORE (Python API)
s = sphere(radius=1.0, center=[0, 0, 0])

# AFTER (Python API)
import torch

s = sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0, 0.0]]))

# YAML - No changes needed (tensorify handles conversion)
# bounds:
#   batch_size: 1  # optional, defaults to 1
```

### Implementation Order (Recommended)

1. `utils.py` - Foundation (validate_tensor, get_batch_size, tensorify updates)
2. `loader.py` - batch_size validation
3. `primitives.py` - Update all primitives
4. `operations.py` - Update operations + 2D helpers
5. `program.py` - Pass batch_size through pipeline
6. `expression.py` - Update if needed
7. Tests - Update as each file is modified

### Running Tests

```bash
cd /Users/taebersold/Code/TorchCAD
source .venv/bin/activate
python -m pytest tests/ -v
```

### Quick Smoke Test

```bash
python -c "
from torchcad import CADProgram
p = CADProgram.load('examples/core/yaml/sphere.yaml')
m = p.mesh(backend='skimage')
print(f'Vertices: {m.vertices.shape}')
"
```
