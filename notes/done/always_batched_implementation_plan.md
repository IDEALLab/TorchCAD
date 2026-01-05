# Always-Batched Architecture Implementation Plan

## Overview

Replace dual-path batching system (where `batch_size` can be `None`) with always-batched architecture where `batch_size` is always an integer >= 1.

**Key Decisions:**
- SDF output is ALWAYS `[B, N]`, even for `B=1` (no squeezing)
- MeshResult uses **lists of tensors** (not padded) for varying mesh sizes
- Visualization REQUIRES `batch_idx` parameter (even for `B=1`)

## Tensor Format Rules

**User inputs must follow `[B, K]` format:**
- K=1 for scalars (radius, angle, min, max, etc.)
- K=2 for 2D vectors (in-plane centers, offsets)
- K=3 for 3D vectors (spatial centers, offsets)
- B=1 for single shape
- B>1 for batched shapes

**Examples:**
```python
# Correct - explicit [B, K] format
sphere(radius=torch.tensor([[1.0]]), center=torch.tensor([[0, 0, 0]]))

# Correct - Python types auto-converted
sphere(radius=1.0, center=[0, 0, 0])

# WRONG - tensors must be explicit [B, K]
sphere(radius=torch.tensor(1.0), center=torch.tensor([0, 0, 0]))
# Raises: "radius must be [B, 1], got shape []. Use torch.tensor([[1.0]])"

# Batched parameters - MUST be [B, K]
radii = torch.linspace(0.5, 2.0, 100).unsqueeze(1)  # [100, 1] not [100]
sphere(radius=radii, center=torch.tensor([[0, 0, 0]]))
```

**YAML auto-conversion:**
```yaml
params:
  radius: 1.0        # Auto-converts to [1, 1]
  center: [0, 0, 0]  # Auto-converts to [1, 3]
```

**Meshing exception:**
- Input points: `[N, 3]` (no batch dimension)
- SDF output: `[B, N]` (batched over shapes, not points)

---

## Critical Files to Modify

### Phase 1: Core Infrastructure
- `torchcad/utils.py` - Add `ensure_batched_tensor()`, update `get_batch_size_from_tensors()`
- `tests/test_utils_batched.py` - New test file for batched utilities

### Phase 2: Primitives
- `torchcad/stdlib/primitives.py` - Refactor all primitives (sphere, circle, box, rectangle)

### Phase 3: Operations
- `torchcad/stdlib/operations.py` - Refactor translate, extrude

### Phase 4: Meshing & Visualization
- `torchcad/mesh.py` - Update MeshResult dataclass, update extraction logic
- `torchcad/render.py` - Update visualization to require batch_idx

### Phase 5: CADProgram
- `torchcad/program.py` - Add parameter normalization

### Phase 6: Tests & Docs
- `tests/test_mvp.py` - Update all tests for `[B, N]` output
- `documentation/plan.md` - Document architecture decision
- `README.md` - Update examples

---

## Detailed Implementation Steps

### Phase 1: Core Infrastructure

#### Step 1.1: Add `ensure_batched_tensor()` to utils.py

**Location:** `torchcad/utils.py` (add new function)

```python
def ensure_batched_tensor(x, vec_size: int, dtype=torch.float32) -> Tensor:
    """
    Convert input to [B, K] format where K=vec_size.

    RULES:
    - Python types (float, int, list, tuple) are AUTO-CONVERTED
    - Tensors MUST already be in [B, K] format (strict validation)

    Args:
        x: Input (number, list, tuple, or Tensor)
        vec_size: Expected K dimension (1 for scalar, 2 for 2D, 3 for 3D)
        dtype: Target dtype for Python type conversion

    Returns:
        Tensor with shape [B, K] where B >= 1

    Raises:
        ValueError: If tensor is not in [B, K] format (with helpful message)

    Examples:
        >>> # Python types - auto-converted
        >>> ensure_batched_tensor(1.0, vec_size=1)
        tensor([[1.0]])  # [1, 1]

        >>> ensure_batched_tensor([0, 0, 0], vec_size=3)
        tensor([[0., 0., 0.]])  # [1, 3]

        >>> # Tensors - must be explicit [B, K]
        >>> ensure_batched_tensor(torch.tensor([[1.0]]), vec_size=1)
        tensor([[1.0]])  # [1, 1] - correct

        >>> ensure_batched_tensor(torch.tensor([1.0]), vec_size=1)
        ValueError: radius must be [B, 1] format, got shape [1].
        For batched parameters, use: torch.linspace(...).unsqueeze(1)
    """
    if isinstance(x, Tensor):
        # Tensors MUST be [B, K] format - no auto-conversion
        if x.dim() != 2:
            raise ValueError(
                f"Tensor must be [B, {vec_size}] format, got shape {list(x.shape)}.\n"
                f"For single value, use: torch.tensor([[value]])\n"
                f"For batched values, use: torch.linspace(...).unsqueeze(1)"
            )

        if x.shape[1] != vec_size:
            raise ValueError(
                f"Tensor must have K={vec_size}, got shape {list(x.shape)}.\n"
                f"Expected [B, {vec_size}] format."
            )

        return x  # Already [B, K]

    else:
        # Python types - auto-convert to [1, K]
        if isinstance(x, (int, float)):
            # Scalar → [1, 1]
            if vec_size != 1:
                raise ValueError(
                    f"Scalar value provided but vec_size={vec_size}. "
                    f"Expected {vec_size}-element list/tuple."
                )
            return torch.tensor([[float(x)]], dtype=dtype)

        elif isinstance(x, (list, tuple)):
            # List/tuple → [1, K]
            if len(x) != vec_size:
                raise ValueError(
                    f"Expected {vec_size}-element list/tuple, got {len(x)} elements"
                )
            return torch.tensor([x], dtype=dtype)  # [1, K]

        else:
            raise TypeError(
                f"Expected number, list, tuple, or Tensor, got {type(x).__name__}"
            )
```

**Tests:** Create `tests/test_utils_batched.py`

```python
def test_ensure_batched_tensor_scalar():
    result = ensure_batched_tensor(1.0, vec_size=None)
    assert result.shape == (1,)


def test_ensure_batched_tensor_vector():
    result = ensure_batched_tensor([1, 2, 3], vec_size=3)
    assert result.shape == (1, 3)


def test_ensure_batched_tensor_already_batched():
    x = torch.tensor([1.0, 2.0, 3.0])
    result = ensure_batched_tensor(x, vec_size=None)
    assert result.shape == (3,)
```

#### Step 1.2: Update `get_batch_size_from_tensors()`

**Location:** `torchcad/utils.py` (replace existing function)

```python
def get_batch_size_from_tensors(*tensors, vec_size: int = 3) -> int:
    """
    Determine batch size from batched parameter tensors.

    NEW: Always returns int (never None). All tensors must be [B] or [B, D].

    Returns:
        Batch size B (always >= 1)

    Raises:
        ValueError: If batch sizes don't match or tensors not batched
    """
    if not tensors:
        raise ValueError("No tensors provided")

    batch_sizes = []
    for i, t in enumerate(tensors):
        if t.dim() == 0:
            raise ValueError(
                f"Tensor {i} is scalar (shape []). "
                f"All tensors must be batched [B] or [B, D]. "
                f"Use ensure_batched_tensor() to convert."
            )
        elif t.dim() == 1:
            batch_sizes.append(t.shape[0])  # [B]
        elif t.dim() == 2:
            batch_sizes.append(t.shape[0])  # [B, D]
        else:
            raise ValueError(f"Tensor {i} has invalid shape {list(t.shape)}")

    unique = set(batch_sizes)
    if len(unique) > 1:
        raise ValueError(f"Batch size mismatch: tensors have batch sizes {batch_sizes}")

    return batch_sizes[0]  # Always int, never None
```

#### Step 1.3: Update `validate_batch_sizes()` for Shapes

**Location:** `torchcad/utils.py` (update existing)

```python
def validate_batch_sizes(shapes: List, operation_name: str) -> int:
    """
    Validate all shapes have identical batch_size.

    NEW: Returns int (never None), raises if any shape has None.

    Returns:
        Common batch size (always int >= 1)
    """
    batch_sizes = [s.batch_size for s in shapes]

    # Check for None (shouldn't happen in new architecture)
    if any(bs is None for bs in batch_sizes):
        raise ValueError(
            f"{operation_name}() encountered shape with batch_size=None. "
            f"This is an internal error."
        )

    unique = set(batch_sizes)
    if len(unique) > 1:
        raise ValueError(
            f"{operation_name}() requires all shapes to have same batch size. "
            f"Got: {batch_sizes}"
        )

    return batch_sizes[0]
```

#### Step 1.4: Update `get_transform_batch_size()`

**Location:** `torchcad/utils.py` (update existing)

```python
def get_transform_batch_size(shape, *param_tensors, vec_size: int = 3) -> int:
    """
    Determine batch size for transform operations.

    NEW: Always returns int (never None).
    Validates that shape.batch_size matches parameter batch sizes.

    Args:
        shape: Input Shape object
        *param_tensors: Transform parameter tensors (must be [B, K] format)
        vec_size: Expected K dimension

    Returns:
        Common batch size (always >= 1)

    Raises:
        ValueError: If batch sizes don't match
    """
    batch_sizes = []

    # Shape's batch size (never None in new architecture)
    if shape.batch_size is None:
        raise ValueError(
            "Internal error: shape.batch_size is None. "
            "All shapes must have batch_size >= 1."
        )
    batch_sizes.append(shape.batch_size)

    # Parameter batch sizes
    if param_tensors:
        param_batch = get_batch_size_from_tensors(*param_tensors, vec_size=vec_size)
        batch_sizes.append(param_batch)

    # All must match
    unique = set(batch_sizes)
    if len(unique) > 1:
        raise ValueError(
            f"Transform batch size mismatch: "
            f"shape.batch_size={shape.batch_size}, "
            f"parameter batch_size={batch_sizes[1] if len(batch_sizes) > 1 else 'N/A'}"
        )

    return shape.batch_size  # Always int
```

---

### Phase 2: Refactor Primitives

#### Step 2.1: Refactor `sphere()`

**Location:** `torchcad/stdlib/primitives.py`, lines 398-455

**Pattern:**
```python
def sphere(radius, center=(0, 0, 0)) -> Shape:
    # Ensure [B, K] format
    radius_t = ensure_batched_tensor(radius, vec_size=1)  # [B, 1]
    center_t = ensure_batched_tensor(center, vec_size=3)  # [B, 3]

    # Validate and get batch size (always int)
    batch_size = get_batch_size_from_tensors(radius_t, center_t, vec_size=3)

    def sdf_fn(p: Tensor) -> Tensor:
        """Evaluate sphere SDF: [N, 3] → [B, N]"""
        r = radius_t.to(p.device)  # [B, 1]
        c = center_t.to(p.device)  # [B, 3]

        # ALWAYS batched - single path
        p_exp = p.unsqueeze(0)  # [1, N, 3]
        c_exp = c.unsqueeze(1)  # [B, 1, 3]
        r_exp = r.unsqueeze(1)  # [B, 1, 1]

        # Output is ALWAYS [B, N], no squeezing
        dist = torch.norm(p_exp - c_exp, dim=-1) - r_exp.squeeze(-1)
        return dist  # [B, N]

    return Shape(sdf_fn, batch_size=batch_size)
```

**Note:** All parameters are now [B, K] format:
- `radius_t`: `[B, 1]` not `[B]`
- `center_t`: `[B, 3]` as before

**Code reduction:** ~58 lines → ~35 lines (40% reduction)

#### Step 2.2: Refactor `circle()`

**Location:** `torchcad/stdlib/primitives.py`, lines 172-238

**Similar pattern to sphere**, extract 2D coords first.

#### Step 2.3: Refactor `_box_impl()`

**Location:** `torchcad/stdlib/primitives.py`, lines 458-539

**More complex due to Euclidean vs Chebyshev**, but same pattern.

#### Step 2.4: Refactor `_rectangle_impl()`

**Location:** `torchcad/stdlib/primitives.py`, lines 241-328

**Similar to box**, 2D version.

---

### Phase 3: Refactor Operations

#### Step 3.1: Refactor `translate()`

**Location:** `torchcad/stdlib/operations.py`, lines 668-716

**Challenge:** Must handle batched shape + batched offset

```python
def translate(shape: Shape, offset) -> Shape:
    offset_t = ensure_batched_tensor(offset, vec_size=3)  # [B, 3]
    batch_size = get_transform_batch_size(shape, offset_t, vec_size=3)

    def sdf_fn(p: Tensor) -> Tensor:
        off = offset_t.to(p.device)  # [B, 3]

        # ALWAYS batched
        p_exp = p.unsqueeze(0)  # [1, N, 3]
        off_exp = off.unsqueeze(1)  # [B, 1, 3]
        p_translated = p_exp - off_exp  # [B, N, 3]

        # Reshape for shape evaluation
        B, N, _ = p_translated.shape
        p_flat = p_translated.reshape(B * N, 3)
        result_flat = shape(p_flat)  # [shape.batch_size, B*N]

        # Reshape back to [B, N]
        # (Complex logic depending on shape.batch_size vs batch_size)
        # ...

        return result  # [B, N]

    return Shape(sdf_fn, batch_size=batch_size, plane=shape.plane)
```

#### Step 3.2: Refactor `extrude()`

**Location:** `torchcad/stdlib/operations.py`, lines 550-656

**Simpler than translate**, similar pattern.

---

### Phase 4: Update Meshing & Visualization

#### Step 4.1: Update MeshResult Dataclass

**Location:** `torchcad/mesh.py`, lines 18-73

**IMPORTANT DESIGN NOTE:**

MeshResult uses **lists of tensors** (not padded tensors) because:
- Different batch elements produce different mesh sizes (V_i varies)
- Padding would waste 2-10x memory for varying sizes
- Meshing backends (skimage, flexicubes) don't batch natively
- List-based approach: zero waste, simpler implementation

**FUTURE CONSIDERATION:** If we ever implement true batched meshing operations, MeshResult MUST be redesigned to use padded tensors `[B, V_max, 3]` with validity masks `[B, V_max]`. Document this in plan.md.

**New MeshResult:**

```python
@dataclass
class MeshResult:
    """
    Batched mesh result.

    Uses lists of tensors because mesh sizes vary per batch.

    FUTURE: If batched meshing is implemented, redesign to use:
    - vertices: Tensor [B, V_max, 3] (padded)
    - vertex_mask: Tensor [B, V_max] (validity mask)
    """

    # Lists of per-batch tensors (length = batch_size)
    vertices: List[Tensor]  # Each: [V_i, 3]
    faces: Optional[List[Tensor]]  # Each: [F_i, 3]
    tets: Optional[List[Tensor]]  # Each: [T_i, 4]

    # Metadata
    batch_size: int  # Always >= 1, never None
    L_dev: Optional[List[Tensor]]  # Each: scalar
    backend: str
    output_type: str
    xyz_min: Tuple[float, float, float]
    xyz_max: Tuple[float, float, float]
    resolution: int

    def __getitem__(self, idx: int) -> "MeshResult":
        """Extract single batch element."""
        if idx >= self.batch_size:
            raise IndexError(f"Index {idx} out of range")

        return MeshResult(
            vertices=[self.vertices[idx]],
            faces=[self.faces[idx]] if self.faces else None,
            tets=[self.tets[idx]] if self.tets else None,
            batch_size=1,
            L_dev=[self.L_dev[idx]] if self.L_dev else None,
            backend=self.backend,
            output_type=self.output_type,
            xyz_min=self.xyz_min,
            xyz_max=self.xyz_max,
            resolution=self.resolution,
        )

    def __iter__(self):
        """Tuple unpacking returns lists of tensors."""
        if self.faces is not None:
            return iter((self.vertices, self.faces))
        elif self.tets is not None:
            return iter((self.vertices, self.tets))
        else:
            raise ValueError("MeshResult has neither faces nor tets")
```

#### Step 4.2: Update Mesh Extraction Logic

**Location:** `torchcad/mesh.py`, functions that call `sdf_fn`

**Changes:**
- Remove `if batch_size is None:` branches
- Always loop over batch dimension
- Construct MeshResult with lists

```python
# Evaluate SDF
sdf_values = sdf_fn(grid_verts_world)  # ALWAYS [B, V]

# Extract per-batch (loop because backends don't batch)
vertices_list = []
faces_list = []
L_dev_list = []

for b in range(batch_size):
    result_b = extract_single_mesh(sdf_values[b], ...)
    vertices_list.append(result_b.vertices)
    faces_list.append(result_b.faces)
    if result_b.L_dev is not None:
        L_dev_list.append(result_b.L_dev)

# Construct batched result
return MeshResult(
    vertices=vertices_list,
    faces=faces_list,
    batch_size=batch_size,
    L_dev=L_dev_list if L_dev_list else None,
    ...
)
```

#### Step 4.3: Update Volume & Surface Area Computation

**Location:** `torchcad/mesh_metrics.py` (or wherever these functions are)

Volume and surface area must return `[B]` tensors, looping over MeshResult lists:

```python
def compute_volume(mesh_result: MeshResult) -> Tensor:
    """
    Compute volume for batched meshes.

    Args:
        mesh_result: Batched mesh result with lists of per-batch meshes

    Returns:
        Tensor [B] with volume for each batch element
    """
    volumes = []

    for b in range(mesh_result.batch_size):
        # Extract single batch mesh
        verts_b = mesh_result.vertices[b]  # [V_b, 3]

        # Compute volume (existing logic)
        if mesh_result.tets is not None and mesh_result.tets[b] is not None:
            vol_b = _compute_volume_from_tets(verts_b, mesh_result.tets[b])
        else:
            vol_b = _compute_volume_from_mesh(verts_b, mesh_result.faces[b])

        volumes.append(vol_b)

    return torch.stack(volumes)  # [B]


def compute_surface_area(mesh_result: MeshResult) -> Tensor:
    """
    Compute surface area for batched meshes.

    Args:
        mesh_result: Batched mesh result with lists of per-batch meshes

    Returns:
        Tensor [B] with surface area for each batch element
    """
    areas = []

    for b in range(mesh_result.batch_size):
        # Extract single batch mesh
        verts_b = mesh_result.vertices[b]  # [V_b, 3]
        faces_b = mesh_result.faces[b]  # [F_b, 3]

        # Compute area (existing logic)
        area_b = _compute_surface_area_from_mesh(verts_b, faces_b)
        areas.append(area_b)

    return torch.stack(areas)  # [B]
```

**Usage example:**
```python
# Single shape
mesh = prog.mesh(...)  # batch_size=1
volume = prog.compute_volume(mesh)  # [1]
print(f"Volume: {volume[0].item()}")

# Batched shapes
radii = torch.linspace(0.5, 2.0, 10).unsqueeze(1)  # [10, 1]
prog_batch = prog.with_params(radius=radii)
meshes = prog_batch.mesh(...)  # batch_size=10
volumes = prog_batch.compute_volume(meshes)  # [10]
print(f"Volumes: {volumes}")
```

#### Step 4.4: Update Visualization

**Location:** `torchcad/render.py`

**Breaking change:** Visualization now REQUIRES `batch_idx` parameter.

```python
def visualize(
    mesh_result: MeshResult,
    batch_idx: int,  # REQUIRED
    origin: bool = True,
    show_bounds: bool = True,
    **kwargs,
) -> None:
    """
    Visualize single batch element.

    Args:
        mesh_result: Batched mesh result
        batch_idx: Which batch to visualize (0 to B-1)

    Example:
        >>> mesh = prog.mesh(...)  # batch_size=10
        >>> prog.visualize(mesh, batch_idx=0)
    """
    if batch_idx >= mesh_result.batch_size:
        raise IndexError(
            f"batch_idx={batch_idx} out of range "
            f"for batch_size={mesh_result.batch_size}"
        )

    # Extract single batch
    verts = mesh_result.vertices[batch_idx]
    faces = mesh_result.faces[batch_idx] if mesh_result.faces else None

    # ... visualization logic ...
```

---

### Phase 5: Update CADProgram

#### Step 5.1: Add Parameter Normalization

**Location:** `torchcad/program.py`

**Add method:**

```python
def _normalize_params_to_batched(self, params: Dict[str, Any]) -> Dict[str, Tensor]:
    """
    Convert YAML parameters to [B, K] format.

    RULES:
    - Python scalars (float, int) → [1, 1]
    - Python lists/tuples → [1, K]
    - Tensors passed through AS-IS (must already be [B, K])

    Args:
        params: Raw parameter dict from YAML or with_params()

    Returns:
        Dict with all values as [B, K] tensors

    Note:
        Tensors from with_params() must be [B, K] format.
        Validation happens in primitives via ensure_batched_tensor().
    """
    normalized = {}

    for key, value in params.items():
        if isinstance(value, Tensor):
            # Tensors passed through - must be [B, K]
            # Validation in primitives
            normalized[key] = value

        elif isinstance(value, (int, float)):
            # Python scalar → [1, 1]
            normalized[key] = torch.tensor([[float(value)]], dtype=torch.float32)

        elif isinstance(value, (list, tuple)):
            # Python list → [1, K]
            normalized[key] = torch.tensor([value], dtype=torch.float32)

        else:
            # Other types (strings, etc.) pass through
            normalized[key] = value

    return normalized
```

**Example:**
```python
# YAML params (auto-converted)
{"radius": 1.0, "center": [0, 0, 0]}
# →
{"radius": tensor([[1.0]]), "center": tensor([[0.0, 0.0, 0.0]])}

# with_params tensors (passed through, validated later)
prog.with_params(radius=torch.linspace(0.5, 2.0, 10).unsqueeze(1))
# radius is [10, 1] - passed through, validated in sphere()
```

**Update `__init__`:**

```python
def __init__(self, config: Dict[str, Any], params: Dict[str, Any]):
    validate_config(config)
    self.config = config

    # NEW: Normalize to batched format
    self.params = self._normalize_params_to_batched(params)

    # ... rest ...
```

---

### Phase 6: Update Tests & Documentation

#### Step 6.1: Update All Tests

**Files:** `tests/test_mvp.py` and any others

**Change pattern:**

```python
# OLD
distances = shape(points)
assert distances.shape == (100,)  # [N]

# NEW
distances = shape(points)
assert distances.shape == (1, 100)  # [B, N]
assert shape.batch_size == 1
```

#### Step 6.2: Update Documentation

**Files to update:**

1. **`documentation/plan.md`** - Add section on always-batched architecture:

```markdown
## Always-Batched Architecture (2026-01-12)

**Design Decision:** All shapes, primitives, and operations use batched format internally.

**Key Changes:**
- `batch_size` is always an int >= 1 (never None)
- SDF output is always `[B, N]` (no squeezing for B=1)
- MeshResult always contains lists of per-batch tensors
- Visualization requires explicit `batch_idx` parameter

**Rationale:**
- 50% code reduction (no dual paths)
- Better error messages (validate at entry)
- Simpler maintenance
- Clearer semantics

**MeshResult Design:**
Currently uses lists of tensors (not padded) because:
- Mesh sizes vary per batch (V_i differs)
- Padding would waste 2-10x memory
- Meshing backends don't batch natively

**FUTURE CONSIDERATION:** If we implement true batched meshing operations,
MeshResult must be redesigned to use padded tensors [B, V_max, 3] with
validity masks [B, V_max]. This is a known limitation of the current design.
```

2. **`README.md`** - Update examples:

```python
# NEW OUTPUT FORMAT
s = sphere(radius=1.0)
distances = s(points)  # Shape: [1, N] not [N]

# Batched shapes
radii = torch.tensor([0.5, 1.0, 1.5])
s = sphere(radius=radii)
distances = s(points)  # Shape: [3, N]

# Visualization requires batch_idx
mesh = prog.mesh(...)
prog.visualize(mesh, batch_idx=0)
```

3. **`documentation/migration_always_batched.md`** - New file:

```markdown
# Migration Guide: Always-Batched Architecture

## Breaking Changes

1. **SDF output is now [B, N] instead of [N]**
2. **Visualization requires batch_idx parameter**
3. **MeshResult uses lists of tensors**

## Migration Examples

### SDF Evaluation
```python
# OLD
distances = shape(points)  # [N]

# NEW
distances = shape(points)  # [1, N]
# To get [N], access first batch:
distances = shape(points)[0]
```

### Visualization
```python
# OLD
prog.visualize(mesh)

# NEW
prog.visualize(mesh, batch_idx=0)
```

### Mesh Access
```python
# OLD
verts, faces = mesh  # verts: [V, 3]

# NEW
verts, faces = mesh  # verts: List[Tensor]
verts[0]  # First batch: [V_0, 3]
```
```

---

## Breaking Changes Summary

### User-Facing API Changes

1. **SDF Output Shape**
   - Old: `[N]` for single shape
   - New: `[1, N]` for single shape
   - Migration: Access `result[0]` or handle `[B, N]` format

2. **Visualization**
   - Old: `prog.visualize(mesh)`
   - New: `prog.visualize(mesh, batch_idx=0)`
   - Migration: Add `batch_idx=0` parameter

3. **MeshResult Tuple Unpacking**
   - Old: `verts, faces = mesh` yields `[V, 3], [F, 3]`
   - New: `verts, faces = mesh` yields `List[Tensor], List[Tensor]`
   - Migration: Access `verts[0]` for single batch

---

## Testing Strategy

### Test Each Refactored Component

1. **Shape validation:**
   ```python
   def test_PRIM_output_always_batched():
       shape = primitive(scalar_params)
       result = shape(points)
       assert result.shape == (1, N)
       assert shape.batch_size == 1
   ```

2. **Batch size validation:**
   ```python
   def test_PRIM_batch_size_mismatch():
       with pytest.raises(ValueError, match="Batch size mismatch"):
           primitive(param1=[1, 2], param2=[1, 2, 3])
   ```

3. **Gradient flow:**
   ```python
   def test_PRIM_gradients():
       param = torch.tensor([1.0], requires_grad=True)
       shape = primitive(param)
       shape(points).sum().backward()
       assert param.grad is not None
   ```

---

## Execution Timeline

**Total Estimated Time:** 11-16 hours

1. **Phase 1: Infrastructure** (~2-3 hours)
   - Add `ensure_batched_tensor()` with tests
   - Update batch size functions

2. **Phase 2: Primitives** (~3-4 hours)
   - sphere, circle, box, rectangle
   - ~40% code reduction per primitive

3. **Phase 3: Operations** (~2-3 hours)
   - translate, extrude

4. **Phase 4: Meshing** (~2-3 hours)
   - Update MeshResult
   - Update extraction logic
   - Update visualization

5. **Phase 5: CADProgram** (~1 hour)
   - Add parameter normalization

6. **Phase 6: Tests & Docs** (~2-3 hours)
   - Update all tests
   - Update documentation
   - Write migration guide

---

## Success Criteria

- ✅ No `if batch_size is None:` branches remain
- ✅ All primitives use `ensure_batched_tensor()`
- ✅ All tests pass with `[B, N]` output
- ✅ Gradients flow correctly
- ✅ MeshResult always batched with lists
- ✅ Visualization requires batch_idx
- ✅ Documentation updated
- ✅ Migration guide written
- ✅ Code is simpler (~50% reduction in primitives)

---

## Verification Steps

1. **Run all tests:**
   ```bash
   python tests/test_mvp.py
   python tests/test_utils_batched.py
   ```

2. **Test end-to-end:**
   ```python
   from torchcad import CADProgram

   # Single shape
   prog = CADProgram.load("examples/core/yaml/sphere.yaml")
   mesh = prog.mesh(backend="flexicubes")
   assert mesh.batch_size == 1
   assert len(mesh.vertices) == 1
   prog.visualize(mesh, batch_idx=0)

   # Batched shapes
   radii = torch.linspace(0.5, 2.0, 10)
   prog_batch = prog.with_params(radius=radii)
   meshes = prog_batch.mesh(backend="flexicubes")
   assert meshes.batch_size == 10
   assert len(meshes.vertices) == 10
   prog_batch.visualize(meshes, batch_idx=0)
   ```

3. **Check gradients:**
   ```python
   radius = torch.tensor([1.0], requires_grad=True)
   prog_r = prog.with_params(radius=radius)
   mesh = prog_r.mesh(backend="flexicubes")
   area = prog_r.compute_surface_area(mesh)
   area[0].backward()  # Note: area is now [B]
   assert radius.grad is not None
   ```
