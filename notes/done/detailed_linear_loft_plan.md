# Linear Loft Operation - Detailed Implementation Plan

## Overview
Implement a `loft` operation that blends between two 2D shapes while sliding and rotating them through 3D space. Based on libfive's `loft_between` but extended with rotation support.

## Mathematical Formula (VERIFIED)

### Core Concept
- Two 2D shapes slide toward each other and rotate around their own current positions
- shape_start: slides from pos_start → pos_end, rotates from rotation_start → rotation_end
- shape_end: slides from pos_end → pos_start, rotates from rotation_end → rotation_start
- SDFs blend linearly with parameter t

### Formula Details

```python
# Interpolation parameter
t = (axis_coord - min) / (max - min)  # 0 at min, 1 at max

# Current transforms for shape_start
pos_a(t) = pos_start + t * (pos_end - pos_start)          # Slides forward
angle_a(t) = rotation_start + t * (rotation_end - rotation_start)

# Current transforms for shape_end
pos_b(t) = pos_end - t * (pos_end - pos_start)            # Slides backward
angle_b(t) = rotation_end - t * (rotation_end - rotation_start)

# For each world point p = [x, y, z]:
# 1. Extract axis coordinate (e.g., z for axis='z')
# 2. Compute t from axis coordinate
# 3. Extract in-plane coordinates based on plane (e.g., [x,y] for 'xy' plane)
# 4. For shape_start:
#    a) Translate to local frame: p_local_a = p_inplane - pos_a(t)
#    b) Rotate to local frame: p_rot_a = rotate_inverse(p_local_a, -angle_a(t))
#    c) Evaluate: sdf_a = shape_start(p_rot_a)
# 5. For shape_end:
#    a) Translate to local frame: p_local_b = p_inplane - pos_b(t)
#    b) Rotate to local frame: p_rot_b = rotate_inverse(p_local_b, -angle_b(t))
#    c) Evaluate: sdf_b = shape_end(p_rot_b)
# 6. Blend: sdf = (1-t) * sdf_a + t * sdf_b
# 7. Bounds clipping: result = max(axis_coord - max, max(min - axis_coord, sdf))
```

### Formula Verification

**At t=0 (min position):**
- pos_a = pos_start, angle_a = rotation_start → shape_start at its start state
- pos_b = pos_end, angle_b = rotation_end → shape_end at its end state
- Blend = 100% shape_start, 0% shape_end

**At t=1 (max position):**
- pos_a = pos_end, angle_a = rotation_end → shape_start reached end state
- pos_b = pos_start, angle_b = rotation_start → shape_end reached start state
- Blend = 0% shape_start, 100% shape_end

**At t=0.5 (midpoint):**
- Both shapes at midpoint: (pos_start + pos_end) / 2
- Both shapes at mid-angle: (rotation_start + rotation_end) / 2
- Blend = 50% shape_start, 50% shape_end

### Rotation Around Current Position

**Design Decision:** Each shape rotates around its **current position** as it slides, not around a fixed point.

**Rationale for No `rotation_center` Parameter:**
- **Natural Behavior**: When shapes slide and rotate, rotating around their own position creates intuitive twisting/spiraling motion
- **No Orbiting**: A fixed rotation_center would cause shapes to orbit around that point, which is rarely the desired behavior
- **Simpler Mental Model**: "Shape moves here and rotates in place" is easier to understand than "shape moves here while rotating around point X"
- **Consistency**: Matches how real-world objects behave when twisted along a path
- **Flexibility**: Users can pre-translate shapes if they need rotation around a specific point

**Implementation:**
1. Translate to current position frame first: `p - pos_current`
2. Then rotate around origin (which is now at the current position)
3. This is different from rotating around world origin or a fixed rotation_center

The inverse transform order is: **translate → rotate** (applied to coordinates)

## API Specification

### YAML Format
```yaml
lofted:
  type: loft
  shape_start: circle        # 2D shape (REQUIRED)
  shape_end: square          # 2D shape (REQUIRED)
  axis: z                    # 'x', 'y', or 'z' (REQUIRED)
  min: 0.0                   # out-of-plane start (REQUIRED)
  max: 3.0                   # out-of-plane end (REQUIRED)

  # Optional transform parameters (all default to zero/one):
  pos_start: [0, 0]          # in-plane position at min (OPTIONAL, defaults [0,0])
  pos_end: [2, 0]            # in-plane position at max (OPTIONAL, defaults [0,0])
  rotation_start: 0          # degrees at min (OPTIONAL, defaults 0)
  rotation_end: 90           # degrees at max (OPTIONAL, defaults 0)
  scale_start: 1.0           # in-plane scale at min (OPTIONAL, defaults 1.0)
  scale_end: 0.5             # in-plane scale at max (OPTIONAL, defaults 1.0)
                             #   Scalar for uniform, [sx, sy] for per-axis. Must be > 0.
```

### Python Signature
```python
def loft(
    shape_start: Shape,
    shape_end: Shape,
    axis: str,
    min: Union[float, Tensor],
    max: Union[float, Tensor],
    pos_start: Optional[Union[List, Tensor]] = None,
    pos_end: Optional[Union[List, Tensor]] = None,
    rotation_start: Optional[Union[float, Tensor]] = None,
    rotation_end: Optional[Union[float, Tensor]] = None,
    scale_start: Optional[Tensor] = None,
    scale_end: Optional[Tensor] = None,
) -> Shape
```

### Parameter Shapes (Batching)
All parameters support batching:
- `min`, `max`: scalar or `[B]`
- `pos_start`, `pos_end`: `[2]` or `[B, 2]`
- `rotation_start`, `rotation_end`: scalar or `[B]`
- `scale_start`, `scale_end`: `[B, 1]` (uniform) or `[B, 2]` (per-axis). Must be > 0.
- All batched parameters must have matching batch size B
- shape_start.batch_size and shape_end.batch_size must match each other and parameter batch size

### Min/Max Constraints
- **min must not equal max**: `abs(min - max) < 1e-6` will raise `ValueError`
- **min can be greater than max**: This reverses the loft direction
  - `min=3, max=0`: shape_start at z=3, shape_end at z=0 (upside-down loft)
  - Useful for creating mirrored or reversed geometries

### Parameter Substitution
All parameters support YAML parameter substitution:
```yaml
params:
  loft_height: 5.0
  twist_angle: 90
  slide_distance: 2.0

shapes:
  twisted:
    type: loft
    shape_start: base
    shape_end: top
    axis: z
    min: 0
    max: $loft_height
    pos_end: [$slide_distance, 0]
    rotation_end: $twist_angle
```

## Implementation Steps

### 1. Add `loft()` function to `torchcad/stdlib/operations.py`

**Location:** After `revolve` function (around line 1100)

**Key Implementation Points:**

1. **Validation:**
   ```python
   # Check shapes are 2D
   if shape_start.plane is None:
       raise ValueError("loft requires shape_start to be 2D...")
   if shape_end.plane is None:
       raise ValueError("loft requires shape_end to be 2D...")

   # Check same plane
   if shape_start.plane != shape_end.plane:
       raise ValueError(
           f"Both shapes must be in same plane. Got {shape_start.plane} and {shape_end.plane}"
       )

   # Check axis valid
   if axis not in ["x", "y", "z"]:
       raise ValueError(f"axis must be 'x', 'y', or 'z'. Got '{axis}'")

   # Check axis perpendicular to plane
   expected_axis = PLANE_PERPENDICULAR_AXIS[shape_start.plane]
   if axis != expected_axis:
       raise ValueError(
           f"Cannot loft {shape_start.plane}-plane shapes along {axis} axis. Use axis='{expected_axis}'"
       )

   # CRITICAL: Check min != max (after tensor conversion)
   # Note: This check must happen after ensure_tensor() conversion
   if batch_size is None:
       # Unbatched: check scalar values
       if torch.abs(min_t - max_t) < 1e-6:
           raise ValueError(
               f"min must not equal max. Got min={min_t.item():.6f}, max={max_t.item():.6f}. "
               f"The difference is too small (< 1e-6). "
               f"Note: min can be greater than max to reverse the loft direction."
           )
   else:
       # Batched: check each batch item
       min_expanded = min_t if min_t.dim() > 0 else min_t.unsqueeze(0).expand(batch_size)
       max_expanded = max_t if max_t.dim() > 0 else max_t.unsqueeze(0).expand(batch_size)
       invalid = torch.abs(min_expanded - max_expanded) < 1e-6
       if invalid.any():
           bad_indices = torch.where(invalid)[0].tolist()
           raise ValueError(
               f"min must not equal max for any batch item. "
               f"Invalid batch indices: {bad_indices}. "
               f"Note: min can be greater than max to reverse the loft direction."
           )
   ```

2. **Parameter Conversion & Defaults:**
   ```python
   min_t = ensure_tensor(min)
   max_t = ensure_tensor(max)

   pos_start = ensure_tensor(pos_start) if pos_start is not None else torch.zeros(2)
   pos_end = ensure_tensor(pos_end) if pos_end is not None else torch.zeros(2)
   rotation_start = (
       ensure_tensor(rotation_start) if rotation_start is not None else torch.tensor(0.0)
   )
   rotation_end = (
       ensure_tensor(rotation_end) if rotation_end is not None else torch.tensor(0.0)
   )

   # Convert rotation to radians
   rotation_start_rad = rotation_start * (torch.pi / 180.0)
   rotation_end_rad = rotation_end * (torch.pi / 180.0)
   ```

3. **Batch Size Determination:**

   **IMPORTANT - IMPLEMENTATION NOTE:** The order of operations needs careful consideration:
   - Tensor conversion must happen first (step 2 above)
   - Batch size determination should happen next (step 3 here)
   - Min/max validation uses batch_size (step 1 validation code)

   **TODO during implementation:** Determine the exact placement of the min/max validation check. Options:
   - Option A: After batch size determination, before SDF function definition
   - Option B: Inside batch size determination helper function
   - Option C: As part of tensor conversion step

   The validation code provided in step 1 assumes batch_size is already known. This needs to be resolved during implementation.
   Create helper function `_get_loft_batch_size()` that:
   - Validates shape_start.batch_size == shape_end.batch_size
   - Uses `get_batch_size_from_tensors()` for each parameter
   - Collects all non-None batch sizes
   - Validates all are equal
   - Returns the common batch size or None

4. **Coordinate Extraction Setup:**
   ```python
   plane = shape_start.plane
   axis_idx = AXIS_TO_INDEX[axis]

   # Determine in-plane indices
   if plane == "xy":
       inplane_indices = [0, 1]
   elif plane == "xz":
       inplane_indices = [0, 2]
   else:  # 'yz'
       inplane_indices = [1, 2]
   ```

5. **SDF Function Definition:**

   The core logic needs to handle both unbatched and batched cases:

   **For unbatched (batch_size is None):**
   ```python
   # Extract coordinates
   p_axis = p[:, axis_idx]  # [N]
   p_inplane = p[:, inplane_indices]  # [N, 2]

   # Compute t
   t = (p_axis - min_t) / (max_t - min_t)  # [N]

   # Compute transforms
   pos_delta = pos_end - pos_start  # [2]
   pos_a = pos_start.unsqueeze(0) + t.unsqueeze(-1) * pos_delta.unsqueeze(0)  # [N, 2]

   angle_delta = rotation_end_rad - rotation_start_rad  # scalar
   angle_a = rotation_start_rad + t * angle_delta  # [N]

   # shape_end transforms (reverse direction)
   pos_b = pos_end.unsqueeze(0) - t.unsqueeze(-1) * pos_delta.unsqueeze(0)  # [N, 2]
   angle_b = rotation_end_rad - t * angle_delta  # [N]

   # Evaluate shape_start
   p_local_a = p_inplane - pos_a  # [N, 2]
   p_rot_a = _rotate_2d_points(p_local_a, -angle_a)  # [N, 2]
   sdf_a = shape_start(p_rot_a)  # [N]

   # Evaluate shape_end
   p_local_b = p_inplane - pos_b  # [N, 2]
   p_rot_b = _rotate_2d_points(p_local_b, -angle_b)  # [N, 2]
   sdf_b = shape_end(p_rot_b)  # [N]

   # Blend
   sdf_blend = (1 - t) * sdf_a + t * sdf_b  # [N]

   # Bounds clipping
   result = torch.maximum(p_axis - max_t, torch.maximum(min_t - p_axis, sdf_blend))  # [N]
   ```

   **For batched (batch_size is not None):**
   ```python
   # Similar but with careful dimension expansion for broadcasting
   # See full implementation in plan file

   # Key differences:
   # - t becomes [B, N] instead of [N]
   # - pos_a, pos_b become [B, N, 2] instead of [N, 2]
   # - angle_a, angle_b become [B, N] instead of [N]
   # - Need to evaluate shapes for each batch: torch.stack([shape(p[b]) for b in range(B)])
   # - Result is [B, N]
   ```

6. **Helper Function for 2D Rotation:**
   ```python
   def _rotate_2d_points(points: Tensor, angles: Tensor) -> Tensor:
       """
       Rotate 2D points by given angles.

       Args:
           points: [N, 2] or [B, N, 2] tensor of 2D points
           angles: [N] or [B, N] tensor of rotation angles (radians)

       Returns:
           Rotated points with same shape as input
       """
       cos_a = torch.cos(angles)
       sin_a = torch.sin(angles)

       x = points[..., 0]  # Works for both [N, 2] and [B, N, 2]
       y = points[..., 1]

       x_rot = cos_a * x - sin_a * y
       y_rot = sin_a * x + cos_a * y

       return torch.stack([x_rot, y_rot], dim=-1)
   ```

### 2. Export `loft` in `torchcad/stdlib/__init__.py`

Add to imports (line ~8):
```python
from .operations import (
    union,
    intersection,
    difference,
    smooth_union,
    smooth_intersection,
    smooth_difference,
    translate,
    rotate,
    mirror,
    extrude,
    revolve,
    loft,  # ADD THIS
)
```

Add to `__all__`:
```python
__all__ = [
    # ... existing exports ...
    "loft",  # ADD THIS
]
```

### 3. Add Dispatch in `torchcad/program.py`

Add after revolve dispatch (around line 346):
```python
elif shape_type == "loft":
    # Get both shape references
    start_name = shape_def.get("shape_start")
    end_name = shape_def.get("shape_end")

    if start_name is None:
        raise ValueError(
            f"loft shape '{shape_name}' requires 'shape_start' field. "
            f"Example:\n  {shape_name}:\n    type: loft\n    shape_start: my_circle\n    shape_end: my_square"
        )
    if end_name is None:
        raise ValueError(
            f"loft shape '{shape_name}' requires 'shape_end' field. "
            f"Example:\n  {shape_name}:\n    type: loft\n    shape_start: my_circle\n    shape_end: my_square"
        )

    # Build both shapes
    shape_start = self._build_single_shape(start_name, shapes_config)
    shape_end = self._build_single_shape(end_name, shapes_config)

    # Remove shape references from config
    shape_def_copy = shape_def.copy()
    del shape_def_copy["shape_start"]
    del shape_def_copy["shape_end"]

    # Call loft with remaining parameters
    return operations.loft(shape_start, shape_end, **shape_def_copy)
```

### 4. Create Example YAML Files

Create 5 example files in `examples/core/yaml/`:

1. **`loft_basic.yaml`** - Circle to square morphing (no transforms)
2. **`loft_sliding.yaml`** - Shapes sliding from [0,0] to [2,0]
3. **`loft_rotating.yaml`** - Square twisting 90° (same shape twice)
4. **`loft_combined.yaml`** - Spiral with both translation and rotation
5. **`loft_reversed.yaml`** - Reversed loft (min > max) demonstrating upside-down geometry

**File: `examples/core/yaml/loft_basic.yaml`**
```yaml
name: "Basic Loft - Circle to Square"

bounds:
  x: [-3, 3]
  y: [-3, 3]
  z: [-1, 4]
  resolution: 64

shapes:
  circle:
    type: circle
    radius: 1.0
    center: [0, 0]
    plane: xy

  square:
    type: rectangle
    size: [2, 2]
    center: [0, 0]
    plane: xy

  lofted:
    type: loft
    shape_start: circle
    shape_end: square
    axis: z
    min: 0
    max: 3

output: lofted
```

**File: `examples/core/yaml/loft_sliding.yaml`**
```yaml
name: "Loft with Translation - Sliding Shapes"

bounds:
  x: [-2, 4]
  y: [-2, 2]
  z: [-1, 4]
  resolution: 64

shapes:
  circle:
    type: circle
    radius: 0.8
    center: [0, 0]
    plane: xy

  square:
    type: rectangle
    size: [1.5, 1.5]
    center: [0, 0]
    plane: xy

  lofted:
    type: loft
    shape_start: circle
    shape_end: square
    axis: z
    min: 0
    max: 3
    pos_start: [0, 0]
    pos_end: [2, 0]

output: lofted
```

**File: `examples/core/yaml/loft_rotating.yaml`**
```yaml
name: "Loft with Rotation - Twisting Column"

bounds:
  x: [-2, 2]
  y: [-2, 2]
  z: [-1, 4]
  resolution: 64

shapes:
  square_base:
    type: rectangle_sharp
    size: [1.5, 1.5]
    center: [0, 0]
    plane: xy

  square_top:
    type: rectangle_sharp
    size: [1.5, 1.5]
    center: [0, 0]
    plane: xy

  twisted:
    type: loft
    shape_start: square_base
    shape_end: square_top
    axis: z
    min: 0
    max: 3
    rotation_start: 0
    rotation_end: 90

output: twisted
```

**File: `examples/core/yaml/loft_combined.yaml`**
```yaml
name: "Loft with Combined Transforms - Spiral Column"

bounds:
  x: [-2, 4]
  y: [-2, 4]
  z: [-1, 6]
  resolution: 64

shapes:
  rect_bottom:
    type: rectangle_sharp
    size: [1.2, 0.6]
    center: [0, 0]
    plane: xy

  rect_top:
    type: rectangle_sharp
    size: [1.2, 0.6]
    center: [0, 0]
    plane: xy

  spiral:
    type: loft
    shape_start: rect_bottom
    shape_end: rect_top
    axis: z
    min: 0
    max: 5
    pos_start: [0, 0]
    pos_end: [2, 2]
    rotation_start: 0
    rotation_end: 180

output: spiral
```

**File: `examples/core/yaml/loft_reversed.yaml`**
```yaml
name: "Reversed Loft - Upside Down Geometry"

bounds:
  x: [-3, 3]
  y: [-3, 3]
  z: [-1, 4]
  resolution: 64

shapes:
  circle:
    type: circle
    radius: 1.0
    center: [0, 0]
    plane: xy

  square:
    type: rectangle_sharp
    size: [1.8, 1.8]
    center: [0, 0]
    plane: xy

  reversed:
    type: loft
    shape_start: circle
    shape_end: square
    axis: z
    min: 3          # Start higher
    max: 0          # End lower (reversed!)
    rotation_end: 45

output: reversed
```

See full YAML content above.

### 5. Update Documentation in `examples/core/shapes_guide.md`

Add comprehensive section after revolve (around line 400):

```markdown
## Loft

Blend between two 2D shapes while translating and rotating them through 3D space.

### Basic Loft (No Transforms)

```yaml
shapes:
  circle:
    type: circle
    radius: 1.0
    center: [0, 0]
    plane: xy

  square:
    type: rectangle
    size: [2, 2]
    center: [0, 0]
    plane: xy

  lofted:
    type: loft
    shape_start: circle
    shape_end: square
    axis: z
    min: 0
    max: 3

output: lofted
```

**Behavior:**
- At z=0: Pure circle
- At z=1.5: 50/50 blend between circle and square
- At z=3: Pure square
- Both shapes remain at origin [0, 0]

### Loft with Translation (Sliding)

```yaml
lofted:
  type: loft
  shape_start: circle
  shape_end: square
  axis: z
  min: 0
  max: 3
  pos_start: [0, 0]
  pos_end: [2, 0]
```

**Behavior:**
- shape_start slides from [0, 0] → [2, 0]
- shape_end slides from [2, 0] → [0, 0]
- They meet at [1, 0] in the middle (z=1.5)
- Creates a swept/bent shape

### Loft with Rotation

```yaml
lofted:
  type: loft
  shape_start: square_base
  shape_end: square_top
  axis: z
  min: 0
  max: 3
  rotation_start: 0
  rotation_end: 90
```

**Behavior:**
- At z=0: square_base at 0° rotation
- At z=1.5: 50/50 blend at 45° rotation
- At z=3: square_top at 90° rotation
- Creates a twisted column
- Each shape rotates around its own current position

### Combined Transforms

```yaml
spiral:
  type: loft
  shape_start: rect
  shape_end: rect
  axis: z
  min: 0
  max: 5
  pos_start: [0, 0]
  pos_end: [2, 2]
  rotation_start: 0
  rotation_end: 180
```

**Behavior:**
- Slides from [0, 0] to [2, 2] while rotating 180°
- Creates a spiral/twisted path
- Same shape used twice for consistent cross-section

### Reversed Loft (min > max)

```yaml
reversed:
  type: loft
  shape_start: circle
  shape_end: square
  axis: z
  min: 3          # Start higher
  max: 0          # End lower
  rotation_end: 45
```

**Behavior:**
- Loft direction is reversed: goes from z=3 down to z=0
- At z=3: Pure circle
- At z=0: Pure square rotated 45°
- Useful for creating mirrored or upside-down geometries
- **Note:** min must not equal max (will raise error)

### Parameters

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `shape_start` | shape | Yes | - | 2D shape at min |
| `shape_end` | shape | Yes | - | 2D shape at max |
| `axis` | str | Yes | - | Loft direction ('x', 'y', 'z') |
| `min` | float | Yes | - | Start coordinate along axis |
| `max` | float | Yes | - | End coordinate along axis |
| `pos_start` | [x, y] | No | [0, 0] | In-plane position at min |
| `pos_end` | [x, y] | No | [0, 0] | In-plane position at max |
| `rotation_start` | float | No | 0 | Rotation at min (degrees) |
| `rotation_end` | float | No | 0 | Rotation at max (degrees) |
| `scale_start` | float or [sx, sy] | No | 1.0 | In-plane scale at min (must be > 0) |
| `scale_end` | float or [sx, sy] | No | 1.0 | In-plane scale at max (must be > 0) |

### Requirements

1. **Both shapes must be 2D** - have a `plane` attribute ('xy', 'xz', or 'yz')
2. **Same plane** - both shapes must be in the same plane
3. **Perpendicular axis** - axis must be perpendicular to the shape plane:
   - XY plane → axis must be 'z'
   - XZ plane → axis must be 'y'
   - YZ plane → axis must be 'x'
4. **min must not equal max** - `abs(min - max) < 1e-6` will raise error

### Important Notes

**Pre-transformed Shapes:**
If your 2D shapes are already translated or rotated before lofting, be aware that these transforms will affect the loft result. The loft operation applies its own transforms relative to the shapes' current state.

Example:
```yaml
# This circle is already at [1, 0]
circle_offset:
  type: circle
  radius: 1.0
  center: [1, 0]  # Pre-translated
  plane: xy

# Lofting with pos_start=[0,0] will place this circle at [0,0] + [1,0] = [1,0]
# at z=min, NOT at the origin!
```

**Recommendation:** Create 2D shapes centered at origin, then use loft's transform parameters to position them.

**Rotation Semantics:**
- Each shape rotates around its **current position** as it slides
- NOT around a fixed global point
- This creates natural twisting behavior
- No `rotation_center` parameter - rotation is always around current position

**Same Shape Twice:**
You can use the same shape for both shape_start and shape_end to create swept paths with consistent cross-sections:
```yaml
circle_path:
  type: loft
  shape_start: my_circle
  shape_end: my_circle
  pos_start: [0, 0]
  pos_end: [3, 2]
  rotation_end: 90
```

**Reversed Lofts:**
Setting `min > max` reverses the loft direction, which is useful for:
- Creating upside-down geometries
- Mirroring shapes along the loft axis
- Building multi-directional assemblies

### Batched Parameters

All parameters support batching for parallel parameter exploration:

```python
import torch
from torchcad import CADProgram

prog = CADProgram.load("examples/core/yaml/loft_basic.yaml")

# Batch different rotation angles
rotation_angles = torch.linspace(0, 180, 10)  # [10]
prog_batch = prog.with_params(rotation_end=rotation_angles)

# Extract 10 different meshes
meshes = prog_batch.mesh(backend="flexicubes")
```

All of `pos_start`, `pos_end`, `rotation_start`, `rotation_end`, `scale_start`, `scale_end`, `min`, and `max` can be batched.
```

- Basic usage examples
- Translation examples
- Rotation examples
- Combined transform examples
- Parameter table
- Requirements list
- Important notes about pre-transformed shapes
- Rotation semantics explanation
- Same-shape-twice pattern
- Batching examples

See full documentation content in main plan file.

### 6. Add Tests to `tests/test_mvp.py`

Add 11 test functions (around line 900):

1. `test_loft_basic()` - No transforms, basic morphing
2. `test_loft_with_translation()` - Sliding shapes
3. `test_loft_with_rotation()` - Rotating shapes
4. `test_loft_combined_transforms()` - Both translation and rotation
5. `test_loft_reversed_direction()` - min > max (reversed loft)
6. `test_loft_validation_3d_shape()` - Reject 3D shapes
7. `test_loft_validation_different_planes()` - Reject different planes
8. `test_loft_validation_axis_not_perpendicular()` - Reject bad axis
9. `test_loft_validation_min_equals_max()` - Reject min == max
10. `test_loft_batched_parameters()` - Batch rotation_end
11. `test_loft_batched_positions()` - Batch pos_end

Each test validates specific behavior and edge cases.

## Critical Files to Modify

1. **`torchcad/stdlib/operations.py`**
   - Add `loft()` function (~200 lines)
   - Add `_get_loft_batch_size()` helper (~30 lines)
   - Add `_rotate_2d_points()` helper (~20 lines)
   - **Total: ~250 lines**

2. **`torchcad/stdlib/__init__.py`**
   - Export `loft` function
   - **Total: ~2 lines**

3. **`torchcad/program.py`**
   - Add dispatch case for `loft` operation
   - **Total: ~25 lines**

4. **`examples/core/yaml/`**
   - Create 5 example YAML files (basic, sliding, rotating, combined, reversed)
   - **Total: 5 new files, ~40 lines each**

5. **`examples/core/shapes_guide.md`**
   - Add loft documentation section (including reversed loft examples)
   - **Total: ~200 lines**

6. **`tests/test_mvp.py`**
   - Add 11 test functions
   - **Total: ~140 lines**

## Verification Plan

### Unit Tests
```bash
cd /Users/taebersold/Code/TorchCAD
source .venv/bin/activate

# Run individual loft tests
python -m pytest tests/test_mvp.py::test_loft_basic -v
python -m pytest tests/test_mvp.py::test_loft_with_translation -v
python -m pytest tests/test_mvp.py::test_loft_with_rotation -v
python -m pytest tests/test_mvp.py::test_loft_combined_transforms -v
python -m pytest tests/test_mvp.py::test_loft_reversed_direction -v
python -m pytest tests/test_mvp.py::test_loft_validation_3d_shape -v
python -m pytest tests/test_mvp.py::test_loft_validation_different_planes -v
python -m pytest tests/test_mvp.py::test_loft_validation_axis_not_perpendicular -v
python -m pytest tests/test_mvp.py::test_loft_validation_min_equals_max -v
python -m pytest tests/test_mvp.py::test_loft_batched_parameters -v
python -m pytest tests/test_mvp.py::test_loft_batched_positions -v

# Run all tests
python -m pytest tests/test_mvp.py -v
```

### Example Testing
```bash
# Test basic loft
python -c "
from torchcad import CADProgram
prog = CADProgram.load('examples/core/yaml/loft_basic.yaml')
mesh = prog.mesh(backend='flexicubes')
prog.visualize(mesh)
"

# Test sliding
python -c "
from torchcad import CADProgram
prog = CADProgram.load('examples/core/yaml/loft_sliding.yaml')
mesh = prog.mesh(backend='flexicubes')
prog.visualize(mesh)
"

# Test rotation
python -c "
from torchcad import CADProgram
prog = CADProgram.load('examples/core/yaml/loft_rotating.yaml')
mesh = prog.mesh(backend='flexicubes')
prog.visualize(mesh)
"

# Test combined transforms
python -c "
from torchcad import CADProgram
prog = CADProgram.load('examples/core/yaml/loft_combined.yaml')
mesh = prog.mesh(backend='flexicubes')
prog.visualize(mesh)
"

# Test reversed loft
python -c "
from torchcad import CADProgram
prog = CADProgram.load('examples/core/yaml/loft_reversed.yaml')
mesh = prog.mesh(backend='flexicubes')
prog.visualize(mesh)
"
```

### Visual Verification Checklist

For each example, verify:
- [ ] Shape morphs smoothly from shape_start to shape_end
- [ ] Translation follows expected path
- [ ] Rotation creates twisting effect (not translation)
- [ ] No discontinuities or artifacts
- [ ] Bounds clipping creates flat end caps at min/max
- [ ] Batched parameters produce different meshes

## Implementation Notes

### 1. Rotation Around Current Position
This is the key design choice that distinguishes our implementation. Each shape rotates around its own current position as it slides, creating natural twisting behavior without causing the shape to orbit around a fixed point.

### 2. Batching Complexity
The batching logic is the most complex part:
- Must handle shapes with batch_size
- Must handle batched parameters (min, max, pos_start, pos_end, rotation_start, rotation_end)
- All batch sizes must match
- Broadcasting rules must be applied carefully
- For batched shapes, evaluate each batch item separately and stack

### 3. Coordinate System Mapping
Must handle all 3 axis/plane combinations:
- axis='z', plane='xy' → extract indices [0, 1] for [x, y]
- axis='y', plane='xz' → extract indices [0, 2] for [x, z]
- axis='x', plane='yz' → extract indices [1, 2] for [y, z]

### 4. Transform Order
The inverse transform order is critical:
1. Translate: undo position offset
2. Rotate: undo rotation (around origin after translation)
3. Evaluate shape in local space

This is the standard order for inverse transforms.

### 5. SDF Blending
Linear interpolation of SDF values:
- `sdf = (1-t) * sdf_a + t * sdf_b`
- At t=0: pure shape_start
- At t=1: pure shape_end
- At t=0.5: equal blend

This creates smooth morphing between shapes.

### 6. Bounds Clipping
Essential for creating finite lofted shapes:
- `result = max(axis_coord - max, max(min - axis_coord, sdf_blend))`
- Creates flat end caps at min and max
- Without this, the loft would extend infinitely

### 7. Future Scaling Extension
The formula structure allows easy addition of scaling:
```python
# Add scale parameters
scale_a = scale_start + t * (scale_end - scale_start)
scale_b = scale_end - t * (scale_end - scale_start)

# Apply to coordinates
p_scaled_a = p_rot_a / scale_a

# Compensate SDF
sdf_a = shape_start(p_scaled_a) * scale_a
```

This would be a natural extension for Session 4 (Shell & Offset section mentions scaling).

## Comparison with libfive

| Feature | libfive `loft_between` | TorchCAD `loft` |
|---------|----------------------|----------------|
| Translation | ✅ Yes (via lower/upper 3D vectors) | ✅ Yes (via pos_start/pos_end 2D vectors) |
| Rotation | ❌ No | ✅ Yes (rotation_start/rotation_end) |
| Rotation Center | N/A | Around current position (natural) |
| Parameter Format | 3D positions (x,y,z) | Separate axis coord + in-plane position |
| Scaling | ❌ No | 🔮 Future extension planned |
| Batching | ❌ No | ✅ Full batching support |

## Implementation Time Estimate

- Core loft function: ~2 hours
- Helper functions: ~30 minutes
- Dispatch and exports: ~15 minutes
- Example YAML files: ~30 minutes
- Documentation: ~45 minutes
- Tests: ~1.5 hours
- Testing and debugging: ~1.5 hours

**Total: ~7 hours**

## Success Criteria

Implementation is successful when:
1. ✅ All 11 unit tests pass
2. ✅ All 5 example YAMLs mesh and visualize correctly (including reversed loft)
3. ✅ Batched parameters work correctly
4. ✅ Validation catches all error cases with clear messages (including min==max rejection)
5. ✅ Reversed lofts (min > max) work correctly
6. ✅ Documentation is complete and includes:
   - Warning about pre-transformed shapes
   - Reversed loft examples and use cases
   - Rotation semantics explanation
7. ✅ Visual verification shows smooth morphing, proper sliding, and twisting behavior
8. ✅ No SDF artifacts or discontinuities in meshed results

## References

- libfive `loft_between`: `/Users/taebersold/Code/libfive/libfive/stdlib/stdlib_impl.cpp` lines 106-121
- libfive `loft` (basic): `/Users/taebersold/Code/libfive/libfive/stdlib/stdlib_impl.cpp` lines 100-104
- TorchCAD revolve operation: `/Users/taebersold/Code/TorchCAD/torchcad/stdlib/operations.py` lines 897-1095
- TorchCAD extrude operation: `/Users/taebersold/Code/TorchCAD/torchcad/stdlib/operations.py` lines 550-656
- TorchCAD coordinate remapping patterns: revolve's radial substitution approach
