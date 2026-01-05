# TorchCAD Research Notes

This document captures the alternatives considered during design, with pros/cons analysis for each decision. Complements `plan.md` which documents final decisions.

---

## Table of Contents

1. [SDF Evaluation Architecture](#1-sdf-evaluation-architecture)
2. [Mesh Extraction Libraries](#2-mesh-extraction-libraries)
3. [File Format for CAD Programs](#3-file-format-for-cad-programs)
4. [Parameter Expression Evaluation](#4-parameter-expression-evaluation)
5. [Visualization Libraries](#5-visualization-libraries)
6. [Mesh Output Format](#6-mesh-output-format)
7. [Shape Implementation Pattern](#7-shape-implementation-pattern)
8. [API Style](#8-api-style)
9. [Multi-Body Output API Format](#9-multi-body-output-api-format)
10. [2D Primitive Plane Parameter](#10-2d-primitive-plane-parameter)
11. [Euclidean vs Chebyshev Naming](#11-euclidean-vs-chebyshev-naming)
12. [Corner vs Centered Mode Detection](#12-corner-vs-centered-mode-detection)
13. [Input Validation Philosophy](#13-input-validation-philosophy)
14. [Mirror Operation Behavior](#14-mirror-operation-behavior)
15. [Revolve Implementation](#15-revolve-implementation)
16. [2D Shape Validation](#16-2d-shape-validation)
17. [Formula Primitives Expression Parsing](#17-formula-primitives-expression-parsing)
18. [Neural Primitives Design](#18-neural-primitives-design)

---

## 1. SDF Evaluation Architecture

**Question:** How should we represent and evaluate SDF operations?

### Option A: Port libfive's Tree/Tape/Evaluator (Rejected)

libfive uses a three-stage architecture:
- **Tree:** DAG (Directed Acyclic Graph) of operations, built via operator overloading
- **Tape:** Linearized bytecode compiled from Tree, optimized for evaluation
- **Evaluator:** Interprets Tape on CPU/GPU with SIMD/vectorization

```cpp
// libfive pattern
Tree sphere = sqrt(X*X + Y*Y + Z*Z) - radius;  // Builds DAG
Tape tape = sphere.compile();                   // Linearize
float* results = evaluator.eval(tape, points);  // Execute
```

| Pros | Cons |
|------|------|
| Proven architecture | Significant porting effort |
| Optimized for SDF evaluation | Redundant - PyTorch already does this |
| Supports serialization | Need to maintain custom infrastructure |

### Option B: PyTorch Callables (Chosen)

Wrap SDF functions as Python closures that use PyTorch operations directly.

```python
def sphere(radius, center):
    def sdf_fn(points):
        return torch.norm(points - center, dim=-1) - radius

    return Shape(sdf_fn)
```

| Pros | Cons |
|------|------|
| PyTorch autograd handles differentiation | Cannot serialize Shape objects directly |
| PyTorch handles GPU/batching | Relies on PyTorch's optimization |
| Minimal code, fast development | Less control over low-level evaluation |
| Large ecosystem (optimizers, etc.) | |

**Decision:** Option B. The key insight from `initial_ideas.md`:
> "PyTorch's computation graph + autograd already solves what libfive's Tree/Tape architecture solves."

Porting Tree/Tape would duplicate PyTorch's functionality with no benefit.

---

## 2. Mesh Extraction Libraries

**Question:** How should we convert SDFs to triangle meshes?

### Option A: Kaolin FlexiCubes (Deferred)

NVIDIA's differentiable mesh extraction library.

```python
from kaolin.ops.conversions import flexicubes

mesh = flexicubes(sdf_grid, ...)
```

| Pros | Cons |
|------|------|
| Differentiable (gradients through mesh) | **CUDA-only** - excludes Mac/CPU users |
| GPU-accelerated | Heavy dependency (NVIDIA ecosystem) |
| State-of-the-art quality | Complex installation |
| Adaptive resolution | Overkill for MVP |

### Option B: scikit-image Marching Cubes (Chosen for MVP)

Classic marching cubes algorithm, CPU-based.

```python
from skimage.measure import marching_cubes

verts, faces, normals, values = marching_cubes(sdf_grid, level=0.0)
```

| Pros | Cons |
|------|------|
| Works on any platform (CPU, MPS) | Not differentiable |
| Pure Python, easy to install | CPU-only (slower for large grids) |
| Well-tested, stable | Fixed resolution grid |
| No complex dependencies | |

### Option C: PyTorch3D (Considered)

Facebook's 3D deep learning library.

```python
from pytorch3d.ops import cubify
# Limited marching cubes support
```

| Pros | Cons |
|------|------|
| PyTorch native | Marching cubes support is limited |
| Differentiable renderers | Heavy dependency |
| Good for learning pipelines | Not focused on mesh extraction |

### Option D: DISO (Considered)

Deep Implicit Surface Operations - research code for differentiable isosurface extraction.

| Pros | Cons |
|------|------|
| Differentiable | Research code, not production-ready |
| Novel approach | Limited documentation |
| | May have compatibility issues |

### Option E: Custom Marching Cubes in PyTorch (Considered)

Implement marching cubes directly in PyTorch for GPU acceleration.

| Pros | Cons |
|------|------|
| Full control | Significant implementation effort |
| Could be differentiable | Marching cubes is complex (256 cases) |
| No external dependencies | Reinventing the wheel |

**Decision:** Option B (scikit-image) for MVP, with clear path to Option A (Kaolin) for CUDA users.

```python
if device == "cuda":
    raise NotImplementedError("Use Kaolin for CUDA meshing")
# Fall through to scikit-image
```

---

## 3. File Format for CAD Programs

**Question:** What format should CAD program files use?

### Option A: YAML (Chosen)

```yaml
name: "my_sphere"
params:
  radius: 1.0
shapes:
  sphere1:
    type: sphere
    radius: $radius
output: sphere1
```

| Pros | Cons |
|------|------|
| Human-readable and editable | Indentation-sensitive |
| Supports comments | Slightly verbose |
| Good for nested structures | |
| LLMs generate it reliably | |
| Easy to version control | |

### Option B: JSON

```json
{
  "name": "my_sphere",
  "params": {"radius": 1.0},
  "shapes": {...}
}
```

| Pros | Cons |
|------|------|
| Universal support | No comments |
| Strict syntax | Verbose (quotes everywhere) |
| Easy to parse | Less human-friendly |
| | Trailing comma issues |

### Option C: TOML

```toml
name = "my_sphere"
[params]
radius = 1.0
```

| Pros | Cons |
|------|------|
| Clean syntax | Less common |
| Good for config files | Nested structures awkward |
| Comments supported | Not ideal for deep nesting |

### Option D: Custom DSL

```
sphere my_sphere {
  radius: $radius
  center: [0, 0, 0]
}
```

| Pros | Cons |
|------|------|
| Tailored to CAD | Need to write parser |
| Could be very clean | Learning curve for users |
| | LLMs may struggle |
| | Maintenance burden |

### Option E: Python Files

```python
# sphere.py
radius = 1.0
output = sphere(radius=radius)
```

| Pros | Cons |
|------|------|
| Full Python power | Security risk (code execution) |
| No new format to learn | LLMs make syntax errors |
| Expressions work naturally | Harder to validate |

**Decision:** Option A (YAML). Best balance of human-readability, LLM compatibility, and safety.

---

## 4. Parameter Expression Evaluation

**Question:** Should YAML parameters support expressions like `$radius * 2`?

### Option A: Python eval() (Rejected)

```python
value = eval(expr, {"radius": params["radius"]})
```

| Pros | Cons |
|------|------|
| Full Python expressions | **Security vulnerability** |
| Easy to implement | Arbitrary code execution |
| Powerful | Unpredictable behavior |

### Option B: Safe Expression Parser (Deferred)

Build or use a restricted expression evaluator (e.g., `asteval`, `simpleeval`).

```python
from simpleeval import simple_eval

value = simple_eval("radius * 2", names=params)
```

| Pros | Cons |
|------|------|
| Expressions work | Additional dependency |
| Can be made safe | Complexity for MVP |
| | Need to define allowed operations |
| | Edge cases and bugs |

### Option C: Jinja2 Templates (Rejected)

```yaml
radius: 1.0
diameter: "{{ radius * 2 }}"
```

| Pros | Cons |
|------|------|
| Well-tested | Overkill for simple substitution |
| Familiar syntax | String-based (type issues) |
| | Heavy dependency |

### Option D: Simple Substitution Only (Chosen)

Only support direct value replacement: `$param_name` → value.

```yaml
params:
  radius: 1.0
  diameter: 2.0  # User computes manually

shapes:
  sphere1:
    radius: $radius  # Just substitution
```

| Pros | Cons |
|------|------|
| Dead simple | No computed values |
| No security issues | Some duplication |
| Easy to implement | |
| Easy to validate | |

**Decision:** Option D. Users can compute derived values in Python via `with_params()`:
```python
prog.with_params(diameter=prog.params["radius"] * 2)
```

---

## 5. Visualization Libraries

**Question:** How should we display meshes?

### Option A: PyVista (Chosen)

```python
import pyvista as pv

plotter = pv.Plotter()
plotter.add_mesh(mesh)
plotter.show()
```

| Pros | Cons |
|------|------|
| Built for 3D visualization | VTK dependency (large) |
| Interactive (rotate, zoom) | May need display server |
| Export to many formats | |
| Professional quality | |

### Option B: matplotlib mplot3d

```python
from mpl_toolkits.mplot3d import Axes3D

ax.plot_trisurf(verts[:, 0], verts[:, 1], faces, verts[:, 2])
```

| Pros | Cons |
|------|------|
| Already installed usually | **Slow for large meshes** |
| Familiar API | Limited 3D interaction |
| | Poor mesh rendering |
| | Not designed for 3D |

### Option C: trimesh + pyglet

```python
import trimesh

mesh = trimesh.Trimesh(vertices=verts, faces=faces)
mesh.show()
```

| Pros | Cons |
|------|------|
| Lightweight | Less feature-rich |
| Good mesh operations | Basic visualization |
| | Less interactive |

### Option D: Open3D

```python
import open3d as o3d

mesh = o3d.geometry.TriangleMesh()
o3d.visualization.draw_geometries([mesh])
```

| Pros | Cons |
|------|------|
| Good visualization | Heavy dependency |
| Point cloud support | Installation can be tricky |
| Modern UI | |

### Option E: Headless / Save to File Only

```python
save_mesh_stl(verts, faces, "output.stl")
# User opens in Blender, MeshLab, etc.
```

| Pros | Cons |
|------|------|
| No display dependency | No interactive preview |
| Works on servers | Extra step for user |
| User chooses viewer | |

**Decision:** Option A (PyVista). Best 3D visualization with reasonable dependencies. Falls back gracefully if display unavailable.

---

## 6. Mesh Output Format

**Question:** What should `mesh()` return?

### Option A: Simple Tuple (Chosen)

```python
verts, faces = prog.mesh(...)
# verts: Tensor [V, 3]
# faces: Tensor [F, 3]
```

| Pros | Cons |
|------|------|
| Universal Python | No methods attached |
| Easy to unpack | User must know format |
| No new types to learn | |
| Works with any library | |

### Option B: Kaolin SurfaceMesh

```python
from kaolin.rep import SurfaceMesh

mesh = prog.mesh(...)  # Returns SurfaceMesh
mesh.vertices, mesh.faces
```

| Pros | Cons |
|------|------|
| Rich API | **Requires Kaolin install** |
| Methods for operations | CUDA-only |
| Type hints work well | Heavy dependency |

### Option C: Custom Mesh Class

```python
class TorchCADMesh:
    def __init__(self, verts, faces):
        self.vertices = verts
        self.faces = faces

    def to_pyvista(self): ...
    def to_trimesh(self): ...
    def save_stl(self, path): ...
```

| Pros | Cons |
|------|------|
| Can add methods | Yet another mesh class |
| Type safety | Users must learn it |
| Conversion helpers | Maintenance burden |

### Option D: Dictionary

```python
mesh = prog.mesh(...)
# {"vertices": Tensor, "faces": Tensor, "normals": Tensor}
```

| Pros | Cons |
|------|------|
| Extensible | String keys (typos) |
| Self-documenting | No autocomplete |
| | Verbose access |

**Decision:** Option A. Simplest, most interoperable. Easy to convert to any format:
```python
verts, faces = prog.mesh(...)
trimesh.Trimesh(verts.numpy(), faces.numpy())  # To trimesh
pv.PolyData(verts.numpy(), faces_to_pv(faces))  # To PyVista
```

---

## 7. Shape Implementation Pattern

**Question:** How should Shape objects store their SDF logic?

### Option A: Callable/Closure (Chosen)

```python
def sphere(radius, center):
    def sdf_fn(points):
        return torch.norm(points - center, dim=-1) - radius

    return Shape(sdf_fn)
```

| Pros | Cons |
|------|------|
| Simple, Pythonic | Cannot serialize Shape |
| Parameters captured naturally | Cannot inspect structure |
| Works with autograd | |
| No new abstractions | |

### Option B: Expression Tree (AST)

```python
class SphereNode:
    def __init__(self, radius, center):
        self.radius = radius
        self.center = center

    def eval(self, points):
        return torch.norm(points - self.center, dim=-1) - self.radius

    def to_dict(self):
        return {"type": "sphere", "radius": self.radius, ...}
```

| Pros | Cons |
|------|------|
| Serializable | More complex |
| Can inspect/modify structure | Need node types for everything |
| Can optimize tree | More abstraction |

### Option C: String Expression (like libfive)

```python
shape = Shape("sqrt(x*x + y*y + z*z) - 1.0")
# Parse and compile to operations
```

| Pros | Cons |
|------|------|
| Matches libfive | Need expression parser |
| Serializable as string | Harder to debug |
| | Limited to expressible operations |

**Decision:** Option A. YAML files handle serialization, so we don't need serializable Shape objects. Closures are simpler and integrate naturally with PyTorch.

---

## 8. API Style

**Question:** How should users interact with TorchCAD?

### Option A: File-Based (Chosen)

```python
prog = CADProgram.load_from_yaml("sphere.yaml")
mesh = prog.mesh(...)
prog.visualize(mesh)
```

| Pros | Cons |
|------|------|
| Clean separation | Extra file for simple shapes |
| LLM can generate YAML | Indirection |
| Declarative | |
| Versionable | |

### Option B: Inline Python (Builder Pattern)

```python
from torchcad import sphere, union

shape = sphere(radius=1.0) | sphere(radius=0.5, center=[1, 0, 0])
shape.mesh(...)
```

| Pros | Cons |
|------|------|
| Concise for simple shapes | LLMs make Python syntax errors |
| Familiar to programmers | Not serializable without effort |
| IDE autocomplete | Mixes definition and evaluation |

### Option C: Both (Hybrid)

Support both file-based and inline, with conversion between them.

| Pros | Cons |
|------|------|
| Flexibility | Two APIs to maintain |
| User choice | Potential inconsistencies |
| | More documentation needed |

**Decision:** Option A for MVP. File-based aligns with LLM integration goal. Can add Option B later for power users, but YAML remains primary.

---

## 9. Multi-Body Output API Format

**Question:** When a YAML file outputs multiple bodies, what format should the Python API return?

### Option A: Dict by Name (Chosen)

```python
meshes = prog.mesh(...)
# {"bracket": (verts, faces), "bolt": (verts, faces)}

sdf_values = prog(points)
# {"bracket": tensor, "bolt": tensor}
```

| Pros | Cons |
|------|------|
| Explicit, self-documenting | Slightly more verbose |
| Easy to access specific body by name | |
| Clear what each mesh represents | |

### Option B: List of Tuples

```python
meshes = prog.mesh(...)
# [("bracket", (verts, faces)), ("bolt", (verts, faces))]
```

| Pros | Cons |
|------|------|
| Ordered + named | Awkward to access single body |
| Can iterate or convert to dict | Extra unpacking needed |

### Option C: Just List

```python
meshes = prog.mesh(...)
# [(verts1, faces1), (verts2, faces2)]
```

| Pros | Cons |
|------|------|
| Simple | No names, easy to mix up bodies |
| Matches YAML order | Must track indices manually |

**Decision:** Option A (Dict by name). Access via `meshes["bracket"]` is self-documenting and intuitive. Single-body programs return the existing format (tensor/tuple) for backwards compatibility.

---

## 10. 2D Primitive Plane Parameter

**Question:** How should 2D primitives specify which plane they lie in?

### Option A: `plane='xy'` String Parameter (Chosen)

```yaml
my_circle:
  type: circle
  radius: 1.0
  center: [0, 0]
  plane: xy
```

| Pros | Cons |
|------|------|
| Explicit and clear | One more parameter to specify |
| Consistent with extrude's `axis` | |
| Easy to validate | |
| No sneaky defaults | |

### Option B: `axis='z'` (Perpendicular Axis)

```yaml
my_circle:
  type: circle
  radius: 1.0
  center: [0, 0]
  axis: z  # perpendicular to shape
```

| Pros | Cons |
|------|------|
| Matches extrude naming | Confusing - "axis" means perpendicular |
| Single letter | Less intuitive for 2D shapes |

### Option C: Separate Functions per Plane

```yaml
my_circle:
  type: circle_xy  # or circle_xz, circle_yz
  ...
```

| Pros | Cons |
|------|------|
| No extra parameter | 3x more function names |
| Obvious which plane | Combinatorial explosion |
| | Inconsistent with extrude (single function) |

### Option D: Default to XY Plane

```yaml
my_circle:
  type: circle
  radius: 1.0
  # plane defaults to 'xy'
```

| Pros | Cons |
|------|------|
| Less verbose for common case | **Sneaky default - violates philosophy** |
| | Errors if user forgets but expects different plane |

**Decision:** Option A. Explicit `plane='xy'` parameter with no default. Matches our "no sneaky defaults" philosophy and pairs naturally with extrude's `axis` parameter.

---

## 11. Euclidean vs Chebyshev Naming

**Question:** How should we name Euclidean (smooth) vs Chebyshev (sharp) distance variants?

### Option A: libfive Naming

```python
rectangle()  # Chebyshev (libfive default)
rectangle_exact()  # Euclidean
box_mitered()  # Chebyshev
box_exact_centered()  # Euclidean, centered
```

| Pros | Cons |
|------|------|
| Matches libfive exactly | "exact" is confusing - both are exact |
| Familiar to libfive users | "mitered" is domain-specific jargon |
| | Default is Chebyshev (worse for differentiable CAD) |

### Option B: Euclidean as Default with `_sharp` Suffix (Chosen)

```python
rectangle()  # Euclidean (smooth gradients)
rectangle_sharp()  # Chebyshev (sharp corners)
box()  # Euclidean
box_sharp()  # Chebyshev
```

| Pros | Cons |
|------|------|
| Default is better for optimization | Differs from libfive |
| "_sharp" is descriptive | |
| Short names for common case | |
| Consistent naming pattern | |

### Option C: Explicit Suffixes for Both

```python
rectangle_smooth()  # Euclidean
rectangle_sharp()  # Chebyshev
box_smooth()  # Euclidean
box_sharp()  # Chebyshev
```

| Pros | Cons |
|------|------|
| Completely explicit | No short default name |
| No ambiguity | More verbose |

**Decision:** Option B. Euclidean (smooth gradients) is the default because it's better for differentiable CAD and optimization. Chebyshev variants get the `_sharp` suffix which describes what they do (preserve sharp corners when offset).

---

## 12. Corner vs Centered Mode Detection

**Question:** How should primitives handle corner mode (min/max) vs centered mode (size/center)?

### Option A: Separate Functions

```python
box_corners(min=[0, 0, 0], max=[1, 1, 1])
box_centered(size=[1, 1, 1], center=[0.5, 0.5, 0.5])
```

| Pros | Cons |
|------|------|
| Completely explicit | 2x more functions |
| No ambiguity | Have to remember both names |
| | Inconsistent with libfive |

### Option B: Auto-Detect via Argument Names (Chosen)

```python
box(min=[0, 0, 0], max=[1, 1, 1])  # corner mode
box(size=[1, 1, 1], center=[0, 0, 0])  # centered mode
box(size=[1, 1, 1])  # centered, center defaults to origin
```

| Pros | Cons |
|------|------|
| Single function name | Must validate mutually exclusive args |
| User chooses by argument names | Slightly more complex validation |
| Cleaner API | |
| Fewer functions to learn | |

### Option C: Mode Parameter

```python
box(mode="corner", bounds=[[0, 0, 0], [1, 1, 1]])
box(mode="centered", size=[1, 1, 1], center=[0, 0, 0])
```

| Pros | Cons |
|------|------|
| Explicit mode | Verbose |
| | Redundant - args already indicate mode |
| | Confusing if mode doesn't match args |

**Decision:** Option B. Auto-detection via argument names (`min`/`max` for corner, `size`/`center` for centered) with strict validation. Users can only use one mode at a time - mixing raises a clear error.

---

## 13. Input Validation Philosophy

**Question:** How strict should input validation be?

### Option A: Permissive with Defaults

```python
# Accept anything, fill in defaults silently
def rectangle(size=None, center=None, plane='xy', ...):
    if size is None:
        size = [1, 1]  # sneaky default
    ...
```

| Pros | Cons |
|------|------|
| Convenient for quick prototyping | **Silent failures** |
| Less typing | User may not realize wrong defaults used |
| | Hard to debug |
| | Inconsistent behavior |

### Option B: Strict with Clear Errors (Chosen)

```python
def rectangle(*, min=None, max=None, size=None, center=None, plane):
    # Validate mode
    if min is not None and size is not None:
        raise ValueError(
            "rectangle() got conflicting arguments: cannot specify both "
            "corner mode (min, max) and centered mode (size, center)"
        )

    if plane not in ("xy", "xz", "yz"):
        raise ValueError(f"Invalid plane '{plane}'. Must be one of: 'xy', 'xz', 'yz'.")
    ...
```

| Pros | Cons |
|------|------|
| Fail fast with clear message | More verbose code |
| User knows exactly what's wrong | Requires explicit inputs |
| Easy to debug | |
| Consistent, predictable behavior | |

### Option C: Warnings Instead of Errors

```python
if plane is None:
    warnings.warn("plane not specified, defaulting to 'xy'")
    plane = "xy"
```

| Pros | Cons |
|------|------|
| Non-breaking | Warnings often ignored |
| Gradual migration | Still has silent behavior |
| | Inconsistent |

**Decision:** Option B. Strict validation with clear, actionable error messages. Every error should tell the user:
1. What's wrong
2. What they should do instead
3. What valid options are (when applicable)

This "no sneaky defaults" philosophy means users must explicitly provide all required parameters. The benefit is predictable, debuggable behavior where errors are caught early.

---

## 14. Mirror Operation Behavior

**Question:** Should `mirror` return a merged symmetric shape or just the reflected copy?

### Option A: Merged/Symmetric (like libfive's symmetric_x/y/z)

```python
def mirror(shape, plane):
    # Uses abs() to fold space - evaluates shape at mirrored position
    p_folded = p.clone()
    p_folded[..., axis] = torch.abs(p[..., axis] - offset) + offset
    return shape(p_folded)  # Single merged symmetric body
```

| Pros | Cons |
|------|------|
| One operation for symmetric shapes | Less composable |
| Matches libfive behavior | Can't have separate bodies |
| Simpler for common case | Implicit merge may surprise users |

### Option B: Reflected Copy Only (Chosen)

```python
def mirror(shape, plane):
    # Returns only the reflected copy, user applies union() for merge
    p_reflected = p.clone()
    p_reflected[..., axis] = 2 * offset - p[..., axis]
    return shape(p_reflected)  # Just the reflection
```

| Pros | Cons |
|------|------|
| More composable | Requires union() for symmetric |
| Explicit control | Two operations for common case |
| Can output both as separate bodies | |
| No clipping at mirror plane | |

**Decision:** Option B. Mirror returns reflected copy only.

**Rationale:**
1. **Composability:** Users can choose to merge (`union(original, mirror(original))`) or keep separate bodies (`output: [original, reflected]`)
2. **Explicit:** No implicit merging behavior that might surprise users
3. **Multi-body support:** Works naturally with TorchCAD's multi-body output
4. **No clipping:** Shapes crossing the mirror plane aren't implicitly clipped

---

## 15. Revolve Implementation

**Question:** How should revolve evaluate 2D shapes at radial coordinates?

### Option A: Direct Coordinate Extraction (Rejected)

Evaluate the 2D shape at original 3D points and let the shape extract its plane coordinates:

```python
def sdf_fn(p):
    r = torch.sqrt(p_r1**2 + p_r2**2)
    # Problem: 2D shape extracts (x, y) but we need (r, height)
    d_2d = shape(p)  # Wrong! Gets (x, y) instead of (r, y)
    return d_2d
```

| Pros | Cons |
|------|------|
| Simple implementation | **Incorrect results** - doesn't remap coordinates |
| | Point (0, 0, 2) evaluates at (0, 0) instead of (r=2, 0) |

### Option B: Synthetic Point Substitution (Chosen)

Create synthetic 3D points where the radial distance replaces the appropriate coordinate:

```python
def sdf_fn(p):
    r = torch.sqrt(p_r1**2 + p_r2**2)
    # For axis='y', plane='xy': substitute r for x
    p_pos = [r, p[:, 1], zeros]
    p_neg = [-r, p[:, 1], zeros]
    d_pos = shape(p_pos)
    d_neg = shape(p_neg)
    return torch.minimum(d_pos, d_neg)  # Union for axis-crossing
```

| Pros | Cons |
|------|------|
| Correct results | More complex coordinate mapping |
| Matches libfive's `remap(r, y, z)` approach | Need lookup table for 6 axis/plane combos |
| Handles shapes crossing axis via +r/-r union | |

**Decision:** Option B. The synthetic point approach correctly remaps radial coordinates.

### Option C: Partial Revolution End Caps

**Question:** How to handle partial revolutions (e.g., 0° to 270°)?

For angle spans ≤ 180°, use half-plane **intersection** (point must satisfy both constraints):
```python
d_angular = torch.maximum(-d_start, -d_end)
```

For angle spans > 180°, use half-plane **union** (point must satisfy either constraint):
```python
d_angular = torch.minimum(-d_start, -d_end)
```

**Key insight:** Intersection of two half-planes can only represent regions ≤ 180°. For larger spans, use union instead.

### Angle Validation

**Decision:** `|start_angle - end_angle| < 1e-6` raises an error (zero-degree revolution is invalid).

**Rationale:**
- Any identical or near-identical angles (45→45, 123→123, etc.) would create a degenerate shape
- Users likely made a mistake if they specify the same angle for start and end
- Both 0→360 and 360→0 are treated as full 360° revolutions (functionally identical)

---

## 16. 2D Shape Validation

**Question:** How strict should validation be for 2D shape operations?

### Option A: No Validation (Rejected)

Let users make any operation and get potentially wrong results.

| Pros | Cons |
|------|------|
| Simple implementation | Silent failures |
| | Confusing results for invalid operations |

### Option B: Strict Validation with Clear Errors (Chosen)

Enforce rules and raise clear error messages:

```python
def _validate_2d_rotation(shape, axis):
    if shape.plane is not None:
        perpendicular = PLANE_PERPENDICULAR_AXIS[shape.plane]
        if axis != perpendicular:
            raise ValueError(
                f"Cannot rotate {shape.plane.upper()}-plane shape around {axis.upper()} axis. "
                f"Use axis='{perpendicular}' (perpendicular to the plane)."
            )
```

| Pros | Cons |
|------|------|
| Catches invalid operations early | Additional validation code |
| Clear error messages guide users | |
| Consistent with "fail fast" philosophy | |

**Decision:** Option B. Validation rules:
- Rotation: axis must be perpendicular to plane
- Translation: offset must be in-plane
- Boolean ops: all 2D shapes must share same plane

---

## 17. Mesh Extraction Backends

**Question:** Which mesh extraction library should we use?

### Option A: scikit-image Marching Cubes Only (MVP Baseline)

```python
from skimage.measure import marching_cubes

verts, faces, normals, values = marching_cubes(sdf_grid, level=0.0)
```

| Pros | Cons |
|------|------|
| Works on any platform (CPU) | Not differentiable |
| Pure Python, easy install | CPU-only (slower) |
| Well-tested, stable | Standard marching cubes quality |
| | No tetrahedral mesh output |

### Option B: NVIDIA FlexiCubes (Chosen as Additional Backend)

```python
from torchcad.flexicubes import FlexiCubes

fc = FlexiCubes(device="cuda")
verts, faces, L_dev = fc(grid_verts, sdf_values, cube_idx, resolution)
```

| Pros | Cons |
|------|------|
| **Differentiable** - gradients through mesh | More complex internally |
| Works on CPU/CUDA | MPS compatibility issues |
| Dual Marching Cubes = better mesh quality | Copied code to maintain |
| Supports tetrahedral mesh output | |
| Returns L_dev regularization loss | |
| Apache 2.0 license | |

### Option C: Kaolin as Dependency (Rejected)

| Pros | Cons |
|------|------|
| Maintained by NVIDIA | Heavy dependency |
| | CUDA-focused, complex installation |
| | Would exclude Mac/CPU users |

**Decision:** Implement both backends (Option A + B). Copy FlexiCubes from Kaolin into TorchCAD. Provides differentiability and cross-platform support without heavy dependencies. Keep scikit-image as fallback/comparison.

**Rationale:**
- FlexiCubes enables gradient-based mesh optimization (key for research use cases)
- Copying code keeps installation simple (no CUDA-only Kaolin dependency)
- Users can choose based on needs: skimage for simple meshing, FlexiCubes for optimization
- Apache 2.0 license allows copying with attribution

---

## 18. Mesh Result Format

**Question:** What should `mesh()` return?

### Option A: Simple Tuple (MVP Baseline)

```python
verts, faces = prog.mesh(...)
```

| Pros | Cons |
|------|------|
| Simple unpacking | Can't return L_dev, tetmesh info |
| Familiar pattern | Ambiguous: faces vs tets? |
| | Not extensible |

### Option B: Dict (Rejected)

```python
result = prog.mesh(...)
result["vertices"]  # Verbose
result["faces"]
```

| Pros | Cons |
|------|------|
| Explicit field names | **Verbose access pattern** |
| Extensible | No tuple unpacking |

### Option C: Dataclass with `__iter__` (Chosen)

```python
@dataclass
class MeshResult:
    vertices: Tensor  # [V, 3]
    faces: Tensor | None  # [F, 3] surface mesh
    tets: Tensor | None  # [T, 4] tetrahedral mesh
    L_dev: Tensor | None  # Regularization loss
    backend: str
    output_type: str

    def __iter__(self):
        """Allow tuple unpacking."""
        if self.faces is not None:
            return iter((self.vertices, self.faces))
        elif self.tets is not None:
            return iter((self.vertices, self.tets))
        else:
            raise ValueError("MeshResult has neither faces nor tets")


result = prog.mesh(..., backend="flexicubes")
result.vertices, result.faces  # Explicit access
verts, faces = result  # Tuple unpacking via __iter__
```

| Pros | Cons |
|------|------|
| Self-documenting field names | Slightly more complex |
| Extensible (can add fields) | |
| Backward-compatible via `__iter__` | |
| Type-safe with dataclass | |
| Can include L_dev, backend info | |

**Decision:** Option C. MeshResult dataclass with `__iter__` for backwards-compatible tuple unpacking.

**Rationale:**
- Best of both worlds: explicit field access AND tuple unpacking
- Extensible: can add new fields without breaking existing code
- Self-documenting: `result.L_dev` is clearer than `result[3]`
- Type hints work naturally with dataclass

---

## 19. Backend Selection API

**Question:** How should users select mesh backend?

### Option A: Default Backend (Rejected)

```python
prog.mesh(...)  # Uses default (e.g., flexicubes)
```

| Pros | Cons |
|------|------|
| Convenient | Implicit behavior |
| | User may not know which backend |
| | Different devices might get different defaults |

### Option B: Required Parameter (Chosen)

```python
prog.mesh(..., backend="flexicubes")  # Explicit
prog.mesh(...)  # Raises ValueError
```

| Pros | Cons |
|------|------|
| Explicit, no surprises | Slightly more typing |
| User always knows what they're getting | |
| Matches "no sneaky defaults" philosophy | |
| Forces consideration of tradeoffs | |

**Decision:** Option B. Backend is required parameter with no default.

**Implementation:**
```python
def sdf_to_mesh(
    sdf_fn,
    xyz_min, xyz_max, resolution,
    backend: Literal['skimage', 'flexicubes'],  # REQUIRED
    ...
):
    if backend not in ('skimage', 'flexicubes'):
        raise ValueError(
            f"backend must be 'skimage' or 'flexicubes', got '{backend}'. "
            f"This parameter is required - there is no default."
        )
```

**Rationale:**
- Aligns with TorchCAD's explicit design philosophy
- Different backends have significant tradeoffs (differentiability, speed, devices)
- User should consciously choose based on their needs
- Prevents confusion when behavior changes unexpectedly

**Backend Comparison:**

| Feature | skimage | flexicubes |
|---------|---------|------------|
| Differentiable | ❌ | ✅ |
| Devices | CPU | CPU, CUDA |
| CPU Performance | Fast | Slower than skimage |
| GPU Performance | N/A | Fast on CUDA |
| Tetmesh | ❌ | ✅ |
| L_dev loss | ❌ | ✅ |

**Performance Note**: FlexiCubes on CPU is slower than scikit-image. Only use FlexiCubes on CPU if you need differentiability or tetrahedral mesh output. For pure CPU meshing without gradients, scikit-image is the better choice.

---

## 17. Formula Primitives Expression Parsing

**Question:** How should we allow users to define custom SDF shapes using mathematical expressions?

**Context:** Built-in primitives (sphere, box, circle) are limited. Users need flexibility to define custom shapes (torus, ellipsoid, airfoils, TPMS structures) without waiting for new primitives to be added.

### Option A: Direct `eval()` on User Expressions (Rejected)

Allow users to write Python expressions directly in YAML, evaluate with `eval()`.

```yaml
custom_shape:
  type: formula3d
  expression: "torch.sqrt(x**2 + y**2 + z**2) - radius"
```

| Pros | Cons |
|------|------|
| Simplest implementation (1 line of code) | **CRITICAL SECURITY RISK** - arbitrary code execution |
| Full Python expressiveness | No validation possible |
| Access to all torch functions | Cannot sanitize or restrict operations |

**Decision:** ❌ **Absolutely rejected**. Using `eval()` on user input is a fundamental security vulnerability. Malicious YAML files could execute arbitrary code, delete files, steal data, etc.

### Option B: SymPy for Symbolic Math (Rejected)

Use SymPy to parse mathematical expressions symbolically, then convert to PyTorch.

```python
from sympy import symbols, sympify, lambdify

x, y, z = symbols("x y z")
expr = sympify(user_expression)
sdf_fn = lambdify([x, y, z], expr, "torch")
```

| Pros | Cons |
|------|------|
| Robust symbolic math library | **Heavy dependency** (~50MB, complex install) |
| Can simplify/optimize expressions | Overkill for simple arithmetic |
| Handles calculus, algebra | SymPy syntax different from Python |
| Used in scientific computing | Slower parsing than AST |

**Decision:** ❌ Rejected. SymPy is a massive dependency for what amounts to parsing simple arithmetic. TorchCAD aims to be lightweight and easy to install.

### Option C: Custom Parser with Regex (Rejected)

Build custom expression parser using regex and manual token parsing.

```python
def parse_expression(expr):
    # Tokenize: split by operators
    # Build precedence tree manually
    # Convert to PyTorch operations
```

| Pros | Cons |
|------|------|
| Full control over implementation | **Must implement operator precedence** |
| No dependencies | **Complex parentheses handling** |
| Can optimize for our use case | **Error-prone** (many edge cases) |
| Minimal code if done well | **Hard to maintain/extend** |

**Decision:** ❌ Rejected. Operator precedence is complex to implement correctly (`2 + 3 * 4` must evaluate as `2 + (3 * 4)` not `(2 + 3) * 4`). Parentheses nesting adds significant complexity. Not worth reinventing this wheel.

### Option D: Python AST with Whitelist Validation (Chosen) ✅

Use Python's built-in `ast.parse()` to parse expressions safely, validate against whitelist of allowed operations, generate PyTorch code.

```python
import ast

# Parse expression into AST
tree = ast.parse(user_expression, mode="eval")

# Validate: only allow whitelisted operations
validate_ast(tree)  # Checks for BinOp, UnaryOp, Call[sqrt], etc.

# Generate PyTorch function
sdf_fn = ast_to_pytorch(tree)
```

| Pros | Cons |
|------|------|
| **Built-in** - no dependencies | Slightly more complex than eval |
| **Secure** - whitelist validation | Need to maintain whitelist |
| **Correct precedence** - Python handles it | Cannot use Python-specific syntax |
| Standard approach for safe evaluation | |
| Easy to extend (add functions) | |

**Decision:** ✅ **Chosen**. This is the standard approach for safely evaluating user expressions in Python. It's what tools like Jupyter notebooks, config systems, and sandboxed environments use.

**Implementation:** Four-phase pipeline (see `torchcad/expression.py`):

1. **Preprocessing**: Replace `$param` → `__param`, validate params exist
2. **AST Validation**: Parse with `ast.parse()`, validate whitelist operations
3. **PyTorch Codegen**: Convert AST to PyTorch function via recursive lambda building
4. **Integration**: Wrap in `Shape` with batch_size and plane validation

**Whitelist (Initial Implementation):**
- ✅ Binary operations: `+`, `-`, `*`, `/`
- ✅ Unary operation: `-` (negation)
- ✅ Function calls: `sqrt()`
- ✅ Variables: `x`, `y`, `z`
- ✅ Constants: numbers (int, float)
- ❌ Everything else rejected (imports, attributes, lambda, etc.)

**Future Extensions:**
- Phase 2: `abs`, `min`, `max`, `^` (power)
- Phase 3: Trigonometry (`sin`, `cos`, `tan`, `atan2`)
- Phase 4: Constants (`pi`, `e`), conditionals (`if`), vector ops

---

### Parameter Substitution Approach

**Question:** How should `$param` references be handled in expressions?

### Option A: String Replacement Before Parsing (Rejected)

Replace `$radius` with actual value `"1.0"` before parsing.

```python
expr = "sqrt(x*x + y*y) - $radius"
expr = expr.replace("$radius", "1.0")  # → "sqrt(x*x + y*y) - 1.0"
tree = ast.parse(expr)
```

| Pros | Cons |
|------|------|
| Simple string operation | **Breaks batching** - need different string per batch |
| No special handling in parser | Cannot change parameters after parsing |
| Fast | String injection risk if param names are complex |

**Decision:** ❌ Rejected. Doesn't support batched parameters (can't create 100 different expression strings for 100 batch items).

### Option B: Preprocessing to Valid Python Identifiers (Chosen) ✅

Replace `$param` → `__param`, treat as variable name in AST, resolve to tensor during evaluation.

```python
# Preprocessing: $radius → __radius
expr = "sqrt(x*x + y*y) - $radius"
expr_preprocessed = "sqrt(x*x + y*y) - __radius"

# AST sees __radius as a variable name
tree = ast.parse(expr_preprocessed)


# During evaluation: __radius → params["radius"] → [B, 1] tensor
def sdf_fn(points, params):
    # ...
    radius_tensor = params["radius"]  # [B, 1]
    # Broadcasting: [1, N] - [B, 1] → [B, N]
```

| Pros | Cons |
|------|------|
| **Supports batching** - params are tensors | Slightly more complex preprocessing |
| **Flexible** - can change params after parsing | Need param_map tracking |
| Clean separation: syntax vs values | |
| PyTorch broadcasting works naturally | |

**Decision:** ✅ **Chosen**. This approach enables batched parameters while keeping expression parsing clean. The `__` prefix convention is Pythonic (like `__init__`, `__name__`).

---

### Broadcasting Strategy

**Question:** How should batched parameters broadcast with query points in formula evaluation?

**Constraint:** Query points are `[N, 3]`, batched params are `[B, K]`. Need output `[B, N]`.

**Chosen Approach:** Coordinate Broadcasting Pattern

```python
# Points: [N, 3] → Extract coordinates as [1, N]
x = points[:, 0].unsqueeze(0)  # [1, N]
y = points[:, 1].unsqueeze(0)  # [1, N]
z = points[:, 2].unsqueeze(0)  # [1, N]

# Parameters: [B, 1]
radius = params["radius"]  # [B, 1]

# Operations broadcast automatically:
# [1, N] - [B, 1] → [B, N]  ✅
result = torch.sqrt(x * x + y * y + z * z) - radius
```

**Why this works:**
- Coordinates are `[1, N]` (1 in batch dim, N in points)
- Parameters are `[B, 1]` (B in batch dim, 1 in points)
- PyTorch broadcasting: `[1, N] op [B, 1]` → `[B, N]`
- Each row of output is a different parameter value
- Each column is a different query point

**Alternative Rejected:** Explicit loops over batch dimension (slow, not vectorized).

---

## 20. Formula Extension: Power Operator Syntax (2026-01-13)

**Question:** Should the power operator use `^` (mathematical notation) or `**` (Python syntax)?

### Option A: `**` (Python Native) (Rejected)

Use Python's native power operator directly in expressions.

```yaml
expression: "x**2 + y**2 - 1.0"
```

| Pros | Cons |
|------|------|
| Standard Python syntax | Unfamiliar to math/engineering users |
| No preprocessing needed | `^` has different meaning (XOR) |
| Consistent with Python | |

### Option B: `^` with Preprocessing (Chosen) ✅

Accept `^` in user expressions, preprocess to `**` before AST parsing.

```yaml
expression: "x^2 + y^2 - 1.0"  # Preprocessed to: "x**2 + y**2 - 1.0"
```

| Pros | Cons |
|------|------|
| **Intuitive for math users** | Simple string replacement |
| Matches mathematical notation | Cannot use XOR (not needed in CAD) |
| Consistent with most CAD/math tools | Slightly less "pure" Python |
| Common in MATLAB, Mathematica, etc. | |

**Decision:** ✅ **Option B**. Preprocess `^` → `**` before AST parsing.

**Implementation:**
```python
def replace_power_operator(expression: str) -> str:
    """Replace caret (^) with Python power operator (**)."""
    return expression.replace("^", "**")
```

**Rationale:**
- Mathematical notation is more intuitive for TorchCAD's target users (engineers, researchers)
- XOR operations are not needed for SDF definitions in CAD contexts
- Simple preprocessing step with no downsides
- Aligns with user expectations from math/CAD tools

---

## 21. Formula Extension: Smooth Operations Design (2026-01-13)

**Question:** How should smooth operations (softmin, softmax, softabs) handle the smoothing parameter `k`?

### Option A: Global Configuration (Rejected)

Set a global smoothing parameter that applies to all smooth operations.

```python
set_smooth_k(25.0)
expression: "softmin(a, b)"  # Uses global k
```

| Pros | Cons |
|------|------|
| Less repetition | **Less flexible** - can't vary k per operation |
| Simpler expression syntax | Global state is problematic |
| | User must remember current k value |

### Option B: Three-Argument Functions (Chosen) ✅

Each smooth operation takes `k` as an explicit argument.

```yaml
expression: "softmin(a, b, $k)"
```

| Pros | Cons |
|------|------|
| **Maximum flexibility** - control per operation | Slightly more verbose |
| **Explicit** - no hidden state | |
| Matches smooth CSG operation API pattern | |
| Can vary k for different blends | |

**Decision:** ✅ **Option B**. Use 3-argument functions: `softmin(a, b, k)`, `softmax(a, b, k)`, `softabs(x, k)`.

**Broadcasting Behavior:**

The smoothing parameter `k` supports PyTorch broadcasting:
- Can be scalar: `k = 25.0`
- Can be `[B, 1]` tensor for batched evaluation
- PyTorch handles broadcasting automatically with coordinate tensors

**Rationale:**
- Consistent with smooth boolean operations API (`blend_union(..., k=25.0)`)
- Allows fine-grained control over blend sharpness for different operations
- Explicit is better than implicit - no hidden global state
- Works naturally with batched parameters

---

## 22. Formula Extension: NACA Airfoil Implementation Strategy (2026-01-13)

**Question:** How should NACA 4-digit airfoils be implemented using formula primitives?

**Background:** NACA airfoils require:
- Thickness distribution formula (polynomial with sqrt)
- Camber line formula (piecewise for true NACA, parabolic for approximation)
- SDF formulation

### Option A: Piecewise Conditionals in Formula Language (Future)

Extend formula language with `if/else` conditionals to support true NACA camber equations.

```yaml
# TRUE NACA 2412 would require:
expression: "if(x < p*chord) then (m/p^2 * ...) else (m/(1-p)^2 * ...)"
```

| Pros | Cons |
|------|------|
| Mathematically accurate NACA | **Not yet implemented** - needs conditional support |
| Supports all NACA series | Adds complexity to parser |
| Single-formula approach | Conditionals are non-differentiable at boundaries |

### Option B: Python Utility Functions (Future)

Provide pre-built NACA generator functions in Python API.

```python
from torchcad.stdlib.airfoils import naca_4digit

airfoil = naca_4digit(naca_code="2412", chord=1.0)
```

| Pros | Cons |
|------|------|
| Easy for users | Not YAML-based |
| Mathematically correct | Requires Python knowledge |
| Can handle all complexity | Doesn't demonstrate formula capabilities |

### Option C: Pure YAML with Coordinate Clamping (Chosen for MVP) ✅

Use simplified formulas in YAML with coordinate clamping to prevent NaN.

**Symmetric airfoils (exact):**
```yaml
expression: "softabs(y, 100.0) - $t * 5.0 * $chord * (0.2969*sqrt(max(min(x/$chord, 1.0), 0.0)) - ...)"
```

**Cambered airfoils (parabolic approximation):**
```yaml
# Parabolic camber: yc = 4*camber*chord*xn*(1-xn)
expression: "softabs(y - 4.0*$camber*$chord*xn*(1.0-xn), 100.0) - thickness(xn)"
```

| Pros | Cons |
|------|------|
| **Works immediately** - no parser extensions | Cambered airfoils are approximate |
| **Educational** - shows formula capabilities | Long expressions |
| **Parametric** - chord, thickness, camber | Piecewise NACA requires future work |
| Coordinate clamping prevents NaN | |

**Decision:** ✅ **Option C** for MVP, with path to Option A in future.

**Key Technical Details:**

1. **Single SDF Formula Approach:**
   - Use `softabs(y - camber_line) - thickness` to define solid volume
   - Avoids union of two surfaces (which created weird artifacts)

2. **Coordinate Clamping:**
   - When chord ≠ 1.0, normalized coordinates `x/chord` can exceed [0,1]
   - This causes `sqrt(negative)` = NaN
   - Fix: `max(min(x/$chord, 1.0), 0.0)` clamps to valid range

3. **Cambered Airfoils:**
   - True NACA uses piecewise camber equations (requires conditionals)
   - Use parabolic approximation: `yc = 4*camber*chord*xn*(1-xn)`
   - Peaks at midpoint, smooth, differentiable, "close enough" for many use cases

**Examples:**
- `examples/core/yaml/formula_naca_symmetric.yaml` - NACA 0012 (exact)
- `examples/core/yaml/formula_naca_cambered_approx.yaml` - Cambered with parabolic approximation

**Rationale:**
- Immediate working solution demonstrates formula system capabilities
- Serves educational purpose - users can see complex engineering shapes
- Parametric design enables optimization (vary chord, thickness, camber)
- Creates path for future extension (conditional expressions for exact cambered)
- Coordinate clamping is a useful pattern for other bounded formulas

---

## 23. Formula Extension: Trigonometric Functions Unit Convention (2026-01-13)

**Question:** Should trigonometric functions in formula primitives use radians or degrees?

### Option A: Radians (PyTorch Native) (Rejected)

Use radians since that's what PyTorch's trigonometric functions expect/return internally.

```yaml
expression: "sin(x)"  # x in radians
```

| Pros | Cons |
|------|------|
| No conversion overhead | Inconsistent with rotate API (uses degrees) |
| Matches PyTorch directly | Less intuitive for CAD users |
| Standard in mathematics | Requires π constants for common angles |

### Option B: Degrees (Chosen) ✅

Convert degrees ↔ radians internally, present degrees API to users.

```yaml
expression: "sin(x)"  # x in degrees
```

| Pros | Cons |
|------|------|
| **Consistent with rotate API** | Small conversion overhead (deg * π/180) |
| Intuitive for CAD/engineering users | One extra multiplication per trig call |
| Common angles are simple (90°, 45°, 180°) | |
| Matches most CAD tools | |

**Decision:** ✅ **Option B**. Use degrees for all trigonometric functions.

**Implementation:**
- `sin(x)`, `cos(x)`, `tan(x)`: Convert input from degrees to radians internally
- `atan(x)`, `atan2(y, x)`: Convert output from radians to degrees internally

```python
# Input conversion (deg → rad)
lambda coords, params: torch.sin(arg_fns[0](coords, params) * (torch.pi / 180.0))

# Output conversion (rad → deg)
lambda coords, params: torch.atan(arg_fns[0](coords, params)) * (180.0 / torch.pi)
```

**Rationale:**
- **Consistency**: TorchCAD's `rotate` operation already uses degrees (`angle=45`)
- **User expectations**: CAD users think in degrees, not radians
- **Simplicity**: Common angles like 90°, 45°, 180° are easier than π/2, π/4, π
- **Industry standard**: Most CAD tools (SolidWorks, Fusion 360, libfive) use degrees for user-facing angles
- **Minimal cost**: Single multiplication per call is negligible compared to transcendental function evaluation

**Examples:**
```yaml
# 6-fold radial symmetry
expression: "sqrt(x^2 + y^2) - $r - $amp * sin($freq * atan2(y, x))"
# atan2 returns degrees [-180°, 180°], sin takes degrees

# Rotate point by 45 degrees
expression: "x*cos(45) - y*sin(45)"
```

---

## Summary of Decisions

| Area | Chosen | Key Reason |
|------|--------|------------|
| SDF Architecture | PyTorch callables | PyTorch already has autograd/DAG |
| Mesh Extraction | scikit-image + FlexiCubes | Both backends, user choice |
| File Format | YAML | LLM-friendly, readable |
| Expressions | Simple substitution | Security, simplicity |
| Visualization | PyVista | Best 3D viz library |
| Mesh Output | MeshResult dataclass with `__iter__` | Extensible, backward-compatible |
| Shape Pattern | Closure | Simple, PyTorch-native |
| API Style | File-based | LLM integration |
| Multi-Body API | Dict by name | Self-documenting, explicit |
| 2D Plane Parameter | `plane='xy'` string | Explicit, no sneaky defaults |
| Euclidean/Chebyshev | Euclidean default, `_sharp` suffix | Better for optimization |
| Corner/Centered Mode | Auto-detect by arg names | Cleaner API, single function |
| Input Validation | Strict with clear errors | Fail fast, debuggable |
| Mirror Behavior | Reflected copy only | Composable, explicit control |
| Revolve Coordinates | Synthetic point substitution | Correct radial remapping |
| 2D Validation | Strict with errors | Catch invalid ops early |
| Backend Selection | Required parameter, no default | Explicit, no surprises |
| Formula Parsing | AST with whitelist | Secure, correct precedence |
| Formula Parameters | `$param` → `__param` preprocessing | Batching support, clean separation |
| Formula Broadcasting | Coordinate unsqueeze pattern | PyTorch native broadcasting |
| Power Operator | `^` with preprocessing | Intuitive for math users |
| Smooth Operations | 3-argument functions with k | Maximum flexibility, explicit |
| NACA Airfoils | Pure YAML with clamping | Works immediately, educational |
| Trigonometric Units | Degrees (not radians) | Consistent with rotate API, intuitive |

---

## 18. Neural Primitives Design

**Question:** How should we integrate externally trained neural SDF models into TorchCAD?

### Key Design Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| File organization | New `neural_primitives.py` | Keeps neural code isolated from analytical primitives |
| Function naming | `neural3d`, `neural2d` | Matches existing `formula3d`/`formula2d` pattern |
| Batch size source | YAML `bounds.batch_size` | Consistent with other primitives; conditioning is expanded |
| Conditioning validation | Validate dimension D | Catch errors early; B (batch) can vary |
| 2D plane handling | Required `plane` parameter | Explicit, matches existing 2D primitive pattern |
| Gradient flow | Require no `torch.no_grad()` | Essential for differentiable workflows |
| Device selection | Auto: cuda > mps > cpu | Best available without user config |
| Weight freezing | Freeze on load | Prevent accidental training of loaded models |

### Interface Contract

Neural models provide `inference.py` with:
- `METADATA` dict describing bounds, conditioning requirements
- `load_model(device)` → `(model, METADATA)`
- `forward(model, points, conditioning)` → SDF values

**Critical:** `forward()` must NOT use `torch.no_grad()` to allow gradient flow.

### CSG Warning

When neural shapes are combined with analytical shapes via boolean operations, a one-time warning is emitted. Neural SDFs may produce artifacts at boundaries if not trained with Eikonal loss.

See [neural_shape_plan.md](neural_shape_plan.md) for the full implementation plan.

---

## 24. Volume (Tet) Meshing (2026-10-27)

**Need:** tet meshes for torch FEM solvers (torch-fem), remeshed at every optimization step, so the mesher must be robust for any design and cheap.

| Option | Robust | Quality | Cost | Verdict |
|---|---|---|---|---|
| sparse-dmc surface + gmsh remesh + TetGen | No. gmsh guesses faces from DMC normals and fails for some designs, TetGen rejects self-intersections | Good | About 6 s (cold plate, CPU) | Rejected |
| sparse-dmc surface + fTetWild | Yes | Good | About 28 s | Rejected (too slow per step), useful as a reference |
| CGAL Mesh_3 with the SDF as oracle | Yes | Good, keeps features if given | Slow from Python (one callback per point) | Rejected |
| Isosurface stuffing (Labelle and Shewchuk 2007) | Yes. Every step is local and table-driven | Dihedral angles bounded (paper: 10.7 to 164.8 deg) | 20 to 160 ms on GPU | **Chosen** |

**Why stuffing:** it needs only field queries, so it works for every primitive, operation, neural and imported shape. It reuses the sparse-dmc octree for sampling (`octree_refine`). It runs on the GPU with plain torch ops.

**Known limits:** sharp edges are chamfered at scale h (feature matching, Doran et al. 2013, could fix this later). The mesh is uniform (a graded variant would cut interior tets). Quads are split from the smallest node index (Dompierre et al. 1999), not with the paper's parity rule. We see about 10 deg at worst.

**Gradients:** surface nodes (cut points, warped and zero vertices) get x = x0 - (f - f.detach()) n / |n|^2 with n = grad_x f(x0). This is the normal velocity of the zero set. We chose it over the exact derivative along the lattice edge (x0 - (f - f.detach()) e / (grad f . e)): both give the same normal velocity, the normal form needs nothing from the mesher, and it has no blow-up at grazing edges. Cost: one field evaluation with grad and one autograd.grad on the surface nodes. Measured: sphere dV/dr error 0.7, 0.17, 0.04 % at 16, 32, 64 cells (O(h^2)). Box dV/da is too small by about 18, 9, 4, 2 % at 16 to 128 cells (O(h)), because chamfer nodes at sharp edges get the velocity of one face only. FD with remesh converges to the exact value.

**Batches:** one union lattice for all B rows (as in sparse-dmc). A vertex of row b has the global id b * V + v, so all steps after the field values run once. Far cells (no surface of any row near) carry one sign per row, so a cell inside row 0 and outside row 1 needs no queries. The first version kept only cells inside for all rows and lost interior volume. The old loop over b evaluated all B rows per call and kept one, so its field work grew as B^2.

**Pitfall found:** MPS sorts int64 keys above about 2^24 wrongly (sort, unique). Stuffing keys reach V^2, so on MPS only the field runs on the device, the integer steps run on the CPU.

**Slivers on wavy fields:** imported lookup fields are wavy at scale h. Then all 4 vertices of a tet can warp onto nearly one plane (3.7 deg on the ventilator). Tets with all 4 vertices on the surface are now dropped if their min dihedral is below 10 deg. They hold no volume, and the boundary moves to their other faces. Left: the (2,2) prism split gives 8.6 deg in 4 of 17 M tets on the flange at res 256, from the min-index quad rule.

**Pitfall found:** on CUDA, an indexed row write with duplicate indices is resolved per element, so it can mix coordinates of different rows. The warp step picks one winner per vertex with `scatter_reduce` before it writes.

---

## References

- [libfive source code](https://github.com/libfive/libfive) - Tree/Tape/Evaluator architecture
- [Kaolin documentation](https://kaolin.readthedocs.io/) - FlexiCubes, SurfaceMesh
- [scikit-image marching cubes](https://scikit-image.org/docs/stable/api/skimage.measure.html#skimage.measure.marching_cubes)
- [PyVista documentation](https://docs.pyvista.org/)
- [initial_ideas.md](./initial_ideas.md) - Original TorchCAD brainstorming
