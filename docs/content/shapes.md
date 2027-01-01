---
title: Shapes Reference
description: All primitives, CSG operations, and transforms available in TorchCAD
---

Reference for every primitive and operation. In the Python API all parameters are `[B, K]` tensors. YAML converts
numbers and lists with the `batch_size` of the `bounds` section (see [Batching](batching.md)).

---

## 2D Primitives

2D shapes require a `plane` parameter: `'xy'`, `'xz'`, or `'yz'`.

### circle

```yaml
my_circle:
  type: circle
  radius: 1.0           # REQUIRED
  center: [0, 0]        # REQUIRED: 2D in-plane coordinates
  plane: xy             # REQUIRED
```

### rectangle

Exact (Euclidean) distance, also outside the corners.

```yaml
# Centered mode
my_rect:
  type: rectangle
  size: [2, 3]          # REQUIRED
  center: [0, 0]        # Optional: defaults to the origin
  plane: xy

# Corner mode
my_rect:
  type: rectangle
  min: [0, 0]
  max: [2, 3]
  plane: xy
```

### rectangle_sharp

Same as `rectangle` with Chebyshev distance: corners stay sharp when the shape is offset.

---

## 3D Primitives

### sphere

```yaml
my_sphere:
  type: sphere
  radius: 1.0           # REQUIRED
  center: [0, 0, 0]     # REQUIRED
```

### box

Exact (Euclidean) distance, also outside the edges and corners.

```yaml
# Centered mode
my_box:
  type: box
  size: [2, 3, 4]
  center: [0, 0, 0]     # Optional: defaults to the origin

# Corner mode
my_box:
  type: box
  min: [0, 0, 0]
  max: [2, 3, 4]
```

### box_sharp

Same as `box` with Chebyshev distance.

### cylinder (circle + extrude)

There is no `cylinder` type. Extrude a `circle` along the axis normal to its plane:

```yaml
base_circle:
  type: circle
  radius: 1.0
  center: [0, 0]
  plane: xy
my_cyl:
  type: extrude
  shape: base_circle
  axis: z               # normal of the circle's plane
  min: -1.5
  max: 1.5
```

---

## Neural Primitives

Use an externally trained neural SDF as a shape.

### neural3d / neural2d

```yaml
learned_shape:
  type: neural3d
  path: ./my_model      # REQUIRED: directory with inference.py
  latent: $my_latent    # conditioning, as declared by the model
```

`neural2d` also needs a `plane`. The directory's `inference.py` defines:

- `load_model(device) -> (model, METADATA)`
- `forward(model, points, conditioning) -> [B, N]` SDF values. It must **not** use `torch.no_grad()`, because gradients
  have to flow.

`METADATA` is a dict:

| Key | Content |
|---|---|
| `name`, `version` | strings |
| `dim` | 3 or 2 |
| `bounds` | `{"x": [min, max], ...}` |
| `input` | `{"points": {"shape": "[B, N, 3]", "range": [min, max]}}` (2D: `"[B, N, 2]"`) |
| `output` | `{"sdf": {"shape": "[B, N]"}}` |
| `conditioning` | optional: `{"latent": {"dim": 256, "required": True}}` |
| `chunk_size` | optional: points per forward pass, default 65536 |
| `precision` | optional, CUDA only: `"fp32"` (default), `"fp16"` or `"bf16"` |
| `compile` | optional, CUDA only: `True` runs `forward` through `torch.compile` |

Neural shapes combine with other shapes through any boolean operation. TorchCAD warns once, because a neural SDF can
produce artifacts at the boundaries of a boolean. Models trained with an Eikonal loss (`|grad| = 1`) behave best.

---

## Imported SDF Primitives

Import STEP or STL geometry as a shape. The conversion ("bake") runs once and needs `pip install "torchcad[import]"`.

```bash
torchcad import part.stp            # writes part.stp.safetensors
torchcad import part.stp -q fine    # higher precision
```

```yaml
bracket:
  type: imported_sdf_lookup
  asset: ./part.stp.safetensors     # REQUIRED: relative path

placed:
  type: translate
  shape: bracket
  offset: [10, 0, 0]
```

Supported formats: B-rep `.stp`, `.step`, `.igs`, `.iges`, `.brep` (read with gmsh) and meshes `.stl`, `.obj`, `.ply`,
`.off`, `.glb`, `.gltf`, `.3mf`, `.dae` (read with trimesh).

The shape is a lookup table (sparse grid with trilinear interpolation). It has no placement parameters: use `translate`,
`rotate` and `scale`. Outside the baked cube the field continues with about unit gradient. It is differentiable with
respect to the query points. `learnable: true` makes the field values trainable.

- **Quality:** `normal` is enough for most parts, `-q fine` is larger and slower.
- **One solid only:** the source must be one watertight body. Open sheets and assemblies are rejected with an error that
  says what to do.
- **GUI:** the **Import** tab bakes with a progress bar and can be cancelled. Baking runs on the CPU.

---

## Boolean Operations (CSG)

All operands must share the same `batch_size`.

### union / intersection / difference

```yaml
combined:  { type: union,        shapes: [a, b] }
clipped:   { type: intersection, shapes: [a, b] }
hollow:    { type: difference,   shapes: [base, hole1, hole2] }
```

`difference`: the first shape is the base, the others are subtracted.

### Smooth booleans

Smooth booleans create rounded blends with a log-sum-exp (`blend_union` with `kind: exp`, `smooth_intersection`,
`smooth_difference`). In Python, `k` is a float or a `[B, 1]` tensor.

| k value | Behavior |
|---------|----------|
| k = 5 | very smooth, large blend |
| k = 25 | moderate blend |
| k = 100 | nearly a hard boolean |

```yaml
blended:        { type: blend_union, kind: exp, shapes: [a, b], k: 25.0 }
rounded_cube:   { type: smooth_intersection, shapes: [sphere, box], k: 25.0 }
smooth_hollow:  { type: smooth_difference,   shapes: [base, hole], k: 25.0 }
```

The size of the blend is about `1/k` in model units, so `k` depends on the scale of the part. For shapes of 1 to 2 units,
`k` from 10 to 50 is a good range.

!!! warning "Coincident surfaces inflate under blend_union"
    `blend_union` with `kind: exp` adds material wherever the surfaces of its children are close, not only where they
    cross. Two children with nearly coincident surfaces, such as mirrored halves that overlap at the symmetry plane, move
    the shared surface outward by `ln(m)/k` (m = coincident children). Use a hard `union` for them.

### blend_union with kind cubic (compact blend)

`kind: cubic` joins exactly two shapes with a blend of width `radius` (model units), the cubic polynomial smooth min
`min(a, b) - h³·radius/6` with `h = max(radius - |a - b|, 0)/radius`:

```yaml
filleted: { type: blend_union, kind: cubic, shapes: [base, boss], radius: 0.05 }
```

Where `|a - b| >= radius`, the value is the hard min. Faces away from the blend keep their exact surface and their sharp
edges.

### inverse

Python only: `torchcad.stdlib.inverse(shape)` swaps inside and outside by negating the SDF. It is not a YAML type.

---

## Transform Operations

### translate

```yaml
moved:
  type: translate
  shape: base
  offset: [2, 0, 0]     # REQUIRED: [x, y, z]
```

### rotate

Rotation around an axis through the origin, in degrees.

```yaml
rotated:
  type: rotate
  shape: base
  axis: z               # 'x', 'y', or 'z'
  angle: 45             # degrees

# Any 3D rotation: direction = axis, length = angle in degrees
turned:
  type: rotate
  shape: base
  rotation_vector: [0, 30, 30]
```

Give either `axis` and `angle`, or `rotation_vector` (3D shapes only).

### scale

```yaml
stretched:
  type: scale
  shape: base
  factor: [2, 1, 1]     # REQUIRED: one number, or one per axis, all > 0
```

Uniform scaling keeps an exact distance. Scaling per axis gives a lower bound on the distance.

### mirror

Reflect a shape across an axis-aligned plane. Returns the reflected copy only.

```yaml
reflected:
  type: mirror
  shape: half_part
  plane: yz             # REQUIRED: 'xy', 'xz', or 'yz'
  offset: 0             # REQUIRED: position of the plane along its normal

# Symmetric shape: original and reflection
symmetric:
  type: union
  shapes: [half_part, reflected]
```

`yz` reflects x → -x, `xz` reflects y → -y, `xy` reflects z → -z.

For half-spaces such as `bezier_halfplane`, use `intersection` instead of `union`.

### extrude

Extrude a 2D shape along the axis normal to its plane.

```yaml
cylinder:
  type: extrude
  shape: base_circle
  axis: z               # REQUIRED: 'x', 'y', or 'z'
  min: 0                # REQUIRED
  max: 2                # REQUIRED
```

Axis and plane: `z` with `xy`, `y` with `xz`, `x` with `yz`.

### revolve

Revolve a 2D profile around an axis.

```yaml
torus:
  type: revolve
  shape: profile        # REQUIRED: 2D shape, offset from the axis
  axis: y               # REQUIRED
  start_angle: 0        # REQUIRED: degrees
  end_angle: 360        # REQUIRED: degrees
```

The plane of the profile must contain the axis (for example `axis: y` with `plane: xy` or `yz`).

### loft

Loft between two 2D shapes along an axis. The SDF values of the two shapes are blended linearly.

```yaml
morph:
  type: loft
  shape_start: bottom
  shape_end: top
  axis: z
  min: 0
  max: 4
  pos_start: [0, 0]      # Optional: 2D offset at start
  pos_end: [0, 0]        # Optional: 2D offset at end
  rotation_start: 0      # Optional: degrees
  rotation_end: 0        # Optional: degrees
  scale_start: 1.0       # Optional: scalar or [sx, sy]
  scale_end: 1.0         # Optional: scalar or [sx, sy]
```

- Use the same shape at both ends, and vary only position, rotation and scale, for clean sweeps.
- A loft blends SDF values, not geometry. Shapes that differ a lot give curved or pinched sections in between.
- Use shapes with an exact distance (unit gradient).

### ruled_loft

Sweep one 2D shape between two end transforms. Every point of the profile moves along a straight line, so edges stay
straight under a twist, where `loft` bends them.

```yaml
column:
  type: ruled_loft
  shape: section
  axis: z
  min: 0
  max: 3
  rotation_end: 90       # Optional, with the same pos_, rotation_ and scale_ keys as loft
  scale_end: 0.25
```

### shell

Hollow out a solid shape. `mode` controls which boundary is preserved.

```yaml
hollow:
  type: shell
  shape: solid_box
  thickness: 0.1        # REQUIRED: wall thickness
  mode: inward          # Optional: 'inward' (default), 'outward', or 'symmetric'
```

| Mode | Outer boundary | Inner boundary | SDF |
|------|----------------|----------------|-----|
| `inward` | original | offset in by `thickness` | `max(sdf, -sdf - thickness)` |
| `outward` | offset out by `thickness` | original | `max(sdf - thickness, -sdf)` |
| `symmetric` | offset out by `thickness/2` | offset in by `thickness/2` | `abs(sdf) - thickness/2` |

For an open shell, such as a box without a lid, cut away part of the wall with a `difference`.

### fillet

Round single edges with a rolling ball. An outside edge loses material, an inside edge gains it.

```yaml
rounded:
  type: fillet
  shape: bracket
  edges:                # REQUIRED: pairs of faces
    - [plate/top, boss_circle]
    - [plate/top, plate/right]
  radius: $r            # REQUIRED: radius of the ball, > 0
```

An edge is named by the two faces it lies between, and every curve where they meet is rounded. A face name is a path or
the end of one, see [Face references](constraints.md#face-references). Where three listed edges meet in a corner, a ball
rounds the corner.

For more than one radius, give `groups` instead of `edges` and `radius`:

```yaml
rounded:
  type: fillet
  shape: bracket
  groups:               # one ball per group
    - edges: [[plate/top, boss_circle]]
      radius: $foot
    - edges: [[plate/top, plate/right], [plate/top, plate/back]]
      radius: 0.05
```

An edge can be in one group only. Three edges that meet in a corner must be in one group: a corner between different
radii raises a `ValueError`. To keep two radii there, leave one of the three edges sharp.

All round edges together have the name of the fillet, `rounded`. One of them is `rounded[face_a,face_b]` and a corner is
`rounded[face_a,face_b,face_c]`, with the face paths below `shape` in alphabetical order, here
`rounded[plate/right,plate/top]`. The other faces keep their names.

Limits:

- The faces can be flat, cylinders or spheres. Other curved faces, such as a Bezier surface, are accepted, but the
  accuracy there is not tested.
- An edge at a face of a `blend_union`, `shell`, `loft`, `cst_airfoil_2d` or another `fillet`, or at the side of a
  `revolve`, raises a `NotImplementedError`. So one `fillet` rounds all edges of a part, with `groups` if they have
  different radii.
- An edge that does not exist, or a cylinder edge where the ball does not fit, stays sharp without an error.
- `feature_mesh` raises an error where an outside edge runs into an inside edge of the same fillet, such as a round
  upright edge that ends in a round foot. `prog.mesh()` works.
- More than about four radii away from an edge, the field is that of the sharp shape.
- On a tilted cylinder the round surface is approximate. For a cylinder as thick as the ball, the error is about 0.4% of
  `radius` at a tilt of 45 degrees and 2.5% at 60 degrees. For one twice as thick it is about a tenth of that.
- A constraint cannot use a round face.

---

## Workplanes, Curves, and Bezier Surfaces

Workplanes and curves live in their own top-level sections `workplanes:` and `curves:`, not under `shapes:`. A curve lies
on a workplane, and the Bezier shapes reference curves by name.

### Workplanes

A local 2D frame (origin, orthonormal `u` and `v`, `normal = u × v`), built from a base plane with an optional offset and
tilt.

```yaml
workplanes:
  side_wp:
    base: xz            # REQUIRED: 'xy', 'xz', or 'yz'
    offset: 0.5         # Optional: shift along the normal (default 0)
    rotate: 15          # Optional: tilt in degrees (default 0)
    rotate_axis: x      # Required if rotate != 0, must lie in the plane
    color: green        # Optional: visualization color
```

### Curves (cubic Bezier 2D)

A cubic Bezier curve from 4 control points `[u, v]`, placed by a workplane or by the shorthand `plane:`.

```yaml
curves:
  side_profile:
    control_points: [[-2, 0], [-1, 1.5], [1, 1.5], [2, 0]]  # 4 points
    workplane: side_wp   # an entry of workplanes:
    # plane: xz          # or the shorthand, which creates a workplane
    color: blue
```

The curve starts at the first point and ends at the last. The two middle points set the tangents.
`visualize(..., show_curves=True)` and `show_workplanes=True` draw them.

### bezier_halfplane

A half-space bounded by a curve, infinite along the normal of the workplane. Looking along the curve from start to end,
the **left** is inside. Beyond its ends the boundary continues along the tangents.

```yaml
shapes:
  hp:
    type: bezier_halfplane
    curve: side_profile   # REQUIRED: a curves: entry
    flip: false           # Optional: swap inside and outside
    end_caps: square      # Optional: straight tangent extensions (default)
```

For a bounded shape, intersect it with a box.

### bezier_surface

The signed distance to a bicubic Bezier patch between two curves.

```yaml
shapes:
  surf:
    type: bezier_surface
    curve1: bottom_curve   # REQUIRED: v=0 boundary (a curves: entry)
    curve2: top_curve      # REQUIRED: v=1 boundary
    r1: 1.0                # REQUIRED: bulge on the side of curve1
    r2: 1.0                # REQUIRED: bulge on the side of curve2
    flip: false            # Optional: swap inside and outside
```

With `r = 0` the surface is ruled (flat across), with `r = 1` it is a smooth cubic. Values in between give cross-sections
with a crease. Instead of curves, `control_net` takes an explicit 4x4 net of 3D points. For a fuselage, a fairing or a
wing, model one quarter and `mirror` it twice.

---

## Cable Routing

Cables, tubes and hoses of constant radius along a cubic Hermite spline. A cable is a solid like any other primitive.

### cable_path

A cable through explicit points.

```yaml
shapes:
  wire:
    type: cable_path
    radius: 0.5
    segments: 64            # Optional (default 64)
    points:
      - [0.0, 0.0, 0.0]
      - [5.0, 2.0, 0.0]
      - [10.0, 0.0, 0.0]
```

The tangents at the ends follow the first and last pair of points, or `start_tangent` and `end_tangent`.
`torchcad.measure.min_bend_radius(points)` returns the tightest bend for points `[B, M, 3]`.

### add_port

Attach a named port (an origin and a direction) to a shape. The SDF does not change. The port moves with the shape under
transforms. A boolean operation puts the name of the child in front: `union(motor, esc)` has the ports
`motor.power_out` and `esc.power_in`.

```yaml
  motor:
    type: add_port
    shape: motor_body
    name: power_out
    origin: [1.0, 0.0, 0.0]
    direction: [1.0, 0.0, 0.0]
```

### cable

A cable between two ports, written as `<node>.<port>`. The `direction` of a port is the direction in which the cable
flows through that end.

```yaml
  wire_1:
    type: cable
    start: assembly.motor.power_out
    end: assembly.esc.power_in
    via: [[5.0, 2.0, 0.0]]     # Optional: points in between
    radius: 0.5
    min_bend_radius_warn: 1.0  # Optional: warn on a tighter bend
```

`torchcad.measure.min_clearance(cable, obstacle)` returns the smallest distance from the cable's center line to another
shape. On the command line: `torchcad measure min-clearance <yaml> <cable_node> <obstacle_node>`.

---

## Parameter Modes

| Mode | Syntax | Example |
|------|--------|---------|
| **Literal** | number or list | `radius: 1.0`, `center: [0, 0, 0]` |
| **Param ref** | `$name` | `radius: $r` |
| **Expression** | string | `radius: "$r * 2.0"`, `min: [0, "-$a", 0]` |

Expressions support `+`, `-`, `*`, `/`, `^` (power), parentheses, `$param` references, the functions `sin`, `cos`, `tan`
(in **degrees**), `sqrt` and `abs`, and the constant `pi`. Quote strings that start with `-` or contain `:`. Expressions
work in shape fields, curve control points and workplane offsets, and stay differentiable under `with_params()`.

Every entry of `params:` and `constants:` must be used by a shape, curve or workplane. An unused one raises a
`ValueError`.

---

## Bindings

Pack several parameters into one `[B, K]` tensor, for an optimizer or the output of a network. A `bindings:` section maps
the columns of the tensor to parameters with defaults, and can derive more:

```yaml
bindings:
  box_ctrl:
    shape: [B, 3]
    map:
      0: {width: 2.0}     # column 0 -> $width
      1: {height: 1.5}
      2: {depth: 1.0}
    derived:
      half_width: "$width / 2"
```

```python
ctrl = torch.tensor([[3.0, 2.0, 1.0], [4.0, 2.5, 2.0]])  # [2, 3]
prog2 = prog.with_bindings(box_ctrl=ctrl)
```

---

## Assembly

A program can import other programs as components with a top-level `import:` section. The shapes of a component are
available under its name.

```yaml
import:
  fus: fuselage.yaml                              # short form
  wing: {file: wing.yaml, params: {chord: 1.5}}   # overrides params of the file

shapes:
  moved_wing: {type: translate, shape: wing.main, offset: [0, 2, 0]}
  combo:      {type: union, shapes: [fus.shell, moved_wing]}

output:                    # a name, a list, or a dict of exported names
  fuselage: fus.shell
  wing: moved_wing
```

- Only the shapes under `output:` of the imported file are visible.
- The `bounds:` of the assembly apply. Those of the imported files are ignored.
- Python overrides use the dotted name: `prog.with_params(**{"wing.chord": tensor})` and
  `prog.with_bindings(**{"wing.ctrl": tensor})`.

`render: [name, ...]` selects the outputs that `mesh()` extracts by default. The others stay available for measurements
and constraints.

---

## Mesh Metrics

```python
mesh = prog.mesh()

area = prog.compute_surface_area(mesh)
volume = prog.compute_volume(mesh)
watertight = prog.is_watertight(mesh)  # bool per design
```

Area and volume are differentiable. A program with several bodies returns a dict from body name to value.

The mesh is optional. Without it, `compute_volume()` and `compute_surface_area()` call `prog.mesh()` with its default
settings and print a warning. Pass a mesh to choose the mesh settings or to use one mesh for several measures.

For mass, center of gravity and inertia, use [`prog.mass_properties()`](mass_properties.md).

## Interference and Overlap

To keep two bodies apart, declare an interference constraint and call `prog.evaluate_interferences()`. It detects
overlap, supports a clearance and moving bodies, and returns a differentiable residual with the deepest point. See
[Constraints](constraints.md#interference).

`overlap_volume` measures the volume that two bodies share:

```python
result = prog.overlap_volume("body_a", "body_b", base_res=8, levels=5)
result.value  # [B] overlap volume, differentiable
result.uncertainty  # [B] bound on the volume that the finest cells do not resolve
```

The finest grid has `base_res × 2^(levels-1)` cells per axis. Two axis-aligned boxes are computed exactly, with an
uncertainty of 0. `epsilon` (default 0.01) sets the width of the sigmoid that makes the volume differentiable.

## Ray Casting

`prog.ray_cast` returns where rays first meet the surface of a body. Rays are batched and the hits are differentiable,
for example to model a laser beam or a distance sensor.

```python
radius = torch.tensor([[1.0]], requires_grad=True)
ball = prog.with_params(radius=radius)  # a sphere at the origin

origin = torch.tensor([[[0.0, 0.0, 3.0], [1.5, 0.0, 3.0]]])  # [B, N, 3]
direction = torch.tensor(
    [[[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]]]
)  # [B, N, 3], unit length
hit = ball.ray_cast(None, origin, direction)

hit.mask  # [B, N] True where the ray hits: [[True, False]]
hit.t  # [B, N] distance along the ray: 2.0 for the first ray
hit.point  # [B, N, 3]
hit.normal  # [B, N, 3] unit outward normal
hit.t[hit.mask].sum().backward()  # radius.grad is -1
```

The first argument is the name of the output body, or `None` for a program with one output. `max_distance` limits the
length of the rays. With `inside=True` the rays start inside the body and stop where they leave it. The values of `t`,
`point` and `normal` have no meaning where `mask` is false.

The rays are marched through the SDF without a graph. One Newton step at the hit then gives the exact derivatives with
respect to origin, direction and parameters (implicit function theorem). The field must not overestimate the distance to
the surface.

## Structural Section Properties

Area, centroid, second moments of area and radii of gyration of cross-sections at slice planes:

```python
props = prog.structural_properties(axis="y", stations=[0.0, 1.0, -1.0])
props.A, props.I_uu, props.I_vv, props.u_cg, props.v_cg  # each [B, S] for S stations
```

A, I and Q are differentiable. `compute_torsion=True` also solves for the torsion constant `J`, which is not
differentiable. For a program with several bodies, pass `name=`.

## Isocontour Extraction

2D contour lines at slice planes, with outward normals and integration weights, for surface loads:

```python
contours = prog.isocontour(plane="xz", stations=[0.0, 0.5, 1.0], normal_mode="in_plane")
r = contours[0]
r.polylines[0][0]  # [K, 2] closed polyline (design 0, contour 0)
r.normals[0][0]  # [K, 2] ('in_plane') or [K, 3] ('3d')
r.weights[0][0]  # [K] arc-length weights, their sum is the perimeter
```

## Volume Meshes

`volume_mesh` turns a program into a tetrahedral mesh for finite element analysis. It uses isosurface stuffing (Labelle
and Shewchuk 2007): a regular lattice of tets that is cut at the surface. It needs only field values, so every shape type
works.

```python
mesh = prog.volume_mesh(spacing=0.1)  # VolumeMeshResult, or a dict per body
nodes = mesh.nodes[0]  # [N, 3] float32
tets = mesh.tets[0]  # [M, 4] int64, positive orientation
```

```bash
torchcad volume-mesh part.yaml part.vtu --spacing 0.1
```

The command writes a VTU file per body and prints the node and tet counts and the range of dihedral angles.

**Spacing and alignment.** `spacing` is about the edge length of a tet. The lattice planes lie at
`bounds min + k * spacing`. A flat face on such a plane is meshed exactly. Other sharp edges come out slightly
chamfered, at the scale of `spacing`. To mesh a 5 mm plate exactly, put its faces at multiples of the spacing from the
bounds minimum.

**Quality.** The tets inside are all alike. Only those at the surface are cut. Dihedral angles stay between about 10 and
165 degrees, and the boundary nodes lie on the surface.

**Gradients.** If a parameter has `requires_grad`, the surface nodes carry gradients to it. Interior nodes are fixed.

```python
radius = torch.tensor([[1.0]], requires_grad=True)
mesh = prog.with_params(radius=radius).volume_mesh(spacing=0.1)
p = mesh.nodes[0][mesh.tets[0]]  # [M, 4, 3]
volume = torch.linalg.det(p[:, 1:] - p[:, :1]).sum() / 6
volume.backward()  # radius.grad is close to 4 pi
```

On smooth surfaces the gradient converges with the square of `spacing`. At sharp edges it is too small by an error
proportional to `spacing` (the volume of a box with respect to its size: about 9 % at 32 cells and 4 % at 64).

**Limits.** Features thinner than about `spacing` break up. The mesh is uniform, so a large solid part gets many interior
tets. If the shape reaches the edge of the bounds, a warning asks you to widen them.

## Point Clouds

```python
cloud = prog.point_cloud(spacing=0.05)  # PointCloudResult, or a dict per body
cloud.points[0]  # [N, 3], about one point per spacing² of surface
cloud.normals[0]  # [N, 3] outward
```

The points are differentiable. `torchcad point-cloud part.yaml part.ply` writes a PLY or NPZ file.

## 2D Rasterization

`rasterize_2d` samples a slice plane on a regular grid and returns a differentiable occupancy image:

```python
result = prog.rasterize_2d(plane="xy", offset=0.0, resolution=(128, 128), epsilon=0.01)
result.occupancy  # [B, H, W] about 1 inside, 0 outside
result.sdf  # [B, H, W] signed distance
```

For a program with several bodies, pass `name=`.

## SDF Slice Plane

`prog.visualize(sdf_slice="xy")` shows the field on a draggable plane, with isolines and a bold zero contour. It works
with or without a mesh. `batch_idx` selects the design. Of several bodies, the first is shown.

---

## Boundary Clipping Warning

When a shape reaches past the `bounds`, the mesh is cut off there and TorchCAD warns:

```
TorchCAD warning: shape is cut off at the mesh bounds on x_max, z_min (bounds x=[-2, 2], y=[-2, 2], z=[-2, 2]).
Enlarge the bounds to include the full shape.
```

---

## 2D Shape Validation

| Operation | Rule |
|-----------|------|
| `rotate` | the axis is perpendicular to the plane of the shape |
| `translate` | the offset lies in the plane of the shape |
| `union`, `intersection`, `difference` | all 2D shapes lie in the same plane |
| `revolve` | the plane of the shape contains the axis |

---

## See Also

- [Constraints](constraints.md): face-to-face constraints and interference
- [Meshing](octree_mesher.md) and [Feature Meshing](feature_meshing.md)
- [Batching Reference](batching.md): the `[B, K]` tensor format
- [Mass Properties](mass_properties.md): density, material, center of gravity, inertia
- [Aerodynamics](aerodynamics.md): CST wing geometry and solvers
