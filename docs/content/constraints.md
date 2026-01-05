---
title: Constraints
description: Assembly constraints between faces and interference between bodies, declared in YAML and evaluated as differentiable residuals
---

Constraints relate the bodies of a program: a face lies against another face, a pin is coaxial with a hole, two
bodies keep a clearance. They are declared in the YAML under `constraints:`, next to the geometry. TorchCAD measures
them as differentiable residual rows. It does not solve them: you choose the optimizer.

```yaml
bounds:
  x: [-1.5, 1.5]
  y: [-1.5, 1.5]
  z: [-1.0, 1.5]
  resolution: 64
  batch_size: 1
params:
  key_z: 0.6
shapes:
  floor: { type: box, size: [2.0, 2.0, 0.2], center: [0, 0, 0] }
  key: { type: box, size: [0.4, 0.4, 0.4], center: [0, 0, $key_z] }
output: [floor, key]
constraints:
  key_on_floor: { type: touch, face_a: floor/top, face_b: key/bottom }
```

```python
import torch
from torchcad import CADProgram

prog = CADProgram.load_from_yaml("key.yaml")
key_z = torch.tensor([[0.6]], requires_grad=True)
rows = prog.with_params(key_z=key_z).evaluate_constraints()

touch = rows["key_on_floor"]
touch.equalities  # [B, 3], want == 0. Here [0.3, 0, 0]: the key floats 0.3 above
touch.inequalities  # [B, 1], want <= 0
touch.equalities.pow(2).sum().backward()  # the gradient reaches key_z
```

## Evaluating

| Call | Evaluates |
|---|---|
| `prog.evaluate_constraints(constraints="all")` | the face constraints |
| `prog.evaluate_interferences(constraints="all")` | the entries of `type: interference` |

`constraints` is `"all"` or a list of names. Both calls return a dict from name to `torchcad.constraints.Residual`,
in YAML order for `"all"`:

| Field | Content |
|---|---|
| `equalities` | `[B, k]`, want == 0 |
| `inequalities` | `[B, m]`, want <= 0 |
| `points` | list of detached `[B, 3]` points where the rows were measured, for plots |
| `faces` | the resolved face paths the constraint reads (empty for an interference) |
| `times` | swept interference only: the path time of the deepest point |

B is `bounds.batch_size`. The rows are float64 if a float param is float64, else float32.

### The "within bounds" row

Both calls add one automatic row named `within bounds`. It is 0 while the bodies that the evaluated constraints read
stay inside the program bounds, and grows with how far they reach outside. Include it in your objective: an
interference is only measured inside the bounds. Its `faces` are the body names. No constraint may use this name.

## Face references

A face is written as `node/face`. The reference can be a full path from the body down (`a/turned_a/box_a/top`), a node
name that is used once, or the end of exactly one path (`box_a/top`). An ambiguous reference raises an error that
lists the matching paths.

| Node | Faces |
|---|---|
| `box` | `right`, `left` (+x, -x), `back`, `front` (+y, -y), `top`, `bottom` (+z, -z) |
| `rectangle` | the edges, with the same names by the direction of their normal |
| `circle` | one face: the node itself |
| `extrude` | the caps `start` (at `min`) and `end` (at `max`), and the faces of its 2D shape as sides |
| `revolve` (partial) | the end caps `start` and `end`, and the faces of its 2D shape |

Each face has a kind, which decides the constraints it can take:

| Kind | Examples |
|---|---|
| flat | a box face, a cap of an extrude, the side of an extruded rectangle |
| axial | the side of an extruded circle, the cylinders, cones and tori of a revolve |
| freeform | a sphere, a Bezier surface, a neural shape |

Boolean operations and rigid transforms keep the faces of their children.

## Constraint types

The column order is fixed, so you can index columns.

| Type | Keys | Faces | Equalities | Inequalities |
|---|---|---|---|---|
| `touch` | `face_a`, `face_b` | flat, flat | `[gap, turn_1, turn_2]` | `[exists]` |
| `align` | `face_a`, `face_b` | flat, flat | `[gap, turn_1, turn_2]` | `[exists]` |
| `parallel` | `face_a`, `face_b` | flat or axial | same kind: `[tilt_1, tilt_2]`<br>flat and axial: `[d . n]` | `[exists]` |
| `perpendicular` | `face_a`, `face_b` | flat or axial | same kind: `[d_a . d_b]`<br>flat and axial: `[tilt_1, tilt_2]` | `[exists]` |
| `distance` | `face_a`, `face_b`, `distance`, `to` | any | see [Distance](#distance) | `[exists]`<br>`to: closest`: `[at_contact]` |
| `angle` | `face_a`, `face_b`, `degrees`, `about` | flat or axial | `[angle - degrees]` | `[exists]` |
| `coaxial` | `face_a`, `face_b` | axial, axial | `[tilt_1, tilt_2, off_1, off_2]` | `[exists]` |
| `tangent` | `face_a`, `face_b` | any but flat, flat | flat and axial: `[gap, (n_a + n_b) . d]`<br>axial, axial: `[gap, tilt_1, tilt_2]`<br>with a freeform face: `[gap, turn_1, turn_2]` | flat and axial: `[side, at_contact]`<br>else: `[at_contact]` |
| `gap` | `face_a`, `face_b`, `minimum`, `maximum` | any | flat, flat: `[turn_1, turn_2]`<br>else: none | `[minimum - gap]`, `[gap - maximum]` (those given), then<br>flat, flat: `[exists]`, else: `[at_contact]` |
| `seat` | `walls`, `faces` (3 each) | flat | `[gap, turn_1, turn_2, edge_gap, turn_about_n, corner_gap]` | `[exists, exists, exists]` |

- **gap** is signed: positive apart, negative in overlap.
- **turn** is how far the normals are from the wanted direction, in radians. **tilt** is 0 when two directions are
  parallel, whichever way they point (its length is the sine of the angle).
- **n** is the unit normal of a flat face and **d** the direction of an axis.
- **off** is the offset between two axes.
- **exists** is <= 0 when some part of each face is on the surface of its body. It is > 0 when a boolean operation
  has removed the face.
- **at_contact** is <= 0 when each face is on the surface at the measured points.
- **side** is <= 0 when the axis is in front of the flat face.

`touch` wants the normals opposite (a part on a table). `align` wants them the same (two tops in one plane). The
planes must meet, but the faces need not overlap.

### Distance

| Faces | `to` | Equalities |
|---|---|---|
| flat, flat | not allowed | `[gap - distance, tilt_1, tilt_2]` |
| flat and axial | `axis` | `[s - distance, d . n]`, with s the signed distance from the plane to the axis |
| axial, axial | `axis` | <code>[&#124;off&#124; - distance, tilt_1, tilt_2]</code> (use `coaxial` for distance 0) |
| any pair with a face that is not flat | `closest` | `[gap - distance]`, with the gap of the closest points |

Between two flat faces the distance is measured along the outward normal of `face_a`.

### Angle

Without `about` the angle has no direction: 0 to 180 degrees between two flat faces, 0 to 90 with an axial face. Use
`perpendicular` for 90 degrees, which raises an error here.

With `about: x`, `y` or `z` (an axis of the body of `face_a`, flat faces only) the angle is the right-hand turn from
`face_a` to `face_b`, from -180 to 180 degrees.

### Gap

Give `minimum`, `maximum` or both. A negative range is a press fit. `maximum` needs two flat faces.

### Seat

A `seat` locates a part on three walls. `walls` and `faces` list the primary, secondary and tertiary flat faces. The
three `faces` belong to one body. The primary face lies flat on its wall (3 rows), the secondary touches along a line
(2 rows) and the tertiary at a point (1 row).

```yaml
constraints:
  lens_seat:
    type: seat
    walls: [shoulder/front, datum/left, floor/bottom]
    faces: [lens/back, lens/left, lens/bottom]
```

## Interference

An interference entry measures how much two bodies come closer than a clearance.

```yaml
constraints:
  lid_clear_of_arm: { type: interference, bodies: [lid, arm], clearance: 0.02, resolution: 64 }
```

| Key | Meaning |
|---|---|
| `bodies` | two different names from `output` |
| `clearance` | the gap to keep, >= 0 (default 0) |
| `resolution` | required: cells per axis across the bounds, 16 times a power of 2 (16, 32, 64, ...) |
| `path` | optional: a path that moves the first body, see below |

The residual has no equalities and one inequality `[B, 1]`: 0 when the bodies are at least `clearance` apart, and
greater than 0 when they come closer. `points` holds the deepest point. It is NaN for a design without overlap, and
the list is empty when no design overlaps.

## Swept interference

With `path:` the first body moves along a path while the second stays. The row is 0 only when the bodies keep the
clearance at every path time t in [0, 1], both ends included.

```yaml
paths:
  pull_out:
    type: bspline
    shape: pcb # the moving body, also bodies[0]
    degree: 2
    points: [[0, 0, 0.004], [0, 0.05, 0.02], [0, 0.3, 0.2]]
    rotations: [[0, 0, 0], [0, 0, 10], [0, 0, 30]]
constraints:
  pcb_clear_of_pins: { type: interference, bodies: [pcb, pins], clearance: 0.002, resolution: 64, path: pull_out }
```

| Path type | Keys |
|---|---|
| `linear` | `translate_by`, optional `rotate_by` |
| `bezier` | `p1`, `p2`, `p3`, optional `rotate_by` |
| `bspline` | `points`, `degree`, optional `rotations` |

- Every path starts at the placed position of the body (t = 0). Points are offsets from there, and the start itself is
  not listed.
- `rotate_by` is `{axis: x, angle: 90}`. `rotations` has one rotation vector per point, in degrees (direction = axis,
  length = angle). The body turns about the origin.
- `times` holds the path time of the deepest point, `points` the deepest point.
- For a move that starts in contact, such as a pin pulled out of its hole, use `clearance: 0`: exact contact reads 0.
- The within bounds row covers only the body that stays.
- `prog.path_bending_energy("pull_out")` returns a differentiable smoothness measure (0 for a straight path), which
  you can add to your objective.

Two programs to start from are `examples/core/yaml/box_past_post_swept.yaml` and
`examples/core/yaml/pin_lift_swept.yaml`.
