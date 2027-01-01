---
title: Mass Properties
description: Mass, center of gravity and inertia of parts with a density, a material or datasheet values
---

`prog.mass_properties()` returns mass, center of gravity (CG) and inertia of all **massive parts** of a program. A
massive part is a shape that declares `density:`, `material:` or `mass_properties:`.

```yaml
# drone_arm.yaml
bounds: { x: [-0.5, 0.5], y: [-0.5, 0.5], z: [-0.5, 0.5], resolution: 64, batch_size: 1 }
params: { motor_x: 0.3 }
shapes:
  arm: { type: box, size: [0.8, 0.1, 0.1], material: cfrp }
  motor:
    type: sphere
    radius: 0.05
    center: [0, 0, 0]
    mass_properties: { mass: 0.09, cg: [0, 0, 0], inertia: [1.2e-5, 1.2e-5, 2.0e-5] }
  mounted_motor: { type: translate, shape: motor, offset: [$motor_x, 0, 0.1] }
  arm_with_motor: { type: union, shapes: [arm, mounted_motor] }
output: arm_with_motor
```

```python
from torchcad import CADProgram

prog = CADProgram.load_from_yaml("drone_arm.yaml")
report = prog.mass_properties()

report.total_mass  # [B]
report.total_cg  # [B, 3]
report.total_inertia_cg  # [B, 3, 3] about the CG of the assembly, world frame
report.part_mass  # {name: [B]}
report.part_cg  # {name: [B, 3]}
report.part_inertia_cg  # {name: [B, 3, 3]}
report.warnings  # list of strings
```

**Units.** TorchCAD has no unit system. The material table is in kg/m³, so with `material:` the coordinates must be in
meters to get kilograms. Coordinates in millimeters give a mass that is wrong by a factor of 10⁹, without a warning.

## YAML keys

**`density:`** is a positive number.

**`material:`** is a name from `torchcad.measure.materials.MATERIALS`: `balsa`, `plywood_birch`, `cfrp`, `gfrp`, `pla`,
`abs`, `eps_foam`, `xps_foam`, `aluminum_6061`, `steel`, `brass`, `titanium_6al4v`. The densities are typical values.
Use `density:` for an exact one.

**`mass_properties:`** gives the values of a bought part, such as a motor or a battery, from its datasheet:

| Key | Meaning |
|---|---|
| `mass` | required, > 0 |
| `cg` | optional `[x, y, z]`. Default: the CG of the geometry |
| `inertia` | optional, the diagonal `[Ixx, Iyy, Izz]` or a symmetric 3x3 matrix. Default: zero (a point mass) |

The inertia must be physically possible: no negative principal moment, and none larger than the sum of the other two.

A shape takes only one of the three keys.

**Frame.** The values are declared in the shape's own frame. `translate`, `rotate`, `scale` and `mirror` move them with
the geometry. Declare a bought part once, and place it with its transform.

**`shell`, `fillet` and `inverse`** change the solid. A `density` on the shape below them would give the mass of the old
solid, so it raises an error. Put the `density` on the shell, fillet or inverse node.

## `prog.mass_properties()`

```python
prog.mass_properties(
    mesh_result=None, shapes=None, resolution=None, mesher="sparse-dmc"
)
```

- `mesh_result`: the result of `prog.mesh()`, to measure the parts from the meshes of the output bodies. Default: each
  part is meshed internally. See [Mass from a mesh](#mass-from-a-mesh).
- `shapes`: names of the parts to report. Default: every massive part.
- `resolution`: mesh resolution for the parts that need a mesh. Default: `bounds.resolution`. On thin parts the mass
  converges with resolution, so use a higher `resolution` for thin walls. Not with `mesh_result`.
- `mesher`: `"sparse-dmc"` (default) or `"octree"`. Not with `mesh_result`.

On the command line:

```bash
torchcad measure mass-properties part.yaml --resolution 128
```

In the GUI, the **Measure** tab shows the total and one line per part.

## Mass from a mesh

`prog.mesh()` returns one mesh per output body. `mass_properties` can use these meshes when each massive part that
needs a mesh is exactly one output body: `output:` names the part, or reaches it through `translate`, `rotate`, `scale`
and `mirror` only.

```yaml
shapes:
  arm: { type: box, size: [0.8, 0.1, 0.1], material: cfrp }
  motor: { type: sphere, radius: 0.05, center: [0, 0, 0], density: 4000 }
  mounted_motor: { type: translate, shape: motor, offset: [0.3, 0, 0.1] }
output: [arm, mounted_motor]
```

```python
meshes = prog.mesh()
report = prog.mass_properties(meshes)  # no second mesh
volumes = prog.compute_volume(meshes)
```

A `ValueError` is raised if a part is not exactly one body, for example two parts in one `union`. Call
`mass_properties()` without a mesh for these programs. A part with `mass_properties:` and a `cg` needs no mesh, so it
can be anywhere.

`prog.mesh()` meshes only the bodies of `render:` by default. Use `prog.mesh(bodies="all")` if a massive part is not in
`render:`.

## Rules

A `ValueError` is raised if

1. the program has no massive part,
2. a massive part is not reachable from `output:`, or lies under an operation other than a boolean or a transform, such
   as `loft`, `extrude`, `revolve` or `shell`,
3. the same massive shape reaches the output more than once (declare one shape per instance),
4. a shape declares both a density and `mass_properties:`,
5. a massive shape contains another massive shape, which would count the mass twice,
6. a part lies outside the bounds, or its mesh is inside out.

A massive part is measured as declared. When a later boolean cuts into it, its mass does not change. Declare the density
on the cut shape to measure the cut part.

## Multi-file assemblies

Massive parts of an imported file are reported as `namespace.name` and count toward the total. Only one level of
`import:` is supported: an imported file that itself imports massive parts raises an error.

## Gradients

All values are differentiable, and each design of a batch is independent.

- **Pose parameters** (`translate`, `rotate`, `scale`, `mirror`) have exact gradients. A part is meshed once and then
  only transformed.
- **Shape parameters** have gradients through the mesh.

In an optimization loop, update a pose parameter in place (as `optimizer.step()` does) and call `mass_properties()` again
on the same program. It reuses the mesh of the part. `with_params()` creates a new program that meshes again.
