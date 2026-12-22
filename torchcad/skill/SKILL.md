---
name: torchcad
description: TorchCAD is a PyTorch-based differentiable SDF CAD library. CAD programs are written as declarative YAML and inspected with the `torchcad` CLI. Use this skill when the user asks you to design, modify, or diagnose 3D geometry expressed as TorchCAD YAML.
---

# TorchCAD

You're designing real components, not arranging primitives. When asked for a
bracket, mount, enclosure, fixture — anything an engineer would draw — think
first, model second. Before writing YAML, name the load case, the material, and
the manufacturing process. Then bring the design knowledge you already have for
that combination. The goal is a part a senior engineer would sign off on without
asking for changes. Put real effort in.

Iterate on the YAML, run `torchcad snapshot` to see the geometry and read
diagnostics, repeat until done.

The full YAML schema (every primitive and operation) lives in
`docs/content/shapes.md`. Read it before writing non-trivial YAML.
For mass/CG/inertia (`density:`/`material:`/`mass_properties:`), see
`docs/content/mass_properties.md`. For assembly constraints between named faces
and interference between bodies (`constraints:`), see `docs/content/constraints.md`.

## CLI

```bash
torchcad evaluate <yaml>            # fast parse + validate + lazy-build, no mesh
torchcad snapshot <yaml> <out_dir>  # mesh + 7 surface views + slice grids + summary.json
torchcad import <mesh-or-step>      # bake STEP/STL/OBJ -> sparse SDF asset (.safetensors)
```

`torchcad import` produces a `.safetensors` asset and prints a paste-ready
`imported_sdf_lookup` node. Use `-q fine` for higher precision; the source must
be a single watertight solid. See `docs/content/shapes.md` →
"Imported SDF Primitives". Needs `pip install "torchcad[import]"`.

Flags on `snapshot`:
- `-r, --resolution N` — override `bounds.resolution` (lower = faster).
- `-s, --spacing X` — cell size in model units, instead of `--resolution`.
- `--mesher {octree,sparse-dmc}` — mesher (default octree).
- `--width N --height N` — surface-view PNG size (default 800x600).
- `--outlines` — black silhouette + crease lines on the views (default off).
  Python: `outlines=True` on `save_mesh_image` / `visualize`.

## Python checks

```python
from torchcad import CADProgram

prog = CADProgram.load_from_yaml("part.yaml")
prog.evaluate_constraints()      # residuals of the face constraints
prog.evaluate_interferences()    # overlap and clearance of the interference constraints
mesh = prog.feature_mesh()       # sharp edges, labels by face name
mesh.labels[0].face_names        # e.g. bracket/plate/top
```

Use the face names to select faces and edges. See `docs/content/feature_meshing.md`.

## Snapshot output

```
out_dir/
  mesh.obj            re-use artifact
  summary.json        diagnostics (counts, bbox, volume, topology, anomalies;
                       + centroid/inertia when watertight)
  iso.png, front.png, back.png, left.png, right.png, top.png, bottom.png
  slices/field.png    3x9 SDF heatmap (RdBu, black zero-contour)
  slices/occupancy.png  3x9 per-body filled regions, palette + legend
```

## Inner loop

After every snapshot:

1. **Read `summary.json` first.** Numbers expose failures renders hide: check
   `topology.watertight`, `bbox` (right scale?), `volume` (right sign and
   magnitude?), `anomalies`.
2. **Diff topology counts across snapshots after every boolean.**
   `vertices` / `faces` unchanged after a union, difference, or intersection
   means the op was a silent no-op — operands disjoint, fully contained, or
   coincident. The most common way complex booleans fail.
3. **Then look at `iso.png`.** Pull axial views only when iso leaves a
   question open. For internal cavities, intersections, or per-body overlap,
   read `slices/field.png` and `slices/occupancy.png`.

If snapshot fails or geometry is wrong, fix the underlying cause. Do not
delete the failing operation — design intent disappears with it.

## Authoring order

Inside the YAML, structure shapes in this order:

1. `params:` — name everything reusable.
2. Atomic primitives (boxes, spheres, profiles).
3. Transforms (translate / rotate / scale / mirror) per primitive.
4. Booleans (union / difference / intersection) last.

Keep boolean trees shallow. Name intermediate shapes so a failed snapshot
points at the lowest broken layer, not a 5-deep combinator.
