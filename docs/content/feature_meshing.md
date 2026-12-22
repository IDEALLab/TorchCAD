---
title: Feature Meshing
description: Triangle meshes with sharp edges, whose faces, edges and corners carry names from the CAD program
---

`prog.feature_mesh()` returns a triangle mesh that resolves edges sharply and labels faces and edges by the primitives
they descend from. The labels derive from the structure of the program, so they persist when parameters or the topology
change.

```yaml
# bracket.yaml
bounds: { x: [-2, 2], y: [-2, 2], z: [-2, 2], resolution: 32, batch_size: 1 }
params: { boss_r: 0.5 }
shapes:
  plate: { type: box, size: [2.4, 1.6, 0.4] }
  boss_circle: { type: circle, radius: $boss_r, center: [0.35, 0], plane: xy }
  boss: { type: extrude, shape: boss_circle, axis: z, min: -0.2, max: 0.6 }
  bracket: { type: union, shapes: [plate, boss] }
output: bracket
```

```python
from torchcad import CADProgram

prog = CADProgram.load_from_yaml("bracket.yaml")
mesh = prog.feature_mesh(resolution=32)  # FeatureMeshResult
labels = mesh.labels[0]  # labels of design 0

labels.face_names
# ['bracket/plate/right', 'bracket/plate/left', 'bracket/plate/back', 'bracket/plate/front',
#  'bracket/plate/top', 'bracket/plate/bottom', 'bracket/boss/boss_circle', 'bracket/boss/start',
#  'bracket/boss/end']
```

## Signature

```python
prog.feature_mesh(resolution=None, spacing=None, bodies="render", **settings)
```

| Argument | Meaning |
|---|---|
| `resolution` | cells of the base mesh across the largest extent of the bounds, rounded up to a power of 2. Default: `bounds.resolution` |
| `spacing` | cell size in model units, instead of `resolution` |
| `bodies` | `"render"` (default: the bodies under `render:` in the YAML, else all outputs) or `"all"` |
| `settings` | fields of `torchcad.sharp.Config` by name, for example `edge_long=1.0` for shorter edges |

A program with one output returns one `FeatureMeshResult`. A program with several outputs returns a dict from body name
to `FeatureMeshResult`. Each result holds one mesh per design of the batch. All bodies and designs are meshed in one
call.

`FeatureMeshResult` is a `MeshResult` with one more field, `labels`. It works wherever a mesh does:
`compute_volume`, `compute_surface_area`, `visualize`, `save_mesh_image`. Its vertices are float64.

## Labels

`mesh.labels[b]` holds the labels of design b:

| Field | Content |
|---|---|
| `face_names` | the name of each face |
| `tri` | `[T, 3]` triangles, sorted by face (the same tensor as `mesh.faces[b]`) |
| `tri_face` | `[T]` the face of each triangle, -1 if unknown |
| `face_offsets` | the triangles of face f are `tri[face_offsets[f]:face_offsets[f + 1]]` |
| `face_parent` | for a face of a blend: the index of the blend, else -1 |
| `curve_faces` | `[K, 2]` the two faces that meet at each edge curve, -1 if unknown |
| `seg` | `[S, 2]` edge segments, sorted by curve and in order along each curve |
| `curve_offsets` | the segments of curve k are `seg[curve_offsets[k]:curve_offsets[k + 1]]` |
| `curve_closed` | `[K]` true for a closed loop |
| `curve_smooth` | `[K]` true where the two faces meet tangentially, without a crease |
| `corners` | the nodes where edge curves meet |
| `node_kind` | `[V]` 0 on a face, 1 on an edge, 2 on a corner |

### Names

A face name is the path from the body down to the face, `body/.../shape/face`. The faces of each primitive and
operation are listed under [Face references](constraints.md#face-references): `top` and `bottom` of a box, `start` and
`end` of an extrude, and so on. The side of an extruded circle has the name of the circle.

- Boolean operations and rigid transforms keep the faces of their children. The faces of a subtracted shape become the
  walls of the cut.
- A face stays in `face_names` when a boolean operation removes it. It then has no triangles.
- The blend of a `blend_union` is split by the faces it connects. Its faces are named `blend|face_a|face_b`. The side of
  a `loft` between two different profiles is split in the same way.
- When a shape is used twice under the same parent, the second use ends in `#2`.

Edges have no name of their own. The pair of faces that meet there identifies them.

### Select a face or an edge

```python
def face_triangles(labels, name):
    f = labels.face_names.index(name)
    return labels.tri[labels.face_offsets[f] : labels.face_offsets[f + 1]]


def edge_segments(labels, face_a, face_b):
    pair = {labels.face_names.index(face_a), labels.face_names.index(face_b)}
    curves = [
        k for k, faces in enumerate(labels.curve_faces.tolist()) if set(faces) == pair
    ]
    return [
        labels.seg[labels.curve_offsets[k] : labels.curve_offsets[k + 1]]
        for k in curves
    ]


top = face_triangles(labels, "bracket/plate/top")  # [T_top, 3] node indices
rim = edge_segments(
    labels, "bracket/plate/top", "bracket/boss/boss_circle"
)  # one curve, a circle
```

Two faces can meet in several curves, so `edge_segments` returns a list. In the [GUI](gui.md), the display mode
**Feature mesh** draws the labels, and a click on a face, edge or corner shows its name.

## How it works

The mesher starts from a dual marching cubes mesh (see [Meshing](octree_mesher.md)). Each vertex is moved onto the
surface and assigned to the face it lies on. A triangle whose vertices belong to different faces crosses an edge. There,
the mesher solves for the point where both faces meet, or for the corner where three faces meet, and splits the triangle
at these points. The mesh is then refined, relaxed near the edges and cleaned of folded triangles.

## Gradients

<!-- verify after shape-velocity merge -->
The mesh is extracted with detached parameters, and the gradients are attached to its final vertices in a separate step.
Every triangle lies on a single face, so each vertex takes the velocity that best fits, by least squares, the normal
speed of the triangles around it: a vertex in a face follows that face, a vertex on an edge follows both faces, and a
corner follows all three.

```python
import torch

boss_r = torch.tensor([[0.5]], requires_grad=True)
mesh = prog.with_params(boss_r=boss_r).feature_mesh(resolution=32)
v, labels = mesh.vertices[0], mesh.labels[0]
rim = edge_segments(labels, "bracket/plate/top", "bracket/boss/boss_circle")[0]
length = (v[rim[:, 1]] - v[rim[:, 0]]).norm(dim=1).sum()  # 3.14
length.backward()
boss_r.grad  # 6.28: the length of a circle is 2 pi r
```

The number of triangles and the labels are discrete and carry no gradient. Without a parameter that requires grad, the
vertices have no graph.

## Resolution

- Edges and corners are solved onto the exact geometry, so they are sharp at any resolution. A finer grid improves
  curved faces and small features.
- Start at 32 or 64. Every wall, gap and face should be at least one cell thick, with a cell size of the largest bounds
  extent divided by `resolution`.
- When the grid misses a thin face, a `ThinFaceWarning` names the faces and gives the resolution to use.

## Limits

- CPU and CUDA only. MPS has no float64.
- `smooth_intersection`, `smooth_difference` and a `blend_union` of three or more shapes raise a `NotImplementedError`.
  Nest `blend_union` in pairs, or use `prog.mesh()`.
- The inner and outer wall of a `shell` share one label per face of its child.
- Do not call it under `torch.inference_mode()`. `torch.no_grad()` works.
