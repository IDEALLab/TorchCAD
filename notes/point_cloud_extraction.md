# Differentiable point cloud extraction

Module: `torchcad/pointcloud/core.py` (`sample_surface_points`). API: `sdf_to_point_cloud`,
`Shape.get_point_cloud`, `CADProgram.point_cloud`, CLI `torchcad point-cloud`, GUI display mode.

## Goal

Points on f = 0 for downstream differentiable models (gripper placement scoring, location
proposals). Cheap, parallel over points and over the batch B, exact first-order grads.

## Pipeline

1. Seeds: centers of octree cells with a sign change (reuses `octree_sdf_eval`, one octree for all rows).
2. Snap without grad: k Newton steps `x <- x - f grad f / |grad f|^2`; drop points with |f| > 1e-4 h.
3. Density: keep each point with probability `1 / |n|_1`.
4. Grad: one probe at `x - 0.01 h n`, `x = x0 + n V`, `V = -(df/dtheta) / |grad f|`
   (implicit function theorem, MeshSDF / IDR). The value is x0.
5. Creases: thin to one point per cell, least-squares velocity over all faces (`_least_squares_velocity`).

## Decisions

| Topic | Chosen | Rejected and why |
|---|---|---|
| Seeds | octree cell centers | coarse sparse-dmc faces: needs a mesh; only pays off for differentiable area weights |
| Grad | per-point IFT at the point | interpolate mesh-node velocity: mesh-resolution error |
| Density | subsample with `1/|n|_1` | reject points that leave their cell: drops 0-18 % depending on orientation |
| Area weights | not in v1 | the learned scorer takes unweighted points; mesh-face areas with node velocity are the cheap route if an integral loss needs them later (curvature route fails on CAD creases) |
| Creases | keep, thin to 1 per cell, 2-3 face velocity | drop all: loses edges, which matter for grasping |
| Normal grad | `create_graph` on the probe gradient | separate eval at the moved point: +1 field call per point |
| Grid size | `resolution` or `spacing`, default YAML `bounds.resolution`, same for mesh / volume_mesh / point_cloud | one knob per extractor (was: resolution for mesh, spacing for tets) |
| Multi-body | dict per body, each body alone | union + body label: not needed now |
| Output | `PointCloudResult` with B lists; PLY / NPZ in CLI | fixed-N padded tensors: left to the consumer |

## Why `1/|n|_1`

A plane with unit normal n cuts on average `|n|_1 / h^2` cubes of size h per unit area
(`|n|_1 = |nx| + |ny| + |nz|`). Proof sketch: a grid column of base h^2 holds plane area
`h^2 / |nz|`; across it the plane rises `(|nx| + |ny|) h / |nz|`, so it cuts
`1 + (|nx| + |ny|) / |nz|` cubes on average. One seed per cube gives density proportional to
`|n|_1` (up to sqrt 3 on diagonal faces). Keep probability `1/|n|_1` gives `1/h^2` for all
orientations. Measured: axis 1.00, 45 deg 1.01, diagonal 0.99, random 1.0 (with the cell-reject
removed).

## Grad accuracy

- Face points: exact first order. Box `d sum x / d a` = 2727.8 vs 2728 at res 128, sphere `d|x|/dr` = N.
- Normal grad misses `H v` (normal change from the point motion). For exact SDFs `H grad f = 0`
  and v is along grad f, so the term is zero. For fields that are not exact SDFs it is approximate.
- Crease probe: `x - eps (n_1 + n_0 / 2)` gives the other face of a convex edge (`x - eps n_1` alone
  lies on the other face plane at a right-angle edge). Concave creases: seeds rarely snap there.
- Cost: field calls are the same with and without grad (test `test_normal_gradient_costs_no_extra_field_calls`).
  Normal grad costs a double backward only if the loss uses the normals.

## Field calls and snap steps (2026-10-28)

Per body: octree (~4) + snap_steps + 1 probe (+ 1-2 crease probes on CAD parts with sharp edges).
The batch size comes from the octree output, and the on-surface check uses the probe
(`f(x) ~ f_probe + eps cos |grad f|`), so neither needs its own call. Aero fields cost ~170-300 ms
per call for any point count, so calls dominate there.

Snap-step study, 8 programs, res 64/128/256, worst program per row (true |f| / h of all points):

| start | steps | kept at 1e-4 h | p99 residual | calls/body |
|---|---|---|---|---|
| center | 0 | 0 % | 0.8 | 5 |
| center | 1 | 43-62 % (worst), 90-94 % (all) | 0.02-0.27 | 6 |
| center | 2 (default) | 98.7-99.6 % | 1e-5-2e-4 | 7 |
| center | 3 | 99.1-99.2 % | 1e-5-6e-5 | 8 |
| corner step | 1 | 95-99 % | 2e-4-2e-3 | 6 |
| corner step | 2 | 99.7-99.9 % | 3e-6-1e-5 | 7 |

The median residual reaches the fp32 floor (~1e-7 h) at 2 steps; 3 steps add nothing.
The corner step (Newton step from trilinear corner values, no call) removes all sharp-edge points
on a box: those seeds land inside the solid and then snap onto one face. Rejected and removed:
edge points matter for grasping, and 2 steps from the center give the same residual.

## Octree depth vs snap steps (2026-10-28)

`coarse_factor` = target resolution / first octree grid resolution. Each halving saves one field
call per body but makes the first grid 8x larger. Sweep: 7 programs, res 128/256, cf 2/4/8/16,
snap 2/3. The final cell set is the same for all cf, so kept fraction, residual and density do not
change; only cost does.

| res 256, snap 2 | cf 2 | cf 4 | cf 8 (default) | cf 16 |
|---|---|---|---|---|
| stingray time / peak mem | 4.08 s / 15.5 GB | 1.86 s / 2.0 GB | 1.85 s / 1.8 GB | 2.09 s / 1.8 GB |
| BWB | 8.88 s / 15.6 GB | 5.02 s / 2.0 GB | 5.48 s / 1.6 GB | 6.02 s / 1.6 GB |
| CAD parts | 18-38 ms / 1.4 GB | 9-26 ms | 9-28 ms | 9-29 ms |

Decision: keep cf 8 and snap 2. cf 4 saves at most ~10-15 % on aero fields; cf 2 can use 8x the
memory. Fields that are not exact SDFs converge more slowly: BWB res 256 keeps 98.3 % with 2 steps,
99.6 % with 3. BWB at res 128 loses surface (density 0.65-0.71) because some wing parts are
thinner than one cell; that is a resolution limit, not a snap limit.

## Snap cycles (2026-10-28, supersedes the snap-step defaults above)

`snap_steps` now counts cycles of one move and one field call; the call of the last cycle is the
probe (grads, normals). Cycle 1 moves by one Newton step from the trilinear interpolant of the
octree corner values. Minimum 1, default 1. Keep rule (no hyperparameter): drop a point only if
its residual is above the half cell diagonal, sqrt 3 / 2 h (diverged). Crease detection is off
for 1 cycle (the normal before the probe is the trilinear estimate).

| res | cycles | calls/body | median \|f\|/h | p99 \|f\|/h | density |
|---|---|---|---|---|---|
| 64 | 1 | 5 | 3e-2 | 0.49 | 0.77-1.03 |
| 64 | 2 | 6 | 3e-7 | 2e-3 | 0.77-1.03 |
| 64 | 3 | 7 | 4e-8 | 3e-6 | 0.74-1.03 |
| 256 | 1 | 5 | 6e-3 | 0.35 | 0.98-1.01 |
| 256 | 2 | 6 | 1e-6 | 2e-4 | 0.98-1.01 |
| 256 | 3 | 7 | 1e-7 | 1e-5 | 0.98-1.01 |

Accepted: with the trilinear first move, sharp edges are rounded (1 cycle) or covered by face
points next to the edge (2+ cycles). Aero at the default: stingray 0.97 s (mesh 0.85 s), BWB 3.5 s
(mesh 2.6 s), before 2.3 s / 8.5 s.
