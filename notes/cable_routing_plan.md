# TorchCAD Cable/Tube Routing — Implementation Plan

## Context

TorchCAD is SDF-native: a solid is defined by its field, and there are no B-rep
features (faces/edges/vertices) to select. Cable/tube routing needs two things that
don't exist yet: (1) a swept-tube primitive with a curvature/min-bend-radius readout,
and (2) a way to attach a cable end to a *named anchor on a component* — a "port" —
that stays glued to that component as it is moved, rotated, unioned, and re-rotated
anywhere in the scene.

The elegant resolution avoids becoming a B-rep: the **SDF stays the sole definition of
the solid**, and ports are **decorations that ride alongside the field** — never
intersected, trimmed, stitched, or used to define the boundary, and carrying no
adjacency topology. A port is a frame defined in a component's local coordinates and
pushed *up* the transform tree as the exact dual of how an SDF query point is pushed
*down*: each transform applies only its own local forward map (the algebraic inverse of
the inverse map it already applies to query points), so arbitrary nesting
(`rotate(union(A, B))` about an off-center axis) composes automatically with no node
ever seeing the composite transform.

Ports are built as the first concrete subclass of a generic `Datum` so that edges/
surface-patches can be added later as new subclasses with **zero further changes to the
transform ops** (they ride the identical dual-walk).

## Decisions (locked)

- **Cable shape**: ends snap to two resolved ports (position + port direction as the
  clamped end tangent); intermediate control points are editable, given in YAML.
- **Spline type**: cubic Hermite — takes endpoint positions + tangents (= port
  directions) directly, no control-point conversion needed.
- **Port transport**: frames pushed up the tree via per-op forward maps; CSG ops merge
  child datum namespaces. No node computes the composite transform.
- **Port ref syntax**: `<node>.<datum>` — the left side must be a named program node;
  deep nesting (`a.b.c.port`) is a build-time error (user should reference the
  fully-assembled node where `merge_datums` has namespaced the port as `b.c.port`).
- **Datum scope (v1)**: generic `Datum` interface + `push_forward`; only `Port`
  concrete. `Edge`/`FacePatch` deferred.
- **Not a B-rep**: SDF is the truth; datums are pure annotations. Booleans carry+merge
  them, never reconcile by intersection. No adjacency graph.
- **Blast radius**: SDF eval / meshing (sharpmc, sparsedmc) / autograd / batching are
  **untouched**. Existing-code edits are ~1 propagation call at the single
  `return Shape(...)` site in ~10 small op files, plus dispatch/schema lines.

## Build in phases (viz-check + commit between each)

### Phase 1 — Cable geometry primitive (no datums yet)
- Add a `cable_path` primitive: polyline-of-capsules SDF. Sample a **cubic Hermite
  spline** through an explicit list of points (tangents auto-computed via Catmull-Rom
  finite-difference for interior knots; endpoint tangents given or zero) into N segments;
  `sdf = min` over segments of the capsule SDF. Constant radius in v1 (varying radius
  deferred). Vectorize by batching segments into a tensor dim (see
  `sdf_intersection_min_along_sequence` precedent).
- Add a curvature/min-bend-radius measurement: `κ(t) = |r'×r''| / |r'|³` via autograd
  on the Hermite parametrization (reuse the `torch.autograd.grad` pattern in
  `torchcad/measure/isocontour.py:_compute_3d_normals`). Expose `min_bend_radius =
  1/κ_max`.
- YAML uses literal points + radius. Renders; curvature verified against a known circular
  arc (analytic κ = 1/R).

### Phase 2 — Generic Datum + Port core (the only edits to existing code)
- New `torchcad/datum.py`:
  - `Datum` base with `push_forward(point_map, jac) -> Datum` (stores data in local
    coords; returns a transformed copy).
  - `Port(Datum)`: frame = `origin [B,3]` + `direction [B,3]` (optional `up` for a full
    frame). `push_forward` applies `point_map` to `origin` and `jac` (linear part) to
    `direction`/axes. **Renormalize `direction` after applying `jac`** — non-uniform
    scale produces a non-unit vector.
  - Helpers: `transform_datums(datums, point_map, jac)` and `merge_datums(shapes)`
    (namespaced by child shape name, e.g. `motor.power_out`).
- `torchcad/core.py:Shape.__init__`: add optional `datums: dict[str, Datum] | None =
  None` -> `self.datums = datums or {}` (~2 lines, backward compatible; attribute is
  never read by `sdf_fn`).
- Propagation hook at the `return Shape(...)` site in each transform op:
  - **Rigid/affine** (`translate`, `rotate`, `mirror`, `scale`): build the forward map +
    Jacobian (the inverse of what the op already computes for the SDF —
    translate `+offset`/`I`; rotate `R(+θ)`/`R(+θ)`; mirror reflection (involutory);
    scale `s·`/`diag(s)`) and call `transform_datums(...)`.
  - **CSG** (`union`, `intersection`, `difference`, `smooth_union`,
    `smooth_difference`, `smooth_intersection`): geometry isn't moved -> identity map;
    call `merge_datums(shapes)`.
  - **Identity-position ops** (`shell`, `inverse`): SDF changes but geometry doesn't
    move -> copy `shape.datums` unchanged onto result.
- **Enforced invariant**: every op that wraps shape(s) declares a module-level
  `DATUM_POLICY: Literal["propagate", "merge", "drop"]`. A registry test asserts every
  entry in `SHAPE_LOADERS` has one of these declared; missing = test failure. Constructors
  (`extrude`/`revolve`/`loft`/`ruled_loft`) declare `"drop"` and raise a clear error at
  runtime if a datum-carrying shape is passed ("declare ports on the result instead").
- `add_port` operation: wraps a shape, attaches one named `Port` (chain for multiple).
  YAML: `{type: add_port, shape: motor, name: power_out, origin: [...], direction: [...]}`.
- Tests: port world-coords correct through `translate`, `rotate`, `mirror`, `scale`,
  `union`, and the **nested `rotate(union(add_port(A), B))`** case (assert origin matches
  hand-computed world coords).

### Phase 3 — Cable routing (resolve ports -> Phase-1 geometry)
- `cable` operation (resolves refs like CSG via the `lookup_shape` callback in
  `program.py:_build_single_shape`):
  ```yaml
  cable_1:
    type: cable
    start: assembly.motor.power_out   # <node>.<namespaced datum> reference
    end:   assembly.esc.power_in
    via:   [[5,2,0],[5,5,3]]          # optional editable intermediate points
    radius: 1.5
  ```
  - Split `start`/`end` on the last `.` -> `lookup_shape(node)` then read
    `.datums[port]` (already world-placed by Phase-2 propagation).
  - Build a **cubic Hermite spline** through `[start.origin, *via, end.origin]` with
    end tangents = port `direction`s. Interior knot tangents auto from Catmull-Rom.
    Sample -> polyline -> reuse the Phase-1 capsule SDF.
  - Compute the spline's `min_bend_radius`; log a warning if below a user-configurable
    `min_bend_radius_warn` threshold.
  - Add `min_clearance(cable, obstacle)` measure: sample N points along the cable
    centerline, evaluate `obstacle.sdf_fn(pts)`, return the minimum. Exposed as a
    `torchcad measure` subcommand and via the Python API.
- **Port reference rule**: `<node>.<datum>` — split on the last `.`; the left part must
  be a named program node; anything deeper is a build-time error with a clear message
  ("use the assembled node where merge_datums has namespaced the port").
- **Usage note to document**: reference a port off the node where it is fully placed
  (typically the top assembly), using its namespaced path; `merge_datums` makes nested
  ports addressable as e.g. `motor.power_out`. Final `output` = `union(assembly, cables)`.
- End-to-end YAML: two ported components + a cable between them + a `min_clearance`
  assertion.

### Phase 4 — Deferred (not in this plan)
Min-energy drape solve (control points as params; minimize `∫κ² ds` + gravity; endpoints
+ clearance as constraints). Revisit after Phases 1–3 are in hand.

## Framing note — cables are normal solids

`cable_path` and `cable` both produce a `Shape` with an SDF. They render, mesh, and
union exactly like `sphere` or `box`. The spline + port references are just how their
geometry is parametrized. A typical final program looks like:

```yaml
output: scene
shapes:
  motor:   { type: add_port, shape: motor_body, name: power_out, origin: [...], direction: [...] }
  esc:     { type: add_port, shape: esc_body,   name: power_in,  origin: [...], direction: [...] }
  assembly: { type: union, shapes: [motor, esc] }
  wire_1:
    type: cable
    start: assembly.motor.power_out
    end:   assembly.esc.power_in
    radius: 1.5
  scene: { type: union, shapes: [assembly, wire_1] }
```

No special export path — `wire_1` is just another shape in the union.

## Critical files

New:
- `torchcad/datum.py` — `Datum`, `Port`, `transform_datums`, `merge_datums`.
- cable geometry in `torchcad/stdlib/primitives.py` (`cable_path`, capsule-chain).
- routing + `add_port` in `torchcad/stdlib/operations/` (new `cable.py`; `add_port`).
- curvature helper in `torchcad/measure/`.
- `examples/core/yaml/cable_path.yaml` — Phase 1: standalone cable_path between explicit points; comments show min_bend_radius.
- `examples/core/yaml/add_port.yaml` — Phase 2: component with two named ports; translate + rotate to show ports travel with shape.
- `examples/core/yaml/cable_routed.yaml` — Phase 3: two ported components + a cable between them, everything unioned into one output.

Modified (existing — small, additive):
- `torchcad/core.py` — optional `datums` param (~2 lines).
- `torchcad/stdlib/operations/{translate,rotate,mirror,scale}.py` — `DATUM_POLICY =
  "propagate"`, forward map + 1 propagation call at the return site.
- `torchcad/stdlib/operations/{union,intersection,difference,smooth_union,smooth_difference,smooth_intersection}.py`
  — `DATUM_POLICY = "merge"`, 1 `merge_datums` call at the return site.
- `torchcad/stdlib/operations/{shell,inverse}.py` — `DATUM_POLICY = "propagate"`,
  copy `shape.datums` onto result (no position change).
- `torchcad/stdlib/operations/{extrude,revolve,loft,ruled_loft}.py` — `DATUM_POLICY =
  "drop"`, raise at runtime if input carries datums.
- `torchcad/program.py:_build_single_shape` — dispatch for `cable_path`, `cable`,
  `add_port`.
- `torchcad/loader.py` — `NODE_SCHEMA` entries for the new node types.
- `torchcad/stdlib/__init__.py` — exports.
- `notes/plan.md` — record the datum/port design decision + the "not a B-rep" boundary
  (per CLAUDE.md "Document Decisions").
- `documentation/shapes_guide.md` — add "Cable Routing" section (ToC entry +
  `cable_path` / `add_port` / `cable` subsections, each with a minimal YAML snippet).

## Reuse (don't reinvent)

- Autograd gradient pattern: `torchcad/measure/isocontour.py:_compute_3d_normals`.
- Batched min-over-alternatives pattern: `sdf_intersection_min_along_sequence`.
- Name-based child resolution: `program.py:_build_single_shape` `lookup_shape` callback;
  metadata-by-name precedent `extralib/aero/assembly.py:collect_wing_shapes` and the
  `root`-frame attribute export in `extralib/aero/wing.py`.
- Spline reference: `transform/paths.py:CubicBezierPath` (Bernstein basis) — read for
  sampling / arc-length patterns, but we implement Hermite (different basis).

## Verification (end-to-end)

- Phase 1: `torchcad` render `cable_path.yaml`; unit-assert `min_bend_radius` against the
  analytic value for a circular-arc control set; assert SDF sign (inside < 0, far > 0).
- Phase 2: `pytest tests/core` (+ `tests/transform`) — port world-coords through each
  transform and the nested `rotate(union(...))` case match hand-computed coords;
  registry-invariant test passes.
- Phase 3: end-to-end YAML — assert cable endpoints coincide (within tol) with the two
  resolved port origins; assert `min_clearance > 0` for a non-colliding layout; render
  the two components + cable; eyeball the drape direction follows the port `direction`s.
- Full: `pytest tests/core tests/transform` green before committing each phase
  (Conventional Commits, no Co-Authored-By per CLAUDE.md).
