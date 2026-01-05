# Plan: Manifold Dual Marching Cubes

## Context

Our sparse DMC places exactly 1 dual vertex per active cell. At sharp concave edges (e.g., circle subtracted from rectangle in revolve_complex), two surface sheets pass through one cell. The single vertex lands between the sheets, producing:
- 2,002 zero-area faces
- 672 non-manifold edges (valence 4)
- Visual "marble line" artifacts

Manifold DMC (Nielson 2004) fixes this by placing **multiple vertices per cell** — one per connected surface component. Reference: `dualmc` by Wodniok (C++, ~1000 lines).

## Files to Modify

- `torchcad/sparsedmc/tables.py` — new lookup tables
- `torchcad/sparsedmc/core.py` — refactor `sparse_dual_marching_cubes()`
- `tests/core/test_sparse_dmc.py` — new manifold tests

## Step 1: Convention Translation Script

Create `scripts/gen_manifold_tables.py` that converts dualmc's tables from Morton corner convention to our Bourke convention.

**Corner remapping**: diso uses Morton xzy order (bit0=x, bit1=z, bit2=y).
diso→Bourke corner mapping: `[0, 1, 4, 5, 3, 2, 7, 6]`.
**Edge numbering**: IDENTICAL in both conventions (same 12 physical edges, same indices 0-11). No edge remapping needed.
**Case index remapping**: for each bit d in diso case, set bit `mapping[d]` in Bourke case.

The script converts two dualmc tables:
- `dualPointsList[256][4]` — edge masks per dual point slot
- `problematicConfigs[256]` — ambiguous face direction encoding

**Validation** (two checks):
1. **Union**: for every case, union of all slot masks must equal our existing `_EDGE_TABLE[case]`.
2. **Pairwise disjointness**: for every case, pairwise intersection of slot masks == 0 (each edge belongs to exactly one slot). Necessary but not sufficient otherwise.

## Step 2: New Tables in `tables.py`

Add three tables (all `torch.int32`, device-cached via `get_tables()`):

| Table | Shape | Content |
|-------|-------|---------|
| `_DUAL_POINTS_LIST` | `[256, 4]` | 12-bit edge masks per dual point slot. Zero = empty slot. |
| `_PROBLEMATIC_CONFIGS` | `[256]` | 255 = non-problematic, else 3-bit direction (bit0=pos/neg, bits1-2=axis) |
| `_NUM_DUAL_POINTS` | `[256]` | Count of non-zero slots (0-4) |

Also add a small table for quad emission:

| Table | Shape | Content |
|-------|-------|---------|
| `_QUAD_LOCAL_EDGES` | `[3, 4]` | Which Bourke edge each cell sees in the quad |

The `_QUAD_LOCAL_EDGES` values (derived from `_QUAD_CELL_OFFSETS` + corner geometry):
- axis=0: `[0, 2, 6, 4]`
- axis=1: `[3, 7, 5, 1]`
- axis=2: `[8, 9, 10, 11]`

Update `get_tables()` to return 9 tensors (was 5).

## Step 3: Ambiguity Resolution (`core.py`)

New function `_resolve_ambiguous_cases()`:

`problematicConfigs` encodes a **direction** per C16/C19 case: 3-bit value where bit0=sign (+1 or -1), bits1-2=axis (0=X, 1=Y, 2=Z). This direction points to the **specific neighbor that shares the ambiguous face**. Values 0-5 map to -X, +X, -Y, +Y, -Z, +Z. Value 255 = non-problematic.

Algorithm (matches dualmc `getDualPointCode()` exactly):

1. Look up `_PROBLEMATIC_CONFIGS[case_idx]` for all K cells
2. For problematic cells (result != 255):
   a. Decode direction → axis component and sign delta
   b. Compute neighbor coords: `neighbor[axis] += delta`
   c. Bounds check the neighbor (skip if out of grid)
   d. Look up neighbor's case index via the existing cell hash map
   e. **If that specific neighbor is ALSO problematic** (its `problematicConfigs != 255`), XOR the cell's case index with `0xFF`
3. Return resolved case indices

The key subtlety: the direction doesn't just say "check any neighbor" — it identifies the **one** neighbor sharing the ambiguous face. Two cells can both be C16/C19 on different faces without requiring XOR. Only when cell A's ambiguous face points at cell B AND cell B is also problematic do we invert.

`case_idx ^ 0xFF` flips all 8 corner bits, effectively swapping C16↔C19, which resolves the shared ambiguous face to maintain manifold topology.

**Fast path**: if no cells are problematic, return immediately (common for convex shapes).

## Step 4: Multiple Dual Vertices Per Cell (`core.py`)

Replace the current single-vertex-per-cell logic:

**Current**: `dual_verts [K_active, 3]`, `active_cell_to_vert[cell] = vertex_idx`

**New**:
1. Look up `_DUAL_POINTS_LIST[resolved_case]` → `dp_list [K_active, 4]` (edge masks per slot)
2. Look up `_NUM_DUAL_POINTS[resolved_case]` → `n_dp [K_active]` (1-4)
3. Compute `vertex_offset = cumsum(n_dp)` → starting vertex index per cell
4. For each slot `s` in 0..3 (most cells only use slot 0):
   - Find cells where `s < n_dp` (very few for s >= 1)
   - Average crossing points on edges in `dp_list[:, s]` mask
   - Store at `dual_verts[vertex_offset + s]`

**Memory**: `V_total ≈ K_active * 1.05` (most cells still have 1 vertex).

## Step 5: Updated Quad Emission (`core.py`)

Currently: `quad_vert_idx = active_cell_to_vert[cell_idx]` (1 vertex per cell)

**New**: each cell in a quad contributes the vertex whose dual point slot contains the shared edge.

1. Build `edge_to_slot [K_active, 12]` — maps (active cell, Bourke edge) → slot index (0-3). Allocated over active cells only, not the full grid.
2. For each quad, use `_QUAD_LOCAL_EDGES[axis]` to find which edge each of the 4 cells sees
3. Vertex index = `vertex_offset[cell] + edge_to_slot[cell, local_edge]`
4. Winding flip logic unchanged

## Overhead Estimates

| | Memory | Compute |
|--|--------|---------|
| Tables | +6 KB | 0 |
| `edge_to_slot` runtime | +K_active*96 bytes (~10 MB at K_active=100k). Active cells only — bounded regardless of octree inactive fraction. | 48 tensor ops |
| `vertex_offset` runtime | +K_active*8 bytes | 1 cumsum |
| Ambiguity resolution | negligible | 1 neighbor lookup per problematic cell (<1%) |
| Multi-vertex placement | +5% vertices for complex shapes | `for s in range(4)` loop, s>=1 very sparse |

## Testing

1. **Table tests**: union of slots == edge_table, pairwise slot intersection == 0 (disjointness), problematic count matches expected, NUM matches slots
2. **Regression**: all 34 existing tests must pass (sphere/box have no ambiguous cases → identical output)
3. **Manifold tests**:
   - `test_revolve_270_no_nonmanifold`: revolve_complex should have 0 non-manifold edges
   - `test_concave_edge_manifold`: intersecting boxes with concave edge
   - `test_sphere_single_vertex_per_cell`: verify no extra vertices on convex shapes
4. **Differentiability**: existing gradient tests pass (same interpolation formula, just partitioned)

## Implementation Order

1. Step 1 (convention script) — standalone
2. Step 2 (tables) — add tables, write table tests
3. Steps 3+4+5 (core refactor) — tightly coupled, implement together
4. Run full test suite + revolve_complex diagnostic
