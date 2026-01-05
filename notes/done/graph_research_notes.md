# Graph Format Design Decisions

This document captures the design rationale for TorchCAD's graph format, intended for GNN training on CAD program structures.

## Key Decisions

| Decision | Choice | Rationale |
|----------|--------|-----------|
| **Format** | PyG `Data` objects in `.pt` files | Native for GAT encoder (GATConv takes x, edge_index, edge_attr directly). Binary format efficient for large datasets. |
| **Node features** | Type index + discrete choices (axis, plane) | Type alone is too minimal. Discrete choices like axis/plane are structural (rotate around Z vs X produces different geometry). |
| **Variable nodes** | Explicit variable node type | GNN sees which inputs affect which shapes. Latent z encodes input signature. |
| **Edge types** | Explicit roles (child, base, subtract, input, param) | Needed for edge_attr in GNN. Clearer semantics than relying on edge ordering. |
| **Param edges** | Single `param` type + param_name attribute | Semantic sharing (radius=radius everywhere), balanced decoder classes. |
| **I/O flagging** | Mask tensors (input_mask, output_mask) | Clean for loss functions, O(1) lookup, PyG batching handles automatically. |
| **Edge direction** | Children → Parent | Matches SDF evaluation flow: primitives feed into operations. Natural for message passing (aggregate children to compute parent). |
| **Multi-body** | Assembly node unifies outputs | Keeps 1:1 mapping between YAML files and graphs. Single root node simplifies graph-level tasks. |
| **Variable dim** | Scalars only | Simplicity; more flexible (can parameterize x but fix y,z). |
| **Unsupported** | formula3d/2d, neural3d/2d | Formula encoding requires variable-length expression trees. Neural primitives require embedding learned models. Both deferred to v2. |
| **Code location** | In TorchCAD (not GLUE2) | TorchCAD becomes dual-format native. Keeps conversion close to YAML parsing. GLUE2 just consumes graphs. |

## Variable Node Design

### Why Add Variable Nodes?

Goals (all three achieved):
1. **Explicit dataflow**: GNN sees which inputs affect which shapes
2. **Complete representation**: Graph represents full parametric program
3. **Optimization interface**: GLUE2 knows "these are the tunable knobs"

Key insight: **Latent code z encodes input signature**
```
z ~ N(0,1) → Decode → Graph with variable nodes
                           ↓
                      "This program needs 3 scalar inputs"
```

### Why Topology Only (Values Stored Separately)?

The graph captures **what** operations exist and **how** they connect. Numeric values are **how much** — a separate concern.

Advantages:
1. **GNN Input**: Standard GNN architectures expect discrete/categorical node features
2. **Dataset Normalization**: Graphs with identical structure map to the same structural embedding
3. **Separation of Concerns**: Structure is conditioning input; params are optimization targets

### Why Scalar Variables Only?

Decision: All variables are **scalar**. To parameterize `center: [x, y, z]`, use three scalar variables.

Rationale:
- Simpler implementation
- More flexible (can parameterize x but fix y,z)
- Can add vec2/vec3 support later if needed

```yaml
params:
  center_x: 0.0
  center_y: 0.0
  center_z: 0.0

shapes:
  sphere: {center: [$center_x, $center_y, $center_z]}
```

## I/O Flagging Decision

### Why Mask Tensors Over Node Attributes?

Options considered:

| Approach | Pros | Cons |
|----------|------|------|
| node_attr column | Single tensor | Clutters node_attr; awkward for loss functions |
| **Mask tensors** | Clean loss masking `loss = criterion(pred[output_mask], target)` | Two extra tensors |
| Separate node lists | Explicit | Doesn't play well with PyG batching |

Chose mask tensors because:
- O(1) lookup for any node
- PyG batching handles automatically via `Batch.from_data_list()`
- Clean integration with loss functions

### Training Considerations

```python
# Loss only on output nodes
output_pred = pred[data.output_mask]
output_loss = criterion(output_pred, target)

# Identify input variables for GLUE2 optimization
input_var_indices = data.input_mask.nonzero()
```

## Param Edge Design

### Options Considered

| Criterion | Option A (type per param) | Option B (slot) | **Option C (name)** |
|-----------|---------------------------|-----------------|---------------------|
| Edge embedding quality | Sparse (30+ types) | Dense | Dense |
| Semantic sharing | Limited (radius_edge vs radius_edge) | Slot varies by shape | radius=radius everywhere |
| Decoder output space | 30+ classes | 5+6 | 5+15 |
| Class balance | Imbalanced | Balanced | Balanced |

### Why Option C (param + name attribute)?

Chose single `param` edge type with `param_name` attribute because:

1. **Semantic sharing**: `radius` means the same thing on sphere, circle, torus
2. **Balanced decoder**: Predict edge_type (5 classes) then param_name (15 classes)
3. **Dense embeddings**: Both vocabularies are small enough for quality embeddings
4. **Extensibility**: Add new param names without changing edge type vocabulary

### Implementation

```python
EDGE_TYPES = {
    'child': 0, 'base': 1, 'subtract': 2, 'input': 3,
    'param': 4,  # single type for all param edges
}

PARAM_NAMES = {
    'radius': 1, 'size_x': 2, 'size_y': 3, 'size_z': 4,
    'center_x': 5, 'center_y': 6, 'center_z': 7,
    ...
}

# edge_attr = [edge_type_idx, param_name_idx]
# param_name_idx = 0 for non-param edges
```

## YAML Format Extension

### Why params + constants Sections?

```yaml
params:       # → Input variables (user can tune)
  width: 2.0

constants:    # → Constant variables (fixed, but in graph for dataflow)
  radius: 0.5

shapes:
  box: {size: [$width, 1.0, $depth]}  # width = input var; 1.0 = literal
  sphere: {radius: $radius}           # radius = constant var
```

**What becomes a variable node:**
- `$width` (from params) → variable node, `input_mask=True`
- `$radius` (from constants) → variable node, `input_mask=False`
- `1.0` (literal in shape) → NOT a variable node

**Why constants as nodes?**
- Explicit dataflow: GNN sees all parameter dependencies
- Decoder learns: "some values are fixed vs tunable"
- Consistent graph structure regardless of what's tunable

### Backward Compatibility

YAML files without params/constants sections still work:
- No variable nodes created
- All parameters use literal values
- input_mask is all-False, output_mask marks output node

## Why Children → Parent Edge Direction?

Two options considered:

| Direction | Pros | Cons |
|-----------|------|------|
| Parent → Children | Matches "construction order" (build base, then modify) | Against data flow; awkward for message passing |
| **Children → Parent** | Matches SDF evaluation (primitives compute first, combine upward) | — |

Chose children→parent because:
- GNN message passing naturally aggregates child features to compute parent
- Matches how SDFs actually evaluate (bottom-up)
- Root/output node receives all information

## Why Explicit Edge Types?

Alternative: infer edge role from position (first child = base, rest = subtract).

Problems with positional inference:
- Requires consistent ordering in edge_index
- Easy to corrupt during batching/shuffling
- Less explicit for debugging

Explicit `edge_attr` is robust and self-documenting.

## Multi-Body Handling

Options considered:

| Approach | Pros | Cons |
|----------|------|------|
| Multiple disconnected graphs | Clean separation | Breaks 1:1 YAML↔graph mapping; complicates batching |
| **Assembly node** | Single root; unified graph | Adds synthetic node |
| List of root indices | No extra node | Requires special handling |

Chose assembly node:
- Single root simplifies graph-level pooling
- Assembly node type (19) is distinguishable
- Children of assembly = the output bodies

## Node Ordering

Nodes are built depth-first with variables first:

```
var_0 (idx 0) - width
var_1 (idx 1) - depth
sphere_0 (idx 2)
box_0 (idx 3)
difference_0 (idx 4)  ← output
```

This ensures:
- Variable nodes have lowest indices
- Leaf primitives come before operations
- Output node is always `num_nodes - 1`
- Consistent ordering for reproducibility

Implementation detail: Variables are created first, then `build_node()` processes shape children before adding the parent node.

## Edge Cases

### Shared Nodes

If YAML references the same shape twice (e.g., `union(a, a)`), we create **duplicate nodes** in the graph.

Rationale: DAG deduplication adds complexity. For GNN training, duplicate nodes are fine — the network learns the pattern.

### Variable Feeds Multiple Shapes

One variable can connect to multiple shapes:
```yaml
params:
  r: 1.0
shapes:
  s1: {type: sphere, radius: $r, center: [0,0,0]}
  s2: {type: sphere, radius: $r, center: [2,0,0]}
```

Creates one variable node with two outgoing param edges.

### Empty Graph

Rejected with `ValueError`. A valid CAD program must have at least one shape.

### Self-Loops

Shouldn't occur with valid CAD (no shape references itself). Validated during conversion.

### Invalid Variable References

`$unknown` (referencing undefined variable) raises clear error:
```
ValueError: Variable '$unknown' referenced in shape but not defined in 'params' or 'constants' section
```

### Orphan Parameters

Params/constants defined but never referenced raise `ValueError`.

### Inverse Mappings

For decoding graphs back to readable format, we export inverse vocabularies:

```python
from torchcad.graph import (
    NODE_TYPES_INV,
    AXIS_INV,
    PLANE_INV,
    EDGE_TYPES_INV,
    PARAM_NAMES_INV,
)

NODE_TYPES_INV[6]  # → 'union'
AXIS_INV[2]  # → 'z'
PARAM_NAMES_INV[1]  # → 'radius'
```

## Implications for GLUE2 VAE

### Encoder
- Learns embeddings for variable nodes like any other node
- param edges with param_name attr allow semantic sharing
- Latent z captures: structure + input topology

### Decoder
- Must generate variable nodes (new node type to predict)
- Must generate param edges (predict edge_type=param, then param_name)
- Two-stage param edge generation is balanced and maskable

### What z encodes
- Graph structure (which shapes, how connected)
- Input signature (how many inputs, what dimensions)
- Parameter flow (which inputs feed which shape params)

## Future Work (v2)

### Bounds for Variables

How to represent valid ranges for variables:
- Separate metadata tensor?
- Additional node attributes?
- Deferred to later — focus on topology first.

### Numeric Parameter Encoding

Options to explore:
- Separate `node_params` tensor with continuous values
- Discretize into bins
- Learnable parameter embeddings

### Formula Primitive Support

Challenges:
- Variable-length expressions
- Need expression tree → graph conversion
- AST nodes as graph nodes?

### Sharding for Large Datasets

For 1M+ graphs:
- Shard into multiple .pt files
- Lazy loading with PyG's Dataset API
- Memory-mapped storage
