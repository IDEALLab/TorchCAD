---
title: Graph Format
description: Convert CAD programs to PyTorch Geometric graphs for GNN training
---

TorchCAD converts CAD programs to PyTorch Geometric (PyG) graphs. A graph holds the structure of a program (which
operation takes which shapes) and its dataflow (which parameters feed which shapes). It is made for training graph neural
networks, for example to predict parameters or to embed shapes for retrieval.

```bash
pip install "torchcad[graph]"
brew install graphviz   # macOS, for drawing graphs. Ubuntu and Debian: apt install graphviz
```

## Quick Start

```python
from torchcad import CADProgram
from torchcad.graph import load_graphs, save_graphs, yaml_to_graph

prog = CADProgram.load_from_yaml("my_part.yaml")
graph = yaml_to_graph(prog.config)

save_graphs([graph], "my_graphs.pt")
graphs = load_graphs("my_graphs.pt")

prog.save_graph("my_graph", format="png")  # writes my_graph.png
prog.show_graph()  # opens a window
```

## Graph Structure

A graph is a `torch_geometric.data.Data` object with these fields:

| Field | Shape | Content |
|---|---|---|
| `x` | `[N]` | node type, an index into `NODE_TYPES` |
| `node_attr` | `[N, 2]` | axis and plane |
| `edge_index` | `[2, E]` | edges from child to parent |
| `edge_attr` | `[E, 2]` | edge type and parameter name |
| `input_mask` | `[N]` | True for the nodes of `params` |
| `output_mask` | `[N]` | True for the output shape |

The nodes are ordered depth-first: variables first, the output node last.

## Vocabularies

### Node Types

```python
from torchcad.graph import NODE_TYPES
# sphere:0, box:1, box_sharp:2, circle:3, rectangle:4, rectangle_sharp:5
# union:6, intersection:7, difference:8
# blend_union:9, smooth_intersection:10, smooth_difference:11, inverse:12
# translate:13, rotate:14, mirror:15, extrude:16, revolve:17
# variable:18, assembly:19
```

### Edge Types

| Type | Code | Meaning |
|------|------|---------|
| `child` | 0 | operand of a union, an intersection or a smooth union or intersection |
| `base` | 1 | first shape of a `difference` or `smooth_difference` |
| `subtract` | 2 | every other shape of a `difference` or `smooth_difference` |
| `input` | 3 | the shape of a `translate`, `rotate`, `mirror`, `extrude` or `revolve` |
| `param` | 4 | a variable feeds a parameter of a shape |

### Node Attributes

```python
from torchcad.graph import AXIS, PLANE, VAR_DIM
# AXIS = {"x": 0, "y": 1, "z": 2, "none": 3}
# PLANE = {"xy": 0, "xz": 1, "yz": 2, "none": 3}
# VAR_DIM = {"scalar": 0, "vec2": 1, "vec3": 2, "vec4": 3}
```

For **shape nodes**, `node_attr[i] = [axis, plane]`: a `rotate` with `axis: z` has `[2, 3]`, a `circle` with `plane: xy`
has `[3, 0]`, a `sphere` has `[3, 3]`.

For **variable nodes**, `node_attr[i] = [0, 0]`, because all variables are scalar.

### Parameter Names

The second entry of `edge_attr` on a `param` edge indexes `PARAM_NAMES`:

```python
from torchcad.graph import PARAM_NAMES
# none:0, radius:1, size_x:2, size_y:3, size_z:4,
# center_x:5, center_y:6, center_z:7, offset_x:8, offset_y:9, offset_z:10,
# angle:11, k:12, min:13, max:14, start_angle:15, end_angle:16, offset:17
```

## YAML with Variables

```yaml
bounds: { x: [-2, 2], y: [-2, 2], z: [-2, 2], resolution: 32, batch_size: 1 }

params:           # inputs
  width: 2.0
  depth: 1.5

constants:        # fixed values
  radius: 0.6

shapes:
  box: {type: box, size: [$width, 1.0, $depth], center: [0, 0, 0]}
  hole: {type: sphere, radius: $radius, center: [0, 0, 0]}
  result: {type: difference, shapes: [box, hole]}

output: result
```

`$width` and `$depth` become variable nodes with `input_mask=True`. `$radius` becomes a variable node with
`input_mask=False`.

## Functions

| Function in `torchcad.graph` | Result |
|---|---|
| `yaml_to_graph(config)` | the graph of a program config (a dict) |
| `graph_to_yaml(graph)` | a program config with placeholder numbers |
| `save_graphs(graphs, path)`, `load_graphs(path)` | write and read a list of graphs |
| `visualize_graph(graph, format="png")` | the drawing as bytes |
| `save_graph(graph, path, format="pdf")` | the drawing as a file |

## Limitations

- A graph holds the topology, not the numbers. Use the original YAML for meshing.
- Only the types in `NODE_TYPES` are supported. `neural3d`, `neural2d`, `blend_union` with `kind: cubic` and all other
  types raise a `ValueError`.
- Variables are scalar. Write `center: [$x, $y, $z]` with three parameters.

## Validation on Load

`CADProgram.load_from_graph()` checks the reconstructed program and raises a `ValueError` if

1. a shape has a key that its type does not accept,
2. a shape refers to a shape that does not exist, or a list of shapes has fewer than two entries,
3. a shape is not reachable from `output`,
4. a variable is used both as a scalar and as a component of a vector.

## Troubleshooting

- **`WeightsUnpickler error` when loading a `.pt` file:** use `load_graphs()`, or `torch.load(path, weights_only=False)`
  for files that you trust.
- **`"dot" not found in path`:** install the graphviz system package.
