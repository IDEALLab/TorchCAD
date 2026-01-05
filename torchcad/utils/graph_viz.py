"""
Graph visualization utilities for TorchCAD.

Renders PyG graph data as DAG diagrams using Graphviz/pydot.
"""

from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    import pydot
    from torch_geometric.data import Data


def _prepare_graph(
    data: "Data",
    show_attrs: bool = True,
) -> "pydot.Dot":
    """
    Render graph as DAG using Graphviz.

    Args:
        data: PyG Data object
        output_path: Path to save image (without extension). If None, returns bytes.
        show_attrs: Show axis/plane attributes in node labels
        format: Output format ('png', 'svg', 'pdf')

    Returns:
        Image bytes if output_path is None, otherwise None

    Raises:
        ImportError: If pydot is not installed
        RuntimeError: If graphviz system package is not installed
    """
    try:
        import pydot
    except ImportError:
        raise ImportError(
            "pydot is required for graph visualization. Install with: pip install pydot"
        )

    # Import vocabularies here to avoid circular import
    from torchcad.graph import (
        AXIS,
        AXIS_INV,
        EDGE_TYPES,
        NODE_TYPES_INV,
        PARAM_NAMES,
        PARAM_NAMES_INV,
        PLANE,
        PLANE_INV,
    )

    # Color scheme by node category
    COLORS = {
        # Primitives - blue
        "sphere": "#6699CC",
        "box": "#6699CC",
        "box_sharp": "#6699CC",
        "circle": "#6699CC",
        "rectangle": "#6699CC",
        "rectangle_sharp": "#6699CC",
        # Booleans - green
        "union": "#77BB77",
        "intersection": "#77BB77",
        "difference": "#77BB77",
        "blend_union": "#77BB77",
        "smooth_intersection": "#77BB77",
        "smooth_difference": "#77BB77",
        "inverse": "#77BB77",
        # Transforms - orange
        "translate": "#DDAA55",
        "rotate": "#DDAA55",
        "mirror": "#DDAA55",
        "extrude": "#DDAA55",
        "revolve": "#DDAA55",
        # Variables - black (small circles)
        "variable": "#000000",
        # Assembly - purple
        "assembly": "#AA77BB",
    }

    graph = pydot.Dot(graph_type="digraph", rankdir="BT")  # Bottom to Top for DAG
    graph.set("splines", "ortho")  # Orthogonal edge routing
    if format not in ("svg", "ps", "eps"):
        graph.set("dpi", "600")
    graph.set("fontname", "Helvetica")  # Clean technical font
    graph.set("forcelabels", "true")  # Ensure xlabels are always shown
    graph.set_node_defaults(shape="box", style="", fontname="Helvetica")
    graph.set_edge_defaults(fontname="Helvetica")

    num_nodes = data.x.shape[0]

    # Check for output_mask
    has_output_mask = hasattr(data, "output_mask") and data.output_mask is not None

    for i in range(num_nodes):
        type_idx = data.x[i].item()
        type_name = NODE_TYPES_INV[type_idx]
        axis_idx = data.node_attr[i, 0].item()
        plane_idx = data.node_attr[i, 1].item()

        # Build label
        if type_name == "variable":
            # Variables: small circle, no label
            label = ""
        else:
            # Shape nodes: title + smaller attributes using HTML-like label
            attrs = []
            if show_attrs:
                if axis_idx != AXIS["none"]:
                    attrs.append(f"axis={AXIS_INV[axis_idx]}")
                if plane_idx != PLANE["none"]:
                    attrs.append(f"plane={PLANE_INV[plane_idx]}")
            if attrs:
                # HTML-like label: title normal, attrs smaller
                attr_str = ", ".join(attrs)
                label = f"<{type_name}<BR/><FONT POINT-SIZE='8'>{attr_str}</FONT>>"
            else:
                label = type_name

        color = COLORS.get(type_name, "#CCCCCC")

        # Determine penwidth based on node role
        penwidth = "1"
        if has_output_mask and data.output_mask[i].item():
            penwidth = "3"  # Output nodes have thick border
        elif i == num_nodes - 1:
            penwidth = "3"  # Fallback: last node is output

        # Variable nodes use small black circle, others use box
        if type_name == "variable":
            node = pydot.Node(
                str(i),
                label="",
                color="black",
                penwidth="1",
                shape="circle",
                width="0.15",
                height="0.15",
                fixedsize="true",
            )
        else:
            node = pydot.Node(
                str(i),
                label=label,
                color=color,
                penwidth=penwidth,
                shape="box",
            )
        graph.add_node(node)

    # Collect and aggregate edges
    edge_index = data.edge_index
    edge_attr = data.edge_attr

    # Check if edge_attr is 2D (new format) or 1D (old format)
    has_param_names = len(edge_attr.shape) == 2 and edge_attr.shape[1] == 2

    # Group edges by (src, dst, etype) to aggregate param labels
    edge_groups: dict[tuple[int, int, int], list[int]] = {}

    for i in range(edge_index.shape[1]):
        src = edge_index[0, i].item()
        dst = edge_index[1, i].item()

        if has_param_names:
            etype = edge_attr[i, 0].item()
            param_name_idx = edge_attr[i, 1].item()
        else:
            etype = edge_attr[i].item()
            param_name_idx = 0

        key = (src, dst, etype)
        if key not in edge_groups:
            edge_groups[key] = []
        edge_groups[key].append(param_name_idx)

    # Render aggregated edges
    for (src, dst, etype), param_indices in edge_groups.items():
        # Edge color by type (solid lines for all)
        edge_color = "black"
        edge_label = ""

        if etype == EDGE_TYPES["base"]:
            edge_color = "#228B22"  # forest green
        elif etype == EDGE_TYPES["subtract"]:
            edge_color = "#DC143C"  # crimson
        elif etype == EDGE_TYPES["param"]:
            edge_color = "#555555"  # dark grey - subtle
            # Aggregate param names for combined label
            param_names = []
            for idx in param_indices:
                if idx != PARAM_NAMES["none"]:
                    name = PARAM_NAMES_INV.get(idx, "")
                    if name:
                        param_names.append(name)
            if param_names:
                edge_label = _combine_param_labels(param_names)

        # Build edge with appropriate styling
        edge_kwargs: dict[str, Any] = {
            "color": edge_color,
            "style": "solid",
            "penwidth": "0.7" if etype == EDGE_TYPES["param"] else "1",
        }
        if edge_label:
            edge_kwargs["label"] = edge_label
            edge_kwargs["fontsize"] = "7"
            edge_kwargs["fontcolor"] = "#666666"

        edge = pydot.Edge(str(src), str(dst), **edge_kwargs)
        graph.add_edge(edge)

    return graph


def save_visualized_graph(
    data: "Data",
    output_path: str,
    show_attrs: bool = True,
    format: str = "png",
) -> None:
    graph = _prepare_graph(data, show_attrs)
    path = Path(output_path).expanduser()
    output_file = str(path.with_suffix(f".{format}"))
    graph.write(output_file, format=format)


def visualize_graph(
    data: "Data",
    show_attrs: bool = True,
    format: str = "png",
) -> bytes:
    return cast(bytes, _prepare_graph(data, show_attrs).create(format=format))


def _combine_param_labels(param_names: list[str]) -> str:
    """
    Combine param names into a compact label.

    For vector components like ['size_x', 'size_y', 'size_z'], produces 'size_x,y,z'.
    For mixed params like ['radius', 'k'], produces 'radius, k'.
    """
    if len(param_names) == 1:
        return param_names[0]

    # Try to find common prefix for vector components
    # e.g., size_x, size_y, size_z -> size_x,y,z
    prefixes: dict[str, list[str]] = {}
    standalone = []

    for name in param_names:
        if "_" in name:
            prefix, suffix = name.rsplit("_", 1)
            if suffix in ("x", "y", "z"):
                if prefix not in prefixes:
                    prefixes[prefix] = []
                prefixes[prefix].append(suffix)
            else:
                standalone.append(name)
        else:
            standalone.append(name)

    # Build combined labels
    combined = []
    for prefix, suffixes in sorted(prefixes.items()):
        # Sort suffixes in x, y, z order
        order = {"x": 0, "y": 1, "z": 2}
        suffixes_sorted = sorted(suffixes, key=lambda s: order.get(s, 99))
        combined.append(f"{prefix}_{','.join(suffixes_sorted)}")

    combined.extend(sorted(standalone))
    return ", ".join(combined)
