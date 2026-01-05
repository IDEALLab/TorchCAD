"""
TorchCAD utilities.

- utils: Tensor validation and batch handling
- graph_viz: Graph visualization with Graphviz
"""

from .graph_viz import (
    visualize_graph,
)
from .utils import (
    get_batch_size,
    tensorify_control_points,
    tensorify_shape_def,
    validate_batch_sizes,
    validate_tensor,
)

__all__ = [
    # Tensor utilities
    "validate_tensor",
    "get_batch_size",
    "tensorify_shape_def",
    "tensorify_control_points",
    "validate_batch_sizes",
    # Graph visualization
    "visualize_graph",
]
