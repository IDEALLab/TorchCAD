"""
TorchCAD - PyTorch-based Signed Distance Function (SDF) library

A minimal reimplementation of libfive's SDF primitives using PyTorch,
designed for differentiable CAD and batched parameter evaluation.

Usage:
    from torchcad import CADProgram

    prog = CADProgram.load_from_yaml("sphere.yaml")
    mesh = prog.mesh(mesher='sparse-dmc')
    prog.visualize(mesh)
"""

# Enable MPS fallback to CPU for unsupported ops (must be set before importing torch)
import os

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

from .datum import Datum, Port, merge_datums, transform_datums
from .graph import (
    AXIS,
    EDGE_TYPES,
    NODE_TYPES,
    PARAM_NAMES,
    PLANE,
    VAR_DIM,
    graph_to_yaml,
    load_graphs,
    save_graphs,
    visualize_graph,
    yaml_to_graph,
)
from .measure.isocontour import IsocontourResult
from .measure.overlap import OverlapIntegralResult, sdf_overlap_integral_swept
from .measure.rasterize import RasterResult
from .mesh import MeshResult, MeshTimer, PointCloudResult, VolumeMeshResult
from .program import CADProgram
from .render.field_slice import FieldSlice

__version__ = "0.1.0"
__all__ = [
    "AXIS",
    "EDGE_TYPES",
    "NODE_TYPES",
    "PARAM_NAMES",
    "PLANE",
    "VAR_DIM",
    "CADProgram",
    "Datum",
    "Port",
    "merge_datums",
    "transform_datums",
    "IsocontourResult",
    "MeshResult",
    "PointCloudResult",
    "VolumeMeshResult",
    "MeshTimer",
    "OverlapIntegralResult",
    "sdf_overlap_integral_swept",
    "FieldSlice",
    "RasterResult",
    "graph_to_yaml",
    "load_graphs",
    "save_graphs",
    "visualize_graph",
    "yaml_to_graph",
]
