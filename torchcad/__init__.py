"""
TorchCAD: a differentiable implicit geometry (F-rep) CAD kernel in PyTorch.

Shapes are defined in YAML or Python, evaluated as signed distance fields, and meshed.
All shape parameters are batched tensors.

Usage:
    from torchcad import CADProgram

    prog = CADProgram.load_from_yaml("sphere.yaml")
    mesh = prog.mesh()
    prog.visualize(mesh)
"""

# Enable MPS fallback to CPU for unsupported ops (must be set before importing torch)
import os

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

from .datum import Datum, Port, merge_datums, transform_datums
from .measure.isocontour import IsocontourResult
from .measure.overlap import OverlapIntegralResult
from .measure.rasterize import RasterResult
from .mesh import MeshResult, MeshTimer, PointCloudResult, VolumeMeshResult
from .program import CADProgram
from .render.field_slice import FieldSlice

__version__ = "0.1.0rc1"
__all__ = [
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
    "FieldSlice",
    "RasterResult",
]
