"""TorchCAD asset I/O — sparse-brick SDF assets baked from imported geometry.

This package holds the read/write layer for `.safetensors` SDF assets and the
baker that produces them from meshes / B-rep (STEP, STL, OBJ, ...).

Split by dependency weight:
- ``asset``      — blob read/write (torch + safetensors only; always importable).
- ``sdf_import`` — the baker (heavy ``[import]`` extra: gmsh, pcu, trimesh).

The runtime reader primitive (``imported_sdf``) lives in
``torchcad.stdlib.imported`` and depends on ``asset`` only.
"""

from .asset import AssetHeader, MeshImportError, read_asset, write_asset

__all__ = ["AssetHeader", "MeshImportError", "read_asset", "write_asset"]
