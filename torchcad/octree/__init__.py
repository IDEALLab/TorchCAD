"""Batched sparse-octree mesher with two surface modes, "dmc" and "dc", and Hermite-plane gradients.

Entry points: api.mesh_program (bodies of a program), api.mesh_function (an SDF callable), api.mesh_slots
(a slot field). Stages: reference (pure torch, any device; the oracle for the CUDA pipeline) and
cuda.pipeline (CUDA kernels with the compiled field inlined, no host syncs until the end; an eager field is
evaluated by torch between the kernels).
The stages, the pruning and the gradients are described in the module docstrings of api, reference and gradient.
"""

from torch import Tensor

from torchcad.octree.fields import EagerSlotField, SlotField
from torchcad.octree.layout import Grid
from torchcad.octree.reference import Extraction, extract


def split(
    ex: Extraction, vertices: Tensor | None = None
) -> tuple[list[Tensor], list[Tensor]]:
    """Per-slot vertex and face lists (faces local to their slot). One host sync.

    Args:
        ex: Packed extraction.
        vertices: Vertices to split instead of ex.vertices (e.g. with grad attached).

    Returns:
        (vertices per slot, faces per slot).
    """
    vertices = ex.vertices if vertices is None else vertices
    v_off = ex.vertex_offsets.tolist()
    f_off = ex.face_offsets.tolist()
    verts = [vertices[v_off[s] : v_off[s + 1]] for s in range(len(v_off) - 1)]
    faces = [
        ex.faces[f_off[s] : f_off[s + 1]] - v_off[s] for s in range(len(f_off) - 1)
    ]
    return verts, faces


__all__ = ["EagerSlotField", "Extraction", "Grid", "SlotField", "extract", "split"]
