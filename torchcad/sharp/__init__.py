"""Sharp-edge mesher: a conforming triangle mesh whose curves follow the sharp edges of a CAD body.

Modules: config (knobs), faces (the face table of a body), extract (sharp edges and corners from a DMC mesh),
build (the conforming mesh, thin-wedge strips zipped closed), mesh (the mesh record and its checks), ops (shared
geometry helpers), field (the face and curve solves the improve stages call), improve (split, relax, collapse,
untangle), labels (compaction, faces and ordered curves as CSR), feature (prog.feature_mesh per body). The stages run
on a program with detached params, and not under torch.inference_mode (the projections use autograd inside).
feature_mesh then gives the final nodes their shape velocity (shape_velocity.attach_shape_velocity).
"""

from torchcad.sharp.config import Config
from torchcad.sharp.feature import FeatureMeshResult
from torchcad.sharp.improve import collapse, improve, refine, relax, untangle
from torchcad.sharp.labels import Labels, build_labels, compact
from torchcad.sharp.mesh import Mesh, check

__all__ = [
    "Config",
    "FeatureMeshResult",
    "Labels",
    "build_labels",
    "compact",
    "Mesh",
    "check",
    "collapse",
    "improve",
    "refine",
    "relax",
    "untangle",
]
