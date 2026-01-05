"""Device parity of the octree DC mesher: the torch reference on the CPU (eager field) vs the CUDA pipeline (eager
field between the kernels, and the compiled field) on the six example fixtures.

The field values differ between devices and between the eager and the compiled field by a few ulps, so the meshes
are not bit equal. Same tolerance class as the CUDA-vs-reference tests: the same cells, edges and quads (topology);
crossings equal up to rounding; a quad may take the other diagonal where its two cuts bend equally up to rounding,
and a DC vertex may differ where a rounding-level change flips a QEF rank or a fold-guard decision.
"""

from pathlib import Path

import pytest
import torch

from torchcad.compiler import dispatch
from torchcad.octree import Grid, reference
from torchcad.octree.cuda import pipeline
from torchcad.octree.fields import EagerSlotField
from torchcad.octree.reference import Extraction
from torchcad.program import CADProgram

pytestmark = pytest.mark.cuda
EXAMPLES = Path(__file__).parents[2] / "examples"
FIXTURES = {
    "lidar_module": "core/yaml/lidar_module.yaml",
    "stingray_uav": "aero/yaml/stingray_uav.yaml",
    "bwb_analytical": "aero/yaml/bwb_analytical.yaml",
    "bwb_cst": "aero/yaml/bwb_cst.yaml",
    "bezier_pods": "core/yaml/bezier_pods.yaml",
    "revolve_complex": "core/yaml/revolve_complex.yaml",
}
RES = 64
L = 2.0  # one fixed Lipschitz constant: the same pruning rule on every path
MAX_FLIPS = (
    0.05  # quads cut along the other diagonal (seen: up to 2.3 %, bwb_analytical)
)
MAX_MOVED = 0.01  # vertices more than 1e-3 cells apart
MAX_SHIFT = 2.0  # cells: the largest move of one vertex (seen: 1.2, bwb_analytical)


def eager_field(prog: CADProgram) -> tuple[EagerSlotField, list]:
    names = prog.body_names if prog.is_multi_body else [None]
    designs = [prog.get_shape(n).batch_size or 1 for n in names]
    assert prog._device is not None
    return EagerSlotField(
        [prog.get_shape(n) for n in names], designs, prog._device
    ), names


def quad_corners(quads: torch.Tensor) -> torch.Tensor:
    """[Q, 4] sorted distinct vertices of quads given as their two triangles [Q, 6] (either cut)."""
    v = torch.sort(quads, 1).values
    first = torch.ones_like(v, dtype=torch.bool)
    first[:, 1:] = v[:, 1:] != v[:, :-1]
    assert bool((first.sum(1) == 4).all())
    return v[first].reshape(-1, 4)


def same_mesh(a: Extraction, b: Extraction, h: float) -> None:
    """Same topology and slots; positions and cuts equal up to the rounding effects named in the module doc."""
    assert torch.equal(a.hermite.slot.cpu(), b.hermite.slot.cpu())
    assert torch.allclose(
        a.hermite.crossing.cpu(), b.hermite.crossing.cpu(), atol=1e-3 * h, rtol=0
    )
    assert torch.equal(a.vertex_offsets.cpu(), b.vertex_offsets.cpu())
    assert torch.equal(a.face_offsets.cpu(), b.face_offsets.cpu())
    assert torch.equal(a.vertex_edges.cpu(), b.vertex_edges.cpu())
    assert torch.equal(a.missing.cpu(), b.missing.cpu())
    assert torch.equal(a.clipped.cpu(), b.clipped.cpu())
    qa, qb = a.faces.cpu().reshape(-1, 6), b.faces.cpu().reshape(-1, 6)
    flipped = (qa != qb).any(1)
    corners_a, corners_b = quad_corners(qa[flipped]), quad_corners(qb[flipped])
    assert torch.equal(corners_a, corners_b), (
        "a face differs by more than the diagonal of its quad"
    )
    assert flipped.float().mean() <= MAX_FLIPS
    shift = (a.vertices.cpu() - b.vertices.cpu()).abs().max(1).values
    assert (shift > 1e-3 * h).float().mean() <= MAX_MOVED
    assert shift.max() <= MAX_SHIFT * h, f"a vertex moved {shift.max() / h:.2f} cells"


@pytest.mark.parametrize("name", list(FIXTURES))
def test_cpu_reference_matches_cuda(name: str) -> None:
    path = EXAMPLES / FIXTURES[name]
    cpu_prog = CADProgram.load_from_yaml(path, device="cpu")
    cuda_prog = CADProgram.load_from_yaml(path, device="cuda")
    cpu_field, names = eager_field(cpu_prog)
    cuda_field, _ = eager_field(cuda_prog)
    grid = Grid(cpu_prog.xyz_min, cpu_prog.xyz_max, RES, cpu_field.slot_body.shape[0])
    h = max(hi - lo for lo, hi in zip(cpu_prog.xyz_min, cpu_prog.xyz_max)) / RES
    ref = reference.extract(cpu_field, grid, "dc", L, device=torch.device("cpu"))
    same_mesh(ref, pipeline.extract(cuda_field, grid, "dc", L), h)  # eager hybrid
    compiled = dispatch.indexed_field(cuda_prog, names)
    assert compiled is not None
    same_mesh(
        ref, pipeline.extract(compiled, grid, "dc", L), h
    )  # compiled field in the kernels
