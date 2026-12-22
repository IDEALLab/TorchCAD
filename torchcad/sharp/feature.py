"""The feature meshes of bodies and designs: extract -> build -> improve -> compact -> labels, as MeshResults with
labels.

Every slot (body x design) runs through one pipeline as one disjoint mesh (see faces.Slots), split per slot at the
end. `CADProgram.feature_mesh` calls `feature_meshes` once for all its bodies and designs.
"""

from dataclasses import dataclass, fields

import torch
from torch import Tensor

from torchcad.mesh import MeshResult, grid_resolution_and_spacing
from torchcad.program import CADProgram
from torchcad.shape_velocity import attach_shape_velocity, inward_normals
from torchcad.sharp.build import build
from torchcad.sharp.config import Config
from torchcad.sharp.extract import Extraction, Solved, extract
from torchcad.sharp.faces import SAME_NORMAL, Slots, face_rows, with_float_params
from torchcad.sharp.field import SharpField
from torchcad.sharp.improve import improve
from torchcad.sharp.labels import Labels, build_labels, compact
from torchcad.sharp.mesh import Mesh
from torchcad.sharp.ops import pair_key, unit

MAJORITY = 0.5  # a curve is a tangent seam where more than this share of its nodes (or edge points) are smooth


@dataclass(repr=False)
class FeatureMeshResult(MeshResult):
    """A MeshResult whose triangles carry face labels, with the sharp edges as ordered curves.

    faces[i] is labels[i].tri: the triangles sorted by face, so labels[i].tri_face is their face.

    Attributes:
        labels: Per design its labels (see torchcad.sharp.labels.Labels).
    """

    labels: list[Labels]

    def __getitem__(self, idx: int) -> "FeatureMeshResult":
        one = super().__getitem__(idx)
        kept = {f.name: getattr(one, f.name) for f in fields(MeshResult)}
        return FeatureMeshResult(**kept, labels=[self.labels[idx]])


def curve_smooth(
    prog: CADProgram,
    slots: Slots,
    points: Tensor,
    labels: Labels,
    edge_points: Solved,
) -> Tensor:
    """Per curve whether it is a tangent seam: its two faces have the same normal (1 - |n_a . n_b| below
    SAME_NORMAL) at most of its segments' first nodes. One face pair can meet in a seam and in a crease (two
    rounded pockets: coplanar floors, crossing walls), so this is judged per curve. A crease between two
    sub-faces of one blend reads the blend's field on both sides: there, `pair_smooth`.

    Args:
        prog: The program.
        slots: The slots.
        points: Mesh nodes (V, 3).
        labels: The labels (global faces).
        edge_points: The edge points of the extraction.

    Returns:
        (K,) bool.
    """
    n_curves, curve_faces = len(labels.curve_faces), labels.curve_faces
    by_pair = pair_smooth(labels, edge_points, slots.count)
    seg_faces = curve_faces[labels.seg_curve]
    known = (seg_faces >= 0).all(dim=1)
    if n_curves == 0 or not bool(known.any()):
        return by_pair
    node, face, curve = labels.seg[known, 0], seg_faces[known], labels.seg_curve[known]
    _, grad = face_rows(
        prog, slots, torch.cat([points[node], points[node]]), face.T.reshape(-1)
    )
    normal_a, normal_b = unit(grad).chunk(2)
    same = 1 - (normal_a * normal_b).sum(dim=1).abs() < SAME_NORMAL
    share = torch.zeros(n_curves, dtype=torch.float64, device=same.device)
    share = share.index_add_(0, curve, same.double())
    count = torch.bincount(curve, minlength=n_curves).clamp(min=1)
    by_normal = share / count > MAJORITY
    blend = slots.sub[curve_faces.clamp(min=0), 0]
    one_blend = (curve_faces >= 0).all(dim=1) & (blend[:, 0] >= 0)
    return torch.where(one_blend & (blend[:, 0] == blend[:, 1]), by_pair, by_normal)


def pair_smooth(labels: Labels, edge_points: Solved, count: int) -> Tensor:
    """Per curve whether most edge points of its face pair are smooth.

    Args:
        labels: The labels (global faces).
        edge_points: The edge points of the extraction (their global faces and smooth flags).
        count: Number of global faces.

    Returns:
        (K,) bool. False for a curve whose face pair has no edge point.
    """
    if len(labels.curve_faces) == 0 or len(edge_points.which) == 0:
        return torch.zeros(
            len(labels.curve_faces), dtype=torch.bool, device=labels.curve_faces.device
        )
    point_key = pair_key(edge_points.which, count)
    keys, inverse = torch.unique(point_key, return_inverse=True)
    share = torch.zeros(len(keys), dtype=torch.float64, device=keys.device)
    share = share.index_add_(0, inverse, edge_points.smooth.double())
    smooth = share / torch.bincount(inverse, minlength=len(keys)) > MAJORITY
    no_third = torch.full_like(labels.curve_faces[:, :1], -1)
    curve_key = pair_key(torch.cat([labels.curve_faces, no_third], 1), count)
    at = torch.searchsorted(keys, curve_key).clamp(max=len(keys) - 1)
    return (keys[at] == curve_key) & smooth[at]


def slot_major(mesh: Mesh) -> Mesh:
    """Nodes, triangles and segments grouped by slot (stable: each slot keeps its own order).

    Args:
        mesh: The mesh of every slot.

    Returns:
        The same mesh, renumbered.
    """
    order = torch.sort(mesh.node_slot, stable=True).indices
    new_id = torch.empty_like(order)
    new_id[order] = torch.arange(len(order), device=order.device)
    tri = torch.sort(mesh.node_slot[mesh.tri[:, 0]], stable=True).indices
    seg = torch.sort(mesh.node_slot[mesh.seg[:, 0]], stable=True).indices
    return Mesh(
        mesh.points[order],
        new_id[mesh.tri[tri]],
        mesh.tri_face[tri],
        new_id[mesh.seg[seg]],
        mesh.node_kind[order],
        mesh.node_which[order],
        mesh.node_slot[order],
        None if mesh.ref is None else mesh.ref.take(tri),
    )


def split_labels(
    mesh: Mesh, labels: Labels, slots: Slots
) -> list[tuple[Tensor, Labels]]:
    """Per slot its nodes and labels, numbered as the slot alone (local nodes, faces, curves).

    Args:
        mesh: The compacted slot-major mesh of every slot.
        labels: Its labels (global faces).
        slots: The slots.

    Returns:
        Per slot its points and labels.
    """
    n_slots, device = len(slots.pairs), mesh.points.device
    node_count = torch.bincount(mesh.node_slot, minlength=n_slots)
    tri_slot = mesh.node_slot[labels.tri[:, 0]]
    n_free = int(labels.face_offsets[0])  # the unlabeled triangles come first
    free_count = torch.bincount(tri_slot[:n_free], minlength=n_slots)
    n_curves = len(labels.curve_closed)
    curve_slot = mesh.node_slot[labels.seg[labels.curve_offsets[:-1], 0]]
    curve_count = torch.bincount(curve_slot, minlength=n_slots)
    host = torch.stack([node_count, free_count, curve_count]).tolist()
    face_at, curve_at = labels.face_offsets.tolist(), labels.curve_offsets.tolist()
    corner_slot = mesh.node_slot[labels.corners]
    out, node_start, curve_start = [], 0, 0
    for slot, (body, _) in enumerate(slots.pairs):
        node_end, curve_end = node_start + host[0][slot], curve_start + host[2][slot]
        face_start, face_end = slots.first[slot], slots.first[slot + 1]
        free = labels.tri[:n_free][tri_slot[:n_free] == slot]
        tri_start, tri_end, seg_start, seg_end = (
            face_at[face_start],
            face_at[face_end],
            curve_at[curve_start],
            curve_at[curve_end],
        )
        offsets = (
            labels.face_offsets[face_start : face_end + 1]
            - labels.face_offsets[face_start]
        )
        faces = slots.faces[body]
        curve_faces = labels.curve_faces[curve_start:curve_end]
        one = Labels(
            tri=torch.cat([free, labels.tri[tri_start:tri_end]]) - node_start,
            tri_face=torch.cat(
                [
                    torch.full((len(free),), -1, dtype=torch.long, device=device),
                    labels.tri_face[tri_start:tri_end] - face_start,
                ]
            ),
            face_offsets=offsets + len(free),
            face_names=list(faces.display),
            face_parent=faces.sub[:, 0].to(device),
            seg=labels.seg[seg_start:seg_end] - node_start,
            seg_curve=labels.seg_curve[seg_start:seg_end] - curve_start,
            curve_offsets=labels.curve_offsets[curve_start : curve_end + 1] - seg_start,
            curve_faces=torch.where(curve_faces >= 0, curve_faces - face_start, -1),
            curve_closed=labels.curve_closed[curve_start:curve_end],
            corners=labels.corners[corner_slot == slot] - node_start,
            node_kind=labels.node_kind[node_start:node_end],
            curve_smooth=labels.curve_smooth[curve_start:curve_end],
        )
        out.append((mesh.points[node_start:node_end], one))
        node_start, curve_start = node_end, curve_end
    assert curve_start == n_curves
    return out


def attach_velocity(
    prog: CADProgram,
    body: str | None,
    vertices: list[Tensor],
    triangles: list[Tensor],
    cell: float,
) -> list[Tensor]:
    """The vertices of one body's designs with grad = shape velocity (shape_velocity.attach_shape_velocity).

    Each triangle lies on one face (the mesh is split at the sharp edges), so its facet condition reads that face:
    a face node moves with its face, an edge node with both faces, a corner node with all three.

    Args:
        prog: The program as the caller gave it (params may carry grad).
        body: The body (None for a single-body program).
        vertices: Per design its nodes (V, 3) without grad.
        triangles: Per design its triangles (T, 3).
        cell: DMC cell size, sets the inside offset of the facet queries.

    Returns:
        Per design its nodes: values unchanged, with grad when grad is enabled and a param carries grad.
    """
    params = [v for v in prog.params.values() if isinstance(v, Tensor)]
    if not torch.is_grad_enabled() or not any(p.requires_grad for p in params):
        return vertices
    cast = {
        name: value.to(torch.float64)
        for name, value in prog.params.items()
        if isinstance(value, Tensor) and value.is_floating_point()
    }
    shape = prog.with_params(**cast).get_shape(body)
    inward = [inward_normals(v, t) for v, t in zip(vertices, triangles)]
    return attach_shape_velocity(shape, vertices, triangles, inward, cell)


def feature_meshes(
    prog: CADProgram,
    bodies: list[str | None],
    resolution: int | None,
    spacing: float | None,
    config: Config,
    ext: Extraction | None = None,
) -> dict[str | None, FeatureMeshResult]:
    """The sharp meshes of every design of these bodies with their labels, in one pipeline run (all slots as one
    mesh, split at the end). No unused nodes.

    Args:
        prog: The program. Its params are detached and cast to float64 here.
        bodies: The bodies (None for a single-body program).
        resolution: DMC cells per axis (rounded up to a power of 2), or None with spacing.
        spacing: DMC cell size instead of resolution.
        config: Mesher settings.
        ext: The extraction of these bodies on the float64 program at this grid, when the caller already made it
            (the GUI shows its DMC mesh as a preview); None extracts here.

    Returns:
        Body -> its result: one mesh and labels per design, float64 vertices. With grad enabled and params that
        carry grad, the vertices carry the shape velocity (see `attach_velocity`).
    """
    source = prog
    prog = with_float_params(prog, torch.float64)
    with torch.inference_mode(False):  # the solves use autograd
        if ext is None:
            ext = extract(prog, bodies, resolution, spacing)
        mesh = improve(build(prog, ext), SharpField(prog, ext), config)
    mesh, _ = compact(slot_major(mesh))
    slots = ext.slots
    display = [n for k, _ in slots.pairs for n in slots.faces[k].display]
    labels = build_labels(mesh, display, slots.sub[:, 0])
    labels.curve_smooth = curve_smooth(
        prog, slots, mesh.points, labels, ext.edge_points
    )
    parts = split_labels(mesh, labels, slots)
    grid_res, cell = grid_resolution_and_spacing(
        prog.xyz_min, prog.xyz_max, resolution, spacing
    )
    out = {}
    for k, body in enumerate(slots.bodies):
        mine = [parts[s] for s, (b, _) in enumerate(slots.pairs) if b == k]
        vertices = [points for points, _ in mine]
        triangles = [one.tri for _, one in mine]
        vertices = attach_velocity(source, body, vertices, triangles, cell)
        out[body] = FeatureMeshResult(
            vertices=vertices,
            faces=triangles,
            batch_size=len(mine),
            backend="sharp",
            xyz_min=prog.xyz_min,
            xyz_max=prog.xyz_max,
            resolution=grid_res,
            labels=[one for _, one in mine],
        )
    return out


def feature_mesh(
    prog: CADProgram,
    body: str | None,
    resolution: int | None,
    spacing: float | None,
    config: Config,
    ext: Extraction | None = None,
) -> FeatureMeshResult:
    """The sharp meshes of every design of one body with their labels (see `feature_meshes`).

    Args:
        prog: The program. Its params are detached and cast to float64 here.
        body: The body (None for a single-body program).
        resolution: DMC cells per axis (rounded up to a power of 2), or None with spacing.
        spacing: DMC cell size instead of resolution.
        config: Mesher settings.
        ext: This body's extraction, when the caller already made it (see `feature_meshes`).

    Returns:
        The result, one mesh per design, float64 vertices.
    """
    return feature_meshes(prog, [body], resolution, spacing, config, ext)[body]
