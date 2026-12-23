"""
Isosurface stuffing (Labelle and Shewchuk 2007): tet mesh of {f < 0} from field queries only.

Uniform BCC lattice (cube corners + cube centers), sampled in the narrow band found by the
sparse-dmc octree. Cells that are fully inside get tets without field queries.

Steps:
    1. Lattice tets: for each cube face, 4 tets made of the 2 cube centers and 1 face edge.
    2. Cut points: zero of f on each lattice edge where the sign changes (Illinois regula falsi).
    3. Warp: a vertex closer than alpha * edge to a cut point on one of its edges moves onto it.
    4. Cut: each tet keeps its inside part, split into tets. Quads are split along the diagonal
       from their smallest global node index, so neighbor tets agree (Dompierre et al. 1999).

Public API:
    stuff()            — tet meshes of {f < 0}, one per batch element
    dihedral_angles()  — [M, 6] dihedral angles in degrees
"""

import warnings
from collections.abc import Callable

import torch
from torch import Tensor

from ..shape_velocity import attach_shape_velocity, polygon_normals
from ..sparsedmc.core import _chunked_sdf_eval, octree_refine
from ..utils.memory import items_that_fit

# Warp thresholds of Labelle and Shewchuk for the BCC lattice, as a fraction of the edge length.
ALPHA_LONG = 0.24999  # axis-aligned edges (length h)
ALPHA_SHORT = 0.41189  # center-to-corner edges (length h * sqrt(3) / 2)
# Tets with all 4 vertices on the surface and a smaller dihedral angle (degrees) are dropped.
MIN_ALL_ZERO_ANGLE = 10.0

# Prism vertex orders that move vertex k to position 0. Bottom is (0, 1, 2), top is (3, 4, 5), i + 3 above i.
_PRISM_PERM = [
    [0, 1, 2, 3, 4, 5],
    [1, 2, 0, 4, 5, 3],
    [2, 0, 1, 5, 3, 4],
    [3, 4, 5, 0, 1, 2],
    [4, 5, 3, 1, 2, 0],
    [5, 3, 4, 2, 0, 1],
]


def _keys(coords: Tensor, size: int) -> Tensor:
    """Scalar keys for [N, 3] integer coords in [0, size)."""
    coords = coords.long()
    return (coords[:, 0] * size + coords[:, 1]) * size + coords[:, 2]


def _lattice(
    cubes: Tensor, cube_far: Tensor, resolution: int, bb_min: Tensor, h: float
) -> tuple[Tensor, Tensor, Tensor, Tensor, int]:
    """
    BCC lattice tets around the given cubes, as vertex indices.

    Vertices are the cube corners (numbered by one unique over 8 keys per cube), then one center
    per cube, then the centers of missing face neighbors ("ghost" cubes) that close the outer faces.

    Args:
        cubes: [K, 3] cube coords at the target resolution.
        cube_far: [K] bool, True if the cube is away from every surface (one sign per row).
        resolution: Target resolution.
        bb_min: [3] bounding box min corner.
        h: Lattice spacing.

    Returns:
        tets: [M, 4] vertex indices (center, neighbor center, corner, corner).
        known: [M] bool, True if both cubes of the tet are far (sign known, no field query).
        tet_cube: [M] index of the cube that owns the tet.
        positions: [V, 3] vertex positions.
        n_corners: Vertices below this index are cube corners, the rest are cube centers.
    """
    device = cubes.device
    n_cubes = cubes.shape[0]
    cubes = cubes.long()
    eye = torch.eye(3, dtype=torch.long, device=device)

    # Corners: index = 4 ox + 2 oy + oz for offsets (ox, oy, oz) in {0, 1}.
    offsets = torch.tensor(
        [[i // 4, (i // 2) % 2, i % 2] for i in range(8)], device=device
    )
    corner_size = resolution + 1
    corner_keys = _keys((cubes[:, None, :] + offsets).reshape(-1, 3), corner_size)
    unique_corners, corner_id = torch.unique(corner_keys, return_inverse=True)
    corner_id = corner_id.reshape(n_cubes, 8)
    n_corners = unique_corners.numel()
    corner_coords = torch.stack(
        [
            unique_corners // corner_size**2,
            (unique_corners // corner_size) % corner_size,
            unique_corners % corner_size,
        ],
        1,
    )

    # Face neighbors: real cubes by a sorted-key lookup, missing ones become ghost centers.
    size = resolution + 2
    cube_keys, order = _keys(cubes + 1, size).sort()
    neighbors = []
    for axis in range(3):
        for direction in (1, -1):
            keys = _keys(cubes + direction * eye[axis] + 1, size)
            pos = torch.searchsorted(cube_keys, keys).clamp_max(n_cubes - 1)
            found = cube_keys[pos] == keys
            neighbors.append((axis, direction, keys, found, order[pos]))
    ghost_keys = torch.unique(
        torch.cat([keys[~found] for _, _, keys, found, _ in neighbors])
    )
    ghost_coords = (
        torch.stack(
            [ghost_keys // size**2, (ghost_keys // size) % size, ghost_keys % size], 1
        )
        - 1
    )

    positions = torch.cat(
        [
            bb_min + corner_coords.float() * h,
            bb_min + (cubes.float() + 0.5) * h,
            bb_min + (ghost_coords.float() + 0.5) * h,
        ]
    )

    # Each face once: the positive side owns it, the negative side only where no cube is.
    # A face has 4 edges, as (s, t) offsets in {-1, 1} along the two other axes.
    face_edges = [
        ((1, 1), (1, -1)),
        ((1, -1), (-1, -1)),
        ((-1, -1), (-1, 1)),
        ((-1, 1), (1, 1)),
    ]
    weights = torch.tensor([4, 2, 1], device=device)
    tets, known, tet_cube = [], [], []
    for axis, direction, keys, found, index in neighbors:
        keep = torch.ones_like(found) if direction == 1 else ~found
        ghost_index = torch.searchsorted(ghost_keys, keys[keep]).clamp_max(
            max(ghost_keys.numel() - 1, 0)
        )
        here = n_corners + torch.arange(n_cubes, device=device)[keep]
        there = torch.where(
            found[keep], n_corners + index[keep], n_corners + n_cubes + ghost_index
        )
        known_here = (cube_far & found & cube_far[index])[keep]
        cube_here = torch.arange(n_cubes, device=device)[keep]
        corners_here = corner_id[keep]
        e1, e2 = (axis + 1) % 3, (axis + 2) % 3
        for edge in face_edges:
            ends = []
            for s, t in edge:
                offset = torch.zeros(3, dtype=torch.long, device=device)
                offset[axis], offset[e1], offset[e2] = (
                    (1 + direction) // 2,
                    (1 + s) // 2,
                    (1 + t) // 2,
                )
                ends.append(corners_here[:, int((offset * weights).sum())])
            tets.append(torch.stack([here, there, *ends], dim=1))
            known.append(known_here)
            tet_cube.append(cube_here)
    return torch.cat(tets), torch.cat(known), torch.cat(tet_cube), positions, n_corners


def _find_root(
    sdf: Callable[[Tensor, Tensor], Tensor],
    a: Tensor,
    b: Tensor,
    f_a: Tensor,
    f_b: Tensor,
    n_steps: int,
    tolerance: float,
) -> Tensor:
    """
    Parameter t in [0, 1] of the zero of sdf on segments a -> b, where f_a and f_b differ in sign.

    sdf(points, segments) gets the points on the given segment indices.

    Illinois variant of regula falsi: each step stays inside the bracket, and halving the
    value at a stuck end keeps convergence superlinear. Segments with |f| < tolerance stop early.
    """
    t_lo, t_hi = torch.zeros_like(f_a), torch.ones_like(f_a)
    f_lo, f_hi = f_a.clone(), f_b.clone()
    last_side = torch.zeros_like(f_a)
    t = (t_lo * f_hi - t_hi * f_lo) / (f_hi - f_lo)
    active = torch.arange(f_a.numel(), device=f_a.device)
    for _ in range(n_steps):
        if active.numel() == 0:
            break
        tl, th, fl, fh, side = (
            t_lo[active],
            t_hi[active],
            f_lo[active],
            f_hi[active],
            last_side[active],
        )
        ta = (tl * fh - th * fl) / (fh - fl)
        f_t = sdf(a[active] + ta[:, None] * (b[active] - a[active]), active)
        low = (f_t < 0) == (fl < 0)
        tl, fl = torch.where(low, ta, tl), torch.where(low, f_t, fl)
        th, fh = torch.where(low, th, ta), torch.where(low, fh, f_t)
        fh = torch.where(low & (side < 0), fh / 2, fh)
        fl = torch.where(~low & (side > 0), fl / 2, fl)
        t[active], t_lo[active], t_hi[active], f_lo[active], f_hi[active] = (
            ta,
            tl,
            th,
            fl,
            fh,
        )
        last_side[active] = torch.where(low, -1.0, 1.0)
        active = active[f_t.abs() >= tolerance]
    return t


def _split_prisms(prisms: Tensor) -> Tensor:
    """[K, 6] prisms (bottom 0-2, top 3-5) -> [3K, 4] tets, quads split from the smallest index."""
    perm = torch.tensor(_PRISM_PERM, device=prisms.device)
    q = torch.gather(prisms, 1, perm[prisms.argmin(dim=1)])
    v0, v1, v2, v3, v4, v5 = q.unbind(dim=1)
    first = torch.stack([v0, v4, v5, v3], dim=1)
    diag_15 = (torch.minimum(v1, v5) < torch.minimum(v2, v4))[:, None]
    second = torch.where(
        diag_15, torch.stack([v0, v1, v2, v5], 1), torch.stack([v0, v1, v2, v4], 1)
    )
    third = torch.where(
        diag_15, torch.stack([v0, v1, v5, v4], 1), torch.stack([v0, v4, v2, v5], 1)
    )
    return torch.cat([first, second, third])


def _split_pyramids(apex: Tensor, quad: Tensor) -> Tensor:
    """Apex [K] + cyclic quad [K, 4] -> [2K, 4] tets, quad split from the smallest index."""
    q0, q1, q2, q3 = quad.unbind(dim=1)
    diag_02 = (torch.minimum(q0, q2) < torch.minimum(q1, q3))[:, None]
    first = torch.where(
        diag_02, torch.stack([apex, q0, q1, q2], 1), torch.stack([apex, q0, q1, q3], 1)
    )
    second = torch.where(
        diag_02, torch.stack([apex, q0, q2, q3], 1), torch.stack([apex, q1, q2, q3], 1)
    )
    return torch.cat([first, second])


def stuff(
    sdf_fn: Callable[[Tensor], Tensor],
    xyz_min: tuple[float, float, float],
    xyz_max: tuple[float, float, float],
    spacing: float,
    *,
    lipschitz: float = 1.1,
    device: torch.device | None = None,
    n_root_steps: int = 8,
) -> tuple[list[Tensor], list[Tensor]]:
    """
    Tet meshes of {sdf < 0} by isosurface stuffing, one per batch element.

    All batch elements share one lattice: the union of their narrow bands. Each field query
    returns all B rows, and every row is used.

    If the field depends on tensors that require grad, the surface nodes carry grad to them
    (see shape_velocity.attach_shape_velocity). All other nodes are lattice points without grad.
    The field then must also take [B, N, 3] -> [B, N], row b at its own points, as Shapes do.

    The lattice is anchored at xyz_min: its planes lie at xyz_min + k * spacing. To get a flat
    face exactly, choose xyz_min and spacing so that the face lies on such a plane. Inside,
    the box is padded to a cube with a power-of-2 number of cells.

    On MPS the field is evaluated on MPS and the integer steps run on the CPU, because MPS
    sorts int64 keys above 2^24 wrongly.

    Args:
        sdf_fn: SDF function. [N, 3] -> [B, N], and [B, N, 3] -> [B, N] if it carries grad.
        xyz_min: Bounding box min corner.
        xyz_max: Bounding box max corner.
        spacing: Lattice spacing h (cube edge length).
        lipschitz: Lipschitz constant of the SDF.
        device: Torch device.
        n_root_steps: Regula falsi steps for the cut points.

    Returns:
        nodes: B tensors [N_b, 3] float positions.
        tets: B tensors [M_b, 4] long, positive orientation.
    """
    if spacing <= 0:
        raise ValueError(f"spacing must be positive, got {spacing}.")
    if device is None:
        device = torch.device("cpu")
    extent = max(hi - lo for lo, hi in zip(xyz_min, xyz_max))
    resolution = 8  # the octree starts at resolution / 8
    while resolution * spacing < extent:
        resolution *= 2
    cube_max = (
        xyz_min[0] + resolution * spacing,
        xyz_min[1] + resolution * spacing,
        xyz_min[2] + resolution * spacing,
    )

    field, topology_device = sdf_fn, device
    if device.type == "mps":
        topology_device = torch.device("cpu")

        def field(points: Tensor) -> Tensor:
            return sdf_fn(points.to(device)).to(topology_device)

    nodes, tets, surface = _stuff_cube(
        field,
        xyz_min,
        cube_max,
        resolution,
        lipschitz,
        topology_device,
        n_root_steps,
    )
    if torch.is_grad_enabled():
        with torch.no_grad():
            boundary = [
                _boundary_facets(n, t, s) for n, t, s in zip(nodes, tets, surface)
            ]
        nodes = attach_shape_velocity(
            field,
            nodes,
            [facets for facets, _ in boundary],
            [inward for _, inward in boundary],
            spacing,
        )
    return [n.to(device) for n in nodes], [t.to(device) for t in tets]


def _rows(values: Tensor, rows: Tensor) -> Tensor:
    """values [B, K] -> [K], the value of row rows[k] in column k."""
    return values.gather(0, rows[None]).squeeze(0)


def _boundary_facets(
    nodes: Tensor, tets: Tensor, surface: Tensor
) -> tuple[Tensor, Tensor]:
    """
    Boundary triangles of a tet mesh and their unit normals into the solid.

    A boundary triangle has 3 surface nodes, so only tets with at least 3 surface nodes are
    searched. A triangle that 2 of these tets share is inside the mesh.

    Returns:
        facets: [F, 3] node indices.
        inward: [F, 3] unit normals towards the tet of each facet.
    """
    on_surface = surface[tets]
    touching = tets[on_surface.sum(dim=1) >= 3]
    corners = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]
    faces = torch.cat([touching[:, c] for c in corners])
    opposite = torch.cat([touching[:, 3 - i] for i in range(4)])
    keep = surface[faces].all(dim=1)
    faces, opposite = faces[keep], opposite[keep]
    _, inverse, counts = faces.sort(dim=1).values.unique(
        dim=0, return_inverse=True, return_counts=True
    )
    single = counts[inverse] == 1
    faces, opposite = faces[single], opposite[single]
    normal = polygon_normals(nodes, faces)
    towards = ((nodes[opposite] - nodes[faces[:, 0]]) * normal).sum(dim=1) < 0
    return faces, torch.where(towards[:, None], -normal, normal)


def _stuff_cube(
    sdf_fn: Callable[[Tensor], Tensor],
    xyz_min: tuple[float, float, float],
    xyz_max: tuple[float, float, float],
    resolution: int,
    lipschitz: float,
    device: torch.device,
    n_root_steps: int,
) -> tuple[list[Tensor], list[Tensor], list[Tensor]]:
    """
    Stuffing in a cube of resolution^3 cells for a field [N, 3] -> [B, N], without grad.

    One lattice serves all B rows. A vertex of row b has the global id b * V + v, so all steps
    after the field values run once over all rows.

    Returns per row: nodes, tets and a mask of the surface nodes (cut points, warped and zero vertices).
    """
    coarse_factor = 8
    bb_min = torch.tensor(xyz_min, dtype=torch.float32, device=device)
    bb_max = torch.tensor(xyz_max, dtype=torch.float32, device=device)
    h = (xyz_max[0] - xyz_min[0]) / resolution

    def sdf(points: Tensor) -> Tensor:
        # The lattice is float32. A field with float64 params returns float64.
        return _chunked_sdf_eval(sdf_fn, points).to(bb_min.dtype)

    with torch.no_grad():
        # 1. Cubes: candidates near any row's surface + far cells inside for some row, at the
        #    target resolution. A far cell has one sign per row.
        inside_levels: list[tuple[Tensor, int, Tensor]] = []
        near = octree_refine(
            sdf_fn,
            xyz_min,
            xyz_max,
            resolution,
            lipschitz,
            coarse_factor,
            device,
            inside_cells=inside_levels,
        )
        cube_parts, row_parts = [near], []
        for cells, level_res, rows in inside_levels:
            factor = resolution // level_res
            offsets = torch.stack(
                torch.meshgrid(
                    *[torch.arange(factor, device=device)] * 3, indexing="ij"
                ),
                -1,
            )
            fine = (
                cells[:, None, :].long() * factor + offsets.reshape(1, -1, 3)
            ).reshape(-1, 3)
            cube_parts.append(fine.int())
            row_parts.append(rows.repeat_interleave(factor**3, dim=1))
        cubes = torch.cat(cube_parts)
        far = torch.arange(cubes.shape[0], device=device) >= near.shape[0]
        batch_size = sdf(bb_min[None]).shape[0]
        row_inside = torch.cat(
            [torch.zeros(batch_size, near.shape[0], dtype=torch.bool, device=device)]
            + row_parts,
            dim=1,
        )  # [B, K], only meaningful for far cubes

        tets, known, tet_cube, positions, n_corners = _lattice(
            cubes, far, resolution, bb_min, h
        )
        n_vertices = positions.shape[0]
        known_inside = row_inside[:, tet_cube[known]]  # [B, M_known]

        # 2. Values [B, V]. Vertices of known tets take the sign of their cube, the rest are queried.
        value = torch.ones(batch_size, n_vertices, device=device)
        value[:, tets[known].reshape(-1)] = torch.where(
            known_inside, -1.0, 1.0
        ).repeat_interleave(4, dim=1)
        queried = torch.zeros(n_vertices, dtype=torch.bool, device=device)
        queried[tets[~known].reshape(-1)] = True
        value[:, queried] = sdf(positions[queried])
        on_box = (
            ((positions - bb_min).abs() < 1e-4 * h)
            | ((positions - bb_max).abs() < 1e-4 * h)
        ).any(dim=1)
        if (on_box & (value < 0).any(dim=0)).any():
            warnings.warn(
                "Shape reaches the stuffing lattice box, so the mesh is cut open there. "
                f"Lattice box: {list(xyz_min)} to {list(xyz_max)}. Lower xyz_min or raise xyz_max.",
                stacklevel=3,
            )
        n_global = batch_size * n_vertices
        value = value.reshape(-1)  # global id g = b * V + v

        # 3. Cut points on edges of the other tets that change sign, per row.
        shallow = tets[~known]
        pairs = torch.tensor(
            [[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]], device=device
        )
        ends = shallow[:, pairs].reshape(-1, 2)
        first, second = (
            torch.minimum(ends[:, 0], ends[:, 1]),
            torch.maximum(ends[:, 0], ends[:, 1]),
        )
        # [B, E] crossing mask first, global ids only for crossing edges (keeps memory near B = 1).
        row_offset = torch.arange(batch_size, device=device)[:, None] * n_vertices
        value_rows = value.view(batch_size, n_vertices)
        row, edge = ((value_rows[:, first] < 0) != (value_rows[:, second] < 0)).nonzero(
            as_tuple=True
        )
        first, second = first[edge] + row * n_vertices, second[edge] + row * n_vertices
        edge_keys = torch.unique(first * n_global + second)
        cut_edges = torch.stack([edge_keys // n_global, edge_keys % n_global], dim=1)
        cut_row = cut_edges[:, 0] // n_vertices
        a, b = (
            positions[cut_edges[:, 0] % n_vertices],
            positions[cut_edges[:, 1] % n_vertices],
        )
        t = _find_root(
            lambda points, active: _rows(sdf(points), cut_row[active]),
            a,
            b,
            value[cut_edges[:, 0]],
            value[cut_edges[:, 1]],
            n_root_steps,
            1e-6 * h,
        )
        cut_points = a + t[:, None] * (b - a)

        # 4. Warp. Axis-aligned (long) edges differ in one doubled coord, short edges in all three.
        # Long edges join two corners or two centers. Short edges join a center and a corner.
        lattice_a, lattice_b = (
            cut_edges[:, 0] % n_vertices,
            cut_edges[:, 1] % n_vertices,
        )
        long_edge = (lattice_a >= n_corners) == (lattice_b >= n_corners)
        alpha = torch.where(long_edge, ALPHA_LONG, ALPHA_SHORT)
        near_a, near_b = t < alpha, 1 - t < alpha
        candidate_vertex = torch.cat([cut_edges[near_a, 0], cut_edges[near_b, 1]])
        candidate_distance = torch.cat(
            [
                t[near_a] * torch.where(long_edge, 1.0, 0.866)[near_a],
                (1 - t[near_b]) * torch.where(long_edge, 1.0, 0.866)[near_b],
            ]
        )
        candidate_point = torch.cat([cut_points[near_a], cut_points[near_b]])
        # Closest candidate per vertex. Pick one winner first: duplicate indices in one write are
        # resolved per element on CUDA, which would mix coordinates of different cut points.
        closest = torch.full((n_global,), torch.inf, device=device).scatter_reduce(
            0, candidate_vertex, candidate_distance, "amin"
        )
        is_closest = candidate_distance == closest[candidate_vertex]
        candidate_id = torch.arange(candidate_vertex.numel(), device=device)
        winner = torch.full((n_global,), -1, dtype=torch.long, device=device)
        winner = winner.scatter_reduce(
            0, candidate_vertex[is_closest], candidate_id[is_closest], "amax"
        )
        warped = winner >= 0
        sign = torch.sign(value)
        sign[candidate_vertex] = 0

        still = sign[cut_edges[:, 0]] * sign[cut_edges[:, 1]] < 0
        cut_edges, cut_points = cut_edges[still], cut_points[still]
        cut_keys = cut_edges[:, 0] * n_global + cut_edges[:, 1]  # sorted: edge_keys was
        n_cuts = cut_points.shape[0]

        def cut_on(p: Tensor, q: Tensor) -> Tensor:
            key = torch.minimum(p, q) * n_global + torch.maximum(p, q)
            return n_global + torch.searchsorted(cut_keys, key)

        # 5. Cut each tet by its sign pattern, for all rows at once. Known tets are kept whole where
        #    inside (no vertex of theirs is warped: the octree test keeps |f| above h there).
        #    Sort vertices: negative, zero, positive.
        #    Per row, tets with no positive and some negative vertex are kept whole, tets with
        #    only positive vertices are dropped. Only the rest (cut or all zero) are sorted.
        shallow_sign = sign.view(batch_size, n_vertices)[:, shallow]  # [B, S, 4]
        has_neg = (shallow_sign < 0).any(dim=2)
        no_pos = (shallow_sign <= 0).all(dim=2)
        del shallow_sign
        row, tet = (has_neg & no_pos).nonzero(as_tuple=True)
        whole = shallow[tet] + row[:, None] * n_vertices
        row, tet = (has_neg != no_pos).nonzero(as_tuple=True)
        shallow = shallow[tet] + row[:, None] * n_vertices
        tet_sign = sign[shallow]
        # Stable rank of each sign among the 4 (elementwise; a row sort is slow on GPU).
        less = (tet_sign[:, None, :] < tet_sign[:, :, None]).sum(dim=2)
        tie_before = (
            (tet_sign[:, None, :] == tet_sign[:, :, None])
            & torch.ones(4, 4, dtype=torch.bool, device=device).tril(-1)
        ).sum(dim=2)
        rank = less + tie_before
        tv = torch.empty_like(shallow).scatter_(1, rank, shallow)
        ts = torch.empty_like(tet_sign).scatter_(1, rank, tet_sign)
        n_neg, n_pos = (ts < 0).sum(1), (ts > 0).sum(1)

        def position(ids: Tensor) -> Tensor:
            """Positions of global node ids: lattice (maybe warped) or cut points."""
            is_cut = ids >= n_global
            lattice_ids = ids.clamp_max(n_global - 1)
            out = positions[lattice_ids % n_vertices]
            moved = warped[lattice_ids] & ~is_cut
            out[moved] = candidate_point[winner[lattice_ids[moved]]]
            out[is_cut] = cut_points[ids[is_cut] - n_global]
            return out

        def row_of(ids: Tensor) -> Tensor:
            """Batch row of global node ids."""
            rows = ids // n_vertices
            is_cut = ids >= n_global
            rows[is_cut] = cut_edges[ids[is_cut] - n_global, 0] // n_vertices
            return rows

        pieces = [(tets[known][None] + row_offset[:, :, None])[known_inside]]
        pieces.append(whole)
        # All 4 vertices on the surface: keep if the centroid is inside, unless it is a flat sliver.
        # On fields that are wavy at scale h, all 4 vertices can warp onto nearly one plane.
        all_zero = tv[(n_pos == 0) & (n_neg == 0)]
        corners = position(all_zero.reshape(-1))
        centroids = corners.reshape(-1, 4, 3).mean(dim=1)
        inside = _rows(sdf(centroids), row_of(all_zero[:, 0])) < 0
        flat = (
            dihedral_angles(
                corners, torch.arange(corners.shape[0], device=device).reshape(-1, 4)
            ).amin(dim=1)
            < MIN_ALL_ZERO_ANGLE
        )
        pieces.append(all_zero[inside & ~flat])

        def case(neg: int, pos: int) -> Tensor:
            return tv[(n_neg == neg) & (n_pos == pos)]

        m = case(1, 1)  # (-, 0, 0, +)
        pieces.append(
            torch.stack([m[:, 0], m[:, 1], m[:, 2], cut_on(m[:, 0], m[:, 3])], 1)
        )
        m = case(1, 2)  # (-, 0, +, +)
        pieces.append(
            torch.stack(
                [m[:, 0], m[:, 1], cut_on(m[:, 0], m[:, 2]), cut_on(m[:, 0], m[:, 3])],
                1,
            )
        )
        m = case(1, 3)  # (-, +, +, +)
        pieces.append(
            torch.stack([m[:, 0]] + [cut_on(m[:, 0], m[:, k]) for k in (1, 2, 3)], 1)
        )
        m = case(2, 1)  # (-, -, 0, +): pyramid, apex at the zero vertex
        quad = torch.stack(
            [m[:, 0], m[:, 1], cut_on(m[:, 1], m[:, 3]), cut_on(m[:, 0], m[:, 3])], 1
        )
        pieces.append(_split_pyramids(m[:, 2], quad))
        m = case(2, 2)  # (-, -, +, +): prism
        pieces.append(
            _split_prisms(
                torch.stack(
                    [
                        m[:, 0],
                        cut_on(m[:, 0], m[:, 2]),
                        cut_on(m[:, 0], m[:, 3]),
                        m[:, 1],
                        cut_on(m[:, 1], m[:, 2]),
                        cut_on(m[:, 1], m[:, 3]),
                    ],
                    1,
                )
            )
        )
        m = case(3, 1)  # (-, -, -, +): prism
        pieces.append(
            _split_prisms(
                torch.stack(
                    [
                        m[:, 0],
                        m[:, 1],
                        m[:, 2],
                        cut_on(m[:, 0], m[:, 3]),
                        cut_on(m[:, 1], m[:, 3]),
                        cut_on(m[:, 2], m[:, 3]),
                    ],
                    1,
                )
            )
        )
        out = torch.cat(pieces)
        del pieces

        # 6. Keep used nodes, ordered by row (lattice nodes, then cut points), and split per row.
        used = torch.zeros(n_global + n_cuts, dtype=torch.bool, device=device)
        used[out.reshape(-1)] = True
        ids = used.nonzero()[:, 0]
        node_row = row_of(ids)
        order = torch.argsort(node_row * 2 + (ids >= n_global), stable=True)
        ids, node_row = ids[order], node_row[order]
        new_index = torch.empty(n_global + n_cuts, dtype=torch.long, device=device)
        new_index[ids] = torch.arange(ids.numel(), device=device)
        nodes = position(ids)
        is_cut = ids >= n_global
        surface = (
            is_cut
            | warped[ids.clamp_max(n_global - 1)]
            | (value[ids.clamp_max(n_global - 1)] == 0)
        )
        # Renumber and orient in place, in chunks: the tet array is the largest array here.
        # about 256 bytes per tet: its new ids, corner points and edge vectors
        chunk = items_that_fit(256, device)
        for i in range(0, out.shape[0], chunk):
            part = out[i : i + chunk]
            part.copy_(new_index[part])
            p = nodes[part]
            e1, e2, e3 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]
            flip = (e1 * torch.linalg.cross(e2, e3)).sum(dim=1) < 0
            part[flip] = part[flip][:, [0, 2, 1, 3]]

        node_counts = torch.bincount(node_row, minlength=batch_size)
        tet_row = node_row[out[:, 0]]
        tet_counts = torch.bincount(tet_row, minlength=batch_size)
        out = out[torch.argsort(tet_row, stable=True)]
        del tet_row
        node_start = torch.cumsum(node_counts, 0) - node_counts
        out -= torch.repeat_interleave(node_start, tet_counts)[:, None]
        node_sizes, tet_sizes = node_counts.tolist(), tet_counts.tolist()
    return (
        list(nodes.split(node_sizes)),
        list(out.split(tet_sizes)),
        list(surface.split(node_sizes)),
    )


def dihedral_angles(nodes: Tensor, tets: Tensor) -> Tensor:
    """
    Dihedral angles of each tet in degrees.

    Args:
        nodes: [N, 3] positions.
        tets: [M, 4] node indices.

    Returns:
        [M, 6] angles at the edges (01, 02, 03, 12, 13, 23).
    """
    p = nodes[tets].double()
    normals = []
    for i in range(4):
        a, b, c = [p[:, j] for j in range(4) if j != i]
        n = torch.linalg.cross(b - a, c - a)
        n = torch.where(((n * (p[:, i] - a)).sum(1) > 0)[:, None], -n, n)  # outward
        normals.append(n / n.norm(dim=1, keepdim=True).clamp_min(1e-30))
    out = []
    for i, j in [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]:
        k, m = [x for x in range(4) if x not in (i, j)]
        cos = (normals[k] * normals[m]).sum(1).clamp(-1, 1)
        out.append(180.0 - torch.rad2deg(torch.acos(cos)))
    return torch.stack(out, dim=1)
