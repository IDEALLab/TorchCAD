"""What a constraint can look at: one face of a body, as fields of world points. Private to torchcad.constraints.

A face is a named face field of a primitive (e.g. a box's top), read by taps. Its path starts with its body:
"a/turned_a/box_a/top".

A body's own frame lies below its pose. The root is the highest node under the chain of rigid transforms
(translate, rotate, mirror) from the body down, e.g. box_a in a = translate(rotate(box_a)).
Fields are evaluated on the root's subtree only, at local points: world -> local is one affine map
(torchcad.frames). Rigid maps keep distances, so the local values are the world values.

    plain    the face's own field (signed distance to its surface)
    margin   < 0 where the face is the surface (taps.margin, coincident siblings do not count)

Seeds are grid points near the face, snapped onto its owned part in the local frame. Points and frames are float64
(the searches stop at 1e-5 of the seed spacing); rows are cast to the params' float type at the end (declare.py).
"""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import torch
from torch import Tensor

from torchcad.compiler import taps
from torchcad.constraints import compiled
from torchcad.core import Shape
from torchcad.frames import Affine, bounds_corners, check_frame, compose_frame
from torchcad.program import CADProgram
from torchcad.utils.autodiff import value_and_gradient, value_and_gradient_graph

RIGID = {"translate", "rotate", "mirror"}  # transforms that keep distances
SEEDS_PER_SIDE = 41  # seed grid over the scene's bounds, per axis
SHOWS = 1e-7  # margin at most this: a seed is on the part of its face that shows
ON_FACE = 1e-5  # x seed spacing: |plain| at most this: a seed reached its face
SNAP_STEPS = 3  # Newton steps that pull seeds onto a zero set
DAMPING = (
    1e-10  # keeps the small solves of snap_to_exposed defined where they are singular
)
INSIDE = 1e-3  # snap_to_exposed pulls seeds this far inside the shown part, not onto its edge
EDGE_BAND = 0.1  # x INSIDE: a seed's margin this close to -INSIDE: the snap left it on an edge (see follow)
PINV_RTOL = 1e-6  # follow drops a seed's conditions that depend on the others below this (relative singular value)


@dataclass
class Face:
    prog: CADProgram  # its YAML says which nodes are min and max
    path: str  # e.g. "a/turned_a/box_a/top"
    kind: str  # "flat", "axial" or "freeform" (taps.face_kind)
    sign: float  # -1 for a face of a subtracted shape (odd count of cuts): its field then grows into the material
    root: Shape  # the subtree below the pose
    local_path: (
        str  # the face's path when the root is called by itself, e.g. "box_a/top"
    )
    to_local: Affine  # world points -> the root's points, per design
    bounds: tuple  # ((x0, x1), (y0, y1), (z0, z1))

    # ---- at local points (B, N, 3), or (1, N, 3) shared by all designs ----

    def record(self, local: Tensor) -> tuple[taps.NodeTable, dict[str, Tensor]]:
        """The root's node table and node values. Eager: every named node of the subtree. Compiled (CUDA): the
        taps the face code reads (read_taps), from one kernel."""
        if compiled.wanted(local):
            table, paths = self.table()
            values = compiled.tap_values(self, local, paths, _FACES.get())
            if values is not None:
                return table, values
        with taps.record(self.prog) as recorder:
            self.root(local)
        return taps.NodeTable(recorder.nodes), recorder.values

    def plain_local(self, local: Tensor) -> Tensor:
        """The face's field, > 0 on the side away from the material. Walks only the face's path."""
        if compiled.wanted(local):
            values = compiled.tap_values(self, local, [self.local_path], _FACES.get())
            if values is not None:
                return self.sign * values[self.local_path]
        with taps.record(self.prog, only=[self.local_path]) as recorder:
            self.root(local)
        return self.sign * recorder.values[self.local_path]

    def table(self) -> tuple[taps.NodeTable, tuple[str, ...]]:
        """The root's node table from one eager walk at one point, with the graph to the params, and the taps the
        face code reads (read_taps). Cached while face_cache is open."""

        def walk() -> tuple[taps.NodeTable, tuple[str, ...]]:
            point = torch.zeros(
                1, 1, 3, dtype=torch.float64, device=self.to_local.matrix.device
            )
            with taps.record(self.prog) as recorder:
                self.root(point)
            table = taps.NodeTable(recorder.nodes)
            return table, read_taps(table, self.local_path)

        return cached(("table", self.prog, self.path), walk)

    def designs(self, local: Tensor) -> int:
        """How many point sets the root's field gives at local points (B, N, 3) or (1, N, 3): one per design when
        the points or the root are batched."""
        return max(local.shape[0], self.root.batch_size or 1)

    def margin_local(self, local: Tensor) -> Tensor:
        """< 0 where the face is the surface. One point set per design, so the tie rule's normals are per design."""
        with torch.enable_grad():
            if not local.requires_grad:
                local = local.detach().requires_grad_(True)
            designs = max(
                self.to_local.matrix.shape[0], self.root.batch_size or 1, local.shape[0]
            )
            local = local.expand(designs, -1, -1)
            table, values = self.record(local)
        return taps.margin(table, values, self.local_path, points=local)

    # ---- at world points (B, N, 3) ----

    def plain(self, world: Tensor) -> Tensor:
        """The face's field. Returns (B, N). A flat face's is a plane (see plane): no walk of the tree."""
        if self.kind == "flat":
            n, c = plane(self)
            return (self.to_local.apply(world) * n[:, None]).sum(-1) + c[:, None]
        return self.plain_local(self.to_local.apply(world))

    def body(self, world: Tensor) -> Tensor:
        """The field of the face's whole body: < 0 inside its material. Returns (B, N)."""
        return self.root(self.to_local.apply(world))

    def margin(self, world: Tensor) -> Tensor:
        """< 0 where the face is the surface. Returns (B, N)."""
        return self.margin_local(self.to_local.apply(world))

    def terms(self) -> list["Term"]:
        """The conditions t <= 0 for the face to own a point (see terms). None for a flat face: its plane is
        unbounded, as CAD measures it."""
        if self.kind == "flat":
            return []
        table, _ = self.table()
        return terms(table, self.local_path)

    def plain_and_terms(
        self, world: Tensor, face_terms: list["Term"]
    ) -> tuple[Tensor, Tensor]:
        """The face's field (B, N) and its terms (B, N, k) at world points (B, N, 3), from one evaluation."""
        _, values = self.record(self.to_local.apply(world))
        plain = self.sign * values[self.local_path]
        if not face_terms:
            return plain, plain.new_zeros(*plain.shape, 0)
        t = [term.value(values) for term in face_terms]
        return plain, torch.stack(t, dim=-1)


# ---- the faces of one program ----

_FACES: ContextVar[dict | None] = ContextVar("faces", default=None)


def cached(key, make):
    """make(), kept under key while face_cache is open."""
    cache = _FACES.get()
    if cache is None:
        return make()
    if key not in cache:
        cache[key] = make()
    return cache[key]


@contextmanager
def face_cache():
    """While open, face(prog, path) walks each program once and finds each body's frame once. Open it only where
    the params do not change: one evaluate_constraints call."""
    token = _FACES.set({})
    try:
        yield
    finally:
        _FACES.reset(token)


def face(prog: CADProgram, path: str) -> Face:
    """The face at `path` (a face reference, see resolve) of the program at its params.

    Raises:
        ValueError: The path is not a face.
        KeyError: No node or several nodes match the reference.
    """
    cache = _FACES.get()
    if cache is None:
        cache = {}
    if id(prog) not in cache:
        cache[id(prog)] = walked(prog)
    _, objects, table, frames, check = cache[id(prog)]
    path = resolve(table, path)
    kind = taps.face_kind(table, path)
    if kind is None:
        raise ValueError(
            f"{path!r} is not a face. Faces: a box's /right, /left, /back, /front, /top, /bottom, an extrude's /start, "
            "/end, a circle node under an extrude (its side), a sphere, neural3d, bezier_surface or CST "
            "wing node (its whole surface), a neural2d, bezier_halfplane or CST airfoil node under an "
            "extrude (its side)."
        )
    sign = 1.0
    for node, child in taps.path_nodes(table, path):
        sign *= child_signs(node)[node.children.index(child)]
    root = path.split("/")[0]  # the body
    while table.nodes[root].kind in RIGID:
        (root,) = table.nodes[root].children
    root_shape = objects[root]
    local_path = f"{root_shape.name}{path[len(root) :]}"
    bounds = tuple(zip(prog.xyz_min, prog.xyz_max))
    if root not in frames:
        recorder, points = check
        to_local = compose_frame(table, objects, root, prog.batch_size, corners(prog))
        check_frame(to_local, points, recorder.inputs[root], root)
        frames[root] = Affine(
            to_local.matrix.double(), to_local.offset.double()
        )  # points are float64
    return Face(prog, path, kind, sign, root_shape, local_path, frames[root], bounds)


def walked(prog: CADProgram) -> tuple:
    """(prog, node objects by path, node table, frames found so far, (recorder, points)) from one walk of every body
    at the bounds' corners. Holds prog, so its id stays unique while cached."""
    points = corners(prog)
    with taps.record(prog) as recorder:
        taps.body_outputs(prog, points, {})
    return (
        prog,
        recorder.objects,
        taps.NodeTable(recorder.nodes),
        {},
        (recorder, points),
    )


def params_dtype(prog: CADProgram) -> torch.dtype:
    """float64 if a float param is float64, else float32."""
    tensors = [
        v
        for v in prog.params.values()
        if isinstance(v, Tensor) and v.is_floating_point()
    ]
    return (
        torch.float64
        if any(v.dtype == torch.float64 for v in tensors)
        else torch.float32
    )


def corners(prog: CADProgram) -> Tensor:
    """The 8 corners of the bounds (8, 3), in the params' float type and on the program's device."""
    return bounds_corners(prog, params_dtype(prog))


def resolve(table: taps.NodeTable, ref: str) -> str:
    """The path of a face reference: a full path, a node name used once, or the end of exactly one path
    ("lens_seat/front": the face "front" of the node "lens_seat", in whatever body it is), or the name of a round edge
    (taps.face_name)."""
    if "|" in ref or ref.endswith("]"):
        return table.resolve(ref)
    if ref in table.nodes or sum(n.name == ref for n in table.nodes.values()) == 1:
        return table.resolve(ref)
    found = [p for p in table.nodes if p.endswith("/" + ref)]
    if len(found) != 1:
        what = (
            "no path ends with it"
            if not found
            else "several paths end with it: " + ", ".join(found)
        )
        raise KeyError(f"face {ref!r}: {what}. Give more of the path, e.g. node/face.")
    return found[0]


def normal(face: Face, world: Tensor) -> Tensor:
    """The unit normal of the face's field at world points (B, N, 3). Keeps the graph to the params. A flat face's
    is its plane's normal carried to the world (see plane): the same at every point, no walk of the tree."""
    if face.kind == "flat":
        n, _ = plane(face)
        gradient = (face.to_local.matrix.transpose(-1, -2).to(n.dtype) @ n[..., None])[
            ..., 0
        ]  # d plain / d world
        gradient = gradient / gradient.norm(dim=-1, keepdim=True)
        return gradient[:, None].expand(
            torch.broadcast_shapes(gradient[:, None].shape, world.shape)
        )
    _, gradient = value_and_gradient_graph(face.plain, world.detach())
    return gradient / gradient.norm(dim=-1, keepdim=True)


UNIT = torch.tensor(
    [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]],
    dtype=torch.float64,
)


def plane(face: Face) -> tuple[Tensor, Tensor]:
    """A flat face's field in its root's frame is affine: plain_local(p) = n . p + c. Returns n (B, 3) and c (B,),
    from its values at the origin and the 3 unit points (one walk), with the graph to the params."""
    values = face.plain_local(UNIT.to(face.to_local.matrix.device))  # (B, 4) or (1, 4)
    return values[:, 1:] - values[:, :1], values[:, 0]


# ---- seeds ----


def exposed_seeds(face: Face) -> Tensor:
    """Grid points near the face, snapped onto the part of it that is the surface, in the root's frame (B, M, 3).
    Found once per face while face_cache is open (the same tensor each time)."""
    return cached(
        ("exposed seeds", face.prog, face.path), lambda: find_exposed_seeds(face)
    )


def find_exposed_seeds(face: Face) -> Tensor:
    """exposed_seeds, without the cache."""
    near = near_face(
        face.plain_local,
        seed_grid(face.bounds, face.to_local.matrix.device),
        face.bounds,
    )
    return snap(
        face.plain_local, snap_to_exposed(face.plain_local, face.margin_local, near)
    )


def follow(face: Face, local: Tensor) -> Tensor:
    """follow_step, done once per face and seeds while face_cache is open: the rows of one evaluation reuse its
    result (and its graph) for the same seeds tensor (exposed_seeds gives the same one each time)."""
    if not torch.is_grad_enabled():
        return local
    cache = _FACES.get()
    key = ("follow", face.prog, face.path)
    if cache is not None and key in cache and cache[key][0] is local:
        return cache[key][1]
    moved = follow_step(face, local)
    if cache is not None:
        cache[key] = (local, moved)
    return moved


def follow_step(face: Face, local: Tensor) -> Tensor:
    """Seeds `local` (B, M, 3), snapped onto the face in its root's frame and detached, with the face's motion as
    their slope, so a seed moves with its face when a param of the part's own shape moves it, not only with the pose.

    One Newton step on the conditions that hold each seed where it is (see held): the face's field f = 0, and the
    terms t of the face's margin (see terms) that tie at the seed's margin on an edge (1 term) or at a corner (2).
    r = these k values with the graph to the params, J (k, 3) their slopes in the points, x and J detached:
    x - J+ (r - r.detach()). The values stay exactly. A seed inside the face follows its normal motion, one on an
    edge or at a corner also follows that edge or corner as the face slides along itself. J+ drops dependent rows
    (pinv). Needs grad mode (follow skips it under no_grad)."""
    # a batched field at shared points: each design needs its own copy
    x = local.detach().expand(face.designs(local), -1, -1).requires_grad_(True)
    conditions = seed_conditions(face, x)
    if conditions[0].shape != x.shape[:-1]:  # a field batched other than its root says
        x = local.detach().expand(*conditions[0].shape, 3).requires_grad_(True)
        conditions = seed_conditions(face, x)
    # constant fields: nothing moves the seeds
    if not any(c.requires_grad for c in conditions):
        return local
    active = held(torch.stack([c.detach() for c in conditions], dim=-1))
    # only the conditions that hold some seed keep their graph: the backwards skip the other terms' branches
    some = active.flatten(0, -2).any(dim=0).tolist()
    r = torch.stack([c for c, s in zip(conditions, some) if s], dim=-1)
    rows, used = held_rows(r, active[..., some])
    J = torch.zeros(*rows.shape, 3, dtype=x.dtype, device=x.device)  # (B, M, k, 3)
    # one backward per row slot, not per term: each seed's rows read only its own x
    for k in range(rows.shape[-1]):
        if not rows.requires_grad:
            break
        (slope,) = torch.autograd.grad(
            rows[..., k].sum(), x, retain_graph=True, allow_unused=True
        )
        if slope is not None:
            J[..., k, :] = slope
    J = J * used[..., None]
    moved = (rows - rows.detach()) * used  # 0, with the params' slope
    step = torch.linalg.pinv(J, rtol=PINV_RTOL) @ moved[..., None]
    return x.detach() - step[..., 0]


def held_rows(r: Tensor, active: Tensor) -> tuple[Tensor, Tensor]:
    """The conditions r (B, M, n) that hold each seed (active, see held), packed to the front: rows (B, M, k) with
    the graph, k the most any seed has (1 to 3 or so, not all n terms), and which of them are used (B, M, k)."""
    k = int(active.sum(dim=-1).max())
    # the active ones first, in order
    first = torch.argsort((~active).to(torch.int8), dim=-1, stable=True)[..., :k]
    return r.gather(-1, first), active.gather(-1, first)


def held(r: Tensor) -> Tensor:
    """Which of a seed's conditions r = [f, t_1, ..., t_n] (B, M, 1 + n), detached, hold it where it is (B, M, 1 + n):
    f always, and the terms that tie at the seed's margin m = max t (within taps.TIE), where the snap left the seed on
    an edge (m = -INSIDE: 1 term on an edge, 2 at a corner) or where they tie with each other (a ridge of the margin,
    e.g. the middle of a face, where a min over seeds picks its seed)."""
    face_row = torch.ones_like(r[..., :1], dtype=torch.bool)
    t = r[..., 1:]
    if t.shape[-1] == 0:
        return face_row
    m = t.amax(dim=-1, keepdim=True)
    tie = t >= m - taps.TIE
    on_edge = (m + INSIDE).abs() < EDGE_BAND * INSIDE
    ridge = tie.sum(dim=-1, keepdim=True) >= 2
    return torch.cat([face_row, tie & (on_edge | ridge)], dim=-1)


def seed_conditions(face: Face, x: Tensor) -> list[Tensor]:
    """[f, t_1, ..., t_n] at local points x (B, M, 3): the face's field and its margin's terms, from one walk.
    Each (B, M)."""
    table, values = face.record(x)
    rows = [face.sign * values[face.local_path]]
    rows += [t.value(values) for t in terms(table, face.local_path)]
    return list(torch.broadcast_tensors(*rows))


def plane_seeds(face: Face) -> Tensor:
    """Grid points near the face's whole zero set (a flat face's plane), snapped onto it, in the root's frame."""
    grid = seed_grid(face.bounds, face.to_local.matrix.device)
    return snap(face.plain_local, near_face(face.plain_local, grid, face.bounds))


def shown_seeds(face: Face) -> tuple[Tensor, Tensor]:
    """Seeds on the part of the face that shows: world points (B, M, 3) and which of them to use (B, M), detached.

    A flat face is unbounded (as CAD measures it): grid points near its whole plane in the bounds, snapped onto it.
    A seed must have reached the face: one on a circle's axis cannot snap (no gradient there).
    """
    if face.kind == "flat":
        world = face.to_local.inverse().apply(plane_seeds(face).detach()).detach()
        shows = torch.ones(world.shape[:-1], dtype=torch.bool, device=world.device)
    else:
        world = face.to_local.inverse().apply(exposed_seeds(face).detach()).detach()
        shows = face.margin(world).detach() <= SHOWS
    with torch.no_grad():
        on = face.plain(world).abs() <= ON_FACE * seed_spacing(face.bounds)
    return world, shows & on


def seed_spacing(bounds) -> float:
    """The seed grid's spacing: the length scale of a scene."""
    return max(hi - lo for lo, hi in bounds) / (SEEDS_PER_SIDE - 1)


def seed_grid(bounds, device: torch.device | None = None) -> Tensor:
    """A fixed grid over the box `bounds`, (M, 3), float64. Taken in the root's own frame."""
    axes = [
        torch.linspace(lo, hi, SEEDS_PER_SIDE, dtype=torch.float64, device=device)
        for lo, hi in bounds
    ]
    return torch.stack(torch.meshgrid(*axes, indexing="ij"), dim=-1).reshape(-1, 3)


def near_face(fn, grid: Tensor, bounds) -> Tensor:
    """The grid points within one spacing of the zero set of fn, at least SEEDS_PER_SIDE of them. Returns (B, K, 3).

    Every point of the zero set lies within half a grid diagonal of a grid point, so these cover all of it.
    K is the most any design has, so every design keeps all of its own and maybe a few more.
    """
    spacing = seed_spacing(bounds)
    distance = fn(grid[None]).abs()  # (B, M), B = 1 for a root shared by all designs
    count = int((distance <= spacing).sum(-1).max())
    return grid[
        distance.topk(max(count, SEEDS_PER_SIDE), dim=-1, largest=False).indices
    ]


def snap(fn, x: Tensor) -> Tensor:
    """Pull points x (B, N, 3) onto the zero set of fn with a few Newton steps."""
    for _ in range(SNAP_STEPS):
        value, gradient = value_and_gradient(fn, x)
        x = x - (value / (gradient.pow(2).sum(-1) + 1e-12))[..., None] * gradient
    return x.detach()


def snap_to_exposed(fn, margin_fn, x: Tensor) -> Tensor:
    """Pull points x (B, N, 3) onto the zero set of fn, where margin_fn <= -INSIDE. Gauss-Newton on
    [fn, relu(margin_fn + INSIDE)]: the points end inside the shown part, not on its edge.

    A point only takes a step that lowers its residual. On a buried face the best point makes the step singular.
    A face narrower than 2 INSIDE: the points end at its best inner point.
    """
    r, J = exposed_residual(fn, margin_fn, x)
    for _ in range(SNAP_STEPS):
        JJt = J @ J.transpose(-1, -2) + DAMPING * torch.eye(
            2, dtype=x.dtype, device=x.device
        )
        x_new = x - (J.transpose(-1, -2) @ torch.linalg.solve(JJt, r))[..., 0]
        r_new, J_new = exposed_residual(fn, margin_fn, x_new)
        better = r_new.norm(dim=(-2, -1)) < r.norm(dim=(-2, -1))
        x = torch.where(better[..., None], x_new, x)
        r = torch.where(better[..., None, None], r_new, r)
        J = torch.where(better[..., None, None], J_new, J)
    return x.detach()


def exposed_residual(fn, margin_fn, x: Tensor):
    """r = [fn, relu(margin_fn + INSIDE)] at points x (B, N, 3), as (B, N, 2, 1), and its Jacobian (B, N, 2, 3),
    both detached."""
    value, gradient = value_and_gradient(fn, x)
    buried, gradient_buried = value_and_gradient(
        lambda p: torch.relu(margin_fn(p) + INSIDE), x
    )
    value, buried = torch.broadcast_tensors(value, buried)
    gradient, gradient_buried = torch.broadcast_tensors(gradient, gradient_buried)
    return torch.stack([value, buried], dim=-1)[..., None], torch.stack(
        [gradient, gradient_buried], dim=-2
    )


# ---- terms: the conditions for a face to own a point ----


@dataclass
class Term:
    """One condition for a face to own a point: t = coefficient * (value of `piece`) + mine_coefficient * (value of
    `mine`) + offset <= 0, a sibling's part against the face's own branch at one node."""

    piece: str  # the sibling part's path in the table
    coefficient: Tensor  # (B, 1) per design (a select node is a min in some designs), or a scalar
    mine: str  # the path of the node's child on the face's path: the face's own branch there
    mine_coefficient: Tensor  # as coefficient
    offset: Tensor | float = 0.0  # (B, 1): a blend's radius (see terms), else 0

    def value(self, values: dict[str, Tensor]) -> Tensor:
        """t at the points of the recorded values (path -> (B, N))."""
        return (
            self.coefficient * values[self.piece]
            + self.mine_coefficient * values[self.mine]
            + self.offset
        )


def read_taps(table: taps.NodeTable, path: str) -> tuple[str, ...]:
    """The taps the face code reads for face `path`: its own, its margin's (taps.margin_taps) and its terms'."""
    paths = [path] + taps.margin_taps(table, path)
    for term in terms(table, path):
        paths += [term.piece, term.mine]
    own = table.nodes[table.resolve(path)]
    if own.kind in taps.BLEND_KINDS:
        paths += own.children
    return tuple(dict.fromkeys(table.resolve(p) for p in paths))


def child_signs(node: taps.NodeInfo) -> list[float]:
    """The branch sign of each child: a difference negates its children 1.. (the cuts)."""
    return [
        -1.0 if node.kind == "difference" and i > 0 else 1.0
        for i in range(len(node.children))
    ]


def node_is_min(node: taps.NodeInfo) -> Tensor | None:
    """Whether the node is a min of its children: (B, 1) per design for a select node, else a scalar; None if the
    node is neither a min nor a max."""
    if node.kind in taps.SELECT_KINDS:
        assert node.is_min is not None, "a select node records is_min"
        return node.is_min[:, None]
    if node.kind in taps.MIN_KINDS:
        return torch.tensor(True)
    if node.kind in taps.MAX_KINDS:
        return torch.tensor(False)
    return None


def pieces(
    table: taps.NodeTable, path: str, sign: float, is_min: Tensor
) -> list[tuple[str, float]]:
    """The parts of a sibling's branch (sign * value of node `path`) under a node that is a min (is_min) or a max.

    A branch with the node's own op is split into its children (a max of a max is one max): each part is then a
    smooth term of its own, e.g. the planes of a box. Rigid transforms pass the value through. Returns (path, sign).
    """
    node = table.nodes[path]
    if node.kind in RIGID:
        (child,) = node.children
        return pieces(table, child, sign, is_min)
    own = node_is_min(node)
    if (
        own is not None
        and own.numel() == 1
        and is_min.numel() == 1
        and bool(own) == (bool(is_min) == (sign > 0))
    ):
        return [
            part
            for c, s in zip(node.children, child_signs(node))
            for part in pieces(table, c, sign * s, is_min)
        ]
    return [(path, sign)]


def terms(table: taps.NodeTable, path: str) -> list[Term]:
    """The conditions for face `path` to own a point: every sibling branch on its path, split into parts.

    At a max node the face's branch wins where each sibling is <= it: t = sibling - mine. At a min node where each
    is >= it: t = mine - sibling. Valid at any point (it is the CSG's own choice there), so a search may use it off
    the face. On the face its branch is 0, so t is the sibling's own value with a sign.
    Smooth where each part is smooth: no max or min of the face's own branch in it (the margin has one).
    A coincident sibling (the same surface) gives t = 0 there: allowed, as t <= 0.

    As taps.node_margins: a blend node is a min with its radius, t = mine - sibling + radius (a child is the surface
    where the other is at least radius above it). A blend strip (the face is the blend node itself) has
    |a - b| - radius <= 0, as two terms. A loft's profile faces have none. A fillet gives one term, what its round
    edges take from the face (the tap "lost" of core.FilletTap). Where a round edge ends on the face and the face grows
    past its own edge, the other terms still stop at that edge.
    """
    out = []
    own = table.nodes[table.resolve(path)]
    if own.kind in taps.BLEND_KINDS:
        a, b = own.children
        assert own.radius is not None, "a blend node records its radius"
        one, radius = torch.tensor(1.0).double(), own.radius[:, None].double()
        out += [Term(a, one, b, -one, -radius), Term(b, one, a, -one, -radius)]
    for node, child in taps.path_nodes(table, path):
        if node.kind in taps.LOFT_KINDS:
            continue
        if node.kind in taps.FILLET_KINDS:
            lost = taps.fillet_margins(table, node, own.path).lost
            assert lost is not None, "face_kind refuses the round faces"
            one = torch.tensor(1.0).double()
            out.append(Term(lost, one, lost, 0 * one))
            continue
        offset: Tensor | float
        is_min, offset = node_is_min(node), 0.0
        if node.kind in taps.BLEND_KINDS:
            assert node.radius is not None, "a blend node records its radius"
            is_min, offset = torch.tensor(True), node.radius[:, None].double()
        assert is_min is not None, "path_nodes yields min and max nodes only"
        signs = child_signs(node)
        mine = (
            torch.where(is_min, 1.0, -1.0).double() * signs[node.children.index(child)]
        )
        for c, s in zip(node.children, signs):
            if c == child:
                continue
            for piece, sign in pieces(table, c, s, is_min):
                coefficient = torch.where(is_min, -sign, sign).double()
                out.append(Term(piece, coefficient, child, mine, offset))
    return out
