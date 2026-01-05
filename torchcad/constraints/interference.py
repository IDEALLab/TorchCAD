"""Interference of two bodies (`type: interference`), measured as one inequality row. Private to torchcad.constraints.

    constraints:
      lid_clear_of_arm: {type: interference, bodies: [lid, arm], clearance: 0.02, resolution: 64}

bodies: two different output names. clearance: >= 0 (default 0), the gap the bodies must keep. resolution: final cells
per axis across the program bounds, 16 times a power of 2 (required). The domain is the program bounds.

value = term1 + term2, 0 when the bodies are apart by at least the clearance, > 0 when they come closer.

Fields: alpha = a - c/2, beta = b - c/2 (each body inflated by c/2, c = clearance >= 0).
s = S_CELLS * final cell width (the smallest bounds width / resolution): the tanh scale and the term2 unit.

term1 = integral of w(u, v) = u v / (s tanh((u + v) / s)), u = relu(-alpha), v = relu(-beta),
        on an octree over the bounds (a cell refines when it straddles a surface within reach of the other body).
        - cells booked before the final level: 2x2x2 Gauss,
        - final cells: columns along one axis, 1D roots of alpha and beta per column, Gauss-Legendre
          between the roots.
term2 = s^3 * sum(v_i d_i^2) / sum(v_i d_i), over booked cells where both bodies can be inside
        (alpha_c < r and beta_c < r). d_i = relu(-min over the cell of max(alpha, beta)): the
        inflated bodies' penetration depth in the cell (0 at touch). The min is a prox-linear solve over the cell
        box seeded at its centre; its slope is the envelope slope at the detached minimizer, from the KKT
        multipliers of the active pieces there (one smooth body: 1; two: closed form; a kink: a small exact QP).

Gradients: roots and minimizers are detached. term1 needs no root slope: w = 0 on the support
edge, so the moving-boundary term of the Leibniz rule is 0. term2 uses the envelope theorem (all its slope code is
in the section "term 2 slope").

Memory: the field calls of every stage (tree levels, root columns, term1, depth search levels, term2) run in chunks
sized from the free memory of the device (torchcad.utils.memory). The cells are independent and the sums run after
the join, so a call that fits runs as one chunk, and more chunks give the same value.
"""

from __future__ import annotations

import functools
import itertools
import math
from dataclasses import dataclass, field

import torch
from torch import Tensor

from torchcad.constraints import Residual
from torchcad.program import CADProgram
from torchcad.utils.memory import ensure_fits, run_chunked

BASE_RES = 16  # entry grid cells per axis
S_CELLS = 1.0  # s = S_CELLS * final cell width
LIPSCHITZ = (
    1.2  # bound on |grad| of the fields (reach of a cell = LIPSCHITZ * |half size|)
)
HAIR_ULPS = (
    64  # slopes are read this many ulps (of the coordinates) off the search point
)
HAIR_DIR = (
    0.6402,
    0.3587,
    -0.6794,
)  # generic unit direction of that offset (not dyadic)
GAUSS2 = 1 / math.sqrt(3)  # 2-point Gauss node on [-1, 1]
GL3 = (
    [-math.sqrt(0.6), 0.0, math.sqrt(0.6)],
    [5 / 9, 8 / 9, 5 / 9],
)  # 3x3 columns across a cell
GL2 = ([-GAUSS2, GAUSS2], [1.0, 1.0])  # 2 nodes per smooth piece along a column
ROOT_STEPS = 12  # Illinois steps per column root
SOLVE_STEPS = 80  # cap on prox-linear steps for the cell depth
CURV_SAFETY = 2.0  # factor on the sampled curvature in the search-point bound
KINK_HAIRS = 4  # kink samples sit this many hair lengths off the minimizer
KINK_FRAME = (
    (0.8263, 0.1931, -0.5291),
    (-0.3017, 0.9312, 0.2045),
    (0.4762, 0.3091, 0.8231),
)
KINK_TOL = 0.05  # relative slope change between samples that marks a kink
RETIRE_FROM = 6  # depth search: step of the first retire check
RETIRE_EVERY = 6  # steps between retire checks
SPLIT_DEPTH = (
    12  # cap on child levels for cells the search and the Lipschitz bound cannot decide
)


# ---- YAML ----


@dataclass
class Interference:
    """One `type: interference` entry."""

    bodies: list
    resolution: int
    clearance: float = 0.0
    path: str | None = (
        None  # a paths: entry that moves bodies[0]; bodies[1] stays (swept.py)
    )

    def __post_init__(self):
        if self.path is not None and not isinstance(self.path, str):
            raise ValueError(
                f"path must be the name of a paths: entry, got {self.path!r}"
            )
        if not isinstance(self.bodies, list) or len(self.bodies) != 2:
            raise ValueError(
                f"bodies must be a list of two body names, got {self.bodies!r}"
            )
        if self.bodies[0] == self.bodies[1]:
            raise ValueError(f"bodies must be two different bodies, got {self.bodies}")
        checked_clearance(self.clearance)
        levels_of(self.resolution)


def checked_clearance(clearance) -> float:
    """clearance as a float.

    Raises:
        TypeError: It is not a number.
        ValueError: It is below 0.
    """
    if isinstance(clearance, bool) or not isinstance(clearance, (int, float)):
        raise TypeError(f"clearance must be a number, got {clearance!r}")
    if clearance < 0:
        raise ValueError(f"clearance must be >= 0, got {clearance}")
    return float(clearance)


def levels_of(resolution) -> int:
    """Octree levels for a resolution (16 * 2^(levels - 1)).

    Raises:
        ValueError: The resolution is not 16 times a power of 2.
    """
    levels = None
    if (
        isinstance(resolution, int)
        and not isinstance(resolution, bool)
        and resolution >= BASE_RES
    ):
        levels = 1 + round(math.log2(resolution / BASE_RES))
    if levels is None or BASE_RES * 2 ** (levels - 1) != resolution:
        raise ValueError(
            f"resolution must be {BASE_RES} times a power of 2 (16, 32, 64, ...), got {resolution!r}"
        )
    return levels


def cell_scale(region, resolution: int) -> float:
    """s = S_CELLS * the smallest width of the box region = (lo, hi) / resolution: the tanh scale, and the value of a
    depth d near touch is about s^3 * d."""
    return S_CELLS * min(float(h) - float(l) for l, h in zip(*region)) / resolution


def touch_depth(region, dtype) -> float:
    """64 ulps of the region's largest coordinate in dtype: below it a depth is rounding of the fields, not
    geometry (the depth search's own touch rule)."""
    extent = max(abs(float(v)) for corner in region for v in corner)
    return 64 * torch.finfo(dtype).eps * (1 + extent)


def touch_tolerance(region, resolution: int, dtype) -> float:
    """The largest value that still reads as touch: s^3 times the touch depth."""
    return cell_scale(region, resolution) ** 3 * touch_depth(region, dtype)


def region_of(config: dict) -> list:
    """The program bounds as the box region (lo, hi) the metric measures in."""
    bounds = config["bounds"]
    return [[bounds[k][0] for k in "xyz"], [bounds[k][1] for k in "xyz"]]


def evaluate(prog: CADProgram, constraints="all") -> dict[str, Residual]:
    """The declared interferences at the program's params, in the params' float type, with the graph to them.

    Args:
        prog: The program; its YAML declares the interferences.
        constraints: "all" (every interference the YAML declares, in YAML order) or a list of their names.

    Returns:
        Name -> Residual: equalities (B, 0), inequalities (B, 1) = the value, points = [the deepest point (B, 3)]
        (NaN for a design without overlap; [] if no design overlaps), faces = []. A swept entry (path:) also has
        times = [the path time t* of the deepest point (B,)], NaN and [] as the points.

    Raises:
        KeyError: A name that the YAML does not declare as an interference.
        ValueError: A bad entry, or a body that is not an output.
    """
    from torchcad.compiler.dispatch import body_shape
    from torchcad.constraints.declare import chosen, interferences
    from torchcad.constraints.face import params_dtype

    every = interferences(prog.config)
    names = chosen(every, constraints, "interferences")
    dtype = params_dtype(prog)
    device = prog._build_device()
    region = region_of(prog.config)
    out = {}
    for name in names:
        spec = every[name]
        a, b = (body_shape(prog, body) for body in spec.bodies)
        if spec.path is None:
            result = interference(
                a,
                b,
                region,
                spec.clearance,
                resolution=spec.resolution,
                dtype=dtype,
                device=device,
            )
        else:
            from torchcad.constraints.swept import path_of, swept_interference

            result = swept_interference(
                b,
                a,
                path_of(prog, name, spec),
                region,
                spec.clearance,
                resolution=spec.resolution,
                dtype=dtype,
                device=device,
            )
        value = (
            result.value.to(dtype)
            .reshape(-1, 1)
            .expand(max(prog.batch_size, result.value.numel()), 1)
        )
        points = [] if result.deepest is None else [result.deepest.to(dtype)]
        times = [] if result.time is None else [result.time.to(dtype)]
        out[name] = Residual(
            value.new_zeros(value.shape[0], 0), value, points, [], times
        )
    return out


# ---- the metric ----


@dataclass
class Result:
    value: Tensor  # [B] term1 + term2
    term1: Tensor  # [B] integral of w
    term2: Tensor  # [B] s^3 * dbar
    depth: Tensor  # [B] dbar, the depth-weighted mean cell depth
    deepest: (
        Tensor | None
    )  # [B, 3] detached minimizer of the deepest cell (NaN: no depth), None: no depth at all
    stats: dict = field(default_factory=dict)  # cell counts, solver steps
    time: Tensor | None = (
        None  # [B] swept rows: path time t* of the deepest point (NaN: no depth)
    )


def interference(
    a,
    b,
    region,
    clearance: float = 0.0,
    *,
    resolution: int,
    dtype=torch.float32,
    device=None,
) -> Result:
    """Interference of shapes a and b (fields [B, N, 3] -> [B, N]) in the box region = (lo, hi). resolution: final
    cells per axis across the region (16 * a power of 2); levels = 1 + log2(resolution / 16)."""
    c = checked_clearance(clearance)
    levels = levels_of(resolution)
    s = cell_scale(region, resolution)
    cells = _octree(a, b, region, c, BASE_RES, levels, LIPSCHITZ, dtype, device)
    cen, hs, booked = _booked(cells)
    at_cen = fields_at(a, b, c, cen)  # shared by the root columns and the depth search
    nodes, weights, mask = _quadrature_nodes(a, b, c, cells, at_cen)
    t1 = _term1(a, b, c, s, nodes, weights, mask)
    seeds = _depth_cells(a, b, c, cen, hs, booked, at_cen, LIPSCHITZ)
    dbar, d = _dbar(a, b, c, seeds)
    t2 = s**3 * dbar
    t1 = t1.to(t2.device)
    stats = {
        "levels": levels,
        "s": s,
        "booked_cells": cen.shape[0],
        "root_cells": mask["root"].shape[1] if mask["root"] is not None else 0,
        "depth_cells": int(seeds["mask"].any(0).sum()),
        "solve_steps": seeds["steps"],
        "splits": seeds["splits"],  # undecided cells split, per child level
    }
    return Result(t1 + t2, t1, t2, dbar, _deepest_point(seeds["x"], d), stats)


def _deepest_point(x, d):
    """The minimizer [B, 3] of each design's deepest cell (NaN without a depth), None if no design has a depth."""
    with torch.no_grad():
        if d.shape[-1] == 0 or not bool((d > 0).any()):
            return None
        d = d.detach().expand(x.shape[0], -1)
        best = d.argmax(-1)
        point = x[torch.arange(x.shape[0], device=x.device), best]
        return torch.where((d.amax(-1) > 0)[:, None], point, torch.nan)


# ---- pass 1: octree (no grad) ----


@functools.cache
def _octant_signs(dtype, device, dim=3):
    """[2^dim, dim] sign pattern of the tree children (product of [-1, 1]), cached per (dtype, device, dim)."""
    return torch.tensor(
        list(itertools.product([-1.0, 1.0], repeat=dim)), dtype=dtype, device=device
    )


def entry_grid(bounds, base_res, dtype, device):
    """The octree's entry grid over the box bounds = (lo, hi): cell centres [base_res^3, 3] and the half size [3]."""
    lo = torch.as_tensor(bounds[0], dtype=dtype, device=device)
    hi = torch.as_tensor(bounds[1], dtype=dtype, device=device)
    w = (hi - lo) / base_res
    axes = [
        lo[k] + (torch.arange(base_res, dtype=dtype, device=device) + 0.5) * w[k]
        for k in range(3)
    ]
    centers = torch.stack(
        [g.reshape(-1) for g in torch.meshgrid(*axes, indexing="ij")], -1
    )
    return centers, w / 2


def _subdivide(centers, hs):
    """Each cell -> 2^D children (child order of _octant_signs), D = centers.shape[-1] (3, or 4 for space-time).
    Returns child centers and hs / 2."""
    dim = centers.shape[-1]
    hs = hs / 2.0
    offs = _octant_signs(centers.dtype, centers.device, dim) * hs
    return (centers[:, None, :] + offs[None, :, :]).reshape(-1, dim), hs


def _straddle(av, bv, ra, rb, c):
    """Cells straddling a surface of the inflated bodies (a = c/2 or b = c/2) within the overlap's reach (ra, rb: the
    reach of each field over the cell)."""
    c = c / 2
    near = ((av - c).abs() <= ra) | ((bv - c).abs() <= rb)
    in_reach = (av < c + ra) & (bv < c + rb)
    return near & in_reach


@dataclass
class Level:
    """One tree level: cell centres [M, D], half size hs [D], reach of each field (ra, rb: a float, or [B, M] per
    cell), cell volume, booked mask [B, M], and whether it is the final level."""

    centers: Tensor
    hs: Tensor
    r: float | Tensor
    vol: float
    mask: Tensor
    last: bool
    rb: float | Tensor | None = None  # None: the same as r


def _octree(
    a, b, bounds, c, base_res, levels, L, dtype, device=None, grid=None, reach=None
):
    """The static octree (or, with grid and reach, the space-time tree). Returns the booked cells per level: cells
    where both bodies are within reach (the rest are clear by the Lipschitz bound).

    grid: entry cells (centres [M, D], half size [D]) instead of entry_grid over bounds. reach: (centres, hs) -> the
    reach (ra, rb) of each field over the cells, instead of L * |hs| for both. Each level halves every axis."""
    centers, hs = entry_grid(bounds, base_res, dtype, device) if grid is None else grid
    children = 2 ** centers.shape[-1]
    cells = []
    with torch.no_grad():
        av, bv = _values(a, b, centers)
        active = torch.ones_like(av, dtype=torch.bool)
        norm0, vol0 = float(hs.norm()), float((2 * hs).prod())  # cells halve per level
        for level in range(levels):
            if level > 0:
                av, bv = _values(a, b, centers)
            r = rb = L * (norm0 / 2**level)
            if reach is not None:
                r, rb = reach(centers, hs)
            vol = vol0 / children**level
            in_reach = (av < c / 2 + r) & (bv < c / 2 + rb)
            last = level == levels - 1
            straddle = _straddle(av, bv, r, rb, c)
            booked = active & in_reach if last else active & ~straddle & in_reach
            cells.append(Level(centers, hs, r, vol, booked, last, rb))
            if last:
                break
            active = active & straddle
            keep = active.any(0)
            if not bool(keep.any()):
                break
            _check_level(
                int(keep.sum()) * children,
                active.shape[0],
                centers,
                "the tree's next level",
            )
            centers, hs = _subdivide(centers[keep], hs)
            active = (
                active[:, keep][:, :, None]
                .expand(-1, -1, children)
                .reshape(active.shape[0], -1)
            )
    return cells


def _values(a, b, centers):
    """a and b at the points centers [M, D], broadcast to [B, M], in chunks that fit the memory."""
    parts = run_chunked(
        lambda i, j: torch.broadcast_tensors(a(centers[i:j]), b(centers[i:j])),
        centers.shape[0],
        centers.device,
    )
    return _cat_parts(parts)


def _check_level(count, designs, like, what):
    """Raise MemoryError before a level of count cells allocates more than the free memory allows. The arrays per
    cell: centre and half size (D floats each), a mask and a few floats per design. Field calls on the level run in
    chunks and are not counted here."""
    per_cell = 2 * like.shape[-1] * like.element_size() + designs * (
        1 + 4 * like.element_size()
    )
    ensure_fits(
        count * per_cell,
        like.device,
        f"interference: {what} ({count} cells, {designs} design(s))",
    )


def _booked(cells):
    """Centres [M, 3], half sizes [M, 3] and masks [B, M] of the booked cells, all levels."""
    cen = torch.cat([cl.centers for cl in cells])
    hs = torch.cat([cl.hs.expand(cl.centers.shape[0], cl.hs.shape[-1]) for cl in cells])
    mask = torch.cat([cl.mask for cl in cells], 1)
    keep = mask.any(0)
    return cen[keep], hs[keep], mask[:, keep]


def _fields(a, b, c, x):
    """alpha, its slope, beta, its slope at points x [B, N, 3], detached and broadcast."""
    fa, ga = value_and_grad(a, x)
    fb, gb = value_and_grad(b, x)
    fa, fb, ga, gb = _bcast(fa - c / 2, fb - c / 2, ga, gb)
    return fa, ga, fb, gb


def fields_at(a, b, c, points):
    """_fields at the points [M, D] shared by all designs, in chunks that fit the memory."""
    parts = run_chunked(
        lambda i, j: _fields(a, b, c, points[None, i:j]), points.shape[0], points.device
    )
    return _cat_parts(parts)


def _cat_parts(parts):
    """Join the per-chunk outputs (tuples of [B, m, ...] tensors) along the cell dim."""
    return tuple(torch.cat([p[k] for p in parts], 1) for k in range(len(parts[0])))


@functools.cache
def _hair_dir(dtype, device, dim=3):
    """HAIR_DIR as a tensor of length dim (0 past the 3 spatial coordinates), cached per (dtype, device, dim)."""
    return torch.tensor(HAIR_DIR + (0.0,) * (dim - 3), dtype=dtype, device=device)


def _hair(x):
    """A step a few ulps long in a fixed generic direction. Slopes are read at x + _hair(x), never
    at x itself: a search point can land exactly on a kink (a box face is clamp(q, max=0) at
    q = 0), where autograd returns an arbitrary subgradient."""
    eps = torch.finfo(x.dtype).eps
    xi = _hair_dir(x.dtype, x.device, x.shape[-1])
    return (HAIR_ULPS * eps * (1 + x.detach().abs().amax(-1, keepdim=True))) * xi


def value_and_grad(f, x, hair=True, tau_curvature=False):
    """f(x) and df/dx at points x [B, N, 3], detached, from one call of f on x and x + _hair(x):
    the value at x, the slope a hair off x (hair=False: one call on x, the slope at x, for points
    already off any kink). Central differences when f carries no graph. tau_curvature (space-time
    points [B, N, 4]): also d^2 f / d tau^2 a hair off x [B, N], by one double backward of the same call
    (0 without a graph)."""
    n = x.shape[-2]

    def both(x):
        return torch.cat([x, x + _hair(x)], -2) if hair else x.detach()

    with torch.enable_grad():
        x = x.detach()
        xx = both(x).requires_grad_(True)
        vv = f(xx)
        if vv.requires_grad and vv.shape[0] != x.shape[0]:
            # batched shape on shared points: one point set per design, or the slopes of
            # all designs would be summed
            x = x.expand(vv.shape[0], *x.shape[1:])
            xx = both(x).requires_grad_(True)
            vv = f(xx)
        if vv.requires_grad and tau_curvature:
            (g,) = torch.autograd.grad(vv.sum(), xx, create_graph=True)
            curv = torch.zeros_like(vv[..., n:]).detach()
            if g.requires_grad:
                (h,) = torch.autograd.grad(g[..., n:, 3].sum(), xx, allow_unused=True)
                if h is not None:
                    curv = h[..., n:, 3]
            return vv[..., :n].detach(), g[..., n:, :].detach(), curv
        if vv.requires_grad:
            (g,) = torch.autograd.grad(vv.sum(), xx)
            return vv[..., :n].detach(), (g[..., n:, :] if hair else g)
    with torch.no_grad():
        dim = x.shape[-1]
        h = 1e-4 if x.dtype == torch.float32 else 1e-7
        eye = torch.eye(dim, dtype=x.dtype, device=x.device)
        fd = f(torch.cat([x + s * h * e for e in eye for s in (1, -1)], -2))
        fd = fd.reshape(fd.shape[0], dim, 2, n)
        g = torch.stack([(fd[:, k, 0] - fd[:, k, 1]) / (2 * h) for k in range(dim)], -1)
        if tau_curvature:
            return vv[..., :n].detach(), g, torch.zeros_like(g[..., 0])
        return vv[..., :n].detach(), g


# ---- term 1 quadrature ----


def _quadrature_nodes(a, b, c, cells, at_cen):
    """Gauss 2x2x2 nodes for cells booked before the final level, root columns for final cells.
    at_cen: the fields at the booked centres (_booked order, final cells last). Returns nodes,
    weights and per-design masks, all detached."""
    dim = cells[0].centers.shape[-1]
    signs = _octant_signs(cells[0].centers.dtype, cells[0].centers.device, dim)
    g_pts, g_w, g_mask = [], [], []
    for cl in cells:
        if cl.last:
            continue
        plain = cl.mask
        keep = plain.any(0)
        if not bool(keep.any()):
            continue
        cen, hs = cl.centers[keep], cl.hs
        g_pts.append(cen[:, None, :] + GAUSS2 * signs * hs)  # [M, 2^D, D]
        g_w.append(
            torch.full(
                (cen.shape[0], signs.shape[0]),
                cl.vol / signs.shape[0],
                dtype=cen.dtype,
                device=cen.device,
            )
        )
        g_mask.append(plain[:, keep])
    nodes = {"gauss": torch.cat(g_pts) if g_pts else None}
    weights = {"gauss": torch.cat(g_w) if g_w else None}
    mask = {"gauss": torch.cat(g_mask, 1) if g_mask else None, "root": None}
    final = cells[-1]
    keep = (
        final.mask.any(0)
        if final.last
        else torch.zeros(0, dtype=torch.bool, device=final.mask.device)
    )
    nodes["root"] = weights["root"] = None
    if bool(keep.any()):
        cen = final.centers[keep]
        at_final = [t[:, -cen.shape[0] :] for t in at_cen]
        reach_a, reach_b = (
            r if isinstance(r, float) else r[:, keep]
            for r in (final.r, final.r if final.rb is None else final.rb)
        )

        def columns(i, j):
            reach = tuple(
                r if isinstance(r, float) else r[:, i:j] for r in (reach_a, reach_b)
            )
            at = tuple(t[:, i:j] for t in at_final)
            return _root_columns(a, b, c, cen[i:j], final.hs, reach, at)

        pts, w = _cat_parts(run_chunked(columns, cen.shape[0], cen.device))
        nodes["root"], weights["root"] = pts, w
        mask["root"] = final.mask[:, keep]
    return nodes, weights, mask


def _root_columns(a, b, c, centers, hs, reach, at_cen):
    """Exact column quadrature on cells [M, D] of half size hs [D]. Per design and cell: the
    column axis is the spatial axis the two surface normals cross most steeply. 3x3 Gauss-Legendre
    columns; each column is split at its middle, each half at the roots of alpha and beta and
    at the sign changes of their slopes along the column (Illinois), and each piece gets
    2-point Gauss-Legendre (pieces are smooth). at_cen: the fields at the centres (_fields).
    reach: (reach of alpha, reach of beta) over the cells. D = 4 (space-time cells): the columns
    stay spatial, at the 2 Gauss-Legendre nodes of the cell's time coordinate.
    Returns nodes [B, M, P, D] and weights [B, M, P] (P = 9 (x 2 times) columns x 2 halves x 5
    pieces x 2 nodes)."""
    dt = centers.dtype
    dim = centers.shape[-1]
    with torch.no_grad():
        fa, ga, fb, gb = at_cen
        ga, gb = ga[..., :3], gb[..., :3]  # spatial slopes choose the column axis
        # only a surface that can pass the cell votes; neither can: both vote (kinks only)
        near_a, near_b = fa.abs() <= reach[0], fb.abs() <= reach[1]
        neither = ~near_a & ~near_b
        vote_a, vote_b = (
            (near_a | neither).to(dt)[..., None],
            (near_b | neither).to(dt)[..., None],
        )
        steep = vote_a * ga.abs() / ga.norm(dim=-1, keepdim=True).clamp_min(1e-30)
        steep = steep + vote_b * gb.abs() / gb.norm(dim=-1, keepdim=True).clamp_min(
            1e-30
        )
        axis = steep.argmax(-1)  # [B, M]
        B, M = axis.shape
        eye = torch.eye(3, dim, dtype=dt, device=centers.device)
        e, t1, t2 = eye[axis], eye[(axis + 1) % 3], eye[(axis + 2) % 3]  # [B, M, 3]
        hk, h1, h2 = hs[axis], hs[(axis + 1) % 3], hs[(axis + 2) % 3]  # [B, M]
        g, gw = (torch.tensor(v, dtype=dt, device=centers.device) for v in GL3)
        ga_, gaw = (torch.tensor(v, dtype=dt, device=centers.device) for v in GL2)
        # column bases [B, M, 9, 3] and transverse weights [B, M, 9]
        gi, gj = torch.meshgrid(g, g, indexing="ij")
        gi, gj = gi.reshape(-1), gj.reshape(-1)
        wt = (gw[:, None] * gw[None, :]).reshape(-1)
        base = (
            centers[None, :, None, :] + (gi * h1[..., None])[..., None] * t1[:, :, None]
        )
        base = base + (gj * h2[..., None])[..., None] * t2[:, :, None]
        wcol = wt * (h1 * h2)[..., None]
        if dim == 4:  # each spatial column at the 2 Gauss-Legendre times of the cell
            time = torch.eye(dim, dtype=dt, device=centers.device)[3] * hs[3]
            base = (base[:, :, :, None, :] + ga_[:, None] * time).reshape(B, M, -1, dim)
            wcol = (wcol[..., None] * (gaw * hs[3])).reshape(B, M, -1)
        columns = base.shape[2]
        # column ends -hk, 0, hk [B, M, 9, 3]; halves [-hk, 0] and [0, hk] [B, M, 9, 2]
        zero = torch.zeros_like(hk)
        ends = torch.stack([-hk, zero, hk], -1)[:, :, None, :].expand(B, M, columns, 3)
        s0, s1 = ends[..., :2], ends[..., 1:]
        base_e = base[:, :, :, None, :].expand(B, M, columns, 2, dim)
        e_e = e[:, :, None, None, :].expand(B, M, columns, 2, dim)
        end_pts = base[:, :, :, None, :] + ends[..., None] * e[:, :, None, None, :]
        e_end = e[:, :, None, None, :].expand(B, M, columns, 3, dim).reshape(B, -1, dim)

        # one Illinois search per body and kind: support edge (root of the field) and ridge
        # or valley (root of its slope along the column, e.g. a medial plane)
        search = {}
        for name, f in (("a", a), ("b", b)):
            v, g_ = value_and_grad(f, end_pts.reshape(B, -1, dim))
            v = (v - c / 2).reshape(B, M, columns, 3)
            sl = (g_ * e_end).sum(-1).reshape(B, M, columns, 3)
            for kind, fv in (("root", v), ("ridge", sl)):
                search[name, kind] = _bracket(
                    fv[..., :2], fv[..., 1:], s0, s1, base_e, e_e
                )
        # all four searches step together: one state, one call per body per step
        order = [("a", "root"), ("a", "ridge"), ("b", "root"), ("b", "ridge")]
        sizes = [search[k]["idx"].shape[0] for k in order]
        st = {
            key: torch.cat([search[k][key] for k in order], 1)
            for key in ("lo", "hi", "flo", "fhi", "side", "m", "base", "e")
        }
        if sum(sizes) > 0:
            for _ in range(ROOT_STEPS):
                m = _illinois_point(st)
                _illinois_update(st, m, _column_values(a, b, c, st, m, sizes))
        found = st["m"].split(sizes, 1)
        breaks = [s0, s1] + [
            _illinois_root(search[k], m, s1) for k, m in zip(order, found)
        ]
        breaks = torch.stack(breaks, -1).sort(-1).values  # [B, M, columns, 2, 6]
        left, right = breaks[..., :-1], breaks[..., 1:]  # 5 pieces
        mid, half = (left + right) / 2, (right - left) / 2
        t = mid[..., None] + half[..., None] * ga_  # [B, M, columns, 2, 5, 2]
        w = half[..., None] * gaw * wcol[:, :, :, None, None, None]
        pts = (
            base[:, :, :, None, None, None, :]
            + t[..., None] * e[:, :, None, None, None, None, :]
        )
    return pts.reshape(B, M, -1, dim), w.reshape(B, M, -1)


def _bracket(flo, fhi, lo, hi, base, e):
    """Illinois start state on the column halves [B, ...] where f changes sign on [lo, hi]
    for some design. The entries are picked once (one host sync), then fixed for all steps."""
    B = lo.shape[0]
    bracket = flo * fhi < 0
    idx = bracket.any(0).reshape(-1).nonzero()[:, 0]

    def take(t):
        return t.reshape(B, -1, *t.shape[lo.dim() :])[:, idx]

    return {
        "idx": idx,
        "bracket": take(bracket),
        "lo": take(lo),
        "hi": take(hi),
        "flo": take(flo),
        "fhi": take(fhi),
        "side": torch.zeros_like(take(lo)),
        "m": take(hi),
        "base": take(base),
        "e": take(e),
    }


def _column_values(a, b, c, st, m, sizes):
    """The searched functions at the points m [B, K] of the merged Illinois state: alpha and
    beta at the root entries, their slopes along the column at the ridge entries. sizes = the
    entries of (a root, a ridge, b root, b ridge). One call per body, slopes only if needed."""
    pts, out, k0 = _at(st, m), [], 0
    for f, kr, ks in ((a, sizes[0], sizes[1]), (b, sizes[2], sizes[3])):
        p, e = pts[:, k0 : k0 + kr + ks], st["e"][:, k0 + kr : k0 + kr + ks]
        if ks == 0:
            if kr > 0:
                out.append(f(p) - c / 2)
        else:
            v, g = value_and_grad(f, p)
            out += [v[:, :kr] - c / 2, (g[:, kr:] * e).sum(-1)]
        k0 += kr + ks
    return torch.cat(out, 1)


def _at(st, t):
    """Points at axis coordinate t [B, K] on the columns of an Illinois search."""
    return st["base"] + t[..., None] * st["e"]


def _illinois_point(st):
    """Next Illinois (regula falsi) point in each bracket."""
    lo, hi, flo, fhi = st["lo"], st["hi"], st["flo"], st["fhi"]
    den = fhi - flo
    m = torch.where(
        den != 0, (lo * fhi - hi * flo) / torch.where(den != 0, den, 1), (lo + hi) / 2
    )
    return m.clamp(torch.minimum(lo, hi), torch.maximum(lo, hi))


def _illinois_update(st, m, fm):
    """Keep the half bracket with the sign change; halve the end that stayed twice in a row."""
    lo, hi, flo, fhi, side = st["lo"], st["hi"], st["flo"], st["fhi"], st["side"]
    go_right = (fm * flo) > 0  # root in [m, hi]
    lo, flo = torch.where(go_right, m, lo), torch.where(go_right, fm, flo)
    hi, fhi = torch.where(go_right, hi, m), torch.where(go_right, fhi, fm)
    fhi = torch.where(go_right & (side > 0), fhi / 2, fhi)
    flo = torch.where(~go_right & (side < 0), flo / 2, flo)
    side = go_right.to(lo.dtype) * 2 - 1
    st.update(lo=lo, hi=hi, flo=flo, fhi=fhi, side=side, m=m)


def _illinois_root(st, m, hi):
    """The root m where f changes sign on [lo, hi] (st from _bracket), else hi (no break)."""
    root = hi.reshape(hi.shape[0], -1).clone()
    root[:, st["idx"]] = torch.where(st["bracket"], m, root[:, st["idx"]])
    return root.reshape(hi.shape)


def _term1(a, b, c, s, nodes, weights, mask):
    """Sum of w at the nodes times their weights, with the graph to the params. One call per
    body on all nodes."""
    kinds = [k for k in ("gauss", "root") if nodes[k] is not None]
    if not kinds:
        return torch.zeros(1)  # nothing booked: no overlap
    dim = nodes[kinds[0]].shape[-1]
    pts = [
        nodes[k].reshape(1, -1, dim)
        if nodes[k].dim() == 3
        else nodes[k].reshape(nodes[k].shape[0], -1, dim)
        for k in kinds
    ]
    B = max(p.shape[0] for p in pts)
    flat = torch.cat([p.expand(B, -1, -1) for p in pts], 1)

    def cost_at(i, j):
        av, bv = a(flat[:, i:j]), b(flat[:, i:j])
        u, v = torch.relu(c / 2 - av), torch.relu(c / 2 - bv)
        return u * v / (s * torch.tanh((u + v) / s)).clamp_min(1e-30)

    # in chunks, each recomputed in backward: only one chunk's graph is alive at a time
    cost = torch.cat(
        run_chunked(cost_at, flat.shape[1], flat.device, checkpoint=True), -1
    )
    total = 0.0
    for k, part in zip(kinds, cost.split([p.shape[1] for p in pts], -1)):
        w, m = weights[k], mask[k]
        part = part.reshape(part.shape[0], *w.shape[-2:])
        total = total + ((part * w).sum(-1) * m).sum(-1)
    return total


# ---- term 2: per-cell depth (detached search) ----


def _radius(v):
    """Lipschitz distance of offsets v [..., D]: |v_x| (D = 3), |v_x| + |v_tau| for space-time offsets (D = 4: the
    moving field changes by at most L |d tau| along tau, see swept.py)."""
    space = v[..., :3].norm(dim=-1)
    return space if v.shape[-1] == 3 else space + v[..., 3:].abs().sum(-1)


def _depth_cells(a, b, c, cen, hs, mask, at_cen, L):
    """Minimize max(alpha, beta) over each booked cell (box), seeded at its centre. A cell is
    decided when the found min is <= 0 (overlap), a Lipschitz or curvature bound from the centre or the
    found point is > 0 (clear), or the found min is a touch (within rounding of 0, see _search_level). Undecided
    cells split into 2^D children, searched the same way, until all are decided or SPLIT_DEPTH is reached. Each
    level runs in chunks that fit the memory (the cells are independent). at_cen: the fields at the booked centres.
    Returns minimizers and multipliers (detached), cell volumes and masks, and split counts."""
    xs, lams, vols, masks, los, his = [], [], [], [], [], []
    steps, splits = 0, []
    start = at_cen
    for depth in range(SPLIT_DEPTH + 1):

        def level(i, j, cen=cen, hs=hs, mask=mask, start=start):
            at = None if start is None else tuple(t[:, i:j] for t in start)
            return _search_level(a, b, c, cen[i:j], hs[i:j], mask[:, i:j], at, L)

        parts = run_chunked(level, cen.shape[0], cen.device)
        x, lam, undecided = _cat_parts([p[:3] for p in parts])
        steps = max([steps] + [p[3] for p in parts])
        xs.append(x), lams.append(lam), masks.append(mask)
        los.append(cen - hs), his.append(cen + hs)
        vols.append((2 * hs).prod(-1))
        split = undecided.any(0)
        if not bool(split.any()):
            break
        splits.append(int(split.sum()))
        if depth == SPLIT_DEPTH:
            break
        children = 2 ** cen.shape[-1]
        _check_level(
            children * splits[-1],
            mask.shape[0],
            cen,
            f"the depth search's split level {depth + 1}",
        )
        dim = cen.shape[-1]
        cen, hs = cen[split], hs[split] / 2
        cen = (
            cen[:, None, :] + _octant_signs(cen.dtype, cen.device, dim) * hs[:, None, :]
        ).reshape(-1, dim)
        hs = hs[:, None, :].expand(-1, children, dim).reshape(-1, dim)
        mask = (
            undecided[:, split][:, :, None]
            .expand(-1, -1, children)
            .reshape(mask.shape[0], -1)
        )
        start = None
    return {
        "x": torch.cat(xs, 1),
        "lam": torch.cat(lams, 1),
        "vol": torch.cat(vols),
        "mask": torch.cat(masks, 1),
        "lo": torch.cat(los),
        "hi": torch.cat(his),
        "steps": steps,
        "splits": splits,
    }


def _search_level(a, b, c, cen, hs, mask, start, L):
    """Search the cells (centres and half sizes [M, D], masks [B, M]) of one level and decide them. start: the fields
    at the centres, None to evaluate them. Returns x [B, M, D], lam [B, M], undecided [B, M] and the step count."""
    if start is None:
        start = _fields(a, b, c, cen[None])
    x, lam, steps, at_x = _deepest(cen, cen - hs, cen + hs, a, b, c, start)
    with torch.no_grad():
        fx = torch.maximum(at_x[0], at_x[2])  # max(alpha, beta) at x
        fc = torch.maximum(start[0], start[2])  # and at the centre
        corner = (x - cen).abs() + hs  # farthest box corner from x
        far = corner.norm(dim=-1)
        clear = (fc - L * _radius(hs) > 0) | (fx - L * _radius(corner) > 0)
        # A found point with max > 0 decides nothing, however close to 0: the search can
        # stall on the rim of an overlap (a box vertex in a face). Such cells need a bound;
        # the bound may undershoot 0 by field rounding (touch) and still count as clear.
        touch = 64 * torch.finfo(x.dtype).eps * (1 + x.abs().amax(-1))
        undecided = mask & (fx > 0) & ~clear
        restart = None
        if bool(undecided.any()):
            lb, corner_max = _curvature_clear(a, b, c, x, at_x, cen, hs, far)
            low = corner_max.amin(-1)  # lowest max(alpha, beta) at the cell corners
            undecided = undecided & ~(lb > -touch)
            # a corner lower than the found point: the search stalled (on the rim of an overlap, or on a kink
            # of one field) and starts again from that corner
            restart = undecided & (low < fx)
    if restart is not None and bool(restart.any()):
        x, lam, n, at_x = _restart(a, b, c, x, lam, at_x, cen, hs, restart, corner_max)
        steps = max(steps, n)
    if restart is not None:
        with torch.no_grad():
            fx = torch.maximum(at_x[0], at_x[2])
            # a found max within rounding of 0 is a touch (coincident faces, where curvature keeps any bound
            # below -touch at every cell size), unless a corner of the cell is inside both bodies
            touching = (fx <= touch) & (low >= -touch)
            undecided = undecided & ~touching & ~(fx <= 0)
    return x, lam, undecided, steps


def _restart(a, b, c, x, lam, at_x, cen, hs, again, corner_max):
    """Search the cells again (again [B, M]: a corner is lower than the found point), each design from the
    cell corner where max(alpha, beta) is lowest (corner_max [B, M, 2^D]). The search only accepts decreases, so the
    new point is at most that corner's value. Returns x, lam, the step count and the fields at x, with those
    entries replaced."""
    idx = again.any(0).nonzero()[:, 0]
    dim = cen.shape[-1]
    corners = (
        cen[idx, None, :] + _octant_signs(cen.dtype, cen.device, dim) * hs[idx, None, :]
    )
    best = corner_max[:, idx].argmin(-1)  # [B, k]
    Bn, k = best.shape
    seeds = (
        corners[None]
        .expand(Bn, -1, -1, -1)
        .gather(2, best[..., None, None].expand(Bn, k, 1, dim))[:, :, 0]
    )
    start = _fields(a, b, c, seeds)
    x2, lam2, n, at2 = _deepest(
        seeds, cen[idx] - hs[idx], cen[idx] + hs[idx], a, b, c, start
    )
    take = again[:, idx]
    x, lam = x.clone(), lam.clone()
    x[:, idx] = torch.where(take[..., None], x2, x[:, idx])
    lam[:, idx] = torch.where(take, lam2, lam[:, idx])
    fields = []
    for old, new in zip(at_x, at2):
        old = old.clone()
        sel = take if new.dim() == take.dim() else take[..., None]
        old[:, idx] = torch.where(sel, new, old[:, idx])
        fields.append(old)
    return x, lam, n, tuple(fields)


def _curvature_clear(a, b, c, x, at_x, cen, hs, far):
    """Lower bound of max(alpha, beta) over the cell from the search point x: each field f >= its tangent plane at x
    minus K/2 |y - x|^2, K = CURV_SAFETY * the smallest K of that field for which that holds at the 8 cell corners (0 for a convex
    field, > 0 at concave kinks: CSG unions, holes). Sampled, NOT a rigorous bound. The min over
    the box of the max of the two tangent planes is the max over lam of its dual, concave and
    piecewise linear in lam. at_x: the fields at x (_fields). Returns the bound [B, M] and max(alpha, beta) at the
    cell corners [B, M, 2^D]."""
    fa, ga, fb, gb = at_x
    dim = cen.shape[-1]
    corners = (
        cen[:, None, :] + _octant_signs(cen.dtype, cen.device, dim) * hs[:, None, :]
    )  # [M, 2^D, D]
    Bn, M = fa.shape
    with torch.no_grad():
        flat = corners[None].expand(Bn, -1, -1, -1).reshape(Bn, -1, dim)
        fac, fbc = (
            (a(flat) - c / 2).reshape(-1, M, 2**dim),
            (b(flat) - c / 2).reshape(-1, M, 2**dim),
        )
    step = corners[None] - x[:, :, None, :]  # [B, M, 2^D, D]
    dist2 = (step * step).sum(-1).clamp_min(torch.finfo(x.dtype).tiny)
    below_a = (
        fa[..., None] + (ga[:, :, None] * step).sum(-1) - fac
    )  # tangent minus value
    below_b = fb[..., None] + (gb[:, :, None] * step).sum(-1) - fbc
    noise = (
        64 * torch.finfo(x.dtype).eps * (1 + torch.maximum(fac.abs(), fbc.abs()))
    )  # rounding, not curvature
    # one K per field: a field that is convex in the cell (K = 0) keeps its exact tangent bound, whatever the
    # other field's curvature (a box face flush with a cell face against a curved body: one shared K never lets
    # the cell clear, and the search splits it without end)
    Ka = (2 * (below_a - noise).clamp_min(0) / dist2).amax(-1)
    Kb = (2 * (below_b - noise).clamp_min(0) / dist2).amax(-1)
    lo, hi = cen - hs, cen + hs
    dg = ga - gb
    lam = (
        (-gb / dg).nan_to_num(0.0, 0.0, 0.0).clamp(0, 1)
    )  # where a gradient component flips
    lam = torch.cat(
        [torch.zeros_like(fa)[..., None], torch.ones_like(fa)[..., None], lam], -1
    )
    g = gb[..., None, :] + lam[..., None] * dg[..., None, :]  # [B, M, 2 + D, D]
    lin = torch.where(
        g > 0, g * (lo - x)[..., None, :], g * (hi - x)[..., None, :]
    ).sum(-1)
    # the dual stays piecewise linear in lam (the curvature term is linear in lam): its max is at 0, 1 or a flip
    K = Kb[..., None] + lam * (Ka - Kb)[..., None]
    lb = (
        fb[..., None]
        + lam * (fa - fb)[..., None]
        + lin
        - CURV_SAFETY * K / 2 * far[..., None] ** 2
    )
    return lb.amax(-1), torch.maximum(fac, fbc)


def _deepest(x0, lo, hi, a, b, c, start):
    """Batched min over boxes [lo, hi] of max(alpha, beta), from the points x0 [M, D] (or [B, M, D]) with the
    fields there (start, from _fields). Prox-linear steps: minimize max(linearized alpha,
    linearized beta) + |y - x|^2 / (2 mu) over the box, through its 1D dual in lam, accept on
    decrease, grow or shrink mu. Each step evaluates the fields only at the live cells (a
    predicted decrease); every RETIRE_EVERY steps the live cells proven clear stop (_retire). Stops
    when no cell is live. Returns x [B, M, 3], lam [B, M], the number of steps and the fields at x."""
    eps = torch.finfo(x0.dtype).eps
    with torch.no_grad():
        fa, ga, fb, gb = start
        Bn = fa.shape[0]
        lo, hi = lo[None], hi[None]
        size = (hi - lo).norm(dim=-1) / 2  # [1, M]
        tol = 64 * eps * size
        st = {
            "x": (x0[None] if x0.dim() == 2 else x0).expand(Bn, -1, -1).clone(),
            "fa": fa,
            "ga": ga,
            "fb": fb,
            "gb": gb,
            "mu": size.expand(Bn, -1).clone(),
        }
        if x0.shape[-1] == 4:  # space-time: tau gets its own prox step (see _live_step)
            st["mu"] = st["mu"][..., None].expand(-1, -1, 4).clone()
            _, _, hb = value_and_grad(b, st["x"], tau_curvature=True)
            st["hb"] = hb.expand_as(fb).clone()
        st["retired"] = torch.zeros(x0.shape[-2], dtype=torch.bool, device=x0.device)
        step, check = 0, RETIRE_FROM
        while step < SOLVE_STEPS:
            plan = _plan(st, lo, hi, tol)
            evals = plan["live"].nonzero()[:, 0]  # the one host read of this step
            if step >= check and evals.numel() > 0:
                check = step + RETIRE_EVERY
                if _retire(st, plan, evals, a, b, c, lo, hi):
                    evals = plan["live"].nonzero()[:, 0]
            if evals.numel() == 0:
                break
            st = _live_step(st, plan, evals, a, b, c, tol)
            step += 1
        x, mu = st["x"], st["mu"]
        fa, ga, fb, gb = st["fa"], st["ga"], st["fb"], st["gb"]
        lam, _ = _prox(x, fa, ga, fb, gb, mu, lo, hi)
        # a retired cell has no depth: its envelope is the larger field (m = max > 0, d = 0)
        lam = torch.where(st["retired"], (fa >= fb).to(lam.dtype), lam)
    steps = min(step + 1, SOLVE_STEPS)
    return x, lam, steps, (fa, ga, fb, gb)


def _retire(st, plan, evals, a, b, c, lo, hi):
    """Stop the live cells whose min of max(alpha, beta) is proven > 0 from the current point
    (the bound _curvature_clear uses for the clear decision): they have no depth, so searching
    on changes nothing in term2. One field call on their corners. Updates st["retired"] and
    plan["live"]; returns whether any cell retired."""
    pos = (plan["F"][:, evals] > 0).all(0)
    idx = evals[pos]
    if idx.numel() == 0:
        return False
    x = st["x"][:, idx]
    at_x = tuple(st[k][:, idx] for k in ("fa", "ga", "fb", "gb"))
    cen, hs = (lo[0, idx] + hi[0, idx]) / 2, (hi[0, idx] - lo[0, idx]) / 2
    far = ((x - cen).abs() + hs).norm(dim=-1)
    lb, _ = _curvature_clear(a, b, c, x, at_x, cen, hs, far)
    done = idx[(lb > 0).all(0)]
    if done.numel() == 0:
        return False
    st["retired"] = st["retired"].clone()
    st["retired"][done] = True
    plan["live"] = plan["live"] & ~st["retired"]
    return True


def _plan(st, lo, hi, tol):
    """The next trial point y of every cell, its predicted decrease and the live cells [M]."""
    x, fa, ga, fb, gb, mu = (st[k] for k in ("x", "fa", "ga", "fb", "gb", "mu"))
    F = torch.maximum(fa, fb)
    lam, y = _prox(x, fa, ga, fb, gb, mu, lo, hi)
    d = y - x
    pred = F - torch.maximum(fa + (ga * d).sum(-1), fb + (gb * d).sum(-1))
    live = (pred > tol).any(0) & ~st["retired"]
    return {"F": F, "y": y, "pred": pred, "live": live, "lam": lam}


def _live_step(st, plan, evals, a, b, c, tol):
    """One prox-linear step: fields at the trial points of the cells evals only, accept on enough decrease, then
    grow (accepted) or shrink mu. Returns the new state."""
    st = dict(st)
    F, y, pred = plan["F"], plan["y"], plan["pred"]
    fa, ga, fb, gb, x, mu = (st[k] for k in ("fa", "ga", "fb", "gb", "x", "mu"))
    fa2, fb2, ga2, gb2 = fa.clone(), fb.clone(), ga.clone(), gb.clone()
    if "hb" in st:  # space-time, exact tau curvature of beta at the trial points
        hb2 = st["hb"].clone()
        fa_, ga_ = value_and_grad(a, y[:, evals])
        fb_, gb_, hb_ = value_and_grad(b, y[:, evals], tau_curvature=True)
        fa_, fb_, ga_, gb_ = _bcast(fa_ - c / 2, fb_ - c / 2, ga_, gb_)
        fa2[:, evals], ga2[:, evals], fb2[:, evals], gb2[:, evals] = fa_, ga_, fb_, gb_
        hb2[:, evals] = hb_.expand_as(fb_)
    else:
        fa2[:, evals], ga2[:, evals], fb2[:, evals], gb2[:, evals] = _fields(
            a, b, c, y[:, evals]
        )
    ok = (F - torch.maximum(fa2, fb2) >= 0.1 * pred) & (pred > tol)
    size = tol / (64 * torch.finfo(tol.dtype).eps)
    st["x"] = torch.where(ok[..., None], y, x)
    st["fa"], st["fb"] = torch.where(ok, fa2, fa), torch.where(ok, fb2, fb)
    st["ga"] = torch.where(ok[..., None], ga2, ga)
    st["gb"] = torch.where(ok[..., None], gb2, gb)
    if "hb" in st:  # space-time, Newton step in tau from the exact curvature
        st["hb"] = torch.where(ok, hb2, st["hb"])
        st["mu"] = _newton_tau_mu(mu, ok, st["hb"], plan["lam"], size)
    else:
        st["mu"] = torch.where(ok, (mu * 2).clamp(max=1e12 * size), mu / 4)
    return st


def _newton_tau_mu(mu, ok, curvature, lam, size):
    """Prox steps of a space-time search with the exact curvature h of beta along tau at the current point: space as
    the static search (x2 on accept, /4 on reject); tau, on accept, the Newton step 1 / ((1 - lam) h) of the model
    (lam: alpha's weight in the last step), x2 as space where h <= 0."""
    grow = (mu * 2).clamp(max=(1e12 * size)[..., None])
    weight = 1 - lam
    curved = (curvature > 0) & (weight > 0)
    newton = 1 / torch.where(curved, curvature * weight, 1.0)
    tau = torch.where(curved, newton.clamp(max=1e12 * size), grow[..., 3])
    grow = torch.cat([grow[..., :3], tau[..., None]], -1)
    return torch.where(ok[..., None], grow, mu / 4)


def _bcast(fa, fb, ga, gb):
    fa, fb = torch.broadcast_tensors(fa, fb)
    ga, gb = torch.broadcast_tensors(ga, gb)
    return fa, fb, ga, gb


def _prox(x, fa, ga, fb, gb, mu, lo, hi):
    """argmin over the box of max(fa + ga.d, fb + gb.d) + sum d_k^2 / (2 mu_k), through its dual in
    lam: y(lam) = clip(x - mu (gb + lam (ga - gb))), and the dual slope l_a(y) - l_b(y) is
    decreasing and piecewise linear in lam, kinked where a coordinate hits the box. Evaluate
    it at 0, 1 and those (at most 2D) kinks, then interpolate on the piece where it crosses 0.
    mu: [...] (one step for all coordinates) or [..., D] (one per coordinate)."""
    dg = ga - gb
    lo, hi = lo.expand_as(x), hi.expand_as(x)
    mu = mu[..., None] if mu.dim() < x.dim() else mu  # [..., 1] or [..., D]

    def y_of(lam):  # lam [..., K] -> y [..., K, D]
        free = x[..., None, :] - mu[..., None, :] * (
            gb[..., None, :] + lam[..., None] * dg[..., None, :]
        )
        return torch.minimum(torch.maximum(free, lo[..., None, :]), hi[..., None, :])

    def slope(y):
        d = y - x[..., None, :]
        return fa[..., None] - fb[..., None] + (dg[..., None, :] * d).sum(-1)

    step = mu * dg  # free y_k = x_k - mu gb_k - lam step_k
    edge = torch.cat([(x - mu * gb - lo) / step, (x - mu * gb - hi) / step], -1)
    edge = edge.nan_to_num(2.0, 2.0, 2.0).clamp(0, 1)
    lam = torch.cat(
        [torch.zeros_like(fa)[..., None], torch.ones_like(fa)[..., None], edge], -1
    )
    lam = lam.sort(-1).values  # [..., 2 + 2D]
    count = lam.shape[-1]
    s = slope(y_of(lam))
    pos = (s > 0).sum(-1, keepdim=True)  # s decreasing: the first pos entries are > 0
    i = (pos - 1).clamp(0, count - 2)
    l0, l1 = lam.gather(-1, i), lam.gather(-1, i + 1)
    s0, s1 = s.gather(-1, i), s.gather(-1, i + 1)
    t = (s0 / (s0 - s1)).nan_to_num(0.5).clamp(0, 1)
    best = (l0 + t * (l1 - l0))[..., 0]
    best = torch.where(pos[..., 0] == 0, 0.0, best)  # slope <= 0 everywhere: lam = 0
    best = torch.where(pos[..., 0] == count, 1.0, best).to(
        fa.dtype
    )  # slope > 0 everywhere: lam = 1
    return best, y_of(best[..., None])[..., 0, :]


# ---- term 2 slope (envelope theorem at the detached minimizers) ----


def off_kink(f, x):
    """f(x) in value, with the param slope of f read a hair off x (see _hair). One call of f."""
    n = x.shape[-2]
    both = f(torch.cat([x, x + _hair(x)], -2))
    fh = both[..., n:]
    return fh + (both[..., :n] - fh).detach()


@functools.cache
def _kink_dirs(dtype, device):
    """8 unit directions: the diagonals of a fixed generic (non-dyadic) frame. Cached per (dtype, device)."""
    q, _ = torch.linalg.qr(torch.tensor(KINK_FRAME, dtype=torch.float64, device="cpu"))
    signs = _octant_signs(torch.float64, None)  # [8, 3] of +-1
    return (signs @ q.T / math.sqrt(3)).to(dtype=dtype, device=device)


def _kink_samples(x):
    """Points [B, N, K, D] a few hairs off x [B, N, D], one per direction of _kink_dirs (spatial: a kink in time is
    the image of a spatial kink of the moving body)."""
    eps = torch.finfo(x.dtype).eps
    reach = KINK_HAIRS * HAIR_ULPS * eps * (1 + x.abs().amax(-1, keepdim=True))
    dirs = _kink_dirs(x.dtype, x.device)
    if x.shape[-1] > 3:
        dirs = torch.cat([dirs, dirs.new_zeros(dirs.shape[0], x.shape[-1] - 3)], -1)
    return x[..., None, :] + reach[..., None] * dirs


@functools.cache
def _subsets(p, device, dim=3):
    """All subsets of size 1..min(D + 1, p) of range(p), as slot indices [M, D + 1] (unused slots 0)
    and a use mask [M, D + 1]; by size, then lexicographic. Cached per (p, device, dim)."""
    size = dim + 1
    rows = [
        c
        for k in range(1, min(size, p) + 1)
        for c in itertools.combinations(range(p), k)
    ]
    idx = torch.tensor([list(c) + [0] * (size - len(c)) for c in rows], device=device)
    use = torch.tensor([[k < len(c) for k in range(size)] for c in rows], device=device)
    drop = torch.tensor(
        list(itertools.product([False, True], repeat=dim)), device=device
    )
    return idx, use, drop  # drop [2^D, D]: box coordinates absorbed


def _kink_weights(ga, gb, act_a, act_b, at_lo, at_hi):
    """Multipliers at a minimizer on a kink, exactly. ga, gb [B, N, K, D]: slopes of alpha and
    beta at the K samples around x; act_a, act_b [B, N]: the bodies active at x. The pieces are
    the distinct sampled slopes of the active bodies (samples within KINK_TOL of an earlier
    one are the same piece). Returns wa, wb [B, N, K] in one simplex (sum wa + sum wb = 1) with
    sum w g the min-norm point of the box residual over the convex hull of the pieces (on a
    box face only the outward component may remain). By Caratheodory the minimizer lies on a
    face of at most D + 1 pieces: every subset of <= D + 1 pieces and every set of box coordinates
    absorbed by the normal cone gives one equality-constrained min-norm point (a (D + 2)^2 solve);
    the feasible candidate with the smallest true residual wins (ties: the smallest subset)."""
    Bn, N, K, dim = ga.shape
    size, drops = dim + 1, 2**dim  # piece slots per subset, box-drop patterns
    v = torch.cat([ga, gb], -2).reshape(-1, 2 * K, dim)  # [C, 2K, D]
    act = torch.cat(
        [act_a[..., None].expand(Bn, N, K), act_b[..., None].expand(Bn, N, K)], -1
    ).reshape(-1, 2 * K)
    lo, hi = (
        at_lo.expand(Bn, N, dim).reshape(-1, dim),
        at_hi.expand(Bn, N, dim).reshape(-1, dim),
    )
    C, dt = v.shape[0], v.dtype
    scale = v.norm(dim=-1).amax(-1).clamp_min(torch.finfo(dt).tiny)
    same = (v[:, :, None] - v[:, None]).norm(dim=-1) <= KINK_TOL * scale[:, None, None]
    earlier = torch.ones(2 * K, 2 * K, dtype=torch.bool, device=v.device).tril(-1)
    # first sample of each piece
    rep = act & ~(same & act[:, None, :] & earlier).any(-1)
    order = torch.argsort((~rep).to(torch.int8), dim=-1, stable=True)
    p = int(rep.sum(-1).max())
    slots = order[:, :p]  # [C, p] sample index of each piece (reps first)
    valid = rep.gather(-1, slots)
    vp = v.gather(1, slots[..., None].expand(C, p, dim))
    idx, use, drop = _subsets(p, v.device, dim)  # [M, D + 1], [M, D + 1], [2^D, D]
    M = idx.shape[0]
    ok = (valid[:, idx] | ~use).all(-1)  # [C, M] subsets of real pieces
    cons = lo | hi
    ok_d = (~drop[None] | cons[:, None]).all(
        -1
    )  # [C, 2^D] only box coordinates may drop
    V = vp[:, idx] * use[..., None]  # [C, M, D + 1, D]
    good = ok[:, :, None] & ok_d[:, None, :]  # [C, M, 2^D]
    ci, mi, di = good.nonzero().unbind(-1)  # solve only the real candidates
    Vd = V[ci, mi] * (~drop[di])[:, None, :]  # [G, D + 1, D]
    u = use[mi].to(dt)  # [G, D + 1]
    A = torch.zeros(ci.shape[0], size + 1, size + 1, dtype=dt, device=v.device)
    A[:, :size, :size] = Vd @ Vd.transpose(-1, -2) * (u[:, :, None] * u[:, None, :])
    A[:, :size, :size] += torch.diag_embed(1 - u)
    A[:, size, :size], A[:, :size, size] = u, u
    wg = torch.linalg.pinv(A)[..., :size, size]  # solution for rhs e_(D + 2)
    feas = (wg >= -64 * torch.finfo(dt).eps).all(-1)
    wg = wg.clamp_min(0) * u
    wg = wg / wg.sum(-1, keepdim=True).clamp_min(torch.finfo(dt).tiny)
    r = (wg[..., None] * V[ci, mi]).sum(-2)  # [G, D]
    r = torch.where(lo[ci], r.clamp(max=0), r)
    r = torch.where(hi[ci], r.clamp(min=0), r)
    w = torch.zeros(C, M, drops, size, dtype=dt, device=v.device)
    w[ci, mi, di] = wg
    obj = torch.full((C, M, drops), torch.inf, dtype=dt, device=v.device)
    obj[ci, mi, di] = torch.where(feas, r.square().sum(-1), torch.inf)
    obj = obj.reshape(C, M * drops)
    best = obj.argmin(-1)
    wb_ = w.reshape(C, M * drops, size).gather(
        1, best[:, None, None].expand(C, 1, size)
    )[:, 0]
    sub = idx[best // drops]  # [C, D + 1] piece slots
    W = torch.zeros(C, 2 * K, dtype=dt, device=v.device)
    W.scatter_add_(1, slots.gather(1, sub), wb_)
    W = W.reshape(Bn, N, 2 * K)
    return W[..., :K], W[..., K:]


def _two_piece(ga, gb, at_lo, at_hi):
    """Multiplier w of alpha for two smooth pieces: argmin over w in [0, 1] of the norm of the
    box residual of w ga + (1 - w) gb (ga, gb [..., 3]), in closed form. Each coordinate is
    linear in w and clamped at 0 on a box face, so the squared norm is a quadratic on each of
    the (at most 4) intervals between 0, 1 and the coordinates' zero crossings."""
    dg = ga - gb
    cons = at_lo | at_hi
    cross = torch.where(cons & (dg != 0), -gb / torch.where(dg != 0, dg, 1), 1.0)
    pts = torch.cat([torch.zeros_like(cross[..., :1]), cross.clamp(0, 1)], -1)
    pts = torch.cat([pts, torch.ones_like(pts[..., :1])], -1)
    pts = pts.sort(-1).values  # [..., 5]
    p0, p1 = pts[..., :-1], pts[..., 1:]  # 4 intervals

    def residual(w):  # w [..., J] -> [..., J, 3]
        r = gb[..., None, :] + w[..., None] * dg[..., None, :]
        r = torch.where(at_lo[..., None, :], r.clamp(max=0), r)
        return torch.where(at_hi[..., None, :], r.clamp(min=0), r)

    r_mid = gb[..., None, :] + ((p0 + p1) / 2)[..., None] * dg[..., None, :]
    free = ~((at_lo[..., None, :] & (r_mid > 0)) | (at_hi[..., None, :] & (r_mid < 0)))
    gf, df = gb[..., None, :] * free, dg[..., None, :] * free
    den = (df * df).sum(-1)
    w = -(gf * df).sum(-1) / torch.where(den > 0, den, 1)
    w = torch.where(den > 0, w, p0)
    w = torch.minimum(torch.maximum(w, p0), p1)
    phi = residual(w).square().sum(-1)
    best = phi.argmin(-1, keepdim=True)
    return w.gather(-1, best)[..., 0]


def _kink_envelope(a, b, c, x, lo, hi, m, mask, av, bv):
    """The cell min m [B, N] (value kept, bitwise) with its param slope from the KKT
    multipliers at x. Active bodies from the values at x (alpha - beta within 64 ulps). Then
    per depth cell: one active smooth body -> its hair slope (no QP); two active smooth
    bodies -> closed-form two-piece multiplier (_two_piece); an active body with a kink
    (sampled slopes disagree by > KINK_TOL) -> min-norm QP over the pieces met at the
    samples around x (_kink_weights, exact)."""
    if x.shape[1] == 0:
        return m
    eps = torch.finfo(x.dtype).eps
    tol_act = 64 * eps * (1 + x.detach().abs().amax(-1))
    with torch.no_grad():
        gap = (av - bv).detach()
        act_a, act_b = gap >= -tol_act, gap <= tol_act
        q = _kink_samples(x)  # [B, N, K, D]
        Bn, N, K, dim = q.shape
        _, ga = value_and_grad(a, q.reshape(Bn, -1, dim), hair=False)
        _, gb = value_and_grad(b, q.reshape(Bn, -1, dim), hair=False)
        ga, gb = torch.broadcast_tensors(ga, gb)
        ga, gb = ga.reshape(-1, N, K, dim), gb.reshape(-1, N, K, dim)

        # largest slope change between samples, relative to the slope size
        def spread(g):
            dev = (g - g.mean(-2, keepdim=True)).norm(dim=-1).amax(-1)
            return dev / g.norm(dim=-1).amax(-1).clamp_min(torch.finfo(g.dtype).tiny)

        depth = mask & (m < 0)
        kinked = depth & (
            (act_a & (spread(ga) > KINK_TOL)) | (act_b & (spread(gb) > KINK_TOL))
        )
        at_lo, at_hi = x <= lo, x >= hi
        w2 = _two_piece(ga.mean(-2), gb.mean(-2), at_lo, at_hi)
        w = torch.where(act_a & act_b, w2, act_a.to(x.dtype))
    s = w * av + (1 - w) * bv  # smooth cells: multiplier times hair slope
    m = torch.where(depth, m.detach() + (s - s.detach()), m)
    idx = kinked.any(0).nonzero()[:, 0]
    if idx.numel() == 0:
        return m
    with torch.no_grad():
        wa, wb = _kink_weights(
            ga[:, idx],
            gb[:, idx],
            act_a[:, idx],
            act_b[:, idx],
            at_lo[:, idx],
            at_hi[:, idx],
        )
    qs = q[:, idx].reshape(Bn, -1, dim)
    n = idx.shape[0]
    av_k, bv_k = (a(qs) - c / 2).reshape(-1, n, K), (b(qs) - c / 2).reshape(-1, n, K)
    mk = (wa * av_k).sum(-1) + (wb * bv_k).sum(-1)
    mk = torch.where(kinked[:, idx], m[:, idx].detach() + (mk - mk.detach()), m[:, idx])
    m = m.clone()
    m[:, idx] = mk
    return m


def _dbar(a, b, c, seeds):
    """Depth-weighted mean cell depth sum(v d^2) / sum(v d), with the envelope slope. Returns it [B] and the cell
    depths d [B, M]."""
    x, lam, vol, mask = seeds["x"], seeds["lam"], seeds["vol"], seeds["mask"]
    lo, hi = seeds["lo"], seeds["hi"]

    def cell_min(i, j):
        xc, lc = x[:, i:j], lam[:, i:j]
        av, bv = off_kink(a, xc) - c / 2, off_kink(b, xc) - c / 2
        m = lc * av + (1 - lc) * bv
        return _kink_envelope(a, b, c, xc, lo[i:j], hi[i:j], m, mask[:, i:j], av, bv)

    # in chunks, each recomputed in backward: only one chunk's graph is alive at a time
    m = torch.cat(run_chunked(cell_min, x.shape[1], x.device, checkpoint=True), 1)
    d = torch.relu(-m) * mask
    num = (vol * d * d).sum(-1)
    den = (vol * d).sum(-1)
    return torch.where(
        den > 0, num / torch.where(den > 0, den, 1), torch.zeros_like(den)
    ), d
