"""Multi-surface aero assembly: solve several wings as one coupled system.

A wing built by ``cst_wing`` / ``trapezoidal_cst_wing`` carries its section
sampler on the Shape, but a CSG ``union`` of wings drops it. To analyse a whole
aircraft (a main wing plus a tail, or the two halves of a mirrored wing) with the
mutual induction between surfaces, this module gathers the individual wing Shapes,
panelizes/section-izes each one, concatenates the per-element arrays along the
panel axis, and runs a single AIC solve. This mirrors AeroSandbox, whose VLM and
lifting line both loop over ``airplane.wings`` and concatenate panels into one
system.

The surfaces can be passed explicitly as a list/dict of Shapes, or a whole
``CADProgram`` can be handed in and every wing-bearing export is collected
automatically (the safe default: you cannot forget a surface). Reference
quantities default to the largest-planform surface (the "main" wing) and can be
overridden.
"""

import itertools
import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from .aerosandbox.aerodynamics.aero_3D.vortex_lattice_method import (
    _DEFAULT_CORE_RADIUS,
    _RHO_SEA_LEVEL,
    _as_batched,
    _geometry_to_body,
    _geometry_to_wind,
    _panel_geometry,
    panelize,
    solve_panels,
)
from .lifting_line import (
    _sectionize,
    solve_sections_linear,
    solve_sections_nonlinear,
)
from .wing import camber_grid

_VLM_KEYS = (
    "normals",
    "collocation",
    "left_vortex",
    "right_vortex",
    "vortex_centers",
    "bound_legs",
    "areas",
)
_LL_KEYS = (
    "normals",
    "left_vortex",
    "right_vortex",
    "vortex_centers",
    "bound_legs",
    "areas",
    "chord_vectors",
    "chords",
)
_KULFAN_KEYS = (
    "upper_weights",
    "lower_weights",
    "leading_edge_weight",
    "TE_thickness",
)

# Two exported wings whose span edges meet within this distance (model units, so
# ~1 cm) are treated as spanwise-contiguous segments of ONE lifting surface and
# stitched into a single continuous lattice. Loose on purpose: section breaks are
# meant to abut exactly (the BWB junctions match to ~1e-4), and a genuinely
# separate surface (a tail) sits orders of magnitude further away.
_STITCH_TOL = 1e-2

# Convert a per-degree finite-difference slope to a per-radian derivative, to
# match AeroSandbox's `run_with_stability_derivatives` (which scales by
# numpy.degrees(1)).
_RAD2DEG = 180.0 / math.pi

# Coefficients differenced to form the stability derivatives (body/wind axes,
# matching AeroSandbox's numerator set).
_STAB_COEFFS = ("CL", "CD", "CY", "Cl", "Cm", "Cn")


def collect_wing_shapes(prog) -> dict[str, "object"]:
    """Gather every wing-bearing Shape from a built CADProgram.

    Builds the program if needed, then returns the exported shapes that carry a
    ``_sample_sections`` sampler (i.e., those from cst_wing /
    trapezoidal_cst_wing). A ``union`` export used only for meshing is skipped
    because it does not carry the sampler.

    Args:
        prog: a CADProgram (or any object exposing ``_shapes`` / ``_shape``).

    Returns:
        Ordered dict of {export name: Shape} for the wing surfaces.

    Raises:
        ValueError: if no wing-bearing shape is found (export each wing as a
            multi-body output so it is reachable here).
    """
    build = getattr(prog, "_build_shapes", None)
    if callable(build):
        build()
    registry: dict[str, object] = {}
    shapes = getattr(prog, "_shapes", None)
    if shapes:
        registry = dict(shapes)
    else:
        single = getattr(prog, "_shape", None)
        if single is not None:
            registry = {getattr(prog, "config", {}).get("output", "output"): single}
    wings = {n: s for n, s in registry.items() if hasattr(s, "_sample_sections")}
    if not wings:
        raise ValueError(
            "No wing-bearing shapes found in the program. Declare each "
            "cst_wing / trapezoidal_cst_wing as a multi-body output so the "
            "assembly can reach it (a union output drops the section sampler)."
        )
    return wings


def _normalize_source(source) -> tuple[list[str], list]:
    """Resolve the surface source into (names, shapes).

    Accepts a list/tuple of Shapes, a {name: Shape} dict, or a CADProgram (whose
    wing exports are auto-collected).
    """
    if isinstance(source, dict):
        return list(source.keys()), list(source.values())
    if isinstance(source, (list, tuple)):
        shapes = list(source)
        names = [f"surface_{i}" for i in range(len(shapes))]
        return names, shapes
    wings = collect_wing_shapes(source)
    return list(wings.keys()), list(wings.values())


def _reflect_grid(grid: Tensor) -> Tensor:
    """Mirror a corner grid across the XZ plane, AeroSandbox-style.

    Negates y and reverses the span order. The span reversal restores the panel
    winding (left/right swap) so the diagonal-cross normals keep the same sign as
    the original half -- without it the mirrored circulations would solve with the
    opposite sign and cancel the lift.
    """
    g = grid.clone()
    g[..., 1] = -g[..., 1]
    return g.flip(dims=(1,))


def _reflect_sections(d: dict) -> dict:
    """Mirror a lifting-line section dict across the XZ plane.

    Rebuilds the geometry from the reflected grid (so normals/positions are
    correct) and reverses the section airfoil weights to track the span reversal
    (matters when the airfoil varies along the span).
    """
    grid_m = _reflect_grid(d["grid"])
    geom = _panel_geometry(grid_m)
    fl = grid_m[:, :-1, 0, :]
    bl = grid_m[:, :-1, 1, :]
    fr = grid_m[:, 1:, 0, :]
    br = grid_m[:, 1:, 1, :]
    chord_vectors = 0.5 * (bl + br) - 0.5 * (fl + fr)
    return {
        "grid": grid_m,
        "normals": geom["normals"],
        "left_vortex": geom["left_vortex"],
        "right_vortex": geom["right_vortex"],
        "vortex_centers": geom["vortex_centers"],
        "bound_legs": geom["bound_legs"],
        "areas": geom["areas"],
        "chord_vectors": chord_vectors,
        "chords": chord_vectors.norm(dim=-1),
        "kulfan": {k: v.flip(dims=(1,)) for k, v in d["kulfan"].items()},
    }


def _ll_dict_from_grid(grid: Tensor, kulfan: dict) -> dict:
    """Build a lifting-line section dict from a (merged) corner grid + weights.

    Mirrors the geometric half of :func:`_sectionize` (normals, vortices, chords
    from ``_panel_geometry``) but takes the per-panel airfoil ``kulfan`` weights
    ready-made — used when several contiguous sections have been concatenated
    into one continuous grid, so the geometry is rederived continuously while the
    weights are carried through from each segment.
    """
    geom = _panel_geometry(grid)
    fl = grid[:, :-1, 0, :]
    bl = grid[:, :-1, 1, :]
    fr = grid[:, 1:, 0, :]
    br = grid[:, 1:, 1, :]
    chord_vectors = 0.5 * (bl + br) - 0.5 * (fl + fr)
    return {
        "grid": grid,
        "normals": geom["normals"],
        "left_vortex": geom["left_vortex"],
        "right_vortex": geom["right_vortex"],
        "vortex_centers": geom["vortex_centers"],
        "bound_legs": geom["bound_legs"],
        "areas": geom["areas"],
        "chord_vectors": chord_vectors,
        "chords": chord_vectors.norm(dim=-1),
        "kulfan": kulfan,
    }


def _edges_touch(grid_a: Tensor, grid_b: Tensor, tol: float) -> bool:
    """True if a span-edge node row of A coincides with one of B (within tol).

    Compares the full chordwise node row at each grid's first/last span station
    (batch element 0), so two surfaces at the same span but different chord
    stations (a wing and a tail) do not register as contiguous.
    """
    a_lo, a_hi = grid_a[0, 0], grid_a[0, -1]
    b_lo, b_hi = grid_b[0, 0], grid_b[0, -1]
    if a_lo.shape != b_lo.shape:
        return False

    def close(x: Tensor, y: Tensor) -> bool:
        return float((x - y).abs().max()) <= tol

    return (
        close(a_hi, b_lo) or close(a_lo, b_hi) or close(a_hi, b_hi) or close(a_lo, b_lo)
    )


def _merge_pieces(pieces: list[dict], mode: str, tol: float) -> dict | None:
    """Concatenate spanwise-contiguous grid pieces into one continuous surface.

    Orders the pieces by world-y, drops the duplicated shared node row at each
    junction, and rebuilds one panel/section dict over the merged grid so the
    trailing wake is continuous (no free edge at the internal section breaks).
    Returns None if the pieces do not actually chain edge-to-edge (caller then
    keeps them separate).
    """
    ordered = sorted(pieces, key=lambda p: float(p["grid"][0, ..., 1].min()))
    for a, b in itertools.pairwise(ordered):
        if float((a["grid"][0, -1] - b["grid"][0, 0]).abs().max()) > tol:
            return None  # not a clean ascending-y chain; leave unmerged
    grid = ordered[0]["grid"]
    names = [ordered[0]["name"]]
    kparts = [ordered[0]["kulfan"]] if mode == "ll" else None
    for p in ordered[1:]:
        grid = torch.cat([grid, p["grid"][:, 1:, :, :]], dim=1)  # drop shared row
        names.append(p["name"])
        if kparts is not None:
            kparts.append(p["kulfan"])
    kulfan = None
    if kparts is not None:
        kulfan = {k: torch.cat([kp[k] for kp in kparts], dim=1) for k in _KULFAN_KEYS}
    d = panelize(grid) if kulfan is None else _ll_dict_from_grid(grid, kulfan)
    return {"name": "+".join(dict.fromkeys(names)), "dicts": [d], "grids": [grid]}


def _build_surfaces(
    names, wings, sym, *, mode, n_span, n_chord, spacing, tol
) -> list[dict]:
    """Panelize each wing and stitch spanwise-contiguous exports into one surface.

    Each wing becomes one or two grid "pieces" (a one-sided wing plus its mirror
    when ``is_sym``). Exports whose span edges meet within ``tol`` are unioned
    into one logical surface and merged into a single continuous lattice; a wing
    that touches no other (a tail, or a lone wing) is emitted unchanged, so the
    single-surface path is byte-identical to the pre-stitch behavior.
    """
    pieces = []  # one per half: {source, name, grid, dict, kulfan}
    for si, (name, w, is_sym) in enumerate(zip(names, wings, sym)):
        if mode == "vlm":
            grid = camber_grid(w, n_span=n_span, n_chord=n_chord, spacing=spacing)
            pieces.append(
                {
                    "source": si,
                    "name": name,
                    "grid": grid,
                    "dict": panelize(grid),
                    "kulfan": None,
                }
            )
            if is_sym:
                gm = _reflect_grid(grid)
                pieces.append(
                    {
                        "source": si,
                        "name": name,
                        "grid": gm,
                        "dict": panelize(gm),
                        "kulfan": None,
                    }
                )
        else:
            d = _sectionize(w, n_span, spacing)
            pieces.append(
                {
                    "source": si,
                    "name": name,
                    "grid": d["grid"],
                    "dict": d,
                    "kulfan": d["kulfan"],
                }
            )
            if is_sym:
                dm = _reflect_sections(d)
                pieces.append(
                    {
                        "source": si,
                        "name": name,
                        "grid": dm["grid"],
                        "dict": dm,
                        "kulfan": dm["kulfan"],
                    }
                )

    # Union-find over SOURCE wings: two different sources merge when any of their
    # pieces share a span edge. Same-source pieces (a wing and its own mirror) are
    # never unioned here, so a lone symmetric wing keeps its two-half surface.
    parent = list(range(len(wings)))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(len(pieces)):
        for j in range(i + 1, len(pieces)):
            if pieces[i]["source"] == pieces[j]["source"]:
                continue
            if tol > 0 and _edges_touch(pieces[i]["grid"], pieces[j]["grid"], tol):
                parent[find(pieces[i]["source"])] = find(pieces[j]["source"])

    groups: dict[int, list[dict]] = {}
    for p in pieces:
        groups.setdefault(find(p["source"]), []).append(p)

    surfaces = []
    for ps in groups.values():
        n_sources = len({p["source"] for p in ps})
        merged = _merge_pieces(ps, mode, tol) if n_sources > 1 else None
        if merged is not None:
            surfaces.append(merged)
        else:
            # Unmerged: one surface carrying this source's pieces as halves.
            surfaces.append(
                {
                    "name": ps[0]["name"],
                    "dicts": [p["dict"] for p in ps],
                    "grids": [p["grid"] for p in ps],
                }
            )
    return surfaces


def _normalize_symmetric(symmetric, n: int) -> list[bool]:
    """Resolve the ``symmetric`` argument into a per-surface list of bools."""
    if isinstance(symmetric, (list, tuple)):
        if len(symmetric) != n:
            raise ValueError(
                f"symmetric has {len(symmetric)} entries but there are {n} surfaces."
            )
        return [bool(s) for s in symmetric]
    return [bool(symmetric)] * n


def _concat_elements(per_surface: list[dict], mode: str) -> dict[str, Any]:
    """Concatenate per-surface panel/section dicts along the panel axis (dim=1)."""
    keys = _VLM_KEYS if mode == "vlm" else _LL_KEYS
    out: dict[str, Any] = {
        k: torch.cat([d[k] for d in per_surface], dim=1) for k in keys
    }
    if mode == "ll":
        out["kulfan"] = {
            k: torch.cat([d["kulfan"][k] for d in per_surface], dim=1)
            for k in _KULFAN_KEYS
        }
    return out


def _reference_quantities(
    surfaces: list[dict],
    s_ref,
    c_ref,
    b_ref,
) -> tuple[Tensor, Tensor, Tensor]:
    """Reference area / chord / span, defaulting to the largest-area surface.

    The reference surface is the one with the greatest planform area (the
    "main"); its area sets s_ref, its tip-to-tip span (both halves, if symmetric)
    sets b_ref, and c_ref = s_ref / b_ref. Any of the three may be overridden.
    Each ``surface`` is a dict with 'dicts' (its panel/section halves) and
    'grids' (their corner grids).
    """
    g0 = surfaces[0]["grids"][0]
    batch, device, dtype = g0.shape[0], g0.device, g0.dtype
    areas = torch.stack(
        [sum(d["areas"].sum(dim=1) for d in s["dicts"]) for s in surfaces]
    )  # [n_surf, B]
    idx = int(areas.mean(dim=1).argmax())
    ref = surfaces[idx]
    s_def = areas[idx]
    ys = torch.stack([g[..., 1] for g in ref["grids"]])  # [halves, B, ns+1, nc+1]
    b_def = ys.amax(dim=(0, 2, 3)) - ys.amin(dim=(0, 2, 3))  # [B]
    s_t = s_def if s_ref is None else _as_batched(s_ref, batch, "s_ref", device, dtype)
    b_t = b_def if b_ref is None else _as_batched(b_ref, batch, "b_ref", device, dtype)
    c_t = (
        (s_t / b_t)
        if c_ref is None
        else _as_batched(c_ref, batch, "c_ref", device, dtype)
    )
    return s_t, c_t, b_t


def assemble_surfaces(
    source,
    *,
    mode: str,
    n_span: int,
    n_chord: int = 1,
    spacing: str = "cosine",
    symmetric=False,
    s_ref=None,
    c_ref=None,
    b_ref=None,
    stitch_tol: float = _STITCH_TOL,
) -> dict:
    """Build the concatenated panel/section set for a multi-surface solve.

    Args:
        source: list/dict of wing Shapes, or a CADProgram (auto-collected).
        mode: 'vlm' (use n_chord chordwise panels) or 'll' (single chord).
        n_span: spanwise panels/sections per surface.
        n_chord: chordwise panels per surface (VLM only).
        spacing: 'cosine' or 'linear'.
        symmetric: bool (applies to all surfaces) or a per-surface list of
            bools. A symmetric surface is defined as the right half (root at
            y=0) and its XZ mirror is added automatically, both halves landing
            in the same coupled solve and counting as one logical surface.
        s_ref, c_ref, b_ref: optional reference overrides; default to the
            largest-planform surface.
        stitch_tol: distance below which two different exports' span edges count
            as contiguous and are merged into one continuous lattice (so a
            multi-section wing has no spurious free edge at the section breaks).
            Set <= 0 to disable stitching. Defaults to ``_STITCH_TOL`` (~1 cm).

    Returns:
        Dict with 'elements' (the concatenated panel/section dict), 'surfaces'
        (per-surface {name, dicts, grids}), 'slices' (per-surface (start, end)
        panel index ranges over the concatenated set), 'names', and resolved
        's_ref'/'c_ref'/'b_ref'.
    """
    names, wings = _normalize_source(source)
    sym = _normalize_symmetric(symmetric, len(wings))
    for n, w in zip(names, wings):
        if not hasattr(w, "_sample_sections"):
            raise ValueError(
                f"Surface '{n}' is not a wing (no _sample_sections). Pass shapes "
                "built by cst_wing or trapezoidal_cst_wing."
            )

    surfaces = _build_surfaces(
        names,
        wings,
        sym,
        mode=mode,
        n_span=n_span,
        n_chord=n_chord,
        spacing=spacing,
        tol=stitch_tol,
    )

    all_dicts, slices, half_grids, half_slices, start = [], [], [], [], 0
    for s in surfaces:
        s0 = start
        for d, g in zip(s["dicts"], s["grids"]):
            h0 = start
            all_dicts.append(d)
            half_grids.append(g)
            start += d["areas"].shape[1]
            half_slices.append((h0, start))
        slices.append((s0, start))

    elements = _concat_elements(all_dicts, mode)
    s_t, c_t, b_t = _reference_quantities(surfaces, s_ref, c_ref, b_ref)
    return {
        "elements": elements,
        "surfaces": surfaces,
        "slices": slices,
        "half_grids": half_grids,
        "half_slices": half_slices,
        "names": [s["name"] for s in surfaces],
        "s_ref": s_t,
        "c_ref": c_t,
        "b_ref": b_t,
    }


@dataclass
class _SurfaceForces:
    """Per-surface force coefficients (a slice of the coupled solve)."""

    CL: float
    CD: float
    CY: float
    Cl: float
    CM: float
    Cn: float


@dataclass
class AssemblyResult:
    """Result of a coupled multi-surface solve.

    The ``CL``/``CD``/``CY``/``Cl``/``CM``/``Cn`` properties give the whole-
    aircraft coefficients (the coupled total). ``per_surface`` splits the same
    solve into each surface's contribution, nondimensionalized on the shared
    reference so the parts sum to the total.
    """

    outputs: dict
    names: list[str]
    slices: list[tuple[int, int]]
    kind: str  # 'vlm' or 'll'
    half_grids: list[Tensor]
    half_slices: list[tuple[int, int]]
    s_ref: Tensor
    c_ref: Tensor
    b_ref: Tensor
    rho: Tensor
    velocity: Tensor
    alpha_deg: Tensor
    beta_deg: Tensor
    align_trailing: bool = False

    @property
    def CL(self) -> float:
        return float(self.outputs["CL"][0])

    @property
    def CD(self) -> float:
        return float(self.outputs["CD"][0])

    @property
    def CY(self) -> float:
        return float(self.outputs["CY"][0])

    @property
    def Cl(self) -> float:
        return float(self.outputs["Cl"][0])

    @property
    def CM(self) -> float:
        return float(self.outputs["CM"][0])

    @property
    def Cn(self) -> float:
        return float(self.outputs["Cn"][0])

    @property
    def per_surface(self) -> dict[str, _SurfaceForces]:
        q = 0.5 * self.rho * self.velocity * self.velocity  # [B]
        forces = self.outputs["forces"]  # [B, P, 3] geometry axes
        moments = self.outputs["moments"]  # [B, P, 3]
        out: dict[str, _SurfaceForces] = {}
        for name, (s, e) in zip(self.names, self.slices):
            f = forces[:, s:e].sum(dim=1)  # [B, 3]
            m = moments[:, s:e].sum(dim=1)
            f_wind = _geometry_to_wind(f, self.alpha_deg, self.beta_deg)
            m_body = _geometry_to_body(m)
            lift = -f_wind[:, 2]
            drag = -f_wind[:, 0]
            side = f_wind[:, 1]
            qs = q * self.s_ref
            out[name] = _SurfaceForces(
                CL=float((lift / qs)[0]),
                CD=float((drag / qs)[0]),
                CY=float((side / qs)[0]),
                Cl=float((m_body[:, 0] / (qs * self.b_ref))[0]),
                CM=float((m_body[:, 1] / (qs * self.c_ref))[0]),
                Cn=float((m_body[:, 2] / (qs * self.b_ref))[0]),
            )
        return out

    def add_to_plotter(self, plotter, **kwargs):
        """Overlay every surface's panel loading on a PyVista plotter.

        Draws one actor per half (a symmetric surface contributes both halves),
        each built from its corner grid and the matching slice of the coupled
        outputs, so all panels sit on the shared mesh. For VLM, streamlines are
        traced through the *combined* panel field (all surfaces at once) so the
        mutually cancelling trailing legs at a symmetry plane don't leave a
        spurious vortex on each half.
        """
        field = self.outputs if self.kind == "vlm" else None
        for grid, (s, e) in zip(self.half_grids, self.half_slices):
            hr = self._half_result(grid, s, e)
            if field is not None:
                hr.add_to_plotter(plotter, field=field, **kwargs)
            else:
                hr.add_to_plotter(plotter, **kwargs)
        return plotter

    def _half_result(self, grid: Tensor, s: int, e: int):
        """Reconstruct a single-half result from the coupled outputs slice."""
        n_panels = self.outputs["gamma"].shape[1]
        sliced = {
            k: (
                v[:, s:e]
                if torch.is_tensor(v) and v.dim() >= 2 and v.shape[1] == n_panels
                else v
            )
            for k, v in self.outputs.items()
        }
        if self.kind == "vlm":
            from .vlm import VLMResult

            return VLMResult(
                grid=grid,
                outputs=sliced,
                velocity=self.velocity,
                alpha_deg=self.alpha_deg,
                beta_deg=self.beta_deg,
                align_trailing=self.align_trailing,
            )
        from .lifting_line import LiftingLineResult

        return LiftingLineResult(
            grid=grid,
            outputs=sliced,
            velocity=self.velocity,
            alpha_deg=self.alpha_deg,
            beta_deg=self.beta_deg,
            align_trailing=self.align_trailing,
        )


def _op_batched(asm, velocity, alpha_deg, beta_deg, rho):
    """Resolve the operating point to [B] tensors using the assembly's batch."""
    g = asm["half_grids"][0]
    batch, device, dtype = g.shape[0], g.device, g.dtype
    return (
        _as_batched(velocity, batch, "velocity", device, dtype),
        _as_batched(alpha_deg, batch, "alpha_deg", device, dtype),
        _as_batched(beta_deg, batch, "beta_deg", device, dtype),
        _as_batched(rho, batch, "rho", device, dtype),
    )


def solve_assembly_vlm(
    source,
    *,
    velocity,
    alpha_deg,
    beta_deg=0.0,
    rho: float = _RHO_SEA_LEVEL,
    n_span: int = 16,
    n_chord: int = 8,
    spacing: str = "cosine",
    symmetric=False,
    s_ref=None,
    c_ref=None,
    b_ref=None,
    xyz_ref=None,
    vortex_core_radius: float = _DEFAULT_CORE_RADIUS,
    align_trailing_with_wind: bool = False,
) -> AssemblyResult:
    """Run the inviscid VLM on several surfaces as one coupled system."""
    asm = assemble_surfaces(
        source,
        mode="vlm",
        n_span=n_span,
        n_chord=n_chord,
        spacing=spacing,
        symmetric=symmetric,
        s_ref=s_ref,
        c_ref=c_ref,
        b_ref=b_ref,
    )
    vel, alpha, beta, rho_t = _op_batched(asm, velocity, alpha_deg, beta_deg, rho)
    outputs = solve_panels(
        asm["elements"],
        velocity=vel,
        alpha_deg=alpha,
        beta_deg=beta,
        rho=rho_t,
        s_ref=asm["s_ref"],
        c_ref=asm["c_ref"],
        b_ref=asm["b_ref"],
        xyz_ref=xyz_ref,
        vortex_core_radius=vortex_core_radius,
        align_trailing_with_wind=align_trailing_with_wind,
    )
    return AssemblyResult(
        outputs=outputs,
        names=asm["names"],
        slices=asm["slices"],
        kind="vlm",
        half_grids=asm["half_grids"],
        half_slices=asm["half_slices"],
        s_ref=asm["s_ref"],
        c_ref=asm["c_ref"],
        b_ref=asm["b_ref"],
        rho=rho_t,
        velocity=vel,
        alpha_deg=alpha,
        beta_deg=beta,
        align_trailing=align_trailing_with_wind,
    )


def solve_assembly_lifting_line(
    source,
    *,
    velocity,
    alpha_deg,
    beta_deg=0.0,
    rho: float = _RHO_SEA_LEVEL,
    altitude: float = 0.0,
    n_span: int = 16,
    spacing: str = "cosine",
    model_size: str = "xlarge",
    symmetric=False,
    s_ref=None,
    c_ref=None,
    b_ref=None,
    xyz_ref=None,
    vortex_core_radius: float = _DEFAULT_CORE_RADIUS,
    align_trailing_with_wind: bool = False,
) -> AssemblyResult:
    """Run the linear lifting line on several surfaces as one coupled system.

    .. warning::
       UNRELIABLE ACROSS SPANWISE SWEEP KINKS. A multi-section wing stitched into
       one continuous surface (e.g. a blended-wing-body) typically has abrupt c/4
       sweep breaks at its section junctions, and lifting line produces a spurious
       ~3x sectional-Cl spike on the strip next to each break -- a hard, non-
       physical discontinuity in the span loading. This is inherent to lifting-
       line theory (AeroSandbox shows it too), not a bug or a stitching artifact.
       For cranked / blended-wing-body planforms use solve_assembly_vlm instead;
       its full bound sheet + trailing wake resolves the kink. See the
       lifting_line module docstring for the full failure-mode description.
    """
    asm = assemble_surfaces(
        source,
        mode="ll",
        n_span=n_span,
        spacing=spacing,
        symmetric=symmetric,
        s_ref=s_ref,
        c_ref=c_ref,
        b_ref=b_ref,
    )
    vel, alpha, beta, rho_t = _op_batched(asm, velocity, alpha_deg, beta_deg, rho)
    llr = solve_sections_linear(
        asm["elements"],
        velocity=vel,
        alpha_deg=alpha,
        beta_deg=beta,
        rho=rho_t,
        altitude=altitude,
        model_size=model_size,
        vortex_core_radius=vortex_core_radius,
        align_trailing_with_wind=align_trailing_with_wind,
        s_ref=asm["s_ref"],
        b_ref=asm["b_ref"],
        c_ref=asm["c_ref"],
        xyz_ref=xyz_ref,
    )
    return AssemblyResult(
        outputs=llr.outputs,
        names=asm["names"],
        slices=asm["slices"],
        kind="ll",
        half_grids=asm["half_grids"],
        half_slices=asm["half_slices"],
        s_ref=asm["s_ref"],
        c_ref=asm["c_ref"],
        b_ref=asm["b_ref"],
        rho=rho_t,
        velocity=vel,
        alpha_deg=alpha,
        beta_deg=beta,
        align_trailing=align_trailing_with_wind,
    )


def _solve_once(asm, solver, *, vel, alpha, beta, rho_t, xyz_ref, core, align, ll_kw):
    """One solve on a pre-built assembly at a given (alpha, beta).

    Reuses the already-assembled panels so repeated calls (the stability
    finite-difference sweep) share identical geometry -- the difference is
    purely the flow angle, which keeps the finite difference exact and the
    per-call gradient w.r.t. geometry intact. Returns the raw outputs dict.
    """
    if solver == "vlm":
        return solve_panels(
            asm["elements"],
            velocity=vel,
            alpha_deg=alpha,
            beta_deg=beta,
            rho=rho_t,
            s_ref=asm["s_ref"],
            c_ref=asm["c_ref"],
            b_ref=asm["b_ref"],
            xyz_ref=xyz_ref,
            vortex_core_radius=core,
            align_trailing_with_wind=align,
        )
    solve = solve_sections_linear if solver == "ll" else solve_sections_nonlinear
    res = solve(
        asm["elements"],
        velocity=vel,
        alpha_deg=alpha,
        beta_deg=beta,
        rho=rho_t,
        vortex_core_radius=core,
        align_trailing_with_wind=align,
        s_ref=asm["s_ref"],
        b_ref=asm["b_ref"],
        c_ref=asm["c_ref"],
        xyz_ref=xyz_ref,
        **ll_kw,
    )
    return res.outputs


@dataclass
class StabilityResult:
    """Stability derivatives, neutral point, and static margin for an assembly.

    Every derivative field is a ``[B]`` differentiable tensor (or ``None`` when
    not requested), so results stay usable as optimization objectives /
    constraints. Base coefficients (``CL``..``Cn``) are always present, as is
    ``base`` (the unperturbed solve as a drawable result). The longitudinal
    derivatives (``*a``) and neutral point ``x_np`` are populated when
    ``alpha_derivatives=True``; the lateral-directional derivatives (``*b``) and
    neutral point ``x_np_lateral`` when ``beta_derivatives=True``;
    ``static_margin`` when ``alpha_derivatives=True`` and ``x_cg`` is given.
    Derivatives are per radian.
    """

    # Base coefficients (always present).
    CL: Tensor
    CD: Tensor
    CY: Tensor
    Cl: Tensor
    Cm: Tensor
    Cn: Tensor
    # Longitudinal (alpha) derivatives (None unless alpha_derivatives=True).
    CLa: Tensor | None = None
    CDa: Tensor | None = None
    CYa: Tensor | None = None
    Cla: Tensor | None = None
    Cma: Tensor | None = None
    Cna: Tensor | None = None
    # Lateral-directional (beta) derivatives (None unless beta_derivatives=True).
    CLb: Tensor | None = None
    CDb: Tensor | None = None
    CYb: Tensor | None = None
    Clb: Tensor | None = None
    Cmb: Tensor | None = None
    Cnb: Tensor | None = None
    # Neutral points and static margin.
    x_np: Tensor | None = None  # longitudinal, when alpha_derivatives
    x_np_lateral: Tensor | None = None  # directional, when beta_derivatives
    static_margin: Tensor | None = None  # when alpha_derivatives and x_cg given
    # Unperturbed base solve as a drawable result (always present): carries the
    # pressure / span-loading field and ``add_to_plotter`` for visualization.
    base: "AssemblyResult | None" = None


def stability_derivatives(
    source,
    *,
    velocity,
    alpha_deg,
    beta_deg=0.0,
    rho: float = _RHO_SEA_LEVEL,
    x_cg=None,
    alpha_derivatives: bool = True,
    beta_derivatives: bool = True,
    solver: str = "vlm",
    fd_alpha_deg: float = 1e-3,
    fd_beta_deg: float = 1e-3,
    n_span: int = 16,
    n_chord: int = 8,
    spacing: str = "cosine",
    symmetric=False,
    s_ref=None,
    c_ref=None,
    b_ref=None,
    xyz_ref=None,
    vortex_core_radius: float = _DEFAULT_CORE_RADIUS,
    align_trailing_with_wind: bool = False,
    altitude: float = 0.0,
    model_size: str = "xlarge",
    max_iter: int = 30,
    tol: float = 1e-5,
    damping: float = 1.0,
) -> StabilityResult:
    """Stability derivatives, neutral point, and static margin for an assembly.

    Computes the derivatives by finite-differencing the *flow angles* (alpha,
    beta) -- the small, low-dimensional direction -- while every perturbed solve
    stays a full autograd forward pass with respect to the *geometry*. The outer
    geometry gradient therefore flows through ordinary first-order autograd (no
    ``create_graph``, no double-backward), so every returned quantity is
    differentiable w.r.t. the source shape parameters and the whole path stays
    ``torch.compile``- and JAX-portable. The finite-difference scheme (forward
    difference, 1e-3 deg step, scaled to per-radian) mirrors AeroSandbox's
    ``run_with_stability_derivatives`` so the numbers line up for validation.

    Args:
        source: surfaces to assemble (same as ``solve_assembly_vlm``).
        velocity, alpha_deg, beta_deg, rho: operating point ([B] or scalar).
        x_cg: [B] (or scalar) center-of-gravity x-location, in the same
            geometry-x frame as ``xyz_ref``. Required for the static margin;
            the neutral point itself does not need it. When omitted, the static
            margin is not computed. Requires ``alpha_derivatives=True`` (the
            static margin is referenced to the longitudinal neutral point).
        alpha_derivatives: compute the longitudinal (d/dalpha) derivatives, the
            neutral point ``x_np``, and (with ``x_cg``) the static margin.
        beta_derivatives: compute the lateral-directional (d/dbeta) derivatives
            and the directional neutral point ``x_np_lateral``. Set both
            ``alpha_derivatives`` and ``beta_derivatives`` to ``False`` for a
            base-only solve (no perturbed solves, all derivative fields ``None``,
            ``base`` still populated).
        solver: ``"vlm"``, ``"ll"`` (linear lifting line), or ``"nll"``
            (nonlinear lifting line). The lifting-line solvers additionally use
            ``altitude``, ``model_size`` (and ``max_iter``/``tol``/``damping``
            for ``"nll"``).
        fd_alpha_deg, fd_beta_deg: forward-difference step sizes [deg].
        n_span, n_chord, spacing, symmetric, s_ref, c_ref, b_ref, xyz_ref,
            vortex_core_radius, align_trailing_with_wind: assembly / solve
            options, forwarded as in ``solve_assembly_vlm``.

    Returns:
        A :class:`StabilityResult`. Base coefficients ``CL, CD, CY, Cl, Cm, Cn``
        and the drawable ``base`` (the unperturbed solve) are always set; the
        requested derivatives ``CLa, CDa, CYa, Cla, Cma, Cna`` (per radian alpha)
        and/or ``CLb, CDb, CYb, Clb, Cmb, Cnb`` (per radian beta); the neutral
        points ``x_np`` (longitudinal, when ``alpha_derivatives``) and
        ``x_np_lateral`` (when ``beta_derivatives``); and ``static_margin`` when
        ``x_cg`` is given. Unrequested fields are ``None``. On a degenerate config
        (``CLa`` or ``CYb`` near zero) the corresponding neutral point is inf /
        NaN, matching AeroSandbox -- guard upstream if your optimizer may visit
        such shapes.
    """
    if solver not in ("vlm", "ll", "nll"):
        raise ValueError(
            f"stability_derivatives(solver={solver!r}); use 'vlm', 'll', or 'nll'."
        )
    if x_cg is not None and not alpha_derivatives:
        raise ValueError(
            "stability_derivatives(x_cg=...) needs alpha_derivatives=True: the "
            "static margin is referenced to the longitudinal neutral point, "
            "which is only computed when the alpha derivatives are requested."
        )

    mode = "vlm" if solver == "vlm" else "ll"
    asm_kwargs = {
        "mode": mode,
        "n_span": n_span,
        "spacing": spacing,
        "symmetric": symmetric,
        "s_ref": s_ref,
        "c_ref": c_ref,
        "b_ref": b_ref,
    }
    if mode == "vlm":
        asm_kwargs["n_chord"] = n_chord
    asm = assemble_surfaces(source, **asm_kwargs)
    vel, alpha_t, beta_t, rho_t = _op_batched(asm, velocity, alpha_deg, beta_deg, rho)
    batch = vel.shape[0]
    device, dtype = vel.device, vel.dtype

    if xyz_ref is None:
        xyz_ref_t = torch.zeros((batch, 3), device=device, dtype=dtype)
    else:
        xyz_ref_t = xyz_ref
    xyz_ref_x = xyz_ref_t[:, 0]

    ll_kw: dict[str, Any] = {}
    if solver in ("ll", "nll"):
        ll_kw = {"altitude": altitude, "model_size": model_size}
        if solver == "nll":
            ll_kw.update(max_iter=max_iter, tol=tol, damping=damping)
            ll_kw.update(half_slices=asm["half_slices"], surface_slices=asm["slices"])

    def solve_at(a, b):
        return _solve_once(
            asm,
            solver,
            vel=vel,
            alpha=a,
            beta=b,
            rho_t=rho_t,
            xyz_ref=xyz_ref_t,
            core=vortex_core_radius,
            align=align_trailing_with_wind,
            ll_kw=ll_kw,
        )

    base = solve_at(alpha_t, beta_t)
    fields: dict[str, Any] = {k: base[k] for k in _STAB_COEFFS}
    # Always hand back the unperturbed solve as a drawable result. It reuses the
    # base outputs we just computed and the shared assembly geometry, wrapped
    # exactly as the public solve_assembly_* functions do (kind = mode, so nll
    # draws as a lifting line). Callers (e.g. the GUI) can overlay the pressure /
    # span loading even in stability mode without paying for an extra solve.
    fields["base"] = AssemblyResult(
        outputs=base,
        names=asm["names"],
        slices=asm["slices"],
        kind=mode,
        half_grids=asm["half_grids"],
        half_slices=asm["half_slices"],
        s_ref=asm["s_ref"],
        c_ref=asm["c_ref"],
        b_ref=asm["b_ref"],
        rho=rho_t,
        velocity=vel,
        alpha_deg=alpha_t,
        beta_deg=beta_t,
        align_trailing=align_trailing_with_wind,
    )

    if alpha_derivatives:
        pert = solve_at(alpha_t + fd_alpha_deg, beta_t)
        for k in _STAB_COEFFS:
            fields[f"{k}a"] = (pert[k] - base[k]) / fd_alpha_deg * _RAD2DEG
        # Longitudinal neutral point: x where dCm/dx puts Cma at zero.
        fields["x_np"] = xyz_ref_x - fields["Cma"] * (asm["c_ref"] / fields["CLa"])
        if x_cg is not None:
            x_cg_t = _as_batched(x_cg, batch, "x_cg", device, dtype)
            fields["static_margin"] = (fields["x_np"] - x_cg_t) / asm["c_ref"]

    if beta_derivatives:
        pert = solve_at(alpha_t, beta_t + fd_beta_deg)
        for k in _STAB_COEFFS:
            fields[f"{k}b"] = (pert[k] - base[k]) / fd_beta_deg * _RAD2DEG
        # Lateral (directional) neutral point.
        fields["x_np_lateral"] = xyz_ref_x - fields["Cnb"] * (
            asm["b_ref"] / fields["CYb"]
        )

    return StabilityResult(**fields)


def solve_assembly_nonlinear_lifting_line(
    source,
    *,
    velocity,
    alpha_deg,
    beta_deg=0.0,
    rho: float = _RHO_SEA_LEVEL,
    altitude: float = 0.0,
    n_span: int = 16,
    spacing: str = "cosine",
    model_size: str = "xlarge",
    symmetric=False,
    vortex_core_radius: float = _DEFAULT_CORE_RADIUS,
    align_trailing_with_wind: bool = False,
    max_iter: int = 30,
    tol: float = 1e-5,
    damping: float = 1.0,
    s_ref=None,
    c_ref=None,
    b_ref=None,
    xyz_ref=None,
) -> AssemblyResult:
    """Run the nonlinear lifting line on several surfaces as one coupled system.

    .. warning::
       UNRELIABLE ACROSS SPANWISE SWEEP KINKS. A multi-section wing stitched into
       one continuous surface (e.g. a blended-wing-body) typically has abrupt c/4
       sweep breaks at its section junctions, and lifting line produces a spurious
       ~3x sectional-Cl spike on the strip next to each break -- a hard, non-
       physical discontinuity in the span loading. This is inherent to lifting-
       line theory (AeroSandbox shows it too), not a bug or a stitching artifact.
       For cranked / blended-wing-body planforms use solve_assembly_vlm instead;
       its full bound sheet + trailing wake resolves the kink. See the
       lifting_line module docstring for the full failure-mode description.
    """
    asm = assemble_surfaces(
        source,
        mode="ll",
        n_span=n_span,
        spacing=spacing,
        symmetric=symmetric,
        s_ref=s_ref,
        c_ref=c_ref,
        b_ref=b_ref,
    )
    vel, alpha, beta, rho_t = _op_batched(asm, velocity, alpha_deg, beta_deg, rho)
    llr = solve_sections_nonlinear(
        asm["elements"],
        velocity=vel,
        alpha_deg=alpha,
        beta_deg=beta,
        rho=rho_t,
        altitude=altitude,
        model_size=model_size,
        vortex_core_radius=vortex_core_radius,
        align_trailing_with_wind=align_trailing_with_wind,
        max_iter=max_iter,
        tol=tol,
        damping=damping,
        s_ref=asm["s_ref"],
        b_ref=asm["b_ref"],
        c_ref=asm["c_ref"],
        xyz_ref=xyz_ref,
        half_slices=asm["half_slices"],
        surface_slices=asm["slices"],
    )
    return AssemblyResult(
        outputs=llr.outputs,
        names=asm["names"],
        slices=asm["slices"],
        kind="ll",
        half_grids=asm["half_grids"],
        half_slices=asm["half_slices"],
        s_ref=asm["s_ref"],
        c_ref=asm["c_ref"],
        b_ref=asm["b_ref"],
        rho=rho_t,
        velocity=vel,
        alpha_deg=alpha,
        beta_deg=beta,
        align_trailing=align_trailing_with_wind,
    )
