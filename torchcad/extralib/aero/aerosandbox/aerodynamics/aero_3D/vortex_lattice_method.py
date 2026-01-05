# This file is a torch port of AeroSandbox (https://github.com/peterdsharpe/AeroSandbox),
# Copyright (c) 2019-2023 Peter Sharpe, MIT License. See THIRD_PARTY_NOTICES.md at the repository root.
"""Batched, pure-torch vortex-lattice method (VLM).

Torch port of `aerosandbox.aerodynamics.aero_3D.vortex_lattice_method`,
restructured for torch: every operation is batched over a leading dimension
`B` and autograd flows from the panel geometry / flow conditions through to
forces. The horseshoe singularity lives in the mirrored `singularities`
submodule, matching aerosandbox's own layout.

Geometry axes follow aerosandbox: x downstream, y out the right wing, z up.

The solver is intentionally geometry-agnostic. It consumes a structured
camber-surface grid of panel corner points:

    grid : [B, n_span + 1, n_chord + 1, 3]

with `j = 0` the leading edge and `j = n_chord` the trailing edge, `i`
running across the span. This is exactly aerosandbox's internal panel-point
array, reshaped into a grid. Any planform (taper, sweep, dihedral, twist,
camber) is expressed purely as different corner coordinates, so the same
solver serves the v1 trapezoidal `wing` primitive and richer wings later.

Per panel, the bound vortex sits at the quarter-chord and the collocation
point at the three-quarter-chord (the Pistolesi 1/4-3/4 rule). A frozen
horseshoe wake trails downstream (geometry +x by default, or aligned with
the freestream).
"""

from __future__ import annotations

import math
from typing import Final

import torch
from torch import Tensor

from .singularities.uniform_strength_horseshoe_singularities import (
    calculate_induced_velocity_horseshoe,
)

_DEG2RAD: Final = math.pi / 180.0
_DEFAULT_CORE_RADIUS: Final = 1e-8
_RHO_SEA_LEVEL: Final = 1.225


def _panel_geometry(grid: Tensor) -> dict[str, Tensor]:
    """Derive per-panel VLM quantities from a camber-surface corner grid.

    Args:
        grid: [B, n_span + 1, n_chord + 1, 3] panel corner points.

    Returns:
        Dict of [B, P, ...] tensors (P = n_span * n_chord), following
        aerosandbox's front/back, left/right corner convention.
    """
    # Corner convention (matches ASB mesh_thin_surface):
    #   front = LE side (chord j), back = TE side (j+1)
    #   left  = span i,            right = span i+1
    front_left = grid[:, :-1, :-1, :]
    back_left = grid[:, :-1, 1:, :]
    back_right = grid[:, 1:, 1:, :]
    front_right = grid[:, 1:, :-1, :]

    b = grid.shape[0]
    fl = front_left.reshape(b, -1, 3)
    bl = back_left.reshape(b, -1, 3)
    br = back_right.reshape(b, -1, 3)
    fr = front_right.reshape(b, -1, 3)

    diag1 = fr - bl
    diag2 = fl - br
    cross = torch.cross(diag1, diag2, dim=-1)
    cross_norm = torch.linalg.vector_norm(cross, dim=-1)
    normals = cross / cross_norm.unsqueeze(-1)
    areas = cross_norm / 2.0

    left_vortex = 0.75 * fl + 0.25 * bl
    right_vortex = 0.75 * fr + 0.25 * br
    vortex_centers = 0.5 * (left_vortex + right_vortex)
    bound_legs = right_vortex - left_vortex
    collocation = 0.5 * (0.25 * fl + 0.75 * bl) + 0.5 * (0.25 * fr + 0.75 * br)

    return {
        "normals": normals,
        "areas": areas,
        "left_vortex": left_vortex,
        "right_vortex": right_vortex,
        "vortex_centers": vortex_centers,
        "bound_legs": bound_legs,
        "collocation": collocation,
    }


def _freestream_direction_geometry(alpha_deg: Tensor, beta_deg: Tensor) -> Tensor:
    """Unit freestream direction (wind going to) in geometry axes.

    Derived from aerosandbox's wind->geometry rotation:
        [cos b cos a, -sin b, cos b sin a]
    """
    a = alpha_deg * _DEG2RAD
    b = beta_deg * _DEG2RAD
    ca, sa = torch.cos(a), torch.sin(a)
    cb, sb = torch.cos(b), torch.sin(b)
    return torch.stack([cb * ca, -sb, cb * sa], dim=-1)


def _geometry_to_body(v: Tensor) -> Tensor:
    """Rotate a [B, 3] vector from geometry axes to body axes (ASB convention).

    Geometry -> body negates x and z (operating_point.convert_axes), so a
    geometry-axis moment [Mx, My, Mz] becomes the body-axis [l_b, m_b, n_b] =
    [-Mx, My, -Mz]; the same flip applies to forces.
    """
    return torch.stack([-v[:, 0], v[:, 1], -v[:, 2]], dim=-1)


def _geometry_to_wind(f: Tensor, alpha_deg: Tensor, beta_deg: Tensor) -> Tensor:
    """Rotate a [B, 3] force from geometry axes to wind axes (ASB convention)."""
    a = alpha_deg * _DEG2RAD
    b = beta_deg * _DEG2RAD
    ca, sa = torch.cos(a), torch.sin(a)
    cb, sb = torch.cos(b), torch.sin(b)
    # geometry -> body: negate x and z.
    xb, yb, zb = -f[:, 0], f[:, 1], -f[:, 2]
    # body -> wind.
    xw = cb * ca * xb + sb * yb + cb * sa * zb
    yw = -sb * ca * xb + cb * yb - sb * sa * zb
    zw = -sa * xb + ca * zb
    return torch.stack([xw, yw, zw], dim=-1)


def _as_batched(x: Tensor | float, batch: int, name: str, device, dtype) -> Tensor:
    if isinstance(x, Tensor):
        if x.ndim != 1 or x.shape[0] != batch:
            raise ValueError(
                f"{name} must be a [B] tensor with B={batch}; got shape {tuple(x.shape)}."
            )
        return x.to(device=device, dtype=dtype)
    return torch.full((batch,), float(x), device=device, dtype=dtype)


def solve_vlm(
    grid: Tensor,
    velocity: Tensor,
    alpha_deg: Tensor,
    beta_deg: Tensor | float = 0.0,
    rho: Tensor | float = _RHO_SEA_LEVEL,
    *,
    s_ref: Tensor | float | None = None,
    c_ref: Tensor | float | None = None,
    b_ref: Tensor | float | None = None,
    xyz_ref: Tensor | None = None,
    vortex_core_radius: float = _DEFAULT_CORE_RADIUS,
    align_trailing_with_wind: bool = False,
) -> dict[str, Tensor]:
    """Solve the inviscid VLM on a batch of camber-surface panel grids.

    Args:
        grid: [B, n_span + 1, n_chord + 1, 3] panel corner points (geometry axes).
        velocity: [B] freestream speed [m/s].
        alpha_deg: [B] angle of attack [deg].
        beta_deg: [B] or scalar sideslip [deg].
        rho: [B] or scalar air density [kg/m^3].
        s_ref, c_ref, b_ref: reference area / chord / span for coefficients.
            If None, derived from the grid (planform area, span, mean chord).
        xyz_ref: [B, 3] moment reference point. Defaults to the origin.
        vortex_core_radius: Kaufmann core radius for filament desingularization.
        align_trailing_with_wind: trail the wake along the freestream instead
            of geometry +x.

    Returns:
        Dict of tensors:
            'gamma'        : [B, P] panel circulations.
            'cp'           : [B, P] panel loading coefficient (delta-Cp across
                             the thin surface).
            'CL','CD','CY' : [B] wind-axis force coefficients (lift, drag, side).
            'Cl','Cm','Cn' : [B] body-axis roll / pitch / yaw moment
                             coefficients ('CM' kept as alias of 'Cm').
            'L','D','Y'    : [B] dimensional lift / drag / side force [N].
            'vortex_centers','collocation','normals','bound_legs','areas':
                             panel geometry, for visualization.
            See solve_panels for the full key list (force/moment vectors in
            geometry/body/wind axes).
    """
    if grid.ndim != 4 or grid.shape[-1] != 3:
        raise ValueError(
            f"grid must be [B, n_span+1, n_chord+1, 3]; got shape {tuple(grid.shape)}."
        )
    batch = grid.shape[0]
    device, dtype = grid.device, grid.dtype

    velocity = _as_batched(velocity, batch, "velocity", device, dtype)
    alpha_deg = _as_batched(alpha_deg, batch, "alpha_deg", device, dtype)
    beta_deg = _as_batched(beta_deg, batch, "beta_deg", device, dtype)
    rho = _as_batched(rho, batch, "rho", device, dtype)

    panels = panelize(grid)

    # Reference quantities. The grid-based defaults are preserved exactly for
    # single-wing solves; a multi-surface assembly resolves its own refs and
    # calls solve_panels directly (see assembly.py).
    if b_ref is None:
        b_ref_t = grid[..., 1].amax(dim=(1, 2)) - grid[..., 1].amin(dim=(1, 2))
    else:
        b_ref_t = _as_batched(b_ref, batch, "b_ref", device, dtype)
    if s_ref is None:
        s_ref_t = panels["areas"].sum(dim=1)
    else:
        s_ref_t = _as_batched(s_ref, batch, "s_ref", device, dtype)
    if c_ref is None:
        c_ref_t = s_ref_t / b_ref_t
    else:
        c_ref_t = _as_batched(c_ref, batch, "c_ref", device, dtype)

    return solve_panels(
        panels,
        velocity=velocity,
        alpha_deg=alpha_deg,
        beta_deg=beta_deg,
        rho=rho,
        s_ref=s_ref_t,
        c_ref=c_ref_t,
        b_ref=b_ref_t,
        xyz_ref=xyz_ref,
        vortex_core_radius=vortex_core_radius,
        align_trailing_with_wind=align_trailing_with_wind,
    )


def panelize(grid: Tensor) -> dict[str, Tensor]:
    """Per-panel VLM geometry from a camber-corner grid (public wrapper).

    Returns the same [B, P, ...] dict as the internal panel derivation. Dicts
    from several surfaces concatenate along the panel axis (dim=1) to form one
    coupled lattice that solve_panels solves in a single AIC system.

    Args:
        grid: [B, n_span + 1, n_chord + 1, 3] panel corner points.

    Returns:
        Dict with 'normals', 'collocation', 'left_vortex', 'right_vortex',
        'vortex_centers', 'bound_legs', 'areas'.
    """
    return _panel_geometry(grid)


def solve_panels(
    panels: dict[str, Tensor],
    *,
    velocity: Tensor | float,
    alpha_deg: Tensor | float,
    beta_deg: Tensor | float = 0.0,
    rho: Tensor | float = _RHO_SEA_LEVEL,
    s_ref: Tensor | float,
    c_ref: Tensor | float,
    b_ref: Tensor | float | None = None,
    xyz_ref: Tensor | None = None,
    vortex_core_radius: float = _DEFAULT_CORE_RADIUS,
    align_trailing_with_wind: bool = False,
) -> dict[str, Tensor]:
    """Solve the inviscid VLM on a (possibly multi-surface) panel set.

    The panel axis may span several surfaces concatenated together; the AIC is
    built over all of them at once, so every panel induces on every other and
    inter-surface interference is captured automatically.

    Args:
        panels: dict of [B, P, ...] panel arrays from panelize() (or several
            such dicts concatenated along dim=1).
        velocity: freestream speed [m/s] (float or [B] tensor).
        alpha_deg: angle of attack [deg] (float or [B] tensor).
        beta_deg: sideslip [deg] (default 0).
        rho: air density [kg/m^3].
        s_ref, c_ref: reference area / chord for the coefficients, already
            resolved by the caller (the assembly designates these from its
            reference surface; solve_vlm derives them from the grid).
        b_ref: reference span for the lateral coefficients (Cl, Cn). If None,
            derived from the tip-to-tip span of the bound-leg endpoints.
        xyz_ref: [B, 3] moment reference point (defaults to the origin).
        vortex_core_radius: Kaufmann core radius for filament desingularization.
        align_trailing_with_wind: trail the wake along the freestream instead
            of geometry +x.

    Returns:
        Dict of tensors. Coefficients (all [B]): 'CL', 'CD' (wind-axis lift /
        drag), 'CY' (wind-axis side force), 'Cl', 'Cn' (body-axis roll / yaw,
        nondimensionalized by b_ref), 'Cm' (body-axis pitch, by c_ref); 'CM' is
        kept as a back-compat alias of 'Cm'. Dimensional: 'L', 'D', 'Y' and the
        body-axis moments 'l_b', 'm_b', 'n_b'. Total force/moment vectors in
        each frame: 'F_g'/'M_g' (geometry), 'F_b'/'M_b' (body), 'F_w'/'M_w'
        (wind). Plus 'gamma', 'cp' and the panel geometry ('forces', 'moments',
        'vortex_centers', 'collocation', 'normals', 'bound_legs', 'areas').
    """
    normals = panels["normals"]  # [B, P, 3]
    batch = normals.shape[0]
    device, dtype = normals.device, normals.dtype

    velocity = _as_batched(velocity, batch, "velocity", device, dtype)
    alpha_deg = _as_batched(alpha_deg, batch, "alpha_deg", device, dtype)
    beta_deg = _as_batched(beta_deg, batch, "beta_deg", device, dtype)
    rho = _as_batched(rho, batch, "rho", device, dtype)
    s_ref_t = _as_batched(s_ref, batch, "s_ref", device, dtype)
    c_ref_t = _as_batched(c_ref, batch, "c_ref", device, dtype)

    collocation = panels["collocation"]
    left_v = panels["left_vortex"]
    right_v = panels["right_vortex"]

    # Reference span for the lateral coefficients (Cl, Cn). The caller (assembly)
    # passes the designated b_ref; solve_vlm omits it, so derive the tip-to-tip
    # span from the bound-leg endpoints, which span the full lattice width.
    if b_ref is None:
        edge_y = torch.cat([left_v[..., 1], right_v[..., 1]], dim=1)  # [B, 2P]
        b_ref_t = edge_y.amax(dim=1) - edge_y.amin(dim=1)  # [B]
    else:
        b_ref_t = _as_batched(b_ref, batch, "b_ref", device, dtype)
    vortex_centers = panels["vortex_centers"]
    bound_legs = panels["bound_legs"]
    areas = panels["areas"]  # [B, P]

    fs_dir = _freestream_direction_geometry(alpha_deg, beta_deg)  # [B, 3]
    fs_vel = fs_dir * velocity.unsqueeze(-1)  # [B, 3]
    if align_trailing_with_wind:
        # Per-case wake direction; reshape to broadcast over the [B, P, P, 3] grid.
        trailing = fs_dir.view(batch, 1, 1, 3)
    else:
        trailing = torch.tensor([1.0, 0.0, 0.0], device=device, dtype=dtype)  # [3]

    # --- AIC: induced velocity of each unit horseshoe at each collocation pt -
    # field [B, P, 1, 3]  vs  bound-leg verts [B, 1, P, 3]  ->  [B, P, P, 3]
    field = collocation.unsqueeze(2)
    left_w = left_v.unsqueeze(1)
    right_w = right_v.unsqueeze(1)
    unit_gamma = torch.ones((), device=device, dtype=dtype)
    induced = calculate_induced_velocity_horseshoe(
        field,
        left_w,
        right_w,
        trailing,
        unit_gamma,
        vortex_core_radius,
    )  # [B, P, P, 3]
    aic = (induced * normals.unsqueeze(2)).sum(dim=-1)  # [B, P, P]

    # RHS: -(freestream . normal) at each collocation point.
    rhs = -(fs_vel.unsqueeze(1) * normals).sum(dim=-1)  # [B, P]

    gamma = torch.linalg.solve(aic, rhs)  # [B, P]

    # --- Forces: velocity at each bound-leg center (induced + freestream) ----
    field_c = vortex_centers.unsqueeze(2)  # [B, P, 1, 3]
    induced_c = calculate_induced_velocity_horseshoe(
        field_c,
        left_w,
        right_w,
        trailing,
        gamma.unsqueeze(1),
        vortex_core_radius,
    )  # [B, P(field), P(source), 3]
    v_induced = induced_c.sum(dim=2)  # [B, P, 3]
    v_centers = v_induced + fs_vel.unsqueeze(1)  # [B, P, 3]

    # Kutta-Joukowski: F = rho * (V x l) * gamma, per panel.
    vi_cross_li = torch.cross(v_centers, bound_legs, dim=-1)  # [B, P, 3]
    forces = rho.view(batch, 1, 1) * vi_cross_li * gamma.unsqueeze(-1)  # [B, P, 3]

    if xyz_ref is None:
        xyz_ref = torch.zeros((batch, 3), device=device, dtype=dtype)
    moments = torch.cross(vortex_centers - xyz_ref.unsqueeze(1), forces, dim=-1)

    force_geom = forces.sum(dim=1)  # [B, 3]
    moment_geom = moments.sum(dim=1)  # [B, 3]

    # Axis conversions (ASB convention, see operating_point.convert_axes).
    force_body = _geometry_to_body(force_geom)
    moment_body = _geometry_to_body(moment_geom)
    force_wind = _geometry_to_wind(force_geom, alpha_deg, beta_deg)
    moment_wind = _geometry_to_wind(moment_geom, alpha_deg, beta_deg)

    lift = -force_wind[:, 2]
    drag = -force_wind[:, 0]
    side = force_wind[:, 1]  # Y, +to the pilot's right
    roll_b = moment_body[:, 0]  # l_b, +roll-right
    pitch_b = moment_body[:, 1]  # m_b, +pitch-up
    yaw_b = moment_body[:, 2]  # n_b, +nose-right

    q = 0.5 * rho * velocity * velocity  # [B]
    cl = lift / (q * s_ref_t)
    cd = drag / (q * s_ref_t)
    cy = side / (q * s_ref_t)
    # Roll/yaw nondimensionalize by span (b_ref); pitch by chord (c_ref).
    c_roll = roll_b / (q * s_ref_t * b_ref_t)
    cm = pitch_b / (q * s_ref_t * c_ref_t)
    c_yaw = yaw_b / (q * s_ref_t * b_ref_t)

    # Panel loading coefficient (delta-Cp across the thin surface).
    normal_force = (forces * normals).sum(dim=-1)  # [B, P]
    cp = normal_force / (q.view(batch, 1) * areas)

    return {
        "gamma": gamma,
        "cp": cp,
        "CL": cl,
        "CD": cd,
        "CY": cy,
        "Cl": c_roll,
        "CM": cm,  # back-compat alias of the pitching moment
        "Cm": cm,
        "Cn": c_yaw,
        "L": lift,
        "D": drag,
        "Y": side,
        "l_b": roll_b,
        "m_b": pitch_b,
        "n_b": yaw_b,
        "F_g": force_geom,  # [B, 3] total force, geometry axes
        "M_g": moment_geom,  # [B, 3] total moment about xyz_ref, geometry axes
        "F_b": force_body,
        "M_b": moment_body,
        "F_w": force_wind,
        "M_w": moment_wind,
        "forces": forces,  # [B, P, 3] geometry axes, for per-surface breakdown
        "moments": moments,  # [B, P, 3] about xyz_ref, geometry axes
        "vortex_centers": vortex_centers,
        "collocation": collocation,
        "normals": normals,
        "bound_legs": bound_legs,
        "areas": areas,
    }
