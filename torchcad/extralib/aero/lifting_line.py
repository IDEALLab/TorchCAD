"""Wing-facing linear lifting-line API: viscous-coupled span loading.

solve_wing_lifting_line lattices a trapezoidal_cst_wing into a single spanwise
row of horseshoes (one bound vortex per section at the quarter chord) and closes
each section with a 2D NeuralFoil polar instead of the thin-airfoil normal-flow
condition the VLM uses. This is a torch port of the *linear* path in
``aerosandbox.aerodynamics.aero_3D.lifting_line.LiftingLine.run`` (pinned slope
CLa = 2*pi, NeuralFoil CL0 at the geometric angle, one linear solve, then a
re-query of the polar at the induced-corrected angle for CD/CM).

The bridge between the 3D lattice and the 2D polars is the downwash: the
horseshoe AIC gives each section an induced angle, the section's effective angle
indexes its NeuralFoil polar, and Kutta-Joukowski ties the circulation back to
the sectional CL. Unlike the VLM this carries viscous (profile) drag and stall
onset through the polar, but it is a single-chordwise-strip model, so it has no
chordwise loading and is only valid on slender, lifting-surface wings.

============================================================================
!!  WARNING -- SWEEP-KINK FAILURE MODE  ====================================
============================================================================
This single-bound-vortex-per-strip lifting line is NOT reliable across a
spanwise SWEEP KINK: a station where the quarter-chord sweep angle changes
abruptly between adjacent sections (a cranked wing, a yehudi/glove break, or a
blended-wing-body). At such a kink it produces a localized, NON-PHYSICAL
sectional-Cl SPIKE -- on the order of 3x the neighboring strips -- on the
narrow panel immediately next to the break, worst on the more-swept side. The
span loading shows a hard discontinuity at the junction that has no physical
basis.

WHY IT HAPPENS. Each spanwise strip carries one straight bound vortex along its
own local quarter-chord, so the bound line is itself kinked at the junction.
The horseshoe core radius is fixed (not adaptive to panel size), and the
sectional Cl is read straight from a 2D NeuralFoil polar at the local induced
angle. Nothing in the method smooths the induced-angle discontinuity that the
kink creates, so the kink-adjacent strip sees a near-singular induced angle and
the polar dutifully returns a spurious Cl. Cosine paneling clusters a tiny
strip right at the break, which sharpens the spike; switching to linear spacing
softens it only ~20%, because the KINK -- not the paneling -- is the cause.

THIS IS INHERENT TO LIFTING-LINE THEORY, NOT A BUG. AeroSandbox's LiftingLine,
which this is a faithful port of, produces the identical spike and (as of this
writing) documents no caveat about it. Observed on the BWB example
(examples/aero/yaml/bwb_cst.yaml), whose c/4 sweep breaks 51.7deg -> 5.1deg ->
36.7deg at |y| = 0.15 and 0.25, giving a ~3x Cl spike at each junction.

WHAT TO DO. Use this method ONLY for slender, smoothly-tapered, mildly- and
continuously-swept wings. For cranked / kinked / blended-wing-body planforms,
use the VLM instead (solve_wing_vlm / solve_assembly_vlm): its full bound sheet
plus trailing wake resolves the kink and yields a smooth, trustworthy span
loading. Do not read the lifting-line span loading near a sweep break.
============================================================================

Section airfoils. The wing blends its root and tip CST weights linearly along
the span (the free CST point correspondence). Each section queries NeuralFoil
once with the weights interpolated at that section's spanwise midpoint, exactly
mirroring aerosandbox's subdivide-then-blend mesh.

Axes follow the VLM/aerosandbox convention (x downstream, y out the span, z up);
camber_grid emits the wing mirrored in x, so the viz negates x to overlay it on
the SDF mesh.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor

from ...core import Shape
from .atmosphere import dynamic_viscosity, isa
from .neuralfoil import predict_aero
from .wing import _signed_span_nodes, camber_grid

_DEG2RAD = math.pi / 180.0
_RAD2DEG = 180.0 / math.pi
_DEFAULT_CORE_RADIUS = 1e-8
_RHO_SEA_LEVEL = 1.225
_CL_ALPHA = 2.0 * math.pi  # thin-airfoil sectional lift slope [per rad]
# Reid-Hunsaker effective-lifting-line constants.
_REID_BLEND = 1.0  # blending distance, in units of the half span (MachUpX default)
# Trailing-vortex joint length, in units of the chord. MachUpX uses 0.15, but on
# swept wings the joints move the tip vortex inboard and push the tip strips past
# stall on the NeuralFoil polar, so Newton stalls. The blend alone already makes
# swept and V-shaped wings grid-convergent, so the joints are off.
_REID_JOINT = 0.0


@dataclass
class LiftingLineResult:
    """Result of a wing linear lifting-line solve.

    .. warning::
       The ``cl_sectional`` span loading carried here is NOT trustworthy near a
       spanwise SWEEP KINK: lifting line spikes the strip next to an abrupt c/4
       sweep break by ~3x (a hard, non-physical jump). Inherent to the method,
       not a bug. See the lifting_line module docstring; prefer the VLM for
       cranked / blended-wing-body planforms.

    Attributes:
        grid: [B, n_span + 1, 2, 3] single-chord camber grid (one flat LE->TE
            quad per section) in aerosandbox/VLM axes, or None if not requested.
        outputs: raw per-batch tensors. Scalar-per-wing keys: 'CL', 'CD', 'CDi',
            'CDp', 'CM', 'L', 'D'. Spanwise [B, n_span] keys: 'gamma',
            'cl_sectional', 'cd_sectional', 'cm_sectional', 'alpha_geometric',
            'alpha_induced', 'alpha_effective', 'chords', 'areas', 'span_y'.
            Geometry: 'vortex_centers', 'bound_legs', 'normals' [B, n_span, 3].
        velocity, alpha_deg, beta_deg: the operating point.
        align_trailing: whether the wake trails along the freestream.

    The CL/CD/.../CM properties return the first batch element as a float for
    easy printing; index ``outputs`` for the full batched tensors.
    """

    grid: Tensor | None
    outputs: dict[str, Tensor]
    velocity: float | Tensor = 0.0
    alpha_deg: float | Tensor = 0.0
    beta_deg: float | Tensor = 0.0
    align_trailing: bool = False

    @property
    def CL(self) -> float:
        return float(self.outputs["CL"][0])

    @property
    def CD(self) -> float:
        return float(self.outputs["CD"][0])

    @property
    def CDi(self) -> float:
        return float(self.outputs["CDi"][0])

    @property
    def CDp(self) -> float:
        return float(self.outputs["CDp"][0])

    @property
    def CM(self) -> float:
        return float(self.outputs["CM"][0])

    @property
    def L(self) -> float:
        return float(self.outputs["L"][0])

    @property
    def D(self) -> float:
        return float(self.outputs["D"][0])

    def add_to_plotter(
        self,
        plotter,
        *,
        cmap: str = "coolwarm",
        whiskers: bool = True,
        whisker_scale: float = 1.0,
    ):
        """Draw the span loading onto a plotter.

        Adds the quarter-chord bound line colored by sectional Cl, and (by
        default) one "lift whisker" per section: a bar rising along the section
        normal with length proportional to the sectional loading (Cl * chord),
        normalized so the most-loaded section reaches about one chord. The SDF
        mesh itself is drawn by the caller (e.g. CADProgram.visualize); this only
        adds the overlay, mirrored back into wing axes (negate x).

        Args:
            plotter: a PyVista Plotter to add actors to.
            cmap: diverging colormap for the sectional Cl (default 'coolwarm').
            whiskers: if True (default), draw the per-section lift whiskers.
            whisker_scale: multiplies the whisker length (1.0 = max whisker is
                about one chord long).

        Returns:
            The same plotter.
        """
        import numpy as np
        import pyvista as pv

        if self.grid is None:
            raise ValueError("LiftingLineResult has no grid; pass grid= when solving.")
        g = self.grid[0].detach().cpu().numpy().astype(np.float64)  # [ns1, 2, 3]
        # Quarter-chord polyline nodes (one per span station).
        qc = 0.75 * g[:, 0, :] + 0.25 * g[:, 1, :]  # [ns1, 3]
        qc[..., 0] *= -1.0  # aerosandbox axes -> wing/SDF axes
        ns1 = qc.shape[0]
        ns = ns1 - 1

        cl = self.outputs["cl_sectional"][0].detach().cpu().numpy()  # [ns]
        conn = np.empty((ns, 3), dtype=np.int64)
        conn[:, 0] = 2
        conn[:, 1] = np.arange(ns)
        conn[:, 2] = np.arange(1, ns1)
        line = pv.PolyData(qc, lines=conn.flatten())
        line.cell_data["Cl"] = cl
        cmin, cmax = float(cl.min()), float(cl.max())
        if cmax - cmin < 1e-9:  # near-uniform loading; avoid a degenerate range
            cmin, cmax = cmin - 1e-3, cmax + 1e-3
        plotter.add_mesh(
            line,
            scalars="Cl",
            cmap=cmap,
            clim=(cmin, cmax),
            line_width=4.0,
            scalar_bar_args={
                "title": "sectional Cl",
                "vertical": True,
                "position_x": 0.88,
                "position_y": 0.2,
                "width": 0.06,
                "height": 0.6,
            },
        )

        if whiskers:
            vc = self.outputs["vortex_centers"][0].detach().cpu().numpy()
            nrm = self.outputs["normals"][0].detach().cpu().numpy()
            chords = self.outputs["chords"][0].detach().cpu().numpy()
            load = cl * chords  # signed sectional loading
            scale = np.abs(load).max() + 1e-12
            chord_est = float(np.linalg.norm(g[:, 1, :] - g[:, 0, :], axis=-1).max())
            length = (load / scale) * chord_est * whisker_scale  # [ns], signed
            ends = vc + nrm * length[:, None]  # [ns, 3], aerosandbox axes
            starts = vc.copy()
            starts[..., 0] *= -1.0  # -> wing/SDF axes
            ends[..., 0] *= -1.0
            wpts = np.vstack([starts, ends]).astype(np.float64)
            wconn = np.array([[2, k, ns + k] for k in range(ns)], dtype=int).flatten()
            whisk = pv.PolyData(wpts, lines=wconn)
            whisk.cell_data["Cl"] = cl  # one whisker per section, share the line scale
            plotter.add_mesh(
                whisk,
                scalars="Cl",
                cmap=cmap,
                clim=(cmin, cmax),
                line_width=3.5,
                opacity=0.7,
                show_scalar_bar=False,
            )
        return plotter


def _as_batched(x: Tensor | float, batch: int, name: str, device, dtype) -> Tensor:
    """Coerce a [B] tensor or python scalar into a [B] tensor on the target device."""
    if isinstance(x, Tensor):
        if x.ndim != 1 or x.shape[0] != batch:
            raise ValueError(
                f"{name} must be a [B] tensor with B={batch}; got shape {tuple(x.shape)}."
            )
        return x.to(device=device, dtype=dtype)
    return torch.full((batch,), float(x), device=device, dtype=dtype)


def _span_midpoint_etas(
    n_span: int, spacing: str, symmetric: bool, device, dtype: torch.dtype
) -> Tensor:
    """Folded spanwise fractions |eta| at each section's midpoint.

    Matches camber_grid's span stations so the blended CST airfoil for a section
    is taken at the centroid of that section's panel. For a symmetric wing the
    stations are the mirrored [-1, 1] set (2*n_span panels); the absolute value
    selects the mirror-symmetric CST section for each, so the left and right
    halves carry matching airfoils.
    """
    nodes = _signed_span_nodes(n_span, spacing, symmetric, device, dtype)
    mid = 0.5 * (nodes[:-1] + nodes[1:])  # [n_span] or [2*n_span]
    return mid.abs()


def _assemble_result(
    *,
    grid: Tensor | None = None,
    vortex_centers: Tensor,
    bound_legs: Tensor,
    areas: Tensor,
    chords: Tensor,
    normals: Tensor,
    gamma: Tensor,
    velocities: Tensor,
    cl_sec: Tensor,
    cd_sec: Tensor,
    cm_sec: Tensor,
    alpha_geom: Tensor,
    alpha_induced: Tensor,
    alpha_eff: Tensor,
    rho: Tensor,
    velocity: Tensor,
    alpha_deg: Tensor,
    beta_deg: Tensor,
    align_trailing: bool,
    s_ref: Tensor | None = None,
    b_ref: Tensor | None = None,
    c_ref: Tensor | None = None,
    xyz_ref: Tensor | None = None,
    extra_outputs: dict[str, Tensor] | None = None,
) -> LiftingLineResult:
    """Build a LiftingLineResult from a converged circulation + section polars.

    Shared by the linear and nonlinear solvers: given the per-section
    circulation ``gamma``, the local velocity at each bound-leg center
    ``velocities`` (induced + freestream), and the section polar values, this
    forms the inviscid Kutta-Joukowski + profile + pitching forces and reduces
    them to CL/CD/CDi/CDp/CM. Everything keeps B as the leading dimension.
    """
    from .aerosandbox.aerodynamics.aero_3D.vortex_lattice_method import (
        _geometry_to_body,
        _geometry_to_wind,
    )

    batch = gamma.shape[0]
    v_mag = velocities.norm(dim=-1)  # [B, P]

    # Inviscid Kutta-Joukowski force per section.
    vi_cross_li = torch.cross(velocities, bound_legs, dim=-1)  # [B, P, 3]
    f_inviscid = rho.view(batch, 1, 1) * vi_cross_li * gamma.unsqueeze(-1)

    # Profile (viscous) force, aligned with the local velocity.
    f_profile = (
        0.5
        * rho.view(batch, 1, 1)
        * velocities
        * v_mag.unsqueeze(-1)
        * cd_sec.unsqueeze(-1)
        * areas.unsqueeze(-1)
    )  # [B, P, 3]

    # Pitching moment about each bound leg (its YZ projection), from the polar.
    bound_leg_yz = bound_legs.clone()
    bound_leg_yz[..., 0] = 0.0
    m_pitching = (
        0.5
        * rho.view(batch, 1, 1)
        * (v_mag**2).unsqueeze(-1)
        * cm_sec.unsqueeze(-1)
        * (chords**2).unsqueeze(-1)
        * bound_leg_yz
    )  # [B, P, 3]

    f_inviscid_total = f_inviscid.sum(dim=1)  # [B, 3]
    f_profile_total = f_profile.sum(dim=1)
    f_total = f_inviscid_total + f_profile_total

    # Moment reference point (defaults to the origin); the pitching couple
    # m_pitching is reference-independent so it is added after the arm cross.
    if xyz_ref is None:
        arm = vortex_centers
    else:
        arm = vortex_centers - xyz_ref.unsqueeze(1)
    f_sectional = f_inviscid + f_profile  # [B, P, 3]
    m_sectional = (
        torch.cross(arm, f_inviscid, dim=-1)
        + torch.cross(arm, f_profile, dim=-1)
        + m_pitching
    )  # [B, P, 3]
    m_total = m_sectional.sum(dim=1)  # [B, 3]

    # Axis conversions (ASB convention).
    f_body = _geometry_to_body(f_total)
    m_body = _geometry_to_body(m_total)
    f_wind = _geometry_to_wind(f_total, alpha_deg, beta_deg)
    m_wind = _geometry_to_wind(m_total, alpha_deg, beta_deg)
    lift = -f_wind[:, 2]
    drag = -f_wind[:, 0]
    side = f_wind[:, 1]  # Y
    drag_i = -_geometry_to_wind(f_inviscid_total, alpha_deg, beta_deg)[:, 0]
    drag_p = -_geometry_to_wind(f_profile_total, alpha_deg, beta_deg)[:, 0]
    roll_b = m_body[:, 0]  # l_b
    pitch_b = m_body[:, 1]  # m_b
    yaw_b = m_body[:, 2]  # n_b

    # Reference quantities. Single-wing solves pass a grid and let these default
    # (tip-to-tip span from the grid); a multi-surface assembly supplies its own
    # s_ref/b_ref/c_ref from its reference surface and omits the grid.
    if s_ref is None:
        s_ref = areas.sum(dim=1)
    if b_ref is None:
        if grid is not None:
            b_ref = grid[..., 1].amax(dim=(1, 2)) - grid[..., 1].amin(dim=(1, 2))
        else:
            b_ref = vortex_centers[..., 1].amax(dim=1) - vortex_centers[..., 1].amin(
                dim=1
            )
    if c_ref is None:
        c_ref = s_ref / b_ref
    q = 0.5 * rho * velocity * velocity  # [B]
    qs = q * s_ref

    cm = pitch_b / (qs * c_ref)
    outputs = {
        "gamma": gamma,
        "CL": lift / qs,
        "CD": drag / qs,
        "CDi": drag_i / qs,
        "CDp": drag_p / qs,
        "CY": side / qs,
        "Cl": roll_b / (qs * b_ref),
        "CM": cm,  # back-compat alias of the pitching moment
        "Cm": cm,
        "Cn": yaw_b / (qs * b_ref),
        "L": lift,
        "D": drag,
        "Y": side,
        "l_b": roll_b,
        "m_b": pitch_b,
        "n_b": yaw_b,
        "F_g": f_total,
        "M_g": m_total,
        "F_b": f_body,
        "M_b": m_body,
        "F_w": f_wind,
        "M_w": m_wind,
        "forces": f_sectional,  # [B, P, 3] geometry axes, for per-surface breakdown
        "moments": m_sectional,  # [B, P, 3] about xyz_ref, geometry axes
        "cl_sectional": cl_sec,
        "cd_sectional": cd_sec,
        "cm_sectional": cm_sec,
        "alpha_geometric": alpha_geom,
        "alpha_induced": alpha_induced,
        "alpha_effective": alpha_eff,
        "chords": chords,
        "areas": areas,
        "span_y": vortex_centers[..., 1],
        "vortex_centers": vortex_centers,
        "bound_legs": bound_legs,
        "normals": normals,
    }
    if extra_outputs is not None:
        outputs.update(extra_outputs)
    return LiftingLineResult(
        grid=grid,
        outputs=outputs,
        velocity=velocity,
        alpha_deg=alpha_deg,
        beta_deg=beta_deg,
        align_trailing=align_trailing,
    )


def _sectionize(wing: Shape, n_span: int, spacing: str) -> dict:
    """Per-section lifting-line geometry + airfoil weights for one surface.

    Bundles everything the linear and nonlinear solvers need that depends only
    on the wing (not the operating point): single-chord panel geometry, section
    chord vectors, and per-section CST (Kulfan) weights. Dicts from several
    surfaces concatenate along the section axis (dim=1) into one coupled
    lifting-line system; see solve_sections_linear.

    Args:
        wing: a Shape from trapezoidal_cst_wing or cst_wing (carries wing_params).
        n_span: number of spanwise sections (horseshoes).
        spacing: 'cosine' or 'linear'.

    Returns:
        Dict with 'grid', the panel-geometry arrays ('normals', 'left_vortex',
        'right_vortex', 'vortex_centers', 'bound_legs', 'areas'),
        'chord_vectors', 'chords', and a nested 'kulfan' dict of [B, P, ...]
        section-weight tensors.
    """
    from .aerosandbox.aerodynamics.aero_3D.vortex_lattice_method import (
        _panel_geometry,
    )

    sample = getattr(wing, "_sample_sections", None)
    if sample is None:
        raise ValueError(
            "lifting line requires a Shape built by trapezoidal_cst_wing or "
            "cst_wing (they expose the section CST weights via wing_params / "
            "providers). Got a shape without wing_params."
        )

    grid = camber_grid(wing, n_span=n_span, n_chord=1, spacing=spacing)
    device, dtype = grid.device, grid.dtype
    geom = _panel_geometry(grid)

    # Section chord vector = mid-TE - mid-LE (LE = chord index 0, TE = index 1).
    fl = grid[:, :-1, 0, :]
    bl = grid[:, :-1, 1, :]
    fr = grid[:, 1:, 0, :]
    br = grid[:, 1:, 1, :]
    chord_vectors = 0.5 * (bl + br) - 0.5 * (fl + fr)  # [B, P, 3]
    chords = chord_vectors.norm(dim=-1)  # [B, P]

    n_sec = chords.shape[1]
    symmetric = getattr(wing, "wing_symmetric", False)
    # Build the section etas from the original n_span (camber_grid doubles the
    # panel count for symmetric wings); folded |eta| matches the lattice above.
    eta = _span_midpoint_etas(n_span, spacing, symmetric, device, dtype)  # [P]
    if eta.shape[0] != n_sec:  # invariant: one airfoil sample per panel
        raise ValueError(
            f"section sampling produced {eta.shape[0]} etas for {n_sec} panels."
        )
    st = sample(eta)  # [B, P, ...]
    kulfan = {
        "upper_weights": st["upper_weights"],
        "lower_weights": st["lower_weights"],
        "leading_edge_weight": st["leading_edge_weight"],
        "TE_thickness": st["te_thickness"],
    }

    return {
        "grid": grid,
        "normals": geom["normals"],
        "left_vortex": geom["left_vortex"],
        "right_vortex": geom["right_vortex"],
        "vortex_centers": geom["vortex_centers"],
        "bound_legs": geom["bound_legs"],
        "areas": geom["areas"],
        "chord_vectors": chord_vectors,
        "chords": chords,
        "kulfan": kulfan,
    }


def _flatten_kulfan(kulfan: dict[str, Tensor], n: int) -> dict[str, Tensor]:
    """Fold the [B, P, ...] section weights into [B*P, ...] for predict_aero."""
    return {
        "upper_weights": kulfan["upper_weights"].reshape(n, -1),
        "lower_weights": kulfan["lower_weights"].reshape(n, -1),
        "leading_edge_weight": kulfan["leading_edge_weight"].reshape(n),
        "TE_thickness": kulfan["TE_thickness"].reshape(n),
    }


def solve_sections_linear(
    sections: dict,
    *,
    velocity: Tensor | float,
    alpha_deg: Tensor | float,
    beta_deg: Tensor | float = 0.0,
    rho: Tensor | float = _RHO_SEA_LEVEL,
    altitude: float = 0.0,
    model_size: str = "xlarge",
    vortex_core_radius: float = _DEFAULT_CORE_RADIUS,
    align_trailing_with_wind: bool = False,
    s_ref: Tensor | None = None,
    b_ref: Tensor | None = None,
    c_ref: Tensor | None = None,
    xyz_ref: Tensor | None = None,
    grid: Tensor | None = None,
) -> LiftingLineResult:
    """Linear viscous-coupled lifting line on a (possibly multi-surface) section set.

    The section axis may span several surfaces concatenated together; the AIC is
    built over all of them, so inter-surface downwash is captured automatically.
    Reference quantities default from ``grid`` for a single surface, or are
    supplied by the assembly from its reference surface.
    """
    from .aerosandbox.aerodynamics.aero_3D.singularities.uniform_strength_horseshoe_singularities import (
        calculate_induced_velocity_horseshoe,
    )
    from .aerosandbox.aerodynamics.aero_3D.vortex_lattice_method import (
        _freestream_direction_geometry,
    )

    normals = sections["normals"]  # [B, P, 3]
    left_v = sections["left_vortex"]
    right_v = sections["right_vortex"]
    vortex_centers = sections["vortex_centers"]
    bound_legs = sections["bound_legs"]
    areas = sections["areas"]  # [B, P]
    chords = sections["chords"]  # [B, P]
    batch, n_sec = areas.shape
    device, dtype = normals.device, normals.dtype

    velocity = _as_batched(velocity, batch, "velocity", device, dtype)
    alpha_deg = _as_batched(alpha_deg, batch, "alpha_deg", device, dtype)
    beta_deg = _as_batched(beta_deg, batch, "beta_deg", device, dtype)
    rho = _as_batched(rho, batch, "rho", device, dtype)

    # --- Operating point -----------------------------------------------------
    fs_dir = _freestream_direction_geometry(alpha_deg, beta_deg)  # [B, 3]
    fs_vel = fs_dir * velocity.unsqueeze(-1)  # [B, 3]
    if align_trailing_with_wind:
        trailing = fs_dir.view(batch, 1, 1, 3)
    else:
        trailing = torch.tensor([1.0, 0.0, 0.0], device=device, dtype=dtype)

    # Geometric angle of attack: angle between the freestream and the chord
    # plane (90 deg minus the freestream/normal angle). Carries twist + dihedral.
    fs_dot_n = (fs_dir.unsqueeze(1) * normals).sum(dim=-1).clamp(-1.0, 1.0)  # [B, P]
    alpha_geom = 90.0 - torch.arccos(fs_dot_n) * _RAD2DEG  # [B, P], degrees

    # Simple-sweep projection: cos of the angle between freestream and chordwise.
    wing_dir = bound_legs / bound_legs.norm(dim=-1, keepdim=True)
    local_forward = torch.cross(normals, wing_dir, dim=-1)
    cos_sweeps = (fs_dir.unsqueeze(1) * -local_forward).sum(dim=-1)  # [B, P]

    # Per-section Reynolds number (chord-based, swept-projected).
    alt_t = torch.full((), float(altitude), device=device, dtype=dtype)
    temp, _p, rho_isa = isa(alt_t)
    nu = dynamic_viscosity(temp) / rho_isa  # kinematic viscosity [m^2/s]
    Re = velocity.unsqueeze(-1) * chords / nu * cos_sweeps  # [B, P]

    # --- Section airfoil polars (NeuralFoil) ---------------------------------
    kulfan = _flatten_kulfan(sections["kulfan"], batch * n_sec)
    re_flat = Re.reshape(batch * n_sec)

    cl0 = predict_aero(
        kulfan,
        alpha=alpha_geom.reshape(batch * n_sec),
        Re=re_flat,
        model_size=model_size,
    )["CL"].reshape(batch, n_sec)  # [B, P]

    # --- Induced-velocity influence (AIC at the bound-leg centers) -----------
    field = vortex_centers.unsqueeze(2)  # [B, P, 1, 3]
    left_w = left_v.unsqueeze(1)  # [B, 1, P, 3]
    right_w = right_v.unsqueeze(1)
    unit_gamma = torch.ones((), device=device, dtype=dtype)
    induced_unit = calculate_induced_velocity_horseshoe(
        field,
        left_w,
        right_w,
        trailing,
        unit_gamma,
        vortex_core_radius,
    )  # [B, P, P, 3]
    aic = (induced_unit * normals.unsqueeze(2)).sum(dim=-1)  # [B, P, P]
    # Induced alpha [rad] per unit circulation.
    alpha_influence = aic / velocity.view(batch, 1, 1)  # [B, P, P]

    # --- Linear system: CLa * alpha_induced + CL0 == sectional CL(gamma) -----
    fs_cross_li = torch.cross(
        fs_vel.unsqueeze(1).expand_as(bound_legs), bound_legs, dim=-1
    )  # [B, P, 3]
    fs_cross_li_mag = fs_cross_li.norm(dim=-1)  # [B, P]
    v_perp = velocity.unsqueeze(-1) * cos_sweeps  # [B, P]
    diag = 2.0 * fs_cross_li_mag / v_perp**2 / areas  # [B, P]

    a_mat = alpha_influence * _CL_ALPHA - torch.diag_embed(diag)  # [B, P, P]
    b_vec = -cl0  # [B, P]
    gamma = torch.linalg.solve(a_mat, b_vec)  # [B, P]

    # --- Effective angle and viscous re-query --------------------------------
    alpha_induced = (
        torch.matmul(alpha_influence, gamma.unsqueeze(-1)).squeeze(-1) * _RAD2DEG
    )  # [B, P], degrees
    alpha_eff = alpha_geom + alpha_induced  # [B, P]

    aero = predict_aero(
        kulfan,
        alpha=alpha_eff.reshape(batch * n_sec),
        Re=re_flat,
        model_size=model_size,
    )
    cl_sec = aero["CL"].reshape(batch, n_sec)
    cd_sec = aero["CD"].reshape(batch, n_sec)
    cm_sec = aero["CM"].reshape(batch, n_sec)

    # --- Forces + coefficients (shared with the nonlinear solver) ------------
    induced_g = calculate_induced_velocity_horseshoe(
        field,
        left_w,
        right_w,
        trailing,
        gamma.unsqueeze(1),
        vortex_core_radius,
    )  # [B, P(field), P(source), 3]
    velocities = induced_g.sum(dim=2) + fs_vel.unsqueeze(1)  # [B, P, 3]

    return _assemble_result(
        grid=grid,
        vortex_centers=vortex_centers,
        bound_legs=bound_legs,
        areas=areas,
        chords=chords,
        normals=normals,
        gamma=gamma,
        velocities=velocities,
        cl_sec=cl_sec,
        cd_sec=cd_sec,
        cm_sec=cm_sec,
        alpha_geom=alpha_geom,
        alpha_induced=alpha_induced,
        alpha_eff=alpha_eff,
        rho=rho,
        velocity=velocity,
        alpha_deg=alpha_deg,
        beta_deg=beta_deg,
        align_trailing=align_trailing_with_wind,
        s_ref=s_ref,
        b_ref=b_ref,
        c_ref=c_ref,
        xyz_ref=xyz_ref,
    )


def solve_wing_lifting_line(
    wing: Shape,
    *,
    velocity: Tensor | float,
    alpha_deg: Tensor | float,
    beta_deg: Tensor | float = 0.0,
    rho: Tensor | float = _RHO_SEA_LEVEL,
    altitude: float = 0.0,
    n_span: int = 16,
    spacing: str = "cosine",
    model_size: str = "xlarge",
    vortex_core_radius: float = _DEFAULT_CORE_RADIUS,
    align_trailing_with_wind: bool = False,
) -> LiftingLineResult:
    """Solve the viscous-coupled linear lifting line on a trapezoidal_cst_wing.

    .. warning::
       UNRELIABLE ACROSS SPANWISE SWEEP KINKS (cranked / blended-wing-body
       planforms). At a station where the c/4 sweep changes abruptly it produces
       a spurious ~3x sectional-Cl spike on the strip next to the break. This is
       inherent to lifting-line theory (AeroSandbox shows it too), not a bug. For
       kinked planforms use the VLM (solve_wing_vlm) instead. See this module's
       docstring for the full failure-mode description.

    Args:
        wing: a Shape from trapezoidal_cst_wing (carries wing_params).
        velocity: freestream speed [m/s] (float or [B] tensor).
        alpha_deg: angle of attack [deg] (float or [B] tensor).
        beta_deg: sideslip [deg] (default 0).
        rho: air density [kg/m^3] for forces (default sea level).
        altitude: altitude [m] used only to set the kinematic viscosity for the
            per-section Reynolds number (default 0).
        n_span: number of spanwise sections (horseshoes).
        spacing: 'cosine' (clustered at root/tip) or 'linear'.
        model_size: NeuralFoil model size. The torch NeuralFoil port only ships
            the 'xlarge' network architecture, so this is effectively fixed.
        vortex_core_radius: Kaufmann core radius for filament desingularization.
        align_trailing_with_wind: trail the wake along the freestream instead of
            geometry +x.

    Returns:
        LiftingLineResult with the force coefficients and the span loading.
    """
    sections = _sectionize(wing, n_span, spacing)
    return solve_sections_linear(
        sections,
        velocity=velocity,
        alpha_deg=alpha_deg,
        beta_deg=beta_deg,
        rho=rho,
        altitude=altitude,
        model_size=model_size,
        vortex_core_radius=vortex_core_radius,
        align_trailing_with_wind=align_trailing_with_wind,
        grid=sections["grid"],
    )


def solve_wing_nonlinear_lifting_line(
    wing: Shape,
    *,
    velocity: Tensor | float,
    alpha_deg: Tensor | float,
    beta_deg: Tensor | float = 0.0,
    rho: Tensor | float = _RHO_SEA_LEVEL,
    altitude: float = 0.0,
    n_span: int = 16,
    spacing: str = "cosine",
    model_size: str = "xlarge",
    vortex_core_radius: float = _DEFAULT_CORE_RADIUS,
    align_trailing_with_wind: bool = False,
    max_iter: int = 30,
    tol: float = 1e-5,
    damping: float = 1.0,
) -> LiftingLineResult:
    """Solve the *nonlinear* lifting line on a trapezoidal_cst_wing.

    Unlike the linear solver (which pins CLa = 2*pi and does one linear solve),
    this drives the per-section residual

        R_i(Gamma) = Gamma_i * |V_i x l_i| * 2 / (V_perp_i**2 * area_i)
                     - CL_neuralfoil(alpha_eff_i(Gamma)) = 0

    to zero, where V_i = induced(Gamma) + freestream is the *full* local velocity
    at each bound-leg center and alpha_eff/sweep/Re are read from it. Because the
    NeuralFoil CL(alpha) is nonlinear, this captures stall onset. The root find is
    a batched Newton iteration warm-started from the linear solution; gradients
    are exact via the implicit function theorem (converge under no_grad, then take
    one grad-enabled Newton step). B stays the leading dimension throughout.

    .. warning::
       UNRELIABLE ACROSS SPANWISE SWEEP KINKS (cranked / blended-wing-body
       planforms). At a station where the c/4 sweep changes abruptly it produces
       a spurious ~3x sectional-Cl spike on the strip next to the break. This is
       inherent to lifting-line theory (AeroSandbox shows it too), not a bug. For
       kinked planforms use the VLM (solve_wing_vlm) instead. See this module's
       docstring for the full failure-mode description.

    Args:
        wing: a Shape from trapezoidal_cst_wing (carries wing_params).
        velocity: freestream speed [m/s] (float or [B] tensor).
        alpha_deg: angle of attack [deg] (float or [B] tensor).
        beta_deg: sideslip [deg] (default 0).
        rho: air density [kg/m^3] for forces (default sea level).
        altitude: altitude [m] used only to set the kinematic viscosity for the
            per-section Reynolds number (default 0).
        n_span: number of spanwise sections (horseshoes).
        spacing: 'cosine' (clustered at root/tip) or 'linear'.
        model_size: NeuralFoil model size (the port only ships 'xlarge').
        vortex_core_radius: Kaufmann core radius for filament desingularization.
        align_trailing_with_wind: trail the wake along the freestream instead of
            geometry +x.
        max_iter: maximum Newton iterations.
        tol: convergence tolerance on max|residual|.
        damping: Newton step damping (1.0 = full Newton).

    Returns:
        LiftingLineResult with the force coefficients and span loading.
        ``outputs`` additionally carries 'residual' [B, n_span] and scalar
        'n_iter' / 'converged' tensors.
    """
    sections = _sectionize(wing, n_span, spacing)
    return solve_sections_nonlinear(
        sections,
        velocity=velocity,
        alpha_deg=alpha_deg,
        beta_deg=beta_deg,
        rho=rho,
        altitude=altitude,
        model_size=model_size,
        vortex_core_radius=vortex_core_radius,
        align_trailing_with_wind=align_trailing_with_wind,
        max_iter=max_iter,
        tol=tol,
        damping=damping,
        grid=sections["grid"],
    )


def _span_coordinates(
    left: Tensor,
    right: Tensor,
    half_slices: list[tuple[int, int]],
    surface_slices: list[tuple[int, int]],
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Arc length of each bound node along its chain of halves, projected on y-z.

    Halves of one surface that share a node (a mirrored pair meets at the root)
    form one chain. Returns s_left, s_right, the span of each strip's half (all
    [B, P]) and a chain id per strip [P].
    """
    seg = (right[..., 1:] - left[..., 1:]).norm(dim=-1)  # [B, P]
    s_left = torch.zeros_like(seg)
    b_half = torch.zeros_like(seg)
    chain = torch.zeros(seg.shape[1], dtype=torch.long, device=seg.device)
    tol = 1e-9 * (1.0 + float(right.detach().abs().max()))

    def joins(a: tuple[int, int], b: tuple[int, int]) -> bool:
        """Does half b start at the node where half a ends?"""
        gap = right[0, a[1] - 1].detach() - left[0, b[0]].detach()
        return bool(gap.norm() < tol)

    n_chain = 0
    for s0, s1 in surface_slices:
        todo = [h for h in half_slices if s0 <= h[0] and h[1] <= s1]
        while todo:
            # Start a chain at a half that nothing in this surface leads into.
            half: tuple[int, int] | None = next(
                h for h in todo if not any(joins(o, h) for o in todo)
            )
            offset = torch.zeros_like(seg[:, 0])
            while half is not None:
                todo.remove(half)
                h0, h1 = half
                cum = torch.cumsum(seg[:, h0:h1], dim=1)
                s_left[:, h0:h1] = offset.unsqueeze(1) + cum - seg[:, h0:h1]
                b_half[:, h0:h1] = cum[:, -1:]
                chain[h0:h1] = n_chain
                offset = offset + cum[:, -1]
                half = next((h for h in todo if joins(half, h)), None)
            n_chain += 1
    return s_left, s_left + seg, b_half, chain


def _reid_effective_horseshoes(
    vortex_centers: Tensor,
    left: Tensor,
    right: Tensor,
    bound_legs: Tensor,
    aft: Tensor,
    chords: Tensor,
    half_slices: list[tuple[int, int]],
    surface_slices: list[tuple[int, int]],
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Reid-Hunsaker effective lifting line, one per control point.

    Goates & Hunsaker, "Practical Implementation of a General Numerical
    Lifting-Line Method", AIAA SciTech 2021; ported from MachUpX
    (airplane.py, reid_corrections). For control point i, the bound nodes of
    its own chain are blended toward the straight line through i along i's
    tangent (Gaussian weight in span distance), and every trailing leg starts
    with a joint of length _REID_JOINT*chord, perpendicular to that line (off
    by default, see _REID_JOINT). Without the blend,
    control points next to a kink (swept root, V-tail apex) see a singular
    velocity from the other half's bound legs and the solve does not converge
    in n_span. Straight wings come out unchanged.

    Returns left, right, left_joint, right_joint nodes, each [B, P_field, P_src, 3].
    """
    s_left, s_right, b_half, chain = _span_coordinates(
        left, right, half_slices, surface_slices
    )
    s_c = 0.5 * (s_left + s_right)  # [B, P]
    tangent = bound_legs / bound_legs[..., 1:].norm(dim=-1, keepdim=True)
    cos_sweep = 1.0 / torch.sqrt(1.0 + tangent[..., 0] ** 2)
    sigma = (2.0 / (b_half * _REID_BLEND * cos_sweep)) ** 2  # [B, P]
    same_chain = (chain.unsqueeze(1) == chain.unsqueeze(0)).to(left.dtype)

    def blend(nodes: Tensor, s_nodes: Tensor) -> Tensor:
        ds = s_nodes.unsqueeze(1) - s_c.unsqueeze(2)  # [B, P_field, P_src]
        straight = vortex_centers.unsqueeze(2) + tangent.unsqueeze(2) * ds.unsqueeze(-1)
        w = (torch.exp(-sigma.unsqueeze(2) * ds * ds) * same_chain).unsqueeze(-1)
        return straight * w + nodes.unsqueeze(1) * (1.0 - w)

    left_eff = blend(left, s_left)
    right_eff = blend(right, s_right)

    # Joint direction: the chord direction (aft) made perpendicular to the
    # effective bound leg.
    leg = right_eff - left_eff
    leg = leg / leg.norm(dim=-1, keepdim=True)
    aft = aft.unsqueeze(1)  # [B, 1, P_src, 3]
    u_j = aft - (aft * leg).sum(dim=-1, keepdim=True) * leg
    u_j = u_j / u_j.norm(dim=-1, keepdim=True)
    joint = (_REID_JOINT * chords).unsqueeze(1).unsqueeze(-1) * u_j
    return left_eff, right_eff, left_eff + joint, right_eff + joint


def _jointed_horseshoe_velocity(
    field: Tensor,
    left: Tensor,
    right: Tensor,
    left_joint: Tensor,
    right_joint: Tensor,
    trailing_dir: Tensor,
    gamma: Tensor,
    core_radius: float,
) -> Tensor:
    """Induced velocity of horseshoes inf -> left_joint -> left -> right -> right_joint -> inf.

    Same Biot-Savart terms and Kaufmann core as
    calculate_induced_velocity_horseshoe, with two extra finite segments.
    """

    def smoothed_inv(x: Tensor) -> Tensor:
        if core_radius == 0:
            return 1.0 / x
        return x / (x * x + core_radius * core_radius)

    def segment(a: Tensor, b: Tensor) -> Tensor:
        """Finite filament from (field - a) to (field - b)."""
        na, nb = a.norm(dim=-1), b.norm(dim=-1)
        k = (smoothed_inv(na) + smoothed_inv(nb)) * smoothed_inv(
            na * nb + (a * b).sum(-1)
        )
        return torch.cross(a, b, dim=-1) * k.unsqueeze(-1)

    def trailing(a: Tensor) -> Tensor:
        """Semi-infinite filament from infinity (along -u) into (field - a)."""
        u = trailing_dir.expand_as(a)
        na = a.norm(dim=-1)
        k = smoothed_inv(na) * smoothed_inv(na - (a * u).sum(-1))
        return torch.cross(a, u, dim=-1) * k.unsqueeze(-1)

    a, b = field - left, field - right
    aj, bj = field - left_joint, field - right_joint
    vel = segment(aj, a) + segment(a, b) + segment(b, bj) + trailing(aj) - trailing(bj)
    return (gamma / (4.0 * math.pi)).unsqueeze(-1) * vel


def solve_sections_nonlinear(
    sections: dict,
    *,
    velocity: Tensor | float,
    alpha_deg: Tensor | float,
    beta_deg: Tensor | float = 0.0,
    rho: Tensor | float = _RHO_SEA_LEVEL,
    altitude: float = 0.0,
    model_size: str = "xlarge",
    vortex_core_radius: float = _DEFAULT_CORE_RADIUS,
    align_trailing_with_wind: bool = False,
    max_iter: int = 30,
    tol: float = 1e-5,
    damping: float = 1.0,
    s_ref: Tensor | None = None,
    b_ref: Tensor | None = None,
    c_ref: Tensor | None = None,
    xyz_ref: Tensor | None = None,
    grid: Tensor | None = None,
    half_slices: list[tuple[int, int]] | None = None,
    surface_slices: list[tuple[int, int]] | None = None,
    reid_corrections: bool = True,
) -> LiftingLineResult:
    """Nonlinear lifting line on a (possibly multi-surface) section set.

    The section axis may span several surfaces; the induced velocity each
    horseshoe sees includes every other surface's, so stall onset and
    inter-surface downwash are captured in one coupled Newton solve. Warm-started
    from solve_sections_linear on the same sections.

    With reid_corrections (default), each control point sees its own surface
    through the Reid-Hunsaker effective lifting line (see
    _reid_effective_horseshoes); this makes swept and V-shaped wings converge
    in n_span. half_slices / surface_slices give the (start, end) section range
    of each half and each surface; None means one surface with one half.
    """
    from torch.autograd.functional import jacobian as _jacobian

    from .aerosandbox.aerodynamics.aero_3D.singularities.uniform_strength_horseshoe_singularities import (
        calculate_induced_velocity_horseshoe,
    )
    from .aerosandbox.aerodynamics.aero_3D.vortex_lattice_method import (
        _freestream_direction_geometry,
    )

    normals = sections["normals"]  # [B, P, 3]
    left_v = sections["left_vortex"]
    right_v = sections["right_vortex"]
    vortex_centers = sections["vortex_centers"]
    bound_legs = sections["bound_legs"]
    areas = sections["areas"]  # [B, P]
    chords = sections["chords"]  # [B, P]
    batch, n_sec = areas.shape
    device, dtype = normals.device, normals.dtype

    velocity = _as_batched(velocity, batch, "velocity", device, dtype)
    alpha_deg = _as_batched(alpha_deg, batch, "alpha_deg", device, dtype)
    beta_deg = _as_batched(beta_deg, batch, "beta_deg", device, dtype)
    rho = _as_batched(rho, batch, "rho", device, dtype)

    fs_dir = _freestream_direction_geometry(alpha_deg, beta_deg)  # [B, 3]
    fs_vel = fs_dir * velocity.unsqueeze(-1)  # [B, 3]
    if align_trailing_with_wind:
        trailing = fs_dir.view(batch, 1, 1, 3)
    else:
        trailing = torch.tensor([1.0, 0.0, 0.0], device=device, dtype=dtype)

    # Geometric angle (freestream-based) kept for the output only.
    fs_dot_n = (fs_dir.unsqueeze(1) * normals).sum(dim=-1).clamp(-1.0, 1.0)
    alpha_geom = 90.0 - torch.arccos(fs_dot_n) * _RAD2DEG  # [B, P]

    wing_dir = bound_legs / bound_legs.norm(dim=-1, keepdim=True)
    local_forward = torch.cross(normals, wing_dir, dim=-1)  # [B, P, 3]

    alt_t = torch.full((), float(altitude), device=device, dtype=dtype)
    temp, _p, rho_isa = isa(alt_t)
    nu = dynamic_viscosity(temp) / rho_isa  # kinematic viscosity

    kulfan = _flatten_kulfan(sections["kulfan"], batch * n_sec)

    field = vortex_centers.unsqueeze(2)  # [B, P, 1, 3]
    left_w = left_v.unsqueeze(1)  # [B, 1, P, 3]
    right_w = right_v.unsqueeze(1)
    if reid_corrections:
        whole = [(0, n_sec)]
        reid_nodes = _reid_effective_horseshoes(
            vortex_centers,
            left_v,
            right_v,
            bound_legs,
            -local_forward,
            chords,
            half_slices or whole,
            surface_slices or whole,
        )  # 4 x [B, P(field), P(source), 3]

    def _velocities(gamma: Tensor) -> Tensor:
        """Full local velocity at each bound-leg center: induced(gamma) + free."""
        if reid_corrections:
            induced = _jointed_horseshoe_velocity(
                field, *reid_nodes, trailing, gamma.unsqueeze(1), vortex_core_radius
            )
        else:
            induced = calculate_induced_velocity_horseshoe(
                field,
                left_w,
                right_w,
                trailing,
                gamma.unsqueeze(1),
                vortex_core_radius,
            )  # [B, P(field), P(source), 3]
        return induced.sum(dim=2) + fs_vel.unsqueeze(1)  # [B, P, 3]

    def _section_polar(velocities: Tensor):
        """Effective angle/sweep/Re from the local velocity -> NeuralFoil polar."""
        v_mag = velocities.norm(dim=-1)  # [B, P]
        v_dir = velocities / v_mag.unsqueeze(-1)
        cos_n = (v_dir * normals).sum(dim=-1).clamp(-1.0, 1.0)
        alpha_eff = 90.0 - torch.arccos(cos_n) * _RAD2DEG  # [B, P]
        cos_sweep = (v_dir * -local_forward).sum(dim=-1)  # [B, P]
        re = (v_mag * chords / nu * cos_sweep).reshape(batch * n_sec)
        aero = predict_aero(
            kulfan,
            alpha=alpha_eff.reshape(batch * n_sec),
            Re=re,
            model_size=model_size,
        )
        cl = aero["CL"].reshape(batch, n_sec)
        cd = aero["CD"].reshape(batch, n_sec)
        cm = aero["CM"].reshape(batch, n_sec)
        return cl, cd, cm, alpha_eff, v_mag, cos_sweep

    def residual(gamma: Tensor) -> Tensor:
        """Per-section Kutta-Joukowski vs NeuralFoil-CL mismatch. [B, P] -> [B, P]."""
        velocities = _velocities(gamma)
        cl, _cd, _cm, _ae, v_mag, cos_sweep = _section_polar(velocities)
        vi_cross_li_mag = torch.cross(velocities, bound_legs, dim=-1).norm(dim=-1)
        v_perp = v_mag * cos_sweep
        return gamma * vi_cross_li_mag * 2.0 / v_perp**2 / areas - cl

    # --- Warm start from the linear solution (same sections) -----------------
    with torch.no_grad():
        gamma = (
            solve_sections_linear(
                sections,
                velocity=velocity,
                alpha_deg=alpha_deg,
                beta_deg=beta_deg,
                rho=rho,
                altitude=altitude,
                model_size=model_size,
                vortex_core_radius=vortex_core_radius,
                align_trailing_with_wind=align_trailing_with_wind,
                grid=grid,
            )
            .outputs["gamma"]
            .detach()
            .clone()
        )
        if reid_corrections:
            # The linear solution satisfies A @ gamma = -CL0 with the plain
            # influences. Re-solve the same system with the effective (Reid)
            # influences, so Newton starts from the linearization of the
            # residual it solves: gamma_reid = A_reid^-1 @ (A @ gamma).
            unit = torch.ones((), device=device, dtype=dtype)
            aic = calculate_induced_velocity_horseshoe(
                field, left_w, right_w, trailing, unit, vortex_core_radius
            )
            aic_reid = _jointed_horseshoe_velocity(
                field, *reid_nodes, trailing, unit, vortex_core_radius
            )
            scale = _CL_ALPHA / velocity.view(batch, 1, 1)
            cos_fs = (fs_dir.unsqueeze(1) * -local_forward).sum(dim=-1)
            fs_cross_li = torch.cross(
                fs_vel.unsqueeze(1).expand_as(bound_legs), bound_legs, dim=-1
            ).norm(dim=-1)
            diag = torch.diag_embed(
                2.0 * fs_cross_li / (velocity.unsqueeze(-1) * cos_fs) ** 2 / areas
            )
            a_mat = (aic * normals.unsqueeze(2)).sum(dim=-1) * scale - diag
            a_reid = (aic_reid * normals.unsqueeze(2)).sum(dim=-1) * scale - diag
            gamma = torch.linalg.solve(a_reid, a_mat @ gamma.unsqueeze(-1)).squeeze(-1)

    def _block_jacobian(gamma_pt: Tensor) -> Tensor:
        """Per-wing Newton Jacobian dR/dgamma, block-diagonal in B -> [B, P, P]."""
        full = _jacobian(residual, gamma_pt)  # [B, P, B, P]
        return torch.diagonal(full, dim1=0, dim2=2).permute(2, 0, 1)

    # --- Batched Newton (no autograd through the iterations) -----------------
    n_iter = 0
    res_max = residual(gamma).abs().max().detach()
    for _ in range(max_iter):
        if res_max < tol:
            break
        jac = _block_jacobian(gamma)  # [B, P, P]
        with torch.no_grad():
            r = residual(gamma)  # [B, P]
            gamma = gamma - damping * torch.linalg.solve(jac, r)
            res_max = residual(gamma).abs().max()
        n_iter += 1
    converged = res_max < tol

    # --- One grad-enabled Newton step -> implicit-function-theorem gradients --
    gamma_star = gamma.detach()
    jac = _block_jacobian(gamma_star).detach()  # [B, P, P]
    gamma = gamma_star - torch.linalg.solve(jac, residual(gamma_star))

    # --- Final state + forces (differentiable) -------------------------------
    velocities = _velocities(gamma)
    cl_sec, cd_sec, cm_sec, alpha_eff, _vmag, _cs = _section_polar(velocities)
    alpha_induced = alpha_eff - alpha_geom

    return _assemble_result(
        grid=grid,
        vortex_centers=vortex_centers,
        bound_legs=bound_legs,
        areas=areas,
        chords=chords,
        normals=normals,
        gamma=gamma,
        velocities=velocities,
        cl_sec=cl_sec,
        cd_sec=cd_sec,
        cm_sec=cm_sec,
        alpha_geom=alpha_geom,
        alpha_induced=alpha_induced,
        alpha_eff=alpha_eff,
        rho=rho,
        velocity=velocity,
        alpha_deg=alpha_deg,
        beta_deg=beta_deg,
        align_trailing=align_trailing_with_wind,
        s_ref=s_ref,
        b_ref=b_ref,
        c_ref=c_ref,
        extra_outputs={
            "residual": residual(gamma_star).detach(),
            "n_iter": torch.tensor(n_iter, device=device),
            "converged": converged.detach(),
        },
    )
