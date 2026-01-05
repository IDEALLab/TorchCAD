"""Wing-facing VLM API: solve a trapezoidal_cst_wing and visualize the result.

solve_wing_vlm wraps camber_grid + solve_vlm into one call and returns a
VLMResult holding the force coefficients and the panel loading. The result can
draw itself onto a PyVista plotter (panels colored by delta-Cp + trailing wake),
which is how CADProgram.visualize(..., vlm=result) overlays it on the SDF mesh.

The camber grid is in aerosandbox/VLM axes (x downstream); the SDF is in wing
axes (leading edge at +x). The two differ by a sign flip in x, so the panels and
wake are mirrored back (negate x) to sit on the SDF mesh.
"""

from __future__ import annotations

from dataclasses import dataclass

from torch import Tensor

from ...core import Shape
from .wing import camber_grid


@dataclass
class VLMResult:
    """Result of a wing VLM solve.

    Attributes:
        grid: [B, n_span + 1, n_chord + 1, 3] camber grid passed to solve_vlm.
        outputs: the raw dict returned by solve_vlm (per-batch tensors).
        velocity, alpha_deg, beta_deg: the operating point, retained so the
            result can re-evaluate the induced velocity field (e.g. to trace
            streamlines for visualization).
        align_trailing: whether the wake trails along the freestream (matches
            the solve's ``align_trailing_with_wind``).

    The CL/CD/CM/L/D properties return the first batch element as a float for
    easy printing; index ``outputs`` directly for the full batched tensors.
    """

    grid: Tensor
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
    def CM(self) -> float:
        return float(self.outputs["CM"][0])

    @property
    def CY(self) -> float:
        return float(self.outputs["CY"][0])

    @property
    def Cl(self) -> float:
        return float(self.outputs["Cl"][0])

    @property
    def Cn(self) -> float:
        return float(self.outputs["Cn"][0])

    @property
    def L(self) -> float:
        return float(self.outputs["L"][0])

    @property
    def D(self) -> float:
        return float(self.outputs["D"][0])

    @property
    def cp(self) -> Tensor:
        return self.outputs["cp"]

    def add_to_plotter(
        self,
        plotter,
        *,
        cmap: str = "coolwarm",
        wake_length=None,
        streamlines: bool = True,
        field: dict | None = None,
    ):
        """Draw the camber panels (delta-Cp) and the wake onto a plotter.

        The SDF mesh itself is drawn by the caller (e.g. CADProgram.visualize);
        this only adds the VLM overlay. Panels are mirrored back into wing axes
        (negate x) so they sit on that mesh.

        Args:
            plotter: a PyVista Plotter to add actors to.
            cmap: diverging colormap for the panel delta-Cp (default 'coolwarm').
            wake_length: wake length in model units; defaults to ~3 chords.
            streamlines: if True (default), trace and draw curved streamlines
                through the induced velocity field (seeded at the trailing
                edge). If False, draw the straight frozen-wake filaments
                instead.

        Returns:
            The same plotter.
        """
        import numpy as np
        import pyvista as pv

        g = self.grid[0].detach().cpu().numpy().astype(np.float64)  # [ns1, nc1, 3]
        g[..., 0] *= -1.0  # aerosandbox axes -> wing/SDF axes
        ns1, nc1, _ = g.shape
        ns, nc = ns1 - 1, nc1 - 1

        chord_est = float(np.linalg.norm(g[:, -1, :] - g[:, 0, :], axis=-1).max())
        if wake_length is None:
            wake_length = 2.5 * chord_est

        # Camber panels colored by delta-Cp. Quads are emitted in the same
        # (span-outer, chord-inner) order solve_vlm flattens panels, so cp aligns.
        verts = g.reshape(-1, 3)

        def vid(i: int, j: int) -> int:
            return i * nc1 + j

        quads = np.array(
            [
                [4, vid(i, j), vid(i, j + 1), vid(i + 1, j + 1), vid(i + 1, j)]
                for i in range(ns)
                for j in range(nc)
            ],
            dtype=int,
        ).flatten()
        panels = pv.PolyData(verts, quads)
        cp = self.outputs["cp"][0].detach().cpu().numpy()
        panels.cell_data["dCp"] = cp
        cmin, cmax = float(cp.min()), float(cp.max())
        if cmax - cmin < 1e-9:  # near-uniform loading; avoid a degenerate range
            cmin, cmax = cmin - 1e-3, cmax + 1e-3
        plotter.add_mesh(
            panels,
            scalars="dCp",
            cmap=cmap,
            clim=(cmin, cmax),
            show_edges=True,
            scalar_bar_args={
                "title": "delta Cp",
                "vertical": True,
                "position_x": 0.88,
                "position_y": 0.2,
                "width": 0.06,
                "height": 0.6,
            },
        )

        if streamlines:
            # Curved streamlines traced through the induced velocity field.
            traj = (
                self.streamlines(length=wake_length, field=field).detach().cpu().numpy()
            )
            traj = traj.astype(np.float64)
            traj[..., 0] *= -1.0  # aerosandbox axes -> wing/SDF axes
            m, s, _ = traj.shape
            sl_pts = traj.reshape(-1, 3)
            conn = np.empty((m, s + 1), dtype=int)
            conn[:, 0] = s
            conn[:, 1:] = np.arange(m * s).reshape(m, s)
            sl = pv.PolyData(sl_pts, lines=conn.flatten())
            plotter.add_mesh(sl, color="#9b5de5", line_width=1.0, opacity=0.5)
        else:
            # Straight frozen-wake filaments: from each TE corner downstream.
            te = g[:, -1, :]
            ends = te + np.array([-wake_length, 0.0, 0.0])
            wake_pts = np.vstack([te, ends])
            wake_lines = np.array(
                [[2, k, ns1 + k] for k in range(ns1)], dtype=int
            ).flatten()
            wake = pv.PolyData(wake_pts, lines=wake_lines)
            plotter.add_mesh(wake, color="black", line_width=1.5, opacity=0.4)
        return plotter

    def streamlines(
        self,
        *,
        n_steps: int = 120,
        length=None,
        core_radius: float = 1e-8,
        field: dict | None = None,
    ) -> Tensor:
        """Trace streamlines through the solved induced velocity field.

        Seeds one streamline per span station at the trailing-edge panel
        midpoints and forward-Euler integrates downstream with a fixed
        arc-length step. Detached from autograd: this is a visualization
        artifact, not part of the differentiable solve.

        Args:
            n_steps: number of integration steps per streamline.
            length: total streamline length in model units; defaults to ~3
                chords.
            core_radius: Kaufmann core radius for the filament velocity eval.
            field: optional outputs dict (with ``vortex_centers``,
                ``bound_legs``, ``gamma``) to trace through instead of this
                result's own panels. Used by the assembly so each surface's
                streamlines see *every* surface's vortices (otherwise the
                cancelling legs of an adjacent mirrored half are missing and a
                spurious vortex appears at the symmetry plane). Seeds still come
                from this result's trailing edge.

        Returns:
            [n_seeds, n_steps + 1, 3] streamline points in aerosandbox/VLM axes
            (x downstream). The caller negates x to overlay the wing/SDF mesh.
        """
        import torch

        from .aerosandbox.aerodynamics.aero_3D.singularities.uniform_strength_horseshoe_singularities import (
            calculate_induced_velocity_horseshoe,
        )
        from .aerosandbox.aerodynamics.aero_3D.vortex_lattice_method import (
            _freestream_direction_geometry,
        )

        with torch.no_grad():
            grid = self.grid
            device, dtype = grid.device, grid.dtype

            chord_est = (grid[0, :, -1, :] - grid[0, :, 0, :]).norm(dim=-1).max()
            if length is None:
                length = 3.0 * float(chord_est)
            step = length / n_steps

            te = grid[0, :, -1, :]  # [n_span + 1, 3]
            seeds = 0.5 * (te[:-1] + te[1:])  # TE panel midpoints, between filaments

            def _scal(x):
                if isinstance(x, torch.Tensor):
                    return x.reshape(-1)[0].to(device=device, dtype=dtype)
                return torch.tensor(float(x), device=device, dtype=dtype)

            vel = _scal(self.velocity)
            fs_dir = _freestream_direction_geometry(
                _scal(self.alpha_deg).view(1), _scal(self.beta_deg).view(1)
            )[0]  # [3]
            fs_vel = fs_dir * vel
            trailing = (
                fs_dir
                if self.align_trailing
                else torch.tensor([1.0, 0.0, 0.0], device=device, dtype=dtype)
            )

            src = field if field is not None else self.outputs
            vc = src["vortex_centers"][0]
            bl = src["bound_legs"][0]
            left_v = (vc - 0.5 * bl).view(1, 1, -1, 3)
            right_v = (vc + 0.5 * bl).view(1, 1, -1, 3)
            gamma = src["gamma"][0].view(1, 1, -1)

            def velocity_at(pts: Tensor) -> Tensor:
                induced = calculate_induced_velocity_horseshoe(
                    pts.view(1, -1, 1, 3),
                    left_v,
                    right_v,
                    trailing,
                    gamma,
                    core_radius,
                )  # [1, M, P, 3]
                return induced.sum(dim=2)[0] + fs_vel

            pts = seeds.clone()
            traj = [pts.clone()]
            for _ in range(n_steps):
                v = velocity_at(pts)
                v = v / (v.norm(dim=-1, keepdim=True) + 1e-12)
                pts = pts + step * v
                traj.append(pts.clone())

            return torch.stack(traj, dim=1)  # [n_seeds, n_steps + 1, 3]


def solve_wing_vlm(
    wing: Shape,
    *,
    velocity,
    alpha_deg,
    beta_deg=0.0,
    rho: float = 1.225,
    n_span: int = 16,
    n_chord: int = 8,
    spacing: str = "cosine",
) -> VLMResult:
    """Build a trapezoidal_cst_wing's camber grid and run the inviscid VLM.

    Args:
        wing: a Shape from trapezoidal_cst_wing (carries wing_params).
        velocity: freestream speed [m/s] (float or [B] tensor).
        alpha_deg: angle of attack [deg] (float or [B] tensor).
        beta_deg: sideslip [deg] (default 0).
        rho: air density [kg/m^3] (default 1.225).
        n_span, n_chord: panel counts for the camber grid.
        spacing: 'cosine' or 'linear' grid spacing.

    Returns:
        VLMResult with the force coefficients and panel loading.
    """
    from .aerosandbox.aerodynamics.aero_3D.vortex_lattice_method import solve_vlm

    grid = camber_grid(wing, n_span=n_span, n_chord=n_chord, spacing=spacing)
    outputs = solve_vlm(
        grid, velocity=velocity, alpha_deg=alpha_deg, beta_deg=beta_deg, rho=rho
    )
    return VLMResult(
        grid=grid,
        outputs=outputs,
        velocity=velocity,
        alpha_deg=alpha_deg,
        beta_deg=beta_deg,
    )
