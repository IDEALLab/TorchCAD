"""Matplotlib-based composite slice renderers for snapshot diagnostics.

Produces two PNGs per snapshot, both arranged as a 3 (planes) x 9 (stations)
grid:

- ``field.png``     — SDF heatmap (RdBu colormap, blue=outside, red=inside)
                      with a bold zero contour overlay.
- ``occupancy.png`` — per-body filled regions at alpha=0.4, colored from the
                      shared multi-body palette, with a matplotlib legend.

Designed for an LLM agent to inspect *internal* geometry of a YAML program
that the surface views can't show.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from torchcad.core import Shape
    from torchcad.program import CADProgram


PLANES: tuple[str, ...] = ("xy", "xz", "yz")
STATION_FRACTIONS: tuple[float, ...] = (
    0.1,
    0.2,
    0.3,
    0.4,
    0.5,
    0.6,
    0.7,
    0.8,
    0.9,
)

# (fixed_axis_idx, u_axis_idx, v_axis_idx) for each plane.
# u is the horizontal screen axis, v is vertical.
_PLANE_AXES: dict[str, tuple[int, int, int]] = {
    "xy": (2, 0, 1),  # fixed z, vary x (u), y (v)
    "xz": (1, 0, 2),  # fixed y, vary x (u), z (v)
    "yz": (0, 1, 2),  # fixed x, vary y (u), z (v)
}
_PERP_AXIS_NAME: dict[str, str] = {"xy": "z", "xz": "y", "yz": "x"}

# Match the same palette PyVista uses so single-body / multi-body coloring
# stays consistent across snapshot outputs.
PALETTE: tuple[str, ...] = (
    "lightgrey",
    "steelblue",
    "coral",
    "mediumseagreen",
    "orchid",
    "goldenrod",
    "slategrey",
    "tomato",
)


def _bodies(prog: CADProgram) -> list[tuple[str, Shape]]:
    """Return [(name, Shape), ...] for the program. Single-body uses 'output'."""
    if prog._shapes is not None:
        return list(prog._shapes.items())
    assert prog._shape is not None, "program has neither _shape nor _shapes"
    name = prog.config.get("output", "output")
    if not isinstance(name, str):
        name = "output"
    return [(name, prog._shape)]


def _sample_plane(
    shape: Shape,
    plane: str,
    station_value: float,
    xyz_min: tuple[float, float, float],
    xyz_max: tuple[float, float, float],
    resolution: int,
) -> tuple[Tensor, tuple[float, float, float, float]]:
    """Evaluate ``shape`` on a 2D grid at ``plane`` / ``station_value``.

    Returns:
        sdf: [resolution, resolution] float tensor of SDF values, with axis 0
             being the v-axis (vertical) and axis 1 the u-axis (horizontal).
        extent: (u_min, u_max, v_min, v_max) for matplotlib imshow ``extent=``.
    """
    fixed_axis, u_axis, v_axis = _PLANE_AXES[plane]
    u_min, u_max = xyz_min[u_axis], xyz_max[u_axis]
    v_min, v_max = xyz_min[v_axis], xyz_max[v_axis]
    u = torch.linspace(u_min, u_max, resolution)
    v = torch.linspace(v_min, v_max, resolution)
    V, U = torch.meshgrid(v, u, indexing="ij")  # [H, W]
    points = torch.zeros(resolution, resolution, 3)
    points[..., u_axis] = U
    points[..., v_axis] = V
    points[..., fixed_axis] = station_value
    points_flat = points.reshape(1, -1, 3)
    sdf = shape(points_flat).reshape(resolution, resolution)
    # batch=1 collapses inside Shape.__call__; output is [1, N] → reshape OK.
    return sdf.detach(), (u_min, u_max, v_min, v_max)


def _stations_for_plane(
    plane: str,
    xyz_min: tuple[float, float, float],
    xyz_max: tuple[float, float, float],
) -> list[float]:
    """Return the 5 station values along the plane's perpendicular axis."""
    fixed_axis = _PLANE_AXES[plane][0]
    lo, hi = xyz_min[fixed_axis], xyz_max[fixed_axis]
    span = hi - lo
    return [lo + frac * span for frac in STATION_FRACTIONS]


def render_field_grid(
    prog: CADProgram,
    out_path: str | Path,
    resolution: int = 128,
    figsize: tuple[float, float] = (24.0, 9.0),
) -> None:
    """Render a 3x9 grid of SDF heatmaps (RdBu) with zero contour overlays.

    The whole grid shares a symmetric vmin/vmax so cells are comparable.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    prog._build_shapes()
    # For the field plot we use the union (output shape).
    # For single-body that's prog._shape; for multi-body we evaluate each body
    # and take elementwise min (true union SDF).
    bodies = _bodies(prog)

    fig, axes = plt.subplots(
        len(PLANES), len(STATION_FRACTIONS), figsize=figsize, squeeze=False
    )

    # Pre-sample everything to find global vmin/vmax for symmetric scaling.
    sampled: dict[
        tuple[str, int], tuple[Tensor, tuple[float, float, float, float]]
    ] = {}
    for i, plane in enumerate(PLANES):
        stations = _stations_for_plane(plane, prog.xyz_min, prog.xyz_max)
        for j, station in enumerate(stations):
            sdfs = [
                _sample_plane(
                    s, plane, station, prog.xyz_min, prog.xyz_max, resolution
                )[0]
                for _, s in bodies
            ]
            sdf = sdfs[0] if len(sdfs) == 1 else torch.stack(sdfs).min(dim=0).values
            _, extent = _sample_plane(
                bodies[0][1], plane, station, prog.xyz_min, prog.xyz_max, resolution
            )
            sampled[(plane, j)] = (sdf, extent)

    abs_max = max(float(s.abs().max()) for s, _ in sampled.values())
    abs_max = max(abs_max, 1e-6)

    for i, plane in enumerate(PLANES):
        stations = _stations_for_plane(plane, prog.xyz_min, prog.xyz_max)
        for j, station in enumerate(stations):
            ax = axes[i, j]
            sdf, extent = sampled[(plane, j)]
            ax.imshow(
                sdf.cpu().numpy(),
                origin="lower",
                extent=extent,
                cmap="RdBu",
                vmin=-abs_max,
                vmax=abs_max,
                interpolation="nearest",
            )
            ax.contour(
                sdf.cpu().numpy(),
                levels=[0.0],
                origin="lower",
                extent=extent,
                colors="black",
                linewidths=1.2,
            )
            perp = _PERP_AXIS_NAME[plane]
            ax.set_title(f"{plane} @ {perp}={station:.2f}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(plane, fontsize=11, fontweight="bold")

    fig.suptitle(
        f"SDF field — {prog.config.get('name', 'program')} "
        f"(red=inside, blue=outside, black=zero level)",
        fontsize=11,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(str(out_path), dpi=120)
    plt.close(fig)


def render_occupancy_grid(
    prog: CADProgram,
    out_path: str | Path,
    resolution: int = 128,
    figsize: tuple[float, float] = (24.0, 9.0),
    alpha: float = 0.4,
) -> None:
    """Render a 3x9 grid of per-body occupancy regions with a legend.

    Each body's interior is drawn as a filled translucent region in the body's
    palette color, so overlapping bodies show through. Single-body programs
    use the first palette color.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.patches as mpatches
    import matplotlib.pyplot as plt

    prog._build_shapes()
    bodies = _bodies(prog)
    body_colors = {
        name: PALETTE[i % len(PALETTE)] for i, (name, _) in enumerate(bodies)
    }

    fig, axes = plt.subplots(
        len(PLANES), len(STATION_FRACTIONS), figsize=figsize, squeeze=False
    )

    for i, plane in enumerate(PLANES):
        stations = _stations_for_plane(plane, prog.xyz_min, prog.xyz_max)
        for j, station in enumerate(stations):
            ax = axes[i, j]
            ax.set_facecolor("white")
            extent = None
            for name, shape in bodies:
                sdf, extent = _sample_plane(
                    shape, plane, station, prog.xyz_min, prog.xyz_max, resolution
                )
                inside = (sdf < 0.0).cpu().numpy()
                # Build an RGBA overlay: body color where inside, transparent otherwise.
                from matplotlib.colors import to_rgba

                rgba = to_rgba(body_colors[name], alpha=alpha)
                overlay = torch.zeros(resolution, resolution, 4).numpy()
                overlay[inside] = rgba
                ax.imshow(
                    overlay, origin="lower", extent=extent, interpolation="nearest"
                )
            # Draw a thin bbox outline so empty cells still show the plane.
            if extent is not None:
                u_min, u_max, v_min, v_max = extent
                ax.plot(
                    [u_min, u_max, u_max, u_min, u_min],
                    [v_min, v_min, v_max, v_max, v_min],
                    color="black",
                    linewidth=0.5,
                )
            perp = _PERP_AXIS_NAME[plane]
            ax.set_title(f"{plane} @ {perp}={station:.2f}", fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
            if j == 0:
                ax.set_ylabel(plane, fontsize=11, fontweight="bold")
            ax.set_aspect("equal")

    handles = [
        mpatches.Patch(color=body_colors[name], alpha=alpha, label=name)
        for name, _ in bodies
    ]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=min(len(handles), 6),
        frameon=False,
        fontsize=10,
    )
    fig.suptitle(f"Occupancy — {prog.config.get('name', 'program')}", fontsize=11)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    fig.savefig(str(out_path), dpi=120)
    plt.close(fig)
