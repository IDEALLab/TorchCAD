"""
Optimize a cubic-Bezier extraction path to clear a static obstacle.

Adam over the path's three control points (p1, p2, p3); loss is the
``clamp(-value, min=0)`` penalty from ``sdf_intersection_min_along_path``,
which is zero in the clear regime and grows linearly with penetration depth.

Usage:
    python scripts/optimize_extraction_path.py
    python scripts/optimize_extraction_path.py --gif

By default the optimizer just prints per-iter metrics — the renderer is not
invoked, so the script measures the cost of the solver alone. Pass ``--gif``
to also render a snapshot of the worst-case configuration at every iter and
assemble them into an animated GIF (high resolution, no overlaid text).
"""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from torchcad import CADProgram  # noqa: E402
from torchcad.measure.intersection import (  # noqa: E402
    sdf_intersection_min_along_path,
)
from torchcad.transform.paths import CubicBezierPath  # noqa: E402


def _build_path(
    p1: torch.Tensor, p2: torch.Tensor, p3: torch.Tensor, rotate_axis, rotate_angle
) -> CubicBezierPath:
    """Build a fresh CubicBezierPath holding live (grad-bearing) control points."""
    kwargs = {}
    if rotate_axis is not None:
        kwargs["rotate_by_axis"] = rotate_axis
        kwargs["rotate_by_angle"] = rotate_angle
    return CubicBezierPath(p1=p1, p2=p2, p3=p3, **kwargs)


def _bounds_tensors(prog: CADProgram) -> tuple[torch.Tensor, torch.Tensor]:
    b = prog.config["bounds"]
    bmin = torch.tensor([b["x"][0], b["y"][0], b["z"][0]], dtype=torch.float32)
    bmax = torch.tensor([b["x"][1], b["y"][1], b["z"][1]], dtype=torch.float32)
    return bmin, bmax


def _render_frame(
    static_shape,
    moving_shape,
    path,
    result,
    prog: CADProgram,
    resolution: int,
    window_size: tuple[int, int],
) -> np.ndarray:
    """Render one frame to a numpy uint8 RGB array (no overlay text)."""
    import pyvista as pv  # noqa: F401  (forces OFF_SCREEN to take effect)

    from torchcad.render.intersection_path import (
        render_intersection_along_path,
    )

    plotter = render_intersection_along_path(
        static_shape,
        moving_shape,
        path,
        result,
        prog.xyz_min,
        prog.xyz_max,
        resolution=resolution,
        show=False,
        origin=True,
    )
    plotter.view_isometric()
    img = plotter.show(
        auto_close=False,
        return_img=True,
        window_size=window_size,
    )
    plotter.close()
    return img


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--yaml",
        default="examples/core/yaml/screw_extraction_pocket.yaml",
        help="CAD program YAML containing both shapes and the path.",
    )
    parser.add_argument("--static", default="enclosure", help="Static shape name.")
    parser.add_argument("--moving", default="screw", help="Moving shape name.")
    parser.add_argument(
        "--path", default="extract", help="Bezier path name to optimize."
    )
    parser.add_argument("--iters", type=int, default=200, help="Adam iterations.")
    parser.add_argument("--lr", type=float, default=0.5, help="Adam lr.")
    parser.add_argument(
        "--gif",
        action="store_true",
        help="Render each iteration and assemble into a GIF.",
    )
    parser.add_argument(
        "--gif-out",
        default="path_optimization.gif",
        help="Output path for the GIF.",
    )
    parser.add_argument(
        "--gif-fps", type=int, default=10, help="GIF frames per second."
    )
    parser.add_argument(
        "--gif-resolution",
        type=int,
        default=96,
        help="Mesh resolution used for the rendered frames.",
    )
    parser.add_argument(
        "--gif-window",
        type=int,
        nargs=2,
        default=(1600, 1200),
        metavar=("W", "H"),
        help="Window size for the rendered frames.",
    )
    args = parser.parse_args()

    os.chdir(ROOT)

    prog = CADProgram.load_from_yaml(args.yaml)
    shapes_config = prog.config.get("shapes", {})
    shape_static = prog._build_single_shape(args.static, shapes_config)
    shape_moving = prog._build_single_shape(args.moving, shapes_config)

    paths = prog._build_paths()
    if args.path not in paths:
        raise SystemExit(
            f"path {args.path!r} not in YAML; have: {sorted(paths.keys())}"
        )
    base_path, _ = paths[args.path]
    if not isinstance(base_path, CubicBezierPath):
        raise SystemExit(
            f"path {args.path!r} is not a CubicBezierPath; optimization "
            f"is currently scoped to bezier paths."
        )

    p1 = base_path.p1.detach().clone().requires_grad_(True)
    p2 = base_path.p2.detach().clone().requires_grad_(True)
    p3 = base_path.p3.detach().clone().requires_grad_(True)
    rotate_axis = base_path.rotate_by_axis
    rotate_angle = (
        None
        if base_path.rotate_by_angle is None
        else base_path.rotate_by_angle.detach().clone()
    )

    bounds_min, bounds_max = _bounds_tensors(prog)
    optimizer = torch.optim.Adam([p1, p2, p3], lr=args.lr)

    frames: list = []
    if args.gif:
        import pyvista as pv

        pv.OFF_SCREEN = True

    print(
        f"Optimizing extraction path for "
        f"{args.static!r}  vs  {args.moving!r}  via  {args.path!r}"
    )
    print(f"Initial p1={p1.detach().tolist()}")
    print(f"Initial p2={p2.detach().tolist()}")
    print(f"Initial p3={p3.detach().tolist()}")
    print()

    t_start = time.time()
    for it in range(args.iters):
        optimizer.zero_grad()
        path = _build_path(p1, p2, p3, rotate_axis, rotate_angle)
        result = sdf_intersection_min_along_path(
            shape_static,
            shape_moving,
            path,
            bounds_min,
            bounds_max,
            mode="hard",
        )
        penalty = torch.clamp(-result.value, min=0.0).sum()
        penalty.backward()
        optimizer.step()

        v = float(result.value[0].item())
        t_star = float(result.t[0].item())
        status = "overlap" if v < 0 else "clear"
        print(
            f"iter {it:3d}  value={v:+.4f}  [{status}]  "
            f"t*={t_star:.3f}  penalty={penalty.item():.4f}"
        )

        if args.gif:
            with torch.no_grad():
                # Re-evaluate with detached params for rendering (the renderer
                # doesn't need grad, and this keeps the render path off the
                # autograd graph).
                p1_d = p1.detach().clone()
                p2_d = p2.detach().clone()
                p3_d = p3.detach().clone()
                rotate_angle_d = (
                    None if rotate_angle is None else rotate_angle.detach().clone()
                )
                path_d = _build_path(p1_d, p2_d, p3_d, rotate_axis, rotate_angle_d)
                result_d = sdf_intersection_min_along_path(
                    shape_static,
                    shape_moving,
                    path_d,
                    bounds_min,
                    bounds_max,
                    mode="hard",
                )
                img = _render_frame(
                    shape_static,
                    shape_moving,
                    path_d,
                    result_d,
                    prog,
                    resolution=args.gif_resolution,
                    window_size=tuple(args.gif_window),
                )
                frames.append(img)

    t_elapsed = time.time() - t_start
    print()
    print(
        f"Done in {t_elapsed:.2f}s  ({t_elapsed / max(args.iters, 1) * 1000:.1f} ms/iter)"
    )

    if args.gif:
        import imageio.v2 as imageio

        out = Path(args.gif_out)
        imageio.mimsave(out, frames, fps=args.gif_fps, loop=0)
        print(f"saved gif → {out}  ({len(frames)} frames)")


if __name__ == "__main__":
    main()
