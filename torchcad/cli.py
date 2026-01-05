"""TorchCAD command-line interface.

Entry point for `torchcad <command>`. Subcommands are thin wrappers over the
library API, intended for use by humans and LLM agents (Claude Code, Codex,
OpenCode) inspecting / editing TorchCAD YAML programs.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console

app = typer.Typer(
    name="torchcad",
    help="TorchCAD CLI — evaluate and snapshot SDF CAD programs.",
    no_args_is_help=True,
    add_completion=False,
)

console = Console()
err_console = Console(stderr=True)


class MeshBackend(str, Enum):
    skimage = "skimage"
    sparse_dmc = "sparse-dmc"


def _fail(label: str, exc: Exception) -> None:
    err_console.print(f"[red]{label} failed:[/red] {type(exc).__name__}: {exc}")
    raise typer.Exit(code=1) from exc


@app.callback()
def _main() -> None:
    """Root callback — present so typer treats this as a multi-command app."""


measure_app = typer.Typer(
    name="measure",
    help="Geometric measurements on built shapes.",
    no_args_is_help=True,
)
app.add_typer(measure_app)


@measure_app.command("min-clearance")
def measure_min_clearance(
    yaml_path: Annotated[
        Path,
        typer.Argument(
            ...,
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Path to a TorchCAD YAML program.",
        ),
    ],
    cable_name: Annotated[
        str,
        typer.Argument(
            ..., help="Name of the cable shape node (built with the 'cable' op)."
        ),
    ],
    obstacle_name: Annotated[
        str,
        typer.Argument(
            ..., help="Name of the obstacle shape node to measure clearance against."
        ),
    ],
    n_samples: Annotated[
        int | None,
        typer.Option(
            "--n-samples",
            "-n",
            help="Resample N centerline points. Default: use the cable's stored "
            "centerline (segments + 1 points).",
        ),
    ] = None,
) -> None:
    """Minimum signed distance from a cable centerline to an obstacle.

    Prints one value per batch element. ``> 0`` means the centerline clears the
    obstacle; ``<= 0`` means it touches/penetrates. Python API:
    ``from torchcad.measure import min_clearance``.
    """
    from torchcad.measure import min_clearance
    from torchcad.program import CADProgram

    try:
        prog = CADProgram.load_from_yaml(yaml_path)
        shapes_cfg = prog.config.get("shapes", {})
        cable_shape = prog._build_single_shape(cable_name, shapes_cfg)
        obstacle_shape = prog._build_single_shape(obstacle_name, shapes_cfg)
        clearance = min_clearance(cable_shape, obstacle_shape, n_samples=n_samples)
    except Exception as exc:
        _fail("measure min-clearance", exc)

    console.print(f"[green]ok[/green]  min_clearance({cable_name}, {obstacle_name})")
    for batch_idx, value in enumerate(clearance.tolist()):
        verdict = "clears" if value > 0 else "touch/penetrate"
        console.print(f"  batch {batch_idx}:  {value:.6g}  ({verdict})")


@measure_app.command("mass-properties")
def measure_mass_properties(
    yaml_path: Annotated[
        Path,
        typer.Argument(
            ...,
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Path to a TorchCAD YAML program.",
        ),
    ],
    shape: Annotated[
        list[str] | None,
        typer.Option(
            "--shape",
            "-s",
            help="Restrict to this massive-part name (repeatable). Default: "
            "every part declaring density/material/mass_properties.",
        ),
    ] = None,
    resolution: Annotated[
        int | None,
        typer.Option(
            "--resolution",
            "-r",
            help="Mesh grid resolution override for parts that need meshing. "
            "Default: the program's bounds.resolution.",
        ),
    ] = None,
    backend: Annotated[
        MeshBackend,
        typer.Option(
            "--mesher",
            "--backend",
            "-b",
            help="Mesher for parts that need meshing (--backend: old name).",
        ),
    ] = MeshBackend.sparse_dmc,
) -> None:
    """Aggregate mass / CG / inertia for every massive part in the program.

    A "massive part" is any shape node declaring ``density:``, ``material:``,
    or a ``mass_properties:`` override. Prints per-part mass + CG, then the
    assembly totals (mass, CG, inertia about the assembly CG), plus any
    warnings (e.g. a non-watertight part mesh). Python API:
    ``CADProgram.mass_properties()`` / ``torchcad.measure.MassReport``.
    """
    from torchcad.program import CADProgram

    try:
        prog = CADProgram.load_from_yaml(yaml_path)
        report = prog.mass_properties(
            shapes=shape, resolution=resolution, mesher=backend.value
        )
    except Exception as exc:
        _fail("measure mass-properties", exc)

    console.print(f"[green]ok[/green]  mass_properties({yaml_path.name})")
    for name in sorted(report.parts):
        moments = report.parts[name]
        for b in range(moments.volume.shape[0]):
            cg = moments.cg[b].tolist()
            console.print(
                f"  {name}  batch {b}:  mass={moments.volume[b].item():.6g}  "
                f"cg=({cg[0]:.4g}, {cg[1]:.4g}, {cg[2]:.4g})"
            )
    for b in range(report.total_mass.shape[0]):
        cg = report.total_cg[b].tolist()
        console.print(
            f"  TOTAL  batch {b}:  mass={report.total_mass[b].item():.6g}  "
            f"cg=({cg[0]:.4g}, {cg[1]:.4g}, {cg[2]:.4g})"
        )
        for row in report.total_inertia_cg[b].tolist():
            console.print(f"    I = [{row[0]:.4g}, {row[1]:.4g}, {row[2]:.4g}]")
    if report.warnings:
        console.print("[yellow]warnings:[/yellow]")
        for w in report.warnings:
            console.print(f"  - {w}")


@app.command()
def evaluate(
    yaml_path: Annotated[
        Path,
        typer.Argument(
            ...,
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Path to a TorchCAD YAML program.",
        ),
    ],
) -> None:
    """Load a YAML program and report whether it parses and builds.

    Reports on success: program name, bounds, resolution, batch size,
    declared shape count, output body name(s).

    Reports on failure: the exception type and message, with non-zero exit.
    """
    from torchcad.loader import validate_shapes
    from torchcad.program import CADProgram

    try:
        prog = CADProgram.load_from_yaml(yaml_path)
        validate_shapes(prog.config)
        prog._build_shapes()
    except Exception as exc:
        _fail("evaluate", exc)

    name = prog.config.get("name", yaml_path.stem)
    shapes = prog.config.get("shapes", {})
    output = prog.config.get("output")
    output_str = ", ".join(prog.body_names) if prog.is_multi_body else str(output)

    console.print(f"[green]ok[/green]  {name}")
    console.print(f"  shapes:      {len(shapes)}")
    console.print(f"  output:      {output_str}")
    bx = [prog.xyz_min[0], prog.xyz_max[0]]
    by = [prog.xyz_min[1], prog.xyz_max[1]]
    bz = [prog.xyz_min[2], prog.xyz_max[2]]
    console.print(f"  bounds:      x={bx} y={by} z={bz}")
    console.print(f"  resolution:  {prog.resolution}")
    console.print(f"  batch_size:  {prog.batch_size}")


_ALL_VIEWS = ("iso", "front", "back", "left", "right", "top", "bottom")


@app.command()
def snapshot(
    yaml_path: Annotated[
        Path,
        typer.Argument(
            ...,
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Path to a TorchCAD YAML program.",
        ),
    ],
    out_dir: Annotated[
        Path,
        typer.Argument(
            ...,
            help="Output directory. Will be created if missing.",
        ),
    ],
    resolution: Annotated[
        int | None,
        typer.Option(
            "--resolution",
            "-r",
            help="Override the YAML's bounds.resolution. Default: use YAML value.",
        ),
    ] = None,
    spacing: Annotated[
        float | None,
        typer.Option(
            "--spacing",
            "-s",
            help="Cell size in model units, instead of --resolution.",
        ),
    ] = None,
    backend: Annotated[
        MeshBackend,
        typer.Option(
            "--mesher",
            "--backend",
            "-b",
            help="Mesher (--backend: old name).",
        ),
    ] = MeshBackend.skimage,
    width: Annotated[int, typer.Option("--width", help="Image width in pixels.")] = 800,
    height: Annotated[
        int, typer.Option("--height", help="Image height in pixels.")
    ] = 600,
    outlines: Annotated[
        bool,
        typer.Option(
            "--outlines/--no-outlines",
            help="Draw black silhouette and crease lines on the views.",
        ),
    ] = False,
) -> None:
    """Mesh + render-all-views + summary JSON + slice grids, in one go.

    Produces under ``out_dir``::

        mesh.obj              # for re-use, downstream tooling
        summary.json          # LLM-readable diagnostics
        iso.png, front.png, back.png, left.png, right.png, top.png, bottom.png
        slices/field.png      # 3x9 SDF heatmap composite
        slices/occupancy.png  # 3x9 per-body occupancy composite (alpha=0.4)
    """
    import json

    from torchcad.export import save_mesh_obj, save_meshes_obj
    from torchcad.measure import mesh_summary, mesh_summary_multi
    from torchcad.program import CADProgram
    from torchcad.render import save_mesh_image
    from torchcad.render.slice_grid import render_field_grid, render_occupancy_grid

    try:
        prog = CADProgram.load_from_yaml(yaml_path)
        if resolution is not None:
            prog.resolution = resolution
        result = prog.mesh(mesher=backend.value, spacing=spacing)
    except Exception as exc:
        _fail("snapshot", exc)

    out_dir.mkdir(parents=True, exist_ok=True)
    mesh_path = out_dir / "mesh.obj"
    summary_path = out_dir / "summary.json"

    try:
        if isinstance(result, dict):
            bodies = {
                name: (mr.vertices[0], mr.faces[0]) for name, mr in result.items()
            }
            save_meshes_obj(bodies, str(mesh_path))
            summary = mesh_summary_multi(bodies)
        else:
            verts, faces = result.vertices[0], result.faces[0]
            save_mesh_obj(verts, faces, str(mesh_path))
            summary = mesh_summary(verts, faces)

        summary["program"] = {
            "name": prog.config.get("name", yaml_path.stem),
            "yaml": str(yaml_path),
            "resolution": prog.resolution,
            "backend": backend.value,
        }
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

        view_paths = []
        for view in _ALL_VIEWS:
            png_path = out_dir / f"{view}.png"
            save_mesh_image(
                result,
                str(png_path),
                view=view,
                window_size=(width, height),
                outlines=outlines,
            )
            view_paths.append(png_path)

        slices_dir = out_dir / "slices"
        slices_dir.mkdir(parents=True, exist_ok=True)
        render_field_grid(prog, slices_dir / "field.png")
        render_occupancy_grid(prog, slices_dir / "occupancy.png")
    except Exception as exc:
        _fail("snapshot", exc)

    if isinstance(result, dict):
        total_v = summary["aggregate"]["vertices"]
        total_f = summary["aggregate"]["faces"]
        console.print(f"[green]ok[/green]  wrote {out_dir}/")
        console.print(f"  bodies:      {len(result)} ({', '.join(result)})")
    else:
        total_v = summary["counts"]["vertices"]
        total_f = summary["counts"]["faces"]
        console.print(f"[green]ok[/green]  wrote {out_dir}/")
    console.print(f"  vertices:    {total_v}")
    console.print(f"  faces:       {total_f}")
    console.print(f"  resolution:  {prog.resolution}")
    console.print(f"  mesh:        {mesh_path.name}")
    console.print(f"  summary:     {summary_path.name}")
    console.print(f"  views:       {len(view_paths)} ({', '.join(_ALL_VIEWS)})")
    console.print("  slices:      slices/field.png, slices/occupancy.png")


@app.command("volume-mesh")
def volume_mesh(
    yaml_path: Annotated[
        Path,
        typer.Argument(
            ...,
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Path to a TorchCAD YAML program.",
        ),
    ],
    out_path: Annotated[
        Path,
        typer.Argument(
            ...,
            help="Output .vtu file. Multi-body programs write <stem>_<body>.vtu next to it.",
        ),
    ],
    spacing: float | None = typer.Option(
        None,
        "--spacing",
        "-s",
        help="Lattice spacing (tet size) in model units. Lattice planes lie at bounds min + k * spacing.",
    ),
    resolution: int | None = typer.Option(
        None,
        "--resolution",
        "-r",
        help="Cells across the largest bounds extent, instead of --spacing. "
        "Default (neither given): the YAML's bounds.resolution.",
    ),
) -> None:
    """Tet mesh by isosurface stuffing, written as VTU (needs pyvista).

    Reports node and tet counts and the dihedral angle range for each body.
    """
    import torch

    from torchcad.program import CADProgram
    from torchcad.stuffing import dihedral_angles

    try:
        import pyvista as pv
    except ImportError as exc:
        _fail(
            "volume-mesh",
            ImportError(f"{exc}. Install pyvista: pip install -e '.[meshing]'"),
        )

    try:
        prog = CADProgram.load_from_yaml(yaml_path)
        result = prog.volume_mesh(spacing, resolution=resolution)
    except Exception as exc:
        _fail("volume-mesh", exc)

    bodies = result if isinstance(result, dict) else {None: result}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    console.print(
        f"[green]ok[/green]  spacing {next(iter(bodies.values())).spacing:.4g}"
    )
    for name, mesh in bodies.items():
        nodes, tets = mesh.nodes[0].cpu(), mesh.tets[0].cpu()
        path = (
            out_path
            if name is None
            else out_path.with_name(f"{out_path.stem}_{name}{out_path.suffix}")
        )
        cells = torch.cat([torch.full((tets.shape[0], 1), 4), tets], dim=1).reshape(-1)
        cell_types = torch.full(
            (tets.shape[0],), int(pv.CellType.TETRA), dtype=torch.uint8
        )
        grid = pv.UnstructuredGrid(cells.numpy(), cell_types.numpy(), nodes.numpy())
        grid.save(str(path))
        angles = dihedral_angles(nodes, tets)
        label = "" if name is None else f"{name}: "
        console.print(
            f"  {label}{nodes.shape[0]} nodes, {tets.shape[0]} tets, "
            f"dihedral {angles.min():.1f} to {angles.max():.1f} deg -> {path}"
        )


@app.command("point-cloud")
def point_cloud(
    yaml_path: Annotated[
        Path,
        typer.Argument(
            ...,
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Path to a TorchCAD YAML program.",
        ),
    ],
    out_path: Annotated[
        Path,
        typer.Argument(
            ...,
            help="Output .ply or .npz file (points and normals). Multi-body programs write "
            "<stem>_<body><suffix> next to it.",
        ),
    ],
    spacing: float | None = typer.Option(
        None,
        "--spacing",
        "-s",
        help="Cell size in model units, about one point per spacing^2 of surface.",
    ),
    resolution: int | None = typer.Option(
        None,
        "--resolution",
        "-r",
        help="Cells across the largest bounds extent, instead of --spacing. "
        "Default (neither given): the YAML's bounds.resolution.",
    ),
    uniform: bool = typer.Option(
        True,
        "--uniform/--no-uniform",
        help="Subsample to about uniform density for all face orientations.",
    ),
    seed: int = typer.Option(0, "--seed", help="Seed of the subsampling."),
    snap_steps: int = typer.Option(
        1,
        "--snap-steps",
        min=1,
        help="Snap cycles (one move and one field call each). 1 is fast with points up to "
        "about half a cell off the surface; 3 reaches float32 precision.",
    ),
) -> None:
    """Surface point cloud with outward normals, written as PLY or NPZ.

    Reports the point count for each body.
    """
    import torch

    from torchcad.export import save_point_cloud
    from torchcad.program import CADProgram

    if out_path.suffix not in (".ply", ".npz"):
        _fail(
            "point-cloud",
            ValueError(f"Output must end in .ply or .npz, got {out_path.name!r}."),
        )
    try:
        prog = CADProgram.load_from_yaml(yaml_path)
        # No torch.no_grad(): neural shapes need autograd to build. Without parameters
        # that require grad, the points carry no grad.
        result = prog.point_cloud(
            resolution=resolution,
            spacing=spacing,
            uniform=uniform,
            snap_steps=snap_steps,
            generator=torch.Generator().manual_seed(seed),
        )
    except Exception as exc:
        _fail("point-cloud", exc)

    bodies = result if isinstance(result, dict) else {None: result}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    console.print(
        f"[green]ok[/green]  spacing {next(iter(bodies.values())).spacing:.4g}"
    )
    for name, cloud in bodies.items():
        path = (
            out_path
            if name is None
            else out_path.with_name(f"{out_path.stem}_{name}{out_path.suffix}")
        )
        save_point_cloud(cloud.points[0], cloud.normals[0], str(path))
        label = "" if name is None else f"{name}: "
        console.print(f"  {label}{cloud.points[0].shape[0]} points -> {path}")


@app.command()
def gui() -> None:
    """Open the interactive viewer with live progressive remeshing.

    Starts with an empty viewport; pick a YAML from the file tree in the left
    dock (rooted at the current directory) to load it. Watches the active file
    and re-meshes on every edit: an optional cheap preview first, then the final
    mesh. Parameter sliders re-mesh live. Requires the ``gui`` optional
    dependencies: ``pip install -e '.\\[gui]'``.
    """
    from torchcad.gui import run_gui

    try:
        run_gui()
    except ImportError as exc:
        err_console.print(
            "[red]gui failed:[/red] missing optional dependencies. "
            "Install them with: [bold]pip install -e '.\\[gui]'[/bold] "
            "(pyvista, pyvistaqt, PySide6, watchdog)."
        )
        raise typer.Exit(code=1) from exc
    except Exception as exc:
        _fail("gui", exc)


@app.command("visualize-path")
def visualize_path(
    yaml_path: Annotated[
        Path,
        typer.Argument(
            ...,
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Path to a TorchCAD YAML program with a 'paths:' block.",
        ),
    ],
    path_name: Annotated[
        str,
        typer.Argument(
            ...,
            help="Name of the path to visualize (key under 'paths:' in the YAML).",
        ),
    ],
    n_frames: Annotated[
        int,
        typer.Option(
            "--n-frames",
            "-n",
            help="Number of snapshots along the path (>= 2).",
        ),
    ] = 8,
    resolution: Annotated[
        int | None,
        typer.Option(
            "--resolution",
            "-r",
            help="Override the YAML's bounds.resolution. Default: use YAML value.",
        ),
    ] = None,
    backend: Annotated[
        MeshBackend,
        typer.Option(
            "--mesher",
            "--backend",
            "-b",
            help="Mesher (--backend: old name).",
        ),
    ] = MeshBackend.skimage,
    show: Annotated[
        bool,
        typer.Option(
            "--show/--no-show",
            help="Open an interactive window (default) or skip showing for headless runs.",
        ),
    ] = True,
) -> None:
    """Render a named path as N translucent snapshots of its bound shape.

    The shape referenced by ``paths.<path_name>.shape`` is meshed at each of N
    evenly spaced t in [0, 1]. The t = 0 snapshot is opaque (placed); the rest
    are 50% translucent. A polyline through each snapshot's mesh-vertex mean
    indicates the path.
    """
    from torchcad.program import CADProgram

    try:
        prog = CADProgram.load_from_yaml(yaml_path)
        prog.visualize_path(
            path_name,
            n_frames=n_frames,
            resolution=resolution,
            mesher=backend.value,
            show=show,
        )
    except Exception as exc:
        _fail("visualize-path", exc)

    console.print(f"[green]ok[/green]  visualized path '{path_name}'")


class ImportQuality(str, Enum):
    normal = "normal"
    fine = "fine"


@app.command(name="import")
def import_mesh(
    source: Annotated[
        Path,
        typer.Argument(
            ...,
            exists=True,
            file_okay=True,
            dir_okay=False,
            readable=True,
            help="Mesh (.stl/.obj/.ply/...) or B-rep (.stp/.step/.igs/.iges/.brep) file.",
        ),
    ],
    out: Annotated[
        Path | None,
        typer.Option(
            "--out",
            "-o",
            help="Output .safetensors asset. Default: <source>.safetensors next to it.",
        ),
    ] = None,
    quality: Annotated[
        ImportQuality,
        typer.Option(
            "--quality",
            "-q",
            help="normal (~90% of parts) or fine (~99.8%, larger/slower).",
        ),
    ] = ImportQuality.normal,
    grid: Annotated[
        int | None,
        typer.Option("--G", help="Override coarse cells/axis (advanced)."),
    ] = None,
    brick: Annotated[
        int | None,
        typer.Option("--B", help="Override fine cells/brick (advanced)."),
    ] = None,
    band: Annotated[
        float | None,
        typer.Option(
            "--band",
            help="Override fine-shell thickness in brick-diagonals (advanced).",
        ),
    ] = None,
    pad: Annotated[
        float | None,
        typer.Option("--pad", help="Override bbox→cube padding factor (advanced)."),
    ] = None,
    msf: Annotated[
        float | None,
        typer.Option(
            "--msf", help="Override gmsh mesh-size factor for B-rep (advanced)."
        ),
    ] = None,
    curvature: Annotated[
        float | None,
        typer.Option(
            "--curvature",
            help="Override gmsh elements-per-2π curvature refinement for B-rep "
            "(higher = rounder curved faces; advanced).",
        ),
    ] = None,
) -> None:
    """Bake a mesh / B-rep into a sparse-brick SDF asset (.safetensors).

    Loads the geometry, enforces the single-solid guard, samples a sparse
    signed-distance field, and writes a self-describing asset next to a
    paste-ready ``imported_sdf_lookup`` YAML node printed at the end.

    This is the exact code path the GUI Import tab runs as a subprocess.
    """
    from torchcad.io.asset import MeshImportError
    from torchcad.io.sdf_import import bake_sdf_asset

    try:
        out_path, header, stats = bake_sdf_asset(
            source,
            out,
            quality=quality.value,
            G=grid,
            B=brick,
            band=band,
            pad=pad,
            msf=msf,
            curvature=curvature,
        )
    except MeshImportError as exc:
        # Expected, actionable failure — clean message, no traceback.
        _fail("import", exc)
    except Exception as exc:  # unexpected — still exit non-zero with the type
        _fail("import", exc)

    mem_mb = stats["mem_bytes"] / 1e6
    console.print(f"[green]ok[/green]  baked {source.name} → {out_path}")
    console.print(
        f"  eff_res:    {stats['eff_res']}³  ({stats['bricks']} bricks, "
        f"{stats['occupancy_pct']:.0f}% occupancy)"
    )
    console.print(f"  mesh:       {stats['verts']} verts, {stats['faces']} faces")
    console.print(f"  memory:     {mem_mb:.1f} MB (fp16)")
    console.print(
        f"  time:       {stats['load_s']:.1f}s load + {stats['bake_s']:.1f}s bake"
    )
    if header.quality == "custom":
        console.print(f"  bake:       {header.bake_params}")

    # Paste-ready YAML node (asset path shown relative to cwd when possible).
    try:
        rel = out_path.relative_to(Path.cwd())
        asset_ref = f"./{rel}"
    except ValueError:
        asset_ref = str(out_path)
    err_console.print("\n[dim]# paste into your YAML under shapes:[/dim]")
    console.print(
        f"  imported_part:\n    type: imported_sdf_lookup\n    asset: {asset_ref}"
    )


if __name__ == "__main__":
    app()
