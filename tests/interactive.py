# ruff: noqa
"""
Interactive TorchCAD Viewer

Load a YAML CAD program, mesh it, and display in PyVista.

"""

import os
import sys
import time
from pathlib import Path

# Enable MPS fallback for torch.unique on Apple Silicon
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch

from torchcad import CADProgram

device = (
    "cuda"
    if torch.cuda.is_available()
    else "mps"
    if torch.backends.mps.is_available()
    else "cpu"
)  # MPS breaks sparse-dmc faces

device = "cpu"


def main():

    # -------------------------------------
    #     Specify Path to YAML File
    # -------------------------------------

    yaml_path = "examples/core/yaml/multi_body_colors.yaml"
    alpha_deg = 10.0  # high main loading -> strong trailing tip vortices into the tail

    # Check file exists
    if not Path(yaml_path).exists():
        raise FileNotFoundError(f"File not found: {yaml_path}")

    # -------------------------------------
    #                Load
    # -------------------------------------

    prog = CADProgram.load_from_yaml(yaml_path, device=device)
    print(f"Loaded: {prog} (device={device})")

    # -------------------------------------
    #                Mesh
    # -------------------------------------

    print(
        f"Meshing with bounds from YAML: {prog.xyz_min} to {prog.xyz_max}, resolution={prog.resolution}..."
    )

    start_time = time.time()

    meshes = prog.mesh(
        mesher="sparse-dmc",  # skimage (cpu) or sparse-dmc (any device)
    )

    end_time = time.time()
    print(f"Time taken for mesh extraction: {end_time - start_time:.2f} seconds")

    # -------------------------------------
    #           Extract Volume
    # -------------------------------------

    # volume = prog.compute_volume(meshes)
    # print(f"Volume: {volume.item():.4f}")

    # -------------------------------------
    #          Overlap Volume
    # -------------------------------------

    # from itertools import combinations

    # names = prog.body_names
    # for name_a, name_b in combinations(names, 2):
    #     overlap = prog.overlap_volume(name_a, name_b, base_res=16, levels=4)
    #     print(f"Overlap ({name_a} ∩ {name_b}): {overlap.value.item():.4f} ± {overlap.uncertainty.item():.6f}")

    # -------------------------------------
    #       Intersection Min Point
    # -------------------------------------

    # from itertools import combinations

    # names = prog.body_names
    # for name_a, name_b in combinations(names, 2):
    #     ip = prog.intersection_min(name_a, name_b)
    #     status = "overlap" if ip.value.item() < 0 else "clear"
    #     print(f"Intersection ({name_a} ∩ {name_b}): value={ip.value.item():+.4f} [{status}] at x*={ip.point[0].tolist()}")

    # -------------------------------------
    #   Intersection Min Point Along Path
    # -------------------------------------

    # prog = CADProgram.load_from_yaml("examples/core/yaml/intersection_min_path_demo.yaml", device=device)
    # ip = prog.intersection_min_along_path("static_obstacle", "moving_body", "sweep")
    # status = "overlap" if ip.value.item() < 0 else "clear"
    # print(f"Worst-case along path: value={ip.value.item():+.4f} [{status}] at t*={ip.t.item():.4f}, x*={ip.point[0].tolist()}")
    # prog.visualize_intersection_along_path("static_obstacle", "moving_body", "sweep")

    # -------------------------------------
    #    Structural Section Properties
    # -------------------------------------

    # props = prog.structural_properties(axis='y', stations=[0.0], base_res=8, levels=5)
    # print(f"Area: {props.A}")
    # print(f"Centroid: u={props.u_cg}, v={props.v_cg}")
    # print(f"I_uu: {props.I_uu}, I_vv: {props.I_vv}")
    # print(f"Q_u_max: {props.Q_u_max}")

    # With torsion constant (slower — Poisson PDE solve):
    # props = prog.structural_properties(axis='y', stations=[0.0], base_res=8, levels=6,
    #                                     compute_torsion=True)
    # print(f"J: {props.J}")
    # print(f"J / I_polar: {props.J / (props.I_uu + props.I_vv)}")

    # -------------------------------------
    #    Extract Surface Area and Flux
    # -------------------------------------

    # surface_area, flux = prog.compute_surface_area(meshes, return_flux=True)
    # print(f"Surface Area: {surface_area.item():.4f}")
    # print(f"Flux: {flux.item():.4f}")

    # -------------------------------------
    #            Watertightness
    # -------------------------------------

    # print("Checking watertightness (non-differentiable)...")
    # is_watertight = prog.is_watertight(meshes)
    # print(f"Is watertight: {is_watertight}")

    # -------------------------------------
    #         Isocontour Extraction
    # -------------------------------------

    # contours = prog.isocontour(
    #     plane="xz",
    #     stations=[0.01, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 4.9],
    #     normal_mode="3d",                                              # in_plane (cheap) or 3d (based on autograd)
    #     base_res=8,
    #     levels=4,
    # )
    # for r in contours:
    #     n_pts = r.polylines[0][0].shape[0] if r.polylines[0] else 0
    #     print(f"  station={r.station:.1f}: {n_pts} pts, L={r.lengths[0]:.4f}")

    # -------------------------------------
    #       Rasterize 2D Occupancy
    # -------------------------------------

    # raster_tensor = prog.rasterize_2d(plane="xz", offset=0.0, resolution=(128, 128), epsilon=1e-3)
    # print(f"Raster shape: {raster_tensor.occupancy.shape}")  # [B, H, W]

    # -------------------------------------
    #            VLM Aero
    # -------------------------------------
    # Works on trapezoidal_cst_wing and cst_wing.

    if True:
        from torchcad.extralib.aero import solve_assembly_vlm

        print("Solving coupled assembly VLM (main + tail, auto-collected)...")

        start_time = time.time()

        # Hand the whole program: every wing-bearing export is collected and the
        # surfaces are solved as ONE coupled system (tail sits in the main's wake).
        vlm_result = solve_assembly_vlm(
            prog,
            velocity=50.0,
            alpha_deg=alpha_deg,
            n_span=20,
            n_chord=20,
            symmetric=True,
        )

        end_time = time.time()
        print(f"Time taken for VLM solve: {end_time - start_time:.2f} seconds")
        print(
            f"total CL={vlm_result.CL:.4f}  CD={vlm_result.CD:.5f}  CM={vlm_result.CM:.4f}"
        )
        for name, s in vlm_result.per_surface.items():
            print(f"  {name}: CL={s.CL:.4f}  CD={s.CD:.5f}  CM={s.CM:.4f}")

    # -------------------------------------
    #         Lifting-Line Aero
    # -------------------------------------
    # Works on trapezoidal_cst_wing and cst_wing.

    if True:
        from torchcad.extralib.aero import (
            solve_assembly_lifting_line,
            solve_assembly_nonlinear_lifting_line,
        )

        print("Solving coupled assembly lifting line...")

        start_time = time.time()
        ll_result = solve_assembly_lifting_line(
            prog, velocity=50.0, alpha_deg=alpha_deg, n_span=40, symmetric=True
        )
        end_time = time.time()
        print(
            f"Time taken for linear lifting-line solve: {end_time - start_time:.2f} seconds"
        )
        print(
            f"total CL={ll_result.CL:.4f}  CD={ll_result.CD:.5f}  CM={ll_result.CM:.4f}"
        )

        start_time = time.time()
        nll_result = solve_assembly_nonlinear_lifting_line(
            prog, velocity=50.0, alpha_deg=alpha_deg, n_span=40, symmetric=True
        )
        end_time = time.time()

        print(
            f"Time taken for non-linear lifting-line solve: {end_time - start_time:.2f} seconds"
        )
        print(
            f"total CL={nll_result.CL:.4f}  CD={nll_result.CD:.5f}  CM={nll_result.CM:.4f}"
        )
        for name, s in nll_result.per_surface.items():
            print(f"  {name}: CL={s.CL:.4f}")

    # -------------------------------------
    #            Visualize Mesh
    # -------------------------------------

    print("Opening Viewer...")

    # cst_wing with both aero overlays: delta-Cp panels (VLM) + span loading (nonlinear LL).
    prog.visualize(meshes, origin=True, vlm=vlm_result, ll=nll_result)
    # prog.visualize(meshes, origin=True, show_curves=True, show_workplanes=True, sdf_slice='xz')
    # prog.visualize(meshes, origin=True, show_curves=True, show_workplanes=True)
    # prog.visualize(isocontour=contours, isocontour_normals=True)
    # prog.visualize(meshes)
    # prog.visualize(meshes, raster_slice='xz', raster_epsilon=1e-12, raster_resolution=128)   # hard pixels
    # prog.visualize(meshes, raster_slice='xy', raster_epsilon=0.001, raster_resolution=128)   # soft pixels
    # prog.visualize(raster_slice='xy')           # raster drag-plane only
    # prog.visualize(meshes, origin=True, vlm=vlm_result)      # delta-Cp panels + wake over the SDF
    # prog.visualize(meshes, origin=True, ll=nll_result)        # span loading (bound line + lift whiskers) over the SDF

    # -------------------------------------
    #           Visualize Path
    # -------------------------------------

    # prog = CADProgram.load_from_yaml("examples/core/yaml/screw_extraction_bezier.yaml", device=device)
    # prog.visualize_path("extract")

    # -------------------------------------
    #       Field Slice Overlay
    # -------------------------------------

    # from torchcad import FieldSlice
    # xmin, ymin, zmin = prog.xyz_min
    # xmax, ymax, zmax = prog.xyz_max
    # H, W = 64, 64
    # u = torch.linspace(xmin, xmax, W).unsqueeze(0).expand(H, -1)
    # v = torch.linspace(ymin, ymax, H).unsqueeze(1).expand(-1, W)
    # field = torch.sin(3 * u) * torch.cos(2 * v) + 0.3 * torch.randn(H, W)
    # fs = FieldSlice(values=field, extents=((xmin, xmax), (ymin, ymax)), plane="xy", offset=(zmin + zmax) / 2, name="wind speed [m/s]", cmap="coolwarm", clim=(-2.0, 2.0), opacity=0.8)
    # prog.visualize(meshes, field_slices=fs)

    # -------------------------------------
    #           Save Mesh Image
    # -------------------------------------

    # prog.save_mesh_image(meshes, "~/Downloads/mesh.png", view="iso")


if __name__ == "__main__":
    import os

    os.chdir(Path(__file__).parent.parent)
    main()
