"""
Visualize project_mesh: side-by-side comparison of projected vs fresh mesh.

Iteratively projects a mesh through a parameter sweep, then displays
the projected result next to a fresh DMC mesh for comparison.
"""

import os
import sys
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch

from torchcad import CADProgram
from torchcad.mesh import project_mesh

# =============================================
#              Parameters
# =============================================

YAML_PATH = "examples/core/yaml/revolve_complex.yaml"
PARAM_NAME = "major_radius"
START_VALUE = 1.8
END_VALUE = 1.82
STEPS = 5
BACKEND = "sparse-dmc"
RESOLUTION = 128  # set to None to use YAML resolution


def main():
    prog = CADProgram.load_from_yaml(YAML_PATH)

    # Override resolution if requested
    if RESOLUTION is not None:
        prog.config["bounds"]["resolution"] = RESOLUTION
        prog.resolution = RESOLUTION

    values = torch.linspace(START_VALUE, END_VALUE, STEPS + 1)

    # Initial full mesh at start value
    prog_0 = prog.with_params(**{PARAM_NAME: torch.tensor([[values[0]]])})

    print(f"Step 0/{STEPS}: {PARAM_NAME}={values[0]:.3f} — full mesh")
    mesh_prev = prog_0.mesh(mesher=BACKEND)
    print(
        f"  vertices={mesh_prev.vertices[0].shape[0]}, faces={mesh_prev.faces[0].shape[0]}"
    )

    # Iterative projection
    for i in range(1, STEPS + 1):
        val = values[i]
        prog_i = prog.with_params(**{PARAM_NAME: torch.tensor([[val]])})

        mesh_prev = project_mesh(mesh_prev, prog_i)
        print(f"Step {i}/{STEPS}: {PARAM_NAME}={val:.3f} — projected")

    # Fresh mesh at final value for comparison
    prog_final = prog.with_params(**{PARAM_NAME: torch.tensor([[values[-1]]])})
    print(f"\nFresh mesh at {PARAM_NAME}={values[-1]:.3f}...")
    mesh_fresh = prog_final.mesh(mesher=BACKEND)

    # Side-by-side visualization
    import pyvista as pv

    plotter = pv.Plotter(shape=(1, 2))

    # Left: projected mesh
    plotter.subplot(0, 0)
    v_proj = mesh_prev.vertices[0].detach().cpu().numpy()
    f_proj = mesh_prev.faces[0].detach().cpu().numpy()
    pv_faces_proj = [[3, *f] for f in f_proj]
    mesh_pv_proj = pv.PolyData(v_proj, pv_faces_proj)
    plotter.add_mesh(mesh_pv_proj, color="steelblue", show_edges=True)
    plotter.add_title(
        f"Projected ({STEPS} steps)\n"
        f"{PARAM_NAME}: {values[0]:.2f} -> {values[-1]:.2f}\n"
        f"V={v_proj.shape[0]}, F={f_proj.shape[0]}"
    )

    # Right: fresh mesh
    plotter.subplot(0, 1)
    v_fresh = mesh_fresh.vertices[0].detach().cpu().numpy()
    f_fresh = mesh_fresh.faces[0].detach().cpu().numpy()
    pv_faces_fresh = [[3, *f] for f in f_fresh]
    mesh_pv_fresh = pv.PolyData(v_fresh, pv_faces_fresh)
    plotter.add_mesh(mesh_pv_fresh, color="coral", show_edges=True)
    plotter.add_title(
        f"Fresh DMC\n"
        f"{PARAM_NAME}={values[-1]:.2f}\n"
        f"V={v_fresh.shape[0]}, F={f_fresh.shape[0]}"
    )

    plotter.link_views()
    plotter.show()


if __name__ == "__main__":
    os.chdir(Path(__file__).parent.parent)
    main()
