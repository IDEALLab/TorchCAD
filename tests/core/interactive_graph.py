"""
Interactive Graph Demo

Demonstrates graph format: load YAML, show graph structure, mesh, visualize.

Note: Graph format preserves structure but not numeric params (radius, size).
      For meshing, load from YAML which has the actual values.

Usage:
    python tests/interactive_from_graph.py
"""

import os
import sys
import time
from pathlib import Path

# Enable MPS fallback for torch.unique on Apple Silicon
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from torchcad import CADProgram


def main():
    # -------------------------------------
    #     Load from YAML
    # -------------------------------------

    input_type = "graph"

    example = "union_2d_extrude"

    if input_type == "yaml":
        yaml_path = f"examples/core/yaml/{example}.yaml"
        prog = CADProgram.load_from_yaml(yaml_path)
    elif input_type == "graph":
        graph_path = f"examples/core/graph/{example}.pt"
        prog = CADProgram.load_from_graph(graph_path)
    else:
        raise ValueError(f"Invalid input type: {input_type}")

    # -------------------------------------
    #     Show Graph Structure
    # -------------------------------------

    print("\nGenerating graph visualization...")
    prog.show_graph()  # Opens matplotlib popup

    # Or to save as PDF:
    # prog.save_graph("~/Downloads/graph_output.pdf")  # Saves as graph_output.pdf

    # -------------------------------------
    #                Mesh
    # -------------------------------------

    print(
        f"\nMeshing with bounds: {prog.xyz_min} to {prog.xyz_max}, resolution={prog.resolution}..."
    )

    start_time = time.time()

    mesh = prog.mesh(
        mesher="skimage",
    )

    end_time = time.time()
    print(f"Time: {end_time - start_time:.2f}s")
    print(f"Mesh: {mesh.vertices[0].shape[0]} vertices, {mesh.faces[0].shape[0]} faces")

    # -------------------------------------
    #            Visualize Mesh
    # -------------------------------------

    print("\nOpening PyVista viewer...")
    # prog.visualize(mesh, origin=True)


if __name__ == "__main__":
    os.chdir(Path(__file__).parent.parent.parent)
    main()
