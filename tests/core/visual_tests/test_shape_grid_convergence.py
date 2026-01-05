#!/usr/bin/env python3
"""
Visual Test: Extended Shape Grid Convergence Analysis

Generates a 3x2 grid showing 6 different CAD shapes with:
- Top subplot: PyVista 3D rendering (scikit-image @ res 512)
- Middle subplot: Area convergence (skimage, sparse-dmc)
- Bottom subplot: Gradient convergence (sparse-dmc)

Run with: python tests/visual_tests/test_shape_grid_convergence.py
Output: tests/visual_tests/plots/shape_grid_convergence.png
"""

import os

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"  # Apple Silicon compatibility

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch
from matplotlib import gridspec

from torchcad import CADProgram

pv = pytest.importorskip("pyvista")

# ============================================================================
# Configuration
# ============================================================================

RESOLUTIONS = list(range(16, 200, 8))  # [16, 24, 32, 40, ..., 192]
GEOMETRY_RESOLUTION = 512  # For high-quality 3D visualization

SHAPES = [
    ("sphere.yaml", "Sphere"),
    ("box.yaml", "Box"),
    ("multi_body_three.yaml", "3-Body Multi"),
    ("complex_boolean_extrude.yaml", "Complex Extrude"),
    ("revolve_complex.yaml", "Complex Revolve"),
]

DEFAULT_COLORS = ["lightgrey", "lightcoral", "lightgreen", "lightblue"]

# Backend configuration: consistent colors and markers
BACKEND_CONFIG = {
    "skimage": {"color": "#1f77b4", "area_marker": "o-", "grad_marker": None},
    "sparse-dmc": {"color": "#2ca02c", "area_marker": "D-", "grad_marker": "D--"},
}

AREA_BACKENDS = ["skimage", "sparse-dmc"]
GRADIENT_BACKENDS = ["sparse-dmc"]  # Only differentiable backends


# ============================================================================
# Backend Availability Check
# ============================================================================


def check_backend_availability():
    """
    Check which backends are available. Both ship with torchcad.

    Returns:
        dict: Maps backend name to availability boolean
    """
    return {
        "skimage": True,
        "sparse-dmc": True,
    }


# ============================================================================
# Helper Functions
# ============================================================================


def compute_total_area(prog, mesh_result):
    """
    Compute total surface area for single-body or multi-body mesh.

    Args:
        prog: CADProgram instance
        mesh_result: Either MeshResult or Dict[str, MeshResult]

    Returns:
        float: Total surface area
    """
    if isinstance(mesh_result, dict):
        # Multi-body: sum areas across all bodies
        total = 0.0
        for result in mesh_result.values():
            area = prog.compute_surface_area(result)
            total += area.item()
        return total
    # Single-body: direct computation
    area = prog.compute_surface_area(mesh_result)
    return area.item()


def compute_total_area_tensor(prog, mesh_result):
    """
    Compute total surface area as a tensor (for gradient computation).

    Args:
        prog: CADProgram instance
        mesh_result: Either MeshResult or Dict[str, MeshResult]

    Returns:
        torch.Tensor: Total surface area (scalar tensor)
    """
    if isinstance(mesh_result, dict):
        # Multi-body: sum areas (as tensors)
        area_tensor = None
        for result in mesh_result.values():
            body_area = prog.compute_surface_area(result)
            if area_tensor is None:
                area_tensor = body_area
            else:
                area_tensor = area_tensor + body_area
        return area_tensor
    # Single-body
    return prog.compute_surface_area(mesh_result)


def create_grad_program(yaml_path, resolution):
    """
    Load program and convert scalar parameters to gradient-enabled tensors.

    Only scalar parameters (like radius, width, etc.) get requires_grad=True.
    List parameters (like center positions) are left as-is to avoid breaking
    the gradient chain when they're converted to tensors inside primitives.

    Args:
        yaml_path: Full path to YAML file
        resolution: Resolution to use for meshing

    Returns:
        CADProgram instance with requires_grad=True parameters
    """
    prog = CADProgram.load_from_yaml(yaml_path)

    # Convert only scalar numeric parameters to tensors with gradients
    # IMPORTANT: Use [1, 1] batched format for compatibility with pure-tensor architecture
    grad_params = {}
    for param_name, param_value in prog.params.items():
        if isinstance(param_value, (int, float)):
            # Scalar parameter - enable gradients in [1, 1] batched format
            grad_params[param_name] = torch.tensor(
                [[float(param_value)]], requires_grad=True, dtype=torch.float32
            )
        else:
            # List parameters, strings, etc. - keep as-is
            grad_params[param_name] = param_value

    # Update resolution in config
    config = prog.config.copy()
    config["bounds"]["resolution"] = resolution

    # Create new program with gradient-enabled parameters
    return CADProgram(config, params={**prog.params, **grad_params})


def compute_gradient_l2_norm(prog):
    """
    Compute L2 norm of all scalar parameter gradients.

    Collects all .grad tensors from scalar params and computes:
    ||grad|| = sqrt(sum((dA/dp_i)^2))

    Args:
        prog: CADProgram with parameters that have .grad populated

    Returns:
        float: L2 norm of concatenated gradients
    """
    grad_list = []

    # Collect all gradients from scalar parameters
    for param_value in prog.params.values():
        if isinstance(param_value, torch.Tensor) and param_value.grad is not None:
            grad_list.append(param_value.grad.flatten())

    if len(grad_list) == 0:
        return 0.0

    # Concatenate and compute L2 norm
    combined_grad = torch.cat(grad_list)
    return torch.norm(combined_grad, p=2).item()


def add_mesh_to_plotter(plotter, result, color):
    """
    Convert PyTorch mesh to PyVista format and add to plotter.

    Args:
        plotter: PyVista plotter instance
        result: MeshResult object (list-based format)
        color: Mesh color string
    """
    # MeshResult uses list-based format: vertices/faces are List[Tensor]
    # For single-batch shapes, extract the first (and only) batch element
    verts_tensor = (
        result.vertices[0] if isinstance(result.vertices, list) else result.vertices
    )
    faces_tensor = result.faces[0] if isinstance(result.faces, list) else result.faces

    # Convert to numpy
    verts_np = verts_tensor.detach().cpu().numpy()
    faces_np = faces_tensor.detach().cpu().numpy()

    # PyVista format: [n_verts, v0, v1, v2, n_verts, v3, v4, v5, ...]
    n_faces = faces_np.shape[0]
    pv_faces = np.hstack([np.full((n_faces, 1), 3, dtype=np.int64), faces_np]).flatten()

    # Create mesh and compute normals for smooth shading
    mesh = pv.PolyData(verts_np, pv_faces)
    mesh.compute_normals(inplace=True)

    # Add to plotter with nice lighting
    plotter.add_mesh(
        mesh,
        color=color,
        smooth_shading=True,
        specular=0.5,
        specular_power=15,
    )


# ============================================================================
# Subplot Rendering Functions
# ============================================================================


def render_geometry_subplot(ax, yaml_file, title):
    """
    Render 3D geometry using PyVista off-screen, embed in matplotlib axis.

    Handles both single-body and multi-body shapes:
    - Single body: Render with default color
    - Multi-body: Render each body with distinct color

    Args:
        ax: Matplotlib axis to render into
        yaml_file: Path to YAML file (relative to examples/)
        title: Title for subplot
    """
    print(f"  Rendering geometry (resolution {GEOMETRY_RESOLUTION})...")

    # Load program
    prog = CADProgram.load_from_yaml(f"examples/core/yaml/{yaml_file}")

    # Override resolution for high-quality visualization
    config = prog.config.copy()
    config["bounds"]["resolution"] = GEOMETRY_RESOLUTION
    prog_high_res = CADProgram(config, params=prog.params)

    # Generate mesh with scikit-image (more accurate for visualization)
    mesh_result = prog_high_res.mesh(mesher="skimage")

    # Determine if multi-body or single-body
    is_multi_body = isinstance(mesh_result, dict)

    # Create off-screen PyVista plotter
    plotter = pv.Plotter(off_screen=True, window_size=[800, 800])

    if is_multi_body:
        # Multi-body: Render each body with distinct color
        print(f"    Multi-body shape: {len(mesh_result)} bodies")
        for idx, (body_name, result) in enumerate(mesh_result.items()):
            add_mesh_to_plotter(
                plotter, result, color=DEFAULT_COLORS[idx % len(DEFAULT_COLORS)]
            )
    else:
        # Single-body: Render directly
        # MeshResult uses list-based format, extract first batch element for info
        verts_tensor = (
            mesh_result.vertices[0]
            if isinstance(mesh_result.vertices, list)
            else mesh_result.vertices
        )
        faces_tensor = (
            mesh_result.faces[0]
            if isinstance(mesh_result.faces, list)
            else mesh_result.faces
        )
        print(
            f"    Single-body shape: {verts_tensor.shape[0]} vertices, {faces_tensor.shape[0]} faces"
        )
        add_mesh_to_plotter(plotter, mesh_result, color="lightgrey")

    # Set camera to true isometric view (shows 3 faces, 120 deg axes)
    plotter.view_isometric()

    # Render to numpy image
    img = plotter.screenshot(return_img=True)
    plotter.close()

    # Embed in matplotlib
    ax.imshow(img)
    ax.set_title(title, fontsize=12, fontweight="bold")
    ax.axis("off")


def render_area_subplot(ax, yaml_file, available_backends, col):
    """
    Generate area convergence plot with all 4 backends on single Y-axis.

    Args:
        ax: Matplotlib axis to render into
        yaml_file: Path to YAML file (relative to examples/)
        available_backends: Dict of backend availability
        col: Column index for Y-axis label visibility
    """
    prog = CADProgram.load_from_yaml(f"examples/core/yaml/{yaml_file}")

    # Storage for results: backend -> list of areas
    areas = {b: [] for b in AREA_BACKENDS}

    print("  Computing area convergence...")
    for res in RESOLUTIONS:
        # Update resolution
        config = prog.config.copy()
        config["bounds"]["resolution"] = res
        prog_temp = CADProgram(config, params=prog.params)

        for backend in AREA_BACKENDS:
            if not available_backends.get(backend, False):
                areas[backend].append(float("nan"))
                continue

            try:
                mesh = prog_temp.mesh(mesher=backend)
                area = compute_total_area(prog_temp, mesh)
                areas[backend].append(area)
                print(f"    res={res:3d} {backend}: {area:.4f}")
            except Exception as e:
                print(
                    f"    WARNING: res={res:3d} {backend}: {e} (skipping, continuing...)"
                )
                areas[backend].append(float("nan"))

    # Plot each backend (reverse order so skimage plots on top)
    lines = []
    labels = []
    for idx, backend in enumerate(reversed(AREA_BACKENDS)):
        if not available_backends.get(backend, False):
            continue
        cfg = BACKEND_CONFIG[backend]
        # skimage on top (highest zorder), others below
        zorder = 10 if backend == "skimage" else 5 - idx
        line = ax.plot(
            RESOLUTIONS,
            areas[backend],
            cfg["area_marker"],
            label=backend,
            linewidth=2,
            markersize=6,
            color=cfg["color"],
            zorder=zorder,
            alpha=0.8,
        )[0]
        lines.append(line)
        labels.append(backend)

    ax.set_xlabel("Resolution", fontsize=10)
    ax.tick_params(axis="x", labelsize=9)
    ax.tick_params(axis="y", labelsize=9)

    if col == 0:
        ax.set_ylabel("Surface Area", fontsize=10)

    ax.legend(loc="best", fontsize=8, frameon=False)


def render_gradient_subplot(
    ax, yaml_file, available_backends, col, use_log_scale=False
):
    """
    Generate gradient convergence plot with 3 differentiable backends.

    Args:
        ax: Matplotlib axis to render into
        yaml_file: Path to YAML file (relative to examples/)
        available_backends: Dict of backend availability
        col: Column index for Y-axis label visibility
        use_log_scale: If True, use logarithmic Y-axis scale
    """
    # Storage for results: backend -> list of gradient norms
    gradient_norms = {b: [] for b in GRADIENT_BACKENDS}

    print("  Computing gradient convergence...")
    for res in RESOLUTIONS:
        for backend in GRADIENT_BACKENDS:
            if not available_backends.get(backend, False):
                gradient_norms[backend].append(float("nan"))
                continue

            try:
                # Create program with gradient-enabled parameters
                prog_grad = create_grad_program(f"examples/core/yaml/{yaml_file}", res)

                # Extract mesh with current backend
                mesh = prog_grad.mesh(mesher=backend)

                # Compute surface area (keep as tensor for gradients)
                area_tensor = compute_total_area_tensor(prog_grad, mesh)

                # Backward pass
                area_tensor.backward()

                # Compute L2 norm of all gradients
                l2_norm = compute_gradient_l2_norm(prog_grad)
                gradient_norms[backend].append(l2_norm)

                print(f"    res={res:3d} {backend}: grad_norm={l2_norm:.4f}")

            except Exception as e:
                print(
                    f"    WARNING: res={res:3d} {backend}: {e} (skipping, continuing...)"
                )
                gradient_norms[backend].append(float("nan"))

    # Plot each backend
    lines = []
    labels = []
    for backend in GRADIENT_BACKENDS:
        if not available_backends.get(backend, False):
            continue
        cfg = BACKEND_CONFIG[backend]
        line = ax.plot(
            RESOLUTIONS,
            gradient_norms[backend],
            cfg["grad_marker"],
            label=backend,
            linewidth=2,
            markersize=6,
            color=cfg["color"],
        )[0]
        lines.append(line)
        labels.append(backend)

    ax.set_xlabel("Resolution", fontsize=10)
    ax.tick_params(axis="x", labelsize=9)
    ax.tick_params(axis="y", labelsize=9)

    if use_log_scale:
        ax.set_yscale("log")

    if col == 0:
        ax.set_ylabel("Gradient L2 Norm", fontsize=10)

    ax.legend(loc="best", fontsize=8, frameon=False)


# ============================================================================
# Main Function
# ============================================================================


def main():
    """Generate extended shape grid with 3 subplots per shape."""
    # Ensure output directory exists
    Path("tests/visual_tests/plots").mkdir(parents=True, exist_ok=True)

    print(f"{'=' * 70}")
    print("Extended Shape Grid Convergence Analysis")
    print(f"{'=' * 70}")
    print(f"Resolutions: {RESOLUTIONS}")
    print(f"Geometry resolution: {GEOMETRY_RESOLUTION}")
    print(f"{'=' * 70}\n")

    # Check backend availability
    print("Checking backend availability...")
    available_backends = check_backend_availability()
    print(f"  Available backends: {[b for b, v in available_backends.items() if v]}")
    print()

    # Create figure with 3 columns x (6 shapes * 3 subplots each)
    # Layout: 2 rows of 3 shapes, each shape has 3 vertical subplots
    # Row structure: [geom, area, gradient, spacer, geom, area, gradient]
    # Total rows: 3 + 3 + 1 spacer = 7 rows
    fig = plt.figure(figsize=(18, 24))

    # Height ratios: [3D, Area, Gradient, spacer] x 2
    height_ratios = [3, 2, 2, 0.5, 3, 2, 2]
    gs = gridspec.GridSpec(
        7, 3, figure=fig, hspace=0.3, wspace=0.25, height_ratios=height_ratios
    )

    for idx, (yaml_file, title) in enumerate(SHAPES):
        # Determine position
        shape_row = 0 if idx < 3 else 4  # First 3 shapes: row 0, next 3: row 4
        col = idx % 3

        print(f"\n[{idx + 1}/6] Processing: {title} ({yaml_file})")
        print(f"{'-' * 70}")

        try:
            # Subplot 1: 3D geometry visualization
            ax_geom = fig.add_subplot(gs[shape_row, col])
            render_geometry_subplot(ax_geom, yaml_file, title)

            # Subplot 2: Area convergence
            ax_area = fig.add_subplot(gs[shape_row + 1, col])
            render_area_subplot(ax_area, yaml_file, available_backends, col)

            # Subplot 3: Gradient convergence (log scale for all)
            ax_grad = fig.add_subplot(gs[shape_row + 2, col])
            render_gradient_subplot(
                ax_grad, yaml_file, available_backends, col, use_log_scale=True
            )

        except Exception as e:
            print(f"ERROR processing {yaml_file}: {e}")
            import traceback

            traceback.print_exc()

    # Save figure
    output_path = "tests/visual_tests/plots/shape_grid_convergence.png"
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    print(f"\n{'=' * 70}")
    print(f"Plot saved to: {output_path}")
    print(f"{'=' * 70}\n")

    # Verification
    file_size = Path(output_path).stat().st_size
    print(f"Verification: File size = {file_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
