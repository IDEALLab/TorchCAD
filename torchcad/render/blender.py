"""
Blender rendering backend for save_mesh_image.

Renders meshes using Blender's Cycles engine in headless mode,
producing publication-quality images with matte clay materials,
3-point lighting, and soft shadows (the standard SIGGRAPH look).

Requires Blender installed as a standalone application.
"""

from __future__ import annotations

import glob
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ..mesh import MeshResult

# ---------------------------------------------------------------------------
# Color lookup
# ---------------------------------------------------------------------------

CSS_COLORS: dict[str, tuple[float, float, float]] = {
    # TorchCAD palette
    "lightgrey": (0.827, 0.827, 0.827),
    "steelblue": (0.275, 0.510, 0.706),
    "coral": (1.000, 0.498, 0.314),
    "mediumseagreen": (0.235, 0.702, 0.443),
    "orchid": (0.855, 0.439, 0.839),
    "goldenrod": (0.855, 0.647, 0.125),
    "slategrey": (0.439, 0.502, 0.565),
    "slategray": (0.439, 0.502, 0.565),
    "tomato": (1.000, 0.388, 0.278),
    # Common extras
    "white": (1.000, 1.000, 1.000),
    "black": (0.000, 0.000, 0.000),
    "red": (1.000, 0.000, 0.000),
    "green": (0.000, 0.502, 0.000),
    "blue": (0.000, 0.000, 1.000),
    "grey": (0.502, 0.502, 0.502),
    "gray": (0.502, 0.502, 0.502),
    "darkgrey": (0.663, 0.663, 0.663),
    "darkgray": (0.663, 0.663, 0.663),
    "lightblue": (0.678, 0.847, 0.902),
    "lightcoral": (0.941, 0.502, 0.502),
    "lightgreen": (0.565, 0.933, 0.565),
    "lightyellow": (1.000, 1.000, 0.878),
    "lightpink": (1.000, 0.714, 0.757),
    "lightsalmon": (1.000, 0.627, 0.478),
    "lightcyan": (0.878, 1.000, 1.000),
    "plum": (0.867, 0.627, 0.867),
    "orange": (1.000, 0.647, 0.000),
    "yellow": (1.000, 1.000, 0.000),
    "cyan": (0.000, 1.000, 1.000),
    "magenta": (1.000, 0.000, 1.000),
    "silver": (0.753, 0.753, 0.753),
    "navy": (0.000, 0.000, 0.502),
    "teal": (0.000, 0.502, 0.502),
    "maroon": (0.502, 0.000, 0.000),
    "olive": (0.502, 0.502, 0.000),
}

# Default palette (matches render.py _MULTI_BODY_PALETTE)
_MULTI_BODY_PALETTE = [
    "lightgrey",
    "steelblue",
    "coral",
    "mediumseagreen",
    "orchid",
    "goldenrod",
    "slategrey",
    "tomato",
]

# ---------------------------------------------------------------------------
# Camera direction vectors per view
# ---------------------------------------------------------------------------

VIEW_CAMERA_BLENDER: dict[str, tuple[float, float, float]] = {
    "iso": (1.0, -1.0, 0.8),
    "front": (1.0, 0.0, 0.0),  # looking along -X (views YZ plane)
    "back": (-1.0, 0.0, 0.0),
    "left": (0.0, 1.0, 0.0),  # looking along -Y (views XZ plane)
    "right": (0.0, -1.0, 0.0),
    "top": (0.0, 0.0, 1.0),  # looking along -Z (views XY plane)
    "bottom": (0.0, 0.0, -1.0),
}


def _resolve_color(name: str) -> tuple[float, float, float]:
    """Resolve a CSS color name or hex string to (R, G, B) floats in [0, 1]."""
    if name.startswith("#"):
        hex_str = name.lstrip("#")
        if len(hex_str) == 3:
            hex_str = "".join(c * 2 for c in hex_str)
        if len(hex_str) != 6:
            msg = f"Invalid hex color '{name}'. Use '#RRGGBB' or '#RGB'."
            raise ValueError(msg)
        r = int(hex_str[0:2], 16)
        g = int(hex_str[2:4], 16)
        b = int(hex_str[4:6], 16)
        return (r / 255.0, g / 255.0, b / 255.0)

    lower = name.lower().replace(" ", "")
    if lower not in CSS_COLORS:
        available = ", ".join(sorted(CSS_COLORS))
        msg = f"Unknown color '{name}'. Use hex '#RRGGBB' or one of: {available}"
        raise ValueError(msg)
    return CSS_COLORS[lower]


# ---------------------------------------------------------------------------
# Blender detection
# ---------------------------------------------------------------------------


def find_blender(blender_path: str | None = None) -> str:
    """Find the Blender executable.

    Args:
        blender_path: Explicit path to the Blender binary. If provided and
            the file exists, it is returned directly.

    Returns:
        Absolute path to the Blender executable.

    Raises:
        FileNotFoundError: If Blender cannot be found.
    """
    if blender_path is not None:
        p = Path(blender_path)
        if p.exists():
            return str(p)
        msg = f"Blender not found at '{blender_path}'."
        raise FileNotFoundError(msg)

    # macOS
    if sys.platform == "darwin":
        mac_path = Path("/Applications/Blender.app/Contents/MacOS/Blender")
        if mac_path.exists():
            return str(mac_path)

    # Windows — glob for version directories
    if sys.platform == "win32":
        matches = glob.glob(r"C:\Program Files\Blender Foundation\Blender*\blender.exe")
        if matches:
            # Pick the latest version (highest alphabetically)
            return max(matches)

    # Linux and general fallback
    which = shutil.which("blender")
    if which is not None:
        return which

    msg = (
        "Blender not found. Install from https://www.blender.org/download/ "
        "or pass blender_path='/path/to/blender'"
    )
    raise FileNotFoundError(msg)


# ---------------------------------------------------------------------------
# Temp OBJ export
# ---------------------------------------------------------------------------


def _write_temp_obj(
    bodies: list[tuple[str | None, Any, Any]],
    path: str,
) -> None:
    """Write mesh bodies to an OBJ file.

    Args:
        bodies: List of (name, verts_np, faces_np) tuples.
            verts_np: [V, 3] numpy array, faces_np: [F, 3] numpy array (0-indexed).
        path: Output file path.
    """
    vertex_offset = 0
    with open(path, "w") as f:
        f.write("# TorchCAD Blender export\n\n")

        # Write all vertices first
        for name, verts_np, _faces_np in bodies:
            label = name or "mesh"
            f.write(f"# Vertices for {label}\n")
            f.writelines(f"v {v[0]} {v[1]} {v[2]}\n" for v in verts_np)
            f.write("\n")

        # Write faces with groups
        vertex_offset = 0
        for name, verts_np, faces_np in bodies:
            label = name or "mesh"
            f.write(f"g {label}\n")
            f.writelines(
                f"f {face[0] + 1 + vertex_offset}"
                f" {face[1] + 1 + vertex_offset}"
                f" {face[2] + 1 + vertex_offset}\n"
                for face in faces_np
            )
            f.write("\n")
            vertex_offset += len(verts_np)


# ---------------------------------------------------------------------------
# Blender script generation
# ---------------------------------------------------------------------------


def _build_blender_script(
    *,
    obj_path: str,
    output_path: str,
    body_colors: list[tuple[str, tuple[float, float, float]]],
    camera_direction: tuple[float, float, float],
    mesh_center: tuple[float, float, float],
    mesh_min_z: float,
    mesh_diagonal: float,
    window_size: tuple[int, int],
    samples: int,
    image_format: str = "PNG",
) -> str:
    """Generate the Blender Python script for rendering.

    All parameters are baked into the script as literals so that Blender
    can execute it without any external dependencies.
    """
    # Serialize body_colors as a Python literal
    colors_literal = repr(body_colors)

    script = f"""\
import bpy
import math
from mathutils import Vector

# ---- Parameters (baked in by TorchCAD) ----
OBJ_PATH = {obj_path!r}
OUTPUT_PATH = {output_path!r}
BODY_COLORS = {colors_literal}
CAMERA_DIR = Vector({camera_direction!r})
MESH_CENTER = Vector({mesh_center!r})
MESH_MIN_Z = {mesh_min_z!r}
MESH_DIAGONAL = {mesh_diagonal!r}
WINDOW_SIZE = {window_size!r}
SAMPLES = {samples!r}
TRANSPARENT_BG = True

# ---- 1. Clear scene ----
bpy.ops.wm.read_factory_settings(use_empty=True)

# ---- 2. Import OBJ ----
if bpy.app.version >= (3, 5, 0):
    bpy.ops.wm.obj_import(filepath=OBJ_PATH)
else:
    bpy.ops.import_scene.obj(filepath=OBJ_PATH)

# ---- 3. Fix normals + smooth shading + materials ----
imported_meshes = [obj for obj in bpy.data.objects if obj.type == "MESH"]

for obj in imported_meshes:
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)

    # Recalculate normals (fixes marching cubes artifacts)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Smooth shading
    bpy.ops.object.shade_smooth()
    obj.select_set(False)

    # Find matching color
    color_rgb = (0.827, 0.827, 0.827)  # default lightgrey
    for body_name, rgb in BODY_COLORS:
        if obj.name.lower().startswith(body_name.lower()):
            color_rgb = rgb
            break

    # Plastic material (BlenderToolbox standard)
    mat = bpy.data.materials.new(name=f"plastic_{{obj.name}}")
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    links = mat.node_tree.links
    bsdf = nodes.get("Principled BSDF")

    if bsdf is not None:
        bsdf.inputs["Roughness"].default_value = 0.3
        bsdf.inputs["IOR"].default_value = 1.45
        if bpy.app.version >= (4, 0, 0):
            bsdf.inputs["Specular IOR Level"].default_value = 0.5
        else:
            bsdf.inputs["Specular"].default_value = 0.5

        # Color chain: Color -> Brightness/Contrast -> AO multiply -> Base Color
        # Brightness/Contrast node (contrast=2.0 makes the material pop)
        bc = nodes.new("ShaderNodeBrightContrast")
        bc.inputs["Bright"].default_value = 0.0
        bc.inputs["Contrast"].default_value = 2.0
        bc.inputs["Color"].default_value = (*color_rgb, 1.0)

        # Ambient Occlusion node
        ao = nodes.new("ShaderNodeAmbientOcclusion")
        ao.inputs["Distance"].default_value = 10.0

        # Mix node (AO * color)
        mix = nodes.new("ShaderNodeMix")
        mix.data_type = "RGBA"
        mix.blend_type = "MULTIPLY"
        mix.inputs["Factor"].default_value = 1.0

        # Wire up: BC.Color -> Mix.A, AO.Color -> Mix.B, Mix.Result -> BSDF.BaseColor
        links.new(bc.outputs["Color"], mix.inputs[6])  # A (RGBA)
        links.new(ao.outputs["Color"], mix.inputs[7])  # B (RGBA)
        links.new(mix.outputs[2], bsdf.inputs["Base Color"])  # Result (RGBA)

    obj.data.materials.clear()
    obj.data.materials.append(mat)

# ---- 4. Tracking target (empty at mesh center) ----
empty = bpy.data.objects.new("Target", None)
empty.location = MESH_CENTER
bpy.context.collection.objects.link(empty)

# ---- 5. Sun light + ambient (BlenderToolbox standard) ----
sun_data = bpy.data.lights.new(name="Sun", type="SUN")
sun_data.energy = 1.5
sun_data.angle = 0.5  # shadow softness in radians
sun_obj = bpy.data.objects.new("Sun", sun_data)
sun_obj.rotation_euler = (math.radians(6), math.radians(-30), math.radians(-155))
bpy.context.collection.objects.link(sun_obj)

# ---- 6. Ground plane (shadow catcher with transmission) ----
D = MESH_DIAGONAL
cx, cy, cz = MESH_CENTER
bpy.ops.mesh.primitive_plane_add(size=100, location=(cx, cy, MESH_MIN_Z))
ground = bpy.context.active_object
ground.name = "GroundPlane"
ground.is_shadow_catcher = True

# Shadow brightness via transmission (BlenderToolbox technique)
mat_ground = bpy.data.materials.new("GroundMat")
mat_ground.use_nodes = True
bsdf_ground = mat_ground.node_tree.nodes["Principled BSDF"]
if bpy.app.version >= (4, 0, 0):
    bsdf_ground.inputs["Transmission Weight"].default_value = 0.95
else:
    bsdf_ground.inputs["Transmission"].default_value = 0.95
ground.data.materials.clear()
ground.data.materials.append(mat_ground)

# ---- 7. Camera ----
cam_data = bpy.data.cameras.new("Camera")
cam_data.type = "PERSP"
cam_data.lens = 45  # mm — standard geometry paper focal length

# Auto-calculate distance to frame the object
fov_rad = 2 * math.atan(36 / (2 * 45))  # 36mm sensor, 45mm lens
distance = (MESH_DIAGONAL / 2) / math.tan(fov_rad / 2) * 2.0

cam_obj = bpy.data.objects.new("Camera", cam_data)
direction = CAMERA_DIR.normalized()
cam_obj.location = MESH_CENTER + direction * distance
bpy.context.collection.objects.link(cam_obj)
bpy.context.scene.camera = cam_obj

# Track to mesh center
track = cam_obj.constraints.new(type="TRACK_TO")
track.target = empty
track.track_axis = "TRACK_NEGATIVE_Z"
track.up_axis = "UP_Y"

# ---- 8. Render settings (BlenderToolbox standard) ----
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.samples = SAMPLES
scene.cycles.max_bounces = 6
scene.cycles.film_exposure = 1.5
scene.cycles.use_denoising = False  # OFF — denoising corrupts shadow alpha
scene.render.resolution_x = WINDOW_SIZE[0]
scene.render.resolution_y = WINDOW_SIZE[1]
scene.render.image_settings.file_format = {image_format!r}

# GPU auto-detect (try each backend, fall back to CPU)
prefs = bpy.context.preferences.addons.get("cycles")
if prefs is not None:
    for device_type in ("OPTIX", "HIP", "ONEAPI", "CUDA", "METAL"):
        try:
            prefs.preferences.compute_device_type = device_type
            scene.cycles.device = "GPU"
            break
        except Exception:
            continue

# Ambient world (dim fill light)
world = bpy.data.worlds.new("World")
scene.world = world
world.use_nodes = True
bg_node = world.node_tree.nodes["Background"]
bg_node.inputs["Color"].default_value = (0.1, 0.1, 0.1, 1.0)
bg_node.inputs["Strength"].default_value = 1.0

# Transparent background
if TRANSPARENT_BG:
    scene.render.film_transparent = True

# Color management — Standard preserves pure colors (not Filmic)
scene.view_settings.view_transform = "Standard"

# ---- 9. Compositor — shadow threshold cleanup ----
scene.use_nodes = True
comp_tree = getattr(scene, "node_tree", None)
if comp_tree is not None:
    comp_nodes = comp_tree.nodes
    comp_links = comp_tree.links

    render_node = comp_nodes.get("Render Layers")
    composite_node = comp_nodes.get("Composite")

    if render_node and composite_node:
        # Remove default links
        for link in list(comp_links):
            comp_links.remove(link)

        # ColorRamp on alpha to clean up shadow halo
        ramp = comp_nodes.new("CompositorNodeValToRGB")
        ramp.color_ramp.interpolation = "CARDINAL"
        ramp.color_ramp.elements[0].position = 0.05

        comp_links.new(render_node.outputs["Alpha"], ramp.inputs["Fac"])
        comp_links.new(render_node.outputs["Image"], composite_node.inputs["Image"])
        comp_links.new(ramp.outputs["Alpha"], composite_node.inputs["Alpha"])

# ---- 10. Render ----
scene.render.filepath = OUTPUT_PATH
bpy.ops.render.render(write_still=True)
"""
    return script


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def save_mesh_image_blender(
    mesh_result: MeshResult | dict[str, MeshResult],
    path: str,
    view: str = "iso",
    format: str = "png",
    color: str = "lightgrey",
    colors: dict[str, str] | None = None,
    window_size: tuple[int, int] = (800, 600),
    samples: int = 128,
    blender_path: str | None = None,
) -> None:
    """Render mesh to image using Blender Cycles.

    Args:
        mesh_result: MeshResult object, or dict[str, MeshResult] for multi-body.
        path: Output file path (extension added if not present).
        view: Camera view ('iso', 'front', 'back', 'left', 'right', 'top', 'bottom').
        format: Output format ('png', 'jpg').
        color: Mesh color for single-body (default: 'lightgrey').
        colors: Color dict for multi-body (default: auto-assign from palette).
        window_size: Image dimensions (width, height) in pixels.
        samples: Cycles render samples (default: 128). Lower = faster, higher = cleaner.
        blender_path: Explicit path to Blender binary. Auto-detected if None.

    Raises:
        FileNotFoundError: If Blender cannot be found.
        ValueError: If view or format is invalid, or a color cannot be resolved.
        RuntimeError: If Blender rendering fails.
    """
    import numpy as np

    if view not in VIEW_CAMERA_BLENDER:
        available = list(VIEW_CAMERA_BLENDER.keys())
        msg = f"Unknown view '{view}'. Available views: {available}"
        raise ValueError(msg)

    if format not in ("png", "jpg"):
        msg = (
            f"Blender backend supports 'png' and 'jpg' formats, got '{format}'. "
            "For PDF, use backend='pyvista'."
        )
        raise ValueError(msg)

    # Find Blender
    blender_exe = find_blender(blender_path)

    # Ensure path has correct extension
    out_path = Path(path)
    if not out_path.suffix:
        out_path = out_path.with_suffix(f".{format}")
    out_path = out_path.resolve()

    # Normalize input to list of (name, MeshResult) pairs
    bodies_raw: list[tuple[str | None, MeshResult]]
    if isinstance(mesh_result, dict):
        bodies_raw = list(mesh_result.items())
    else:
        bodies_raw = [(None, mesh_result)]

    # Extract numpy arrays and compute bounds
    bodies: list[tuple[str | None, np.ndarray, np.ndarray]] = []
    all_mins = []
    all_maxs = []

    for name, mr in bodies_raw:
        verts = mr.vertices[0]
        faces = mr.faces[0]
        if verts.numel() == 0 or faces.numel() == 0:
            continue
        verts_np = verts.detach().cpu().numpy()
        faces_np = faces.detach().cpu().numpy()
        bodies.append((name, verts_np, faces_np))
        all_mins.append(verts_np.min(axis=0))
        all_maxs.append(verts_np.max(axis=0))

    if not bodies:
        msg = "No non-empty meshes to render."
        raise ValueError(msg)

    bounds_min = np.min(np.stack(all_mins), axis=0)
    bounds_max = np.max(np.stack(all_maxs), axis=0)
    center = ((bounds_min + bounds_max) / 2).tolist()
    diagonal = float(np.linalg.norm(bounds_max - bounds_min))
    min_z = float(bounds_min[2])

    # Resolve colors for each body
    body_colors: list[tuple[str, tuple[float, float, float]]] = []
    for i, (name, _v, _f) in enumerate(bodies):
        label = name or "mesh"
        if name is not None and colors and name in colors:
            rgb = _resolve_color(colors[name])
        elif name is None:
            rgb = _resolve_color(color)
        else:
            palette_name = _MULTI_BODY_PALETTE[i % len(_MULTI_BODY_PALETTE)]
            rgb = _resolve_color(palette_name)
        body_colors.append((label, rgb))

    # Write temp files and run Blender
    with tempfile.TemporaryDirectory(prefix="torchcad_blender_") as tmp_dir:
        obj_file = str(Path(tmp_dir) / "mesh.obj")
        script_file = str(Path(tmp_dir) / "render.py")

        _write_temp_obj(bodies, obj_file)

        # Map format to Blender's file_format name
        blender_format = {"png": "PNG", "jpg": "JPEG"}[format]

        script = _build_blender_script(
            obj_path=obj_file,
            output_path=str(out_path),
            body_colors=body_colors,
            camera_direction=VIEW_CAMERA_BLENDER[view],
            mesh_center=tuple(center),
            mesh_min_z=min_z,
            mesh_diagonal=diagonal,
            window_size=window_size,
            samples=samples,
            image_format=blender_format,
        )

        with open(script_file, "w") as f:
            f.write(script)

        try:
            subprocess.run(
                [blender_exe, "--background", "--python", script_file],
                capture_output=True,
                text=True,
                timeout=300,
                check=True,
            )
        except subprocess.CalledProcessError as err:
            stderr = err.stderr.strip()
            msg = f"Blender rendering failed (exit code {err.returncode}).\n{stderr}"
            raise RuntimeError(msg)

    if not out_path.exists():
        msg = (
            f"Blender render completed but output file not found at '{out_path}'. "
            "Check Blender installation and permissions."
        )
        raise RuntimeError(msg)
