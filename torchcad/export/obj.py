"""OBJ mesh export."""

from ._util import as_numpy


def save_mesh_obj(verts, faces, filename: str):
    """
    Save a mesh to OBJ file.

    Args:
        verts: [V, 3] vertex positions (torch.Tensor or array-like)
        faces: [F, 3] face indices (0-indexed, will be converted to 1-indexed;
            torch.Tensor or array-like)
        filename: Output file path (should end in .obj)

    Example:
        >>> save_mesh_obj(verts, faces, "output.obj")
    """
    verts_np = as_numpy(verts)
    faces_np = as_numpy(faces)

    with open(filename, "w") as f:
        # Write vertices
        f.writelines(f"v {v[0]} {v[1]} {v[2]}\n" for v in verts_np)

        # Write faces (OBJ uses 1-indexed vertices)
        f.writelines(
            f"f {face[0] + 1} {face[1] + 1} {face[2] + 1}\n" for face in faces_np
        )


def save_meshes_obj(meshes, filename: str):
    """
    Save multiple meshes to a single OBJ file.

    Each body is written as a separate group (g) in the OBJ file,
    allowing them to be identified when imported into other software.

    Args:
        meshes: Dict mapping body name to (verts, faces) tuple. Each array may
            be a torch.Tensor or array-like.
        filename: Output file path (should end in .obj)

    Example:
        >>> meshes = {"bracket": (verts1, faces1), "bolt": (verts2, faces2)}
        >>> save_meshes_obj(meshes, "assembly.obj")
    """
    vertex_offset = 0

    with open(filename, "w") as f:
        f.write("# TorchCAD multi-body export\n\n")

        # First pass: write all vertices
        for name, (verts, faces) in meshes.items():
            verts_np = as_numpy(verts)
            f.write(f"# Vertices for {name}\n")
            f.writelines(f"v {v[0]} {v[1]} {v[2]}\n" for v in verts_np)
            f.write("\n")

        # Second pass: write faces with groups
        vertex_offset = 0
        for name, (verts, faces) in meshes.items():
            verts_np = as_numpy(verts)
            faces_np = as_numpy(faces)

            f.write(f"g {name}\n")
            # OBJ is 1-indexed, plus offset for previous bodies
            f.writelines(
                f"f {face[0] + 1 + vertex_offset} {face[1] + 1 + vertex_offset} {face[2] + 1 + vertex_offset}\n"
                for face in faces_np
            )
            f.write("\n")

            vertex_offset += len(verts_np)
