"""STL mesh export."""

from ._util import as_numpy


def save_mesh_stl(verts, faces, filename: str):
    """
    Save a mesh to STL file.

    Args:
        verts: [V, 3] vertex positions (torch.Tensor or array-like)
        faces: [F, 3] face indices (torch.Tensor or array-like)
        filename: Output file path (should end in .stl)

    Example:
        >>> save_mesh_stl(verts, faces, "output.stl")
    """
    import numpy as np
    import pyvista as pv

    verts_np = as_numpy(verts)
    faces_np = as_numpy(faces)

    n_faces = faces_np.shape[0]
    pv_faces = np.hstack([np.full((n_faces, 1), 3, dtype=np.int64), faces_np]).flatten()

    mesh = pv.PolyData(verts_np, pv_faces)
    mesh.save(filename)


def save_meshes_stl(meshes, filename: str):
    """
    Save multiple meshes to a single STL file.

    All meshes are concatenated into one file (like libfive does).
    Each body becomes part of the same STL mesh.

    Args:
        meshes: Dict mapping body name to (verts, faces) tuple. Each array may
            be a torch.Tensor or array-like.
        filename: Output file path (should end in .stl)

    Example:
        >>> meshes = {"bracket": (verts1, faces1), "bolt": (verts2, faces2)}
        >>> save_meshes_stl(meshes, "assembly.stl")
    """
    import numpy as np
    import pyvista as pv

    combined_verts = []
    combined_faces = []
    vertex_offset = 0

    for verts, faces in meshes.values():
        verts_np = as_numpy(verts)
        faces_np = as_numpy(faces)

        combined_verts.append(verts_np)
        combined_faces.append(faces_np + vertex_offset)
        vertex_offset += len(verts_np)

    all_verts = np.vstack(combined_verts)
    all_faces = np.vstack(combined_faces)

    n_faces = all_faces.shape[0]
    pv_faces = np.hstack(
        [np.full((n_faces, 1), 3, dtype=np.int64), all_faces]
    ).flatten()

    mesh = pv.PolyData(all_verts, pv_faces)
    mesh.save(filename)
