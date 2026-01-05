"""Point cloud export: PLY (binary, with normals) and NPZ."""

from pathlib import Path

import numpy as np
from torch import Tensor


def save_point_cloud(points: Tensor, normals: Tensor, path: str) -> None:
    """
    Save points and normals as binary little-endian PLY or as NPZ (keys 'points', 'normals').

    Args:
        points: [N, 3] positions.
        normals: [N, 3] unit normals.
        path: Output path, ending in .ply or .npz.
    """
    xyz = points.detach().cpu().numpy().astype(np.float32)
    nxyz = normals.detach().cpu().numpy().astype(np.float32)
    suffix = Path(path).suffix
    if suffix == ".npz":
        np.savez(path, points=xyz, normals=nxyz)
        return
    if suffix != ".ply":
        raise ValueError(f"Point cloud path must end in .ply or .npz, got {path!r}.")
    header = (
        "ply\nformat binary_little_endian 1.0\n"
        f"element vertex {xyz.shape[0]}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "end_header\n"
    )
    with open(path, "wb") as file:
        file.write(header.encode("ascii"))
        file.write(np.concatenate([xyz, nxyz], axis=1).astype("<f4").tobytes())
