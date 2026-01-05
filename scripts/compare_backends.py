"""Compare sparse-dmc vs skimage mesh quality for key test shapes."""

import sys

sys.path.insert(0, ".")

import torch
from torchcad.mesh_metrics import (
    _compute_surface_area_and_flux_from_mesh,
    _compute_volume_from_mesh,
    _is_watertight,
)

from torchcad.mesh import sdf_to_mesh
from torchcad.program import CADProgram


def count_nonmanifold_edges(faces):
    """Count edges with valence != 2."""
    edges = torch.cat(
        [
            faces[:, [0, 1]],
            faces[:, [1, 2]],
            faces[:, [2, 0]],
        ],
        dim=0,
    )
    edges = torch.sort(edges, dim=1).values
    _, counts = torch.unique(edges, dim=0, return_counts=True)
    nonmanifold = (counts != 2).sum().item()
    boundary = (counts == 1).sum().item()
    high_valence = (counts > 2).sum().item()
    return nonmanifold, boundary, high_valence, len(counts)


def count_degenerate_faces(vertices, faces):
    """Count zero-area triangles."""
    v0 = vertices[faces[:, 0]]
    v1 = vertices[faces[:, 1]]
    v2 = vertices[faces[:, 2]]
    cross = torch.cross(v1 - v0, v2 - v0, dim=1)
    areas = torch.norm(cross, dim=1) / 2.0
    return (areas < 1e-10).sum().item()


def analyze_mesh(name, vertices, faces):
    """Print mesh quality metrics."""
    V, F = vertices.shape[0], faces.shape[0]
    area, flux = _compute_surface_area_and_flux_from_mesh(vertices, faces)
    volume = _compute_volume_from_mesh(vertices, faces)
    watertight = _is_watertight(faces)
    nm, boundary, hv, total_edges = count_nonmanifold_edges(faces)
    degen = count_degenerate_faces(vertices, faces)

    print(f"  {name}:")
    print(f"    Vertices: {V:,}   Faces: {F:,}")
    print(f"    Surface area: {area.item():.4f}")
    print(f"    Volume: {volume.item():.4f}")
    print(f"    Flux loss: {flux.item():.6f}  (0 = perfect closure)")
    print(f"    Watertight: {watertight}")
    print(
        f"    Edges: {total_edges:,} total, {nm} non-manifold ({boundary} boundary, {hv} high-valence)"
    )
    print(f"    Degenerate faces: {degen}")
    return {
        "V": V,
        "F": F,
        "area": area.item(),
        "volume": volume.item(),
        "flux": flux.item(),
        "watertight": watertight,
        "nm": nm,
        "degen": degen,
    }


def compare_shape(yaml_path, resolution=128):
    """Compare backends for a single shape."""
    prog = CADProgram.load_from_yaml(yaml_path)
    prog._build_shapes()
    shape = prog._shape

    xyz_min = prog.xyz_min
    xyz_max = prog.xyz_max

    print(f"\n{'=' * 60}")
    print(f"Shape: {yaml_path}")
    print(f"Resolution: {resolution}")
    print(f"{'=' * 60}")

    # skimage
    try:
        result_sk = sdf_to_mesh(
            shape,
            xyz_min,
            xyz_max,
            resolution,
            mesher="skimage",
            batch_size=shape.batch_size,
        )
        sk = analyze_mesh("skimage", result_sk.vertices[0], result_sk.faces[0])
    except Exception as e:
        print(f"  skimage: FAILED — {e}")
        sk = None

    # sparse-dmc
    result_dmc = sdf_to_mesh(
        shape,
        xyz_min,
        xyz_max,
        resolution,
        mesher="sparse-dmc",
        batch_size=shape.batch_size,
    )
    dmc = analyze_mesh("sparse-dmc", result_dmc.vertices[0], result_dmc.faces[0])

    if sk:
        print("\n  Delta (dmc - skimage):")
        print(
            f"    Area:   {dmc['area'] - sk['area']:+.4f} ({(dmc['area'] / sk['area'] - 1) * 100:+.1f}%)"
        )
        print(
            f"    Volume: {dmc['volume'] - sk['volume']:+.4f} ({(dmc['volume'] / max(sk['volume'], 1e-9) - 1) * 100:+.1f}%)"
        )
        print(f"    Flux:   {dmc['flux']:.6f} vs {sk['flux']:.6f}")
        print(f"    Non-manifold: {dmc['nm']} vs {sk['nm']}")


def sphere_compare(resolution=64):
    """Compare on analytic sphere (known area=4πr², volume=4πr³/3)."""
    import math

    r = 0.5
    true_area = 4 * math.pi * r**2
    true_vol = 4 / 3 * math.pi * r**3

    def sphere_sdf(points):
        return (torch.norm(points, dim=-1) - r).unsqueeze(0)

    print(f"\n{'=' * 60}")
    print(f"Sphere r={r} (analytical: area={true_area:.4f}, vol={true_vol:.4f})")
    print(f"Resolution: {resolution}")
    print(f"{'=' * 60}")

    for backend in ["skimage", "sparse-dmc"]:
        result = sdf_to_mesh(
            sphere_sdf,
            (-1, -1, -1),
            (1, 1, 1),
            resolution,
            mesher=backend,
            batch_size=1,
        )
        stats = analyze_mesh(backend, result.vertices[0], result.faces[0])
        print(
            f"    Area error:   {abs(stats['area'] - true_area) / true_area * 100:.2f}%"
        )
        print(
            f"    Volume error: {abs(stats['volume'] - true_vol) / true_vol * 100:.2f}%"
        )


if __name__ == "__main__":
    sphere_compare(resolution=64)
    compare_shape("examples/core/yaml/revolve_complex.yaml", resolution=128)
