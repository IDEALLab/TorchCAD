"""Bake an imported mesh / B-rep into a sparse-brick SDF asset.

This is the heavy half of ``torchcad.io`` — it needs the ``[import]`` extra
(gmsh for B-rep tessellation, point-cloud-utils for fast-winding-number signed
distance, trimesh for mesh I/O and watertight checks). All such imports are
lazy so merely importing this module (or ``torchcad.io``) stays cheap and never
fails when the extra is absent; the error only fires when you actually bake.

Pipeline:
    source --(extension)--> (gmsh tessellate | trimesh read) --> (V, F) soup
        --> clean + watertight/volume guard
        --> pcu signed distance, sampled on a coarse grid + surface-only bricks
        --> write_asset(.safetensors)

Presets ``normal`` / ``fine`` expand to grid params; explicit kwargs override.
"""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from .asset import AssetHeader, MeshImportError, write_asset

# B-rep formats: tessellated by OCCT through gmsh.
_BREP_EXT = {".stp", ".step", ".igs", ".iges", ".brep"}
# Mesh formats: read directly by trimesh (gmsh can't read OBJ/GLTF/...).
_MESH_EXT = {".stl", ".obj", ".ply", ".off", ".glb", ".gltf", ".3mf", ".dae"}
# Explicitly unsupported, with a redirect.
_UNSUPPORTED = {
    ".sldprt": "SolidWorks",
    ".catpart": "CATIA",
    ".prt": "NX/Creo",
    ".ipt": "Inventor",
    ".dxf": "2D DXF",
    ".dwg": "2D DWG",
    ".xyz": "point cloud",
    ".pcd": "point cloud",
}

# quality preset -> bake params. Validated on the ventilator torture test.
# ``curvature`` drives gmsh's curvature-adaptive tessellation (elements per 2pi
# radians) for B-rep inputs: it refines facets on round faces while leaving flats
# coarse, so circles/fillets don't become polygons before pcu ever runs. Ignored
# for mesh inputs (STL/OBJ/...) whose faceting is already fixed by the source file.
#
# Both presets use curvature=20 — empirically enough to defeat faceting (io1
# reaches ~0.3 of the near-surface voxel at *both* presets), and resolution past
# that comes from the grid (G), not from refining the mesh finer than the voxel
# that samples it. Cranking curvature only bloats the mesh and, on thin-bladed
# parts (the ventilator), explodes the element count: fine's msf=0.3 already
# compounds to ~2.4M faces at curvature=20, and curvature>=50 runs gmsh away
# entirely. So the lever is held at 20 and quality is bought with G, not curvature.
PRESETS: dict[str, dict[str, Any]] = {
    "normal": {"G": 48, "B": 8, "band": 1.0, "pad": 1.1, "msf": 0.6, "curvature": 20},
    "fine": {"G": 128, "B": 8, "band": 1.5, "pad": 1.1, "msf": 0.3, "curvature": 20},
}

_VOLUME_EPS = 1e-9  # relative-to-bbox volume below which a body has no interior


# ======================================================================
# Geometry loading (two doors)
# ======================================================================


def _load_brep(
    path: Path, msf: float, curvature: float
) -> tuple[np.ndarray, np.ndarray]:
    """Tessellate a B-rep (STEP/IGES/BREP) into (V, F) via gmsh/OCCT.

    ``curvature`` is gmsh's ``Mesh.MeshSizeFromCurvature`` (target elements per
    2pi radians): >0 refines facets on curved faces so round geometry isn't
    polygonized before pcu runs; 0 disables curvature adaptation (uniform sizing).
    """
    import gmsh

    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        try:
            gmsh.open(str(path))
            node_tags, coords, _ = gmsh.model.mesh.getNodes()
            if node_tags.size == 0:
                gmsh.option.setNumber("Mesh.MeshSizeFactor", msf)
                if curvature and curvature > 0:
                    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", curvature)
                    # Bound curvature refinement to a fraction of the part's
                    # bounding-box diagonal. Thin/sharp edges have near-zero
                    # radius, so MeshSizeFromCurvature alone asks for vanishingly
                    # small elements and the count explodes (effectively hangs on
                    # e.g. a thin-bladed impeller). The floor caps that; the
                    # ceiling keeps flat faces from collapsing to one giant facet.
                    bb = gmsh.model.getBoundingBox(-1, -1)
                    diag = float(
                        np.linalg.norm([bb[3] - bb[0], bb[4] - bb[1], bb[5] - bb[2]])
                    )
                    if diag > 0:
                        gmsh.option.setNumber("Mesh.MeshSizeMin", diag * 1e-3)
                        gmsh.option.setNumber("Mesh.MeshSizeMax", diag * 0.1)
                gmsh.option.setNumber("Mesh.Algorithm", 6)  # Frontal-Delaunay
                gmsh.model.mesh.generate(2)
                node_tags, coords, _ = gmsh.model.mesh.getNodes()
        except Exception as exc:  # gmsh tessellation can fail (R16)
            raise MeshImportError(
                f"Could not tessellate '{path.name}': {exc}. The B-rep may have "
                f"invalid topology. Try repairing it in CAD, or export to STL."
            ) from exc

        if node_tags.size == 0:
            raise MeshImportError(
                f"'{path.name}' produced no mesh nodes — it may be empty or contain "
                f"only curves/points (no surfaces or solids)."
            )

        coords = np.asarray(coords, dtype=np.float64).reshape(-1, 3)
        node_tags = np.asarray(node_tags, dtype=np.int64)
        _, tri_nodes = gmsh.model.mesh.getElementsByType(2)  # type 2 == triangle
        tri_nodes = np.asarray(tri_nodes, dtype=np.int64).reshape(-1, 3)
        if tri_nodes.size == 0:
            raise MeshImportError(
                f"'{path.name}' tessellated to zero triangles — no surface geometry."
            )

        tag2row = np.zeros(node_tags.max() + 1, dtype=np.int64)
        tag2row[node_tags] = np.arange(node_tags.size)
        return coords, tag2row[tri_nodes].astype(np.int64)
    finally:
        gmsh.finalize()


def _load_mesh_file(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a mesh file (STL/OBJ/...) into a single (V, F) soup via trimesh."""
    import trimesh

    obj = trimesh.load(str(path), force="mesh", process=False)
    if not isinstance(obj, trimesh.Trimesh) or obj.faces.size == 0:
        raise MeshImportError(
            f"'{path.name}' did not load as a triangle mesh. It may be a point "
            f"cloud, a curve, or an empty scene."
        )
    return np.asarray(obj.vertices, np.float64), np.asarray(obj.faces, np.int64)


def load_geometry(
    source: str | Path, msf: float, curvature: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    """Load any supported source into a triangle (V, F) soup.

    Routes by file extension: B-rep through gmsh, mesh formats through trimesh.
    ``curvature`` only affects B-rep tessellation (see ``_load_brep``); mesh
    formats carry their faceting in the file and ignore it.

    Raises:
        MeshImportError: unsupported / unreadable format.
    """
    path = Path(source)
    if not path.exists():
        raise MeshImportError(f"Source file not found: {path}")
    ext = path.suffix.lower()
    if ext in _BREP_EXT:
        return _load_brep(path, msf, curvature)
    if ext in _MESH_EXT:
        return _load_mesh_file(path)
    if ext in _UNSUPPORTED:
        raise MeshImportError(
            f"'{ext}' ({_UNSUPPORTED[ext]}) is not supported. Export the part to "
            f"STEP (.stp) or STL (.stl) and import that instead."
        )
    raise MeshImportError(
        f"Unrecognized extension '{ext}'. Supported: {sorted(_BREP_EXT | _MESH_EXT)}."
    )


# ======================================================================
# Cleanup + guard
# ======================================================================


def _clean_and_guard(
    V: np.ndarray, F: np.ndarray, source_name: str
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Merge/strip degenerate faces, then enforce the single-solid guard.

    Returns (V, F, volume, sign) where ``sign`` is +1 if pcu's signed distance
    already matches TorchCAD's negative-inside convention, else -1 (robustly
    determined against trimesh's watertight inside/outside test).

    Raises:
        MeshImportError: open/sheet body, no enclosed volume (R5/R6 gate).
    """
    import point_cloud_utils as pcu
    import trimesh

    mesh = trimesh.Trimesh(V, F, process=True)  # merges verts, drops degenerate
    mesh.remove_unreferenced_vertices()
    V2 = np.asarray(mesh.vertices, np.float64)
    F2 = np.asarray(mesh.faces, np.int64)

    if F2.size == 0:
        raise MeshImportError(
            f"'{source_name}' has no triangles after cleanup — nothing to bake."
        )

    bbox = mesh.bounds[1] - mesh.bounds[0]
    bbox_vol = float(np.prod(bbox))
    volume = float(abs(mesh.volume))

    if not mesh.is_watertight or bbox_vol <= 0 or volume / bbox_vol < _VOLUME_EPS:
        raise MeshImportError(
            f"'{source_name}' is not a single closed solid (watertight="
            f"{mesh.is_watertight}, volume={volume:.3g}). Signed distance is only "
            f"defined for a solid with an interior. Split assemblies into single "
            f"solids, cap open/sheet bodies, or export one watertight part."
        )

    # Robust sign check: trimesh.contains is ground truth for inside/outside on a
    # watertight mesh. pcu returns negative inside (verified), so sign should be
    # +1; we still measure it so a quirk never silently inverts the field.
    rng = np.random.default_rng(0)
    probe = mesh.bounds[0] + rng.random((256, 3)) * bbox
    inside = mesh.contains(probe)
    pcu_d = pcu.signed_distance_to_mesh(probe.astype(np.float64), V2, F2)[0]
    pcu_neg_inside = np.asarray(pcu_d)[inside] < 0
    agree = float(np.mean(pcu_neg_inside)) if inside.any() else 1.0
    sign = 1.0 if agree >= 0.5 else -1.0

    return V2, F2, volume, sign


# ======================================================================
# Sparse bake (ported from the prototype, sign-corrected)
# ======================================================================


def _cube_bounds(V: np.ndarray, pad: float) -> tuple[np.ndarray, np.ndarray]:
    """Isotropic (cube) bounds so distances stay comparable across axes."""
    center = 0.5 * (V.min(0) + V.max(0))
    half = 0.5 * (V.max(0) - V.min(0)).max() * pad
    return (center - half).astype(np.float64), (center + half).astype(np.float64)


def _axis_corners(lo, hi, n):
    return [np.linspace(lo[a], hi[a], n, dtype=np.float64) for a in range(3)]


def _bake_sparse(
    V: np.ndarray,
    F: np.ndarray,
    sign: float,
    G: int,
    B: int,
    band: float,
    pad: float,
    progress: Callable[[float, str], None] | None = None,
) -> dict[str, Any]:
    """Sample a two-level sparse SDF: coarse (G+1)^3 grid + surface-only bricks.

    ``sign`` (+1/-1) is folded into every sampled value so the stored field is
    always negative-inside (TorchCAD convention).

    ``progress`` (if given) is called as ``progress(frac, label)`` with ``frac``
    in ``[0, 1]`` of this routine's own work, so a caller can drive a bar. The
    surface-brick loop dominates wall time, so it owns the bulk of the range.
    """
    import point_cloud_utils as pcu

    def _emit(frac: float, label: str) -> None:
        if progress is not None:
            progress(frac, label)

    def sd(points: np.ndarray) -> np.ndarray:
        d = pcu.signed_distance_to_mesh(points.astype(np.float64), V, F)[0]
        return sign * np.asarray(d, dtype=np.float32)

    lo, hi = _cube_bounds(V, pad)
    cell = (hi - lo) / G
    brick_diag = float(np.linalg.norm(cell))

    # Coarse background grid, stored [z, y, x] for grid_sample.
    _emit(0.0, "sampling coarse grid")
    cxs, cys, czs = _axis_corners(lo, hi, G + 1)
    CZ, CY, CX = np.meshgrid(czs, cys, cxs, indexing="ij")
    cpts = np.stack([CX.ravel(), CY.ravel(), CZ.ravel()], -1)
    coarse = sd(cpts).reshape(G + 1, G + 1, G + 1)

    # Occupancy: which bricks does the surface pass through?
    _emit(0.10, "finding surface bricks")
    gi = np.arange(G) + 0.5
    BZ, BY, BX = np.meshgrid(gi, gi, gi, indexing="ij")
    centers = np.stack([BX.ravel(), BY.ravel(), BZ.ravel()], -1) * cell + lo
    dc = np.abs(sd(centers)).reshape(G, G, G)
    occ = dc < (band * brick_diag)

    # 1-brick dilation so trilinear neighbours of surface bricks always exist.
    dil = occ.copy()
    for ax in range(3):
        dil |= np.roll(occ, 1, ax) | np.roll(occ, -1, ax)
    occ = dil

    occ_idx = np.argwhere(occ)  # [M, 3] (iz, iy, ix)
    M = len(occ_idx)

    S = B + 1
    loc = np.arange(S, dtype=np.float64)
    LZ, LY, LX = np.meshgrid(loc, loc, loc, indexing="ij")
    local = np.stack([LX.ravel(), LY.ravel(), LZ.ravel()], -1)  # [S^3, 3] (x,y,z)

    brick_data = np.zeros((M, S, S, S), dtype=np.float32)
    if M:
        base = occ_idx[:, ::-1].astype(np.float64)  # (ix, iy, iz) per brick
        vox = cell / B
        # Fine sample count grows ~B^3; chunk bricks to bound peak memory.
        chunk = max(1, 4_000_000 // (S**3))
        for s in range(0, M, chunk):
            bb = base[s : s + chunk]
            pts = (bb[:, None, :] * B + local[None, :, :]) * vox + lo
            d = sd(pts.reshape(-1, 3)).reshape(len(bb), S, S, S)
            brick_data[s : s + len(bb)] = d
            # Brick sampling dominates wall time: own 0.20 -> 1.0 of the bar.
            _emit(0.20 + 0.80 * min(1.0, (s + len(bb)) / M), "sampling bricks")
    _emit(1.0, "finalizing")

    page = -np.ones((G, G, G), dtype=np.int64)
    if M:
        page[occ_idx[:, 0], occ_idx[:, 1], occ_idx[:, 2]] = np.arange(M)

    return {
        "coarse": coarse,
        "brick_data": brick_data,
        "page": page,
        "lo": lo,
        "hi": hi,
        "G": G,
        "B": B,
        "S": S,
        "M": M,
        "eff_res": G * B,
    }


# ======================================================================
# Public entry point
# ======================================================================


def _resolve_params(quality: str, overrides: dict[str, Any]) -> dict[str, Any]:
    if quality not in PRESETS:
        raise ValueError(
            f"unknown quality '{quality}'; choose 'normal' or 'fine' "
            f"(or pass explicit G/B/band/pad/msf overrides)."
        )
    params = dict(PRESETS[quality])
    unknown = set(overrides) - set(params)
    if unknown:
        raise ValueError(
            f"unknown bake override(s) {sorted(unknown)}; valid keys: {sorted(params)}."
        )
    params.update({k: v for k, v in overrides.items() if v is not None})
    return params


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bake_sdf_asset(
    source: str | Path,
    out: str | Path | None = None,
    *,
    quality: str = "normal",
    G: int | None = None,
    B: int | None = None,
    band: float | None = None,
    pad: float | None = None,
    msf: float | None = None,
    curvature: float | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> tuple[Path, AssetHeader, dict[str, Any]]:
    """Bake a mesh / B-rep file into a sparse-brick SDF ``.safetensors`` asset.

    Args:
        source: Path to a B-rep (.stp/.step/.igs/.iges/.brep) or mesh
            (.stl/.obj/.ply/.off/.glb/.gltf/.3mf/.dae) file.
        out: Output ``.safetensors`` path. Defaults to ``<source>.safetensors``.
        quality: ``"normal"`` (~90% of parts) or ``"fine"`` (~99.8%).
        G, B, band, pad, msf, curvature: Optional overrides of the preset's
            params. ``curvature`` is gmsh elements-per-2pi for B-rep curvature
            refinement (B-rep only; ignored for mesh inputs).
        progress: Optional ``progress(frac, label)`` callback, ``frac`` in
            ``[0, 1]`` over the whole bake (load + sample + write), for a UI bar.

    Returns:
        ``(out_path, header, stats)``. ``stats`` carries eff_res, occupancy,
        memory and timing for display.

    Raises:
        MeshImportError: unsupported/unreadable source, or geometry that has no
            enclosed volume (open/sheet body, multi-body soup).
    """
    source = Path(source)
    out = (
        Path(out)
        if out is not None
        else source.with_suffix(source.suffix + ".safetensors")
    )
    params = _resolve_params(
        quality,
        {"G": G, "B": B, "band": band, "pad": pad, "msf": msf, "curvature": curvature},
    )

    # Load (gmsh/trimesh tessellation + solid guard) owns the first 0.15 of the
    # bar; sampling owns the rest. Load duration is unknowable up front, so the
    # caller's bar shows it as the "preparing" lead-in and only firms up an ETA
    # once sampling fractions start flowing.
    if progress is not None:
        progress(0.0, "loading geometry")
    t0 = time.perf_counter()
    V, F = load_geometry(source, msf=params["msf"], curvature=params["curvature"])
    if progress is not None:
        progress(0.10, "checking solid")
    V, F, volume, sign = _clean_and_guard(V, F, source.name)
    t_load = time.perf_counter() - t0

    def _bake_progress(frac: float, label: str) -> None:
        if progress is not None:
            progress(0.15 + 0.83 * frac, label)

    t1 = time.perf_counter()
    bake = _bake_sparse(
        V,
        F,
        sign,
        params["G"],
        params["B"],
        params["band"],
        params["pad"],
        progress=_bake_progress,
    )
    t_bake = time.perf_counter() - t1

    import torch

    header = AssetHeader(
        G=bake["G"],
        B=bake["B"],
        S=bake["S"],
        M=bake["M"],
        eff_res=bake["eff_res"],
        sign_convention="negative_inside",
        units=None,  # cube-normalized; STEP unit extraction deferred
        source_sha256=_sha256(source),
        source_name=source.name,
        quality=quality
        if not any(v is not None for v in (G, B, band, pad, msf, curvature))
        else "custom",
        bake_params={**params, "sign_flip": sign < 0, "mesh_volume": volume},
        torchcad_version=_torchcad_version(),
    )

    out_path = write_asset(
        out,
        coarse=torch.from_numpy(bake["coarse"]),
        brick_data=torch.from_numpy(bake["brick_data"]),
        page=torch.from_numpy(bake["page"]),
        lo=torch.from_numpy(bake["lo"]),
        hi=torch.from_numpy(bake["hi"]),
        header=header,
    )

    mem_fp16 = (bake["coarse"].size + bake["brick_data"].size) * 2 + bake[
        "page"
    ].size * 4
    occ = 100.0 * bake["M"] / max(bake["G"] ** 3, 1)
    stats = {
        "eff_res": bake["eff_res"],
        "bricks": bake["M"],
        "occupancy_pct": occ,
        "mem_bytes": int(mem_fp16),
        "load_s": t_load,
        "bake_s": t_bake,
        "verts": len(V),
        "faces": len(F),
        "sign_flip": sign < 0,
        "out": str(out_path),
    }
    if progress is not None:
        progress(1.0, "done")
    return out_path, header, stats


def _torchcad_version() -> str | None:
    import importlib.metadata as md

    try:
        return md.version("torchcad")
    except Exception:
        return None
