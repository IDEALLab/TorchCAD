"""LLM-readable mesh summaries.

Produces a JSON-serializable dict of mesh statistics, topology checks, and
anomaly samples (thinnest triangles etc.) intended to be inspected by an LLM
agent during the YAML → mesh → critique → edit loop.
"""

from __future__ import annotations

from typing import Any

import torch
from torch import Tensor

from .moments import mesh_moments


def _round_floats(obj: Any, ndigits: int = 4) -> Any:
    """Recursively round floats in a nested dict/list to ``ndigits``.

    Ints, bools, strings, None, and tensors pass through unchanged. NaN/inf
    round to themselves.
    """
    if isinstance(obj, bool):
        return obj
    if isinstance(obj, float):
        return round(obj, ndigits)
    if isinstance(obj, dict):
        return {k: _round_floats(v, ndigits) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_round_floats(v, ndigits) for v in obj]
    return obj


def _percentile_stats(values: Tensor) -> dict[str, float]:
    """Compute min/max/mean/median/p5/p95 for a 1D tensor. Empty → all NaN."""
    if values.numel() == 0:
        return {k: float("nan") for k in ("min", "max", "mean", "median", "p5", "p95")}
    v = values.detach().to(torch.float64)
    return {
        "min": float(v.min()),
        "max": float(v.max()),
        "mean": float(v.mean()),
        "median": float(v.median()),
        "p5": float(torch.quantile(v, 0.05)),
        "p95": float(torch.quantile(v, 0.95)),
    }


def _edge_counts(faces: Tensor) -> tuple[int, int, int]:
    """Return (total_unique_edges, boundary_edges, non_manifold_edges)."""
    if faces.numel() == 0:
        return 0, 0, 0
    edges = torch.cat([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], dim=0)
    edges = torch.sort(edges, dim=1).values
    _, counts = torch.unique(edges, dim=0, return_counts=True)
    return (
        int(counts.numel()),
        int((counts == 1).sum()),
        int((counts > 2).sum()),
    )


def mesh_summary(
    vertices: Tensor,
    faces: Tensor,
    n_anomaly_samples: int = 10,
) -> dict[str, Any]:
    """Build an LLM-friendly summary of a triangle mesh.

    Args:
        vertices: [V, 3] float tensor of vertex positions.
        faces:    [F, 3] long tensor of triangle indices.
        n_anomaly_samples: Number of representative outlier elements to include.

    Returns:
        Plain-Python dict suitable for json.dumps. All floats are float, all
        ints are int, no tensors leak through. When the mesh is watertight
        AND consistently outward-wound (positive signed volume), two extra
        geometric (density=1) keys are included: ``centroid`` ([3] list) and
        ``inertia`` (3x3 nested list, about the centroid) via
        :func:`torchcad.measure.moments.mesh_moments`. Non-watertight meshes
        omit both keys -- the signed-tet decomposition degrades gracefully
        for an open mesh, but a moments value without a corresponding
        confidence caveat would be misleading in an LLM-facing summary. A
        watertight but INVERTED (inside-out / clockwise-wound) mesh also
        omits both (its signed ``centroid``/``inertia`` would be
        sign-corrupted even though ``volume`` -- abs()'d via the divergence
        theorem -- still looks like an ordinary positive number) and instead
        gets an ``orientation_warning`` key.
    """
    v = vertices.detach()
    f = faces.detach()

    n_faces = int(f.shape[0])
    n_vertices = int(v.shape[0])

    if n_faces == 0:
        return _round_floats(
            {
                "counts": {"vertices": n_vertices, "faces": 0, "edges": 0},
                "bbox": None,
                "volume": 0.0,
                "surface_area": 0.0,
                "topology": {
                    "boundary_edges": 0,
                    "non_manifold_edges": 0,
                    "watertight": False,
                },
                "geometry_stats": {},
                "anomalies": {"thinnest_faces": []},
            }
        )

    # Bounding box
    vmin = v.min(dim=0).values
    vmax = v.max(dim=0).values
    bbox = {
        "min": vmin.tolist(),
        "max": vmax.tolist(),
        "size": (vmax - vmin).tolist(),
    }

    # Per-face geometry: areas, normals, edge lengths
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    e01 = v1 - v0
    e12 = v2 - v1
    e20 = v0 - v2
    cross = torch.cross(e01, v2 - v0, dim=1)
    cross_norms = torch.sqrt((cross**2).sum(dim=1) + 1e-30)
    face_areas = cross_norms / 2.0
    face_normals = cross / cross_norms.unsqueeze(1).clamp_min(1e-30)
    edge_lens = torch.cat([e01.norm(dim=1), e12.norm(dim=1), e20.norm(dim=1)], dim=0)

    # Volume via divergence theorem
    signed_vol = (v0 * torch.cross(v1, v2, dim=1)).sum(dim=1) / 6.0
    raw_signed_volume = float(signed_vol.sum())
    volume = abs(raw_signed_volume)

    surface_area = float(face_areas.sum())

    # Edge topology
    n_edges, n_boundary, n_nonmanifold = _edge_counts(f)
    watertight = n_boundary == 0 and n_nonmanifold == 0

    # Anomaly samples — thinnest faces (smallest area)
    n_samples = min(n_anomaly_samples, n_faces)
    smallest = torch.topk(face_areas, n_samples, largest=False)
    thinnest = []
    for area_val, idx in zip(smallest.values.tolist(), smallest.indices.tolist()):
        thinnest.append(
            {
                "face_idx": int(idx),
                "area": float(area_val),
                "vertices": v[f[idx]].tolist(),
                "normal": face_normals[idx].tolist(),
            }
        )

    summary: dict[str, Any] = {
        "counts": {
            "vertices": n_vertices,
            "faces": n_faces,
            "edges": n_edges,
        },
        "bbox": bbox,
        "volume": volume,
        "surface_area": surface_area,
        "topology": {
            "boundary_edges": n_boundary,
            "non_manifold_edges": n_nonmanifold,
            "watertight": watertight,
        },
        "geometry_stats": {
            "face_area": _percentile_stats(face_areas),
            "edge_length": _percentile_stats(edge_lens),
        },
        "anomalies": {
            "thinnest_faces": thinnest,
        },
    }
    if watertight:
        if raw_signed_volume > 0:
            # Geometric (density=1) moments about the origin -> centroid +
            # inertia about the centroid, via the same signed-tet
            # decomposition mass properties uses. mesh_moments
            # auto-unsqueezes [V,3] -> [1,V,3].
            moments = mesh_moments(v, f)
            summary["centroid"] = moments.cg[0].tolist()
            summary["inertia"] = moments.inertia_cg[0].tolist()
        else:
            # Inverted (inside-out / clockwise-wound) mesh: `volume` above is
            # already abs()'d via the divergence theorem and looks like a
            # normal positive number, but centroid/inertia come from the
            # SIGNED signed-tet decomposition (mesh_moments) -- for a
            # reversed mesh that sign flip corrupts BOTH (cg happens to
            # cancel out, since M1 and V flip together, but the inertia
            # tensor comes back sign-flipped, i.e. negative-(semi)definite).
            # Reporting that alongside a plain positive `volume` would look
            # self-consistent but be silently wrong, so both keys are
            # omitted with an explicit note instead (see audit item 6).
            summary["orientation_warning"] = (
                "Mesh has inverted (inside-out / clockwise-wound) triangle "
                "orientation -- 'centroid'/'inertia' omitted (they would be "
                "sign-corrupted). 'volume' above is abs()'d and still "
                "correct in magnitude."
            )

    return _round_floats(summary)


def mesh_summary_multi(
    bodies: dict[str, tuple[Tensor, Tensor]],
    n_anomaly_samples: int = 10,
) -> dict[str, Any]:
    """Per-body summaries plus aggregate counts. Layout::

    {
      "bodies": {"<name>": {<single-body summary>}, ...},
      "aggregate": {"vertices": N, "faces": N, "volume": V, "surface_area": A}
    }
    """
    per_body = {
        name: mesh_summary(v, f, n_anomaly_samples=n_anomaly_samples)
        for name, (v, f) in bodies.items()
    }
    agg = _round_floats(
        {
            "vertices": sum(b["counts"]["vertices"] for b in per_body.values()),
            "faces": sum(b["counts"]["faces"] for b in per_body.values()),
            "volume": sum(b["volume"] for b in per_body.values()),
            "surface_area": sum(b["surface_area"] for b in per_body.values()),
        }
    )
    return {"bodies": per_body, "aggregate": agg}
