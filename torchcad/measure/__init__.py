"""Measurement utilities: metrics, overlap volume, quadtree, structural properties, isocontour, mass properties."""

from .clearance import min_clearance
from .curvature import (
    hermite_curvature,
    min_bend_radius,
)
from .intersection import (
    ContainmentResult,
    IntersectionPathResult,
    IntersectionResult,
    SequenceIntersectionResult,
    sdf_containment,
    sdf_intersection_min,
    sdf_intersection_min_along_path,
    sdf_intersection_min_along_sequence,
)
from .isocontour import IsocontourResult, isocontour_extract
from .mass_report import MassReport
from .materials import MATERIALS, density_for, resolve_shape_density
from .metrics import (
    _compute_surface_area_and_flux_from_mesh,
    _compute_surface_area_from_mesh,
    _compute_volume_from_mesh,
    _is_watertight,
)
from .moments import (
    MASS_DATUM_PREFIX,
    MassDatum,
    MassOverride,
    Moments,
    mesh_moments,
    mesh_moments_list,
    mesh_moments_soup,
    override_to_moments,
    parse_mass_properties,
)
from .overlap import (
    OverlapIntegralResult,
    sdf_overlap_integral,
    sdf_overlap_volume,
)
from .quadtree import QuadtreeResult, quadtree_sdf_eval
from .rasterize import RasterResult, rasterize_2d
from .raycast import RayHit
from .structural import SectionProperties, structural_properties
from .summary import mesh_summary, mesh_summary_multi

__all__ = [
    "ContainmentResult",
    "IntersectionPathResult",
    "IntersectionResult",
    "IsocontourResult",
    "MASS_DATUM_PREFIX",
    "MassDatum",
    "MassOverride",
    "MassReport",
    "MATERIALS",
    "Moments",
    "OverlapIntegralResult",
    "QuadtreeResult",
    "SectionProperties",
    "_compute_surface_area_and_flux_from_mesh",
    "_compute_surface_area_from_mesh",
    "_compute_volume_from_mesh",
    "_is_watertight",
    "density_for",
    "hermite_curvature",
    "isocontour_extract",
    "mesh_moments",
    "mesh_moments_list",
    "mesh_moments_soup",
    "min_bend_radius",
    "min_clearance",
    "mesh_summary",
    "mesh_summary_multi",
    "override_to_moments",
    "parse_mass_properties",
    "RasterResult",
    "RayHit",
    "resolve_shape_density",
    "SequenceIntersectionResult",
    "quadtree_sdf_eval",
    "rasterize_2d",
    "sdf_containment",
    "sdf_intersection_min",
    "sdf_intersection_min_along_path",
    "sdf_intersection_min_along_sequence",
    "sdf_overlap_integral",
    "sdf_overlap_volume",
    "structural_properties",
]
