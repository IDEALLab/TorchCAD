"""Raw-moment mass properties (mass / CG / inertia) for surface meshes.

Moments are represented as raw, un-normalized integrals ``(V, M1, S)`` tagged
with a coordinate ``frame``, never as ``(mass, cg, inertia)`` directly. Raw
moments compose by plain addition (assembly = sum of parts) and transform
exactly under any affine map ``x' = A x + t`` — including non-uniform scale
(lofts) — via ``Moments.transform``. Mass, CG, and inertia-about-CG are
derived views computed at a single choke point (the ``Moments`` properties),
which is what keeps assemblies frame-consistent.

``Moments.transform`` has TWO measure semantics, selected by its
``conserve`` argument (default ``"volume"``): ``"volume"`` scales ``V``
(and hence ``M1``/``S``) by the affine's ``|det A|`` -- correct for
geometric/density-derived moments, where a non-uniform scale genuinely
grows or shrinks the part's volume (and thus its mass, once
density-scaled). ``"mass"`` instead CONSERVES ``V`` -- correct for a
``mass_properties:`` override, whose declared mass is a fixed physical
fact (a datasheet number) that must not change just because the part gets
scaled/posed; only its distribution (``S``) and position (``M1``/``cg``)
move through the affine. ``CADProgram.mass_properties()`` picks the mode
per part: density parts use the default ``"volume"`` mode, override parts
use ``"mass"``. See ``Moments.transform``'s docstring for the exact
formulas.

Backend-agnostic contract: ``mesh_moments`` computes raw moments from a
triangle surface mesh via signed-tet decomposition (each face pairs with the
origin as a virtual tetrahedron). A future ``sdf_moments`` (e.g. an octree
backend) can slot in beside it with no change to ``Moments`` or its API.

``MassOverride`` / ``override_to_moments`` / ``parse_mass_properties``
(Phase 2) handle the YAML ``mass_properties:`` per-shape override: a rigid
body's ``(mass, cg, inertia)`` declared directly instead of derived from
geometry x density. ``override_to_moments`` inverts the ``Moments.inertia_cg``
formula to recover raw moments ``(V, M1, S)`` from ``(m, cg, I_cg)``:

    V = m
    M1 = m * cg
    S_cg = (1/2) tr(I_cg) * 1 - I_cg   (inverse of I = tr(S_cg) 1 - S_cg)
    S = S_cg + m * cg * cg^T           (parallel-axis, cg -> origin)

If ``inertia`` is omitted, the override is a **point mass**: ``S = m * cg *
cg^T`` (``S_cg = 0``, i.e. ``inertia_cg`` comes back out as the zero tensor).

**Deferred CG resolution.** ``cg:`` may be omitted in the YAML, meaning "use
the shape's own geometric CG" -- but the geometric CG is only known once the
shape has been meshed, which happens at measurement time (Phase 3), not at
YAML parse time. So ``parse_mass_properties`` (the loader-facing entry point)
does NOT eagerly call ``override_to_moments``; it validates and tensorizes
into a ``MassOverride`` (``mass``, optional ``cg``, optional ``inertia``) and
leaves the final ``override_to_moments`` call to Phase 3, which substitutes
the geometric CG when ``cg`` is ``None``. This is a deliberate deviation from
the original plan text ("loader converts to a raw Moments at parse time") --
that text predates the cg-defaults-to-geometric decision.

**Frame of a `MassOverride`.** Values are declared in the shape's own local
frame (the same frame its geometry params are in), exactly like ``color:``
values are declared per-shape. Unlike ``color``, an override's numbers are
frame-*dependent* and must ride whatever transform stack (translate/rotate/
scale/mirror/...) sits between the declaring shape node and the frame the
aggregation needs (world, or an output body's frame) -- see
``torchcad.loader`` / ``CADProgram._build_single_shape`` for where overrides
are attached, and the module-level note there on why the composed affine is
NOT recoverable from the built SDF closures.

**Phase 3 (``MassDatum`` / ``mesh_moments_soup``).** Frame recovery rides the
existing ``Datum`` push-forward mechanism (``torchcad.datum``) that already
propagates ``Port`` frames through affine ops and merges/drops them through
CSG/2D->3D ops. ``MassDatum`` is a second ``Datum`` subclass: instead of an
origin+direction, it carries the accumulated affine ``(A, t)`` from the
DECLARING node's local frame to wherever it currently sits, recovered
EXACTLY by probing each op's ``point_map``/``vec_map`` closures (``t_op =
point_map(0)``, columns of ``A_op = vec_map(e_i)``) and composing
``A' = A_op @ A``, ``t' = A_op @ t + t_op``. Gradients flow through the
probes (pose params live inside the closures), so pose gradients on
``CADProgram.mass_properties()`` are exact with zero re-meshing.
``CADProgram._build_single_shape`` attaches one ``MassDatum`` (identity
affine) to every node that declares ``density``/``material``/
``mass_properties``, keyed ``f"{MASS_DATUM_PREFIX}{node_name}"``. Booleans
"merge" datum namespaces (no motion), so the SAME declaring node reached
through two branches produces two distinct ``MassDatum`` entries in the
output -- ``CADProgram.mass_properties()`` detects this (an "instanced
massive part") and raises. 2D->3D ops (loft/extrude/revolve/...) already
raise via ``ensure_no_datums`` the moment ANY datum (Port or MassDatum) hits
them -- a massive part that sits under one of these ops fails loudly at
build time, before ``mass_properties()`` ever runs.

``mesh_moments_soup`` is the assembly hot path: given several parts' meshes
concatenated into one vertex/face "soup" tagged with a per-face
``face_part_ids``, it computes ALL parts' raw moments in one fused per-face
pass + segment (``index_add``) reduction, instead of a Python loop calling
``mesh_moments`` once per part. ``CADProgram.mass_properties()`` uses it when
meshing >1 uncached part at ``batch_size == 1`` (the common assembly case);
larger program batch sizes fall back to the simpler ``mesh_moments_list``
Python loop (still correct, just not fused -- see its docstring).

See ``notes/mass_properties_plan.md`` for the full design and formulas.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor

from torchcad.datum import Datum


def _promote_dtype(*tensors: Tensor) -> torch.dtype:
    """Reduce several tensors' dtypes to one common dtype (``torch.promote_types``,
    pairwise-reduced) -- e.g. float32 + float64 -> float64. A float64 pose
    param anywhere in a composition upgrades the whole result instead of
    crashing on a dtype mismatch or silently truncating to float32.
    """
    dtype = tensors[0].dtype
    for tensor in tensors[1:]:
        dtype = torch.promote_types(dtype, tensor.dtype)
    return dtype


MASS_DATUM_PREFIX = "__mass__/"
"""Key prefix for a ``MassDatum`` entry in a Shape's ``datums`` dict.

Internal annotation, not a user-facing port -- callers that list/display a
shape's datums for humans (error messages, GUI) should filter keys with this
prefix. The full key is ``f"{MASS_DATUM_PREFIX}{declaring_node_name}"``.
"""


@dataclass
class Moments:
    """Raw (un-normalized) mass-distribution moments, batched over ``[B]``.

    fp32 conditioning: ``S`` is stored about a per-instance reference point
    ``ref`` (typically near the body's own centroid), NOT the coordinate
    origin — ``S = ∫ (x - ref)(x - ref)ᵀ dV``. A part far from the origin
    (e.g. translated to x=1e4) keeps small, well-conditioned second-moment
    values; only ``M1`` (linear in position, benign to compute about the
    origin) and the derived ``cg``/``inertia_cg`` views need to reach across
    that offset. ``ref`` is an internal bookkeeping detail — every public
    property (``cg``, ``inertia_cg``) and op (``transform``, ``__add__``,
    ``scaled``) already accounts for it; only code that reads ``.S`` directly
    needs to know it exists (and must use a common ``ref`` before comparing
    two ``Moments``' raw ``S`` — see ``_shift_ref``).

    Attributes:
        V: [B] zeroth moment (volume, or mass if pre-scaled by density).
        M1: [B, 3] first moment about the origin, ``∫ x dV``.
        S: [B, 3, 3] second moment ABOUT ``ref``, ``∫ (x-ref)(x-ref)ᵀ dV``
            (symmetric).
        ref: [B, 3] the reference point ``S`` is expressed about.
        frame: Free-form label identifying the coordinate frame these
            moments are expressed in (e.g. "local" for a part's own frame,
            "world" after posing). Used for sanity checks only — ``__add__``
            requires matching frames since summing moments expressed in
            different frames is meaningless.
    """

    V: Tensor
    M1: Tensor
    S: Tensor
    ref: Tensor
    frame: str = "local"

    def _shift_ref(self, new_ref: Tensor) -> Moments:
        """Re-express ``S`` about a different reference point (exact).

        Parallel-axis identity (derived from ``S = ∫(x-ref)(x-ref)ᵀdV`` by
        substituting ``x - ref = (x - old_ref) + (old_ref - new_ref)`` and
        expanding — see ``notes/mass_properties_plan.md`` Progress for the
        full derivation and its numerical verification against the raw
        origin-based formula)::

            d = ref - new_ref
            m = cg - ref
            S_new = S + V (d mᵀ + m dᵀ + d dᵀ)

        ``V``/``M1`` are unaffected — ``M1`` is always about the origin, and
        ``V`` doesn't depend on any reference point.

        Args:
            new_ref: [B, 3] the reference point to shift ``S`` to.

        Returns:
            A new ``Moments`` with ``ref=new_ref``.
        """
        d = self.ref - new_ref  # [B, 3]
        m = self.cg - self.ref  # [B, 3]
        dm = torch.einsum("bi,bj->bij", d, m)
        dd = torch.einsum("bi,bj->bij", d, d)
        S_new = self.S + self.V.view(-1, 1, 1) * (dm + dm.transpose(-1, -2) + dd)
        return Moments(V=self.V, M1=self.M1, S=S_new, ref=new_ref, frame=self.frame)

    def _to(self, dtype: torch.dtype) -> Moments:
        """Cast every tensor field to ``dtype`` (``frame`` passes through)."""
        if self.V.dtype == dtype:
            return self
        return Moments(
            V=self.V.to(dtype),
            M1=self.M1.to(dtype),
            S=self.S.to(dtype),
            ref=self.ref.to(dtype),
            frame=self.frame,
        )

    def __add__(self, other: Moments) -> Moments:
        if self.frame != other.frame:
            raise ValueError(
                f"Cannot add Moments with mismatched frames: "
                f"{self.frame!r} vs {other.frame!r}. Transform both into a "
                f"common frame first."
            )
        # A part reached via a float64 pose-param chain (see MassDatum.resolve)
        # and one that wasn't must not crash on dtype mismatch when summed
        # into an assembly total -- promote both to a common dtype first.
        dtype = _promote_dtype(self.V, self.S, other.V, other.S)
        self_p, other_p = self._to(dtype), other._to(dtype)

        total_V = self_p.V + other_p.V
        # Common reference point: the V-weighted mean of both operands' refs
        # (associative — combining N parts pairwise in any order converges
        # to the same global V-weighted mean, so assembly totals don't
        # depend on summation order). S is shifted to that common ref via
        # the exact parallel-axis identity (_shift_ref) before adding.
        ref_new = (
            self_p.V.unsqueeze(-1) * self_p.ref + other_p.V.unsqueeze(-1) * other_p.ref
        ) / total_V.unsqueeze(-1)
        a = self_p._shift_ref(ref_new)
        b = other_p._shift_ref(ref_new)
        return Moments(
            V=total_V,
            M1=self_p.M1 + other_p.M1,
            S=a.S + b.S,
            ref=ref_new,
            frame=self_p.frame,
        )

    def transform(
        self,
        A: Tensor,
        t: Tensor,
        frame: str | None = None,
        conserve: str = "volume",
    ) -> Moments:
        """Push raw moments forward through the affine map ``x' = A x + t``.

        Exact under any affine map, including non-uniform scale (loft-style
        transforms). ``ref`` co-transforms as an ordinary point, which makes
        ``S`` (about ``ref``) purely covariant — no translation terms. Two
        transform semantics are supported, selected by ``conserve``:

        ``conserve="volume"`` (the DEFAULT — geometric/density use). ``V`` is
        a volume-like measure (raw geometric volume, or volume already
        scaled by a constant density via :meth:`scaled`) that legitimately
        GROWS/SHRINKS with the affine's volume-scaling factor ``|det A|`` --
        e.g. a non-uniform ``scale`` on a density part must scale its volume
        (and hence its mass, since mass = density x volume)::

            V'   = |det A| V
            M1'  = |det A| (A M1 + t V)
            ref' = A ref + t
            S'   = |det A| A S Aᵀ

        ``conserve="mass"`` (datasheet/COTS overrides). ``V`` is a FIXED
        declared mass (from a ``mass_properties:`` override) that must be
        CONSERVED under any affine, including non-uniform scale -- scaling a
        motor's placement/enclosing geometry does not change how much the
        motor itself weighs. Only the mass *distribution* (``S``, the second
        moment, via the co-moved ``ref``) and position (``cg``, via ``M1``)
        move through the affine; ``V`` and the ``|det A|`` factor are
        dropped entirely::

            V'   = V
            M1'  = A M1 + t V
            ref' = A ref + t
            S'   = A S Aᵀ

        ``self``'s tensors and ``A``/``t`` are promoted to a common dtype
        first (``torch.promote_types``) -- a float64 pose parameter (e.g.
        from ``MassDatum.resolve()``) composed against fp32 mesh-derived
        moments upgrades the whole result instead of crashing or silently
        truncating.

        Args:
            A: [3, 3] or [B, 3, 3] linear part.
            t: [3] or [B, 3] translation.
            frame: New frame label for the result. Defaults to keeping the
                current frame (e.g. re-centering within "local").
            conserve: ``"volume"`` (default) or ``"mass"`` -- see above.

        Returns:
            Transformed ``Moments``, same batch size as ``self``.

        Raises:
            ValueError: If ``conserve`` is not ``"volume"`` or ``"mass"``.
        """
        if conserve not in ("volume", "mass"):
            raise ValueError(
                f"Moments.transform(): conserve must be 'volume' or 'mass', "
                f"got {conserve!r}."
            )

        batch_size = self.V.shape[0]
        A = A.unsqueeze(0) if A.dim() == 2 else A
        t = t.unsqueeze(0) if t.dim() == 1 else t
        A = A.expand(batch_size, 3, 3)
        t = t.expand(batch_size, 3)

        dtype = _promote_dtype(self.V, self.S, A, t)
        m = self._to(dtype)
        A = A.to(dtype)
        t = t.to(dtype)

        if conserve == "volume":
            det_abs = torch.linalg.det(A).abs()  # [B]
        else:
            det_abs = torch.ones(batch_size, device=A.device, dtype=dtype)
        AM1 = torch.einsum("bij,bj->bi", A, m.M1)  # [B, 3]
        ASAT = torch.einsum("bik,bkl,bjl->bij", A, m.S, A)  # [B, 3, 3]

        V_new = det_abs * m.V
        M1_new = det_abs.unsqueeze(-1) * (AM1 + t * m.V.unsqueeze(-1))
        ref_new = torch.einsum("bij,bj->bi", A, m.ref) + t
        S_new = det_abs.view(batch_size, 1, 1) * ASAT

        return Moments(
            V=V_new, M1=M1_new, S=S_new, ref=ref_new, frame=frame or self.frame
        )

    @property
    def volume(self) -> Tensor:
        """[B] the zeroth moment (volume, unless already density-scaled)."""
        return self.V

    @property
    def cg(self) -> Tensor:
        """[B, 3] center of gravity, ``M1 / V``."""
        return self.M1 / self.V.unsqueeze(-1)

    @property
    def inertia_cg(self) -> Tensor:
        """[B, 3, 3] inertia tensor about the center of gravity.

        ``m = cg - ref``; ``S_cg = S - V m mᵀ`` (parallel-axis shift from
        ``ref`` to the CG — a small vector when ``ref`` is already near the
        centroid, which is what keeps this well-conditioned in fp32), then
        ``I = tr(S_cg) 𝟙 - S_cg``.
        """
        m = self.cg - self.ref
        S_cg = self.S - self.V.view(-1, 1, 1) * torch.einsum("bi,bj->bij", m, m)
        trace = S_cg.diagonal(dim1=-2, dim2=-1).sum(dim=-1)  # [B]
        eye = torch.eye(3, device=self.S.device, dtype=self.S.dtype)
        return trace.view(-1, 1, 1) * eye - S_cg

    def scaled(self, density: Tensor | float) -> Moments:
        """Return density-weighted moments (volume moments -> mass moments).

        Args:
            density: Scalar or [B] density; broadcasts against ``V``.
        """
        density_t = torch.as_tensor(density, device=self.V.device, dtype=self.V.dtype)
        density_1 = density_t.reshape(-1, 1) if density_t.dim() > 0 else density_t
        density_2 = density_t.reshape(-1, 1, 1) if density_t.dim() > 0 else density_t
        return Moments(
            V=density_t * self.V,
            M1=density_1 * self.M1,
            S=density_2 * self.S,
            ref=self.ref,
            frame=self.frame,
        )


PointMapVecMapPair = tuple[Any, Any]


class MassDatum(Datum):
    """A ``Datum`` carrying the CHAIN of forward maps from a declaring
    node's local frame to wherever this copy currently sits in the shape
    graph -- NOT a composed ``(A, t)`` affine.

    Attached with an empty chain at the node that declares
    ``density``/``material``/``mass_properties`` (see
    ``CADProgram._build_single_shape``); pushed forward by every affine op
    exactly like a ``Port``, but instead of eagerly probing/composing an
    affine at build time (the original Phase 3 design), :meth:`push_forward`
    just appends ``(point_map, vec_map)`` to the chain -- cheap, no tensor
    work. The actual probe-and-compose happens fresh on every
    :meth:`resolve` call.

    Why lazy: eager composition at build time (cached inside
    ``CADProgram._build_shapes()``) meant (a) an in-place mutation of a pose
    param tensor after the shape was built moved the SDF (which re-evaluates
    the closures live) but NOT the cached mass affine -- silently
    inconsistent; (b) nonlinear ops (rotate) baked one particular forward
    pass's graph into ``A``/``t``, so a second ``.backward()`` through the
    same cached datum hit the "graph freed" autograd error; (c) the identity
    seed tensors were always fp32, so a float64 pose param crashed or
    silently downcast. Resolving fresh every call fixes all three: in-place
    mutations are picked up (the closures are re-evaluated), each call gets
    its own autograd graph, and dtype comes from whatever the closures
    actually return (see :meth:`resolve`).

    Attributes:
        name: The DECLARING node's own name (not the current node's -- this
            stays fixed as the datum rides through later ops, so
            ``CADProgram.mass_properties()`` can match a massive part to its
            datum regardless of how many hops/merges it passed through).
        chain: Ordered list of ``(point_map, vec_map)`` pairs, one per op
            between the declaring node and here (declaring-node-first).
    """

    solid_bound = True
    """Class-level marker checked generically (``getattr(datum,
    "solid_bound", False)``) by ops that change the SOLID without moving it
    (``shell``, ``inverse``) -- their ``DATUM_POLICY = "propagate"`` is
    correct for ``Port`` (a port's frame survives shelling) but wrong for
    mass metadata (the solid's mass distribution changes). A plain class
    attribute keeps ``torchcad.datum`` free of a ``torchcad.measure`` import
    (measure -> datum is the allowed direction, not the reverse) -- see
    ``torchcad.datum.reject_solid_bound_datums``.
    """

    def __init__(
        self, name: str, chain: list[PointMapVecMapPair] | None = None
    ) -> None:
        self.name = name
        self.chain: list[PointMapVecMapPair] = list(chain) if chain is not None else []

    def push_forward(self, point_map, vec_map) -> MassDatum:
        """Append this op's forward maps to the chain (cheap; no tensor work).

        Args:
            point_map: Maps a ``[B, 3]`` point to the parent frame.
            vec_map: Applies the op's linear part to a ``[B, 3]`` direction.

        Returns:
            A new ``MassDatum`` with the same ``name`` and the chain
            extended by one ``(point_map, vec_map)`` entry.
        """
        return MassDatum(self.name, self.chain + [(point_map, vec_map)])

    def resolve(
        self, batch_size: int, device: torch.device | str | None
    ) -> tuple[Tensor, Tensor]:
        """Probe and compose the whole chain FRESH: ``(A, t)`` from the
        declaring node's local frame to wherever this datum currently sits.

        Same probing math as the original eager design, just run at call
        time instead of build time: for each ``(point_map, vec_map)`` in the
        chain (declaring-node-first), ``t_op = point_map(0)`` and each
        column of ``A_op`` is ``vec_map(e_i)`` for the 3 standard basis
        vectors; composed left-to-right (``A' = A_op @ A``, ``t' = A_op @ t
        + t_op``), starting from the identity. Exact for any affine
        ``point_map``/``vec_map`` pair (translate/rotate/scale/mirror/...
        all qualify -- see each op's ``DATUM_POLICY = "propagate"``);
        autograd flows through the probes fresh every call, since pose
        parameters live inside the closures.

        Probes seed with default-dtype (float32) identity/zero tensors, then
        promote the running ``(A, t)`` to whatever dtype each op's closures
        actually return (``torch.promote_types``) -- a float64 pose param
        anywhere in the chain upgrades everything from that point on, so a
        chain with a float64 param never crashes on a dtype mismatch or
        silently truncates.

        Args:
            batch_size: Batch size for the identity seed and probe tensors.
            device: Device for the identity seed and probe tensors.

        Returns:
            ``(A, t)``: ``[B, 3, 3]`` linear part, ``[B, 3]`` translation.
        """
        A = torch.eye(3, device=device).unsqueeze(0).expand(batch_size, 3, 3).clone()
        t = torch.zeros(batch_size, 3, device=device)

        for point_map, vec_map in self.chain:
            zeros = torch.zeros(batch_size, 3, device=device, dtype=t.dtype)
            t_op = point_map(zeros)  # [B, 3]

            eye = torch.eye(3, device=device, dtype=t.dtype)
            basis = eye.unsqueeze(0).expand(batch_size, 3, 3)  # [B, 3, 3]
            # vec_map(e_i) is the i-th COLUMN of A_op (A_op @ e_i).
            columns = [vec_map(basis[:, :, i]) for i in range(3)]
            A_op = torch.stack(columns, dim=-1)  # [B, 3, 3]

            dtype = _promote_dtype(A, t, A_op, t_op)
            A, t, A_op, t_op = (
                A.to(dtype),
                t.to(dtype),
                A_op.to(dtype),
                t_op.to(dtype),
            )

            A = torch.einsum("bij,bjk->bik", A_op, A)
            t = torch.einsum("bij,bj->bi", A_op, t) + t_op

        return A, t

    def __repr__(self) -> str:
        return f"<MassDatum name={self.name!r} chain_len={len(self.chain)}>"


def mesh_moments(vertices: Tensor, faces: Tensor, frame: str = "local") -> Moments:
    """Compute raw moments of a closed triangle surface mesh via signed tets.

    Each face ``(a, b, c)`` pairs with the origin as a virtual signed
    tetrahedron (``det = a · (b × c)``); the signed contributions sum to the
    correct volume/moments for any watertight, consistently-oriented mesh,
    including non-convex shapes and cavities.

    fp32/MPS safety: vertices are recentered to the per-batch bbox center
    before accumulating (raw moments blow up in magnitude far from the
    origin). Unlike an earlier version, the shift is NOT undone afterward —
    the bbox center simply BECOMES the result's ``ref`` (see ``Moments``),
    so ``S`` stays well-conditioned. Only ``M1`` (benign, linear in
    position) is shifted back to be about the true origin, since the
    ``Moments`` invariant requires that.

    Args:
        vertices: [V, 3] or [B, V, 3] vertex positions.
        faces: [F, 3] long triangle indices, shared across the batch.
        frame: Frame label for the result.

    Returns:
        ``Moments`` with batch size ``B`` (1 if ``vertices`` was unbatched).
    """
    if vertices.dim() == 2:
        vertices = vertices.unsqueeze(0)  # [1, V, 3]

    center = (vertices.amin(dim=1) + vertices.amax(dim=1)) / 2  # [B, 3]
    v_centered = vertices - center.unsqueeze(1)

    a = v_centered[:, faces[:, 0], :]  # [B, F, 3]
    b = v_centered[:, faces[:, 1], :]  # [B, F, 3]
    c = v_centered[:, faces[:, 2], :]  # [B, F, 3]

    det = (a * torch.cross(b, c, dim=-1)).sum(dim=-1)  # [B, F], 6x signed tet volume

    V = det.sum(dim=-1) / 6.0  # [B]
    M1_centered = (det.unsqueeze(-1) * (a + b + c)).sum(dim=1) / 24.0  # [B, 3]
    M1 = M1_centered + center * V.unsqueeze(-1)  # shift back to the true origin

    # S_ij = Σ det (P + Q)_ij / 120, where P = aaᵀ+bbᵀ+ccᵀ and
    # Q = (a+b+c)(a+b+c)ᵀ. This is an algebraic identity for the target
    # formula S_ij = Σ det (a_i a_j + b_i b_j + c_i c_j + ½(cross terms))/60 —
    # Q - P expands to exactly the symmetric cross-term sum, so
    # P + ½(Q - P) = ½(P + Q). S stays expressed about `center` (== ref) —
    # not shifted back, that's the whole point.
    s = a + b + c  # [B, F, 3]
    P = (
        torch.einsum("bfi,bfj->bfij", a, a)
        + torch.einsum("bfi,bfj->bfij", b, b)
        + torch.einsum("bfi,bfj->bfij", c, c)
    )
    Q = torch.einsum("bfi,bfj->bfij", s, s)
    S = (det.unsqueeze(-1).unsqueeze(-1) * (P + Q)).sum(dim=1) / 120.0  # [B, 3, 3]

    return Moments(V=V, M1=M1, S=S, ref=center, frame=frame)


def mesh_moments_list(
    meshes: list[tuple[Tensor, Tensor]], frame: str = "local"
) -> Moments:
    """Batch of independent meshes with different topologies.

    Each element gets its own ``mesh_moments`` call (already fused); results
    are stacked along the batch dimension. Use this for e.g. per-batch-element
    meshes returned by ``sdf_to_mesh`` (``MeshResult.vertices``/``.faces``
    lists), where topology varies per batch element.

    Args:
        meshes: List of ``(vertices [V_i, 3], faces [F_i, 3])`` pairs.
        frame: Frame label for the result.

    Returns:
        ``Moments`` with batch size ``len(meshes)``.
    """
    parts = [mesh_moments(v, f, frame=frame) for v, f in meshes]
    return Moments(
        V=torch.cat([p.V for p in parts], dim=0),
        M1=torch.cat([p.M1 for p in parts], dim=0),
        S=torch.cat([p.S for p in parts], dim=0),
        ref=torch.cat([p.ref for p in parts], dim=0),
        frame=frame,
    )


def mesh_moments_soup(
    vertices: Tensor,
    faces: Tensor,
    face_part_ids: Tensor,
    num_parts: int,
    frame: str = "local",
) -> Moments:
    """Fused multi-part moments: one per-face pass + segment reduction.

    Assembly hot path for :meth:`CADProgram.mass_properties`: several parts'
    meshes are concatenated into one vertex/face "soup" (face indices already
    reindexed into the shared vertex array) and tagged per-face with which
    part they belong to. This computes ALL parts' raw moments in a single
    fused per-face pass (same formulas as :func:`mesh_moments`) followed by
    an ``index_add`` segment reduction over ``face_part_ids`` -- there is NO
    Python loop over parts in the reduction itself (only the caller's loop
    that built the soup by concatenating separately-meshed parts, which is
    unavoidable: each part has a distinct SDF, so meshing itself is not
    fused, only the moments computation is).

    fp32/MPS safety: :func:`mesh_moments` recenters each mesh to its own
    bbox center before accumulating. Here that becomes a per-SEGMENT
    recenter: each part's representative center is the mean of that part's
    face-corner vertices (a cheap proxy computed via the same ``index_add``
    machinery -- NOT the exact bbox min/max center, since that would need a
    separate per-vertex part assignment this function doesn't take. Exact
    centering isn't required for correctness, only for keeping raw-moment
    magnitudes small pre-accumulation, and a centroid is equally effective
    for that). Each face's center is gathered via ``part_center[face_part_ids]``,
    subtracted before the signed-tet pass; each part's ``part_center`` BECOMES
    its ``Moments.ref`` (not undone -- same convention as :func:`mesh_moments`,
    just per-part instead of per-mesh). Only ``M1`` is shifted back to be
    about the true origin.

    Args:
        vertices: ``[T, 3]`` vertex positions, concatenated across parts
            (unbatched -- one program-batch row; callers with
            ``batch_size > 1`` loop over batch rows, or fall back to
            :func:`mesh_moments_list`).
        faces: ``[F, 3]`` long triangle indices into ``vertices``, already
            offset so each part's faces point into its own slice of the
            concatenated vertex array.
        face_part_ids: ``[F]`` long tensor, ``0 <= face_part_ids < num_parts``,
            which part each face belongs to.
        num_parts: Number of distinct parts (the output batch size).
        frame: Frame label for the result (typically ``"local"`` -- each
            part's own local frame; the soup is built from LOCAL meshes, not
            world-posed ones, so the result composes with each part's own
            ``MassDatum`` affine exactly like a single-part
            :func:`mesh_moments` call would).

    Returns:
        ``Moments`` with batch size ``num_parts`` -- one row per part, in the
        order implied by ``face_part_ids`` (row ``i`` = part with id ``i``).
    """
    a = vertices[faces[:, 0]]  # [F, 3]
    b = vertices[faces[:, 1]]  # [F, 3]
    c = vertices[faces[:, 2]]  # [F, 3]

    corner_sum = a + b + c  # [F, 3]
    part_sum = torch.zeros(num_parts, 3, device=vertices.device, dtype=vertices.dtype)
    part_sum.index_add_(0, face_part_ids, corner_sum)
    part_face_count = torch.zeros(
        num_parts, device=vertices.device, dtype=vertices.dtype
    )
    part_face_count.index_add_(
        0, face_part_ids, torch.ones_like(face_part_ids, dtype=vertices.dtype)
    )
    part_center = part_sum / (3.0 * part_face_count.clamp_min(1.0)).unsqueeze(
        -1
    )  # [P, 3]

    center = part_center[face_part_ids]  # [F, 3], gather each face's part center
    a_c, b_c, c_c = a - center, b - center, c - center

    det = (a_c * torch.cross(b_c, c_c, dim=-1)).sum(dim=-1)  # [F], 6x signed tet volume

    s = a_c + b_c + c_c  # [F, 3]
    P = (
        torch.einsum("fi,fj->fij", a_c, a_c)
        + torch.einsum("fi,fj->fij", b_c, b_c)
        + torch.einsum("fi,fj->fij", c_c, c_c)
    )
    Q = torch.einsum("fi,fj->fij", s, s)

    V_seg = torch.zeros(num_parts, device=vertices.device, dtype=vertices.dtype)
    V_seg.index_add_(0, face_part_ids, det / 6.0)

    M1_seg_centered = torch.zeros(
        num_parts, 3, device=vertices.device, dtype=vertices.dtype
    )
    M1_seg_centered.index_add_(0, face_part_ids, det.unsqueeze(-1) * s / 24.0)
    M1_seg = M1_seg_centered + part_center * V_seg.unsqueeze(-1)

    S_seg = torch.zeros(num_parts, 3, 3, device=vertices.device, dtype=vertices.dtype)
    S_seg.index_add_(
        0, face_part_ids, det.unsqueeze(-1).unsqueeze(-1) * (P + Q) / 120.0
    )

    return Moments(V=V_seg, M1=M1_seg, S=S_seg, ref=part_center, frame=frame)


@dataclass
class MassOverride:
    """Parsed, tensorized ``mass_properties:`` override for one shape node.

    Produced by :func:`parse_mass_properties` at YAML-load time. Values are
    validated and normalized to batched tensors, but NOT yet converted to a
    :class:`Moments` -- when ``cg`` is ``None`` that conversion needs the
    shape's geometric CG, which is only known once the shape is meshed
    (Phase 3). See :func:`override_to_moments` for the final conversion step.

    Attributes:
        mass: ``[B]`` tensor, the rigid-body mass (kg), always > 0.
        cg: ``[B, 3]`` tensor or ``None``. ``None`` means "not specified --
            resolve from geometry at measurement time" (use the shape's
            geometric CG).
        inertia: ``[B, 3, 3]`` symmetric tensor (about ``cg``, or about the
            eventual geometric CG when ``cg`` is ``None``), or ``None``.
            ``None`` means point-mass semantics -- see
            :func:`override_to_moments`.
    """

    mass: Tensor
    cg: Tensor | None = None
    inertia: Tensor | None = None


def override_to_moments(
    mass: Tensor,
    cg: Tensor,
    inertia: Tensor | None = None,
    frame: str = "local",
) -> Moments:
    """Convert a rigid-body override ``(mass, cg, inertia)`` to raw ``Moments``.

    Inverts the ``Moments.inertia_cg`` derivation to recover raw moments from
    the parameters a datasheet or override normally states directly. The
    result's ``ref`` is set to ``cg`` itself, so ``S`` IS the about-CG value
    directly -- no parallel-axis shift needed (a bonus of the ``ref``-based
    representation: a COTS part placed far from the origin still gets a
    well-conditioned ``S``, right from construction):

        V = mass
        M1 = mass * cg                             (still about the origin)
        ref = cg
        S = (1/2) tr(inertia) * 1 - inertia         (inverse of
             inertia = tr(S) * 1 - S, S already about ref == cg)

    If ``inertia`` is ``None``, this is a **point mass**: ``S = 0`` (all mass
    concentrated exactly at ``ref``). The round-trip ``Moments(...).inertia_cg``
    on the result then comes back as the zero tensor, matching "no
    rotational inertia about its own cg" semantics for a point mass.

    Args:
        mass: ``[B]`` tensor, mass (must be > 0; not checked here -- see
            :func:`parse_mass_properties` for input validation).
        cg: ``[B, 3]`` tensor, center of gravity in the override's frame.
        inertia: Optional ``[B, 3, 3]`` symmetric inertia tensor about ``cg``.
            ``None`` selects point-mass semantics (see above).
        frame: Frame label for the resulting ``Moments``.

    Returns:
        ``Moments`` with ``V=mass``, ``M1=mass*cg``, and ``S`` as derived
        above, tagged with ``frame``.
    """
    batch_size = mass.shape[0]

    if inertia is None:
        S = torch.zeros(batch_size, 3, 3, device=mass.device, dtype=mass.dtype)
    else:
        trace = inertia.diagonal(dim1=-2, dim2=-1).sum(dim=-1)  # [B]
        eye = torch.eye(3, device=inertia.device, dtype=inertia.dtype)
        S = 0.5 * trace.view(batch_size, 1, 1) * eye - inertia

    M1 = mass.view(batch_size, 1) * cg
    return Moments(V=mass, M1=M1, S=S, ref=cg, frame=frame)


_MASS_PROPERTIES_KEYS = frozenset({"mass", "cg", "inertia"})


def parse_mass_properties(
    raw: Any,
    batch_size: int,
    device: torch.device | str | None = None,
) -> MassOverride:
    """Validate and tensorize a shape's ``mass_properties:`` YAML block.

    Args:
        raw: The raw value of a shape's ``mass_properties:`` key (expected to
            be a mapping with a required ``mass`` and optional ``cg`` /
            ``inertia``).
        batch_size: Batch size to broadcast scalar/vector YAML values to
            (matches ``CADProgram.batch_size`` -- overrides follow the same
            strict-batching convention as geometry params).
        device: Torch device for the resulting tensors.

    Returns:
        A validated, tensorized :class:`MassOverride`.

    Raises:
        TypeError: If ``raw`` is not a mapping, or if ``mass`` is present but
            not a number.
        ValueError: If ``raw`` has unknown keys, is missing ``mass``, if
            ``mass`` is not > 0, if ``cg`` is not a 3-element list, or if
            ``inertia`` is malformed (not a 3-vector or 3x3 list) or an
            asymmetric 3x3 matrix.
    """
    if not isinstance(raw, dict):
        raise TypeError(
            f"'mass_properties' must be a mapping with a required 'mass' key "
            f"(kg) and optional 'cg' ([x,y,z]) / 'inertia' (3-vector or 3x3 "
            f"list), got {type(raw).__name__}: {raw!r}."
        )

    unknown = set(raw.keys()) - _MASS_PROPERTIES_KEYS
    if unknown:
        raise ValueError(
            f"'mass_properties' has unknown key(s) {sorted(unknown)}. "
            f"Allowed keys: {sorted(_MASS_PROPERTIES_KEYS)}."
        )

    if "mass" not in raw:
        raise ValueError(
            "'mass_properties' missing required 'mass' key (kg). "
            "Example: mass_properties: {mass: 0.05}"
        )
    mass_val = raw["mass"]
    if isinstance(mass_val, bool) or not isinstance(mass_val, (int, float)):
        raise TypeError(
            f"'mass_properties.mass' must be a number (kg), got "
            f"{type(mass_val).__name__}: {mass_val!r}."
        )
    if mass_val <= 0:
        raise ValueError(f"'mass_properties.mass' must be > 0 (kg), got {mass_val}.")
    mass_t = torch.full((batch_size,), float(mass_val), device=device)

    cg_t = None
    cg_raw = raw.get("cg")
    if cg_raw is not None:
        if (
            not isinstance(cg_raw, list)
            or len(cg_raw) != 3
            or not all(
                isinstance(v, (int, float)) and not isinstance(v, bool) for v in cg_raw
            )
        ):
            raise ValueError(
                f"'mass_properties.cg' must be a 3-element [x, y, z] list of "
                f"numbers, got {cg_raw!r}."
            )
        cg_single = torch.tensor([[float(v) for v in cg_raw]], device=device)
        cg_t = cg_single.expand(batch_size, 3).clone()

    inertia_t = None
    inertia_raw = raw.get("inertia")
    if inertia_raw is not None:
        inertia_t = _parse_inertia_block(inertia_raw, batch_size, device)

    return MassOverride(mass=mass_t, cg=cg_t, inertia=inertia_t)


def _parse_inertia_block(
    raw: Any, batch_size: int, device: torch.device | str | None
) -> Tensor:
    """Parse ``mass_properties.inertia`` (3-vector diagonal or 3x3 list).

    Args:
        raw: Either a 3-element list ``[Ixx, Iyy, Izz]`` (diagonal) or a
            nested 3x3 list (must be symmetric).
        batch_size: Batch size to broadcast to.
        device: Torch device for the resulting tensor.

    Returns:
        ``[B, 3, 3]`` symmetric inertia tensor.

    Raises:
        ValueError: If ``raw`` is not a 3-vector or 3x3 list, if a 3x3
            matrix is not symmetric, if any value is non-finite, if the
            matrix is not positive-semidefinite (an inertia tensor's
            eigenvalues -- the principal moments of inertia -- must be
            >= 0), or if the principal moments violate the triangle
            inequality (``I1 + I2 >= I3`` for any physically realizable
            rigid body).
    """
    if not isinstance(raw, list) or len(raw) != 3:
        raise ValueError(
            f"'mass_properties.inertia' must be a 3-element diagonal list "
            f"[Ixx, Iyy, Izz] or a 3x3 nested list, got {raw!r}."
        )

    is_diag = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in raw)
    is_matrix = all(
        isinstance(row, list)
        and len(row) == 3
        and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in row)
        for row in raw
    )

    if is_diag:
        diag = [float(v) for v in raw]
        mat = [
            [diag[0], 0.0, 0.0],
            [0.0, diag[1], 0.0],
            [0.0, 0.0, diag[2]],
        ]
    elif is_matrix:
        mat = [[float(v) for v in row] for row in raw]
        for i in range(3):
            for j in range(i + 1, 3):
                if abs(mat[i][j] - mat[j][i]) > 1e-9:
                    raise ValueError(
                        f"'mass_properties.inertia' 3x3 matrix must be "
                        f"symmetric; got [{i}][{j}]={mat[i][j]} != "
                        f"[{j}][{i}]={mat[j][i]}."
                    )
    else:
        raise ValueError(
            f"'mass_properties.inertia' must be a 3-element diagonal list "
            f"[Ixx, Iyy, Izz] or a 3x3 nested symmetric list, got malformed "
            f"value: {raw!r}."
        )

    flat = [v for row in mat for v in row]
    if not all(math.isfinite(v) for v in flat):
        raise ValueError(
            f"'mass_properties.inertia' must be finite (no NaN/Inf), got {mat}."
        )

    mat_tensor = torch.tensor(mat, dtype=torch.float64, device="cpu")  # host-side check
    eigenvalues = torch.linalg.eigvalsh(mat_tensor)  # ascending: lam1 <= lam2 <= lam3
    lam1, lam2, lam3 = eigenvalues.tolist()
    # A GENUINELY relative tolerance, scaled by the matrix's own largest
    # eigenvalue magnitude -- no absolute floor. An earlier version used
    # `1e-6 * max(abs(v) for v in flat + [1.0])`, whose `1.0` floor let
    # small-magnitude invalid tensors slip through (e.g. a realistic
    # kg*m^2 diagonal for a small RC part like [1e-8, 1e-8, -1e-8] has
    # tol=1e-6, well above |−1e-8|, so the negative principal moment passed
    # unrejected). The all-zero tensor (point mass, physically valid -- zero
    # inertia) is allowed explicitly since it has no nonzero scale to be
    # relative to.
    max_abs_eigenvalue = max(abs(lam1), abs(lam2), abs(lam3))
    if max_abs_eigenvalue == 0.0:
        zero = torch.tensor([mat], device=device)  # [1, 3, 3], all zeros
        return zero.expand(batch_size, 3, 3).clone()
    tol = 1e-6 * max_abs_eigenvalue

    if lam1 < -tol:
        raise ValueError(
            f"'mass_properties.inertia' must be positive-semidefinite (a "
            "physical inertia tensor's eigenvalues -- the principal moments "
            f"of inertia -- must be >= 0); got eigenvalues {eigenvalues.tolist()} "
            f"for {mat}."
        )
    if lam1 + lam2 < lam3 - tol:
        raise ValueError(
            "'mass_properties.inertia' violates the principal triangle "
            "inequality (I1 + I2 >= I3 must hold for any physically "
            f"realizable rigid body); got principal moments "
            f"{eigenvalues.tolist()} for {mat}."
        )

    single = torch.tensor([mat], device=device)  # [1, 3, 3]
    return single.expand(batch_size, 3, 3).clone()
