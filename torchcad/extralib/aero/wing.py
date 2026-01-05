"""Trapezoidal CST wing 3D SDF primitive.

trapezoidal_cst_wing: a straight-tapered wing lofted between a root and a tip
:func:`cst_airfoil_2d`. The wing morphs from the root airfoil to the tip airfoil
by linearly blending their 18 CST parameters along the span (the CST family
gives a free point correspondence, which an SDF alone cannot), and places each
station via the quarter-chord reference line.

Axes (matching the VLM/AeroSandbox geometry convention):

    x = chord (flight direction is +x; LE forward, TE aft)
    y = span  (root at y=0, tip at y=span)
    z = thickness / dihedral height

Construction. Each spanwise station eta in [0, 1] (eta = y / span) carries an
affine placement of the unit-chord airfoil into the (x, z) plane:

    A_e = R(twist_e) @ (chord_e * diag(-1, 1))      # scale + twist about c/4
    b_e = P_c4_e - A_e @ (0.25, 0)                  # put c/4 on its line

with the quarter-chord points on a straight line:

    P_c4_root = (0, 0)
    P_c4_tip  = (-span * tan(sweep_c4), span * tan(dihedral))

(positive sweep sweeps the c/4 aft, positive dihedral lifts the tip). The
placement is interpolated as a MATRIX, M(eta) = (1-eta) A_root + eta A_tip and
b(eta) = lerp(b_root, b_tip), so corresponding points connect by straight lines.
Consequently the leading edge, trailing-edge chord point and the quarter-chord
line (all on the section chord, thickness h = 0) are exactly straight. The
airfoil *skin* away from the chord line bows by a second-order amount
proportional to (twist or taper change) x (root-to-tip shape difference); for a
constant airfoil it is exactly a ruled surface, and for realistic wings the
residual is negligible.

The SDF maps a world point back through M(eta) into the unit-chord curve frame,
evaluates the blended-weight CST distance there (see
:func:`cst_signed_distance_varying`), rescales by the smallest singular value of
M(eta) to stay a conservative distance field, and caps the result to the span
slab 0 <= y <= span.

Sweep, dihedral and twist are all in degrees.
"""

from collections.abc import Callable
from typing import TypeAlias

import torch
from torch import Tensor

from torchcad.datum import ensure_no_datums
from torchcad.loader import loadable_shape

from ...core import Shape
from ...expression import parse_span_expression
from ...stdlib.workplane import Workplane
from ...utils import validate_tensor
from ...utils.checks import check
from .cst import (
    _N_WEIGHTS,
    _bernstein_coeffs,
    _evaluate_y,
    _make_cosine_grid,
    _section_grids,
    _signed,
    cst_parts_varying,
    cst_signed_distance_varying,
)

DATUM_POLICY = "drop"
"""Both wing factories are 2D-airfoil -> 3D-wing constructions: refuse datums.

Declare ports on the resulting 3D wing with add_port, not on the 2D airfoils.
"""

# World axis indices (x = chord, y = span, z = thickness).
_CHORD_AXIS = 0
_SPAN_AXIS = 1
_THICK_AXIS = 2

# Quarter-chord reference location along the chord, measured from the LE.
_QUARTER_CHORD = 0.25


class WingShape(Shape):
    """Shape with extra field."""

    cst_params: dict[str, Tensor]
    wing_params: dict[str, Tensor]
    wing_span: Tensor
    _sample_sections: Callable[[Tensor], dict[str, Tensor]]
    wing_symmetric: bool
    wing_root_frame: tuple[Tensor, Tensor, Tensor, Tensor] | None


def _resolve_root_frame(
    workplane: "Workplane | None",
    offset: Tensor | None,
    batch_size: int,
    dev: torch.device,
    dtype: torch.dtype,
    root: Tensor | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Root frame for the wing: origin + orthonormal (chord, span, thick) axes.

    The wing is constructed in this frame, so the chord axis maps to local +x,
    the span (and mirror / symmetry) axis to local +y, and the thickness axis to
    local +z. With no workplane the frame is the global xz plane through the
    origin (chord=+x, span=+y, thick=+z), reproducing the un-posed wing exactly.

    There are two mutually exclusive ways to place the root away from the origin:

      * ``workplane`` (+ ``offset``): re-base the frame onto the plane's
        (u, normal, v) axes; ``offset`` then slides the root along the span axis
        so the root section sits on the plane (mirroring about it then does not
        self-intersect). The in-plane position is the workplane's own origin.
      * ``root``: a world-absolute [x, y, z] origin in the global (chord=x,
        span=y, thick=z) frame, with no re-orientation. Use this to drop a wing
        at a fixed world location (e.g. staggering BWB sections in chord and
        span) without a named workplane.

    Passing ``root`` together with ``workplane`` or ``offset`` is rejected: the
    two conventions place the root in different frames.

    Args:
        workplane: a Workplane whose (u, normal, v) become (chord, span, thick),
            or None for the global xz frame.
        offset: [B, 1] shift of the root along the span axis (None = 0).
        batch_size: the wing's batch size.
        dev, dtype: device / dtype for the frame tensors.
        root: [B, 3] world-absolute root origin in global (x, y, z) axes, or
            None. Mutually exclusive with ``workplane`` / ``offset``.

    Returns:
        (origin, e_chord, e_span, e_thick), each a [B, 3] tensor.
    """
    if root is not None and (workplane is not None or offset is not None):
        raise ValueError(
            "root is mutually exclusive with workplane / offset. Use either "
            "root=[x, y, z] (world-absolute placement in global axes) OR "
            "workplane (+ offset) (in-plane frame plus a span-axis shift), not "
            "both."
        )

    eye = torch.eye(3, device=dev, dtype=dtype)

    def _batched(vec: Tensor) -> Tensor:
        vec = vec.to(device=dev, dtype=dtype)
        if vec.shape[0] == 1 and batch_size > 1:
            vec = vec.expand(batch_size, vec.shape[-1])
        if vec.shape[0] != batch_size:
            raise ValueError(
                f"workplane batch {vec.shape[0]} does not match wing batch "
                f"{batch_size}. All batched inputs must share a batch size."
            )
        return vec

    if workplane is None:
        e_chord = eye[0].expand(batch_size, 3)
        e_span = eye[1].expand(batch_size, 3)
        e_thick = eye[2].expand(batch_size, 3)
        origin = torch.zeros(batch_size, 3, device=dev, dtype=dtype)
    else:
        e_chord = _batched(workplane.u)
        e_thick = _batched(workplane.v)
        e_span = _batched(workplane.normal)
        origin = _batched(workplane.origin)

    if offset is not None:
        off = validate_tensor(offset, vec_size=1, name="offset").to(
            device=dev, dtype=dtype
        )
        if off.shape[0] == 1 and batch_size > 1:
            off = off.expand(batch_size, 1)
        origin = origin + off * e_span

    if root is not None:
        rt = validate_tensor(root, vec_size=3, name="root").to(device=dev, dtype=dtype)
        if rt.shape[0] == 1 and batch_size > 1:
            rt = rt.expand(batch_size, 3)
        # workplane is None here (mutual exclusion above), so origin is 0 and the
        # axes are global: root is a plain world-absolute placement.
        origin = origin + rt

    return (
        origin.contiguous(),
        e_chord.contiguous(),
        e_span.contiguous(),
        e_thick.contiguous(),
    )


def _half_span_nodes(
    n: int, spacing: str, device: torch.device, dtype: torch.dtype
) -> Tensor:
    """n + 1 span fractions on [0, 1] (cosine-clustered or linear)."""
    if spacing == "cosine":
        return _cosine_nodes(n, device, dtype)
    if spacing == "linear":
        return torch.linspace(0.0, 1.0, n + 1, device=device, dtype=dtype)
    raise ValueError(f"span spacing must be 'cosine' or 'linear'. Got {spacing!r}.")


def _signed_span_nodes(
    n_span: int,
    spacing: str,
    symmetric: bool,
    device: torch.device,
    dtype: torch.dtype,
) -> Tensor:
    """Span stations, signed in [-1, 1] when symmetric else [0, 1].

    For a symmetric wing the lattice must cover both halves so the solvers see
    the full mirrored span (each half induces on the other). This mirrors the
    half-span [0, 1] nodes about the centerline into [-1, 1], dropping the
    duplicated 0, giving 2*n_span panels clustered at root, centerline and both
    tips. Sections are sampled at the absolute value, matching the folded SDF.
    """
    nodes = _half_span_nodes(n_span, spacing, device, dtype)  # [0, 1]
    if not symmetric:
        return nodes
    left = -nodes.flip(0)[:-1]  # mirror, drop the duplicated centerline node
    return torch.cat([left, nodes])  # [-1, 1], 2*n_span + 1 stations


def _read_cst_params(airfoil: Shape, name: str) -> dict[str, Tensor]:
    """Extract the 18 CST parameters stashed on a cst_airfoil_2d Shape."""
    params = getattr(airfoil, "cst_params", None)
    if params is None:
        raise ValueError(
            f"trapezoidal_cst_wing() requires '{name}' to be a cst_airfoil_2d "
            f"shape (it exposes the CST parameters needed to blend along the "
            f"span). Got a shape without cst_params."
        )
    return params


def _section_affine(
    twist_deg: Tensor, chord: Tensor, c4: Tensor
) -> tuple[Tensor, Tensor]:
    """Affine mapping unit-chord curve coords (a, h) -> world (x, z) for a section.

    Args:
        twist_deg: [B, 1] twist about the quarter-chord, in degrees.
        chord: [B, 1] section chord length.
        c4: [B, 2] quarter-chord position in the (x, z) plane.

    Returns:
        A: [B, 2, 2] linear map.
        b: [B, 2] translation so that A @ (0.25, 0) + b == c4.
    """
    th = twist_deg.squeeze(-1) * (torch.pi / 180.0)  # [B]
    c, s = torch.cos(th), torch.sin(th)  # [B]
    ch = chord.squeeze(-1)  # [B]
    # A = R(th) @ (ch * diag(-1, 1)); the diag flips the chord axis so that
    # increasing a (LE -> TE) moves aft (-x) at zero twist.
    row0 = torch.stack([-ch * c, -ch * s], dim=-1)  # [B, 2]
    row1 = torch.stack([-ch * s, ch * c], dim=-1)  # [B, 2]
    A = torch.stack([row0, row1], dim=-2)  # [B, 2, 2]
    c4_offset = torch.stack(
        [_QUARTER_CHORD * A[:, 0, 0], _QUARTER_CHORD * A[:, 1, 0]], dim=-1
    )  # A @ (0.25, 0)
    b = c4 - c4_offset
    return A, b


def _affine_components(
    chord_e: Tensor, twist_e: Tensor, cx: Tensor, cz: Tensor
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Per-element section affine A = R(twist) @ (chord * diag(-1, 1)) and its b.

    Vectorized over any common leading shape (query points [B, N] for the SDF,
    or span stations [B, ns] for the camber grid). The diag flips the chord
    axis so increasing the chord parameter (LE -> TE) moves aft (-x) at zero
    twist. ``b`` is set so that ``A @ (0.25, 0) + b == (cx, cz)`` (the c/4 line).

    Returns the four matrix entries (m00, m01, m10, m11) and (b0, b1).
    """
    th = twist_e * (torch.pi / 180.0)
    c, s = torch.cos(th), torch.sin(th)
    m00 = -chord_e * c
    m01 = -chord_e * s
    m10 = -chord_e * s
    m11 = chord_e * c
    b0 = cx - _QUARTER_CHORD * m00
    b1 = cz - _QUARTER_CHORD * m10
    return m00, m01, m10, m11, b0, b1


@loadable_shape(
    input_shape_dim=2, skip_validation=True, deserialize_args={"symmetric": bool}
)
def trapezoidal_cst_wing(
    root_airfoil: Shape,
    tip_airfoil: Shape,
    root_chord: Tensor,
    tip_chord: Tensor,
    span: Tensor,
    sweep_c4_deg: Tensor | None = None,
    dihedral_deg: Tensor | None = None,
    twist_root_deg: Tensor | None = None,
    twist_tip_deg: Tensor | None = None,
    symmetric: bool = False,
    workplane: Workplane | None = None,
    offset: Tensor | None = None,
    root: Tensor | None = None,
) -> Shape:
    """Straight-tapered wing lofted between two CST airfoils.

    Blends the root and tip airfoils' 18 CST parameters along the span and
    places each station on the quarter-chord reference line. The leading edge,
    trailing edge and quarter-chord line are straight. See the module docstring
    for axes and the construction.

    Args:
        root_airfoil: cst_airfoil_2d Shape at the root (y = 0). Only its CST
            parameters are used; its own center/plane are ignored.
        tip_airfoil: cst_airfoil_2d Shape at the tip (y = span).
        root_chord: [B, 1] root chord length.
        tip_chord: [B, 1] tip chord length.
        span: [B, 1] span (y-extent), must be > 0.
        sweep_c4_deg: [B, 1] quarter-chord sweep in degrees (default 0;
            positive sweeps the c/4 aft).
        dihedral_deg: [B, 1] dihedral in degrees (default 0; positive lifts
            the tip).
        twist_root_deg: [B, 1] twist at the root about the c/4, degrees
            (default 0).
        twist_tip_deg: [B, 1] twist at the tip about the c/4, degrees
            (default 0; negative is washout).
        symmetric: if True, the root section sits on the symmetry plane y = 0
            and the wing is mirrored to span y in [-span, +span] (eta =
            |y| / span). The span is capped only at the outer tips |y| = span,
            so there is NO flat end-face at y = 0 and the interior is a true
            distance field across the centerline. Use this for a full-span /
            centerline-crossing body (e.g. a fuselage or blended-wing-body)
            instead of mirroring two rooted wings, which would leave a
            coincident root-face at y = 0 that union() reads as surface and
            interior-distance ops (shell, offset) cannot carve through. Default
            False (one-sided wing rooted at y = 0, capped to 0 <= y <= span).
        workplane: optional symmetry / mounting plane. Its (u, normal, v) axes
            become the wing's (chord, span, thickness) axes, so the wing (and,
            when symmetric, its mirror) is built in that plane's frame instead
            of the global xz plane through the origin. Default None.
        offset: optional [B, 1] shift of the root along the span axis, measured
            from the workplane (or from y = 0 if no workplane). The root section
            sits here, so a symmetric wing mirrors about this plane without
            self-intersecting. Default None (0).
        root: optional [B, 3] world-absolute root origin in global (x = chord,
            y = span, z = thick) axes. Places the wing at a fixed world location
            without re-orienting it, e.g. staggering BWB sections in chord and
            span while keeping the section sampler intact (a translate() would
            drop it). Mutually exclusive with workplane / offset. Default None.

    Returns:
        3D Shape representing the wing.
    """
    # Datums cannot ride a 2D-airfoil -> 3D-wing construction (drop policy)
    ensure_no_datums([root_airfoil, tip_airfoil], "trapezoidal_cst_wing")

    root_params = _read_cst_params(root_airfoil, "root_airfoil")
    tip_params = _read_cst_params(tip_airfoil, "tip_airfoil")

    root_chord_t = validate_tensor(root_chord, vec_size=1, name="root_chord")
    tip_chord_t = validate_tensor(tip_chord, vec_size=1, name="tip_chord")
    span_t = validate_tensor(span, vec_size=1, name="span")

    def _opt(x: Tensor | None, nm: str) -> Tensor | None:
        return validate_tensor(x, vec_size=1, name=nm) if x is not None else None

    sweep_t = _opt(sweep_c4_deg, "sweep_c4_deg")
    dihedral_t = _opt(dihedral_deg, "dihedral_deg")
    twist_root_t = _opt(twist_root_deg, "twist_root_deg")
    twist_tip_t = _opt(twist_tip_deg, "twist_tip_deg")

    # --- Strict batch matching (no broadcasting) ---
    candidates = {
        "root_chord": root_chord_t.shape[0],
        "tip_chord": tip_chord_t.shape[0],
        "span": span_t.shape[0],
        "root_airfoil": root_params["upper_weights"].shape[0],
        "tip_airfoil": tip_params["upper_weights"].shape[0],
    }
    for nm, tt in (
        ("sweep_c4_deg", sweep_t),
        ("dihedral_deg", dihedral_t),
        ("twist_root_deg", twist_root_t),
        ("twist_tip_deg", twist_tip_t),
    ):
        if tt is not None:
            candidates[nm] = tt.shape[0]
    if len(set(candidates.values())) > 1:
        details = ", ".join(f"{n}={b}" for n, b in candidates.items())
        raise ValueError(
            f"trapezoidal_cst_wing() requires all batched inputs to share a "
            f"batch size. Got: {details}"
        )
    batch_size = candidates["span"]

    check(
        ~torch.any(span_t <= 0),
        "trapezoidal_cst_wing() requires span > 0. Got: {}",
        [span_t.squeeze(-1)],
    )

    dev = span_t.device
    dtype = span_t.dtype

    def _default(x: Tensor | None) -> Tensor:
        return (
            x if x is not None else torch.zeros(batch_size, 1, device=dev, dtype=dtype)
        )

    sweep_t = _default(sweep_t)
    dihedral_t = _default(dihedral_t)
    twist_root_t = _default(twist_root_t)
    twist_tip_t = _default(twist_tip_t)

    # Quarter-chord endpoints in the (x, z) plane.
    tan_sweep = torch.tan(sweep_t * (torch.pi / 180.0))  # [B, 1]
    tan_dih = torch.tan(dihedral_t * (torch.pi / 180.0))  # [B, 1]
    c4_root = torch.zeros(batch_size, 2, device=dev, dtype=dtype)
    c4_tip = torch.cat([-span_t * tan_sweep, span_t * tan_dih], dim=-1)  # [B, 2]

    A_root, b_root = _section_affine(twist_root_t, root_chord_t, c4_root)
    A_tip, b_tip = _section_affine(twist_tip_t, tip_chord_t, c4_tip)

    up_r = root_params["upper_weights"]
    lo_r = root_params["lower_weights"]
    le_r = root_params["leading_edge_weight"]
    te_r = root_params["te_thickness"]
    up_t = tip_params["upper_weights"]
    lo_t = tip_params["lower_weights"]
    le_t_ = tip_params["leading_edge_weight"]
    te_t_ = tip_params["te_thickness"]

    grids = _section_grids(dev)  # the section search runs in the points' float type

    # Root frame: chord/span/thick axes (global xz frame when un-posed). ``posed``
    # gates the per-point reprojection so the un-posed path stays the cheap,
    # byte-identical direct axis read.
    posed = workplane is not None or offset is not None or root is not None
    origin_f, e_chord_f, e_span_f, e_thick_f = _resolve_root_frame(
        workplane, offset, batch_size, dev, dtype, root=root
    )

    def sdf_fn(p: Tensor) -> Tensor:
        """Evaluate wing SDF: [B, N, 3] -> [B, N]."""
        if posed:
            d = p - origin_f.view(batch_size, 1, 3)
            px = (d * e_chord_f.view(batch_size, 1, 3)).sum(-1)  # [B, N]
            py = (d * e_span_f.view(batch_size, 1, 3)).sum(-1)
            pz = (d * e_thick_f.view(batch_size, 1, 3)).sum(-1)
        else:
            px = p[..., _CHORD_AXIS]  # [B, N]
            py = p[..., _SPAN_AXIS]
            pz = p[..., _THICK_AXIS]

        # Symmetric mode folds the span about y = 0 so the same section blend
        # serves +y and -y; the slab is then |y| <= span (capped at the outer
        # tips only) rather than 0 <= y <= span.
        span_coord = py.abs() if symmetric else py
        eta = (span_coord / span_t).clamp(0.0, 1.0)  # [B, N]
        e1 = eta.unsqueeze(-1)  # [B, N, 1]
        e2 = eta[..., None, None]  # [B, N, 1, 1]

        # Interpolated placement (matrix lerp -> straight rulings).
        m = (1 - e2) * A_root[:, None] + e2 * A_tip[:, None]  # [B, N, 2, 2]
        bvec = (1 - e1) * b_root[:, None] + e1 * b_tip[:, None]  # [B, N, 2]

        m00, m01 = m[..., 0, 0], m[..., 0, 1]
        m10, m11 = m[..., 1, 0], m[..., 1, 1]
        det = m00 * m11 - m01 * m10
        det_safe = torch.where(det.abs() < 1e-9, torch.full_like(det, 1e-9), det)

        # local = M^{-1} (p_xz - b) = (chord param a, thickness h).
        rx = px - bvec[..., 0]
        ry = pz - bvec[..., 1]
        a = (m11 * rx - m01 * ry) / det_safe  # [B, N]
        h = (-m10 * rx + m00 * ry) / det_safe  # [B, N]

        # Conservative-SDF correction: smallest singular value of M(eta).
        fro = m00 * m00 + m01 * m01 + m10 * m10 + m11 * m11
        disc = (fro * fro - 4 * det * det).clamp_min(1e-12)
        sigma_min = torch.sqrt(((fro - torch.sqrt(disc)) / 2).clamp_min(1e-12))

        # Per-station blended CST parameters.
        w_up = (1 - e1) * up_r[:, None] + e1 * up_t[:, None]  # [B, N, 8]
        w_lo = (1 - e1) * lo_r[:, None] + e1 * lo_t[:, None]
        le_w = (1 - e1) * le_r[:, None] + e1 * le_t_[:, None]  # [B, N, 1]
        te = (1 - e1) * te_r[:, None] + e1 * te_t_[:, None]

        sdf_2d = cst_signed_distance_varying(
            a, h, w_up, w_lo, le_w, te, *grids[p.dtype]
        )
        blended = sdf_2d * sigma_min

        if symmetric:
            # Cap to |y| <= span: outer tips only, no end-face at y = 0.
            return torch.maximum(span_coord - span_t, blended)
        # Cap to the span slab 0 <= y <= span.
        return torch.maximum(py - span_t, torch.maximum(-py, blended))

    shape = WingShape(sdf_fn, batch_size=batch_size, device=dev)
    # Expose the section placement + CST params so camber_grid() can rebuild the
    # mean-camber surface for a VLM solve without recomputing the affines.
    shape.wing_params = {
        "A_root": A_root,
        "b_root": b_root,
        "A_tip": A_tip,
        "b_tip": b_tip,
        "span": span_t,
        "upper_root": up_r,
        "lower_root": lo_r,
        "le_root": le_r,
        "te_root": te_r,
        "upper_tip": up_t,
        "lower_tip": lo_t,
        "le_tip": le_t_,
        "te_tip": te_t_,
    }

    def sample_sections(eta: Tensor) -> dict[str, Tensor]:
        """Per-station affine + blended CST weights at span fractions eta.

        Linearly interpolates the section affine MATRIX (straight rulings) and
        blends the root/tip CST weights, matching the SDF construction. Shares
        the camber_grid / lifting-line kulfan contract with cst_wing.

        Args:
            eta: [ns] span fractions in [0, 1].

        Returns:
            dict with 'A' [B, ns, 2, 2], 'b' [B, ns, 2] and the four CST weight
            tensors broadcast to [B, ns, K].
        """
        ns = eta.shape[0]
        e1 = eta.view(1, ns, 1)
        e2 = eta.view(1, ns, 1, 1)
        return {
            "A": (1 - e2) * A_root[:, None] + e2 * A_tip[:, None],
            "b": (1 - e1) * b_root[:, None] + e1 * b_tip[:, None],
            "upper_weights": (1 - e1) * up_r[:, None] + e1 * up_t[:, None],
            "lower_weights": (1 - e1) * lo_r[:, None] + e1 * lo_t[:, None],
            "leading_edge_weight": (1 - e1) * le_r[:, None] + e1 * le_t_[:, None],
            "te_thickness": (1 - e1) * te_r[:, None] + e1 * te_t_[:, None],
        }

    shape.wing_span = span_t
    shape._sample_sections = sample_sections
    # Symmetric + root frame let camber_grid emit the full mirrored span and lift
    # it into the posed (workplane/offset) world frame for the VLM / lifting line.
    shape.wing_symmetric = symmetric
    shape.wing_root_frame = (
        (origin_f, e_chord_f, e_span_f, e_thick_f) if posed else None
    )
    return shape


SpanProvider: TypeAlias = (
    Tensor  # str expression, callable(eta) -> Tensor, or [B, 1] const
)


def _normalize_span_params(
    span_params: dict | None, batch_size: int, device, dtype
) -> dict:
    """Coerce injected program params to tensors for span expressions.

    Program params reach ``cst_wing`` either as raw Python scalars (plain YAML
    load) or as ``[B, 1]`` tensors (``CADProgram.with_params`` batched
    overrides). ``parse_span_expression`` does tensor arithmetic against ``eta``,
    so scalars are promoted to ``[batch_size, 1]`` on the wing's device/dtype;
    tensors pass through unchanged (broadcast against ``eta`` downstream). Only
    the ``$names`` actually referenced in an expression are read, so unrelated
    (and non-numeric) params are passed through untouched.
    """
    if not span_params:
        return {}
    out: dict = {}
    for key, val in span_params.items():
        if isinstance(val, (Tensor, bool)):
            out[key] = val
        elif isinstance(val, (int, float)):
            out[key] = torch.full(
                (batch_size, 1), float(val), device=device, dtype=dtype
            )
        else:
            out[key] = val
    return out


def _as_provider(x, name: str, batch_size: int, params: dict | None = None):
    """Normalize a span-provider input into a callable ``eta -> Tensor``.

    A provider is one of: an expression string in the span fraction ``eta``
    (e.g. ``"1.2 * (1 - 0.7*eta)"``, parsed by the shared safe expression
    parser, the form used in YAML); a vectorized callable ``eta -> Tensor``;
    or a ``[B, 1]`` constant tensor (held constant along the span). No
    Python-scalar auto-conversion (matching the strict-batching Python API).

    Args:
        x: an expression string, a callable, or a ``[B, 1]`` tensor.
        name: argument name, for error messages.
        batch_size: the wing's batch size (from ``span``).
        params: ``$name -> [B, 1] tensor`` map for resolving param references
            inside a string expression (e.g. ``"$c0*(1 - $taper*eta)"``).
            Ignored for the callable / constant-tensor forms.

    Returns:
        A callable ``eta -> Tensor``.
    """
    if isinstance(x, str):
        return parse_span_expression(x, params or {})
    if callable(x):
        return x
    if isinstance(x, Tensor):
        xv = validate_tensor(x, vec_size=1, name=name)
        if xv.shape[0] != batch_size:
            raise ValueError(
                f"cst_wing() {name} has batch size {xv.shape[0]} but span has "
                f"{batch_size}. All batched inputs must share a batch size."
            )
        return lambda eta, _x=xv: _x
    raise TypeError(
        f"cst_wing() {name} must be an expression string in eta, a callable "
        f"eta -> tensor, or a [B, 1] constant tensor. Got {type(x).__name__}."
    )


def _const_weight_provider(weights: Tensor) -> Callable[[Tensor], Tensor]:
    """Broadcast a constant ``[B, K]`` weight tensor to ``eta -> [B, N, K]``.

    Reproduces the constant-weight ``.expand()`` fast path as a provider so the
    SDF / section-sampler read all four CST inputs through one uniform call,
    whether the section is constant (airfoil reference or constant inline
    inputs) or spanwise-varying.

    Args:
        weights: ``[B, K]`` constant CST weights (K = 8 or 1).

    Returns:
        ``provider(eta)`` mapping a ``[B, N]`` eta tensor to ``[B, N, K]``.
    """

    def const_provider(eta: Tensor) -> Tensor:
        return weights[:, None, :].expand(eta.shape[0], eta.shape[1], weights.shape[-1])

    return const_provider


def _blended_weight_provider(
    start: Tensor,
    end: Tensor,
    blend_fn: Callable[[Tensor], Tensor],
) -> Callable[[Tensor], Tensor]:
    """Blend two constant CST parameter tensors with one spanwise provider."""

    def blended_provider(eta: Tensor) -> Tensor:
        weight = torch.broadcast_to(blend_fn(eta), eta.shape).unsqueeze(-1)
        return start[:, None, :] + weight * (end[:, None, :] - start[:, None, :])

    return blended_provider


def _span_weight_element(
    entry, name: str, batch_size: int, params: dict
) -> Callable[[Tensor], Tensor]:
    """Compile one CST-coefficient entry into a callable ``eta -> Tensor``.

    An entry is a number (constant along the span), an ``eta`` expression string
    (``$name`` refs resolve from ``params``), a callable ``eta -> Tensor``, or a
    ``[B, 1]`` constant tensor. Unlike :func:`_as_provider`, a plain Python
    number is accepted here (the per-coefficient inline API is explicitly
    ``float | str | Callable`` per element).

    Args:
        entry: one coefficient input (see above).
        name: coefficient name, for error messages.
        batch_size: the wing's batch size.
        params: ``$name -> [B, 1] tensor`` map for string expressions.

    Returns:
        A callable ``eta -> Tensor`` broadcastable to ``eta``.
    """
    if isinstance(entry, str):
        return parse_span_expression(entry, params)
    if isinstance(entry, bool):
        raise TypeError(
            f"cst_wing() {name} must be a number, an eta-expression string, a "
            f"callable, or a [B, 1] tensor. Got a bool."
        )
    if isinstance(entry, Tensor):
        ev = validate_tensor(entry, vec_size=1, name=name)
        if ev.shape[0] != batch_size:
            raise ValueError(
                f"cst_wing() {name} has batch size {ev.shape[0]} but span has "
                f"{batch_size}. All batched inputs must share a batch size."
            )

        def const_tensor(eta: Tensor) -> Tensor:
            return ev

        return const_tensor
    if isinstance(entry, (int, float)):
        value = float(entry)

        def const_scalar(eta: Tensor) -> Tensor:
            return torch.as_tensor(value, dtype=eta.dtype, device=eta.device)

        return const_scalar
    if callable(entry):
        return entry
    raise TypeError(
        f"cst_wing() {name} must be a number, an eta-expression string, a "
        f"callable, or a [B, 1] tensor. Got {type(entry).__name__}."
    )


def _weight_vector_provider(
    value, n_expected: int, name: str, batch_size: int, params: dict
) -> Callable[[Tensor], Tensor]:
    """Compile a CST weight input into a provider ``eta -> [B, N, n_expected]``.

    Accepts a ``[B, n_expected]`` constant tensor (held constant along the
    span), a length-``n_expected`` sequence of per-coefficient entries (each a
    number / expression / callable / ``[B, 1]`` tensor), or -- only when
    ``n_expected == 1`` -- a bare single entry.

    Args:
        value: the weight input (see above).
        n_expected: number of coefficients (8 for surface weights, 1 for the
            LEM amplitude / TE thickness).
        name: input name, for error messages.
        batch_size: the wing's batch size.
        params: ``$name -> [B, 1] tensor`` map for string expressions.

    Returns:
        ``provider(eta)`` mapping ``[B, N]`` eta to ``[B, N, n_expected]``.
    """
    if isinstance(value, Tensor):
        tv = validate_tensor(value, vec_size=n_expected, name=name)
        if tv.shape[0] != batch_size:
            raise ValueError(
                f"cst_wing() {name} has batch size {tv.shape[0]} but span has "
                f"{batch_size}. All batched inputs must share a batch size."
            )
        return _const_weight_provider(tv)
    if isinstance(value, (list, tuple)):
        if len(value) != n_expected:
            raise ValueError(
                f"cst_wing() {name} must have {n_expected} entries (one per CST "
                f"coefficient). Got {len(value)}."
            )
        elems = [
            _span_weight_element(e, f"{name}[{i}]", batch_size, params)
            for i, e in enumerate(value)
        ]

        def vector_fn(eta: Tensor, _elems=elems) -> Tensor:
            cols = [torch.broadcast_to(fn(eta), eta.shape) for fn in _elems]
            return torch.stack(cols, dim=-1)

        return vector_fn
    if n_expected == 1:
        elem = _span_weight_element(value, name, batch_size, params)

        def scalar_fn(eta: Tensor) -> Tensor:
            return torch.broadcast_to(elem(eta), eta.shape).unsqueeze(-1)

        return scalar_fn
    raise TypeError(
        f"cst_wing() {name} must be a [B, {n_expected}] constant tensor or a "
        f"length-{n_expected} sequence of number / eta-expression / callable "
        f"entries. Got {type(value).__name__}."
    )


def _preflight_varying_sections(
    up_prov: Callable[[Tensor], Tensor],
    lo_prov: Callable[[Tensor], Tensor],
    le_prov: Callable[[Tensor], Tensor],
    te_prov: Callable[[Tensor], Tensor],
    batch_size: int,
    device: torch.device,
    dtype: torch.dtype,
    binom: Tensor,
) -> None:
    """Validate a spanwise-varying section is a closed airfoil at every station.

    Evaluates the per-coefficient providers at ~33 uniform span stations,
    reconstructs the upper and lower surfaces on a coarse cosine chord grid, and
    raises if the surfaces cross (upper below lower, i.e. negative thickness) or
    the trailing-edge thickness goes negative anywhere. Runs once at build time
    for the inline-expression path only; a constant section cannot vary and is
    covered by the airfoil-level validation, so it is exempt.

    Args:
        up_prov, lo_prov: upper / lower weight providers eta -> [B, ns, 8].
        le_prov, te_prov: LEM / TE providers eta -> [B, ns, 1].
        batch_size: the wing's batch size.
        device, dtype: device / dtype for the sampling grids.
        binom: cached Bernstein binomial coefficients.

    Raises:
        ValueError: naming the first offending eta and the failed check.
    """
    n_eta = 33
    n_t = 48
    eta_row = torch.linspace(0.0, 1.0, n_eta, device=device, dtype=dtype)
    eta = eta_row.view(1, n_eta).expand(batch_size, n_eta)  # [B, n_eta]
    w_up = up_prov(eta)  # [B, n_eta, 8]
    w_lo = lo_prov(eta)
    le = le_prov(eta)  # [B, n_eta, 1]
    te = te_prov(eta)

    t_coarse = _make_cosine_grid(n_t, device, dtype)  # [n_t]
    t = t_coarse.view(1, 1, n_t).expand(batch_size, n_eta, n_t)
    y_up, _ = _evaluate_y(t, w_up.unsqueeze(-2), le, te, 1.0, binom, need_dy=False)
    y_lo, _ = _evaluate_y(t, w_lo.unsqueeze(-2), le, te, -1.0, binom, need_dy=False)

    # Thickness (upper minus lower) must stay non-negative; a small tolerance
    # absorbs fp noise near the LE/TE cusp where both surfaces collapse to ~0.
    gap = y_up - y_lo  # [B, n_eta, n_t]
    thick_bad = (gap < -1e-6).any(dim=0).any(dim=-1)  # [n_eta]
    te_bad = (te.squeeze(-1) < 0.0).any(dim=0)  # [n_eta]
    station_bad = thick_bad | te_bad
    if not bool(station_bad.any()):
        return

    idx = int(torch.argmax(station_bad.to(torch.int64)))  # first offending
    eta_val = float(eta_row[idx])
    checks = []
    if bool(thick_bad[idx]):
        checks.append("upper surface dips below the lower (negative thickness)")
    if bool(te_bad[idx]):
        checks.append("trailing-edge thickness is negative")
    raise ValueError(
        f"cst_wing() spanwise-varying section is not a valid closed airfoil at "
        f"eta={eta_val:.4f}: " + "; ".join(checks) + ". Evaluate the "
        f"upper_weights / lower_weights / te_thickness expressions at "
        f"eta={eta_val:.4f} and adjust them so the upper surface stays above the "
        f"lower and te_thickness stays >= 0 there."
    )


WeightProvider: TypeAlias = (
    Tensor  # [B, K] const, or a per-coefficient list of float | str | callable
)


@loadable_shape(
    input_shape_dim=2,
    skip_validation=True,
    inject=("span_params",),
    raw_expr_args=(
        "chord",
        "centerline_x",
        "centerline_z",
        "twist",
        "airfoil_blend",
        "upper_weights",
        "lower_weights",
        "leading_edge_weight",
        "te_thickness",
    ),
    deserialize_args={"symmetric": bool},
)
def cst_wing(
    airfoil: Shape | None = None,
    span: Tensor | None = None,
    *,
    chord: SpanProvider,
    centerline_x: SpanProvider,
    centerline_z: SpanProvider,
    twist: SpanProvider | None = None,
    symmetric: bool = False,
    workplane: Workplane | None = None,
    offset: Tensor | None = None,
    root: Tensor | None = None,
    root_airfoil: Shape | None = None,
    tip_airfoil: Shape | None = None,
    airfoil_blend: SpanProvider | None = None,
    upper_weights: WeightProvider | None = None,
    lower_weights: WeightProvider | None = None,
    leading_edge_weight: WeightProvider | None = None,
    te_thickness: WeightProvider | None = None,
    span_params: dict | None = None,
) -> WingShape:
    """Wing swept along arbitrary span functions of a CST airfoil.

    Generalizes :func:`trapezoidal_cst_wing` from a root/tip blend to a wing
    whose chord, twist and quarter-chord centerline are arbitrary functions of
    the span fraction ``eta = y / span``. The section source is one constant
    ``airfoil`` reference, a ``root_airfoil`` / ``tip_airfoil`` pair blended by
    ``airfoil_blend(eta)``, or per-coefficient CST inputs (``upper_weights`` /
    ``lower_weights`` / ``leading_edge_weight`` / ``te_thickness``). These
    three section-source forms are mutually exclusive. Each station carries
    the same affine placement as the trapezoidal primitive, evaluated per query
    point:

        A(eta) = R(twist(eta)) @ (chord(eta) * diag(-1, 1))   # scale + twist
        b(eta) = c4(eta) - A(eta) @ (0.25, 0)                 # put c/4 on its line

    with the quarter-chord line ``c4(eta) = (centerline_x(eta), centerline_z(eta))``
    in the (x, z) plane and ``y = eta * span``. This keeps the span the straight
    world-y axis, so the SDF inverse is the same exact 2x2 affine inversion as
    the trapezoidal primitive (no spine projection, no segment search). It is
    the moderate-dihedral model: ribs lie in y=const planes, so dihedral is the
    centerline rising in z, not the rib tilting; it degenerates as the
    centerline approaches vertical (winglets).

    Axes match the VLM/AeroSandbox convention (x chord, y span, z thickness).
    Twist is in degrees, about the quarter-chord.

    Args:
        airfoil: cst_airfoil_2d Shape giving the (constant) CST parameters.
            Mutually exclusive with the paired-airfoil and inline coefficient
            section sources. Default None.
        span: [B, 1] span (y-extent), must be > 0. Required.
        chord: provider eta -> chord length.
        centerline_x: provider eta -> quarter-chord x position.
        centerline_z: provider eta -> quarter-chord z position.
        twist: provider eta -> twist in degrees about the c/4 (default 0).
        symmetric: if True, eta is folded about the symmetry plane y = 0
            (eta = |y| / span) so the same span functions serve +y and -y, and
            the body spans y in [-span, +span] with NO flat end-face at y = 0 --
            the interior is a true distance field across the centerline. Use for
            a full-span / centerline-crossing body instead of mirroring two
            rooted wings, which leaves a coincident root-face at y = 0 that
            union() reads as surface and interior-distance ops (shell, offset)
            cannot carve through. Default False (one-sided wing rooted at y = 0,
            capped to 0 <= y <= span). Mirrors trapezoidal_cst_wing's flag.
        workplane: optional symmetry / mounting plane. Its (u, normal, v) axes
            become the wing's (chord, span, thickness) axes, so the wing (and,
            when symmetric, its mirror) is built in that plane's frame instead
            of the global xz plane through the origin. Default None.
        offset: optional [B, 1] shift of the root along the span axis, measured
            from the workplane (or from y = 0 if no workplane). The root section
            sits here, so a symmetric wing mirrors about this plane without
            self-intersecting. Default None (0). Mirrors trapezoidal_cst_wing.
        root: optional [B, 3] world-absolute root origin in global (x = chord,
            y = span, z = thick) axes. Places the wing at a fixed world location
            without re-orienting it, keeping the section sampler intact (a
            translate() would drop it). Mutually exclusive with workplane /
            offset. Default None. Mirrors trapezoidal_cst_wing.
        root_airfoil: first cst_airfoil_2d section for the paired-airfoil form.
            Must be provided together with ``tip_airfoil`` and
            ``airfoil_blend``. Default None.
        tip_airfoil: second cst_airfoil_2d section for the paired-airfoil form.
            Default None.
        airfoil_blend: provider eta -> interpolation weight between
            ``root_airfoil`` (0) and ``tip_airfoil`` (1). Values are not
            implicitly clamped; use ``clamp`` or ``smoothstep`` in an
            expression when endpoint plateaus are desired. Default None.
        upper_weights: spanwise-varying upper-surface CST weights, as an
            alternative to ``airfoil``. Either a ``[B, 8]`` constant tensor
            (airfoil constant along the span, the fast path) or a length-8
            sequence whose entries are each a number (constant) or an ``eta``
            expression string / callable (varying). Mutually exclusive with
            ``airfoil``. Default None.
        lower_weights: spanwise-varying lower-surface CST weights, same forms as
            ``upper_weights``. Default None.
        leading_edge_weight: spanwise-varying LEM amplitude, as a ``[B, 1]``
            constant tensor or a single number / ``eta`` expression / callable.
            Default None.
        te_thickness: spanwise-varying trailing-edge thickness, same forms as
            ``leading_edge_weight``. Default None.
        span_params: optional ``$name -> value`` map (raw scalars or ``[B, 1]``
            tensors) used to resolve ``$name`` references inside string span
            functions, e.g. ``chord="$c0*(1 - $taper*eta)"``. When the wing is
            built from a CADProgram this is injected automatically from the
            program params (so ``with_params`` overrides drive the span-function
            coefficients); pass it explicitly only when calling cst_wing directly
            with ``$name``-bearing expression strings. Default None.

    Returns:
        3D Shape representing the wing.
    """
    inline_inputs = {
        "upper_weights": upper_weights,
        "lower_weights": lower_weights,
        "leading_edge_weight": leading_edge_weight,
        "te_thickness": te_thickness,
    }
    inline_given = any(v is not None for v in inline_inputs.values())
    pair_inputs = {
        "root_airfoil": root_airfoil,
        "tip_airfoil": tip_airfoil,
        "airfoil_blend": airfoil_blend,
    }
    pair_given = any(v is not None for v in pair_inputs.values())
    pair_complete = all(v is not None for v in pair_inputs.values())
    if pair_given and not pair_complete:
        missing = [k for k, v in pair_inputs.items() if v is None]
        raise ValueError(
            "cst_wing() paired-airfoil section source needs root_airfoil, "
            f"tip_airfoil, and airfoil_blend together. Missing: {missing}."
        )

    source_count = int(airfoil is not None) + int(pair_complete) + int(inline_given)
    if source_count > 1:
        raise ValueError(
            "cst_wing() takes exactly one section source: EITHER an 'airfoil' "
            "reference, a root_airfoil/tip_airfoil/airfoil_blend trio, OR the "
            "inline per-coefficient CST inputs. Drop the extra source."
        )
    if source_count == 0:
        raise ValueError(
            "cst_wing() needs a section source: pass 'airfoil' (constant), "
            "root_airfoil + tip_airfoil + airfoil_blend (paired blend), OR "
            "the four inline per-coefficient CST inputs."
        )

    if span is None:
        raise ValueError("cst_wing() requires span=[B, 1] (the y-extent, > 0).")
    span_t = validate_tensor(span, vec_size=1, name="span")
    check(
        ~torch.any(span_t <= 0),
        "cst_wing() requires span > 0. Got: {}",
        [span_t.squeeze(-1)],
    )

    dev = span_t.device
    dtype = span_t.dtype
    batch_size = span_t.shape[0]

    binom = _bernstein_coeffs(dev, dtype)
    sp = _normalize_span_params(span_params, batch_size, dev, dtype)

    # Section source -> four weight providers eta -> [B, N, K]. A constant
    # section (airfoil reference, or all-constant inline inputs) uses the
    # broadcast fast path; paired airfoils share one blend provider; inline
    # expressions can schedule every coefficient independently.
    if airfoil is not None:
        # Datums cannot ride a 2D-airfoil -> 3D-wing construction (drop policy)
        ensure_no_datums([airfoil], "cst_wing")
        params = _read_cst_params(airfoil, "airfoil")
        # Airfoil CST params may be read on CPU (fixed airfoil spec) while the
        # design span/weights live on cuda -> move them onto the span device to
        # avoid a device mismatch in the LL/camber-grid path (e.g. _evaluate_y).
        up = params["upper_weights"].to(dev, dtype)
        lo = params["lower_weights"].to(dev, dtype)
        le = params["leading_edge_weight"].to(dev, dtype)
        te = params["te_thickness"].to(dev, dtype)
        if up.shape[0] != batch_size:
            raise ValueError(
                f"cst_wing() airfoil has batch size {up.shape[0]} but span has "
                f"{batch_size}. All batched inputs must share a batch size."
            )
        up_prov = _const_weight_provider(up)
        lo_prov = _const_weight_provider(lo)
        le_prov = _const_weight_provider(le)
        te_prov = _const_weight_provider(te)
    elif pair_complete:
        assert root_airfoil is not None
        assert tip_airfoil is not None
        assert airfoil_blend is not None
        ensure_no_datums([root_airfoil, tip_airfoil], "cst_wing")
        root_params = _read_cst_params(root_airfoil, "root_airfoil")
        tip_params = _read_cst_params(tip_airfoil, "tip_airfoil")

        pair_tensors: dict[str, tuple[Tensor, Tensor]] = {}
        for key in (
            "upper_weights",
            "lower_weights",
            "leading_edge_weight",
            "te_thickness",
        ):
            start = root_params[key].to(dev, dtype)
            end = tip_params[key].to(dev, dtype)
            if start.shape[0] != batch_size or end.shape[0] != batch_size:
                raise ValueError(
                    "cst_wing() requires span, root_airfoil, and tip_airfoil "
                    "to share a batch size. Got "
                    f"span={batch_size}, root_airfoil={start.shape[0]}, "
                    f"tip_airfoil={end.shape[0]}."
                )
            pair_tensors[key] = (start, end)

        blend_fn = _as_provider(airfoil_blend, "airfoil_blend", batch_size, params=sp)
        up_prov = _blended_weight_provider(*pair_tensors["upper_weights"], blend_fn)
        lo_prov = _blended_weight_provider(*pair_tensors["lower_weights"], blend_fn)
        le_prov = _blended_weight_provider(
            *pair_tensors["leading_edge_weight"], blend_fn
        )
        te_prov = _blended_weight_provider(*pair_tensors["te_thickness"], blend_fn)
        _preflight_varying_sections(
            up_prov, lo_prov, le_prov, te_prov, batch_size, dev, dtype, binom
        )
    else:
        missing = [k for k, v in inline_inputs.items() if v is None]
        if missing:
            raise ValueError(
                "cst_wing() inline CST section needs all four inputs "
                "(upper_weights, lower_weights, leading_edge_weight, "
                f"te_thickness). Missing: {missing}. Add them or use 'airfoil'."
            )
        up_prov = _weight_vector_provider(
            upper_weights, _N_WEIGHTS, "upper_weights", batch_size, sp
        )
        lo_prov = _weight_vector_provider(
            lower_weights, _N_WEIGHTS, "lower_weights", batch_size, sp
        )
        le_prov = _weight_vector_provider(
            leading_edge_weight, 1, "leading_edge_weight", batch_size, sp
        )
        te_prov = _weight_vector_provider(
            te_thickness, 1, "te_thickness", batch_size, sp
        )
        # Only the varying path needs the section-validity preflight: an all-
        # constant inline section maps to constant broadcast providers (below),
        # which cannot vary and is covered by the airfoil-level validation.
        all_const = all(isinstance(v, Tensor) for v in inline_inputs.values())
        if not all_const:
            _preflight_varying_sections(
                up_prov, lo_prov, le_prov, te_prov, batch_size, dev, dtype, binom
            )

    chord_fn = _as_provider(chord, "chord", batch_size, params=sp)
    cenx_fn = _as_provider(centerline_x, "centerline_x", batch_size, params=sp)
    cenz_fn = _as_provider(centerline_z, "centerline_z", batch_size, params=sp)
    if twist is None:
        zero = torch.zeros((), device=dev, dtype=dtype)

        def zero_twist(eta: Tensor, _z: Tensor = zero) -> Tensor:
            return _z

        twist_fn = zero_twist
    else:
        twist_fn = _as_provider(twist, "twist", batch_size, params=sp)

    grids = _section_grids(dev)  # the section search runs in the points' float type

    # Root frame: chord/span/thick axes (global xz frame when un-posed). ``posed``
    # gates the per-point reprojection so the un-posed path stays the cheap,
    # byte-identical direct axis read.
    posed = workplane is not None or offset is not None or root is not None
    origin_f, e_chord_f, e_span_f, e_thick_f = _resolve_root_frame(
        workplane, offset, batch_size, dev, dtype, root=root
    )

    cache: dict[
        str, Tensor
    ] = {}  # the parts of the current call, shared by the wing and its faces

    def parts(p: Tensor) -> dict[str, Tensor]:
        """Span coordinate, section parts and face fields at p, computed once per call."""
        if cache.get("points") is p:
            return cache
        if posed:
            d = p - origin_f.view(batch_size, 1, 3)
            px = (d * e_chord_f.view(batch_size, 1, 3)).sum(-1)  # [B, N]
            py = (d * e_span_f.view(batch_size, 1, 3)).sum(-1)
            pz = (d * e_thick_f.view(batch_size, 1, 3)).sum(-1)
        else:
            px = p[..., _CHORD_AXIS]  # [B, N]
            py = p[..., _SPAN_AXIS]
            pz = p[..., _THICK_AXIS]

        # Symmetric mode folds the span about y = 0 so the same section blend
        # serves +y and -y; the slab is then |y| <= span (capped at the outer
        # tips only) rather than 0 <= y <= span.
        span_coord = py.abs() if symmetric else py
        eta = (span_coord / span_t).clamp(0.0, 1.0)  # [B, N]
        chord_e = torch.broadcast_to(chord_fn(eta), eta.shape)
        twist_e = torch.broadcast_to(twist_fn(eta), eta.shape)
        cx = torch.broadcast_to(cenx_fn(eta), eta.shape)
        cz = torch.broadcast_to(cenz_fn(eta), eta.shape)

        # Per-point section affine A(eta) = R(twist) @ (chord * diag(-1, 1)).
        m00, m01, m10, m11, b0, b1 = _affine_components(chord_e, twist_e, cx, cz)

        det = m00 * m11 - m01 * m10
        det_safe = torch.where(det.abs() < 1e-9, torch.full_like(det, 1e-9), det)

        rx = px - b0
        ry = pz - b1
        a = (m11 * rx - m01 * ry) / det_safe  # [B, N]
        h = (-m10 * rx + m00 * ry) / det_safe

        # Conservative-SDF correction: smallest singular value of A(eta).
        fro = m00 * m00 + m01 * m01 + m10 * m10 + m11 * m11
        disc = (fro * fro - 4 * det * det).clamp_min(1e-12)
        sigma_min = torch.sqrt(((fro - torch.sqrt(disc)) / 2).clamp_min(1e-12))

        # Per-query CST weights (constant sections broadcast; varying sections
        # evaluate their eta expressions at each point).
        w_up = up_prov(eta)  # [B, N, 8]
        w_lo = lo_prov(eta)
        le_e = le_prov(eta)  # [B, N, 1]
        te_e = te_prov(eta)

        section = cst_parts_varying(a, h, w_up, w_lo, le_e, te_e, *grids[p.dtype])
        cache.clear()
        cache.update(
            points=p,
            py=py,
            span_coord=span_coord,
            blended=_signed(section) * sigma_min,
            upper=section["upper"] * sigma_min,
            lower=section["lower"] * sigma_min,
            te=section["te"] * sigma_min,
            root=-py,
            tip=span_coord - span_t,
        )
        return cache

    def face(name: str, label: str) -> Shape:
        """One face of the wing: its field (> 0 outside), a named child for taps. The wing is the max of its faces
        for ownership; its value stays the conservative SDF."""
        return Shape(
            lambda p: parts(p)[name],
            batch_size=batch_size,
            device=dev,
            name=name,
            face=label,
        )

    # Skins and trailing edge follow chord, twist and sweep along the span: curved. Symmetric: no root face.
    faces = [
        face("upper", "freeform"),
        face("lower", "freeform"),
        face("te", "freeform"),
        face("tip", "flat"),
    ]
    if not symmetric:
        faces.append(face("root", "flat"))

    def sdf_fn(p: Tensor) -> Tensor:
        """Evaluate wing SDF: [B, N, 3] -> [B, N]."""
        try:
            found = parts(p)
            # named calls: recorded as taps (values from the cache)
            for wing_face in faces:
                wing_face(p)
            py, span_coord, blended = found["py"], found["span_coord"], found["blended"]
        finally:
            cache.clear()  # empty between calls, also after an error: a template signature walks it
        if symmetric:
            # Cap to |y| <= span: outer tips only, no end-face at y = 0.
            return torch.maximum(span_coord - span_t, blended)
        # Cap to the span slab 0 <= y <= span.
        return torch.maximum(py - span_t, torch.maximum(-py, blended))

    def sample_sections(eta: Tensor) -> dict[str, Tensor]:
        """Per-station affine + CST weights at span fractions eta.

        Evaluates the same weight providers as the SDF at the station etas, so
        the ``[B, ns, K]`` weights carry true per-station params (constant for a
        fixed airfoil, varying for an inline eta-expression section).

        Args:
            eta: [ns] span fractions in [0, 1].

        Returns:
            dict with 'A' [B, ns, 2, 2], 'b' [B, ns, 2] and the four CST weight
            tensors as [B, ns, K] -- the contract camber_grid and the
            lifting-line kulfan consume (shared with trapezoidal_cst_wing).
        """
        ns = eta.shape[0]
        shape2 = (batch_size, ns)
        eta2 = eta.view(1, ns).expand(shape2)  # providers receive 2-D [B, ns]
        chord_e = torch.broadcast_to(chord_fn(eta2), shape2)
        twist_e = torch.broadcast_to(twist_fn(eta2), shape2)
        cx = torch.broadcast_to(cenx_fn(eta2), shape2)
        cz = torch.broadcast_to(cenz_fn(eta2), shape2)
        m00, m01, m10, m11, b0, b1 = _affine_components(chord_e, twist_e, cx, cz)
        a_mat = torch.stack(
            [torch.stack([m00, m01], dim=-1), torch.stack([m10, m11], dim=-1)],
            dim=-2,
        )  # [B, ns, 2, 2]
        b_vec = torch.stack([b0, b1], dim=-1)  # [B, ns, 2]
        return {
            "A": a_mat,
            "b": b_vec,
            "upper_weights": up_prov(eta2),
            "lower_weights": lo_prov(eta2),
            "leading_edge_weight": le_prov(eta2),
            "te_thickness": te_prov(eta2),
        }

    shape = WingShape(sdf_fn, batch_size=batch_size, device=dev)
    shape.wing_span = span_t
    shape._sample_sections = sample_sections
    shape.wing_symmetric = symmetric
    shape.wing_root_frame = (
        (origin_f, e_chord_f, e_span_f, e_thick_f) if posed else None
    )
    return shape


def _cosine_nodes(n: int, device, dtype: torch.dtype) -> Tensor:
    """n + 1 cosine-clustered nodes on [0, 1] (clustered toward both ends)."""
    t = torch.linspace(0.0, 1.0, n + 1, device=device, dtype=dtype)
    return 0.5 * (1.0 - torch.cos(torch.pi * t))


def camber_grid(
    wing: Shape,
    n_span: int = 16,
    n_chord: int = 8,
    spacing: str = "cosine",
) -> Tensor:
    """Mean-camber panel grid for a trapezoidal_cst_wing, ready for solve_vlm.

    Samples the wing's mean-camber surface (the average of the upper and lower
    CST surfaces, which is the thin-airfoil reference a VLM lattices) at a
    span-by-chord grid of corner points.

    Axis convention. solve_vlm follows aerosandbox: x downstream, y out the
    span, z up, with corner index j = 0 the leading edge and j = n_chord the
    trailing edge. The wing SDF uses the opposite chord sign (leading edge at
    +x), so the returned grid is the wing mirrored in x; negate x to overlay it
    back onto the SDF mesh.

    Symmetric wings. A wing built with symmetric=True lattices the full mirrored
    span (y in [-span, +span], 2*n_span panels) so the solver sees both halves
    and captures their mutual induction. A posed wing (workplane / offset) has
    its grid lifted into that plane's world frame so the overlay sits on the
    posed SDF mesh; for an offset (no tilt) this is an exact span translation,
    so the VLM/lifting-line force reduction (alpha about the wing chord) is
    unchanged. A one-sided, un-posed wing returns the same grid as before.

    Args:
        wing: a Shape returned by trapezoidal_cst_wing or cst_wing (both expose
            a section sampler via wing_params / providers).
        n_span: spanwise panel count (n_span + 1 span stations, or 2*n_span + 1
            when the wing is symmetric).
        n_chord: chordwise panel count (the grid has n_chord + 1 stations).
        spacing: 'cosine' (clustered at root/tip and LE/TE) or 'linear'.

    Returns:
        [B, ns + 1, n_chord + 1, 3] corner grid in aerosandbox/VLM axes, where
        ns = n_span (one-sided) or 2*n_span (symmetric).
    """
    sample = getattr(wing, "_sample_sections", None)
    span = getattr(wing, "wing_span", None)
    if sample is None or span is None:
        raise ValueError(
            "camber_grid() requires a Shape built by trapezoidal_cst_wing or "
            "cst_wing (they expose the section placement via wing_params / span "
            "providers). Got a shape without wing_params."
        )
    symmetric = getattr(wing, "wing_symmetric", False)
    frame = getattr(wing, "wing_root_frame", None)

    device, dtype = span.device, span.dtype
    batch = span.shape[0]
    binom = _bernstein_coeffs(device, dtype)

    # Signed span stations (folded to [0, 1] for section sampling). Symmetric
    # wings span [-1, 1]; the absolute value drives the (mirror-symmetric) CST
    # sections while the signed value places the station in world y.
    eta_signed = _signed_span_nodes(n_span, spacing, symmetric, device, dtype)
    eta = eta_signed.abs()
    chord_frac = _half_span_nodes(n_chord, spacing, device, dtype)  # [nc1]
    ns1, nc1 = eta_signed.shape[0], n_chord + 1

    st = sample(eta)  # per-station affine + CST weights, [B, ns1, ...]
    w_up = st["upper_weights"]  # [B, ns1, 8]
    w_lo = st["lower_weights"]
    le_b = st["leading_edge_weight"]  # [B, ns1, 1]
    te_b = st["te_thickness"]

    # Mean-camber line at each (span station, chord station). The TE-thickness
    # term cancels in the average; the LE-modification term survives.
    a = chord_frac.view(1, 1, nc1).expand(batch, ns1, nc1)  # [B, ns1, nc1]
    y_up, _ = _evaluate_y(a, w_up.unsqueeze(-2), le_b, te_b, 1.0, binom)
    y_lo, _ = _evaluate_y(a, w_lo.unsqueeze(-2), le_b, te_b, -1.0, binom)
    h = 0.5 * (y_up + y_lo)  # camber [B, ns1, nc1]

    # Per-station section placement.
    mat = st["A"]  # [B, ns1, 2, 2]
    bvec = st["b"]  # [B, ns1, 2]
    m00 = mat[..., 0, 0].unsqueeze(-1)  # [B, ns1, 1]
    m01 = mat[..., 0, 1].unsqueeze(-1)
    m10 = mat[..., 1, 0].unsqueeze(-1)
    m11 = mat[..., 1, 1].unsqueeze(-1)
    b0 = bvec[..., 0].unsqueeze(-1)
    b1 = bvec[..., 1].unsqueeze(-1)

    # Section-local (x, z) = M @ (a, camber) + b, in the wing frame (LE at +x);
    # the signed span station gives the local y. ``chord_aero`` negates x for the
    # aerosandbox convention (x downstream).
    world_x = m00 * a + m01 * h + b0
    world_z = m10 * a + m11 * h + b1
    span_local = (eta_signed.view(1, ns1, 1) * span.view(batch, 1, 1)).expand(
        batch, ns1, nc1
    )
    chord_aero = -world_x

    if frame is None:
        # Un-posed: aerosandbox axes coincide with the canonical wing frame.
        return torch.stack([chord_aero, span_local, world_z], dim=-1)

    # Posed: lift the (chord_aero, span, thick) section coordinates into the
    # workplane/offset/root world frame. Reduces to the un-posed stack when the
    # frame is the global xz plane through the origin.
    #
    # The grid is assembled in aerosandbox axes (chord negated above); the
    # consumer maps it back to SDF/wing axes by negating global x (see
    # VLMResult.add_to_plotter). The negated chord coordinate along e_chord_f
    # already lives in that flipped convention, but ``origin_f`` is a world/SDF
    # point -- flip its x so a root with a chordwise component (e.g. a staggered
    # BWB section) lands on the SDF mesh after that negation, instead of at the
    # chord-mirrored station 2*root_x away. A no-op for the existing y/z-only
    # workplane and span-offset frames (origin_f.x == 0).
    origin_f, e_chord_f, e_span_f, e_thick_f = frame
    origin_aero = origin_f * origin_f.new_tensor([-1.0, 1.0, 1.0])
    return (
        origin_aero.view(batch, 1, 1, 3)
        + chord_aero.unsqueeze(-1) * e_chord_f.view(batch, 1, 1, 3)
        + span_local.unsqueeze(-1) * e_span_f.view(batch, 1, 1, 3)
        + world_z.unsqueeze(-1) * e_thick_f.view(batch, 1, 1, 3)
    )
