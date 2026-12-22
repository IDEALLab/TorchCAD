"""Fast CPU tests of torchcad.sharp.faces and torchcad.sharp.extract on small box scenes."""

import pytest
import torch

from torchcad.sharp.extract import extract
from torchcad.sharp.faces import build_faces, margins, pair_row, tap_values
from torchcad.stdlib.operations.blend_union import EXP_TOL

from .scenes import blended, smooth, steps, two_boxes_cut


def test_faces_and_sign() -> None:
    faces = build_faces(two_boxes_cut(), None)
    assert faces.count == 18
    assert faces.display[4] == "body/u/a/top"
    assert (
        faces.sign.tolist() == [1.0] * 12 + [-1.0] * 6
    )  # the cut box's faces point into it
    assert not faces.related[4, 10] and faces.related[4, 4]


def test_blend_sub_faces() -> None:
    prog = blended()
    faces = build_faces(prog, None)
    blend = faces.display.index("body")
    subs = [i for i, s in enumerate(faces.subs) if s[0] == blend]
    assert len(subs) == 36  # 6 block faces x 6 plate faces
    assert faces.display[subs[0]] == "body|right|right"
    assert faces.related[blend, subs[0]] and faces.related[subs[0], subs[1]]
    x = torch.tensor([[0.0, 0.0, 0.0], [0.4, 0.0, 0.3]], dtype=torch.float64)
    design = torch.zeros(len(x), dtype=torch.long)
    m = margins(prog, faces, x, tap_values(prog, faces, x, design), design)
    assert (
        torch.isinf(m[blend]).all() and (m[blend] > 0).all()
    )  # the blend owns nothing itself
    # two sub-faces of one blend: the crease row of the face they differ in; both differ: a crossing, no row
    a, b, c = faces.subs[subs[0]], faces.subs[subs[1]], faces.subs[subs[7]]
    assert a[1] == b[1] and a[2] != b[2] and pair_row(faces, subs[0], subs[1]) >= 0
    assert a[1] != c[1] and a[2] != c[2] and pair_row(faces, subs[0], subs[7]) == -1


def test_exp_blend_margins() -> None:
    """An exp blend as a cubic one of radius ln(1/EXP_TOL)/k: a plain face owns only where the body is its own field
    within EXP_TOL/k, and the strip's sub-faces own the rest."""
    k = 40.0
    prog = smooth("blend_union", k)
    faces = build_faces(prog, None)
    assert faces.display[0] == "body"  # the strip
    subs = [f for f in range(faces.count) if faces.subs[f][0] == 0]
    plain = [f for f in range(1, faces.count) if faces.subs[f][0] < 0]
    assert (
        len(subs) == 6 and len(plain) == 7
    )  # the block's faces x the ball; the block's 6 and the ball
    seed = torch.Generator().manual_seed(0)
    x = torch.rand(4000, 3, dtype=torch.float64, generator=seed) * 1.6 - 0.8
    design = torch.zeros(len(x), dtype=torch.int64)
    values = tap_values(prog, faces, x, design)
    m = margins(prog, faces, x, values, design)
    field = prog.get_shape()(x[None])[0]
    for f in plain:  # where a plain face owns, the body is its field (inside: the exact box is its max of slabs)
        own = (m[f] < 0) & (field < 0)
        error = field[own] - faces.sign[f] * values[f, own]
        assert (error.abs() <= EXP_TOL / k).all()
    assert ((m[plain] < 0) & (field < 0)).any(1).sum() >= 2 and (m[subs] < 0).any()


@pytest.mark.parametrize("kind", ["smooth_intersection", "smooth_difference"])
def test_smooth_max_ops_raise(kind: str) -> None:
    with pytest.raises(
        NotImplementedError, match=f"does not support {kind}.*prog.mesh"
    ):
        build_faces(smooth(kind), None)


def test_extract_boxes() -> None:
    prog = two_boxes_cut()
    r = extract(prog, None, 16)
    assert r.cell == 3.0 / 16
    assert len(r.corner_points.point) > 0
    assert not r.edge_points.flags["not converged"].any()
    # "not owned" only near the corners of the cut and where the coplanar seams meet a third face
    assert r.edge_points.flags["not owned"].float().mean() < 0.05
    # every edge point lies on two faces of the boxes: two coordinates at a face plane (x = 0.5: the seams where
    # a's coplanar faces end)
    p = r.edge_points.point
    planes = torch.tensor(
        [
            [-0.5, 1.1, -0.7, -0.3, 0.5],
            [-0.5, 0.5, -0.2, 0.2, 0.2],
            [-0.5, 0.5, 0.3, 0.3, 0.3],
        ],
        dtype=p.dtype,
    )
    on = ((p[:, :, None] - planes[None]).abs() < 1e-6).any(
        -1
    )  # the cut box: float32 constants
    assert (on.sum(1) >= 2).all()
    # the unit outward normals of the two faces
    n = r.edge_points.normal
    assert torch.allclose(n.norm(dim=-1), torch.ones_like(n[..., 0]))
    # the coplanar tops of a and b keep their own labels: a's top (first in face order) owns where they overlap,
    # b's top the rest. Their seam is where a's top ends (x = 0.5): a smooth edge, no crease
    w = r.edge_points.which[:, :2].sort(1).values
    seam = (w[:, 0] == 4) & (w[:, 1] == 10)
    assert seam.any() and r.edge_points.smooth[seam].all()
    assert (p[seam, 0] - 0.5).abs().max() < 1e-9
    assert (r.owner == 4).any() and (r.owner == 10).any()


def test_extract_coplanar_steps() -> None:
    """Coplanar faces of three steps keep their own labels. The seam where a lower step's face ends lies at its
    top (z = 0.1, 0.3) and is smooth."""
    r = extract(steps(), None, 32)
    names = r.slots.faces[0].display
    owned = {names[f] for f in r.owner.unique().tolist() if f >= 0}
    for side in ["right", "front", "back"]:
        assert {f"body/step_{k}/{side}" for k in (1, 2, 3)} <= owned
    w, p = r.edge_points.which, r.edge_points.point
    step = (
        [names[f].split("/")[1] for f in w[:, 0].tolist()],
        [names[f].split("/")[1] for f in w[:, 1].tolist()],
    )
    face_side = (
        [names[f].split("/")[-1] for f in w[:, 0].tolist()],
        [names[f].split("/")[-1] for f in w[:, 1].tolist()],
    )
    seam = torch.tensor(
        [s0 != s1 and f0 == f1 for s0, s1, f0, f1 in zip(*step, *face_side)]
    )
    assert seam.sum() > 20 and r.edge_points.smooth[seam].all()
    top = torch.tensor([0.1 if s == "step_1" else 0.3 for s in step[0]], dtype=p.dtype)
    assert ((p[:, 2] - top).abs()[seam] < 1e-6).all()  # float32 constants
