"""Fast CPU tests of CADProgram.feature_mesh on small box and blend scenes."""

from pathlib import Path

import pytest
import torch

from torchcad.mesh import MeshResult
from torchcad.program import CADProgram
from torchcad.sharp import FeatureMeshResult
from torchcad.sharp.mesh import check_topology

from .scenes import BOUNDS, blended, smooth, two_boxes_cut

RES = 32


def assert_consistent(result: FeatureMeshResult) -> None:
    """Faces are CSR slices of the result's triangles, curves are ordered chains, no unused nodes."""
    labels = result.labels[0]
    tri, points = result.faces[0], result.vertices[0]
    assert torch.equal(tri, labels.tri)
    n_faces = len(labels.face_names)
    offsets = labels.face_offsets
    assert len(offsets) == n_faces + 1 and int(offsets[-1]) == len(tri)
    assert int(offsets[0]) == 0  # every triangle has a face
    for f in range(n_faces):
        assert bool((labels.tri_face[offsets[f] : offsets[f + 1]] == f).all())
    assert len(labels.face_parent) == n_faces
    # curves: consecutive segments share a node, closed curves end where they start
    seg, coff = labels.seg, labels.curve_offsets
    k = len(coff) - 1
    assert int(coff[-1]) == len(seg) and len(labels.curve_faces) == k
    assert labels.curve_smooth is not None and len(labels.curve_smooth) == k
    for c in range(k):
        chain = seg[coff[c] : coff[c + 1]]
        assert bool((chain[1:, 0] == chain[:-1, 1]).all())
        assert bool(labels.curve_closed[c]) == bool(chain[0, 0] == chain[-1, 1])
    # the mesh: no unused nodes, closed and manifold
    topo = check_topology(len(points), tri, seg)
    assert topo["unused"] == 0 and topo["open"] == 0 and topo["nonmanifold"] == 0
    assert len(labels.node_kind) == len(points)


@pytest.mark.parametrize("make", [two_boxes_cut, blended])
def test_feature_mesh_labels(make) -> None:
    result = make().feature_mesh(resolution=RES)
    assert isinstance(result, FeatureMeshResult) and isinstance(result, MeshResult)
    assert result.batch_size == 1 and result.backend == "sharp"
    assert_consistent(result)


def test_blend_sub_faces_have_parent() -> None:
    labels = blended().feature_mesh(resolution=RES).labels[0]
    sub = [i for i, name in enumerate(labels.face_names) if "|" in name]
    assert sub and all(int(labels.face_parent[i]) >= 0 for i in sub)
    assert labels.face_names[int(labels.face_parent[sub[0]])] == "body"
    assert bool(
        labels.curve_smooth.any()
    )  # the blend's boundary curves are tangent seams


def test_exp_blend_labels() -> None:
    """An exp blend meshes like a cubic one: child faces, and the strip split into sub-faces."""
    result = smooth("blend_union").feature_mesh(resolution=RES)
    assert_consistent(result)
    labels = result.labels[0]
    used = {labels.face_names[i] for i in labels.tri_face.unique().tolist()}
    assert any("|" in name for name in used)  # strip sub-faces
    assert any(name.startswith("body/block/") for name in used)  # child faces
    sub = [i for i, name in enumerate(labels.face_names) if "|" in name]
    assert all(labels.face_names[int(labels.face_parent[i])] == "body" for i in sub)


@pytest.mark.slow
def test_stingray_meshes() -> None:
    """stingray_uav (blend_union kind exp, k 45) meshes without error."""
    path = Path(__file__).parents[2] / "tests/programs/aero/yaml/stingray_uav.yaml"
    result = CADProgram.load_from_yaml(str(path)).feature_mesh(resolution=64)
    assert len(result["aircraft"].faces[0]) > 0


def test_getitem_keeps_labels() -> None:
    result = two_boxes_cut().feature_mesh(resolution=RES)
    one = result[0]
    assert isinstance(one, FeatureMeshResult)
    assert one.labels[0] is result.labels[0]
    assert torch.equal(one.faces[0], result.faces[0])


def test_multi_body_returns_dict() -> None:
    shapes = {
        "a": {"type": "box", "size": [0.8, 0.8, 0.8], "center": [-0.6, 0, 0]},
        "b": {"type": "box", "size": [0.6, 0.6, 0.6], "center": [0.7, 0, 0]},
    }
    prog = CADProgram(
        {"bounds": BOUNDS, "params": {}, "shapes": shapes, "output": ["a", "b"]}, {}
    )
    out = prog.feature_mesh(resolution=16)
    assert set(out) == {"a", "b"}
    for result in out.values():
        assert_consistent(result)
        assert (
            len(result.labels[0].face_names) == 6 and len(result.labels[0].corners) == 8
        )


def test_settings_by_name() -> None:
    prog = two_boxes_cut()
    with pytest.raises(ValueError, match="Unknown feature_mesh settings"):
        prog.feature_mesh(resolution=RES, split_round=2)
    finer = prog.feature_mesh(resolution=RES, edge_long=0.5)
    assert len(finer.faces[0]) > len(prog.feature_mesh(resolution=RES).faces[0])


def test_spacing() -> None:
    result = two_boxes_cut().feature_mesh(spacing=3.0 / RES)
    assert_consistent(result)


def test_smooth_body_without_curves() -> None:
    """A body with one face and no edges (a sphere, a bezier_surface shell) meshes with empty curve labels."""
    prog = CADProgram(
        {
            "bounds": BOUNDS,
            "params": {},
            "shapes": {"body": {"type": "sphere", "radius": 0.7, "center": [0, 0, 0]}},
            "output": "body",
        },
        {},
    )
    result = prog.feature_mesh(resolution=RES)
    labels = result.labels[0]
    assert len(labels.face_names) == 1 and len(labels.curve_faces) == 0
    assert len(labels.corners) == 0 and len(labels.curve_smooth) == 0
    assert_consistent(result)


def test_body_named_unlike_its_shape() -> None:
    """output {motor: motor_mount}: the body's faces are found under the shape's path, not the body's name."""
    prog = CADProgram(
        {
            "bounds": BOUNDS,
            "params": {},
            "shapes": {
                "box": {"type": "box", "size": [0.6, 0.6, 0.6], "center": [-0.6, 0, 0]},
                "motor": {"type": "sphere", "radius": 0.4, "center": [0, 0, 0]},
                "motor_mount": {
                    "type": "translate",
                    "shape": "motor",
                    "offset": [0.6, 0, 0],
                },
            },
            "output": {"box": "box", "motor": "motor_mount"},
        },
        {},
    )
    result = prog.feature_mesh(resolution=RES)
    assert result["motor"].labels[0].face_names == ["motor_mount/motor"]
    assert len(result["box"].labels[0].face_names) == 6
    assert_consistent(result["motor"])


def loft_program(two_profiles: bool) -> CADProgram:
    """A twisted, tapered, offset loft of a rectangle to itself, or to a circle."""
    shapes = {
        "profile": {
            "type": "rectangle",
            "size": [1.6, 1.0],
            "center": [0, 0],
            "plane": "xy",
        },
        "body": {
            "type": "loft",
            "shape_start": "profile",
            "shape_end": "disk" if two_profiles else "profile",
            "axis": "z",
            "min": -0.6,
            "max": 0.6,
            "pos_end": [0.2, 0.0],
            "scale_end": [0.6, 0.8],
            "rotation_end": 30,
        },
    }
    if two_profiles:
        shapes["disk"] = {
            "type": "circle",
            "radius": 0.4,
            "center": [0, 0],
            "plane": "xy",
        }
    return CADProgram(
        {"bounds": BOUNDS, "params": {}, "shapes": shapes, "output": "body"}, {}
    )


def test_loft_one_profile_has_caps() -> None:
    """A loft of one profile: its 4 sides and the start and end caps are faces."""
    result = loft_program(two_profiles=False).feature_mesh(resolution=RES)
    names = sorted(n.split("/")[-1] for n in result.labels[0].face_names)
    assert names == ["back", "end", "front", "left", "right", "start"]
    assert_consistent(result)


def test_plain_cst_wing_meshes() -> None:
    """A CST wing alone has no select or blend rows: the per-design row tables are empty."""
    prog = CADProgram.load_from_yaml(
        "tests/programs/aero/yaml/trapezoidal_cst_wing.yaml"
    )
    result = prog.feature_mesh(resolution=24)
    assert isinstance(result, FeatureMeshResult)
    assert result.faces[0].shape[0] > 0


PROFILES: dict[str, dict] = {  # 2D profiles in the xy plane, for two-profile lofts
    "wide": {"type": "rectangle", "size": [1.6, 0.8], "center": [0, 0], "plane": "xy"},
    "small": {"type": "rectangle", "size": [1.2, 0.4], "center": [0, 0], "plane": "xy"},
    "tall": {"type": "rectangle", "size": [0.8, 1.6], "center": [0, 0], "plane": "xy"},
    "disk": {"type": "circle", "radius": 0.6, "center": [0, 0], "plane": "xy"},
    "dot": {"type": "circle", "radius": 0.4, "center": [0, 0], "plane": "xy"},
    "square": {
        "type": "rectangle",
        "size": [1.0, 1.0],
        "center": [0, 0],
        "plane": "xy",
    },
}


def two_profile_loft(start: str, end: str) -> CADProgram:
    """A loft between two different profiles along z."""
    shapes: dict[str, dict] = {name: dict(PROFILES[name]) for name in (start, end)}
    shapes["body"] = {
        "type": "loft",
        "shape_start": start,
        "shape_end": end,
        "axis": "z",
        "min": -0.6,
        "max": 0.6,
    }
    config = {"bounds": BOUNDS, "params": {}, "shapes": shapes, "output": "body"}
    return CADProgram(config, {})


def side_faces(result: FeatureMeshResult, design: int = 0) -> dict[str, int]:
    """Triangles per loft side face that has any: (start face, end face) -> count."""
    labels = result.labels[design]
    count = torch.bincount(labels.tri_face, minlength=len(labels.face_names))
    out = {}
    for name, n in zip(labels.face_names, count.tolist()):
        if "|" in name and n:
            _, start, end = name.split("|")
            out[f"{start}|{end}"] = n
    return out


@pytest.mark.parametrize(
    "start, end, pairs",
    [
        # same half-size difference: the corner creases coincide (else a thin band face per corner)
        ("wide", "small", {"right|right", "left|left", "back|back", "front|front"}),
        ("disk", "square", {"disk|right", "disk|left", "disk|back", "disk|front"}),
        ("disk", "dot", {"disk|dot"}),
    ],
)
def test_loft_two_profiles_pairs(start: str, end: str, pairs: set[str]) -> None:
    """The side faces are the face pairs that occur; the caps stay start and end."""
    result = two_profile_loft(start, end).feature_mesh(resolution=RES)
    assert set(side_faces(result)) == pairs
    names = result.labels[0].face_names
    assert "body/start" in names and "body/end" in names
    assert_consistent(result)


def test_loft_two_profiles_turned_rectangle() -> None:
    """2x1 -> 1x2: every start edge meets the end edges next to it, plus its own (8 side faces)."""
    result = two_profile_loft("wide", "tall").feature_mesh(resolution=RES)
    pairs = set(side_faces(result))
    assert len(pairs) == 8
    assert {"back|back", "front|front", "right|right", "left|left"} <= pairs
    assert_consistent(result)


def test_loft_two_airfoils() -> None:
    """Two CST airfoils of one trailing edge thickness: upper, lower and te pair with themselves."""

    def airfoil(scale: float) -> dict:
        return {
            "type": "cst_airfoil_2d",
            "upper_weights": [scale * (0.17 - 0.01 * k) for k in range(8)],
            "lower_weights": [-scale * (0.12 - 0.01 * k) for k in range(8)],
            "leading_edge_weight": 0.05,
            "te_thickness": 0.12,
            "center": [0.0, 0.0],
            "plane": "xz",
        }

    shapes = {
        "root": airfoil(1.0),
        "tip": airfoil(0.6),
        "wing": {
            "type": "loft",
            "shape_start": "root",
            "shape_end": "tip",
            "axis": "y",
            "min": -0.5,
            "max": 0.5,
        },
    }
    prog = CADProgram(
        {"bounds": BOUNDS, "params": {}, "shapes": shapes, "output": "wing"}, {}
    )
    result = prog.feature_mesh(resolution=48)  # te is about one cell thick at 32
    assert set(side_faces(result)) == {"upper|upper", "lower|lower", "te|te"}
    assert_consistent(result)
