"""Face fields through compiled kernels (torchcad.constraints.compiled) vs the eager walk, CUDA, float64.

Values and the plain field's point gradients are bitwise equal. Gradients that sum several taps' slopes (the margin's
point gradient) or rows (param gradients, torch_ops) add in another order, so they match to 1e-13 relative. Rows of whole scenes are bitwise equal, their Jacobians match to 1e-12 relative.
Fallback: off CUDA, with TORCHCAD_BACKEND=eager, and for a root that does not compile, faces walk eager.
"""

import copy
import warnings
from typing import Any

import pytest
import torch
from torch import Tensor

from tests.constraints import scenes
from torchcad.constraints import compiled
from torchcad.constraints import face as F
from torchcad.program import CADProgram

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

BLEND = {  # two boxes joined by a cubic blend, posed: faces below a blend node
    "bounds": {
        "x": [-2, 2],
        "y": [-2, 2],
        "z": [-2, 2],
        "resolution": 32,
        "batch_size": 1,
    },
    "params": {"w": 0.8, "k": 0.15, "rz": 10.0},
    "shapes": {
        "lower": {"type": "box", "size": [1.6, 1.2, "$w"], "center": [0, 0, 0]},
        "upper": {"type": "box", "size": [0.6, 0.5, 0.6], "center": [0.2, 0.1, 0.5]},
        "joined": {
            "type": "blend_union",
            "kind": "cubic",
            "shapes": ["lower", "upper"],
            "radius": "$k",
        },
        "turned": {
            "type": "rotate",
            "shape": "joined",
            "rotation_vector": [0, 0, "$rz"],
        },
    },
    "output": "turned",
}

CST = {  # a CST wing: its section search runs in the points' float type
    "bounds": {
        "x": [-3.5, 1.0],
        "y": [-0.5, 6.5],
        "z": [-1.0, 2.5],
        "resolution": 32,
        "batch_size": 1,
    },
    "params": {"taper": 0.65},
    "shapes": {
        "airfoil": {
            "type": "cst_airfoil_2d",
            "upper_weights": [0.15, 0.4, 0.3, 0.15, 0.14, 0.13, 0.12, 0.10],
            "lower_weights": [-0.12, -0.14, -0.12, -0.10, -0.10, -0.09, -0.08, -0.07],
            "leading_edge_weight": 0.05,
            "te_thickness": 0.03,
            "center": [0.0, 0.0],
            "plane": "xz",
        },
        "wing_shape": {
            "type": "cst_wing",
            "airfoil": "airfoil",
            "span": 6.0,
            "chord": "1.5 * (1 - eta*$taper)",
            "centerline_x": "-1 - sin(eta*180)",
            "centerline_z": "1.2 * eta^4",
            "twist": "3.0 * eta",
        },
        "wing": {"type": "translate", "shape": "wing_shape", "offset": [0, 0, 0]},
        "strut": {
            "type": "extrude",
            "shape": "airfoil",
            "axis": "y",
            "min": -0.3,
            "max": 0.3,
        },
    },
    "output": ["wing", "strut"],
}

FACES = [  # (config, face reference): one per face kind and node kind
    ("two_boxes", "box_a/top"),  # box, flat
    ("key_slot", "cutter/bottom"),  # a cut face (difference)
    ("axial_zoo", "can_body/can_disk"),  # extrude of a circle, axial
    ("axial_zoo", "cone_tilted/cone_profile/right"),  # revolve, axial
    ("axial_zoo", "torus_ring"),  # revolve of a circle
    ("freeform", "ball_shape"),  # sphere
    ("freeform", "pod_shape/pod_bottom"),  # Bezier surface
    ("blend", "lower/top"),  # below a blend node
    ("blend", "joined"),  # the blend strip
    ("cst", "wing_shape/upper"),  # CST wing skin, freeform
    ("cst", "strut/airfoil/upper"),  # extruded airfoil edge, freeform
]


# eager builds the rotate of a literal angle (cone_tilted, axis y, 20 deg) in float32, the compiled trace in float64:
# their fields differ by up to 1e-8
FLOAT32_EAGER = {"cone_tilted/cone_profile/right"}


def config_of(name: str) -> dict:
    return (
        copy.deepcopy({"blend": BLEND, "cst": CST}[name])
        if name in ("blend", "cst")
        else scenes.load(name)
    )


def cuda_program(config: dict, batch: int = 1) -> tuple[CADProgram, dict]:
    config = copy.deepcopy(config)
    config["bounds"]["batch_size"] = batch
    params = {
        name: value.detach().cuda().requires_grad_(True)
        for name, value in scenes.params(config, {}, batch).items()
    }
    return CADProgram(config, params, device="cuda"), params


@pytest.fixture
def eager_faces(monkeypatch):
    """A switch: eager_faces(True) makes the face code walk eager, (False) compiled."""

    real = compiled.wanted

    def switch(eager: bool) -> None:
        monkeypatch.setattr(
            compiled, "wanted", (lambda local: False) if eager else real
        )

    return switch


def field_calls(f: F.Face, x: Tensor, seeds: Tensor, grid: Tensor) -> dict[str, Any]:
    """The face's fields at its seeds and on the grid, with their point and param gradients (first and second
    order). x: the param tensors."""
    out: dict[str, Any] = {}
    _, paths = f.table()
    _, values = f.record(seeds)
    for p in paths:
        out[f"record {p}"] = values[p].detach()
    with torch.no_grad():
        out["plain grid"] = f.plain_local(grid[None])
    points = (
        seeds.detach()
        .expand(out[f"record {paths[0]}"].shape + (3,))
        .requires_grad_(True)
    )
    margin = f.margin_local(points)
    finite = torch.isfinite(margin)
    out["margin"] = margin.detach()
    if margin.requires_grad and finite.any():
        (out["margin point grad"],) = torch.autograd.grad(margin[finite].sum(), points)
    value = f.plain_local(points)
    (out["plain point grad"],) = torch.autograd.grad(
        value.sum(), points, create_graph=True
    )
    out["plain param grad"] = torch.autograd.grad(
        value.sum(), x, retain_graph=True, allow_unused=True
    )
    gradient = out["plain point grad"]
    normal = gradient / gradient.norm(dim=-1, keepdim=True)
    direction = torch.tensor([0.3, -0.5, 0.8], device=normal.device, dtype=normal.dtype)
    out["normal param grad"] = (  # a plane's normal may not depend on any param
        torch.autograd.grad((normal * direction).sum(), x, allow_unused=True)
        if normal.requires_grad
        else (None,) * len(x)
    )
    out["plain point grad"] = gradient.detach()
    return out


def relative(a: Tensor, b: Tensor) -> float:
    return float((a - b).abs().max() / b.abs().max().clamp(min=1e-300))


@needs_cuda
@pytest.mark.parametrize("scene,ref", FACES)
def test_face_fields(scene, ref, eager_faces):
    prog, params = cuda_program(config_of(scene))
    x = list(params.values())
    eager_faces(True)
    with F.face_cache():
        f = F.face(prog, ref)
        seeds = (F.plane_seeds(f) if f.kind == "flat" else F.exposed_seeds(f)).detach()
    grid = F.seed_grid(f.bounds, "cuda")
    got = {}
    for mode in ("eager", "compiled"):
        eager_faces(mode == "eager")
        with F.face_cache():
            got[mode] = field_calls(F.face(prog, ref), x, seeds, grid)
    for key, ref_value in got["eager"].items():
        value = got["compiled"][key]
        if ref in FLOAT32_EAGER:
            for a, b in (
                zip(value, ref_value) if "param grad" in key else [(value, ref_value)]
            ):
                if (
                    b is not None
                ):  # 1e-8 of a unit field, at seeds where eager is exactly 0
                    error = (a - b).abs().max() / b.abs().max().clamp(min=1.0)
                    assert error <= 1e-7, (key, error)
        elif key == "margin point grad":
            assert relative(value, ref_value) <= 1e-13, (
                key,
                relative(value, ref_value),
            )
        elif "param grad" in key:
            for a, b in zip(value, ref_value):
                if b is None:
                    assert a is None or not a.any(), key
                    continue
                assert relative(a, b) <= 1e-13, (key, relative(a, b))
        else:
            assert torch.equal(value, ref_value), (key, (value - ref_value).abs().max())


def rows_and_jacobian(prog: CADProgram, params: dict) -> tuple[Tensor, Tensor]:
    """Every row (B, R) and its Jacobian in every param (B, R, P), one batched backward."""
    residuals = prog.evaluate_constraints()
    r = torch.cat(
        [
            torch.cat([res.equalities, res.inequalities], dim=-1)
            for res in residuals.values()
        ],
        dim=-1,
    )
    x = list(params.values())
    R = r.shape[-1]
    basis = (
        torch.eye(R, dtype=r.dtype, device=r.device)
        .reshape(R, 1, R)
        .expand(R, *r.shape)
    )
    grads = torch.autograd.grad(r, x, basis, allow_unused=True, is_grads_batched=True)
    columns = [
        torch.zeros(R, *v.shape, dtype=r.dtype, device=r.device) if g is None else g
        for g, v in zip(grads, x)
    ]
    return r.detach(), torch.cat(columns, dim=-1).movedim(0, -2)


def check_rows(config: dict, batch: int, eager_faces, exact: bool = True) -> None:
    """Rows bitwise and Jacobians to 1e-12 relative. Not exact: within the lab parity's 1e-7 (test_lab_parity), for
    scenes whose eager trees build literal values in float32 (FLOAT32_EAGER)."""
    got = {}
    for mode in ("eager", "compiled"):
        eager_faces(mode == "eager")
        prog, params = cuda_program(config, batch)
        got[mode] = rows_and_jacobian(prog, params)
    (r, J), (r_ref, J_ref) = got["compiled"], got["eager"]
    if exact:
        assert torch.equal(r, r_ref), (r - r_ref).abs().max()
        assert relative(J, J_ref) <= 1e-12, relative(J, J_ref)
    else:
        assert (r - r_ref).abs().max() <= 1e-7, (r - r_ref).abs().max()
        assert relative(J, J_ref) <= 1e-6, relative(J, J_ref)


SCENES = {
    name: config
    for name, config, changes, batch in scenes.scenes()
    if not changes and batch == 1
}


@needs_cuda
@pytest.mark.parametrize(
    "name,batch", [("lidar_module", 1), ("lidar_module", 4), ("assembly_demo", 4)]
)
def test_lidar_and_assembly_rows(name, batch, eager_faces):
    check_rows(scenes.load(name), batch, eager_faces)


@needs_cuda
@pytest.mark.parametrize(
    "name", ["shape_freeform", "shape_two_boxes", "demo_key_in_slot"]
)
def test_scene_rows(name, eager_faces):
    check_rows(SCENES[name], 1, eager_faces)


@needs_cuda
@pytest.mark.slow
@pytest.mark.parametrize(
    "name",
    [
        pytest.param(
            name,
            marks=pytest.mark.xfail(
                strict=True,
                reason="eager turns the partial revolve's end by 90 deg in float32 (normal off an axis by 4e-8); "
                "Touch's tangent frame then picks another axis than the float64 compiled normal",
            ),
        )
        if name == "shape_elbow_pipe"
        else name
        for name in sorted(SCENES)
    ],
)
def test_every_scene_rows(name, eager_faces):
    check_rows(SCENES[name], 1, eager_faces, exact=False)


def test_cpu_walks_eager(monkeypatch):
    """On the CPU the face code never reaches the compiled kernels, even with TORCHCAD_BACKEND=compiled."""

    def fail(*args):
        raise AssertionError("compiled face fields on the CPU")

    monkeypatch.setattr(compiled, "tap_values", fail)
    monkeypatch.setenv("TORCHCAD_BACKEND", "compiled")
    config, params = scenes.scene("shape_two_boxes")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        CADProgram(config, params).evaluate_constraints()


@needs_cuda
def test_backend_env_eager(monkeypatch):
    """TORCHCAD_BACKEND=eager: faces walk eager on CUDA too."""

    def fail(*args):
        raise AssertionError("compiled face fields with TORCHCAD_BACKEND=eager")

    monkeypatch.setattr(compiled, "tap_values", fail)
    monkeypatch.setenv("TORCHCAD_BACKEND", "eager")
    prog, _ = cuda_program(SCENES["shape_two_boxes"])
    prog.evaluate_constraints()


class _Broken(compiled.Root):
    def __init__(self, *args):
        raise NotImplementedError("no lowering rule (test)")


@needs_cuda
def test_root_that_does_not_compile(monkeypatch, eager_faces):
    """A root that does not compile: its faces walk eager with a warning, or a strict program raises."""
    config = SCENES["shape_two_boxes"]
    eager_faces(True)
    prog, params = cuda_program(config)
    want = rows_and_jacobian(prog, params)[0]
    eager_faces(False)
    monkeypatch.setattr(compiled, "Root", _Broken)
    prog, params = cuda_program(config)
    with pytest.warns(UserWarning, match="no lowering rule"):
        got = rows_and_jacobian(prog, params)[0]
    assert torch.equal(got, want)
    prog, params = cuda_program(config)
    prog._strict = True
    with pytest.raises(RuntimeError, match="strict"):
        prog.evaluate_constraints()
