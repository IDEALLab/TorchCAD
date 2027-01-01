"""The numbers in the fillet PR: speed of sharp against fillet, and gradient errors. Temporary, remove before the merge.

usage: python scripts/tmp_fillet_checks.py [speed] [gradients] [accuracy]     (all if none is given)

speed runs on CUDA. gradients and accuracy run on the CPU in float64.
"""

import statistics
import sys
import tempfile
import time

import torch
import yaml
from torch import Tensor

from torchcad.program import CADProgram

BOUNDS = {
    "x": [-1.4, 1.4],
    "y": [-1.4, 1.4],
    "z": [-1.4, 1.4],
    "resolution": 128,
    "batch_size": 1,
}
PLATE = {"type": "box", "size": [2.4, 1.6, 0.4]}
BOX_EDGES = [
    [f"b/{a}", f"b/{b}"]
    for a, b in [("top", "left"), ("top", "right"), ("top", "front"), ("top", "back")]
    + [("bottom", "left"), ("bottom", "right"), ("bottom", "front"), ("bottom", "back")]
    + [("left", "front"), ("left", "back"), ("right", "front"), ("right", "back")]
]
PLATE_EDGES = [
    [f"plate/{a}", f"plate/{b}"] for a in ("left", "right") for b in ("front", "back")
]

# name -> (shapes without the fillet, the shape to fillet, edges)
SCENES = {
    "Box, 1 edge": (
        {"b": {"type": "box", "size": [1.0, 1.0, 1.0]}},
        "b",
        [["b/top", "b/right"]],
    ),
    "Box, 12 edges": ({"b": {"type": "box", "size": [1.0, 1.0, 1.0]}}, "b", BOX_EDGES),
    "Bracket, 5 edges": (
        {
            "plate": PLATE,
            "boss_circle": {
                "type": "circle",
                "radius": 0.5,
                "center": [0.35, 0.0],
                "plane": "xy",
            },
            "boss": {
                "type": "extrude",
                "shape": "boss_circle",
                "axis": "z",
                "min": -0.1,
                "max": 0.6,
            },
            "bracket": {"type": "union", "shapes": ["plate", "boss"]},
        },
        "bracket",
        [["plate/top", "boss_circle"]] + PLATE_EDGES,
    ),
    "Hole rim": (
        {
            "plate": PLATE,
            "hole_circle": {
                "type": "circle",
                "radius": 0.4,
                "center": [0.0, 0.0],
                "plane": "xy",
            },
            "hole": {
                "type": "extrude",
                "shape": "hole_circle",
                "axis": "z",
                "min": -1.0,
                "max": 1.0,
            },
            "cut": {"type": "difference", "shapes": ["plate", "hole"]},
        },
        "cut",
        [["plate/top", "hole_circle"]],
    ),
}

TILTED_HOLE = {
    "name": "tilted_hole",
    "bounds": {
        "x": [-1.2, 1.2],
        "y": [-1.2, 1.2],
        "z": [-1.2, 1.2],
        "resolution": 64,
        "batch_size": 1,
    },
    "params": {"r": 0.1, "tilt": 30.0, "hole": 0.3},
    "shapes": {
        "plate": {"type": "box", "size": [1.6, 1.4, 0.4], "center": [0, 0, -0.2]},
        "c_circle": {
            "type": "circle",
            "radius": "$hole",
            "center": [0, 0],
            "plane": "xy",
        },
        "c": {
            "type": "extrude",
            "shape": "c_circle",
            "axis": "z",
            "min": -1.5,
            "max": 1.5,
        },
        "tilted": {"type": "rotate", "shape": "c", "axis": "x", "angle": "$tilt"},
        "sharp": {"type": "difference", "shapes": ["plate", "tilted"]},
        "rounded": {
            "type": "fillet",
            "shape": "sharp",
            "edges": [["plate/top", "c_circle"]],
            "radius": "$r",
        },
    },
    "output": "rounded",
}


def load(config: dict, device: str) -> CADProgram:
    with tempfile.NamedTemporaryFile("w", suffix=".yaml") as f:
        yaml.safe_dump(config, f)
        f.flush()
        return CADProgram.load_from_yaml(f.name, device=device)


def scene(name: str, round_edges: bool) -> dict:
    shapes, target, edges = SCENES[name]
    if not round_edges:
        return {"name": "sharp", "bounds": BOUNDS, "shapes": shapes, "output": target}
    fillet = {"type": "fillet", "shape": target, "edges": edges, "radius": "$r"}
    return {
        "name": "round",
        "bounds": BOUNDS,
        "params": {"r": 0.1},
        "shapes": {**shapes, "f": fillet},
        "output": "f",
    }


# ---- speed ----


def median_ms(call, calls: int, warm: int = 2) -> float:
    times = []
    for _ in range(warm + calls):
        torch.cuda.synchronize()
        start = time.perf_counter()
        call()
        torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1e3)
    return statistics.median(times[warm:])


def timings(prog: CADProgram, points: Tensor) -> list[float]:
    """compiled, 8M points [ms], prog.mesh at 512 [ms], feature_mesh at 512 [s]."""
    prog.compile(strict=True)
    with torch.no_grad():
        compiled = median_ms(lambda: prog(points), 50, 50)
        mesh = median_ms(lambda: prog.mesh(resolution=512), 5)
        feature = median_ms(lambda: prog.feature_mesh(resolution=512), 3, 1) / 1e3
    return [compiled, mesh, feature]


def speed() -> None:
    print(torch.cuda.get_device_name(0))
    points = ((2 * torch.rand(8_000_000, 3) - 1) * 1.3).cuda()
    measures = [
        "compiled, 8M points [ms]",
        "prog.mesh at 512 [ms]",
        "feature_mesh at 512 [s]",
    ]
    print(f"{'scene':18s} {'measure':24s} {'sharp':>9s} {'fillet':>9s}")
    for name in SCENES:
        sharp = timings(load(scene(name, False), "cuda"), points)
        round_ = timings(load(scene(name, True), "cuda"), points)
        for measure, a, b in zip(measures, sharp, round_):
            print(f"{name:18s} {measure:24s} {a:9.2f} {b:9.2f}")


# ---- gradients ----

NAMES = ["r", "tilt", "hole"]
START = TILTED_HOLE["params"]


def hole_program(
    values: dict, dtype=torch.float64, grad: bool = False, config: dict = TILTED_HOLE
) -> tuple[CADProgram, dict]:
    params = {
        n: torch.tensor([[values[n]]], dtype=dtype).requires_grad_(grad) for n in NAMES
    }
    return load(config, "cpu").with_params(**params), params


def field(values: dict, points: Tensor, config: dict = TILTED_HOLE) -> Tensor:
    program = hole_program(values, config=config)[0]
    return program(points[None], backend="eager").reshape(-1)


def central_difference(name: str, points: Tensor) -> Tensor:
    """d field / d param at the points."""
    h = 1e-5 if name == "tilt" else 1e-6
    with torch.no_grad():
        return (
            field({**START, name: START[name] + h}, points)
            - field({**START, name: START[name] - h}, points)
        ) / (2 * h)


def field_gradients() -> None:
    """Autograd against central differences, summed over random points on the fillet near the surface."""
    points = (torch.rand(400_000, 3, dtype=torch.float64) - 0.5) * torch.tensor(
        [1.2, 1.2, 0.5]
    )
    prog, params = hole_program(START, grad=True)
    out = prog(points[None], backend="eager").reshape(-1)
    on_fillet = (out.detach().abs() < 0.02) & (
        central_difference("r", points).abs() > 1e-6
    )
    weights = torch.rand(len(points), dtype=torch.float64) * on_fillet
    grads = torch.autograd.grad((out * weights).sum(), list(params.values()))
    print(f"field, {int(on_fillet.sum())} points on the fillet")
    for name, grad in zip(NAMES, grads):
        want = (central_difference(name, points) * weights).sum()
        print(
            f"  d/d{name:5s} relative error {abs(grad.item() - want.item()) / abs(want.item()):.1e}"
        )


def vertex_gradients(resolution: int = 128) -> None:
    """feature_mesh nodes on the fillet face: n . dx/dparam from autograd against -(d field / d param) / |grad field|."""
    prog, params = hole_program(START, torch.float32, grad=True)
    nodes = prog.feature_mesh(resolution=resolution).vertices[0].reshape(-1, 3)
    at = nodes.detach().double().requires_grad_()
    (slope,) = torch.autograd.grad(field(START, at).sum(), at)
    at, length = at.detach(), slope.norm(dim=1)
    normal = slope / length[:, None]
    on_fillet = (central_difference("r", at).abs() > 1e-4).nonzero()[:, 0]
    picked = on_fillet[torch.randperm(len(on_fillet))[:150]]
    print(
        f"feature_mesh at {resolution}, {len(picked)} of {len(on_fillet)} nodes on the fillet face"
    )
    for name in NAMES:
        want = -central_difference(name, at) / length
        got = [
            torch.autograd.grad(
                (nodes[i] * normal[i]).sum(), params[name], retain_graph=True
            )[0]
            for i in picked
        ]
        error = (torch.stack(got).flatten() - want[picked]).abs()
        print(
            f"  d/d{name:5s} median error {100 * (error.median() / want[picked].abs().max()).item():.2f} % of the largest"
        )


def gradients() -> None:
    torch.manual_seed(0)
    field_gradients()
    vertex_gradients()


# ---- accuracy on curved faces ----


def accuracy() -> None:
    """Surface error on a tilted hole, in percent of the ball radius: the first step alone and the default steps
    against 12 steps."""
    module = sys.modules["torchcad.stdlib.operations.fillet"]
    default = module.CURVED_STEPS
    torch.manual_seed(0)
    # a plate large enough that the whole rim lies on it at 45 degrees
    plate = {"type": "box", "size": [4.0, 4.0, 0.8], "center": [0, 0, -0.4]}
    config = {**TILTED_HOLE, "shapes": {**TILTED_HOLE["shapes"], "plate": plate}}
    box = torch.tensor([3.0, 3.0, 0.8])
    points = (torch.rand(1_000_000, 3, dtype=torch.float64) - 0.5) * box
    values = {"r": 0.2, "hole": 0.4}
    print(f"{'tilt':>5s} {'one step':>10s} {'default':>10s}   [% of the ball radius]")
    for tilt in (0.0, 5.0, 15.0, 30.0, 45.0):
        out = {}
        for steps in (0, default, 12):
            module.CURVED_STEPS = steps
            with torch.no_grad():
                out[steps] = field({**values, "tilt": tilt}, points, config)
        module.CURVED_STEPS = default
        near = out[12].abs() < 0.01 * values["r"]  # at the surface
        errors = [
            100 * (out[k] - out[12])[near].abs().max().item() / values["r"]
            for k in (0, default)
        ]
        print(f"{tilt:5.0f} {errors[0]:10.4f} {errors[1]:10.4f}")


if __name__ == "__main__":
    parts = sys.argv[1:] or ["speed", "gradients", "accuracy"]
    if "speed" in parts:
        speed()
    if "gradients" in parts:
        gradients()
    if "accuracy" in parts:
        accuracy()
