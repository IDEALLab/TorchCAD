"""Face fields through `import:`: a node of an imported file takes its kind from that file (eager, CPU).

1. A union in an imported file has margins, the same as the same union written in the assembly itself.
2. A name in the imported file that the assembly also uses (with another type) keeps its own file's type.
3. An import inside an import.
"""

from pathlib import Path

import torch
import yaml

from torchcad.compiler import taps
from torchcad.program import CADProgram

BOUNDS = {"x": [-2, 2], "y": [-2, 2], "z": [-2, 2], "resolution": 32, "batch_size": 1}
PART = {  # a block with a pad on its +x side: one union
    "block": {"type": "box", "size": [1.0, 0.6, 0.4], "center": [0, 0, 0]},
    "pad": {"type": "box", "size": [0.1, 0.2, 0.2], "center": [0.55, 0, 0]},
    "module": {"type": "union", "shapes": ["block", "pad"]},
}
POSE = {"type": "rotate", "shape": None, "rotation_vector": [10.0, -5.0, 20.0]}


def write(path: Path, config: dict) -> Path:
    path.write_text(yaml.safe_dump(config))
    return path


def program(path: Path) -> CADProgram:
    return CADProgram(yaml.safe_load(path.read_text()), {}, yaml_path=path)


def record(prog: CADProgram, points: torch.Tensor):
    _, rec = taps.eager_taps(prog, points, {})
    return taps.NodeTable(rec.nodes), rec.values


def points() -> torch.Tensor:
    torch.manual_seed(0)
    return torch.rand(200, 3, dtype=torch.float64) * 2.4 - 1.2


def assembly(tmp_path: Path, extra: dict | None = None) -> CADProgram:
    """part.yaml imported as "rx", its module turned: body "b"."""
    write(
        tmp_path / "part.yaml",
        {"name": "part", "bounds": BOUNDS, "shapes": PART, "output": "module"},
    )
    shapes = {**(extra or {}), "b": {**POSE, "shape": "rx.module"}}
    output = ["b", *(extra or {})]
    config = {
        "name": "asm",
        "bounds": BOUNDS,
        "import": {"rx": "part.yaml"},
        "shapes": shapes,
        "output": output,
    }
    return program(write(tmp_path / "asm.yaml", config))


def inline() -> CADProgram:
    """The same body with the part written in place."""
    config = {
        "name": "inline",
        "bounds": BOUNDS,
        "shapes": {**PART, "b": {**POSE, "shape": "module"}},
        "output": "b",
    }
    return CADProgram(config, {})


def test_imported_union_has_margins(tmp_path):
    p = points()
    table, values = record(assembly(tmp_path), p)
    ref_table, ref_values = record(inline(), p)
    assert table.nodes["b/rx.module"].kind == "union"
    for name in ("block/top", "block/right", "pad/right", "pad/front"):
        assert taps.face_kind(table, f"b/rx.module/{name}") == "flat"
        got = taps.margin(table, values, f"b/rx.module/{name}")
        want = taps.margin(ref_table, ref_values, f"b/module/{name}")
        torch.testing.assert_close(got, want, rtol=0, atol=1e-12)


def test_imported_names_keep_their_own_type(tmp_path):
    """The assembly has its own "block" (a sphere): the imported "block" stays a box, with box faces."""
    extra = {"block": {"type": "sphere", "radius": 0.3, "center": [1.5, 1.5, 1.5]}}
    table, _ = record(assembly(tmp_path, extra), points())
    assert table.nodes["b/rx.module/block"].kind == "box"
    assert table.nodes["block"].kind == "sphere"
    assert taps.face_kind(table, "b/rx.module/block/top") == "flat"


def test_import_inside_an_import(tmp_path):
    write(
        tmp_path / "part.yaml",
        {"name": "part", "bounds": BOUNDS, "shapes": PART, "output": "module"},
    )
    middle = {
        "name": "middle",
        "bounds": BOUNDS,
        "import": {"inner": "part.yaml"},
        "shapes": {
            "held": {
                "type": "translate",
                "shape": "inner.module",
                "offset": [0.1, 0, 0],
            }
        },
        "output": "held",
    }
    write(tmp_path / "middle.yaml", middle)
    top = {
        "name": "top",
        "bounds": BOUNDS,
        "import": {"mid": "middle.yaml"},
        "shapes": {"b": {**POSE, "shape": "mid.held"}},
        "output": "b",
    }
    table, values = record(program(write(tmp_path / "top.yaml", top)), points())
    face = "b/mid.held/inner.module/pad/right"
    assert table.nodes["b/mid.held/inner.module"].kind == "union"
    assert taps.face_kind(table, face) == "flat"
    assert taps.margin(table, values, face).shape == (1, 200)
