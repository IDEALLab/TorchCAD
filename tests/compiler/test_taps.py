"""Named taps (torchcad/compiler/taps.py), on CUDA and CPU.

1. Taps (leaves and nodes) and bodies bit-identical to the eager node outputs (taps_small, lidar_module).
2. Leaf identity: b and b_copy share one value after CSE, both names stay.
3. Margins and burial from taps (torch) bit-identical to the constraint-training-lab faces.py
   formula in eager (copied below); gradients at parity with eager autograd.
4. A new tap set does not re-trace; a param change does not recompile.
5. Loop and iterate instructions still appear with taps requested (cst, coldplate).
6. Errors: ambiguous name, margin through blend_union.
"""

import warnings

import pytest
import torch
from fixture_files import FIXTURES
from test_frontend import bounded_points
from torch import Tensor

from torchcad import compiler
from torchcad.compiler import interp, taps
from torchcad.compiler.backends.cuda import runtime as runtime_cuda
from torchcad.compiler.field import CompiledField
from torchcad.compiler.frontend import lower as frontend
from torchcad.compiler.ir import Tape
from torchcad.compiler.passes import cse
from torchcad.compiler.program import compile_program, node_program, numeric_params
from torchcad.compiler.taps import TAPS, NodeInfo, NodeTable
from torchcad.program import CADProgram

SMALL = FIXTURES / "taps_small.yaml"
FACES = ["a", "b", "b_copy", "slab", "hole"]
DEVICES = [pytest.param("cuda", marks=pytest.mark.cuda)]
DTYPE = torch.float32


def count(tape: Tape, op: str) -> int:
    """Number of instructions with this op."""
    return sum(ins.op == op for ins in tape.instrs)


def two_designs(prog: CADProgram, device: str) -> dict[str, Tensor]:
    """Defaults as design 0, all params 3 % larger as design 1."""
    return {
        k: torch.cat([v, v * 1.03])
        for k, v in numeric_params(prog, device, DTYPE).items()
    }


def leaves_of(values: dict[str, Tensor]) -> dict[str, Tensor]:
    """Fresh leaf copies with requires_grad."""
    return {k: v.clone().requires_grad_(True) for k, v in values.items()}


# ---- eager reference: constraint-training-lab cad/faces.py, copied (re-evaluates each child per node) ----


def ref_node_margins(
    table: NodeTable, objects: dict, points: Tensor, face: str
) -> list[Tensor]:
    """faces.node_margins on the TorchCAD tree: union = min node, intersection = max node,
    difference = max node whose subtracted children enter negated."""
    out, child = [], table.resolve(face)
    while (parent := table.nodes[child].parent) is not None:
        node = table.nodes[parent]
        if len(node.children) > 1:
            i = node.children.index(child)
            values = [objects[c](points) for c in node.children]
            if node.kind == "difference":
                values = [values[0]] + [-v for v in values[1:]]
            mine = values[i]
            siblings = torch.stack(
                torch.broadcast_tensors(*[v for j, v in enumerate(values) if j != i])
            )
            out.append(
                siblings.amax(dim=0) - mine
                if node.kind != "union"
                else mine - siblings.amin(dim=0)
            )
        child = node.path
    return out


def ref_margin(table: NodeTable, objects: dict, points: Tensor, face: str) -> Tensor:
    """faces.margin: largest margin on the path."""
    return torch.stack(
        torch.broadcast_tensors(*ref_node_margins(table, objects, points, face))
    ).amax(dim=0)


def ref_burial(table: NodeTable, objects: dict, points: Tensor, face: str) -> Tensor:
    """faces.burial: sum of the positive margins."""
    per_node = ref_node_margins(table, objects, points, face)
    total = torch.zeros_like(per_node[0])
    for value in per_node:
        total = total + torch.relu(value)
    return total


def loss_of(values: dict[str, Tensor], burial_fn, margin_fn) -> Tensor:
    """Weighted burial + margin of every face, plus a direct node tap term."""
    total = (values["part/body"] ** 2).mean()
    for k, face in enumerate(FACES):
        total = (
            total
            + (k + 1) * burial_fn(face).mean()
            + 0.1 * (k + 1) * torch.tanh(margin_fn(face)).mean()
        )
    return total


def assert_grads_close(label: str, names: list[str], got: tuple, ref: tuple) -> None:
    """Parity: points within 1e-5, params within 1e-3 of the largest reference entry (sum order differs)."""
    bad = []
    for name, g, r in zip(names, got, ref):
        diff, scale = (g - r).abs().max().item(), r.abs().max().item()
        print(
            f"  grad vs {label} {name:8s}: max |diff| {diff:.3g} (scale {scale:.3g}), {int((g != r).sum())}/{r.numel()} differ"
        )
        if diff > (1e-5 if name == "points" else 1e-3) * max(scale, 1e-30):
            bad.append(name)
    assert not bad, f"gradients vs {label} off: {bad}"


# ---- tests ----


@pytest.mark.parametrize("device", DEVICES)
def test_taps_small(device: str) -> None:
    """taps_small: taps, leaf identity, margins and burial, gradients."""
    prog = CADProgram.load_from_yaml(SMALL, device=device)
    table = node_program(prog, device, DTYPE).table
    needed = []
    for face in FACES:
        needed += [p for p in taps.margin_taps(table, face) if p not in needed]
    needed += [p for p in ["part/body"] if p not in needed]
    fn = compiler.compile(prog, device, DTYPE, check=False, taps=needed)
    assert (
        isinstance(fn, CompiledField) and fn.tap_paths == needed and fn.table is table
    )

    # Leaf identity: two outputs on two values before CSE, one value after; both names stay.
    tape = fn.compiled.lowered.tape
    before, after = dict(tape.outputs), dict(cse(tape).outputs)
    b, b_copy = "tap:part/body/lobes/b", "tap:part/body/lobes/b_copy"
    assert before[b] != before[b_copy] and after[b] == after[b_copy]

    points = bounded_points(prog, device, DTYPE)
    values = two_designs(prog, device)
    pts, leaves = points.clone().requires_grad_(True), leaves_of(values)
    out = fn(pts, None, **leaves)
    assert out[TAPS].shape == (len(needed), 2, len(points))
    tap_values = dict(zip(fn.tap_paths, out[TAPS].unbind(0)))

    pts_e, leaves_e = points.clone().requires_grad_(True), leaves_of(values)
    bodies_e, rec = taps.eager_taps(prog, pts_e, leaves_e)
    assert torch.equal(out["None"], bodies_e["None"])
    for p, v in tap_values.items():
        assert torch.equal(v, rec.values[p]), (
            f"tap {p}: max diff {(v - rec.values[p]).abs().max().item():.3g}"
        )
    assert torch.equal(
        tap_values["part/body/lobes/b"], tap_values["part/body/lobes/b_copy"]
    )

    for face in FACES:
        m, m_ref = (
            taps.margin(table, tap_values, face),
            ref_margin(table, rec.objects, pts_e, face),
        )
        bu, bu_ref = (
            taps.burial(table, tap_values, face),
            ref_burial(table, rec.objects, pts_e, face),
        )
        assert torch.equal(m, m_ref), (
            f"{face}: margin diff {(m - m_ref).abs().max().item():.3g}"
        )
        assert torch.equal(bu, bu_ref), (
            f"{face}: burial diff {(bu - bu_ref).abs().max().item():.3g}"
        )
        print(
            f"face {face:7s}: margin, burial bit-identical; surface share {(m < 0).float().mean().item():.3f}"
        )

    # Gradients through the taps: vs the lab formula in eager, and vs the same torch margin code on eager node values.
    loss = loss_of(
        tap_values,
        lambda f: taps.burial(table, tap_values, f),
        lambda f: taps.margin(table, tap_values, f),
    )
    loss_lab = loss_of(
        rec.values,
        lambda f: ref_burial(table, rec.objects, pts_e, f),
        lambda f: ref_margin(table, rec.objects, pts_e, f),
    )
    loss_eager = loss_of(
        rec.values,
        lambda f: taps.burial(table, rec.values, f),
        lambda f: taps.margin(table, rec.values, f),
    )
    assert torch.equal(loss, loss_lab) and torch.equal(loss, loss_eager)
    names = ["points", *values]
    grads = torch.autograd.grad(loss, [pts, *leaves.values()])
    print(f"\ntaps_small {device}:")
    assert_grads_close(
        "lab",
        names,
        grads,
        torch.autograd.grad(loss_lab, [pts_e, *leaves_e.values()], retain_graph=True),
    )
    assert_grads_close(
        "eager",
        names,
        grads,
        torch.autograd.grad(loss_eager, [pts_e, *leaves_e.values()]),
    )


@pytest.mark.parametrize("device", DEVICES)
def test_taps_lidar(device: str) -> None:
    """lidar_module (18 bodies): every 7th tappable node, bit-identical to eager; gradients at parity."""
    prog = CADProgram.load_from_yaml(FIXTURES / "lidar_module.yaml", device=device)
    table = node_program(prog, device, DTYPE).table
    chosen = [p for p, n in table.nodes.items() if n.tappable][::7]
    fn = compiler.compile(prog, device, DTYPE, check=False, taps=chosen)
    assert isinstance(fn, CompiledField)
    points = bounded_points(prog, device, DTYPE)[:8192]
    values = numeric_params(prog, device, DTYPE)
    pts, leaves = points.clone().requires_grad_(True), leaves_of(values)
    out = fn(pts, None, **leaves)
    pts_e, leaves_e = points.clone().requires_grad_(True), leaves_of(values)
    bodies_e, rec = taps.eager_taps(prog, pts_e, leaves_e)
    assert all(torch.equal(out[k], bodies_e[k]) for k in bodies_e), "bodies differ"
    bad = [
        p for p, v in zip(fn.tap_paths, out[TAPS]) if not torch.equal(v, rec.values[p])
    ]
    print(
        f"\nlidar {device}: {len(table.nodes)} node calls, {len(chosen)} taps, {len(bad)} not bit-identical"
    )
    assert not bad, bad

    g = torch.Generator().manual_seed(0)
    weights = torch.rand(len(chosen), 1, len(points), generator=g).to(device)
    loss = (weights * out[TAPS]).sum() + sum(
        v.sum() for k, v in out.items() if k != TAPS
    )
    loss_e = (weights * torch.stack([rec.values[p] for p in chosen])).sum() + sum(
        v.sum() for v in bodies_e.values()
    )
    names = ["points", *values]
    assert_grads_close(
        "eager",
        names,
        torch.autograd.grad(loss, [pts, *leaves.values()]),
        torch.autograd.grad(loss_e, [pts_e, *leaves_e.values()]),
    )


@pytest.mark.parametrize("device", DEVICES)
def test_tap_set_no_retrace_param_no_recompile(
    device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two tap sets share one trace; same tap set again = same kernel; new param values compile nothing."""
    traces: list[int] = []
    original = frontend.trace

    def counted_trace(*a, **k):
        traces.append(1)
        return original(*a, **k)

    monkeypatch.setattr(frontend, "trace", counted_trace)
    prog = CADProgram.load_from_yaml(
        SMALL, device=device
    )  # new object: not in the node_program cache
    points = bounded_points(prog, device, DTYPE)[:1000]
    cache = runtime_cuda._cache
    fn_a = compiler.compile(prog, device, DTYPE, taps=["a", "hole"])
    fn_b = compiler.compile(prog, device, DTYPE, taps=["lobes"])
    assert isinstance(fn_a, CompiledField) and isinstance(fn_b, CompiledField)
    assert len(traces) == 1
    assert fn_a.compiled.lowered.tape != fn_b.compiled.lowered.tape
    fn_a2 = compiler.compile(prog, device, DTYPE, taps=["a", "hole"])
    assert isinstance(fn_a2, CompiledField) and fn_a2.handle == fn_a.handle
    for fn in [fn_a, fn_b]:
        r_a = torch.tensor([[0.6]], device=device, requires_grad=True)
        fn(points, r_a=r_a)[
            TAPS
        ].sum().backward()  # compiles forward and backward kernels
        n_kernels = len(cache)
        for r in [0.5, 0.7]:
            r_a = torch.tensor([[r], [r + 0.1]], device=device, requires_grad=True)
            fn(points, r_a=r_a)[TAPS].sum().backward()
        fn.check_now()
        assert len(cache) == n_kernels, "a param change compiled a kernel"
    assert len(traces) == 1


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("fixture", ["cst_airfoil_2d.yaml", "coldplate3d.yaml"])
def test_loops_and_iterates_with_taps(device: str, fixture: str) -> None:
    """Loops and iterate instructions: as many with taps (no tap inside a repeated block) as without."""
    prog = CADProgram.load_from_yaml(FIXTURES / fixture, device=device)
    plain = compile_program(prog, device, DTYPE).lowered.tape
    table = node_program(prog, device, DTYPE).table
    chosen = [p for p, n in table.nodes.items() if n.tappable]
    tapped = compile_program(prog, device, DTYPE, taps=chosen).lowered.tape
    unrolled = node_program(prog, device, DTYPE).full.lowered.tape
    counts = {
        op: (count(plain, op), count(tapped, op), count(unrolled, op))
        for op in ["loop", "iterate"]
    }
    print(
        f"\n{fixture} {device}: {len(chosen)} taps; (plain, tapped, all-node tape) {counts}"
    )
    assert sum(c[0] for c in counts.values()) > 0
    assert all(c[0] == c[1] for c in counts.values()), counts


def test_trace_with_axis_faces_cpu() -> None:
    """lidar_module (circles, revolves: Shape.axis) traces with taps; node table and taps (interpreter) as eager."""
    prog = CADProgram.load_from_yaml(FIXTURES / "lidar_module.yaml", device="cpu")
    nodes = node_program(prog, "cpu", DTYPE)
    points = bounded_points(prog, "cpu", DTYPE)[:500]
    _, rec = taps.eager_taps(prog, points, numeric_params(prog, "cpu", DTYPE))
    axes = {p: n.axis_index for p, n in rec.nodes.items()}
    assert sum(a is not None for a in axes.values()) > 0, (
        "no axis face: test is vacuous"
    )
    assert axes == {p: n.axis_index for p, n in nodes.table.nodes.items()}
    params = nodes.full.param_buffer()
    out = interp.run(nodes.full.lowered.tape, points, params)
    bad = [
        p
        for p, n in nodes.table.nodes.items()
        if n.tappable and not torch.equal(out[taps.TAP_PREFIX + p], rec.values[p])
    ]
    assert not bad, bad[:10]


def test_resolve_and_errors() -> None:
    """Unique name shortcut, ambiguous name error naming the paths, margin through blend_union."""
    nodes = {
        p: NodeInfo(p, p.split("/")[-1].split("#")[0], k, par)
        for p, k, par in [
            ("top", "blend_union", None),
            ("top/u", "union", "top"),
            ("top/u/s", "sphere", "top/u"),
            ("top/u/s#2", "sphere", "top/u"),
            ("top/c", "box", "top"),
        ]
    }
    for p, n in nodes.items():
        if n.parent:
            nodes[n.parent].children.append(p)
    table = NodeTable(nodes)
    assert table.resolve("c") == "top/c" and table.resolve("top/u/s#2") == "top/u/s#2"
    with pytest.raises(KeyError, match="top/u/s, top/u/s#2"):
        table.resolve("s")
    with pytest.raises(KeyError, match="no node"):
        table.resolve("missing")
    with pytest.raises(NotImplementedError, match="blend_union"):
        taps.margin_taps(table, "c")
    with pytest.raises(NotImplementedError, match="blend_union"):
        taps.margin_taps(table, "top/u/s")  # union first, then the blend_union above it


@pytest.mark.parametrize("device", DEVICES)
def test_node_table_owned_instrs(device: str) -> None:
    """Owned instructions: each tap's own output; identical leaves own as many; shared point views go to the root."""
    prog = CADProgram.load_from_yaml(SMALL, device=device)
    nodes = node_program(prog, device, DTYPE)
    tape = nodes.full.lowered.tape
    own = {p: n.own_instrs for p, n in nodes.table.nodes.items()}
    for name, k in tape.outputs:
        if name.startswith("tap:"):
            assert k in own[name[4:]], name
    assert len(own["part/body/lobes/b"]) == len(own["part/body/lobes/b_copy"]) > 0
    point_views = [
        k
        for k, ins in enumerate(tape.instrs)
        if ins.op == "id" and tape.instrs[ins.args[0]].op == "point"
    ]
    assert point_views and all(k in own["part"] for k in point_views)
    print(f"\nowned instructions: { {p: len(v) for p, v in own.items()} }")


AXIS_PROGRAM = {
    "bounds": {
        "x": [-2, 2],
        "y": [-2, 2],
        "z": [-2, 2],
        "resolution": 64,
        "batch_size": 1,
    },
    "params": {"r": 0.3},
    "shapes": {
        "disk": {"type": "circle", "radius": "$r", "center": [0.1, 0.0], "plane": "xy"},
        "rod": {
            "type": "extrude",
            "shape": "disk",
            "axis": "z",
            "min": -0.5,
            "max": 0.5,
        },
        "ring_profile": {
            "type": "circle",
            "radius": 0.2,
            "center": [1.2, 0.0],
            "plane": "xy",
        },
        "ring": {
            "type": "revolve",
            "shape": "ring_profile",
            "axis": "y",
            "start_angle": 0,
            "end_angle": 360,
        },
        "part": {"type": "union", "shapes": ["rod", "ring"]},
    },
    "output": "part",
}


def axis_program(device: str) -> CADProgram:
    """An extruded circle and a revolve: nodes that declare an axis (TapInfo.axis)."""
    params = {"r": torch.tensor([[0.3]], device=device)}
    return CADProgram(AXIS_PROGRAM, params, device=device)


def test_trace_reads_declared_axes() -> None:
    """The trace records nodes that declare an axis (it used to read a traced value) and keeps their axis."""
    table = node_program(axis_program("cpu"), "cpu", DTYPE).table
    assert table.nodes["part/rod/disk"].axis_index == 2
    assert table.nodes["part/ring"].axis_index == 1
    assert taps.face_kind(table, "part/rod/disk") == "axial"


@pytest.mark.parametrize("device", DEVICES)
def test_taps_through_extrude_match_eager(device: str) -> None:
    """prog.taps on a program with an extrude and a revolve: compiled == eager."""
    prog = axis_program(device)
    points = bounded_points(prog, device, DTYPE)
    names = ["part/rod/disk", "part/rod", "part/ring"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no fallback to eager
        compiled = prog.taps(points, names, backend="compiled")
    eager = prog.taps(points, names, backend="eager")
    for name in names:
        assert torch.allclose(compiled[name], eager[name], atol=1e-6), name
