"""Per-primitive templates (torchcad/compiler/templates) and the CUDA default: templates first, prog.compile() swaps
in the fused kernel.

Rules: templates give the fused field's bits and the fused param gradients (bits where checked); point gradients
within an ulp (sums that meet at shared transformed points add up in another order). A new tree starts on
templates again; CPU uses the fused kernel.
"""

import textwrap
from pathlib import Path

import pytest
import torch
from fixture_files import FIXTURES

from torchcad import CADProgram
from torchcad.compiler import dispatch, templates
from torchcad.compiler.field import CompiledField
from torchcad.compiler.program import compile_program
from torchcad.compiler.templates import registry
from torchcad.core import Shape

needs_cuda = pytest.mark.cuda


def points_in(prog: CADProgram, n: int, seed: int = 0) -> torch.Tensor:
    lo, hi = (torch.tensor(b, device="cuda") for b in (prog.xyz_min, prog.xyz_max))
    return lo + (hi - lo) * torch.rand(
        n, 3, device="cuda", generator=torch.Generator(device="cuda").manual_seed(seed)
    )


def field_and_grads(fn, points: torch.Tensor, defaults: dict[str, torch.Tensor]):
    """Union field, d/d points and d/d params (loss: sum of the min over bodies)."""
    p = points.clone().requires_grad_(True)
    params = {k: v.clone().requires_grad_(True) for k, v in defaults.items()}
    out = fn(p, **params)
    field = torch.stack([v[0] for v in out.values()]).amin(0)
    field.sum().backward()
    return field.detach(), p.grad, {k: v.grad for k, v in params.items()}


@needs_cuda
@pytest.mark.parametrize(
    "name",
    ["lidar_module", "bezier_pods", "stingray_uav", "cst_airfoil_2d", "cst_wing"],
)
def test_templates_match_fused(name: str) -> None:
    prog = CADProgram.load_from_yaml(FIXTURES / f"{name}.yaml", device="cuda")
    fused = CompiledField(compile_program(prog, "cuda", torch.float32))
    tpl = templates.compile(prog)
    points = points_in(prog, 4000)
    f_t, gp_t, gq_t = field_and_grads(tpl, points, fused.compiled.defaults)
    f_f, gp_f, gq_f = field_and_grads(fused, points, fused.compiled.defaults)
    assert torch.equal(f_t, f_f)
    assert torch.allclose(gp_t, gp_f, rtol=1e-6, atol=1e-6)
    for k in (
        gq_f
    ):  # a param-dependent tensor baked as a constant would lose its gradient here
        assert torch.equal(gq_t[k], gq_f[k]), k


FACES_YAML = """
name: faces
bounds: {x: [-3.5, 1.0], y: [-0.5, 6.5], z: [-1.0, 2.5], resolution: 32, batch_size: 1}
shapes:
  airfoil:
    type: cst_airfoil_2d
    upper_weights: [0.15, 0.4, 0.3, 0.15, 0.14, 0.13, 0.12, 0.10]
    lower_weights: [-0.12, -0.14, -0.12, -0.10, -0.10, -0.09, -0.08, -0.07]
    leading_edge_weight: 0.05
    te_thickness: 0.03
    center: [0.0, 0.0]
    plane: xz
  section: {type: extrude, shape: airfoil, axis: y, min: -0.1, max: 0.1}
  wing:
    type: cst_wing
    airfoil: airfoil
    span: 6.0
    chord: "1.5 * (1 - eta*0.65)"
    centerline_x: "-1 - 0.5*eta"
    centerline_z: "0.2 * eta"
  block: {type: box, size: [1, 0.6, 0.4], center: [0.4, 0, 0]}
  ball: {type: sphere, radius: 0.8, center: [0.1, 0, 0]}
  blended: {type: blend_union, kind: cubic, radius: 0.1, shapes: [ball, block]}
  all: {type: union, shapes: [wing, section, blended]}
output: all
"""


def test_face_children_stay_leaves(tmp_path: Path) -> None:
    """Primitives whose faces are named child Shapes (box, cst_airfoil_2d, cst_wing) are template leaves; shapes
    holding other shapes (extrude, blend_union, union) are not."""
    from torchcad.compiler.templates import signature
    from torchcad.core import node_call_hook

    path = tmp_path / "faces.yaml"
    path.write_text(textwrap.dedent(FACES_YAML))
    prog = CADProgram.load_from_yaml(path)
    called: dict[str, Shape] = {}

    def hook(shape, points, evaluate):
        called.setdefault(shape.name, shape)
        return evaluate(shape, points)

    token = node_call_hook.set(hook)
    try:
        prog.get_shape()(torch.rand(64, 3))
    finally:
        node_call_hook.reset(token)

    def is_leaf(name: str) -> bool:
        try:
            signature.walk(called[name], torch.device("cpu"), lambda t: True)
        except signature.NotALeaf:
            return False
        return True

    assert all(is_leaf(n) for n in ("airfoil", "wing", "block", "ball"))
    assert not any(is_leaf(n) for n in ("section", "blended", "all"))


@needs_cuda
def test_cst_leaves_are_called() -> None:
    """The CST Newton solve of an airfoil and a wing compiles as template calls, not into the glue kernel."""
    for name in ("cst_airfoil_2d", "cst_wing"):
        prog = CADProgram.load_from_yaml(FIXTURES / f"{name}.yaml", device="cuda")
        tape = templates.compile_program(prog).lowered.tape
        assert any(ins.op == "call" for ins in tape.instrs), name


@needs_cuda
def test_constant_closure_tensors_are_baked() -> None:
    """Constant tensors of a leaf (literal control net) are baked into its template: no template inputs."""
    prog = CADProgram.load_from_yaml(FIXTURES / "bezier_pods.yaml", device="cuda")
    tape = templates.compile_program(prog).lowered.tape
    calls = [ins for ins in tape.instrs if ins.op == "call"]
    assert calls and all(ins.imm.n_params == 0 for ins in calls)


@needs_cuda
def test_glue_tape_does_not_depend_on_history() -> None:
    """The same YAML gives the same glue tape after other programs ran in the process: the trace must not read
    process state such as allocator addresses (record.reads_inputs once did, see test_record)."""

    def glue_tape():
        prog = CADProgram.load_from_yaml(FIXTURES / "stingray_uav.yaml", device="cuda")
        return templates.compile_program(prog).lowered.tape

    first = glue_tape()
    for name in ("lidar_module", "bezier_pods"):
        prog = CADProgram.load_from_yaml(FIXTURES / f"{name}.yaml", device="cuda")
        templates.compile_program(prog)
        compile_program(prog, "cuda", torch.float32)
    churn = [
        torch.empty(n, device="cuda") for n in (8, 64, 512, 4096, 8, 3)
    ]  # other free blocks in the allocator
    del churn[::2]
    assert glue_tape() == first


def _entry(prog: CADProgram) -> dispatch.Entry:
    return next(iter(prog._compiled.values()))


@needs_cuda
def test_default_is_templates_and_compile_swaps_fused() -> None:
    prog = CADProgram.load_from_yaml(FIXTURES / "bezier_surface.yaml", device="cuda")
    points = points_in(prog, 2000)
    before = prog(points, backend="compiled")
    assert isinstance(before, torch.Tensor)
    field = _entry(prog).field
    assert not _entry(prog).fused and field is not None
    assert any(ins.op == "call" for ins in field.compiled.lowered.tape.instrs)
    prog.compile()
    assert _entry(prog).fused
    after = prog(points, backend="compiled")
    assert isinstance(after, torch.Tensor) and torch.equal(after, before)


@needs_cuda
def test_background_compile_swaps_when_ready() -> None:
    prog = CADProgram.load_from_yaml(FIXTURES / "bezier_surface.yaml", device="cuda")
    points = points_in(prog, 2000)
    before = prog(points, backend="compiled")
    thread = prog.compile(background=True)
    during = prog(
        points, backend="compiled"
    )  # templates or fused, whichever is in place: same field
    assert thread is not None
    thread.join()
    assert _entry(prog).fused
    after = prog(points, backend="compiled")
    assert isinstance(before, torch.Tensor) and isinstance(during, torch.Tensor)
    assert isinstance(after, torch.Tensor)
    assert torch.equal(during, before) and torch.equal(after, before)


YAML = """
name: edit
bounds: {x: [-2, 2], y: [-2, 2], z: [-2, 2], resolution: 32, batch_size: 1}
shapes:
  s: {type: sphere, radius: 0.8, center: [0.1, 0, 0]}
  b: {type: box, size: [1, 0.6, 0.4], center: [0.4, 0, 0]}
  u: {type: OP, shapes: [s, b]}
output: u
"""


@needs_cuda
def test_tree_change_starts_on_templates(tmp_path: Path) -> None:
    progs = []
    for op in ("union", "intersection"):
        path = tmp_path / f"{op}.yaml"
        path.write_text(textwrap.dedent(YAML).replace("OP", op))
        progs.append(CADProgram.load_from_yaml(path, device="cuda"))
    points = points_in(progs[0], 1000)
    progs[0](points, backend="compiled")
    progs[0].compile()
    assert _entry(progs[0]).fused
    progs[1](points, backend="compiled")
    assert not _entry(progs[1]).fused


@pytest.mark.cuda
def test_inline_all_equals_fused(monkeypatch: pytest.MonkeyPatch) -> None:
    """With no leaf called (every leaf inline) the glue tape is the fused tape: one pipeline."""
    monkeypatch.setattr(registry, "INLINE_MAX_COST", float("inf"))
    device = "cuda"
    for name in ("lidar_module", "bezier_pods"):
        prog = CADProgram.load_from_yaml(FIXTURES / f"{name}.yaml", device=device)
        assert (
            templates.compile_program(prog).lowered.tape
            == compile_program(prog, device, torch.float32).lowered.tape
        )


def _eikonal_grads(
    fn,
    points: torch.Tensor,
    values: dict[str, torch.Tensor],
    weights: dict[str, torch.Tensor],
    w_points: torch.Tensor,
) -> dict[str, torch.Tensor | None]:
    """Double backward: g = d loss / d points (create_graph), then a linear plus an eikonal term backpropagated."""
    p = points.clone().requires_grad_(True)
    params = {k: v.clone().requires_grad_(True) for k, v in values.items()}
    out = fn(p, **params)
    loss = sum((weights[name] * out[name] ** 2).mean() for name in weights)
    (g,) = torch.autograd.grad(loss, p, create_graph=True)
    loss = (w_points * g).sum() + ((g * g).sum(dim=1) - 1).square().mean()
    loss.backward()
    return {"loss": loss.detach(), "points": p.grad} | {
        f"param {k}": v.grad for k, v in params.items()
    }


def _abs_max(t: torch.Tensor) -> float:
    """Largest |entry| (0 for no entries)."""
    return t.abs().max().item() if t.numel() else 0.0


@needs_cuda
@pytest.mark.parametrize(
    "name",
    [
        pytest.param(
            "stingray_uav",
            marks=pytest.mark.xfail(
                run=False,
                reason="known issues: second order through its 20 differentiated loops runs on unrolled steps"
                " (35k instructions, > 15 min compile); NaN for fus_nose_x (exact zero norm, torch rule)",
            ),
        ),
        "bezier_surface",
    ],
)
def test_double_backward_through_templates(name: str) -> None:
    """Double backward through template calls runs on the fused tape of the tree: no error, and the second-order
    gradients of the templates field match the fused field (parity rule of test_double: within 1e-3 of the largest
    entry plus the fused-vs-eager gap). Also through prog(points) on the default path."""
    from test_program import perturbed

    from torchcad.compiler.program import body_outputs, numeric_params

    prog = CADProgram.load_from_yaml(FIXTURES / f"{name}.yaml", device="cuda")
    tpl = templates.compile(prog)
    assert any(ins.op == "call" for ins in tpl.compiled.lowered.tape.instrs)
    fused = CompiledField(compile_program(prog, "cuda", torch.float32))
    points = points_in(prog, 4096)
    values = perturbed(numeric_params(prog, "cuda", torch.float32), 3)
    g = torch.Generator(device="cuda").manual_seed(0)
    weights = {
        k: torch.rand(3, len(points), generator=g, device="cuda")
        for k in fused.output_names
    }
    w_points = torch.randn(len(points), 3, generator=g, device="cuda")
    out = _eikonal_grads(tpl, points, values, weights, w_points)
    ref = _eikonal_grads(fused, points, values, weights, w_points)
    eager = _eikonal_grads(
        lambda p, **v: body_outputs(prog, p, v), points, values, weights, w_points
    )
    torch.testing.assert_close(out["loss"], ref["loss"], rtol=1e-5, atol=0)
    for k, r in ref.items():
        if k == "loss" or r is None:
            continue
        o, e = out[k], eager[k]
        assert o is not None and not r.isnan().any() and not o.isnan().any(), k
        gap = 0 if e is None else _abs_max(r - e)
        scale = _abs_max(r) * 1e-3 + gap
        assert _abs_max(o - r) <= scale, k
        if e is not None:  # fused vs eager: second order through loops and masked rules
            assert _abs_max(r - e) <= 1e-3 * _abs_max(e) + 1e-6, k

    # prog(points): the default CUDA path is templates
    x = points.clone().requires_grad_(True)
    f = prog(x, backend="compiled")
    assert not _entry(prog).fused
    f = f if torch.is_tensor(f) else torch.stack(list(f.values())).amin(0)
    (gx,) = torch.autograd.grad(f.sum(), x, create_graph=True)
    ((gx.norm(dim=-1) - 1) ** 2).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


@needs_cuda
def test_without_nvjitlink_uses_fused(monkeypatch: pytest.MonkeyPatch) -> None:
    """No nvJitLink (link_problem gives a reason): a CUDA program evaluates through the fused kernel (no templates),
    with the fused bits, and its backward compiles block kernel parts as single modules (no linked pieces)."""
    from torchcad.compiler.backends.cuda import link
    from torchcad.compiler.kernels import blocked_vjp, blocks

    monkeypatch.setattr(link, "link_problem", lambda: "nvJitLink not found (test)")
    monkeypatch.setattr(
        blocks, "MIN_PART_INSTRS", 1
    )  # many parts: each would get linked pieces with nvJitLink
    for fn in (blocked_vjp._build, blocks.parts, blocks.pieces):
        fn.cache_clear()
    monkeypatch.setattr(blocks, "_compiled", {})
    prog = CADProgram.load_from_yaml(FIXTURES / "stingray_uav.yaml", device="cuda")
    points = points_in(prog, 2000).requires_grad_(True)
    out = prog(points, backend="compiled")
    assert _entry(prog).fused
    fused = CompiledField(compile_program(prog, "cuda", torch.float32))
    ref = fused(points.detach())
    out = out if isinstance(out, dict) else {"None": out}
    assert all(torch.equal(out[name], ref[name]) for name in ref)
    total = sum(v.sum() for v in out.values())
    assert isinstance(total, torch.Tensor)
    total.backward()
    assert points.grad is not None and torch.isfinite(points.grad).all()
    kernel = blocked_vjp.build(fused.compiled.lowered.tape)
    assert all(
        len(blocks.pieces(kernel, part, True, True)) == 1
        for part in blocks.parts(kernel, True, True)
    )
    for fn in (blocked_vjp._build, blocks.parts, blocks.pieces):
        fn.cache_clear()
