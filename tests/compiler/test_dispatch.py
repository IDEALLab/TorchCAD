"""CADProgram evaluation through the compiler (dispatch): default backend, no recompile on params, fallback, taps."""

import warnings
from pathlib import Path

import pytest
import torch
import yaml
from fixture_files import FIXTURES

from torchcad.compiler import dispatch
from torchcad.program import CADProgram

DEVICES = [pytest.param("cuda", marks=pytest.mark.cuda)]


@pytest.fixture(autouse=True)
def _compiled_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """These tests check the compiled backend (CUDA only): TORCHCAD_BACKEND=compiled."""
    monkeypatch.setenv(dispatch.BACKEND_ENV, "compiled")


def load(name: str, device: str) -> CADProgram:
    return CADProgram.load_from_yaml(FIXTURES / name, device=device)


def points(device: str, n: int = 2000) -> torch.Tensor:
    return (torch.rand(n, 3, generator=torch.Generator().manual_seed(0)) * 3 - 1.5).to(
        device
    )


@pytest.mark.parametrize("device", DEVICES)
def test_compiled_default_matches_eager(device: str) -> None:
    """prog(points) runs compiled and gives eager's bits (field and point gradient)."""
    prog = load("taps_small.yaml", device)
    pts = points(device).requires_grad_(True)
    compiled = prog(pts)
    assert isinstance(compiled, torch.Tensor)
    assert (
        len(prog._compiled) == 1
        and next(iter(prog._compiled.values())).field is not None
    )
    (g_compiled,) = torch.autograd.grad(compiled.sum(), pts)
    eager = prog(pts, backend="eager")
    assert isinstance(eager, torch.Tensor)
    (g_eager,) = torch.autograd.grad(eager.sum(), pts)
    assert compiled.shape == eager.shape == (1, len(pts))
    assert torch.equal(compiled, eager)
    assert torch.equal(g_compiled, g_eager)


@pytest.mark.parametrize("device", DEVICES)
def test_params_do_not_recompile(device: str) -> None:
    """with_params (numbers and batched tensors with grad) reuses the one compiled kernel; grads reach the tensors."""
    prog = load("taps_small.yaml", device)
    pts = points(device)
    prog(pts)
    entry = next(iter(prog._compiled.values()))
    r_a = torch.tensor([[0.5], [0.7]], device=device, requires_grad=True)
    batched = prog.with_params(r_a=r_a, r_hole=0.3)
    out = batched(pts)
    assert isinstance(out, torch.Tensor)
    assert out.shape == (2, len(pts))
    assert list(batched._compiled.values()) == [entry]
    (grad,) = torch.autograd.grad(out.sum(), r_a)
    r_e = r_a.detach().clone().requires_grad_(True)
    eager = prog.with_params(r_a=r_e, r_hole=0.3)(pts, backend="eager")
    assert isinstance(eager, torch.Tensor)
    (grad_e,) = torch.autograd.grad(eager.sum(), r_e)
    assert torch.equal(out, eager)
    torch.testing.assert_close(
        grad, grad_e
    )  # sums over points in another order: parity


def _batched_import(device: str) -> CADProgram:
    """assembly_with_ops (two imports) with its sphere offset as a [3, 3] param, built at batch 3."""
    path = Path(__file__).parents[1] / "core" / "fixtures" / "assembly_with_ops.yaml"
    config = yaml.safe_load(path.read_text())
    config["params"] = {"offset": [2.0, 0.0, 0.0]}
    config["shapes"]["moved_sphere"]["offset"] = "$offset"
    prog = CADProgram(config, dict(config["params"]), yaml_path=path, device=device)
    offsets = torch.tensor([[2.0, 0, 0], [1.0, 0, 0], [0.0, 0, 0]], device=device)
    prog = prog.with_params(offset=offsets)
    prog.get_shape("result")  # builds the imports at batch 3
    return prog


def _result(
    prog: CADProgram, pts: torch.Tensor, backend: str | None = None
) -> torch.Tensor:
    """The "result" body of the multi-body fixture program."""
    out = prog(pts, backend=backend)
    assert isinstance(out, dict)
    return out["result"]


def test_trace_takes_imports_to_batch_one() -> None:
    """The trace of a batched program has its imports at batch 1 too, and gives design 0 of the batch."""
    prog = _batched_import("cpu")
    traced = dispatch._trace_program(prog)
    assert {sub.batch_size for sub in traced._sub_programs.values()} == {1}
    pts = points("cpu", 200)
    full = _result(prog, pts, "eager")
    assert torch.equal(_result(traced, pts, "eager"), full[:1])


def test_trace_keeps_import_with_per_design_params() -> None:
    """An import whose params differ per design (baked in the kernel) is not cut to design 0."""
    prog = _batched_import("cpu").with_params(**{"sph.radius": torch.ones(3, 1)})
    traced = dispatch._trace_program(prog)
    assert traced._sub_programs["sph"] is prog._sub_programs["sph"]


@pytest.mark.parametrize("device", DEVICES)
def test_batched_import_compiles(device: str) -> None:
    """A batched param over an imported shape compiles (no eager fallback) and gives eager's bits."""
    prog = _batched_import(device)
    pts = points(device)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = _result(prog, pts)
    entry = next(iter(prog._compiled.values()))
    assert entry.field is not None, entry.reason
    assert torch.equal(out, _result(prog, pts, "eager"))


def test_baked_param_change_compiles_again() -> None:
    """A changed non-numeric param is a new tree: a second entry."""
    prog = CADProgram.load_from_yaml(FIXTURES / "taps_small.yaml")
    prog.params["axis_note"] = "x"  # unused, non-numeric: still part of the tree key
    first = dispatch.tree_key(prog)
    assert dispatch.tree_key(prog.with_params(r_a=0.3)) == first
    assert dispatch.tree_key(prog.with_params(axis_note="y")) != first


def test_points_reason() -> None:
    """[N, 3] and [B, N, 3] points run compiled (test_design_points); other shapes and a B that is not the
    program's batch size give a reason to run eager."""
    prog = load("taps_small.yaml", "cpu")
    batched = prog.with_params(r_a=torch.tensor([[0.6], [0.5]]))
    assert dispatch._points(prog, points("cpu", 10))[1] is None
    assert dispatch._points(prog, torch.zeros(3, 10, 3))[1] is None
    assert dispatch._points(batched, torch.zeros(2, 10, 3))[1] is None
    assert dispatch._points(batched, torch.zeros(3, 10, 3))[1] is not None
    assert dispatch._points(prog, torch.zeros(10, 2))[1] is not None


@pytest.mark.parametrize("device", DEVICES)
def test_strict_raises_instead_of_fallback(device: str) -> None:
    """compile(strict=True): a call that cannot run compiled raises, also in with_params copies."""
    prog = load("taps_small.yaml", device)
    prog.compile(strict=True)
    batched = prog.with_params(r_a=torch.tensor([[0.6], [0.5]], device=device))
    pts = points(device).unsqueeze(0).expand(3, -1, -1)  # B = 3 is not the batch size 2
    with pytest.raises(RuntimeError, match="strict=True"):
        batched(pts)
    with pytest.raises(RuntimeError, match="strict=True"):
        batched.with_params(r_a=torch.tensor([[0.4], [0.3]], device=device))(pts)
    assert isinstance(prog(pts, backend="eager"), torch.Tensor)


def test_strict_compile_on_cpu_raises() -> None:
    """compile(strict=True) on the CPU (no compiled CPU backend) raises with the reason."""
    prog = load("taps_small.yaml", "cpu")
    with pytest.raises(RuntimeError, match="strict=True"):
        prog.compile(strict=True)
        prog(points("cpu", 100))


@pytest.mark.parametrize("device", DEVICES)
def test_env_forces_eager(device: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """TORCHCAD_BACKEND=eager: nothing is compiled."""
    monkeypatch.setenv(dispatch.BACKEND_ENV, "eager")
    prog = load("taps_small.yaml", device)
    prog(points(device))
    assert prog._compiled == {}


@pytest.mark.parametrize("device", DEVICES)
def test_taps_match_eager(device: str) -> None:
    """prog.taps: compiled taps == eager node values."""
    prog = load("taps_small.yaml", device)
    names = ["a", "lobes", "part/hole"]
    pts = points(device)
    compiled = prog.taps(pts, names)
    eager = prog.taps(pts, names, backend="eager")
    assert list(compiled) == names
    for name in names:
        assert torch.equal(compiled[name], eager[name]), name


def test_compiled_on_cpu_runs_eager_with_one_warning() -> None:
    """backend="compiled" on the CPU (no compiled CPU backend): eager result, one warning, nothing compiled."""
    prog = load("taps_small.yaml", "cpu")
    pts = points("cpu", 100)
    dispatch._warned.clear()
    with pytest.warns(UserWarning, match="CUDA only.*evaluating with eager TorchCAD"):
        out = prog(pts)
    eager = prog(pts, backend="eager")
    assert isinstance(out, torch.Tensor) and isinstance(eager, torch.Tensor)
    assert torch.equal(out, eager)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        prog(pts)
        prog.taps(pts, ["a"])
    assert not prog._compiled


@pytest.mark.parametrize("device", DEVICES)
def test_no_points(device: str) -> None:
    """Zero points (the stuffing mesher can ask for none): [B, 0] field, no kernel error."""
    prog = load("taps_small.yaml", device)
    out = prog(torch.zeros(0, 3, device=device))
    assert isinstance(out, torch.Tensor) and out.shape == (1, 0)


@pytest.mark.cuda
def test_device_cuda_has_one_entry_for_call_and_mesh() -> None:
    """device="cuda": prog(points) and the octree mesher share one compile entry (key cuda:N), compile() reaches the mesher."""
    prog = load("taps_small.yaml", "cuda")
    prog(points("cuda"))
    prog.mesh(mesher="octree", resolution=16)
    assert len(prog._compiled) == 1
    (entry,) = prog._compiled.values()
    assert entry.key[1] == str(dispatch.canonical_device("cuda"))
    prog.compile()
    assert len(prog._compiled) == 1 and entry.fused
    field = dispatch.indexed_field(prog, [None])
    assert field is not None and len(prog._compiled) == 1
    assert prog._compiled[entry.key].field.compiled.lowered.tape is not None
    assert not isinstance(prog._compiled[entry.key].field, dispatch._TemplateField)


def test_canonical_device_is_spelling_independent() -> None:
    """ "cpu" stays cpu; "cuda" and "cuda:<current>" give one key."""
    assert str(dispatch.canonical_device("cpu")) == "cpu"
    if torch.cuda.is_available():
        assert dispatch.canonical_device("cuda") == dispatch.canonical_device(
            f"cuda:{torch.cuda.current_device()}"
        )


def test_default_backend_per_device(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without TORCHCAD_BACKEND: compiled on CUDA, eager on the CPU and MPS; the variable overrides both."""
    monkeypatch.delenv(dispatch.BACKEND_ENV, raising=False)
    assert (
        dispatch.default_backend("cpu") == "eager"
        and dispatch.default_backend(torch.device("cpu")) == "eager"
        and dispatch.default_backend("mps") == "eager"
    )
    assert (
        dispatch.default_backend("cuda") == "compiled"
        and dispatch.default_backend(None) == "compiled"
    )
    prog = load("taps_small.yaml", "cpu")
    prog(points("cpu"))
    assert not prog._compiled  # the CPU default ran eager: nothing compiled
    monkeypatch.setenv(dispatch.BACKEND_ENV, "compiled")
    assert dispatch.default_backend("cpu") == "compiled"
    monkeypatch.setenv(dispatch.BACKEND_ENV, "eager")
    assert dispatch.default_backend("cuda") == "eager"


def _batch_cases() -> list[tuple[str, CADProgram]]:
    """Example and test programs as loaded, and with a [3, 1] param (local, or of an import)."""
    from fixture_files import EXAMPLES, PROGRAMS

    paths = [
        *sorted(EXAMPLES.rglob("*.yaml")),
        *sorted(PROGRAMS.rglob("*.yaml")),
        *sorted(PROGRAMS.parent.rglob("fixtures/*.yaml")),
    ]
    cases = []
    for path in paths:
        try:
            prog = CADProgram.load_from_yaml(path)
            prog.get_shape(prog.body_names[0] if prog.body_names else None)
        except Exception:
            continue
        cases.append((f"{path.name}", prog))
        scalars = [k for k, v in prog.params.items() if type(v) in (int, float)]
        if scalars:
            batched = prog.with_params(**{scalars[0]: torch.ones(3, 1)})
            cases.append((f"{path.name}:{scalars[0]}", batched))
        for ns, sub in prog._sub_programs.items():
            sub_scalars = [k for k, v in sub.params.items() if type(v) in (int, float)]
            if sub_scalars:
                override = {f"{ns}.{sub_scalars[0]}": torch.ones(3, 1)}
                cases.append((f"{path.name}:{ns}", prog.with_params(**override)))
    return cases


def test_body_batch_size_is_the_eager_shapes() -> None:
    """_body_batch_size (no eager build when the params allow) equals shape.batch_size or 1 of every body."""
    checked = 0
    for case, prog in _batch_cases():
        names: list[str | None] = [*prog.body_names] or [None]
        for name in names:
            built, fresh = (
                CADProgram(prog.config, prog.params, yaml_path=prog._yaml_path)
                for _ in range(2)
            )
            built._sub_programs = dict(prog._sub_programs)
            fresh._sub_programs = dict(prog._sub_programs)
            try:
                expected = built.get_shape(name).batch_size or 1
            except ValueError:
                continue  # a body that does not build (a batch mismatch across an import)
            assert dispatch._body_batch_size(fresh, name) == expected, (case, name)
            checked += 1
    assert checked > 100
