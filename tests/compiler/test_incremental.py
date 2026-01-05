"""Incremental trace (frontend/incremental.py): after an edit, reused fragments give the tape of a fresh trace.

Rule: for every edit, lower(next) with fragments recorded on lower(prev) == lower(next) fresh: same instructions
in the same order, same outputs, check tape and param slots (so same kernels, field and gradient bits).
"""

import textwrap
from pathlib import Path

import pytest
import torch
from fixture_files import FIXTURES

from torchcad import CADProgram
from torchcad.compiler import interp
from torchcad.compiler.ad import reverse
from torchcad.compiler.frontend import incremental
from torchcad.compiler.program import compile_program

BASE = """
name: incr
bounds: {x: [-2, 2], y: [-2, 2], z: [-2, 2], resolution: 32, batch_size: 1}
params: {radius: 0.8, size: 0.6, tilt: 10.0}
shapes:
  skin: {type: sphere, radius: $radius, center: [0, 0, 0]}
  core: {type: box, size: [$size, $size, $size], center: [0.2, 0, 0]}
  shell: {type: difference, shapes: [skin, core]}
  bolt: {type: box, size: [0.2, 0.2, 2.0], center: [0.5, 0.3, 0]}
  bolt_r: {type: rotate, shape: bolt, axis: z, angle: "$tilt * 2"}
  part_a: {type: union, shapes: [shell, bolt_r]}
  part_b: {type: intersection, shapes: [skin, bolt]}
  twice: {type: union, shapes: [skin, shell]}
  bolt_m: {type: mirror, shape: bolt, plane: xz, offset: 0.1}
output: [part_a, part_b, twice, bolt_m, bolt]
"""

EDITS: dict[str, tuple[str, str] | list[tuple[str, str]]] = {
    "literal_leaf": (
        "size: [0.2, 0.2, 2.0], center: [0.5, 0.3, 0]",
        "size: [0.25, 0.2, 2.0], center: [0.5, 0.3, 0]",
    ),
    "literal_shared": (
        "radius: $radius, center: [0, 0, 0]",
        "radius: $radius, center: [0, 0.1, 0]",
    ),
    "subtree": (
        "part_b: {type: intersection, shapes: [skin, bolt]}",
        "part_b: {type: union, shapes: [skin, bolt]}",
    ),
    "param_value": ("radius: 0.8,", "radius: 0.9,"),
    "new_param": [
        ("tilt: 10.0}", "tilt: 10.0, extra: 1.0}"),
        ('"$tilt * 2"', '"$tilt * 2 + $extra"'),
    ],
    "new_body_sharing": (
        "output: [part_a, part_b, twice,",
        "output: [part_a, part_b, twice, skin,",
    ),
    "drop_body": [
        ("  twice: {type: union, shapes: [skin, shell]}\n", ""),
        ("part_b, twice, bolt_m", "part_b, bolt_m"),
    ],
    "body_order": (
        "bolt_m, bolt]",
        "bolt, bolt_m]",
    ),  # bolt's eval fragment at body points, reused under the mirror
    "expression": ('angle: "$tilt * 2"', 'angle: "$tilt * 3"'),
}


def _apply(text: str, edit: str) -> str:
    """text with the replacements of EDITS[edit]."""
    pairs = EDITS[edit]
    for old, new in pairs if isinstance(pairs, list) else [pairs]:
        assert old in text
        text = text.replace(old, new)
    return text


def _prog(tmp_path: Path, text: str, name: str) -> CADProgram:
    path = (
        tmp_path / f"{name}.yaml"
    )  # one directory: yaml_dir is part of the fragment key
    path.write_text(textwrap.dedent(text))
    return CADProgram.load_from_yaml(path)


def _lowered(prog: CADProgram, incr: bool, monkeypatch):
    monkeypatch.setenv(incremental.ENV, "1" if incr else "0")
    return compile_program(prog, "cpu", torch.float64).lowered


def _assert_same(a, b) -> None:
    assert a.tape.instrs == b.tape.instrs
    assert a.tape.outputs == b.tape.outputs and a.tape.n_params == b.tape.n_params
    assert a.param_slots == b.param_slots
    assert (a.check_tape is None) == (b.check_tape is None)
    if a.check_tape is not None:
        assert a.check_tape.instrs == b.check_tape.instrs


@pytest.mark.parametrize("edit", sorted(EDITS))
def test_edit_gives_fresh_tape(tmp_path: Path, monkeypatch, edit: str) -> None:
    text = _apply(BASE, edit)
    base = _prog(tmp_path, BASE, "base")
    edited = _prog(tmp_path, text, "edited")
    for prev, nxt in [(base, edited), (edited, base)]:
        incremental.clear()
        _lowered(prev, True, monkeypatch)  # records fragments
        before = incremental.STATS.copy()
        inc = _lowered(nxt, True, monkeypatch)
        hits = incremental.STATS["build_hit"] - before["build_hit"]
        fresh = _lowered(nxt, False, monkeypatch)
        _assert_same(inc, fresh)
        assert incremental.STATS["mismatch"] == before["mismatch"], [
            k for k in incremental.STATS if k.startswith("mismatch:")
        ]
        if (
            edit != "new_param"
        ):  # a new param changes the key of every fragment (param signature)
            assert hits > 0, edit
    # gradients (point and param) through the tape: same tape, same bits; checked once through the interpreter
    points = (
        torch.rand(
            300, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(0)
        )
        * 4
        - 2
    )
    params = torch.zeros(1, inc.tape.n_params, dtype=torch.float64) + 0.5
    for name, _ in inc.tape.outputs:
        a = interp.run(reverse(inc.tape, name), points, params)
        b = interp.run(reverse(fresh.tape, name), points, params)
        assert all(torch.equal(a[k], b[k]) for k in a)


def test_same_program_reuses_everything(tmp_path: Path, monkeypatch) -> None:
    prog = _prog(tmp_path, BASE, "base")
    incremental.clear()
    _lowered(prog, True, monkeypatch)
    before = incremental.STATS.copy()
    inc = _lowered(prog, True, monkeypatch)
    assert incremental.STATS["build_miss"] == before["build_miss"]
    assert incremental.STATS["eval_miss"] == before["eval_miss"]
    _assert_same(inc, _lowered(prog, False, monkeypatch))


def test_eviction_keeps_last_program_only(tmp_path: Path, monkeypatch) -> None:
    base = _prog(tmp_path, BASE, "base")
    edited = _prog(tmp_path, _apply(BASE, "subtree"), "edited")
    incremental.clear()
    _lowered(base, True, monkeypatch)
    n_base = sum(len(c.all()) for c in incremental._caches.values())
    counts = []
    for _ in range(4):
        _lowered(edited, True, monkeypatch)
        _lowered(base, True, monkeypatch)
        counts.append(sum(len(c.all()) for c in incremental._caches.values()))
    assert max(counts) <= n_base and len(set(counts[1:])) == 1, (
        n_base,
        counts,
    )  # bounded, no growth


@pytest.mark.cuda
@pytest.mark.parametrize("fixture", ["lidar_module", "bwb_analytical", "stingray_uav"])
def test_fixture_literal_edit_templates(
    tmp_path: Path, monkeypatch, fixture: str
) -> None:
    from torchcad.compiler.templates import program as tprog

    text = (FIXTURES / f"{fixture}.yaml").read_text()
    # first numeric literal "key: <number>" of the shapes section, x1.01 (stingray: workplanes and curves too)
    import re

    m = re.compile(r"(?m)^ +\w+: (\d+\.\d+) *(#.*)?$").search(
        text, text.index("\nshapes:")
    )
    assert m is not None
    edited_text = text[: m.start(1)] + repr(float(m.group(1)) * 1.01) + text[m.end(1) :]
    base = CADProgram.load_from_yaml(_write(tmp_path, "base.yaml", text), device="cuda")
    edited = CADProgram.load_from_yaml(
        _write(tmp_path, "edited.yaml", edited_text), device="cuda"
    )

    def low(prog, incr):
        monkeypatch.setenv(incremental.ENV, "1" if incr else "0")
        return tprog.compile_program(prog, "cuda", torch.float32).lowered

    incremental.clear()
    low(base, True)
    before = incremental.STATS.copy()
    inc = low(edited, True)
    assert incremental.STATS["build_hit"] > before["build_hit"]
    _assert_same(inc, low(edited, False))
    assert inc.tape.instrs != low(base, False).tape.instrs  # the edit changed the tape


def _write(tmp_path: Path, name: str, text: str) -> Path:
    (tmp_path / name).write_text(text)
    return tmp_path / name


def test_verify_mode_catches_a_corrupt_fragment(tmp_path: Path, monkeypatch) -> None:
    """Negative control: a fragment whose log was altered gives another tape; verify mode warns and returns the fresh one."""
    base = _prog(tmp_path, BASE, "base")
    edited = _prog(tmp_path, _apply(BASE, "literal_leaf"), "edited")
    incremental.clear()
    _lowered(base, True, monkeypatch)
    swap = {"add": "sub", "sub": "add"}
    for frag in [f for c in incremental._caches.values() for f in c.all()]:
        for f in [frag, *frag.evals]:
            f.log = tuple((swap.get(op, op), refs, imm) for op, refs, imm in f.log)
    fresh = _lowered(edited, False, monkeypatch)
    monkeypatch.setenv(incremental.VERIFY_ENV, "1")
    before = incremental.STATS["verify_fail"]
    with pytest.warns(UserWarning, match="differs from a fresh trace"):
        out = _lowered(edited, True, monkeypatch)
    assert incremental.STATS["verify_fail"] == before + 1
    _assert_same(out, fresh)


def test_edited_copy_in_another_directory_reuses(tmp_path: Path, monkeypatch) -> None:
    """The YAML directory keys only nodes that read files next to the YAML: an edited copy saved elsewhere (a bench's
    temp file, an agent's variant) reuses the other nodes."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    base = _prog(tmp_path / "a", BASE, "base")
    edited = _prog(tmp_path / "b", _apply(BASE, "literal_leaf"), "edited")
    incremental.clear()
    _lowered(base, True, monkeypatch)
    before = incremental.STATS.copy()
    inc = _lowered(edited, True, monkeypatch)
    assert incremental.STATS["build_hit"] > before["build_hit"]
    _assert_same(inc, _lowered(edited, False, monkeypatch))
