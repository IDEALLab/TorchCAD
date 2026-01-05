"""Segmented reverse (kernels/segments.py) and linked part kernels: same bits as one block.

The blocked VJP with each body reversed in segments (small SEGMENT_INSTRS: many segments, iterates and grouped
ops inside) gives the rows of the unsegmented blocked VJP bit for bit, as one module and as linked
part functions (CUDA, compiled in parallel, nvJitLink).
"""

import pytest
import torch
from fixture_files import FIXTURES
from test_frontend import bounded_points
from test_program import perturbed

from torchcad.compiler.kernels import blocked_vjp, blocks, segments
from torchcad.compiler.program import compile_program
from torchcad.program import CADProgram

DEVICES = [pytest.param("cuda", marks=pytest.mark.cuda)]
PROGRAMS = [
    "lidar_module.yaml",
    "stingray_uav.yaml",
    "bezier_surface.yaml",
    "loft_basic.yaml",
]
N_DESIGNS = 2


def _setup(fixture: str, device: str) -> tuple:
    prog = CADProgram.load_from_yaml(FIXTURES / fixture, device=device)
    try:
        compiled = compile_program(prog, device, torch.float32)
    except NotImplementedError as e:  # a program the compiler cannot lower
        pytest.skip(f"{fixture} does not compile on {device}: {e}")
    points = bounded_points(prog, device, torch.float32)[:4096]
    params = compiled.param_buffer(perturbed(compiled.defaults, N_DESIGNS))
    g = torch.Generator().manual_seed(0)
    seed = (
        torch.rand(
            len(compiled.lowered.tape.outputs), N_DESIGNS, len(points), generator=g
        )
        + 0.5
    ).to(device)
    return compiled.lowered.tape, points, params, seed


def _fresh(monkeypatch: pytest.MonkeyPatch, **knobs: object) -> None:
    """Set blocks knobs and forget every cached kernel built under other knobs."""
    for name, value in knobs.items():
        monkeypatch.setattr(blocks, name, value)
    monkeypatch.setattr(blocks, "_compiled", {})
    for fn in (blocked_vjp._build, blocks.parts, blocks.pieces, blocks.prepare):
        fn.cache_clear()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("fixture", PROGRAMS)
def test_segmented_reverse_matches_one_block(
    fixture: str, device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Rows of the blocked VJP with segmented bodies = rows without segments, bit for bit (dense seeds)."""
    tape, points, params, seed = _setup(fixture, device)
    _fresh(monkeypatch, SEGMENT_INSTRS=0)
    whole = blocks.launch(blocked_vjp.build(tape), points, params, (seed,))
    _fresh(
        monkeypatch, SEGMENT_INSTRS=20, SEGMENT_RULE=False
    )  # bits test: segments even where they do not pay
    kernel = blocked_vjp.build(tape)
    assert len(kernel.blocks) > len(tape.outputs)  # some body is segmented
    assert torch.equal(blocks.launch(kernel, points, params, (seed,)), whole)


@pytest.mark.cuda
@pytest.mark.parametrize("fixture", PROGRAMS)
def test_linked_parts_match_one_module(
    fixture: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Segmented blocked VJP as linked part functions (parallel compiles + nvJitLink) = one module, bit for bit."""
    tape, points, params, seed = _setup(fixture, "cuda")
    _fresh(monkeypatch, SEGMENT_INSTRS=20, LINK_PARTS=False)
    kernel = blocked_vjp.build(tape)
    whole = blocks.launch(kernel, points, params, (seed,))
    _fresh(monkeypatch, SEGMENT_INSTRS=20, LINK_PARTS=True, MIN_PART_INSTRS=1)
    kernel = blocked_vjp.build(tape)
    assert any(
        len(blocks.pieces(kernel, part, True, True)) > 1
        for part in blocks.parts(kernel, True, True)
    )
    assert torch.equal(blocks.launch(kernel, points, params, (seed,)), whole)


@pytest.mark.cuda
def test_cuts_keep_named_reads_and_groups() -> None:
    """No cut between an iterate and its iter_out, or inside a run of grouped ops."""
    tape = _setup("stingray_uav.yaml", "cuda")[0]
    valid = segments._valid_cuts(tape)
    for k, ins in enumerate(tape.instrs):
        if ins.op in ("iter_out", "winner"):
            assert not any(valid[ins.args[0] + 1 : k + 1])
    assert segments.cut_points(tape, 4)
