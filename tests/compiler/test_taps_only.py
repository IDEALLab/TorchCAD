"""taps.record(prog, only=...): a pruned eager walk gives the targets' values and gradients of the full walk.

1. Every tappable node of three fixtures: pruned value, d/dpoints and d/dparams bit-identical to the full walk.
2. Ancestors of a target are walked but not recorded. Walked nodes keep their paths (and #k).
3. only=... and margins=False raise while a compiler trace is active.
"""

import pytest
import torch
from fixture_files import FIXTURES

from torchcad.compiler import taps
from torchcad.compiler.frontend import lower as frontend
from torchcad.compiler.program import numeric_params
from torchcad.program import CADProgram

N_POINTS = 64


def points_in(prog: CADProgram) -> torch.Tensor:
    bounds = prog.config["bounds"]
    lo = torch.tensor([bounds[a][0] for a in "xyz"], dtype=torch.float64)
    hi = torch.tensor([bounds[a][1] for a in "xyz"], dtype=torch.float64)
    g = torch.Generator().manual_seed(0)
    return (
        lo + (hi - lo) * torch.rand(N_POINTS, 3, generator=g, dtype=torch.float64)
    ).float()


def walk(prog: CADProgram, only: list[str] | None):
    """One eager walk with fresh leaves: (recorder, points, params)."""
    points = points_in(prog).requires_grad_(True)
    params = {
        k: v.clone().requires_grad_(True)
        for k, v in numeric_params(prog, "cpu", torch.float32).items()
    }
    with taps.record(prog, only=only) as rec:
        taps.body_outputs(prog, points, params)
    return rec, points, params


def grads(
    value: torch.Tensor, points: torch.Tensor, params: dict
) -> list[torch.Tensor]:
    inputs = [points, *params.values()]
    found = torch.autograd.grad(
        value.sum(), inputs, retain_graph=True, allow_unused=True
    )
    return [torch.zeros_like(x) if g is None else g for g, x in zip(found, inputs)]


@pytest.mark.parametrize(
    "fixture", ["taps_small.yaml", "lidar_module.yaml", "coldplate3d.yaml"]
)
def test_only_matches_full_walk(fixture: str) -> None:
    prog = CADProgram.load_from_yaml(FIXTURES / fixture)
    full, points, params = walk(prog, None)
    targets = [p for p, n in full.nodes.items() if n.tappable]
    bad = []
    for target in targets:
        rec, points_p, params_p = walk(prog, [target])
        assert set(rec.nodes) <= set(full.nodes), (
            "a walked node must keep its path (and #k)"
        )
        value = rec.values[target]
        if not torch.equal(value, full.values[target]):
            bad.append(f"{target}: value")
            continue
        for g, r in zip(
            grads(value, points_p, params_p), grads(full.values[target], points, params)
        ):
            if not torch.equal(g, r):
                bad.append(f"{target}: gradient")
                break
    print(f"\n{fixture}: {len(targets)} targets, {len(bad)} differ")
    assert not bad, bad


def test_only_records_targets_and_below() -> None:
    prog = CADProgram.load_from_yaml(FIXTURES / "lidar_module.yaml")
    full, _, _ = walk(prog, None)
    target = next(
        p for p, n in full.nodes.items() if n.parent and n.children and n.tappable
    )
    rec, _, _ = walk(prog, [target])
    below = {p for p in full.nodes if p == target or p.startswith(target + "/")}
    assert set(rec.values) == below


@pytest.mark.parametrize("pruned", [{"only": ["x"]}, {"margins": False}])
def test_only_raises_in_a_trace(pruned) -> None:
    prog = CADProgram.load_from_yaml(FIXTURES / "taps_small.yaml")

    def fn(points, params):
        with taps.record(prog, **pruned):
            return taps.body_outputs(prog, points, params)

    params = numeric_params(prog, "cpu", torch.float32)
    with pytest.raises(RuntimeError, match="eager only"):
        frontend.trace(fn, params, "cpu", torch.float32)
