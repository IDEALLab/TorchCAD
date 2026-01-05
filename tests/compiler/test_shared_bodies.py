"""Bodies that share a named subtree trace it once (program.shared_body_outputs).

Rule: every body's own tape (what its forward and its blocked VJP block run) gives the bits of the
unshared trace; the program tape is smaller. A subtree used twice inside one body is still traced twice.
"""

import textwrap
from pathlib import Path

import pytest
import torch

from torchcad import CADProgram
from torchcad.compiler import interp
from torchcad.compiler.ad import reverse
from torchcad.compiler.frontend.lower import lower_fn
from torchcad.compiler.ir import keep_outputs
from torchcad.compiler.program import body_outputs, numeric_params, shared_body_outputs

YAML = """
name: shared_bodies
bounds: {x: [-2, 2], y: [-2, 2], z: [-2, 2], resolution: 32, batch_size: 1}
params: {radius: 0.8, size: 0.6}
shapes:
  skin: {type: sphere, radius: $radius, center: [0, 0, 0]}
  core: {type: box, size: [$size, $size, $size], center: [0.2, 0, 0]}
  shell: {type: difference, shapes: [skin, core]}
  bolt: {type: box, size: [0.2, 0.2, 2.0], center: [0.5, 0.3, 0]}
  part_a: {type: union, shapes: [shell, bolt]}
  part_b: {type: intersection, shapes: [skin, bolt]}
  twice: {type: union, shapes: [skin, shell]}
output: [part_a, part_b, twice]
"""


@pytest.fixture
def prog(tmp_path: Path) -> CADProgram:
    path = tmp_path / "shared_bodies.yaml"
    path.write_text(textwrap.dedent(YAML))
    return CADProgram.load_from_yaml(path)


def test_shared_subtree_traced_once_same_bits(prog: CADProgram) -> None:
    defaults = numeric_params(prog, "cpu", torch.float64)
    plain = lower_fn(
        lambda p, v: body_outputs(prog, p, v), defaults, "cpu", torch.float64
    ).tape
    shared = lower_fn(
        lambda p, v: shared_body_outputs(prog, p, v), defaults, "cpu", torch.float64
    ).tape
    assert len(shared.instrs) < len(plain.instrs)
    points = (
        torch.rand(
            500, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(0)
        )
        * 4
        - 2
    )
    params = torch.cat(list(defaults.values()), dim=1)
    for name, _ in plain.outputs:
        one_plain, one_shared = (
            keep_outputs(plain, [name]),
            keep_outputs(shared, [name]),
        )
        assert len(one_plain.instrs) == len(one_shared.instrs), (
            name
        )  # each body keeps its own copy count
        out_p = interp.run(reverse(one_plain, name), points, params)
        out_s = interp.run(reverse(one_shared, name), points, params)
        for key in out_p:
            assert torch.equal(out_p[key], out_s[key]), (name, key)
