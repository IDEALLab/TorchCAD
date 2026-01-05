"""Tests for audit item 2: shell/inverse must reject MassDatum (Ports still ride).

`shell`/`inverse` have `DATUM_POLICY = "propagate"`, correct for `Port`
(a port's location survives shelling/inversion) but WRONG for `MassDatum`
(the solid's mass distribution changes). Both ops now call
`torchcad.datum.reject_solid_bound_datums` before copying datums onto the
result -- see `torchcad/stdlib/operations/shell.py` and `.../inverse.py`.

Classes:
    TestShellRejectsMassDatum   — YAML path (shell is YAML-dispatchable).
    TestInverseRejectsMassDatum — Python API (inverse has no YAML dispatch).
"""

import math

import pytest
import torch

from torchcad import CADProgram
from torchcad.datum import Port
from torchcad.stdlib.operations.inverse import inverse
from torchcad.stdlib.primitives import sphere


def _bounds(resolution=64, batch_size=1, half_extent=3.0):
    return {
        "x": [-half_extent, half_extent],
        "y": [-half_extent, half_extent],
        "z": [-half_extent, half_extent],
        "resolution": resolution,
        "batch_size": batch_size,
    }


def _config(shapes, output, **bounds_kwargs):
    return {
        "name": "shell_inverse_reject_test",
        "bounds": _bounds(**bounds_kwargs),
        "shapes": shapes,
        "output": output,
    }


# ─── TestShellRejectsMassDatum ────────────────────────────────────────────────


class TestShellRejectsMassDatum:
    def test_shell_with_massive_child_raises(self):
        shapes = {
            "base": {
                "type": "sphere",
                "radius": 1.0,
                "center": [0.0, 0.0, 0.0],
                "density": 1000.0,
            },
            "shelled": {"type": "shell", "shape": "base", "thickness": 0.2},
        }
        prog = CADProgram(_config(shapes, output="shelled"), {})
        with pytest.raises(ValueError, match="shell.*changes the solid"):
            prog.mass_properties(mesher="sparse-dmc")

    def test_shell_of_massive_free_child_still_propagates_ports(self):
        base = sphere(
            radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0, 0.0]])
        )
        from torchcad.stdlib.operations.add_port import add_port
        from torchcad.stdlib.operations.shell import shell

        ported = add_port(
            base,
            name="tip",
            origin=torch.tensor([[1.0, 0.0, 0.0]]),
            direction=torch.tensor([[1.0, 0.0, 0.0]]),
        )
        shelled = shell(ported, thickness=0.2)
        assert "tip" in shelled.datums
        assert isinstance(shelled.datums["tip"], Port)
        assert torch.allclose(
            shelled.datums["tip"].origin, torch.tensor([[1.0, 0.0, 0.0]])
        )

    def test_density_on_shell_result_node_measures_hollow_sphere(self):
        radius, thickness, density = 1.0, 0.2, 1000.0
        shapes = {
            "base": {"type": "sphere", "radius": radius, "center": [0.0, 0.0, 0.0]},
            "shelled": {
                "type": "shell",
                "shape": "base",
                "thickness": thickness,
                "density": density,
            },
        }
        prog = CADProgram(_config(shapes, output="shelled"), {})
        report = prog.mass_properties(mesher="sparse-dmc", resolution=96)

        inner_r = radius - thickness
        expected_volume = 4.0 / 3.0 * math.pi * (radius**3 - inner_r**3)
        expected_mass = expected_volume * density
        assert report.total_mass.item() == pytest.approx(expected_mass, rel=0.05)
        assert torch.allclose(
            report.total_cg, torch.zeros_like(report.total_cg), atol=1e-2
        )


# ─── TestInverseRejectsMassDatum ───────────────────────────────────────────────


class TestInverseRejectsMassDatum:
    """`inverse` has no YAML dispatch (see its module docstring) -- exercised
    via the Python API directly, same as `shell`'s underlying stdlib op."""

    def test_inverse_with_massive_child_raises(self):
        from torchcad.measure.moments import MASS_DATUM_PREFIX, MassDatum

        base = sphere(
            radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0, 0.0]])
        )
        base.name = "base"
        base.density = 1000.0
        base.datums = {**base.datums, f"{MASS_DATUM_PREFIX}base": MassDatum("base")}

        with pytest.raises(ValueError, match="inverse.*changes the solid"):
            inverse(base)

    def test_inverse_of_massive_free_child_still_propagates_ports(self):
        from torchcad.stdlib.operations.add_port import add_port

        base = sphere(
            radius=torch.tensor([[1.0]]), center=torch.tensor([[0.0, 0.0, 0.0]])
        )
        ported = add_port(
            base,
            name="tip",
            origin=torch.tensor([[1.0, 0.0, 0.0]]),
            direction=torch.tensor([[1.0, 0.0, 0.0]]),
        )
        inverted = inverse(ported)
        assert "tip" in inverted.datums
        assert isinstance(inverted.datums["tip"], Port)
