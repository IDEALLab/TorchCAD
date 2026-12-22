"""with_params makes the same program as a fresh CADProgram (it skips only the repeated config checks)."""

from pathlib import Path

import pytest
import torch

from torchcad.program import CADProgram

ROOT = Path(__file__).resolve().parents[2]
LIDAR = ROOT / "tests" / "programs" / "core" / "yaml" / "lidar_module.yaml"
ASSEMBLY = ROOT / "tests" / "core" / "fixtures" / "assembly_basic.yaml"


def _fields(prog: CADProgram, points: torch.Tensor) -> dict[str, torch.Tensor]:
    names: list[str | None] = [*prog.body_names] or [None]
    return {str(n): prog.get_shape(n)(points) for n in names}


@pytest.mark.parametrize("batch", [1, 4])
def test_with_params_equals_fresh_program(batch: int) -> None:
    """Same fields, bounds and batch as CADProgram(config, params); the compiled cache is shared."""
    prog = CADProgram.load_from_yaml(LIDAR)
    name = "lens_252_radius"
    value = torch.full((batch, 1), float(prog.params[name]) + 1.0)
    derived = prog.with_params(**{name: value})
    fresh = CADProgram(derived.config, derived.params, yaml_path=LIDAR)
    points = torch.rand(256, 3, generator=torch.Generator().manual_seed(0)) * 80 - 40
    for body, field in _fields(derived, points).items():
        assert torch.equal(field, _fields(fresh, points)[body])
    assert derived.batch_size == fresh.batch_size == batch
    assert (derived.xyz_min, derived.xyz_max, derived.resolution) == (
        fresh.xyz_min,
        fresh.xyz_max,
        fresh.resolution,
    )
    assert derived._compiled is prog._compiled
    assert prog.config["bounds"]["batch_size"] == 1  # a new batch copies the config


def test_with_params_namespaced_and_bindings() -> None:
    """Namespaced overrides reach the sub-program; with_bindings without overrides keeps the program."""
    prog = CADProgram.load_from_yaml(ASSEMBLY)
    prog.get_shape("sph.ball")
    derived = prog.with_params(**{"sph.radius": torch.full((1, 1), 0.7)})
    assert derived._sub_programs["sph"].params["radius"].item() == pytest.approx(0.7)
    assert derived._sub_programs["box"] is prog._sub_programs["box"]
    same = prog.with_bindings()
    points = torch.rand(64, 3, generator=torch.Generator().manual_seed(0))
    for body, field in _fields(same, points).items():
        assert torch.equal(field, _fields(prog, points)[body])


def test_with_params_batch_mismatch_still_raises() -> None:
    """The batch check of with_params is unchanged."""
    prog = CADProgram.load_from_yaml(LIDAR).with_params(
        lens_252_radius=torch.ones(3, 1)
    )
    with pytest.raises(ValueError, match="Batch size mismatch"):
        prog.with_params(lens_252_conic=torch.ones(2, 1))
