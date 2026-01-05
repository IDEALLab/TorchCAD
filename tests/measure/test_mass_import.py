"""Tests for mass_properties() across import: boundaries (import-gap fix).

Massive parts (density/material/mass_properties) declared inside a
sub-program loaded via `import:` are otherwise invisible to
CADProgram.mass_properties() -- see CADProgram._merge_imported_massive_parts
and _namespace_import_mass_datums in torchcad/program.py.

Classes:
    TestFlatAssembly     -- two imported files, each declaring density;
                             namespaced part names, total == sum, world CG
                             correct under a parent-level translate.
    TestNameCollision    -- two imports whose inner node shares a name
                             ("body") don't collide (MassDatum namespacing).
    TestOwnBoundsMeshing -- a sub-part meshes over its OWN bounds/resolution,
                             not the parent's (parent bounds too tiny/coarse
                             to contain the part before pose).
    TestNestedImport      -- a sub-program that itself imports a file with
                             massive parts raises a clear v1-scope error.
    TestErrors           -- unknown namespaced part name.

Uses tmp_path to write real YAML files on disk (import: resolves relative to
the loading file's directory -- see tests/core/test_assembly.py for the
fixture-file precedent this mirrors, minus the on-disk fixtures/ dir).
"""

import math
from pathlib import Path

import pytest
import torch

from torchcad.program import CADProgram

RESOLUTION = 48


def _sphere_yaml(radius: float, density: float, resolution: int = RESOLUTION) -> str:
    return f"""\
name: sub
bounds:
  x: [-2.0, 2.0]
  y: [-2.0, 2.0]
  z: [-2.0, 2.0]
  resolution: {resolution}
  batch_size: 1
shapes:
  body:
    type: sphere
    radius: {radius}
    center: [0.0, 0.0, 0.0]
    density: {density}
output: body
"""


def _write(path: Path, text: str) -> Path:
    path.write_text(text)
    return path


# ─── TestFlatAssembly ───────────────────────────────────────────────────────


class TestFlatAssembly:
    def test_namespaced_parts_discovered_and_summed(self, tmp_path):
        _write(tmp_path / "fus.yaml", _sphere_yaml(radius=0.5, density=1000.0))
        _write(tmp_path / "wing.yaml", _sphere_yaml(radius=0.3, density=2000.0))
        main = _write(
            tmp_path / "main.yaml",
            """\
name: main
import:
  fus: fus.yaml
  wg: wing.yaml
bounds:
  x: [-5.0, 5.0]
  y: [-5.0, 5.0]
  z: [-5.0, 5.0]
  resolution: 48
  batch_size: 1
shapes:
  wg_moved:
    type: translate
    shape: wg.body
    offset: [2.0, 0.0, 0.0]
output: [fus.body, wg_moved]
""",
        )
        prog = CADProgram.load_from_yaml(main)
        report = prog.mass_properties(mesher="sparse-dmc")

        # Reported under the DECLARING node's namespaced name (wg.body), not
        # the parent-side wrapper name (wg_moved) that poses it -- same
        # convention as a local part reported under its declaring name
        # regardless of which output node wraps it (see test_mass_report.py
        # TestTransformChain).
        assert set(report.parts) == {"fus.body", "wg.body"}

        fus_volume = 4.0 / 3.0 * math.pi * 0.5**3
        wing_volume = 4.0 / 3.0 * math.pi * 0.3**3
        expected_fus_mass = fus_volume * 1000.0
        expected_wing_mass = wing_volume * 2000.0
        expected_total = expected_fus_mass + expected_wing_mass

        assert report.part_mass["fus.body"].item() == pytest.approx(
            expected_fus_mass, rel=0.05
        )
        assert report.part_mass["wg.body"].item() == pytest.approx(
            expected_wing_mass, rel=0.05
        )
        assert report.total_mass.item() == pytest.approx(expected_total, rel=0.05)

        # total == sum of parts (exactly, not just approximately -- Moments
        # composition is plain addition).
        summed = report.part_mass["fus.body"] + report.part_mass["wg.body"]
        assert torch.allclose(report.total_mass, summed)

        # world CG: the parent poses the wing import via translate([2,0,0]);
        # the fuselage import sits at its own local origin, unposed.
        assert torch.allclose(report.part_cg["fus.body"], torch.zeros(1, 3), atol=5e-2)
        assert torch.allclose(
            report.part_cg["wg.body"],
            torch.tensor([[2.0, 0.0, 0.0]]),
            atol=5e-2,
        )

    def test_shapes_filter_accepts_namespaced_name(self, tmp_path):
        _write(tmp_path / "fus.yaml", _sphere_yaml(radius=0.5, density=1000.0))
        main = _write(
            tmp_path / "main.yaml",
            """\
name: main
import:
  fus: fus.yaml
bounds:
  x: [-5.0, 5.0]
  y: [-5.0, 5.0]
  z: [-5.0, 5.0]
  resolution: 48
  batch_size: 1
output: fus.body
""",
        )
        prog = CADProgram.load_from_yaml(main)
        report = prog.mass_properties(shapes=["fus.body"], mesher="sparse-dmc")
        assert set(report.parts) == {"fus.body"}


# ─── TestNameCollision ──────────────────────────────────────────────────────


class TestNameCollision:
    def test_two_imports_same_inner_node_name(self, tmp_path):
        """Two imports of files that both declare an inner node 'body'.

        Without MassDatum namespacing, both parts' MassDatum.name would
        collide ('body'), triggering a false "instanced" error or
        mis-attributed moments. Namespacing (ns.body) keeps them distinct.
        """
        _write(tmp_path / "sphere.yaml", _sphere_yaml(radius=0.5, density=1000.0))
        main = _write(
            tmp_path / "main.yaml",
            """\
name: main
import:
  a: sphere.yaml
  b: sphere.yaml
bounds:
  x: [-5.0, 5.0]
  y: [-5.0, 5.0]
  z: [-5.0, 5.0]
  resolution: 48
  batch_size: 1
shapes:
  b_moved:
    type: translate
    shape: b.body
    offset: [3.0, 0.0, 0.0]
output: [a.body, b_moved]
""",
        )
        prog = CADProgram.load_from_yaml(main)
        report = prog.mass_properties(mesher="sparse-dmc")

        assert set(report.parts) == {"a.body", "b.body"}
        assert torch.allclose(report.part_cg["a.body"], torch.zeros(1, 3), atol=5e-2)
        assert torch.allclose(
            report.part_cg["b.body"],
            torch.tensor([[3.0, 0.0, 0.0]]),
            atol=5e-2,
        )
        # Same file, same density/radius -> same mass for both instances.
        assert report.part_mass["a.body"].item() == pytest.approx(
            report.part_mass["b.body"].item(), rel=1e-3
        )


# ─── TestOwnBoundsMeshing ───────────────────────────────────────────────────


class TestOwnBoundsMeshing:
    def test_subpart_meshes_over_its_own_bounds_not_parents(self, tmp_path):
        """Parent bounds are far too tiny/coarse to mesh the part directly;
        correctness here proves the part meshed via ITS OWN sub-program
        bounds/resolution, not the parent's."""
        _write(tmp_path / "fus.yaml", _sphere_yaml(radius=0.5, density=1000.0))
        main = _write(
            tmp_path / "main.yaml",
            """\
name: main
import:
  fus: fus.yaml
bounds:
  x: [-0.01, 0.01]
  y: [-0.01, 0.01]
  z: [-0.01, 0.01]
  resolution: 8
  batch_size: 1
output: fus.body
""",
        )
        prog = CADProgram.load_from_yaml(main)
        report = prog.mass_properties(mesher="sparse-dmc")

        expected_mass = 4.0 / 3.0 * math.pi * 0.5**3 * 1000.0
        assert report.total_mass.item() == pytest.approx(expected_mass, rel=0.05)


# ─── TestNestedImport ───────────────────────────────────────────────────────


class TestNestedImport:
    def test_nested_import_with_massive_parts_raises(self, tmp_path):
        _write(tmp_path / "fus.yaml", _sphere_yaml(radius=0.5, density=1000.0))
        _write(
            tmp_path / "nested_child.yaml",
            """\
name: nested_child
import:
  fus: fus.yaml
bounds:
  x: [-3.0, 3.0]
  y: [-3.0, 3.0]
  z: [-3.0, 3.0]
  resolution: 48
  batch_size: 1
output: fus.body
""",
        )
        main = _write(
            tmp_path / "main.yaml",
            """\
name: main
import:
  child: nested_child.yaml
bounds:
  x: [-5.0, 5.0]
  y: [-5.0, 5.0]
  z: [-5.0, 5.0]
  resolution: 48
  batch_size: 1
output: child.fus.body
""",
        )
        prog = CADProgram.load_from_yaml(main)
        with pytest.raises(ValueError, match="[Oo]ne level of import"):
            prog.mass_properties(mesher="sparse-dmc")

    def test_nested_import_without_massive_parts_is_fine(self, tmp_path):
        """A nested import chain that declares no massive parts anywhere
        shouldn't be penalized by the v1 one-level restriction -- it's only
        a problem when a grandchild actually has mass metadata to lose."""
        _write(
            tmp_path / "plain.yaml",
            """\
name: plain
bounds:
  x: [-2.0, 2.0]
  y: [-2.0, 2.0]
  z: [-2.0, 2.0]
  resolution: 32
  batch_size: 1
shapes:
  body: {type: sphere, radius: 0.4, center: [0.0, 0.0, 0.0]}
output: body
""",
        )
        _write(
            tmp_path / "nested_child.yaml",
            """\
name: nested_child
import:
  plain: plain.yaml
bounds:
  x: [-3.0, 3.0]
  y: [-3.0, 3.0]
  z: [-3.0, 3.0]
  resolution: 32
  batch_size: 1
shapes:
  motor:
    type: sphere
    radius: 0.1
    center: [0.0, 0.0, 0.0]
    density: 1000.0
output: [plain.body, motor]
""",
        )
        main = _write(
            tmp_path / "main.yaml",
            """\
name: main
import:
  child: nested_child.yaml
bounds:
  x: [-5.0, 5.0]
  y: [-5.0, 5.0]
  z: [-5.0, 5.0]
  resolution: 32
  batch_size: 1
output: child.motor
""",
        )
        prog = CADProgram.load_from_yaml(main)
        report = prog.mass_properties(mesher="sparse-dmc")
        assert set(report.parts) == {"child.motor"}


# ─── TestErrors ─────────────────────────────────────────────────────────────


class TestErrors:
    def test_unknown_namespaced_shape_name_raises(self, tmp_path):
        _write(tmp_path / "fus.yaml", _sphere_yaml(radius=0.5, density=1000.0))
        main = _write(
            tmp_path / "main.yaml",
            """\
name: main
import:
  fus: fus.yaml
bounds:
  x: [-5.0, 5.0]
  y: [-5.0, 5.0]
  z: [-5.0, 5.0]
  resolution: 48
  batch_size: 1
output: fus.body
""",
        )
        prog = CADProgram.load_from_yaml(main)
        with pytest.raises(ValueError, match="declare no mass metadata"):
            prog.mass_properties(shapes=["fus.nonexistent"], mesher="sparse-dmc")
