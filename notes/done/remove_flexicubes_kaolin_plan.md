# Plan: Remove FlexiCubes, Kaolin, and Tet Mesh Dead Code

## Context
The `torchcad/flexicubes/` module was deleted previously but references remain throughout the codebase (194+ mentions across 24 files). Since flexicubes was the only backend supporting tet mesh output, all tet-related code is now dead. Kaolin references exist only in documentation/comments (no actual imports). This cleanup removes all dead references and simplifies the codebase to the two remaining backends: `skimage` and `diso-mc`/`diso-dmc`.

---

## Step 1: Core Module Cleanup

### `torchcad/mesh.py`
- Remove `'flexicubes'` from module docstring (line 7)
- Remove `L_dev` field from `MeshResult` (line 49)
- Remove `tets` field from `MeshResult` (line 45)
- Remove `output_type` field references to 'tet'/'both'
- Simplify `__iter__` — always returns `(vertices, faces)`, remove tets branch
- Simplify `__repr__` — remove 'tet' and 'both' branches
- Remove `extract_boundary_faces()` function entirely (lines 107-175)
- Remove `'flexicubes'` from `valid_backends` tuple (line 227)
- Remove tet/both validation block (lines 235-239) — only 'surf' remains
- Remove `output` parameter from `sdf_to_mesh()` (always 'surf')
- Remove entire `_mesh_flexicubes()` function (lines 418-523)
- Remove flexicubes dispatch branch (lines 251-256)
- Update error message in `_mesh_diso` that says "Use 'flexicubes' instead" (line 282)
- Remove `device` parameter from `sdf_to_mesh()` (was flexicubes-only)
- Remove `_select_device()` function (lines 178-190, flexicubes-only)

### `torchcad/mesh_metrics.py`
- Remove `backend` parameter from `_compute_volume_from_mesh()` — no longer needed
- Remove flexicubes ValueError check (lines 37-43)
- Remove "FlexiCubes" from docstrings (lines 18, 29, 35, 106)
- Remove `_compute_volume_from_tets()` function entirely (lines 58-94)

### `torchcad/core.py`
- Update error messages at lines 89, 129 — remove "or backend='flexicubes'"
- Update docstrings at lines 77, 120 — remove flexicubes mention

### `torchcad/program.py`
- Update `mesh()` docstring and error message (lines 901, 915) — remove flexicubes
- Update `visualize()` docstring examples (lines 959, 963) — use 'skimage'
- Update error messages in `visualize()` (lines 1005, 1022) — remove flexicubes
- Remove all `if mesh.backend == 'flexicubes':` branches in `compute_volume()` (lines 1092, 1123, 1148, 1168) — simplify to always use surface mesh volume
- Update `compute_volume()` and `compute_surface_area()` docstring examples — use 'skimage'
- Remove `output` parameter forwarding where only 'surf' is used
- Update `show()` error message in core.py (line 129)

### `torchcad/render.py`
- Update docstring examples (lines 264, 267, 380, 391) — remove flexicubes
- Remove tetmesh fallback branch in `render_mesh_result()` (lines 284-289) — always expect faces

### `torchcad/__init__.py`
- Update docstring example (line 11) — use 'skimage' instead of 'flexicubes'

### `torchcad/stdlib/__init__.py`
- Check for any flexicubes exports (likely none based on exploration)

---

## Step 2: Remove Kaolin References

### `CLAUDE.md`
- Update error message example at line ~36: change "Use device='cpu' or install Kaolin." to something like "Use backend='skimage' for CPU."

---

## Step 3: Test File Cleanup

### Delete entirely:
- `tests/core/test_tetmesh_visualization.py` — all tests depend on flexicubes tet output. The `TestBoundaryExtraction` class tests `extract_boundary_faces()` which is also being removed.

### `tests/core/test_volume_surface_area.py`
- Change `test_sphere_surface_area` (line 48): `backend='flexicubes'` → `'skimage'`
- Change `test_box_surface_area` (line 72): `backend='flexicubes'` → `'skimage'`
- Change `test_multi_body_surface_area` (line 87): `backend='flexicubes'` → `'skimage'`
- Change `test_batched_surface_area` (line 134): `backend='flexicubes'` → `'skimage'`
- Delete `test_surface_area_consistency_skimage_vs_flexicubes()` (lines 148-159) — no second backend to compare
- Change `test_error_2d_shape_surface_area` (line 180): `backend='flexicubes'` → `'skimage'`
- Delete `test_error_flexicubes_volume_not_implemented()` (lines 186-194) — dead test
- Change `test_surface_area_differentiability` (line 222): `backend='flexicubes'` → `'skimage'`
- Update module docstring (lines 1-10)

### `tests/core/test_diso.py`
- Update error match regex at lines 181, 191: change `"[Tt]etrahedral.*flexicubes"` to match the new error message (will just say tet output not supported or similar)

### `tests/core/benchmark_backends.py`
- Remove flexicubes from backends list (line 215)
- Remove flexicubes baseline comparison logic (lines 262-267)

### `tests/core/profiling/benchmark_meshing.py`
- Remove flexicubes config tuples (lines 175-176)
- Remove flexicubes comparison print (line 181)
- Remove flexicubes from backend lists (lines 230, 239)

### `tests/core/visual_tests/test_shape_grid_convergence.py`
- Remove flexicubes config (line 49)
- Remove flexicubes availability (line 72)
- Remove commented-out flexicubes references (lines 54-55)

### `tests/interactive.py`
- Remove flexicubes from comment (line 49)

### `tests/core/differentiability_tests.py`
- Change `backend='flexicubes'` to `'skimage'` at lines 28, 108, 149 (skimage isn't differentiable, but this file may need different handling — might change to diso-mc if CUDA available, or skip)

---

## Step 4: Documentation Cleanup

### Delete entirely:
- `documentation/done/flexicubes_implementation.md`

### Clean references in:
- `README.md` — remove flexicubes from backend lists, examples, feature tables
- `documentation/plan.md` — remove flexicubes mentions, update backend lists
- `documentation/research_notes.md` — remove kaolin import examples, update decisions
- `documentation/done/initial_ideas.md` — remove kaolin/flexicubes design notes
- `documentation/done/always_batched_implementation_plan.md` — update examples
- `documentation/done/strict_batching_plan.md` — update test file table
- `documentation/done/formula_implementation_plan.md` — update validation note
- `documentation/backlog/mps_bug_analysis.md` — remove flexicubes path references
- `documentation/future_brainstorming/overlap_plan.md` — update comment

---

## Step 5: Clean Stale Artifacts

- Delete `tests/__pycache__/test_flexicubes.cpython-311-pytest-9.0.2.pyc`
- Delete `tests/core/__pycache__/test_flexicubes.cpython-311-pytest-9.0.2.pyc`
- Delete `tests/core/profiling/profiles/profile_flexicubes_128.prof`
- Delete `tests/core/profiling/profiles/profile_flexicubes_128_cpu.prof`

---

## Step 6: Run All Tests & Fix Failures

Run `python -m pytest tests/ -v` from the project root and fix any remaining failures caused by:
- Stale imports of removed functions/classes
- Updated error messages not matching test assertions
- Backend parameter changes
- MeshResult field changes (L_dev, tets removed)

---

## Verification

1. `grep -r "flexicubes\|FlexiCubes\|flexi_cubes" torchcad/ tests/` → zero matches
2. `grep -r "kaolin\|Kaolin" torchcad/ tests/ CLAUDE.md` → zero matches
3. `python -m pytest tests/ -v` → all tests pass (except diso tests skipped on non-CUDA)
4. `python -c "from torchcad import CADProgram"` → import succeeds
