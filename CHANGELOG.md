# Changelog

## Unreleased

### Added

- `CADProgram.compute_volume` and `CADProgram.compute_surface_area` take the mesh as an optional argument. Without a
  mesh, they call `prog.mesh()` with its default settings and print a warning.

### Fixed

- The `aero` extra requires `neuralfoil<0.4`. NeuralFoil 0.4 has a new model that the torch port does not read yet.

## 0.1.0

First public release.

### Breaking changes relative to pre-release versions

These names were removed. They do not warn. Using them is an error.

- The mesher `skimage` and the dependency `scikit-image`. Use `mesher="octree"` (the default) or
  `mesher="sparse-dmc"`. Both round the resolution up to a power of 2.
- `CADProgram.intersection_min` and `measure.sdf_intersection_min`. Use a `type: interference` constraint and
  `CADProgram.evaluate_interferences`.
- `CADProgram.intersection_min_along_path`, `CADProgram.intersection_min_along_sequence`,
  `measure.sdf_intersection_min_along_path` and `measure.sdf_intersection_min_along_sequence`. Use a
  `type: interference` constraint with `path:`. The result holds the deepest point and its path time.
- `measure.sdf_containment`. Use `measure.sdf_overlap_integral` with `relation="contain"`.
- `CADProgram.visualize_intersection_along_path`. Use `CADProgram.visualize_path` to see the motion. There is no
  replacement for the picture of the worst pose.
- The argument `backend=` as the name of the mesher. Use `mesher=`. In `CADProgram.mesh`, `volume_mesh` and
  `point_cloud`, `backend=` selects the field evaluation (`"compiled"` or `"eager"`).
- The argument `field_backend=`. Use `backend=`.
- The command line option `--backend`. Use `--mesher`.
- The shape types `formula2d` and `formula3d`. Build the shape from the other shape types and operations.
- The export of CAD programs as PyTorch Geometric graphs: `torchcad.graph`, `CADProgram.load_from_graph`,
  `CADProgram.show_graph`, `CADProgram.save_graph`, the extra `[graph]` and the YAML key `constants:` (it was read by the
  graph export only). There is no replacement.
- `sdf_overlap_integral_swept` in the top-level package. Use a `type: interference` constraint with `path:`. The
  function stays in `torchcad.measure.overlap`.

One default changed: `torchcad snapshot` and `torchcad visualize-path` now use the `octree` mesher.
