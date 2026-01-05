# libfive Code Structure

Reference guide for where key functionality lives in `/Users/taebersold/Code/libfive`.

## SDF Primitives & CSG Operations

**Main implementation file:**
```
libfive/stdlib/stdlib_impl.cpp
```

### CSG Operations (lines 50-121)

| Function | Line | Formula |
|----------|------|---------|
| `_union(a, b)` | 51 | `min(a, b)` |
| `intersection(a, b)` | 55 | `max(a, b)` |
| `inverse(a)` | 59 | `-a` |
| `difference(a, b)` | 63 | `max(a, -b)` |
| `offset(a, o)` | 67 | `a - o` |
| `shell(a, o)` | 75 | `difference(a, offset(a, -abs(o)))` |
| `blend_expt(a, b, m)` | 79 | `-log(exp(-m*a) + exp(-m*b)) / m` (smooth min) |
| `blend_expt_unit(a, b, r)` | 83 | `blend_expt(a, b, 2.75/r²)` (r ≈ fillet radius) |
| `blend_rough(a, b, m)` | 87 | Fast approximation of smooth blend |
| `morph(a, b, m)` | 96 | `a*(1-m) + b*m` |
| `loft(a, b, zmin, zmax)` | 100 | Blend between 2D shapes along Z |

### Shape Primitives (lines 124-330)

| Function | Line | Notes |
|----------|------|-------|
| `circle(r, center)` | 125 | `sqrt(x² + y²) - r` |
| `sphere(r, center)` | 227 | `sqrt(x² + y² + z²) - r` |
| `rectangle(a, b)` | 146 | Chebyshev distance (sharp corners) |
| `rectangle_exact(a, b)` | 164 | Euclidean distance |
| `box_mitered(a, b)` | 198 | `extrude_z(rectangle(...))` |
| `box_exact_centered(size, center)` | 206 | Euclidean box SDF |
| `rounded_box(a, b, r)` | 220 | `offset(box_exact(...), r)` |
| `cylinder_z(r, h, base)` | 240 | `extrude_z(circle(...))` |
| `cone_z(r, h, base)` | 251 | Via `cone_ang_z` |
| `torus_z(ro, ri, center)` | 310 | `sqrt((ro - sqrt(x²+y²))² + z²) - ri` |
| `half_space(norm, point)` | 232 | Dot product with normal |
| `extrude_z(t, zmin, zmax)` | 371 | `max(t, max(zmin-z, z-zmax))` |
| `gyroid(period, thickness)` | 318 | Triply-periodic minimal surface |

### Transforms (lines 378-672)

| Function | Line | Notes |
|----------|------|-------|
| `move(t, offset)` | 379 | `t.remap(x-ox, y-oy, z-oz)` |
| `rotate_x/y/z(t, angle, center)` | 452-472 | Rotation matrices via remap |
| `scale_xyz(t, s, center)` | 444 | Per-axis scaling |
| `reflect_x/y/z(t, x0)` | 384-396 | Mirror about plane |
| `symmetric_x/y/z(t)` | 414-426 | `t.remap(abs(x), y, z)` |
| `revolve_y(shape, x0)` | 585 | 2D → 3D revolution |
| `twirl_z(shape, amount, radius, center)` | 667 | Spiral deformation |
| `taper_xy_z(shape, base, h, scale, base_scale)` | 485 | Taper along axis |
| `shear_x_y(t, base, h, offset, base_offset)` | 495 | Shear deformation |

## Other Key Files

| File | Purpose |
|------|---------|
| `libfive/stdlib/libfive_stdlib.h` | C API header (function signatures) |
| `libfive/stdlib/stdlib.cpp` | C wrapper → C++ calls |
| `libfive/stdlib/stdlib_impl.hpp` | C++ function declarations |
| `libfive/bind/python/libfive/stdlib/shapes.py` | Python bindings (auto-generated) |
| `libfive/bind/python/libfive/stdlib/csg.py` | Python CSG bindings |
| `libfive/bind/python/libfive/stdlib/transforms.py` | Python transform bindings |

## Evaluation System

| File | Purpose |
|------|---------|
| `libfive/include/libfive/tree/tree.hpp` | Expression tree (DAG) |
| `libfive/include/libfive/eval/tape.hpp` | Linearized ops for evaluation |
| `libfive/include/libfive/eval/eval_array.hpp` | Batched point evaluation |
| `libfive/include/libfive/eval/eval_interval.hpp` | Interval arithmetic |
| `libfive/include/libfive/eval/eval_deriv_array.hpp` | Gradient computation |
| `libfive/include/libfive/oracle/oracle.hpp` | Extensibility for custom primitives |

## What libfive Does NOT Have

- Bezier/spline sketch primitives (would need Oracle implementation)
- Edge-specific chamfers/fillets (use `blend_*` at CSG time instead)
- B-rep style edge selection
