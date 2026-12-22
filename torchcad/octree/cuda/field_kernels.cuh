// Octree mesher kernels that evaluate the compiled field through tk_slot_value / tk_slot_value_grad / tk_slot_bound
// (declared in source.py, defined by the program's field chunks and linked in), so every thread calls the field
// of its own slot. The field-independent parts are in field_core.cuh (shared with buffer_kernels.cuh).

__device__ __forceinline__ scalar_t slot_value(const int* slot_body, const int* slot_design, const scalar_t* params,
    int n_params, int s, scalar_t x, scalar_t y, scalar_t z) {
  scalar_t f;
  tk_slot_value(slot_body[s], x, y, z, params, slot_design[s], n_params, &f);
  return f;
}

// Stage 1: keep a cell of resolution r if it can hold a zero of f. Per slot: lipschitz[s] > 0 is a
// Lipschitz constant (keep if |f(centre)| <= L * half diagonal); lipschitz[s] <= 0 uses the compiled
// enclosure (tk_slot_bound, compiler/bounds: |f - v| <= L * r on the cell; keep unless |v| > L * r + margin).
// Region L (region_res > 0, heuristic): at levels r >= region_res a cell of a slot with L > 0 uses
// region_L[s, region] (an R^3 grid, R = region_res) in place of lipschitz[s].
// centre (null on all but the last level): f at the centre (thin-part check, reference.thin_cells); not fb[0],
// the middle of an interval, which is not f there and can be inf.
extern "C" __global__ void oct_keep(const long long* keys, const int* count, int cap, const scalar_t* geo,
    int resolution, int r, const scalar_t* lipschitz, scalar_t eps, const scalar_t* region_L, int region_res,
    const int* slot_body, const int* slot_design, const scalar_t* params, int n_params, int* flags,
    scalar_t* centre) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  bool valid = t < cap && t < count[0];
  int s = 0, xyz[3] = {0, 0, 0};
  scalar_t h[3] = {1, 1, 1}, c[3] = {0, 0, 0}, half = 0, f = 0;
  if (valid) {
    cell_geometry(keys[t], geo, resolution, r, s, xyz, h, c, half);
    if (lipschitz[s] > 0 || centre) f = slot_value(slot_body, slot_design, params, n_params, s, c[0], c[1], c[2]);
  }
  if (t >= cap) return;
  if (!valid) { flags[t] = 0; return; }
  if (centre) centre[t] = f;
  scalar_t L = cell_lipschitz(lipschitz, region_L, region_res, r, s, xyz);
  if (L > 0) {
    flags[t] = keep_by_lipschitz(f, L, half);
    return;
  }
  scalar_t fb[2];
  tk_slot_bound(slot_body[s], c[0], c[1], c[2], params, slot_design[s], n_params, half, fb);
  flags[t] = !(fabs(fb[0]) > fb[1] * half * (scalar_t)(1 + BOUND_ROUNDING) + eps);
}

// Stage 2: field at each unique corner.
extern "C" __global__ void oct_corner_values(const long long* corners, const int* ucount, int ucap, const scalar_t* geo,
    const int* slot_body, const int* slot_design, const scalar_t* params, int n_params, scalar_t* values) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= ucap) return;
  if (t >= ucount[0]) { values[t] = 1; return; }
  int s;
  scalar_t p[3];
  corner_point(corners[t], geo, s, p);
  values[t] = slot_value(slot_body, slot_design, params, n_params, s, p[0], p[1], p[2]);
}

// Stage 5: crossing (linear, then `steps` Illinois steps), query point a little inside, normal and |gradient|.
extern "C" __global__ void oct_hermite(const int* edge_id, const int* upper, const int* ecount, int ecap,
    const long long* corners, const scalar_t* values, const scalar_t* geo, int steps, const int* slot_body,
    const int* slot_design, const scalar_t* params, int n_params, scalar_t* crossing, scalar_t* query,
    scalar_t* normal, scalar_t* grad_norm, int* edge_slot) {
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= ecap || e >= ecount[0]) return;
  EdgeSetup E = edge_setup(e, edge_id, upper, corners, values, geo);
  Illinois st = illinois_start(E.f0, E.f1);
  for (int k = 0; k < steps; ++k) {
    scalar_t tk = illinois_next(st);
    scalar_t ft = slot_value(slot_body, slot_design, params, n_params, E.s, edge_point(E, tk, 0), edge_point(E, tk, 1),
                             edge_point(E, tk, 2));
    illinois_update(st, tk, ft);
  }
  scalar_t c[3], q[3];
  crossing_and_query(E, crossing_t(E, steps, st), c, q);
  scalar_t f, g[3];
  tk_slot_value_grad(slot_body[E.s], q[0], q[1], q[2], params, slot_design[E.s], n_params, &f, g);
  for (int a = 0; a < 3; ++a) {
    crossing[3 * e + a] = c[a];
    query[3 * e + a] = q[a];
  }
  store_normal(e, E, g, normal, grad_norm, edge_slot);
}
