// Octree mesher kernels for a field evaluated outside the kernels (an eager torch field). A stage that needs field
// values is split in two: one kernel writes the query points (and their slots) to a buffer, the host evaluates the
// field there, the next kernel reads the values. Same points and decisions as field_kernels.cuh (field_core.cuh).
// Eager slots always use a Lipschitz L (no enclosure).

// Stage 1a: centre and slot of each cell of level resolution r.
extern "C" __global__ void oct_keep_points(const long long* keys, const int* count, int cap, const scalar_t* geo,
    int resolution, int r, scalar_t* points, int* point_slot) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= cap || t >= count[0]) return;
  int s, xyz[3];
  scalar_t h[3], c[3], half;
  cell_geometry(keys[t], geo, resolution, r, s, xyz, h, c, half);
  for (int a = 0; a < 3; ++a) points[3 * t + a] = c[a];
  point_slot[t] = s;
}

// Stage 1b: keep test from the centre values f (L per slot, or per region at levels r >= region_res).
extern "C" __global__ void oct_keep_values(const long long* keys, const int* count, int cap, const scalar_t* geo,
    int resolution, int r, const scalar_t* lipschitz, const scalar_t* region_L, int region_res, const scalar_t* f,
    int* flags) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= cap) return;
  if (t >= count[0]) { flags[t] = 0; return; }
  int s, xyz[3];
  scalar_t h[3], c[3], half;
  cell_geometry(keys[t], geo, resolution, r, s, xyz, h, c, half);
  flags[t] = keep_by_lipschitz(f[t], cell_lipschitz(lipschitz, region_L, region_res, r, s, xyz), half);
}

// Stage 2a: position and slot of each unique corner.
extern "C" __global__ void oct_corner_points(const long long* corners, const int* ucount, int ucap, const scalar_t* geo,
    scalar_t* points, int* point_slot) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= ucap || t >= ucount[0]) return;
  int s;
  scalar_t p[3];
  corner_point(corners[t], geo, s, p);
  for (int a = 0; a < 3; ++a) points[3 * t + a] = p[a];
  point_slot[t] = s;
}

// Stage 5a: Illinois bracket of each edge (state [ecap, 8]: a, b, fa, fb, wa, wb, side, trial t) and its first
// trial point (steps > 0).
extern "C" __global__ void oct_hermite_start(const int* edge_id, const int* upper, const int* ecount, int ecap,
    const long long* corners, const scalar_t* values, const scalar_t* geo, scalar_t* state, scalar_t* points,
    int* point_slot) {
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= ecap || e >= ecount[0]) return;
  EdgeSetup E = edge_setup(e, edge_id, upper, corners, values, geo);
  Illinois st = illinois_start(E.f0, E.f1);
  scalar_t tk = illinois_next(st);
  scalar_t* out = state + 8 * e;
  out[0] = st.a; out[1] = st.b; out[2] = st.fa; out[3] = st.fb; out[4] = st.wa; out[5] = st.wb; out[6] = st.side;
  out[7] = tk;
  for (int a = 0; a < 3; ++a) points[3 * e + a] = edge_point(E, tk, a);
  point_slot[e] = E.s;
}

// Stage 5b: update the bracket with the value ft at the trial point; write the next trial point.
extern "C" __global__ void oct_hermite_step(const int* edge_id, const int* upper, const int* ecount, int ecap,
    const long long* corners, const scalar_t* values, const scalar_t* geo, scalar_t* state, const scalar_t* ft,
    scalar_t* points) {
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= ecap || e >= ecount[0]) return;
  EdgeSetup E = edge_setup(e, edge_id, upper, corners, values, geo);
  scalar_t* io = state + 8 * e;
  Illinois st;
  st.a = io[0]; st.b = io[1]; st.fa = io[2]; st.fb = io[3]; st.wa = io[4]; st.wb = io[5]; st.side = io[6];
  illinois_update(st, io[7], ft[e]);
  scalar_t tk = illinois_next(st);
  io[0] = st.a; io[1] = st.b; io[2] = st.fa; io[3] = st.fb; io[4] = st.wa; io[5] = st.wb; io[6] = st.side;
  io[7] = tk;
  for (int a = 0; a < 3; ++a) points[3 * e + a] = edge_point(E, tk, a);
}

// Stage 5c: crossing and query point of each edge (steps: Illinois steps done; the state holds the bracket).
extern "C" __global__ void oct_hermite_query(const int* edge_id, const int* upper, const int* ecount, int ecap,
    const long long* corners, const scalar_t* values, const scalar_t* geo, int steps, const scalar_t* state,
    scalar_t* crossing, scalar_t* query, int* edge_slot) {
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= ecap || e >= ecount[0]) return;
  EdgeSetup E = edge_setup(e, edge_id, upper, corners, values, geo);
  Illinois st = illinois_start(E.f0, E.f1);
  if (steps > 0) {
    const scalar_t* io = state + 8 * e;
    st.a = io[0]; st.b = io[1]; st.fa = io[2]; st.fb = io[3]; st.wa = io[4]; st.wb = io[5]; st.side = io[6];
  }
  scalar_t c[3], q[3];
  crossing_and_query(E, crossing_t(E, steps, st), c, q);
  for (int a = 0; a < 3; ++a) {
    crossing[3 * e + a] = c[a];
    query[3 * e + a] = q[a];
  }
  edge_slot[e] = E.s;
}

// Stage 5d: normal and |gradient| from the gradient [ecap, 3] at the query points.
extern "C" __global__ void oct_hermite_normal(const int* edge_id, const int* upper, const int* ecount, int ecap,
    const long long* corners, const scalar_t* values, const scalar_t* geo, const scalar_t* grad, scalar_t* normal,
    scalar_t* grad_norm, int* edge_slot) {
  int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= ecap || e >= ecount[0]) return;
  EdgeSetup E = edge_setup(e, edge_id, upper, corners, values, geo);
  scalar_t g[3] = {grad[3 * e], grad[3 * e + 1], grad[3 * e + 2]};
  store_normal(e, E, g, normal, grad_norm, edge_slot);
}
