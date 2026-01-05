// The field-independent parts of the stages that use field values: cell centres and the keep test (stage 1),
// corner points (stage 2), the crossing search and the Hermite data (stage 5). Two kernel sets use them:
// field_kernels.cuh (compiled field: the kernels call tk_slot_* device functions) and buffer_kernels.cuh (eager
// field: the kernels write query points, torch evaluates the field, the next kernel reads the values). Both so
// compute the same points and make the same decisions from the same values.
// geo = [lo x, y, z, h x, y, z] with h the cell size at the finest resolution R.

// Slot, coordinates, cell size, centre and half diagonal of a cell of level resolution r.
__device__ __forceinline__ void cell_geometry(long long key, const scalar_t* geo, int resolution, int r, int& s,
    int xyz[3], scalar_t h[3], scalar_t c[3], scalar_t& half) {
  key_decode(key, s, xyz[0], xyz[1], xyz[2]);
  scalar_t scale = (scalar_t)(resolution / r);
  for (int a = 0; a < 3; ++a) {
    h[a] = geo[3 + a] * scale;
    c[a] = geo[a] + ((scalar_t)xyz[a] + (scalar_t)0.5) * h[a];
  }
  half = (scalar_t)0.5 * sqrt(h[0] * h[0] + h[1] * h[1] + h[2] * h[2]);
}

// L of a cell: the slot's L, or (region_res > 0, slot L > 0, level r >= region_res) the learned L of its region.
__device__ __forceinline__ scalar_t cell_lipschitz(const scalar_t* lipschitz, const scalar_t* region_L, int region_res,
    int r, int s, const int xyz[3]) {
  scalar_t L = lipschitz[s];
  if (L > 0 && region_res > 0 && r >= region_res) {
    int d = r / region_res;
    L = region_L[(((long long)s * region_res + xyz[0] / d) * region_res + xyz[1] / d) * region_res + xyz[2] / d];
  }
  return L;
}

// Lipschitz keep test: the cell can hold a zero of f if |f(centre)| <= L * half diagonal.
__device__ __forceinline__ int keep_by_lipschitz(scalar_t f, scalar_t L, scalar_t half) {
  return fabs(f) <= L * half * (scalar_t)(1 + KEEP_MARGIN);
}

// Slot and position of a corner key.
__device__ __forceinline__ void corner_point(long long key, const scalar_t* geo, int& s, scalar_t p[3]) {
  int x, y, z;
  key_decode(key, s, x, y, z);
  p[0] = geo[0] + x * geo[3];
  p[1] = geo[1] + y * geo[4];
  p[2] = geo[2] + z * geo[5];
}

__device__ __forceinline__ scalar_t secant(scalar_t a, scalar_t b, scalar_t fa, scalar_t fb) {
  scalar_t d = fb - fa;
  scalar_t t = d == 0 ? (a + b) * (scalar_t)0.5 : (a * fb - b * fa) / d;
  return fmin(fmax(t, fmin(a, b)), fmax(a, b));
}

// A bipolar edge: slot, axis, lower end p0, step to the upper end and the end values.
struct EdgeSetup {
  int s, axis;
  scalar_t p0[3], step[3], f0, f1;
};

__device__ __forceinline__ EdgeSetup edge_setup(int e, const int* edge_id, const int* upper, const long long* corners,
    const scalar_t* values, const scalar_t* geo) {
  EdgeSetup E;
  int lower = edge_id[e] / 3;
  E.axis = edge_id[e] % 3;
  int xyz[3];
  key_decode(corners[lower], E.s, xyz[0], xyz[1], xyz[2]);
  for (int a = 0; a < 3; ++a) {
    E.p0[a] = geo[a] + xyz[a] * geo[3 + a];
    E.step[a] = 0;
  }
  E.step[E.axis] = geo[3 + E.axis];
  E.f0 = values[lower];
  E.f1 = values[upper[e]];
  return E;
}

// Point at parameter t on the edge (component a).
__device__ __forceinline__ scalar_t edge_point(const EdgeSetup& E, scalar_t t, int a) {
  return E.p0[a] + t * E.step[a];
}

// Illinois (modified regula falsi) bracket on [0, 1]: true end values fa, fb and weights wa, wb.
struct Illinois {
  scalar_t a, b, fa, fb, wa, wb, side;
};

__device__ __forceinline__ Illinois illinois_start(scalar_t f0, scalar_t f1) {
  Illinois st;
  st.a = 0; st.b = 1; st.fa = f0; st.fb = f1; st.wa = f0; st.wb = f1; st.side = 0;
  return st;
}

// Next trial parameter of the bracket.
__device__ __forceinline__ scalar_t illinois_next(const Illinois& st) {
  return secant(st.a, st.b, st.wa, st.wb);
}

// The bracket after the trial tk gave the value ft.
__device__ __forceinline__ void illinois_update(Illinois& st, scalar_t tk, scalar_t ft) {
  bool with_b = (ft <= 0) == (st.fb <= 0);
  if (with_b && st.side < 0) st.wa *= (scalar_t)0.5;
  if (!with_b && st.side > 0) st.wb *= (scalar_t)0.5;
  if (with_b) { st.b = tk; st.fb = ft; st.wb = ft; } else { st.a = tk; st.fa = ft; st.wa = ft; }
  st.side = with_b ? -1 : 1;
}

// Crossing parameter: linear interpolation of the end values (steps == 0, sparsedmc rule), else the secant of the
// final bracket.
__device__ __forceinline__ scalar_t crossing_t(const EdgeSetup& E, int steps, const Illinois& st) {
  if (steps == 0) {
    scalar_t d = E.f0 - E.f1;  // sparsedmc: t = f0 / (f0 - f1 + sign-keeping eps), clamped
    scalar_t t = E.f0 / (d + (d >= 0 ? (scalar_t)1e-8 : (scalar_t)-1e-8));
    return fmin(fmax(t, (scalar_t)0), (scalar_t)1);
  }
  return secant(st.a, st.b, st.fa, st.fb);
}

// Crossing c and query point q (NORMAL_OFFSET cells inside along the edge).
__device__ __forceinline__ void crossing_and_query(const EdgeSetup& E, scalar_t t, scalar_t c[3], scalar_t q[3]) {
  scalar_t inward = E.f0 <= 0 ? -1 : 1;
  for (int a = 0; a < 3; ++a) {
    c[a] = E.p0[a] + t * E.step[a];
    q[a] = c[a] + (scalar_t)NORMAL_OFFSET * inward * E.step[a];
  }
}

// Unit normal and |gradient| from the gradient g at the query point (fallback: along the edge, inside -> outside).
__device__ __forceinline__ void store_normal(int e, const EdgeSetup& E, const scalar_t g[3], scalar_t* normal,
    scalar_t* grad_norm, int* edge_slot) {
  scalar_t inward = E.f0 <= 0 ? -1 : 1;
  scalar_t norm = sqrt(g[0] * g[0] + g[1] * g[1] + g[2] * g[2]);
  for (int a = 0; a < 3; ++a)
    normal[3 * e + a] = norm > (scalar_t)1e-12 ? g[a] / norm : (a == E.axis ? -inward : (scalar_t)0);
  grad_norm[e] = norm;
  edge_slot[e] = E.s;
}
