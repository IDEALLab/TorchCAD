// Op semantics for the CUDA backend.
// Every function must match the torch function of the same op in torchcad/compiler/ops.py bit for bit.
// scalar_t is defined by the runtime (float or double) before this file.
// The runtime compiles with --fmad=false, so a * b + c rounds twice, like eager torch.

// Iterate bodies (emit_cuda.body_lines): one function per distinct body, not inlined into each loop.
#define TK_FN static __device__ __noinline__

__device__ __forceinline__ scalar_t tk_add(scalar_t a, scalar_t b) { return a + b; }
__device__ __forceinline__ scalar_t tk_sub(scalar_t a, scalar_t b) { return a - b; }
__device__ __forceinline__ scalar_t tk_mul(scalar_t a, scalar_t b) { return a * b; }
__device__ __forceinline__ scalar_t tk_div(scalar_t a, scalar_t b) { return a / b; }
__device__ __forceinline__ scalar_t tk_neg(scalar_t a) { return -a; }
__device__ __forceinline__ scalar_t tk_abs(scalar_t a) { return fabs(a); }
// torch.sign: -1, 0, 1, and 0 for NaN.
__device__ __forceinline__ scalar_t tk_sign(scalar_t a) { return a > 0 ? (scalar_t)1 : (a < 0 ? (scalar_t)-1 : (scalar_t)0); }

// NaN in gives NaN out (fmin / fmax do not do this). Rules at a tie of -0 and +0, measured
// in tests/test_ops.py: minimum gives -0, maximum gives +0, clamp keeps the input,
// max over a dim keeps the first of equal values.
__device__ __forceinline__ scalar_t tk_min(scalar_t a, scalar_t b) {
  if (a != a) return a;
  if (b != b) return b;
  if (a == b) return signbit(a) ? a : b;
  return a < b ? a : b;
}
__device__ __forceinline__ scalar_t tk_max(scalar_t a, scalar_t b) {
  if (a != a) return a;
  if (b != b) return b;
  if (a == b) return signbit(a) ? b : a;
  return a > b ? a : b;
}
__device__ __forceinline__ scalar_t tk_clamp_min(scalar_t a, scalar_t m) { return (a != a || a >= m) ? a : m; }
__device__ __forceinline__ scalar_t tk_clamp_max(scalar_t a, scalar_t m) { return (a != a || a <= m) ? a : m; }
// Keep a unless b is strictly larger (smaller) or NaN; a NaN a stays. A chain gives max(dim) / min(dim).
__device__ __forceinline__ scalar_t tk_max_first(scalar_t a, scalar_t b) { return (a != a || a >= b) ? a : b; }
__device__ __forceinline__ scalar_t tk_min_first(scalar_t a, scalar_t b) { return (a != a || a <= b) ? a : b; }

__device__ __forceinline__ scalar_t tk_floor(scalar_t a) { return floor(a); }
__device__ __forceinline__ scalar_t tk_cos(scalar_t a) { return cos(a); }
__device__ __forceinline__ scalar_t tk_sin(scalar_t a) { return sin(a); }
__device__ __forceinline__ scalar_t tk_tan(scalar_t a) { return tan(a); }
__device__ __forceinline__ scalar_t tk_exp(scalar_t a) { return exp(a); }
// torch pow(x, 2) on CUDA computes x * x.
__device__ __forceinline__ scalar_t tk_square(scalar_t a) { return a * a; }
__device__ __forceinline__ scalar_t tk_sqrt(scalar_t a) { return sqrt(a); }
__device__ __forceinline__ scalar_t tk_log(scalar_t a) { return log(a); }
// torch.reciprocal on CUDA computes 1 / a.
__device__ __forceinline__ scalar_t tk_reciprocal(scalar_t a) { return (scalar_t)1 / a; }
// torch.atan2 and torch.pow (both tensors) on CUDA call the libm function (atan2f / powf in fp32).
// Known deviation: fp64 pow differs by 1 ulp for ~6 in a million inputs, because torch's nvcc build
// contracts mul + add into FMA inside libdevice pow and we compile with --fmad=false.
__device__ __forceinline__ scalar_t tk_atan2(scalar_t a, scalar_t b) { return atan2(a, b); }
__device__ __forceinline__ scalar_t tk_pow(scalar_t a, scalar_t b) { return pow(a, b); }
__device__ __forceinline__ scalar_t tk_detach(scalar_t a) { return a; }
__device__ __forceinline__ scalar_t tk_id(scalar_t a) { return a; }

// Variadic helpers without local arrays: NVVM can keep a local array in the stack frame (index not folded) and
// give its slot to a live iterate carry store st{k}, which then reads overwritten values (seen with tk_cross in
// stingray_uav's VJP after a reorder). Each helper below keeps the arithmetic order of the array version.
// tk_at<I>(xs...): argument I (compile time). tk_pick(j, xs...): argument j (run time, selects).
template <int I, typename T0, typename... T>
__device__ __forceinline__ scalar_t tk_at(T0 x0, T... xs) {
  if constexpr (I == 0) return x0; else return tk_at<I - 1>(xs...);
}
template <typename T0, typename... T>
__device__ __forceinline__ scalar_t tk_pick(int j, T0 x0, T... xs) {
  if constexpr (sizeof...(xs) == 0) return x0; else return j == 0 ? (scalar_t)x0 : tk_pick(j - 1, xs...);
}
__device__ constexpr int tk_pow2_at_least(int k) { return k <= 1 ? 1 : 2 * tk_pow2_at_least((k + 1) / 2); }

// torch.logsumexp over an outer dim on CUDA (measured):
// m = max (NaN wins), m = 0 if m is +-inf, then log(sum(exp(x - m))) + m.
// The sum keeps 4 accumulators (element i goes to accumulator i % 4), then adds them in order.
template <int I, int K, typename... T>
__device__ __forceinline__ scalar_t tk_lse_max(scalar_t m, T... xs) {  // m = tk_max(m, x_i) for i = I .. K-1
  if constexpr (I >= K) return m; else return tk_lse_max<I + 1, K>(tk_max(m, tk_at<I>(xs...)), xs...);
}
template <int I, int K, typename... T>
__device__ __forceinline__ scalar_t tk_lse_acc(scalar_t acc, scalar_t m, T... xs) {  // acc += exp(x_i - m), i = I, I+4, ..
  if constexpr (I >= K) return acc; else return tk_lse_acc<I + 4, K>(acc + exp(tk_at<I>(xs...) - m), m, xs...);
}
template <typename... T>
__device__ __forceinline__ scalar_t tk_logsumexp(T... xs) {
  constexpr int k = sizeof...(xs);
  scalar_t m = tk_lse_max<1, k>((scalar_t)tk_at<0>(xs...), xs...);
  if (isinf(m)) m = 0;
  scalar_t sum = tk_lse_acc<4, k>(exp(tk_at<0>(xs...) - m), m, xs...);
  if constexpr (k > 1) sum = sum + tk_lse_acc<5, k>(exp(tk_at<1>(xs...) - m), m, xs...);
  if constexpr (k > 2) sum = sum + tk_lse_acc<6, k>(exp(tk_at<2>(xs...) - m), m, xs...);
  if constexpr (k > 3) sum = sum + tk_lse_acc<7, k>(exp(tk_at<3>(xs...) - m), m, xs...);
  return log(sum) + m;
}

// torch.norm over a size-3 dim on CUDA sums as (x*x + z*z) + y*y
// (measured bit-exact on 1M points, fp32 and fp64).
// The reduction probably keeps two accumulators (elements 0, 2 and element 1).
__device__ __forceinline__ scalar_t tk_norm2(scalar_t x, scalar_t y) { return sqrt(x * x + y * y); }
__device__ __forceinline__ scalar_t tk_norm3(scalar_t x, scalar_t y, scalar_t z) { return sqrt((x * x + z * z) + y * y); }

// Compare ops give 1 or 0.
__device__ __forceinline__ scalar_t tk_eq(scalar_t a, scalar_t b) { return a == b ? (scalar_t)1 : (scalar_t)0; }
__device__ __forceinline__ scalar_t tk_lt(scalar_t a, scalar_t b) { return a < b ? (scalar_t)1 : (scalar_t)0; }
__device__ __forceinline__ scalar_t tk_gt(scalar_t a, scalar_t b) { return a > b ? (scalar_t)1 : (scalar_t)0; }
__device__ __forceinline__ scalar_t tk_le(scalar_t a, scalar_t b) { return a <= b ? (scalar_t)1 : (scalar_t)0; }
__device__ __forceinline__ scalar_t tk_ge(scalar_t a, scalar_t b) { return a >= b ? (scalar_t)1 : (scalar_t)0; }
__device__ __forceinline__ scalar_t tk_isnan(scalar_t a) { return a != a ? (scalar_t)1 : (scalar_t)0; }
__device__ __forceinline__ scalar_t tk_not(scalar_t a) { return a == 0 ? (scalar_t)1 : (scalar_t)0; }
__device__ __forceinline__ scalar_t tk_or(scalar_t a, scalar_t b) { return (a != 0 || b != 0) ? (scalar_t)1 : (scalar_t)0; }
__device__ __forceinline__ scalar_t tk_and(scalar_t a, scalar_t b) { return (a != 0 && b != 0) ? (scalar_t)1 : (scalar_t)0; }
__device__ __forceinline__ scalar_t tk_select(scalar_t c, scalar_t a, scalar_t b) { return c != 0 ? a : b; }

// Solver ops. torch CUDA computes pow with ::pow (powf for float) from the same CUDA math library.
// pow.Tensor_Tensor: tk_pow above. pow.Tensor_Scalar: torch's special cases first (e is a literal, so
// the branches fold at compile time): 0 -> 1 (fill), 1 -> x (copy), 0.5 -> sqrt, -0.5 -> rsqrt,
// -1 -> 1 / x, 2 -> x * x, 3 -> x * x * x, -2 -> 1.0 / (x * x) (a double 1.0, as in torch), else pow.
__device__ __forceinline__ scalar_t tk_pow_scalar(scalar_t x, scalar_t e) {
  if (e == 0) return (scalar_t)1;
  if (e == 1) return x;
  if (e == (scalar_t)0.5) return sqrt(x);
  if (e == (scalar_t)-0.5) return rsqrt(x);
  if (e == -1) return (scalar_t)1 / x;
  if (e == 2) return x * x;
  if (e == 3) return x * x * x;
  if (e == -2) return (scalar_t)(1.0 / (double)(x * x));
  return pow(x, e);
}
__device__ __forceinline__ scalar_t tk_lgamma(scalar_t x) { return lgamma(x); }
// torch.clamp with tensor bounds on CUDA: NaN in x, lo, hi (in this order) wins, else ::min(::max(x, lo), hi)
// with max(a, b) = a < b ? b : a and min(a, b) = b < a ? b : a (measured at +-0 ties; not fmin / fmax).
__device__ __forceinline__ scalar_t tk_clamp_tensor(scalar_t x, scalar_t lo, scalar_t hi) {
  if (x != x) return x;
  if (lo != lo) return lo;
  if (hi != hi) return hi;
  scalar_t m = x < lo ? lo : x;
  return hi < m ? hi : m;
}

// Contractions (torchcad/compiler/contract.py). fma() is fused also with --fmad=false.
// One bmm output in cuBLAS order: acc = a0 * b0, then acc = fma(a_i, b_i, acc). Args: a_0..a_{k-1}, b_0..b_{k-1}.
template <int I, int K, typename... T>
__device__ __forceinline__ scalar_t tk_dot_from(scalar_t acc, T... xs) {  // acc = fma(a_i, b_i, acc), i = I .. K-1
  if constexpr (I >= K) return acc; else return tk_dot_from<I + 1, K>(fma((scalar_t)tk_at<I>(xs...), (scalar_t)tk_at<K + I>(xs...), acc), xs...);
}
template <typename... T>
__device__ __forceinline__ scalar_t tk_dot(T... xs) {
  constexpr int k = sizeof...(xs) / 2;
  return tk_dot_from<1, k>((scalar_t)tk_at<0>(xs...) * (scalar_t)tk_at<k>(xs...), xs...);
}
// Component c of torch.linalg.cross(a, b) on CUDA: fma(a[c+1], b[c+2], -(a[c+2] * b[c+1])). c is a literal.
// Picks the components with selects, not from a local array: NVVM kept such arrays in the stack frame
// (the index was not folded) and gave their slot to a live iterate carry store (st{k}), which then read
// overwritten values (stingray_uav VJP after a reorder of its tape).
__device__ __forceinline__ scalar_t tk_cross(scalar_t a0, scalar_t a1, scalar_t a2, scalar_t b0, scalar_t b1, scalar_t b2, scalar_t c) {
  const int p = ((int)c + 1) % 3, q = ((int)c + 2) % 3;
  const scalar_t ap = p == 0 ? a0 : (p == 1 ? a1 : a2), aq = q == 0 ? a0 : (q == 1 ? a1 : a2);
  const scalar_t bp = p == 0 ? b0 : (p == 1 ? b1 : b2), bq = q == 0 ? b0 : (q == 1 ? b1 : b2);
  return fma(ap, bq, -(aq * bp));
}

// torch.softmax over the last dim on CUDA (warp softmax, k <= 32; measured: torchcad tests/compiler/test_softmax.py):
// k values on n = next power of 2 lanes (missing lanes: -inf); butterfly max (a < b ? b : a) and butterfly sum
// (xor offsets n/2 .. 1), y_j = exp(x_j - max) / sum.
// Lane I after the butterfly steps with offsets N/2 .. OFF (OFF = N: the input lanes). Only lane 0 is needed:
// it combines the same operands in the same order as the full butterfly.
template <int I, int OFF, int N, int K, typename... T>
__device__ __forceinline__ scalar_t tk_bfly_max(T... xs) {  // input lane: x_i (i < K), else -inf
  if constexpr (OFF == N) {
    if constexpr (I < K) return tk_at<I>(xs...); else return -(scalar_t)__longlong_as_double(0x7ff0000000000000ULL);
  } else {
    const scalar_t a = tk_bfly_max<I, 2 * OFF, N, K>(xs...), b = tk_bfly_max<(I ^ OFF), 2 * OFF, N, K>(xs...);
    return a < b ? b : a;
  }
}
template <int I, int OFF, int N, int K, typename... T>
__device__ __forceinline__ scalar_t tk_bfly_sum_exp(scalar_t m, T... xs) {  // input lane: exp(x_i - m) (i < K), else 0
  if constexpr (OFF == N) {
    if constexpr (I < K) return exp(tk_at<I>(xs...) - m); else return (scalar_t)0;
  } else {
    return tk_bfly_sum_exp<I, 2 * OFF, N, K>(m, xs...) + tk_bfly_sum_exp<(I ^ OFF), 2 * OFF, N, K>(m, xs...);
  }
}
template <int I, int OFF, int N, int K, typename... T>
__device__ __forceinline__ scalar_t tk_bfly_sum_gy(T... xs) {  // input lane: g_i * y_i (i < K), else 0; args y.., g..
  if constexpr (OFF == N) {
    if constexpr (I < K) return (scalar_t)tk_at<K + I>(xs...) * (scalar_t)tk_at<I>(xs...); else return (scalar_t)0;
  } else {
    return tk_bfly_sum_gy<I, 2 * OFF, N, K>(xs...) + tk_bfly_sum_gy<(I ^ OFF), 2 * OFF, N, K>(xs...);
  }
}
// Last arg: output index j (a literal).
template <typename... T>
__device__ __forceinline__ scalar_t tk_softmax(T... xs) {
  constexpr int k = sizeof...(xs) - 1, n = tk_pow2_at_least(k);
  const int j = (int)tk_at<k>(xs...);
  const scalar_t m = tk_bfly_max<0, 1, n, k>(xs...);
  const scalar_t e = exp(tk_pick(j, xs...) - m);
  return e / tk_bfly_sum_exp<0, 1, n, k>(m, xs...);
}
// torch softmax backward on CUDA: dot = butterfly sum of g_i * y_i, grad_j = fma(-y_j, dot, g_j * y_j).
// Args: y_0..y_{k-1}, g_0..g_{k-1}, j.
template <typename... T>
__device__ __forceinline__ scalar_t tk_softmax_grad(T... xs) {
  constexpr int k = (sizeof...(xs) - 1) / 2, n = tk_pow2_at_least(k);
  const int j = (int)tk_at<2 * k>(xs...);
  const scalar_t y = tk_pick(j, xs...), gy = tk_pick(k + j, xs...) * y;
  return fma(-y, tk_bfly_sum_gy<0, 1, n, k>(xs...), gy);
}
