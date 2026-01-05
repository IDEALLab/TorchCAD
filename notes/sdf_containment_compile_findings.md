# sdf_containment: profiling + torch.compile feasibility

**Date**: 2026-06-18
**Context**: BWB battery-fit optimization (TC-Experiments `examples/bwb-cst/battery_fit_pose_logdim.py`),
PAL clean solver driving `sdf_containment`. RTX 4090, batch=32, `grid_size=5`, `mode="hybrid"`.
Corroborates and extends `sdf_perf_optimization_plan.md` (2026-03-09) for the **containment/intersection-min** path.

## TL;DR

- Containment training is **launch-bound, not GPU-bound** (GPU ~8% busy) — same root cause as the
  global plan, confirmed independently on the `sdf_containment` path.
- **`torch.compile` is a dead end on this path as written.** Hard blocker: the intersection-min
  solver computes a **Hessian via nested `autograd.grad(create_graph=True)`** (`_eval_fg_h_generic`,
  `measure/intersection.py:273-276`); training then backprops through it → **double backward**, which
  `aot_autograd` does not support. Plus 43 graph breaks. This kills the "Phase 1-6 torch.compile"
  route for containment specifically and reinforces either a **custom-backward solver** or the **Warp
  port** (`warp_port_plan.md`).

## Profiling (torch.profiler, 2 active epochs)

| metric | value |
|--------|-------|
| self **CUDA** time | 3.88 s |
| self **CPU** time | 73.2 s |
| GPU busy | ~8% (3.9 s kernel work in a ~46 s window) |
| `aten::mul` calls | 1.06M / 2 epochs (~532k/epoch) |
| per-kernel GPU | ~1.25 µs; per-call CPU dispatch | ~8.7 µs |

All hot ops are 1–2 µs elementwise (`mul/add_/div/pow/where/sum/fill_/sub/masked_fill_`). Cost =
launching ~1M micro-ops; CPU dispatch dominates. **A faster GPU does nothing here.**

## torch.compile probe (eager baseline 6.46 s/iter fwd+bwd @ batch32/grid5)

`dynamo.explain`: `graph_count=44, graph_break_count=43, op_count=735`. Both `compile(default)` and
`compile(reduce-overhead)` **FAIL**:

```
RuntimeError: torch.compile with aot_autograd does not currently support double backward
```

### Blockers (in priority order)

| # | blocker | location | why |
|---|---------|----------|-----|
| 1 | **double backward** | `_eval_fg_h_generic` `intersection.py:273-276` (`autograd.grad(..., create_graph=True)` + Hessian loop) | SDF solver is 2nd-order (LM/Newton w/ Hessian); training backprops through the in-forward grad → grad-of-grad. aot_autograd refuses. **Hard stop.** |
| 2 | grid `.item()`/`float()` | `_grid_inits` `intersection.py:293` (`linspace(float(lo[i]), float(hi[i]), …)`) | data-dependent → graph break; also forces CPU↔GPU sync |
| 3 | `copy.deepcopy` of params dict | `CADProgram.with_params` | graph break |
| 4 | many `requires_grad_` in solve | intersection-min | graph break |
| 5 | CPU tensor in graph (`LOCAL_LO.to(dev)`) | caller | additionally disables CUDA Graphs (reduce-overhead) |

(Already fixed upstream: `_smooth_max` baked a CPU scalar via `torch.log(torch.tensor(2.0))` →
`math.log(2.0)`, commit `72fb3a5`. Removes one CPU-pin on the hot path.)

## Fix options (not yet implemented — decision pending)

| option | effort | unblocks compile? | eager speedup? | notes |
|--------|--------|-------------------|----------------|-------|
| A. cache/precompute grid linspace (bounds static per call) | low | partial (kills #2) | small | also removes a CPU sync; prerequisite for any compile |
| B. **custom `autograd.Function` for the intersection-min solve** (manual/analytic backward instead of nested autograd-Hessian) | high | **yes (kills #1)** | likely yes | the principled fix; envelope-theorem grad can be written closed-form, dropping the double backward entirely |
| C. Warp port (`warp_port_plan.md`) | high | n/a (bypasses torch dispatch) | yes | the already-chosen direction for the broader pipeline |
| D. bigger batch (amortize launches) | none | no | yes (cheap) | each kernel is starved at ~1 µs; larger B does more work per launch — untested, measure first |

**JAX note**: the double-backward blocker is *torch.compile-specific* (JAX does grad-of-grad cleanly),
but JAX would still hit blockers #2-#4 (static-shape tracing) and needs the geometry rewritten
functionally — not worth it vs. options B/C.

## Reproduce

TC-Experiments repo: `tmp/profile_battery.py` (torch.profiler; note: stack-export OOMs >60 GB on 1M-event
traces — use py-spy for fn-level attribution), `tmp/compile_test.py` (dynamo.explain + eager-vs-compile
timing). GPU job, modules `stack/2024-06 gcc/12.2.0 python_cuda/3.11.6 cuda/12.8.0`, venv `tim-playground`.
