# Bezier Surface: Batch Newton Line Search

## Problem

In `surface.py:302`, the Newton closest-point solver evaluates 4 alpha values
sequentially in a Python loop:

```python
for alpha in (1.0, 0.5, 0.25, 0.125):
    u_try = (u_star + alpha * du).clamp(...)
    v_try = (v_star + alpha * dv).clamp(...)
    S_try = _eval_surface(net, u_try, v_try)  # full surface eval per alpha
    obj_try = ((S_try - query) ** 2).sum(dim=-1)
    improved = obj_try < best_obj
    best_obj = torch.where(improved, obj_try, best_obj)
    best_u = torch.where(improved, u_try, best_u)
    best_v = torch.where(improved, v_try, best_v)
```

4 sequential surface evaluations per Newton iteration, 2 Newton iterations = 8
surface evals just for line search. Each surface eval does bmm operations.

## Idea

Evaluate all 4 alpha values in a single batched call:

```python
# expand [B, N] -> [B, N*4] (or [B, 4, N] reshaped)
alphas = torch.tensor([1.0, 0.5, 0.25, 0.125], device=device)
u_all = (u_star.unsqueeze(-1) + alphas * du.unsqueeze(-1)).reshape(B, N * 4)
v_all = (v_star.unsqueeze(-1) + alphas * dv.unsqueeze(-1)).reshape(B, N * 4)
S_all = _eval_surface(net, u_all, v_all)  # 1 call instead of 4
obj_all = ((S_all - query_expanded) ** 2).sum(dim=-1).reshape(B, N, 4)
best_alpha_idx = obj_all.argmin(dim=-1)  # [B, N]
# gather best u, v from the 4 candidates
```

## Impact

~3x speedup on the Newton solver (4 sequential evals -> 1 batched eval).
Only relevant for bezier surface SDFs, not neural.

## Risk

Low. Same math, just batched. The bmm in `_eval_surface` handles larger N
without issue. Memory increases 4x for the line search tensors but they're
transient.
