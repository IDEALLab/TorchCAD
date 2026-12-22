"""Sync guard: every shared test program and shipped example compiles with no eager fallback, and matches eager TorchCAD.

For each program in tests/programs/** and examples/** with a bounds box, on CUDA (the only compiled backend):
- prog(points, backend="compiled") gives no fallback warning ("torchcad.compiler: ... eager TorchCAD");
- the field of every body and the gradients of a weighted sum of the fields to the points and to every
  numeric param match prog(points, backend="eager").

Tolerances (parity, not bits; bit identity is tested per fixture elsewhere). An entry passes if one holds:
- |compiled - eager| <= TOL * max |eager| of its tensor (fields 1e-5, gradients 1e-4);
- |compiled - eager| <= 2 |eager - eager on the points in two halves|: eager is not consistent with itself
  there (bezier_surface in fp32: the cuBLAS bmm kernel depends on the number of points, and the surface
  solve amplifies it where it has not converged, see docs/content/compiler.md "Known differences");
- gradients: compiled is at least as close as eager fp32 to eager fp64 (gradients are sums over points in
  another order than eager autograd, see torchcad/compiler/torch_ops.py; with cancellation both are only
  close to fp64).

Programs that need files or packages that are not there are skipped (the reason names them). Known library
gaps are xfail (strict) with the reason; fix the library, then remove the entry.
"""

import warnings
from pathlib import Path

import pytest
import torch
from fixture_files import EXAMPLES, PROGRAMS
from oracle import default_dtype
from torch import Tensor

from torchcad.compiler import dispatch
from torchcad.compiler.program import numeric_params
from torchcad.program import CADProgram

YAMLS = sorted(PROGRAMS.rglob("*.yaml")) + sorted(EXAMPLES.rglob("*.yaml"))
DEVICES = ("cuda",)
N_POINTS = {"cuda": 4096}
TOL = {"field": 1e-5, "grad": 1e-4}
NO_ITEM = "data-dependent value read (aten._local_scalar_dense, a .item() in the eta wing): cannot be traced"
NO_EMPTY = (
    "no lowering rule for aten.empty.memory_format (neural / imported SDF network)"
)
# program path relative to tests/programs/ -> reason (every device), or "<device>:<path>" -> reason (that device only)
XFAIL: dict[str, str] = {
    "aero/yaml/bwb_eta_wing.yaml": NO_ITEM,
    "aero/yaml/transport_bwb_eta_wing.yaml": NO_ITEM,
    "core/neural2d_airfoil/loft_swept_wing.yaml": NO_EMPTY,
    "core/neural3d_sphere/neural_sphere.yaml": NO_EMPTY,
    "core/yaml/assembly_demo.yaml": NO_EMPTY
    + ": imports neural2d_airfoil/loft_swept_wing.yaml",
    **{
        f"{device}:core/imported_sphere/imported_sphere.yaml": NO_EMPTY
        for device in DEVICES
    },
}
# bezier_surface in fp32 on CUDA: at a few points where the surface solve has not converged, eager (cuBLAS bmm,
# its order depends on the number of points) and the kernel differ by more than the tolerances, also beyond
# eager's own two-halves difference; the fp64 oracle cannot judge it: fp64 eager bezier_surface raises
# (stdlib/surface.py bmm of the fp32 control net with fp64 points). Numeric, so not strict.
CUDA_BEZIER = "bezier_surface fp32 on CUDA: compiled vs eager differ at unconverged surface-solve points; no fp64 oracle"
CUDA_BEZIER_XFAIL = {
    f"aero/yaml/{name}.yaml"
    for name in ("bwb_analytical", "bwb_assembly", "stingray_uav")
} | {
    f"core/yaml/{name}.yaml"
    for name in (
        "bezier_pods",
        "bezier_surface",
        "bezier_surface_smooth_arch",
        "bezier_surface_tilted",
    )
}
# exceptions while loading or evaluating eager that mean a missing file or package, not a bug
MISSING = (FileNotFoundError, ImportError)


def _param(path: Path, device: str) -> object:
    shared = path.is_relative_to(PROGRAMS)
    rel = path.relative_to(PROGRAMS if shared else EXAMPLES.parent).as_posix()
    marks = [pytest.mark.cuda] if device == "cuda" else []
    reason = XFAIL.get(f"{device}:{rel}", XFAIL.get(rel))
    if reason is not None:
        marks.append(pytest.mark.xfail(reason=reason, strict=True))
    if device == "cuda" and rel in CUDA_BEZIER_XFAIL:
        marks.append(pytest.mark.xfail(reason=CUDA_BEZIER, strict=False))
    return pytest.param(path, device, marks=marks, id=f"{device}-{rel}")


CASES = [_param(path, device) for device in DEVICES for path in YAMLS]


def _load(path: Path, device: str, dtype: torch.dtype) -> CADProgram:
    """Load with all constants in dtype; skip if a needed file or package is missing."""
    try:
        with default_dtype(dtype):
            return CADProgram.load_from_yaml(path, device=device)
    except MISSING as e:
        pytest.skip(
            f"needs a file or package that is not available: {type(e).__name__}: {e}"
        )


def _points(prog: CADProgram, device: str) -> Tensor:
    """Random fp64 points in the program's bounds box (fixed seed)."""
    bounds = prog.config.get("bounds")
    if not bounds or any(axis not in bounds for axis in "xyz"):
        pytest.skip("no x, y, z bounds box to draw points from")
    lo = torch.tensor([bounds[a][0] for a in "xyz"], dtype=torch.float64)
    hi = torch.tensor([bounds[a][1] for a in "xyz"], dtype=torch.float64)
    g = torch.Generator().manual_seed(0)
    return (
        lo
        + (hi - lo) * torch.rand(N_POINTS[device], 3, generator=g, dtype=torch.float64)
    ).to(device)


def _run(
    prog: CADProgram, points: Tensor, weights: Tensor, backend: str, dtype: torch.dtype
) -> dict[str, Tensor]:
    """Fields and the gradients of sum over bodies of sum(weights * field), to the points and to each numeric param.

    Args:
        prog: Program (loaded in dtype).
        points: [N, 3] points.
        weights: [N] loss weight per point.
        backend: "compiled" or "eager".
        dtype: Point and param dtype.

    Returns:
        "field <body>" [B, N], "grad points" [N, 3], "grad <param>" [1, K].
    """
    leaves = {
        k: v.clone().requires_grad_(True)
        for k, v in numeric_params(prog, str(points.device), dtype).items()
    }
    pts = points.to(dtype).clone().requires_grad_(True)
    out = prog.with_params(**leaves)(pts, backend=backend)
    fields = out if isinstance(out, dict) else {"None": out}
    loss = sum((weights.to(f) * f).sum() for f in fields.values())
    assert isinstance(loss, Tensor)
    grads = torch.autograd.grad(loss, [pts, *leaves.values()], allow_unused=True)
    res = {f"field {k}": f.detach() for k, f in fields.items()} | {
        "grad points": grads[0]
    }
    for (name, leaf), grad in zip(leaves.items(), grads[1:], strict=True):
        res[f"grad {name}"] = torch.zeros_like(leaf) if grad is None else grad
    return res


def _eager_halves(
    prog: CADProgram, points: Tensor, weights: Tensor
) -> dict[str, Tensor]:
    """_run on eager fp32, with the points in two halves (eager's own dependence on the number of points)."""
    h = len(points) // 2
    a = _run(prog, points[:h], weights[:h], "eager", torch.float32)
    b = _run(prog, points[h:], weights[h:], "eager", torch.float32)
    return {
        k: torch.cat([a[k], b[k]], dim=-1 if k.startswith("field") else 0)
        if k.startswith(("field", "grad points"))
        else a[k] + b[k]
        for k in a
    }


def _eager_fp64(
    path: Path, device: str, points: Tensor, weights: Tensor
) -> dict[str, Tensor] | None:
    """Eager fp64 outputs, or None if fp64 eager fails (some TorchCAD paths hard-code float32)."""
    try:
        return _run(
            _load(path, device, torch.float64), points, weights, "eager", torch.float64
        )
    except Exception:
        return None


@pytest.mark.parametrize(("path", "device"), CASES)
def test_example_compiles_and_matches_eager(path: Path, device: str) -> None:
    """No fallback; fields and gradients at parity with eager TorchCAD (see the module docstring)."""
    prog = _load(path, device, torch.float32)
    points = _points(prog, device)
    weights = torch.rand(
        len(points), generator=torch.Generator().manual_seed(1), dtype=torch.float64
    ).to(device)
    try:
        eager = _run(prog, points, weights, "eager", torch.float32)
    except MISSING as e:
        pytest.skip(
            f"needs a file or package that is not available: {type(e).__name__}: {e}"
        )

    dispatch._warned.clear()  # the fallback warning is once per reason and process
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compiled = _run(prog, points, weights, "compiled", torch.float32)
    fallbacks = [
        str(w.message) for w in caught if str(w.message).startswith("torchcad.compiler")
    ]
    assert not fallbacks, f"fell back to eager: {fallbacks}"

    bad = []
    halves = fp64 = None
    for key, ref in eager.items():
        value = compiled[key]
        assert value.shape == ref.shape, (
            f"{key}: shape {tuple(value.shape)} != eager {tuple(ref.shape)}"
        )
        scale = ref.abs().max().item() if ref.numel() else 0.0
        err = (value - ref).abs()
        far = err > TOL[key.split()[0]] * max(scale, 1e-30)
        if far.any():
            halves = _eager_halves(prog, points, weights) if halves is None else halves
            far &= err > 2 * (halves[key] - ref).abs()
        if far.any() and key.startswith("grad"):
            fp64 = _eager_fp64(path, device, points, weights) if fp64 is None else fp64
            if fp64 is not None:
                far &= (value.double() - fp64[key]).abs() > (
                    ref.double() - fp64[key]
                ).abs()
        if far.any():
            bad.append(
                f"{key}: {int(far.sum())} of {far.numel()} entries off, max |diff| {err.max().item():.3e}, "
                f"max |eager| {scale:.3e}"
            )
    assert not bad, "\n".join(bad)
