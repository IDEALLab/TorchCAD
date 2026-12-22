"""Octree mesher (dmc, dc) vs sparse-dmc: time, field vs mesher GPU time, launches, syncs, memory, topology, error, gradients.

"fold" = edges where two faces meet at more than 150 degrees; "bad" = folds with a face more than 45 degrees
off the field normal (genuine thin wedges excluded).

Usage (GPU job):
    python scripts/benchmark_octree.py --res 256 512 --batch 1 4
Prints one block per (program, resolution, batch) and one table row per method.
"""

import argparse
import math
import time
import warnings
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import NotRequired, Self, TypedDict, TypeVar

import torch
from torch.profiler import ProfilerActivity, profile

from torchcad.compiler import dispatch
from torchcad.core import Backend
from torchcad.octree.cuda import pipeline
from torchcad.program import CADProgram

ROOT = Path(__file__).parents[1]
PROGRAMS = {  # name: (yaml, param to batch / differentiate, body for the gradient check)
    "bwb_cst": (ROOT / "tests/programs/aero/yaml/bwb_cst.yaml", None, "chassis"),
    "lidar": (
        ROOT / "tests/programs/core/yaml/lidar_module.yaml",
        "housing_310_radius_top",
        "housing_310",
    ),
    "stingray": (
        ROOT / "tests/programs/aero/yaml/stingray_uav.yaml",
        "wing_half_span",
        "aircraft",
    ),
}
T = TypeVar("T")


class Method(TypedDict):
    mesher: Backend
    surface: NotRequired[str]


METHODS: dict[str, Method] = {
    "sparse-dmc": {"mesher": "sparse-dmc"},
    "octree-dmc": {"mesher": "octree", "surface": "dmc"},
    "octree-dc": {"mesher": "octree", "surface": "dc"},
}
LAUNCHES = {
    "cudaLaunchKernel",
    "cuLaunchKernel",
    "cudaLaunchKernelExC",
    "cuLaunchKernelEx",
}
FIELD_KERNELS = {
    "oct_keep",
    "oct_corner_values",
    "oct_hermite",
    "tape_kernel",
}  # kernels that evaluate the field


def load(
    yaml: Path, param: str | None, batch: int, grad: bool = False, scale: float = 1.0
) -> CADProgram:
    """Program with `batch` designs along param (values spread by +-2 %), optionally requiring grad."""
    prog = CADProgram.load_from_yaml(yaml, device="cuda")
    if param is None:
        return prog
    base = float(prog.params[param]) * scale
    values = torch.tensor(
        [[base * (1 + 0.02 * (i - (batch - 1) / 2))] for i in range(batch)],
        device="cuda",
        requires_grad=grad,
    )
    return prog.with_params(**{param: values})


def as_dict(result) -> dict:
    return result if isinstance(result, dict) else {"_": result}


def timed(fn: Callable[[], T], repeats: int = 3) -> tuple[float, T]:
    out = fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t)
    return sorted(times)[len(times) // 2], out


def counts(fn) -> dict[str, float]:
    """Kernel launches, host syncs, GPU ms in field kernels and in the other kernels, of one call."""
    torch.cuda.set_sync_debug_mode("warn")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        fn()
    torch.cuda.set_sync_debug_mode(0)
    syncs = sum("synchroniz" in str(x.message) for x in w)
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
        fn()
        torch.cuda.synchronize()
    gpu: defaultdict[str, float] = defaultdict(float)
    for e in p.events():
        if e.device_type == torch.autograd.DeviceType.CUDA:
            gpu["field" if e.name in FIELD_KERNELS else "mesher"] += e.device_time / 1e3
    return {
        "launches": sum(e.name in LAUNCHES for e in p.events()),
        "syncs": syncs,
        **gpu,
    }


class FieldCounter:
    """Counts the points of the per-body field calls (sparse-dmc goes through dispatch.evaluate_body)."""

    def __init__(self) -> None:
        self.points = 0
        self.original = dispatch.evaluate_body

    def __enter__(self) -> "Self":
        def counting(prog, name, points, backend=None):
            self.points += points.shape[-2] * (
                points.shape[0] if points.dim() == 3 else 1
            )
            return self.original(prog, name, points, backend)

        dispatch.evaluate_body = counting
        return self

    def __exit__(self, *exc) -> None:
        dispatch.evaluate_body = self.original


def standalone_field_ms(
    prog: CADProgram, names: list, n_value: int, n_grad: int
) -> float:
    """GPU ms of the indexed field kernels alone on n_value value points and n_grad value+gradient points."""
    field = dispatch.indexed_field(prog, names)
    assert field is not None
    lo, hi = (
        torch.tensor(prog.xyz_min, device="cuda"),
        torch.tensor(prog.xyz_max, device="cuda"),
    )
    s = field.slot_body.shape[0]
    pv = lo + (hi - lo) * torch.rand(n_value, 3, device="cuda")
    pg = lo + (hi - lo) * torch.rand(max(n_grad, 1), 3, device="cuda")
    sv, sg = (
        torch.randint(0, s, (n_value,), device="cuda"),
        torch.randint(0, s, (pg.shape[0],), device="cuda"),
    )
    field.value(pv, sv), field.value_grad(pg, sg)
    torch.cuda.synchronize()
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    start.record()
    field.value(pv, sv)
    field.value_grad(pg, sg)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end)


def topology(meshes: dict) -> tuple[int, int, int]:
    """Summed boundary edges, non-manifold edges and degenerate faces over all bodies and designs."""
    bnd = nm = deg = 0
    for m in meshes.values():
        for v, f in zip(m.vertices, m.faces):
            if f.shape[0] == 0:
                continue
            f = f.long()
            e = torch.cat([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]).sort(dim=1).values
            _, c = torch.unique(
                e[:, 0] * (v.shape[0] + 1) + e[:, 1], return_counts=True
            )
            bnd += int((c == 1).sum())
            nm += int((c > 2).sum())
            deg += int(
                (
                    (f[:, 0] == f[:, 1]) | (f[:, 1] == f[:, 2]) | (f[:, 0] == f[:, 2])
                ).sum()
            )
    return bnd, nm, deg


def surface_error(prog: CADProgram, meshes: dict, h: float) -> tuple[float, float]:
    """p99 and max of |f| at the vertices, in cells (compiled field of each body)."""
    errs = []
    for name, m in meshes.items():
        for b, v in enumerate(m.vertices):
            if v.shape[0]:
                f = dispatch.evaluate_body(
                    prog, None if name == "_" else name, v.detach()
                )
                errs.append(f[min(b, f.shape[0] - 1)].abs() / h)
    e = torch.cat(errs)
    sample = e[torch.randperm(e.numel(), device=e.device)[:2_000_000]]
    return torch.quantile(sample, 0.99).item(), e.max().item()


FOLD_DEG = 150.0  # dihedral above this between two faces sharing an edge = fold edge
BAD_DEG = 45.0  # a fold edge is bad if a face is this far off the field normal (not a genuine thin wedge)


def unit_normals(v: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    n = torch.linalg.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    return n / n.norm(dim=1, keepdim=True).clamp(min=1e-30)


def surface_normals(
    prog: CADProgram, name: str | None, design: int, points: torch.Tensor
) -> torch.Tensor:
    """Unit field gradient at points projected onto the surface (3 Newton steps), eager autograd."""
    x = points.float()
    for step in range(4):
        x = x.detach().requires_grad_(True)
        r = prog(x)
        if isinstance(r, dict):
            assert name is not None
            r = r[name]
        r = r[min(design, r.shape[0] - 1)]
        (g,) = torch.autograd.grad(r.sum(), x)
        if step < 3:
            x = x - (r / (g * g).sum(1).clamp(min=1e-20))[:, None] * g
    return (g / g.norm(dim=1, keepdim=True).clamp(min=1e-30)).double()


def folds(prog: CADProgram, meshes: dict) -> tuple[int, int]:
    """Fold edges (dihedral > FOLD_DEG) and bad ones (a face > BAD_DEG off the field normal at its centroid,
    projected to the surface; a genuine thin wedge, e.g. a sharp trailing edge, is not bad), over all meshes."""
    n_fold = n_bad = 0
    cos_fold, cos_bad = (
        math.cos(math.radians(FOLD_DEG)),
        math.cos(math.radians(BAD_DEG)),
    )
    for name, m in meshes.items():
        for design, (v, f) in enumerate(zip(m.vertices, m.faces)):
            if f.shape[0] == 0:
                continue
            v, f = v.detach().double(), f.long()
            n = unit_normals(v, f)
            e = torch.cat([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]).sort(dim=1).values
            key, order = (e[:, 0] * (v.shape[0] + 1) + e[:, 1]).sort()
            fid = torch.arange(f.shape[0], device=f.device).repeat(3)[order]
            pair = torch.nonzero(key[1:] == key[:-1]).squeeze(1)
            fa, fb = fid[pair], fid[pair + 1]
            fold = (n[fa] * n[fb]).sum(1) < cos_fold
            n_fold += int(fold.sum())
            if not fold.any():
                continue
            faces = torch.cat([fa[fold], fb[fold]])
            with torch.enable_grad():
                g = surface_normals(
                    prog, None if name == "_" else name, design, v[f[faces]].mean(1)
                )
            ok = ((n[faces] * g).sum(1) > cos_bad).reshape(2, -1)
            n_bad += int((~(ok[0] & ok[1])).sum())
    return n_fold, n_bad


def volume(v: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
    p = v[f.long()]
    return torch.linalg.cross(p[:, 0], p[:, 1]).mul(p[:, 2]).sum() / 6


def gradient_check(
    yaml: Path, param: str, body: str, res: int, method: Method
) -> tuple[float, float]:
    """d volume(body) / d param: (autograd, central finite difference with a 0.5 % step)."""
    prog = load(yaml, param, 1, grad=True)
    value = prog.params[param]
    mesh = as_dict(prog.mesh(resolution=res, **method))[body]
    (grad,) = torch.autograd.grad(volume(mesh.vertices[0], mesh.faces[0]), value)
    with torch.no_grad():
        vols = []
        for scale in (1.005, 0.995):
            m = as_dict(
                load(yaml, param, 1, scale=scale).mesh(resolution=res, **method)
            )[body]
            vols.append(volume(m.vertices[0], m.faces[0]))
        fd = (vols[0] - vols[1]) / (0.01 * float(value.detach()))
    return grad.item(), fd.item()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--programs", nargs="+", default=list(PROGRAMS))
    parser.add_argument("--res", type=int, nargs="+", default=[256, 512])
    parser.add_argument("--batch", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--grad-res", type=int, default=256)
    parser.add_argument("--skip-grad", action="store_true")
    args = parser.parse_args()
    for name in args.programs:
        yaml, param, body = PROGRAMS[name]
        for batch in args.batch:
            if batch > 1 and param is None:
                print(f"\n{name}: no param to batch, skip B={batch}")
                continue
            for res in args.res:
                prog = load(yaml, param, batch)
                h = max(hi - lo for lo, hi in zip(prog.xyz_min, prog.xyz_max)) / res
                print(f"\n=== {name} res={res} B={batch}", flush=True)
                print(
                    f"{'method':12s} {'first s':>8s} {'ms':>8s} {'gpu fld':>8s} {'gpu msh':>8s} {'launch':>7s} "
                    f"{'syncs':>6s} {'peak GB':>8s} {'f evals':>9s} {'fg evals':>9s} {'V':>9s} {'F':>9s} {'bnd':>5s} "
                    f"{'nm':>5s} {'deg':>5s} {'err p99':>8s} {'err max':>8s} {'fold':>5s} {'bad':>5s}"
                )
                for method, kw in METHODS.items():
                    torch.cuda.empty_cache()  # memory cached by the previous method is not this method's
                    with torch.no_grad():
                        t0 = time.perf_counter()
                        as_dict(prog.mesh(resolution=res, **kw))
                        torch.cuda.synchronize()
                        first = time.perf_counter() - t0
                        t, out = timed(lambda: as_dict(prog.mesh(resolution=res, **kw)))  # noqa: B023 (timed calls it at once)
                        torch.cuda.reset_peak_memory_stats()
                        with FieldCounter() as fc:
                            prog.mesh(resolution=res, **kw)
                        peak = torch.cuda.max_memory_allocated() / 2**30
                        if kw["mesher"] == "octree":
                            f_evals = pipeline.last_stats["value_evals"]
                            fg_evals = pipeline.last_stats["value_grad_evals"]
                            assert isinstance(f_evals, int) and isinstance(
                                fg_evals, int
                            )
                        else:
                            f_evals, fg_evals = (
                                fc.points * batch,
                                0,
                            )  # shared points: every design evaluated
                        c = counts(
                            lambda prog=prog, res=res, kw=kw: prog.mesh(
                                resolution=res, **kw
                            )
                        )
                        nv = sum(v.shape[0] for m in out.values() for v in m.vertices)
                        nf = sum(f.shape[0] for m in out.values() for f in m.faces)
                        bnd, nm, deg = topology(out)
                        p99, emax = surface_error(prog, out, h)
                        n_fold, n_bad = folds(prog, out)
                    print(
                        f"{method:12s} {first:8.1f} {t * 1e3:8.1f} {c.get('field', 0):8.2f} {c.get('mesher', 0):8.2f} "
                        f"{c['launches']:7d} {c['syncs']:6d} {peak:8.2f} {f_evals:9d} {fg_evals:9d} {nv:9d} {nf:9d} "
                        f"{bnd:5d} {nm:5d} {deg:5d} {p99:8.3f} {emax:8.3f} {n_fold:5d} {n_bad:5d}",
                        flush=True,
                    )
                    if kw["mesher"] == "octree":
                        names = list(out) if list(out) != ["_"] else [None]
                        ms = standalone_field_ms(prog, names, f_evals, fg_evals)
                        print(
                            f"{'':12s} standalone indexed field on the same evals: {ms:.2f} ms",
                            flush=True,
                        )
        if param is not None and not args.skip_grad:
            print(f"\n{name}: d volume({body}) / d {param} at res {args.grad_res}")
            for method, kw in METHODS.items():
                grad, fd = gradient_check(yaml, param, body, args.grad_res, kw)
                print(
                    f"  {method:12s} autograd {grad:.6g}  fd {fd:.6g}  rel {abs(grad - fd) / abs(fd):.2e}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
