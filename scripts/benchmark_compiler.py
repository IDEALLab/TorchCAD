"""Compiled vs eager CADProgram evaluation: forward and forward + backward time, and max difference.

Usage:
    python scripts/benchmark_compiler.py tests/programs/core/yaml/lidar_module.yaml --device cuda --points 1000000
"""

import argparse
import time
from collections.abc import Callable

import torch

from torchcad import CADProgram


def timed(fn: Callable[[], object], device: str, repeats: int) -> float:
    """Median wall time of fn in ms (after one warm-up call, which also compiles).

    Args:
        fn: Function to time.
        device: Device to synchronize.
        repeats: Number of timed calls.

    Returns:
        Median time in ms.
    """
    fn()
    times = []
    for _ in range(repeats):
        if device == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        if device == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - start) * 1e3)
    return sorted(times)[len(times) // 2]


def total(fields: torch.Tensor | dict[str, torch.Tensor]) -> torch.Tensor:
    """Union of all bodies (min over bodies), [B, N]."""
    if isinstance(fields, torch.Tensor):
        return fields
    return torch.stack(list(fields.values())).amin(dim=0)


def main() -> None:
    """Run the benchmark and print one line per backend."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("yaml")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--points", type=int, default=100_000)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()

    prog = CADProgram.load_from_yaml(args.yaml, device=args.device)
    lo, hi = torch.tensor(prog.xyz_min), torch.tensor(prog.xyz_max)
    points = (lo + (hi - lo) * torch.rand(args.points, 3)).to(args.device)
    results = {}
    for backend in ("eager", "compiled"):

        def forward(backend: str = backend) -> torch.Tensor:
            return total(prog(points, backend=backend))

        def backward(backend: str = backend) -> torch.Tensor:
            pts = points.clone().requires_grad_(True)
            total(prog(pts, backend=backend)).square().mean().backward()
            assert pts.grad is not None
            return pts.grad

        start = time.perf_counter()
        results[backend] = forward().detach()
        first = (time.perf_counter() - start) * 1e3
        fwd = timed(forward, args.device, args.repeats)
        bwd = timed(backward, args.device, args.repeats)
        print(
            f"{backend:9s} first call {first:9.1f} ms   forward {fwd:8.3f} ms   forward+backward {bwd:8.3f} ms"
        )
    diff = (results["compiled"] - results["eager"]).abs().max().item()
    print(f"max |compiled - eager| = {diff:.3g}")


if __name__ == "__main__":
    main()
