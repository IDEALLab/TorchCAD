"""Lipschitz audit for the spanwise-varying BWB wing (bwb_eta_wing.yaml).

cst_wing rescales the 2D CST distance by the smallest singular value of the
per-station affine A(eta) to stay a conservative SDF, but that correction does
NOT account for the airfoil *shape* changing with eta -- the section itself
morphs from the fuselage to the outboard airfoil along the span. This script
measures the empirical gradient magnitude ||grad f|| in a thin shell around the
surface to see how far from unit-Lipschitz the field is, i.e. whether the known
sigma_min spanwise-variation gap needs a real fix (a separate task).

It rejection-samples points in the shell |f| < 0.05 * span from a coarse random
cloud, then evaluates ||grad f|| by autograd. Reports the max, the 99.9th
percentile, and the (x, y, z) of the max. CPU, well under ~2 min.

Run:
    python examples/aero/bwb_eta_lipschitz_audit.py
"""

import sys
from pathlib import Path

# Run against this worktree's torchcad (not any installed copy) when invoked as
# a script, so the spanwise-varying cst_wing loader path is the local one.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from torchcad.program import CADProgram

_YAML = Path(__file__).parent / "yaml" / "bwb_eta_wing.yaml"
_SHELL_FRAC = 0.05  # shell half-width as a fraction of the span
_N_TARGET = 20_000  # points to audit inside the shell
_N_CANDIDATES = 60_000  # coarse cloud size per rejection round
_MAX_ROUNDS = 12
_EVAL_CHUNK = 20_000  # query points per forward pass (bounds peak memory)


def _bounds(prog: CADProgram) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (lo, hi) [3] tensors of the program's sampling box."""
    b = prog.config["bounds"]
    lo = torch.tensor([b["x"][0], b["y"][0], b["z"][0]], dtype=torch.float32)
    hi = torch.tensor([b["x"][1], b["y"][1], b["z"][1]], dtype=torch.float32)
    return lo, hi


def _sdf(wing, pts: torch.Tensor) -> torch.Tensor:
    """Evaluate the wing SDF at [M, 3] points, chunked -> [M]."""
    out = []
    for start in range(0, pts.shape[0], _EVAL_CHUNK):
        chunk = pts[start : start + _EVAL_CHUNK]
        out.append(wing(chunk.unsqueeze(0))[0])
    return torch.cat(out)


def _collect_shell_points(wing, lo, hi, shell, generator) -> torch.Tensor:
    """Rejection-sample up to _N_TARGET points with |f| < shell."""
    kept: list[torch.Tensor] = []
    n_kept = 0
    for _ in range(_MAX_ROUNDS):
        if n_kept >= _N_TARGET:
            break
        u = torch.rand(_N_CANDIDATES, 3, generator=generator)
        pts = lo + u * (hi - lo)
        f = _sdf(wing, pts)
        sel = pts[f.abs() < shell]
        if sel.numel():
            kept.append(sel)
            n_kept += sel.shape[0]
    if not kept:
        raise RuntimeError(
            "No points landed in the shell; check the bounds / shell width."
        )
    return torch.cat(kept)[:_N_TARGET]


def _grad_norms(wing, pts: torch.Tensor) -> torch.Tensor:
    """||grad f|| at each [M, 3] point via autograd, chunked -> [M]."""
    norms = []
    for start in range(0, pts.shape[0], _EVAL_CHUNK):
        chunk = pts[start : start + _EVAL_CHUNK].clone().requires_grad_(True)
        f = wing(chunk.unsqueeze(0))[0]
        (grad,) = torch.autograd.grad(f.sum(), chunk)
        norms.append(grad.norm(dim=-1).detach())
    return torch.cat(norms)


def main() -> None:
    torch.manual_seed(0)
    gen = torch.Generator().manual_seed(0)

    prog = CADProgram.load_from_yaml(_YAML)
    prog._build_shapes()
    wing = prog.get_shape("wing")
    span = float(wing.wing_span[0, 0])  # type: ignore[attr-defined]
    shell = _SHELL_FRAC * span

    lo, hi = _bounds(prog)
    pts = _collect_shell_points(wing, lo, hi, shell, gen)
    norms = _grad_norms(wing, pts)

    imax = int(torch.argmax(norms))
    gmax = float(norms[imax])
    q999 = float(torch.quantile(norms, 0.999))
    xyz = pts[imax].tolist()

    print(
        f"BWB eta-wing Lipschitz audit ({pts.shape[0]} points, "
        f"shell |f| < {shell:.3f} = {_SHELL_FRAC} * span)"
    )
    print(f"  max ||grad f||      = {gmax:.4f}")
    print(f"  99.9th percentile   = {q999:.4f}")
    print(f"  median ||grad f||   = {float(norms.median()):.4f}")
    print(f"  location of max     = ({xyz[0]:.4f}, {xyz[1]:.4f}, {xyz[2]:.4f})")


if __name__ == "__main__":
    main()
