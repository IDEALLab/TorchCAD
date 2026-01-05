"""End-to-end NeuralFoil demo: CST geometry → alpha sweep → polar plot.

Demonstrates the canonical wiring pattern for torchcad.extralib.aero:

    1. Load the geometry program from YAML. Shared design parameters live in
       the YAML's top-level `params:` block.
    2. Pull the Kulfan parameters from `prog.params`, wrap as torch tensors.
       The aero analyzer never sees `CADProgram` directly — it consumes plain
       torch tensors so the integration stays orthogonal.
    3. Build an alpha sweep, call `predict_aero` once for the full batch.
    4. Plot the polar with matplotlib (the aero module ships no plotting
       helpers; users bring their own).

Usage:
    python examples/aero/cst_neuralfoil_demo.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import torch

# Allow running directly from the repo root without an editable install.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from torchcad import CADProgram
from torchcad.extralib.aero import predict_aero


def main() -> None:
    yaml_path = Path(__file__).parent / "yaml" / "cst_airfoil_2d.yaml"
    prog = CADProgram.load_from_yaml(yaml_path, device="cpu")
    print(f"Loaded geometry: {prog.config['name']}")

    # ---- Build the Kulfan dict from the program's named parameters --------
    upper = torch.tensor(prog.params["upper_weights"], dtype=torch.float32)
    lower = torch.tensor(prog.params["lower_weights"], dtype=torch.float32)
    le = torch.tensor(prog.params["leading_edge_weight"], dtype=torch.float32)
    te = torch.tensor(prog.params["te_thickness"], dtype=torch.float32)

    # ---- Alpha sweep (degrees) batched over a single airfoil --------------
    alpha_sweep = torch.linspace(-5.0, 12.0, 35)
    batch = alpha_sweep.numel()
    re = torch.full((batch,), 1.0e6)
    kulfan = {
        "upper_weights": upper.unsqueeze(0).expand(batch, -1).contiguous(),
        "lower_weights": lower.unsqueeze(0).expand(batch, -1).contiguous(),
        "leading_edge_weight": le.expand(batch).contiguous(),
        "TE_thickness": te.expand(batch).contiguous(),
    }
    aero = predict_aero(kulfan, alpha=alpha_sweep, Re=re)
    cl = aero["CL"].detach().cpu().numpy()
    cd = aero["CD"].detach().cpu().numpy()
    cm = aero["CM"].detach().cpu().numpy()
    conf = aero["analysis_confidence"].detach().cpu().numpy()

    print(f"\nAlpha sweep over {batch} points, Re=1e6")
    print(f"  CL range : [{cl.min():.3f}, {cl.max():.3f}]")
    print(f"  CD range : [{cd.min():.4f}, {cd.max():.4f}]")
    print(f"  CM range : [{cm.min():.3f}, {cm.max():.3f}]")
    print(f"  confidence: min={conf.min():.3f}, mean={conf.mean():.3f}")

    # ---- Plot polar ------------------------------------------------------
    fig, ax = plt.subplots(2, 2, figsize=(10, 8))
    alpha_np = alpha_sweep.numpy()
    ax[0, 0].plot(alpha_np, cl, "o-")
    ax[0, 0].set(xlabel=r"$\alpha$ (deg)", ylabel=r"$C_L$", title="Lift curve")
    ax[0, 0].grid(True, alpha=0.3)
    ax[0, 1].plot(alpha_np, cd, "o-", color="tab:orange")
    ax[0, 1].set(xlabel=r"$\alpha$ (deg)", ylabel=r"$C_D$", title="Drag curve")
    ax[0, 1].grid(True, alpha=0.3)
    ax[1, 0].plot(alpha_np, cm, "o-", color="tab:green")
    ax[1, 0].set(xlabel=r"$\alpha$ (deg)", ylabel=r"$C_M$", title="Moment curve")
    ax[1, 0].grid(True, alpha=0.3)
    ax[1, 1].plot(cd, cl, "o-", color="tab:red")
    ax[1, 1].set(xlabel=r"$C_D$", ylabel=r"$C_L$", title="Drag polar")
    ax[1, 1].set_xlim(left=0)
    ax[1, 1].grid(True, alpha=0.3)
    fig.suptitle(
        f"NeuralFoil sweep: {prog.config['name']}, Re=1e6",
        fontsize=12,
    )
    fig.tight_layout()

    out_path = Path(__file__).parent / "cst_neuralfoil_polar.png"
    fig.savefig(out_path, dpi=120)
    print(
        f"\nPolar saved to {out_path.relative_to(Path.cwd()) if out_path.is_relative_to(Path.cwd()) else out_path}"
    )
    plt.show()


if __name__ == "__main__":
    main()
