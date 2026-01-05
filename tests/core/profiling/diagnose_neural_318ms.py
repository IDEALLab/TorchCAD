#!/usr/bin/env python3
"""Break down the ~318ms of a single neural SDF eval on MPS.

Inserts torch.mps.synchronize() barriers between every phase to
isolate actual GPU time per operation.

Usage:
    python tests/core/profiling/diagnose_neural_318ms.py
"""

import os

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"

import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

import torch

# Load the airfoil model directly
model_dir = (
    Path(__file__).parent.parent.parent.parent
    / "examples"
    / "core"
    / "neural2d_airfoil"
)
sys.path.insert(0, str(model_dir))
from sdf_net import AirfoilSDFNet  # noqa: E402

DEVICE = "mps"
B = 256
N = 4096


def sync():
    torch.mps.synchronize()


def timed(label, fn, repeats=3):
    """Run fn with sync barriers, report best-of-repeats."""
    # warmup
    sync()
    fn()
    sync()

    times = []
    for _ in range(repeats):
        sync()
        t0 = time.perf_counter()
        result = fn()
        sync()
        t1 = time.perf_counter()
        times.append((t1 - t0) * 1000)

    best = min(times)
    mean = sum(times) / len(times)
    print(f"  {label:.<55s} {mean:7.1f} ms  (best {best:.1f})")
    return result


def main():
    print(f"Device: {DEVICE}, B={B}, N={N}")
    print(f"Total points per eval: {B * N:,}\n")

    # ── Load model ──
    ckpt = torch.load(
        model_dir / "airfoil_sdf_75k.pt", map_location=DEVICE, weights_only=False
    )
    cfg = ckpt["config"]
    model = AirfoilSDFNet(
        fourier_bands=cfg["fourier_bands"],
        hidden_dim=cfg["hidden_dim"],
        aoa_hidden_layers=cfg.get("aoa_hidden_layers", 2),
        aoa_hidden_dim=cfg.get("aoa_hidden_dim", 128),
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model = model.to(DEVICE)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    data_mean = ckpt["data_mean"].to(DEVICE)
    data_std = ckpt["data_std"].to(DEVICE)

    hidden_dim = cfg["hidden_dim"]
    fourier_bands = cfg["fourier_bands"]
    spatial_dim = 2 * (2 * fourier_bands + 1)  # 42 for L=10
    input_dim = spatial_dim + 3

    print(f"Network: hidden_dim={hidden_dim}, fourier_bands={fourier_bands}")
    print(f"  spatial_dim={spatial_dim}, input_dim={input_dim}")
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  total params: {n_params:,}\n")

    # ── Prepare inputs ──
    xy = torch.randn(B, N, 2, device=DEVICE) * 0.5
    cond_raw = torch.cat(
        [
            torch.empty(B, 1, device=DEVICE).uniform_(0.4, 0.6),  # Ma
            torch.full((B, 1), 5e7, device=DEVICE),  # Re
            torch.empty(B, 1, device=DEVICE).uniform_(0.9, 1.1),  # Cl
        ],
        dim=-1,
    )  # [B, 3]
    cond_norm = (cond_raw - data_mean) / data_std  # [B, 3]

    # ══════════════════════════════════════════════════════════
    print("=== Full inference.forward() equivalent ===")
    # ══════════════════════════════════════════════════════════

    def full_forward():
        aoa_deg = model.aoa_head(cond_norm)
        aoa_rad = aoa_deg * (math.pi / 180.0)
        cos_a = torch.cos(-aoa_rad)
        sin_a = torch.sin(-aoa_rad)
        x = xy[..., 0]
        y = xy[..., 1]
        x_rot = cos_a * x - sin_a * y
        y_rot = sin_a * x + cos_a * y
        points_rot = torch.stack([x_rot, y_rot], dim=-1)
        sdf, _aoa = model(points_rot, cond_norm)
        return sdf

    timed("full forward (end-to-end)", full_forward)

    # ══════════════════════════════════════════════════════════
    print("\n=== Phase breakdown ===")
    # ══════════════════════════════════════════════════════════

    # Phase 1: AoA head (conditions only, [B, 3] -> [B, 1])
    timed("1. aoa_head(cond_norm)", lambda: model.aoa_head(cond_norm))

    # Phase 2: AoA rotation math
    aoa_deg = model.aoa_head(cond_norm)
    aoa_rad = aoa_deg * (math.pi / 180.0)
    sync()

    def aoa_rotation():
        cos_a = torch.cos(-aoa_rad)
        sin_a = torch.sin(-aoa_rad)
        x = xy[..., 0]
        y = xy[..., 1]
        x_rot = cos_a * x - sin_a * y
        y_rot = sin_a * x + cos_a * y
        return torch.stack([x_rot, y_rot], dim=-1)

    points_rot = timed("2. AoA rotation (trig + matmul)", aoa_rotation)

    # Phase 3: Fourier encoding
    timed("3. fourier_encoder(xy)", lambda: model.encoder(points_rot))
    feat_xy = model.encoder(points_rot)
    sync()

    # Phase 4: Condition expand + concat
    def cond_concat():
        cond_exp = cond_norm.unsqueeze(1).expand(B, N, -1)
        return torch.cat([feat_xy, cond_exp], dim=-1)

    inp = timed("4. cond expand + cat", cond_concat)

    # Phase 5: block1 (3 layers: Linear+GELU x3)
    timed("5. block1 (3x Linear+GELU)", lambda: model.block1(inp))
    h1 = model.block1(inp)
    sync()

    # Phase 6: skip connection concat
    def skip_cat():
        return torch.cat([h1, inp], dim=-1)

    timed("6. skip concat", skip_cat)
    h1_skip = torch.cat([h1, inp], dim=-1)
    sync()

    # Phase 7: block2_in (Linear)
    timed("7. block2_in (Linear)", lambda: model.block2_in(h1_skip))
    h2_in = model.block2_in(h1_skip)
    sync()

    # Phase 8: block2 (3x Linear+GELU)
    timed("8. block2 (3x Linear+GELU)", lambda: model.block2(h2_in))
    h2 = model.block2(h2_in)
    sync()

    # Phase 9: head (Linear -> squeeze)
    timed("9. head (Linear 512->1)", lambda: model.head(h2).squeeze(-1))

    # Phase 10: aoa_head again (inside model.forward)
    timed("10. aoa_head again (redundant)", lambda: model.aoa_head(cond_norm))

    # ══════════════════════════════════════════════════════════
    print("\n=== Grouped summary ===")
    # ══════════════════════════════════════════════════════════

    def just_nn():
        """Just the neural network forward, no rotation."""
        sdf, _aoa = model(points_rot, cond_norm)
        return sdf

    timed("model(points, cond) only", just_nn)

    def just_rotation():
        cos_a = torch.cos(-aoa_rad)
        sin_a = torch.sin(-aoa_rad)
        x_rot = cos_a * xy[..., 0] - sin_a * xy[..., 1]
        y_rot = sin_a * xy[..., 0] + cos_a * xy[..., 1]
        return torch.stack([x_rot, y_rot], dim=-1)

    timed("rotation only", just_rotation)
    timed("aoa_head only", lambda: model.aoa_head(cond_norm))

    # ══════════════════════════════════════════════════════════
    print("\n=== Individual layer shapes ===")
    # ══════════════════════════════════════════════════════════
    print(f"  block1 input:    [{B}, {N}, {input_dim}]")
    print(f"  block1 output:   [{B}, {N}, {hidden_dim}]")
    print(f"  skip concat:     [{B}, {N}, {hidden_dim + input_dim}]")
    print(f"  block2_in input: [{B}, {N}, {hidden_dim + input_dim}]")
    print(f"  block2 output:   [{B}, {N}, {hidden_dim}]")
    print(f"  head output:     [{B}, {N}, 1]")
    print(f"  FLOPs per Linear(in, out): 2 * {B} * {N} * in * out")

    # Rough FLOP count
    flops = 0
    # block1: 3 layers
    flops += 2 * B * N * input_dim * hidden_dim  # Linear(45, 512)
    flops += 2 * B * N * hidden_dim * hidden_dim  # Linear(512, 512)
    flops += 2 * B * N * hidden_dim * hidden_dim  # Linear(512, 512)
    # block2_in
    flops += 2 * B * N * (hidden_dim + input_dim) * hidden_dim  # Linear(557, 512)
    # block2: 3 layers
    flops += 2 * B * N * hidden_dim * hidden_dim  # Linear(512, 512)
    flops += 2 * B * N * hidden_dim * hidden_dim  # Linear(512, 512)
    flops += 2 * B * N * hidden_dim * hidden_dim  # Linear(512, 512)
    # head
    flops += 2 * B * N * hidden_dim * 1  # Linear(512, 1)
    print(f"\n  Total SDF trunk FLOPs: {flops:,.0f} ({flops / 1e9:.2f} GFLOP)")
    print(f"  At 318ms: {flops / 0.318 / 1e9:.1f} GFLOP/s effective throughput")

    print("\nDone.")


if __name__ == "__main__":
    os.chdir(Path(__file__).parent.parent.parent.parent)
    main()
