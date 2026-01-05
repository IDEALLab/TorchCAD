"""Autograd-flow tests for the NeuralFoil port.

Verifies that gradients propagate from each design / flow input to each global
aero output, are finite, non-trivial, and (for one well-conditioned setting)
match finite differences within fp32 tolerance.

Usage:
    python -m pytest tests/aero/test_neuralfoil_autograd.py -v
"""

import os
import sys
from pathlib import Path

os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import pytest
import torch

from torchcad.extralib.aero import NeuralFoil, predict_aero


def _cambered_kulfan(requires_grad_keys: tuple[str, ...] = ()) -> dict:
    """Returns a single-batch cambered Kulfan dict; selected leaves grad-enabled."""
    k = {
        "upper_weights": torch.tensor(
            [[0.10, 0.15, 0.17, 0.16, 0.14, 0.12, 0.10, 0.08]], dtype=torch.float32
        ),
        "lower_weights": torch.tensor(
            [[-0.10, -0.12, -0.10, -0.08, -0.06, -0.04, -0.02, 0.00]],
            dtype=torch.float32,
        ),
        "leading_edge_weight": torch.tensor([0.05], dtype=torch.float32),
        "TE_thickness": torch.tensor([0.001], dtype=torch.float32),
    }
    for key in requires_grad_keys:
        k[key] = k[key].clone().requires_grad_(True)
    return k


@pytest.mark.parametrize(
    "kulfan_key",
    ["upper_weights", "lower_weights", "leading_edge_weight", "TE_thickness"],
)
@pytest.mark.parametrize("output_key", ["CL", "CD", "CM"])
def test_grad_kulfan_to_global(kulfan_key: str, output_key: str):
    """Gradient of CL/CD/CM w.r.t. each Kulfan input is finite + non-zero."""
    kulfan = _cambered_kulfan(requires_grad_keys=(kulfan_key,))
    out = predict_aero(
        kulfan,
        alpha=torch.tensor([4.0]),
        Re=torch.tensor([1.0e6]),
    )
    out[output_key].sum().backward()
    grad = kulfan[kulfan_key].grad
    assert grad is not None
    assert torch.isfinite(grad).all()
    assert grad.abs().sum().item() > 1e-8, (
        f"grad of {output_key} w.r.t. {kulfan_key} is suspiciously zero "
        f"(sum |grad|={grad.abs().sum().item():.3e})"
    )


@pytest.mark.parametrize("output_key", ["CL", "CD", "CM"])
def test_grad_alpha_to_global(output_key: str):
    kulfan = _cambered_kulfan()
    alpha = torch.tensor([4.0], requires_grad=True)
    out = predict_aero(kulfan, alpha=alpha, Re=torch.tensor([1.0e6]))
    out[output_key].sum().backward()
    assert alpha.grad is not None
    assert torch.isfinite(alpha.grad).all()
    assert alpha.grad.abs().item() > 1e-8, f"d{output_key}/dα ≈ 0"


@pytest.mark.parametrize("output_key", ["CL", "CD", "CM"])
def test_grad_re_to_global(output_key: str):
    kulfan = _cambered_kulfan()
    re = torch.tensor([1.0e6], requires_grad=True)
    out = predict_aero(kulfan, alpha=torch.tensor([4.0]), Re=re)
    out[output_key].sum().backward()
    assert re.grad is not None
    assert torch.isfinite(re.grad).all()


def test_grad_via_neuralfoil_module():
    """The nn.Module path preserves autograd just like predict_aero."""
    nf = NeuralFoil(model_size="xlarge")
    kulfan = _cambered_kulfan(requires_grad_keys=("upper_weights",))
    out = nf(kulfan, alpha=torch.tensor([4.0]), Re=torch.tensor([1.0e6]))
    out["CL"].sum().backward()
    assert kulfan["upper_weights"].grad is not None
    assert torch.isfinite(kulfan["upper_weights"].grad).all()


def test_grad_matches_finite_diff_cl_wrt_alpha():
    """dCL/dα from autograd ≈ central finite difference, with fp32 tolerance.

    This exercises the end-to-end chain through input encoding (sin/cos of α),
    the network, α-symmetry fusion, Mahalanobis, and the CL decode.
    """
    kulfan = _cambered_kulfan()
    re = torch.tensor([1.0e6], dtype=torch.float64)

    alpha_val = 4.0
    eps = 1e-3
    # Use fp64 for finite-difference reference to avoid catastrophic cancellation.
    kulfan_fd = {k: v.to(torch.float64) for k, v in kulfan.items()}

    def cl_at(alpha_scalar: float) -> float:
        a = torch.tensor([alpha_scalar], dtype=torch.float64)
        out = predict_aero(kulfan_fd, alpha=a, Re=re)
        return out["CL"].item()

    fd = (cl_at(alpha_val + eps) - cl_at(alpha_val - eps)) / (2 * eps)

    alpha = torch.tensor([alpha_val], dtype=torch.float64, requires_grad=True)
    out = predict_aero(kulfan_fd, alpha=alpha, Re=re)
    out["CL"].backward()
    ad = alpha.grad.item()

    # Typical dCL/dα for a cambered foil is ~0.1 / deg; allow 1% relative diff
    # to absorb fp32 layer effects upstream.
    rel = abs(ad - fd) / max(abs(fd), 1e-8)
    assert rel < 1e-2, f"autograd={ad:.5f}, fd={fd:.5f}, rel diff={rel:.3e}"


def test_no_inplace_break_on_double_backward():
    """No in-place ops break the graph; running .backward() twice with retain works."""
    kulfan = _cambered_kulfan(requires_grad_keys=("upper_weights",))
    out = predict_aero(
        kulfan,
        alpha=torch.tensor([4.0]),
        Re=torch.tensor([1.0e6]),
    )
    out["CL"].sum().backward(retain_graph=True)
    grad_cl = kulfan["upper_weights"].grad.clone()
    kulfan["upper_weights"].grad.zero_()
    out["CD"].sum().backward()
    grad_cd = kulfan["upper_weights"].grad.clone()

    assert torch.isfinite(grad_cl).all()
    assert torch.isfinite(grad_cd).all()
    # CL and CD grads should not be identical (different output targets)
    assert not torch.allclose(grad_cl, grad_cd)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
