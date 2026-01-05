"""Exact box and rectangle: on the surface the gradient is the face normal (it was 0: clamp and norm have slope 0 at
their kink), and the values are those of interior + exterior."""

import torch

from torchcad.stdlib.primitives import box, rectangle


def gradient(shape, points: torch.Tensor) -> torch.Tensor:
    points = points.clone().requires_grad_(True)
    (g,) = torch.autograd.grad(shape(points).sum(), points)
    return g


def test_box_gradient_on_faces():
    b = box(size=torch.tensor([[2.0, 4.0, 6.0]]))
    points = torch.tensor(
        [
            [
                [1.0, 0.3, -0.5],
                [-1.0, 0.3, 0.5],
                [0.2, 2.0, 1.0],
                [0.2, -2.0, 1.0],
                [0.1, 0.4, 3.0],
                [0.1, 0.4, -3.0],
            ]
        ]
    )
    normals = torch.tensor(
        [[1.0, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
    )
    assert torch.equal(b(points), torch.zeros(1, 6))
    assert torch.allclose(gradient(b, points)[0], normals)


def test_rectangle_gradient_on_edges():
    r = rectangle(size=torch.tensor([[2.0, 4.0]]), plane="xy")
    points = torch.tensor([[[1.0, 0.5, 0.0], [0.3, -2.0, 0.0]]])
    assert torch.allclose(
        gradient(r, points)[0, :, :2], torch.tensor([[1.0, 0.0], [0.0, -1.0]])
    )


def test_box_values_unchanged():
    b = box(size=torch.tensor([[2.0, 4.0, 6.0]]))
    p = torch.randn(1, 2000, 3) * 3
    q = (p.abs() - torch.tensor([1.0, 2.0, 3.0])).float()
    old = torch.clamp(q, max=0).max(dim=-1).values + torch.norm(
        torch.clamp(q, min=0), dim=-1
    )
    assert torch.allclose(b(p), old, atol=1e-6)
