"""Length of a vector with derivatives that are finite at length 0.

torch.norm has the gradient 0 at a zero vector, but the derivative of that gradient is NaN there. An op that
differentiates the normals of a field (fillet) reads it: on the axis of a circle, at the center of a sphere and inside
a box, where the distance is the length of a zero vector. One NaN there makes the gradient of every param NaN.
"""

import torch
from torch import Tensor

from torchcad.utils.iteration import is_marking


def vector_length(vector: Tensor) -> Tensor:
    """Euclidean length over the last dim: value and gradient of torch.norm, all higher derivatives finite.

    Where the length is 0 the gradient is 0 (as torch.norm) and so are its derivatives (torch.norm: NaN). A mask after
    the norm cannot do this (0 * NaN), so such a vector never reaches the norm that is differentiated: its length is
    taken from a vector of ones and then set to 0. The length of a vector of tiny numbers is 0 too (their squares
    are), so the test is on the length, not on the vector.

    While the compiler traces, this is torch.norm alone: the rules of the tape's norm (compiler/ops.py) give the same
    derivatives.

    Args:
        vector: [..., K] vectors.

    Returns:
        [...] lengths.
    """
    if is_marking():
        return torch.norm(vector, dim=-1)
    at_zero = torch.norm(vector.detach(), dim=-1) == 0
    not_zero = torch.where(at_zero[..., None], 1.0, vector)
    return torch.where(at_zero, 0.0, torch.norm(not_zero, dim=-1))
