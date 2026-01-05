"""Seeds for closest-point searches: the k best local minima of a coarse distance grid.

The argmin of a coarse grid can sit in the wrong valley of |C(t) - q| near the medial axis (airfoil nose, thin
parts). Refining the k best local minima, each inside its own bracket (the neighbor samples), and keeping the
closest result makes the search pick the global minimum whenever the grid resolves its valley.
"""

import torch
from torch import Tensor

N_CANDIDATES = 4  # local minima refined per query


def smallest_k_indices(score: Tensor, k: int) -> Tensor:
    """Indices of the k smallest entries along the last dim, in increasing order.

    k rounds of argmin, each masking its pick to +inf. Same result as torch.topk(largest=False) up to ties, but
    built from ops the compiler frontend traces (it has no aten.topk rule). Once only +inf is left, argmin
    repeats an index; such duplicate slots are harmless for the callers here.

    Args:
        score: [..., M] values.
        k: Number of indices.

    Returns:
        [..., k] indices into the last dim.
    """
    positions = torch.arange(score.shape[-1], device=score.device)
    picked = []
    for _ in range(k):
        idx = score.argmin(dim=-1, keepdim=True)
        picked.append(idx)
        score = torch.where(
            positions == idx, torch.full_like(score, float("inf")), score
        )
    return torch.cat(picked, dim=-1)


def local_minima_1d(
    dist_sq: Tensor, t_samples: Tensor, k: int = N_CANDIDATES
) -> tuple[Tensor, Tensor, Tensor]:
    """The k best local minima of distances sampled on a 1D grid, with their brackets.

    A sample is a local minimum when it is <= both neighbors (an end sample: its one neighbor). If there are fewer
    than k minima, the extra slots hold some other sample (often a repeat); its refined distance is still a true
    distance, so the final min over candidates is unaffected.

    Args:
        dist_sq: [..., M] squared distances at the samples.
        t_samples: [M] increasing sample parameters.
        k: Number of candidates.

    Returns:
        t_seed, t_lo, t_hi: [..., k] seed parameter and its bracket [t_(i-1), t_(i+1)].
    """
    # An end sample is its own missing neighbor: d <= d is true exactly when d <= inf is (false for NaN only).
    # So every sample has the same expression tree, and the compiler lowers each argmin as one loop.
    left = torch.cat([dist_sq[..., :1], dist_sq[..., :-1]], dim=-1)
    right = torch.cat([dist_sq[..., 1:], dist_sq[..., -1:]], dim=-1)
    is_min = (dist_sq <= left) & (dist_sq <= right)
    score = torch.where(is_min, dist_sq, torch.full_like(dist_sq, float("inf")))
    idx = smallest_k_indices(score, k)
    # Brackets looked up per sample, by idx itself (no idx - 1): the compiler reads them at the loop's winner.
    t_lo = torch.cat([t_samples[:1], t_samples[:-1]])
    t_hi = torch.cat([t_samples[1:], t_samples[-1:]])
    return t_samples[idx], t_lo[idx], t_hi[idx]


def local_minima_2d(
    dist_sq: Tensor, u_samples: Tensor, v_samples: Tensor, k: int = N_CANDIDATES
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """The k best local minima of distances sampled on a 2D (u, v) grid, with their bracket boxes.

    A sample is a local minimum when it is <= its 4 grid neighbors (fewer on the border). Extra slots: as in
    local_minima_1d.

    Args:
        dist_sq: [..., U, V] squared distances at the grid samples (u along dim -2, v along dim -1).
        u_samples: [U] increasing u values.
        v_samples: [V] increasing v values.
        k: Number of candidates.

    Returns:
        u_seed, v_seed, u_lo, u_hi, v_lo, v_hi: [..., k] seeds and their neighbor-cell box.
    """
    n_u, n_v = dist_sq.shape[-2], dist_sq.shape[-1]
    # A border sample is its own missing neighbor, as in local_minima_1d.
    up = torch.cat([dist_sq[..., :1, :], dist_sq[..., :-1, :]], dim=-2)
    down = torch.cat([dist_sq[..., 1:, :], dist_sq[..., -1:, :]], dim=-2)
    left = torch.cat([dist_sq[..., :, :1], dist_sq[..., :, :-1]], dim=-1)
    right = torch.cat([dist_sq[..., :, 1:], dist_sq[..., :, -1:]], dim=-1)
    is_min = (
        (dist_sq <= up) & (dist_sq <= down) & (dist_sq <= left) & (dist_sq <= right)
    )
    score = torch.where(is_min, dist_sq, torch.full_like(dist_sq, float("inf")))
    idx = smallest_k_indices(score.flatten(-2), k)

    # Per grid cell (flattened like score): seed and neighbor values. Looking them up by idx needs no
    # integer division, which the compiler frontend does not lower.
    def per_cell(values: Tensor, along_u: bool) -> Tensor:
        grid = values.unsqueeze(1) if along_u else values.unsqueeze(0)
        return grid.expand(n_u, n_v).reshape(-1)

    def lower_neighbor(values: Tensor) -> Tensor:
        return torch.cat([values[:1], values[:-1]])

    def upper_neighbor(values: Tensor) -> Tensor:
        return torch.cat([values[1:], values[-1:]])

    return (
        per_cell(u_samples, True)[idx],
        per_cell(v_samples, False)[idx],
        per_cell(lower_neighbor(u_samples), True)[idx],
        per_cell(upper_neighbor(u_samples), True)[idx],
        per_cell(lower_neighbor(v_samples), False)[idx],
        per_cell(upper_neighbor(v_samples), False)[idx],
    )


def pick_closest(dist_sq: Tensor, *params: Tensor) -> tuple[Tensor, ...]:
    """Per query, the candidate with the smallest distance.

    Args:
        dist_sq: [..., k] squared distance of each candidate.
        params: [..., k] candidate parameters.

    Returns:
        One [...] tensor per entry of params.
    """
    best = dist_sq.argmin(dim=-1, keepdim=True)
    return tuple(torch.gather(p, -1, best).squeeze(-1) for p in params)
