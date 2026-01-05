"""Pointer graphs as tensors: union-find components, list ranking, walk lengths. Each runs a few rounds of
pointer jumping, every round on all elements at once."""

import torch
from torch import Tensor


def components(n_items: int, pairs: Tensor) -> Tensor:
    """Parallel union-find: per element the largest element id in its group.

    Args:
        n_items: Number of elements.
        pairs: Element pairs (M, 2) to join.

    Returns:
        Root per element (n,).
    """
    root = torch.arange(n_items, device=pairs.device)
    if len(pairs) == 0:
        return root
    first, second = pairs.T
    while True:
        root_first, root_second = root[first], root[second]
        if bool((root_first == root_second).all()):
            return root
        low, high = (
            torch.minimum(root_first, root_second),
            torch.maximum(root_first, root_second),
        )
        root = root.scatter_reduce(0, low, high, "amax")
        while True:
            jumped = root[root]
            if bool((jumped == root).all()):
                break
            root = jumped


def rank_lists(succ: Tensor) -> tuple[Tensor, Tensor]:
    """List ranking by pointer jumping on lists given by successor pointers (no cycles). A fixed number of rounds
    (enough for a list of every element), no host sync.

    Args:
        succ: Next element per element (N,), -1 at a list end.

    Returns:
        Per element the end of its list (N,) and its distance to that end (N,).
    """
    idx = torch.arange(len(succ), device=succ.device)
    ptr = torch.where(succ < 0, idx, succ)
    dist = (succ >= 0).long()
    for _ in range(max(1, len(succ).bit_length())):
        dist, ptr = dist + dist[ptr], ptr[ptr]
    return ptr, dist


def walk_lengths(nxt: Tensor) -> tuple[list[Tensor], Tensor, Tensor]:
    """Walks along a pointer graph (out-degree <= 1): from each node, until the pointer is -1 or a node repeats.

    Args:
        nxt: (n,) next node, -1 for none.

    Returns:
        Jump tables nxt^(2^k) (index n stands for -1), the number of nodes of each node's walk (n,), and
        whether a node's walk returns to it (it lies on a cycle) (n,).
    """
    n_nodes, dev = len(nxt), nxt.device
    jump = [
        torch.cat(
            [torch.where(nxt >= 0, nxt, n_nodes), torch.tensor([n_nodes], device=dev)]
        )
    ]
    for _ in range(max(1, (n_nodes + 1).bit_length())):
        jump.append(jump[-1][jump[-1]])
    idx = torch.arange(n_nodes + 1, device=dev)
    ends = jump[-1][:n_nodes] == n_nodes
    # nodes until the end
    cur, steps = idx[:n_nodes], torch.zeros(n_nodes, dtype=torch.long, device=dev)
    for k in reversed(range(len(jump))):
        step = jump[k][cur]
        go = step != n_nodes
        cur, steps = torch.where(go, step, cur), steps + go.long() * (1 << k)
    # cycles: where a walk is after n steps, then every node reachable from there
    on_cycle = torch.zeros(n_nodes + 1, dtype=torch.bool, device=dev)
    on_cycle[jump[-1][:n_nodes][~ends]] = True
    for k in range(len(jump)):
        on_cycle = on_cycle | torch.zeros_like(on_cycle).index_put(
            (jump[k],), on_cycle, accumulate=True
        )
    on_cycle[n_nodes] = False
    low = idx.clone()
    for k in range(len(jump)):
        low = torch.minimum(low, low[jump[k]])
    cycle_len = torch.bincount(low[:n_nodes][on_cycle[:n_nodes]], minlength=n_nodes + 1)
    # nodes before the cycle
    cur, tail = idx[:n_nodes], torch.zeros(n_nodes, dtype=torch.long, device=dev)
    for k in reversed(range(len(jump))):
        step = jump[k][cur]
        go = ~on_cycle[step]
        cur, tail = torch.where(go, step, cur), tail + go.long() * (1 << k)
    tail = torch.where(on_cycle[:n_nodes], 0, tail + 1)
    entry = torch.where(on_cycle[:n_nodes], idx[:n_nodes], jump[0][cur])
    length = torch.where(
        ends, steps + 1, tail + cycle_len[low[entry.clamp(max=n_nodes)]]
    )
    return jump, length, on_cycle[:n_nodes]


def jump_to(jump: list[Tensor], start: Tensor, steps: Tensor) -> Tensor:
    """The node `steps` pointer steps after `start`.

    Args:
        jump: Jump tables from walk_lengths.
        start: (n,) nodes.
        steps: (n,) step counts.

    Returns:
        (n,) nodes.
    """
    for k in range(len(jump)):
        start = torch.where((steps >> k) & 1 == 1, jump[k][start], start)
    return start
