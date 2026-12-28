"""Fixed-count solver loops that a tracer sees as one step.

`fixed_iterations(step, carries, n_steps)` runs `carries = step(*carries)` n_steps times, as a
plain Python loop. TorchCAD's compiler traces a program op by op, which would record every
step again (slow for Newton solvers with a line search). While the compiler traces
(inside `marked_iterations()`), the loop records the step once, between two marker ops:

    torchcad::iterate_begin(carries) -> carries        (copies)
    ... one step ...
    torchcad::iterate_end(new carries, n_steps) -> carries   (copies)

The compiler lowers the ops between the markers to one fixed-count loop instruction. In the trace
the values after iterate_end are those of one step (the trace only needs their shapes).
Outside `marked_iterations()` (eager TorchCAD) the markers are never used.
"""

import contextvars
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import torch
from torch import Tensor

from torchcad.utils.custom_ops import without_dynamo_guard

# Per thread and task: a compile in a background thread must not mark the loops of eager calls elsewhere.
_marking: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "torchcad_marked_iterations", default=False
)


@contextmanager
def marked_iterations() -> Iterator[None]:
    """Record fixed_iterations loops as one marked step inside the block (the compiler's trace)."""
    token = _marking.set(True)
    try:
        yield
    finally:
        _marking.reset(token)


def is_marking() -> bool:
    """True while the compiler traces."""
    return _marking.get()


# The innermost watch_iterations block, None outside of one.
_watcher: contextvars.ContextVar["IterationWatch | None"] = contextvars.ContextVar(
    "torchcad_iteration_watch", default=None
)


class IterationWatch:
    """What watch_iterations saw.

    Attributes:
        has_loop: A fixed_iterations loop ran in the block.
    """

    def __init__(self) -> None:
        self.has_loop = False


@contextmanager
def watch_iterations() -> Iterator[IterationWatch]:
    """See whether a fixed_iterations loop runs inside the block. Only the innermost block sees it."""
    watch = IterationWatch()
    token = _watcher.set(watch)
    try:
        yield watch
    finally:
        _watcher.reset(token)


@torch.library.custom_op("torchcad::iterate_begin", mutates_args=())
def _iterate_begin(carries: list[Tensor]) -> list[Tensor]:
    """Marker before the step: copies of the carries."""
    return [c.clone() for c in carries]


@_iterate_begin.register_fake
def _iterate_begin_fake(carries: list[Tensor]) -> list[Tensor]:
    return [torch.empty_like(c) for c in carries]


without_dynamo_guard(_iterate_begin)


@torch.library.custom_op("torchcad::iterate_end", mutates_args=())
def _iterate_end(carries: list[Tensor], n_steps: int) -> list[Tensor]:
    """Marker after the step: copies of the new carries; the step runs n_steps times."""
    return [c.clone() for c in carries]


@_iterate_end.register_fake
def _iterate_end_fake(carries: list[Tensor], n_steps: int) -> list[Tensor]:
    return [torch.empty_like(c) for c in carries]


without_dynamo_guard(_iterate_end)


def fixed_iterations(
    step: Callable[..., tuple[Tensor, ...]], carries: tuple[Tensor, ...], n_steps: int
) -> tuple[Tensor, ...]:
    """Run carries = step(*carries) n_steps times.

    The step must be the same computation every time: no Python branches on the step number or on
    tensor values (no early stop: use torch.where), and it reads nothing from earlier steps except the
    carries. The compiler records one step and repeats it, so a branch gives a compiled result that
    differs from eager with no error.

    Args:
        step: Function of the carries that returns the new carries (same count, same shapes).
        carries: Initial values.
        n_steps: Number of steps (>= 0).

    Returns:
        The carries after n_steps steps.
    """
    watch = _watcher.get()
    if watch is not None:
        watch.has_loop = True
    if not _marking.get() or n_steps < 2:
        for _ in range(n_steps):
            carries = tuple(step(*carries))
        return tuple(carries)
    marked = tuple(_iterate_begin(list(carries)))
    return tuple(_iterate_end(list(step(*marked)), n_steps))
