"""Context manager that makes a compile faster without changing its result.

- paused_gc: no cyclic garbage collection inside. A compile builds millions of small objects
  (instructions, fx nodes, numpy object arrays); the collector walks all of them again and again
  (bwb_analytical: 16 s in generation-2 collections). Nothing is freed later than it would be
  anyway: the next collection after the block finds the cycles.

It restores the previous state on exit (also on an exception) and nests.
"""

import gc
from collections.abc import Iterator
from contextlib import contextmanager


@contextmanager
def paused_gc() -> Iterator[None]:
    """Disable the cyclic garbage collector inside the block (also usable as a decorator)."""
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()
