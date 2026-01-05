"""Size cap for the compiler's in-process caches (kernels, part kernels, template modules, octree programs).

Every new program tree adds entries (a design loop over YAML edits can make thousands). Each cache keeps
at most TORCHCAD_COMPILE_CACHE_SIZE entries (default 512; 0 or less: no cap) and drops the least recently
used one beyond that. A dropped entry is compiled again when needed; objects already handed out (a loaded
kernel held by a compiled field) stay valid.

Only these kernel and compile objects are capped; process memory is not bounded. Traced tapes, torch_ops
kernel handles and the per-program compile entries (prog._compiled) are not in these caches.
"""

import os
import threading
from collections import OrderedDict
from collections.abc import Callable, Hashable

CACHE_SIZE_ENV = "TORCHCAD_COMPILE_CACHE_SIZE"
DEFAULT_CACHE_SIZE = 512
_MISSING = object()


def cache_size() -> int:
    """Entries per cache: TORCHCAD_COMPILE_CACHE_SIZE, else DEFAULT_CACHE_SIZE (<= 0: no cap)."""
    return int(os.environ.get(CACHE_SIZE_ENV, DEFAULT_CACHE_SIZE))


class LRUCache(OrderedDict):
    """dict with least-recently-used eviction at cache_size() entries (read at every insert).

    Args:
        on_evict: Called with (key, value) of each dropped entry.
    """

    def __init__(
        self, on_evict: Callable[[Hashable, object], None] | None = None
    ) -> None:
        super().__init__()
        self._on_evict = on_evict
        self._lock = threading.RLock()  # compile threads insert too

    def __getitem__(self, key: Hashable) -> object:
        with self._lock:
            value = super().__getitem__(key)
            self.move_to_end(key)
            return value

    def get(self, key: Hashable, default: object = None) -> object:
        with self._lock:
            value = super().get(key, _MISSING)
            if value is _MISSING:
                return default
            self.move_to_end(key)
            return value

    def __setitem__(self, key: Hashable, value: object) -> None:
        with self._lock:
            super().__setitem__(key, value)
            self.move_to_end(key)
            limit = cache_size()
            while 0 < limit < len(self):
                old_key, old_value = self.popitem(last=False)
                if self._on_evict is not None:
                    self._on_evict(old_key, old_value)
