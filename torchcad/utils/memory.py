"""Chunked evaluation sized from the free memory of the device (CPU, CUDA, MPS). Private to torchcad.

run_chunked(fn, n, device) evaluates fn(start, stop) on n independent items and returns the outputs per chunk.
- A small call (n <= SMALL_ITEMS) runs as one fn(0, n).
- A larger call first runs a probe (the first items) and records its peak tensor memory. The probe's bytes per
  item and the free memory of the device give the chunk size. A call that fits then runs as one fn(0, n), the same
  as an unchunked call (the probe's work is lost, at most 1/8 of the items). A call that does not fit keeps the
  probe's output and runs the rest in chunks.
- An out-of-memory error (CUDA, MPS, a failed CPU allocation) halves the chunk and runs it again.
- On MPS a chunk also keeps its largest tensor below MPS_TENSOR_BYTES: MPS aborts the process on a tensor above
  2**32 bytes, whatever the free memory.

On the CPU an allocation that is too large often does not raise: the OS swaps, or kills the process. There, the
budget from the probe is the only protection. On a Mac, MPS shares the RAM with the system, so its budget is also
limited by the free RAM.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Any

import psutil
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten
from torch.utils.checkpoint import checkpoint as _checkpoint

SMALL_ITEMS = 4096  # calls with at most this many items run at once, without a probe
PROBE_ITEMS = 4096  # largest probe (a probe is also at most 1/8 of the items)
HEADROOM = 0.5  # share of the free memory one chunk may use (the rest: other tensors, fragmentation, estimate error)
MPS_TENSOR_BYTES = (
    2**31
)  # MPS aborts (no error to catch) on one tensor above 2**32 bytes: half of that limit

_FAILED = object()  # marks a chunk that ran out of memory


def run_chunked(
    fn: Callable[[int, int], Any],
    n: int,
    device: torch.device | str | None,
    checkpoint: bool = False,
) -> list:
    """fn(start, stop) over the items 0..n in chunks that fit the free memory of device.

    Args:
        fn: Evaluates the items start..stop. The items must be independent: the output of an item must not depend
            on the other items of its chunk.
        n: Number of items.
        device: Device of the work (None: CPU).
        checkpoint: Recompute each chunk in backward (torch.utils.checkpoint) when the call runs in more than one
            chunk with grad enabled. Then the saved tensors of only one chunk are alive at a time.

    Returns:
        The outputs of fn, one per chunk, in item order.

    Raises:
        MemoryError: One item does not fit in the free memory.
    """
    if n <= SMALL_ITEMS:
        return [fn(0, n)]
    device = torch.device(device or "cpu")
    probe = min(PROBE_ITEMS, n // 8)
    with _PeakBytes() as peak:
        first = fn(0, probe)
    per_item = max(peak.bytes, 1) / probe
    size = int(HEADROOM * free_bytes(device) / per_item)
    if device.type == "mps":
        size = min(size, int(MPS_TENSOR_BYTES * probe / max(peak.largest, 1)))
    if size >= n:
        del first
        whole = _attempt(fn, 0, n, device, False)
        if whole is not _FAILED:
            return [whole]
        first, size = None, n // 2
    if size < 1:
        _no_room(device, per_item)
    chunks, start = ([], 0) if first is None else ([first], probe)
    use_checkpoint = checkpoint and torch.is_grad_enabled()
    while start < n:
        stop = min(start + size, n)
        out = _attempt(fn, start, stop, device, use_checkpoint)
        if out is _FAILED:
            if stop - start == 1:
                _no_room(device, per_item)
            size = (stop - start) // 2
            continue
        chunks.append(out)
        start = stop
    return chunks


def free_bytes(device: torch.device | str | None) -> int:
    """Bytes that new tensors on device can use now.

    CUDA: the free device memory plus the memory PyTorch keeps cached but unused. MPS: the recommended working set
    minus what the driver holds, at most the free RAM. CPU: the available RAM, at most the free memory under the
    cgroup limit (SLURM jobs)."""
    device = torch.device(device or "cpu")
    if device.type == "cuda":
        free, _ = torch.cuda.mem_get_info(device)
        cached = torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(
            device
        )
        return free + cached
    host = _host_free()
    if device.type == "mps":
        mps = torch.mps.recommended_max_memory() - torch.mps.driver_allocated_memory()
        return max(min(host, mps), 0)
    return host


def ensure_fits(nbytes: int, device: torch.device | str | None, what: str) -> None:
    """Raise MemoryError if nbytes of new tensors on device exceed HEADROOM of its free memory.

    Args:
        nbytes: Bytes the next step allocates.
        device: Device of those tensors (None: CPU).
        what: The step, for the message, e.g. "interference: the tree's next level (1200000 cells)".
    """
    free = free_bytes(device)
    if nbytes > HEADROOM * free:
        raise MemoryError(
            f"{what} needs about {nbytes / 2**20:.0f} MB, more than half of the free memory "
            f"({free / 2**20:.0f} MB on {torch.device(device or 'cpu')}). Lower the resolution, evaluate fewer "
            "designs at once, or free memory on the device."
        )


def items_that_fit(bytes_per_item: float, device: torch.device | str | None) -> int:
    """How many items of bytes_per_item fit in HEADROOM of the free memory of device (at least 1). For loops whose
    chunks work in place (run_chunked runs its probe twice when the call fits), with the bytes per item counted by
    the caller."""
    return max(int(HEADROOM * free_bytes(device) / bytes_per_item), 1)


def _no_room(device: torch.device, per_item: float) -> None:
    """Raise MemoryError: one item (about per_item bytes) does not fit."""
    raise MemoryError(
        f"One item needs about {per_item / 2**20:.2f} MB, and the free memory of {device} "
        f"({free_bytes(device) / 2**20:.0f} MB) does not hold it. Lower the resolution, evaluate fewer designs at "
        "once, or free memory on the device."
    )


def _attempt(fn, start, stop, device, use_checkpoint):
    """fn(start, stop), or _FAILED after an out-of-memory error (the cache of device is emptied)."""
    try:
        if use_checkpoint:
            return _checkpoint(fn, start, stop, use_reentrant=False)
        return fn(start, stop)
    except (torch.OutOfMemoryError, RuntimeError) as error:
        if not _out_of_memory(error):
            raise
    # outside the except block: the traceback no longer holds the tensors of the failed chunk
    _empty_cache(device)
    return _FAILED


def _out_of_memory(error: Exception) -> bool:
    """Whether error is an allocation failure (CUDA, MPS or CPU)."""
    if isinstance(error, torch.OutOfMemoryError):
        return True
    text = str(error)
    return "out of memory" in text or "can't allocate memory" in text


def _empty_cache(device: torch.device) -> None:
    """Return the cached blocks of device to the driver."""
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def _host_free() -> int:
    """Available RAM, at most the free memory under the cgroup limit of this process."""
    free = psutil.virtual_memory().available
    limited = _cgroup_free()
    return free if limited is None else min(free, limited)


def _cgroup_free() -> int | None:
    """Free memory under the tightest cgroup memory limit of this process (cgroup v1 or v2, e.g. a SLURM job), None
    without a limit or outside Linux."""
    try:
        lines = Path("/proc/self/cgroup").read_text().splitlines()
    except OSError:
        return None
    best = None
    for line in lines:
        _, controllers, path = line.split(":", 2)
        if controllers == "":
            root, limit_file, usage_file = (
                Path("/sys/fs/cgroup"),
                "memory.max",
                "memory.current",
            )
        elif "memory" in controllers.split(","):
            root, limit_file, usage_file = (
                Path("/sys/fs/cgroup/memory"),
                "memory.limit_in_bytes",
                "memory.usage_in_bytes",
            )
        else:
            continue
        node = root / path.lstrip("/")
        while True:  # the limit can sit on any parent (job, step, task)
            try:
                limit = (node / limit_file).read_text().strip()
                usage = int((node / usage_file).read_text())
                if limit != "max" and int(limit) < 2**60:
                    free = max(int(limit) - usage, 0)
                    best = free if best is None else min(best, free)
            except (OSError, ValueError):
                pass
            if node == root or node == node.parent:
                break
            node = node.parent
    return best


class _PeakBytes(TorchDispatchMode):
    """Peak bytes of the tensor storages that the ops in the block allocate (inputs from before the block are not
    counted), and the bytes of the largest one. A storage counts until its last tensor from the block is gone."""

    def __enter__(self):
        self.live: dict[int, list[int]] = {}  # storage pointer -> [bytes, tensors]
        self.now = 0
        self.bytes = 0
        self.largest = 0
        return super().__enter__()

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        for t in tree_flatten(out)[0]:
            if isinstance(t, torch.Tensor) and t.layout == torch.strided:
                self._add(t)
        return out

    def _add(self, t: torch.Tensor) -> None:
        try:
            storage = t.untyped_storage()
            key = storage.data_ptr()
        except RuntimeError:  # no real storage (e.g. some tensors inside autograd backward): nothing to count
            return
        if key == 0:
            return
        if key in self.live:
            self.live[key][1] += 1
        else:
            self.live[key] = [storage.nbytes(), 1]
            self.now += storage.nbytes()
            self.bytes = max(self.bytes, self.now)
            self.largest = max(self.largest, storage.nbytes())
        weakref.finalize(t, self._drop, key)

    def _drop(self, key: int) -> None:
        entry = self.live.get(key)
        if entry is None:
            return
        entry[1] -= 1
        if entry[1] == 0:
            self.now -= entry[0]
            del self.live[key]
