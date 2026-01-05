"""Chunked evaluation sized from the free memory (torchcad.utils.memory)."""

import pytest
import torch

from torchcad.utils import memory
from torchcad.utils.memory import _PeakBytes, ensure_fits, free_bytes, run_chunked

N = 20_000


def squares(calls):
    """fn(start, stop) -> the squares of start..stop, and the chunk sizes in calls."""

    def fn(start, stop):
        calls.append(stop - start)
        return torch.arange(start, stop, dtype=torch.float64) ** 2

    return fn


def test_small_call_runs_once():
    calls = []
    out = run_chunked(squares(calls), 100, "cpu")
    assert calls == [100] and len(out) == 1


def test_call_that_fits_runs_whole_after_the_probe():
    calls = []
    out = run_chunked(squares(calls), N, "cpu")
    assert calls == [min(memory.PROBE_ITEMS, N // 8), N]
    assert torch.equal(out[0], torch.arange(N, dtype=torch.float64) ** 2)


def test_chunks_cover_all_items_in_order(monkeypatch):
    monkeypatch.setattr(memory, "free_bytes", lambda device: 20_000)
    calls = []
    out = torch.cat(run_chunked(squares(calls), N, "cpu"))
    assert len(calls) > 2
    assert torch.equal(out, torch.arange(N, dtype=torch.float64) ** 2)


def test_out_of_memory_halves_the_chunk_and_retries():
    calls = []

    def fn(start, stop):
        calls.append(stop - start)
        if stop - start > 3000:
            raise torch.OutOfMemoryError("CUDA out of memory (test)")
        return torch.arange(start, stop, dtype=torch.float64)

    out = torch.cat(run_chunked(fn, N, "cpu"))
    assert torch.equal(out, torch.arange(N, dtype=torch.float64))
    assert calls[1:4] == [N, N // 2, N // 4]  # the whole call and two halves fail
    assert max(calls[4:]) <= 3000


def test_other_errors_pass_through():
    def fn(start, stop):
        raise RuntimeError("a bug, not memory")

    with pytest.raises(RuntimeError, match="a bug"):
        run_chunked(fn, N, "cpu")


def test_one_item_too_big_raises(monkeypatch):
    monkeypatch.setattr(memory, "free_bytes", lambda device: 0)
    with pytest.raises(MemoryError, match="One item needs"):
        run_chunked(squares([]), N, "cpu")


def test_checkpointed_chunks_give_the_same_slope(monkeypatch):
    weight = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
    points = torch.randn(N, 3, dtype=torch.float64)

    def fn(start, stop):
        return (weight * points[start:stop]).sin().sum(-1)

    whole = fn(0, N).sum()
    monkeypatch.setattr(memory, "free_bytes", lambda device: 50_000)
    parts = run_chunked(fn, N, "cpu", checkpoint=True)
    assert len(parts) > 2
    chunked = torch.cat(parts).sum()
    (slope,) = torch.autograd.grad(whole, weight)
    (chunked_slope,) = torch.autograd.grad(chunked, weight)
    assert torch.allclose(chunked, whole, rtol=1e-12)
    assert torch.allclose(chunked_slope, slope, rtol=1e-12)


def test_peak_bytes_counts_storages_until_their_last_view():
    x = torch.randn(100_000, 3)
    with _PeakBytes() as peak:
        y = (x * 2).sin()  # two temporaries of 1.2 MB, the first freed after sin
        view = y[:10].detach()
        del y
    assert peak.bytes == 2 * x.nbytes and peak.largest == x.nbytes
    assert peak.now == x.nbytes  # the view keeps the storage of y
    del view
    assert peak.now == 0


@pytest.mark.parametrize("device", ["cpu", "cuda", "mps"])
def test_free_bytes_is_positive(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA")
    if device == "mps" and not torch.backends.mps.is_available():
        pytest.skip("no MPS")
    assert free_bytes(device) > 0


def test_ensure_fits_raises_with_the_step_name(monkeypatch):
    monkeypatch.setattr(memory, "free_bytes", lambda device: 1000)
    ensure_fits(100, "cpu", "a small step")
    with pytest.raises(MemoryError, match="a big step needs"):
        ensure_fits(10**6, "cpu", "a big step")


def test_mps_chunks_keep_tensors_below_the_mps_limit(monkeypatch):
    """MPS aborts on one tensor above 2**32 bytes, so a chunk stays below MPS_TENSOR_BYTES whatever the free memory."""
    monkeypatch.setattr(memory, "free_bytes", lambda device: 10**15)
    monkeypatch.setattr(
        memory, "MPS_TENSOR_BYTES", 8 * 5000
    )  # float64: 5000 items per tensor
    calls = []
    out = torch.cat(run_chunked(squares(calls), N, "mps"))
    assert max(calls[1:]) <= 5000
    assert torch.equal(out, torch.arange(N, dtype=torch.float64) ** 2)
