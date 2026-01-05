"""Compile cache cap (torchcad/compiler/cache_limits.py): LRU eviction at TORCHCAD_COMPILE_CACHE_SIZE entries."""

import pytest

from torchcad.compiler import cache_limits
from torchcad.compiler.backends.cuda import runtime as runtime_cuda
from torchcad.compiler.cache_limits import LRUCache
from torchcad.compiler.kernels import blocks
from torchcad.compiler.templates import registry
from torchcad.octree import api
from torchcad.octree.cuda import pipeline, source


def test_lru_drops_the_least_recently_used(monkeypatch: pytest.MonkeyPatch) -> None:
    """Size 3: a read keeps an entry; the oldest unread one is dropped and reported to on_evict."""
    monkeypatch.setenv(cache_limits.CACHE_SIZE_ENV, "3")
    dropped = []
    cache = LRUCache(lambda k, v: dropped.append(k))
    for k in "abc":
        cache[k] = k.upper()
    assert cache["a"] == "A"  # a is now the most recent
    cache["d"] = "D"
    assert list(cache) == ["c", "a", "d"] and dropped == ["b"]
    assert cache.get("b") is None and cache.get("c") == "C"
    cache["e"] = "E"
    assert dropped == ["b", "a"] and len(cache) == 3


def test_no_cap_and_default(monkeypatch: pytest.MonkeyPatch) -> None:
    """0 turns the cap off; without the variable the default applies."""
    monkeypatch.setenv(cache_limits.CACHE_SIZE_ENV, "0")
    cache = LRUCache()
    for k in range(1000):
        cache[k] = k
    assert len(cache) == 1000
    monkeypatch.delenv(cache_limits.CACHE_SIZE_ENV)
    assert cache_limits.cache_size() == cache_limits.DEFAULT_CACHE_SIZE > 0


def test_compile_caches_are_capped() -> None:
    """The caches that grow with every new tree use the cap (kernels, parts, templates, octree programs and state)."""
    for cache in (
        runtime_cuda._cache,
        blocks._compiled,
        registry._by_signature,
        source._programs,
        source._reused,
        api._learned,
        pipeline._remembered,
    ):
        assert isinstance(cache, LRUCache)
