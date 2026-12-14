"""Lightweight cache-invalidation registry decoupling store writes from loader caches."""

from __future__ import annotations

from collections.abc import Callable

_CACHE_CLEAR_HOOKS: dict[str, Callable[[], None]] = {}


def register_cache_clear_hook(name: str, callback: Callable[[], None]) -> None:
    """Register a named zero-argument callback invoked when a store is rebuilt or replaced."""
    _CACHE_CLEAR_HOOKS[str(name)] = callback


def notify_store_mutated() -> None:
    """Run every registered cache-clear callback after or before store replacement."""
    for callback in list(_CACHE_CLEAR_HOOKS.values()):
        callback()
