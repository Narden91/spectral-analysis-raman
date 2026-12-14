"""Shared parallel-worker resolution and single-thread BLAS runtime guards."""

from __future__ import annotations

import contextlib
import multiprocessing
import os
from functools import lru_cache
from typing import Any

BOOTSTRAP_WORKER_ENV_VAR = "_PAIRED_LIPID_IN_BOOTSTRAP_WORKER"


@lru_cache(maxsize=1)
def _get_threadpool_controller() -> Any | None:
    """Create and memoize one ThreadpoolController per process so DLL enumeration runs once."""
    try:
        # Ensure SciPy's OpenBLAS DLL is loaded before enumeration so both NumPy and SciPy pools are controlled.
        import scipy.linalg  # noqa: F401
        from threadpoolctl import ThreadpoolController

        return ThreadpoolController()
    except Exception:
        return None


def _single_thread_blas() -> contextlib.AbstractContextManager[Any]:
    """Restrict BLAS thread pools to 1 thread for small-matrix CPU loops and parallel workers."""
    controller = _get_threadpool_controller()
    if controller is None:
        return contextlib.nullcontext()
    return controller.limit(limits=1, user_api="blas")


def in_nested_worker() -> bool:
    """Return True when executing inside a worker pool or nested joblib parallel context."""
    if os.environ.get(BOOTSTRAP_WORKER_ENV_VAR) == "1":
        return True
    if multiprocessing.parent_process() is not None:
        return True
    try:
        import joblib.parallel

        active_backend, _ = joblib.parallel.get_active_backend()
        if getattr(active_backend, "nesting_level", 0) > 0:
            return True
    except Exception:
        pass
    return False


def resolve_parallel_workers(n_tasks: int, n_jobs: int | None) -> int:
    """Resolve effective worker count while preventing nested-pool oversubscription."""
    if n_tasks <= 1 or n_jobs == 0 or n_jobs == 1:
        return 1
    if in_nested_worker():
        return 1
    cpu_cnt = os.cpu_count() or 1
    if n_jobs is None or int(n_jobs) == -1:
        raw = cpu_cnt
    elif int(n_jobs) < -1:
        raw = max(1, cpu_cnt + 1 + int(n_jobs))
    else:
        raw = int(n_jobs)
    if raw <= 1:
        return 1
    return min(raw, n_tasks)
