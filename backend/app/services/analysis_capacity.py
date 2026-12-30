"""Bound the number of submitted/running analysis workers in this process.

A concurrent Future owns admission until its actual completion, even if an
awaiting ASGI task is cancelled. Only aggregate counters (no inputs) are held.
"""

from concurrent.futures import Future, ThreadPoolExecutor
from threading import Lock
from time import perf_counter_ns
from typing import Callable, TypeVar

T = TypeVar("T")
MAX_COUNTER = (1 << 63) - 1
ANALYSIS_LIMIT = 8
RETRY_AFTER_SECONDS = 1


class CapacityUnavailable(RuntimeError):
    """No worker can be admitted without queueing behind the configured limit."""


class AnalysisCapacity:
    def __init__(self, limit: int = ANALYSIS_LIMIT):
        if type(limit) is not int or limit <= 0:
            raise ValueError("Invalid analysis capacity")
        self._limit = limit
        self._lock = Lock()
        self._executor = ThreadPoolExecutor(max_workers=limit, thread_name_prefix="analysis")
        self._closed = False
        self._stats = dict(active=0, peak_active=0, admitted=0, completed=0,
                           failed=0, saturated=0, cancelled_before_start=0,
                           latency_ns_total=0, latency_ns_max=0)

    def _increment(self, key: str, amount: int = 1) -> None:
        self._stats[key] = min(MAX_COUNTER, self._stats[key] + amount)

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {"limit": self._limit, **self._stats}

    def submit(self, work: Callable[[], T]) -> Future[T]:
        with self._lock:
            if self._closed or self._stats["active"] >= self._limit:
                self._increment("saturated")
                raise CapacityUnavailable("Analysis capacity unavailable")
            # Keep submission atomic with close and count scheduled work as active.
            started = perf_counter_ns()
            try:
                future = self._executor.submit(work)
            except RuntimeError as exc:
                self._increment("saturated")
                raise CapacityUnavailable("Analysis capacity unavailable") from exc
            self._stats["active"] += 1
            self._increment("admitted")
            self._stats["peak_active"] = max(self._stats["peak_active"], self._stats["active"])
        # A Future may already have completed; do not invoke its callback while
        # holding our non-reentrant lock. Cancelled awaiters cannot free slots.
        future.add_done_callback(lambda completed: self._finished(completed, started))
        return future

    def _finished(self, future: Future, started: int) -> None:
        elapsed = perf_counter_ns() - started
        with self._lock:
            self._stats["active"] -= 1
            self._increment("completed")
            if future.cancelled():
                self._increment("cancelled_before_start")
            elif future.exception() is not None:
                self._increment("failed")
            self._increment("latency_ns_total", elapsed)
            self._stats["latency_ns_max"] = min(MAX_COUNTER, max(self._stats["latency_ns_max"], elapsed))

    def close(self) -> None:
        """Reject admission, cancel unscheduled work, wait for running workers."""
        with self._lock:
            self._closed = True
        self._executor.shutdown(wait=True, cancel_futures=True)


# Process-lifetime pool; no eager threads/model load. Python's executor shutdown
# waits for running jobs even if server/request cancellation has occurred.
capacity = AnalysisCapacity()
