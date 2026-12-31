"""Bounded process-local HTTP observations; no per-request records or input data."""

import asyncio
from bisect import bisect_left
from threading import Lock
from time import perf_counter_ns

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.request_guard import is_analysis_request
from app.services.analysis_capacity import MAX_COUNTER

ROUTES = ("analyze", "health", "readiness")
OUTCOMES = ("2xx", "413", "422", "4xx_other", "503", "5xx_other", "other",
            "cancelled", "disconnected", "incomplete", "exception")
LATENCY_UPPER_BOUNDS_MS = (1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000)
_LATENCY_UPPER_BOUNDS_NS = tuple(value * 1_000_000 for value in LATENCY_UPPER_BOUNDS_MS)


class OperationalMetrics:
    """Fixed labels and histogram storage, with one lock per complete observation."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._routes = {
            route: {
                "observations": 0,
                "outcomes": dict.fromkeys(OUTCOMES, 0),
                "latency_buckets": [0] * (len(LATENCY_UPPER_BOUNDS_MS) + 1),
                "latency_ns_total": 0,
                "latency_ns_max": 0,
                "counters_saturated": False,
            }
            for route in ROUTES
        }

    def observe(self, route: str, outcome: str, elapsed_ns: int) -> None:
        # Internal callers use only the fixed labels. Reject any unknown label
        # rather than allow client input to become a key or create new state.
        if route not in ROUTES or outcome not in OUTCOMES or elapsed_ns < 0:
            raise ValueError("Invalid operational observation")
        bucket = bisect_left(_LATENCY_UPPER_BOUNDS_NS, elapsed_ns)
        with self._lock:
            data = self._routes[route]
            counts = data["outcomes"]
            buckets = data["latency_buckets"]
            observations = data["observations"] + 1
            outcome_count = counts[outcome] + 1
            bucket_count = buckets[bucket] + 1
            duration = data["latency_ns_total"] + elapsed_ns
            maximum = max(data["latency_ns_max"], elapsed_ns)
            if max(observations, outcome_count, bucket_count, duration, maximum) > MAX_COUNTER:
                data["counters_saturated"] = True
            data["observations"] = min(MAX_COUNTER, observations)
            counts[outcome] = min(MAX_COUNTER, outcome_count)
            buckets[bucket] = min(MAX_COUNTER, bucket_count)
            data["latency_ns_total"] = min(MAX_COUNTER, duration)
            data["latency_ns_max"] = min(MAX_COUNTER, maximum)

    def snapshot(self) -> dict:
        with self._lock:
            return {
                name: {**data, "outcomes": dict(data["outcomes"]),
                       "latency_buckets": list(data["latency_buckets"])}
                for name, data in self._routes.items()
            }


def _metric_route(scope: Scope) -> str | None:
    if scope["type"] != "http":
        return None
    if is_analysis_request(scope):
        return "analyze"
    if scope["method"] != "GET":
        return None
    path = scope["path"]
    root = scope.get("root_path", "").rstrip("/")
    if root and path.startswith(root + "/"):
        path = path[len(root):]
    if path in ("/api/v1/health", "/api/v1/health/"):
        return "health"
    if path in ("/api/v1/readiness", "/api/v1/readiness/"):
        return "readiness"
    return None


def _status_outcome(status: int) -> str:
    if 200 <= status < 300:
        return "2xx"
    if status in (413, 422, 503):
        return str(status)
    if 400 <= status < 500:
        return "4xx_other"
    if 500 <= status < 600:
        return "5xx_other"
    return "other"


class OperationalMetricsMiddleware:
    """Observe terminal ASGI outcomes without reading or retaining request data.

    Durations cover body handling and local response transmission, not network
    delivery. Cancellation/failed sends do not become successful responses.
    """

    def __init__(self, app: ASGIApp, metrics: OperationalMetrics):
        self.app = app
        self.metrics = metrics

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        route = _metric_route(scope)
        if route is None:
            await self.app(scope, receive, send)
            return
        started = perf_counter_ns()
        status: int | None = None
        terminal: str | None = None
        disconnected = False

        async def measured_receive() -> Message:
            nonlocal disconnected
            message = await receive()
            if message["type"] == "http.disconnect":
                disconnected = True
            return message

        async def measured_send(message: Message) -> None:
            nonlocal status, terminal
            # Only mark a completed observation after the final body send
            # succeeds; do not retain headers, body, client or exception text.
            await send(message)
            if message["type"] == "http.response.start":
                status = message["status"]
            elif (message["type"] == "http.response.body"
                  and not message.get("more_body", False)
                  and status is not None):
                terminal = "disconnected" if disconnected else _status_outcome(status)

        try:
            await self.app(scope, measured_receive, measured_send)
        except asyncio.CancelledError:
            terminal = terminal or "cancelled"
            raise
        except Exception:
            terminal = terminal or "exception"
            raise
        finally:
            outcome = terminal or ("disconnected" if disconnected else "incomplete")
            self.metrics.observe(route, outcome, perf_counter_ns() - started)
