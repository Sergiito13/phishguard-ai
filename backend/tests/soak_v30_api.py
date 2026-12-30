"""Bounded offline workload for V30. No HTTP listener or real ML artifact.

Run from backend: python -B -m tests.soak_v30_api
All requests use the production ASGI application in-process. Model loading
and prediction are deterministic stubs, intentionally not model benchmarks.
"""

import argparse
import asyncio
from collections import defaultdict
from dataclasses import dataclass
import gc
from importlib import import_module
import json
import logging
import math
import platform
from threading import Event, Lock
from time import perf_counter, process_time
import tracemalloc
from unittest.mock import patch

import httpx

from app.main import app
from app.request_guard import INVALID_ANALYSIS_DETAIL
from app.services import model_service as service
from app.services.analysis_capacity import ANALYSIS_LIMIT, AnalysisCapacity
from app.services.model_integrity import ModelUnavailableError
from tests.benchmark_v27_api import memory_bytes, percentile


route = import_module("app.api.routes.analyze")
ANALYZE = "/api/v1/analyze"
HEALTH = "/api/v1/health"
READINESS = "/api/v1/readiness"
FIXTURE = "https://resilience.invalid/fixture"
PRIVATE_MARKER = "SYNTHETIC_INTERNAL_ERROR"
WORKER_TIMEOUT = 3
CANCELLED = 2
EXCESS = 4
SATURATION_DETAIL = "Analysis capacity temporarily unavailable."
MODEL_DETAIL = "Machine Learning model is unavailable."
ERROR_DETAIL = "An unexpected analysis error occurred."


@dataclass(frozen=True, slots=True)
class SoakConfig:
    rounds: int = 120
    hold_seconds: float = .2
    sample_every: int = 12
    budget_seconds: int = 90

    def __post_init__(self):
        if type(self.rounds) is not int or not 1 <= self.rounds <= 240:
            raise ValueError("rounds must be an integer in [1, 240]")
        if (type(self.hold_seconds) not in (int, float)
                or not math.isfinite(self.hold_seconds)
                or not 0 <= self.hold_seconds <= .25):
            raise ValueError("hold_seconds must be finite in [0, .25]")
        if type(self.sample_every) is not int or not 1 <= self.sample_every <= 240:
            raise ValueError("sample_every must be an integer in [1, 240]")
        if type(self.budget_seconds) is not int or not 5 <= self.budget_seconds <= 90:
            raise ValueError("budget_seconds must be an integer in [5, 90]")


class RoundGate:
    def __init__(self):
        self.release = Event()
        self.lock = Lock()
        self.started = 0
        self.timed_out = False

    def enter(self):
        with self.lock:
            self.started += 1
        if not self.release.wait(WORKER_TIMEOUT):
            with self.lock:
                self.timed_out = True
            raise TimeoutError(PRIVATE_MARKER)

    async def wait_until_full(self):
        deadline = perf_counter() + WORKER_TIMEOUT
        while perf_counter() < deadline:
            with self.lock:
                if self.started == ANALYSIS_LIMIT:
                    return
            await asyncio.sleep(.002)
        raise TimeoutError("Synthetic gate did not reach configured capacity")


class SyntheticModel:
    def __init__(self):
        self.loads = 0
        self.preflights = 0
        self.predictions = 0
        self.lock = Lock()
        self.gate = None

    def preflight(self):
        self.preflights += 1

    def load(self):
        self.loads += 1
        if self.loads == 1:
            raise ModelUnavailableError(PRIVATE_MARKER)
        return {"synthetic": True}

    def predict(self, url, package):
        assert package == {"synthetic": True}
        assert url.startswith(FIXTURE)
        with self.lock:
            self.predictions += 1
        if self.gate is not None:
            self.gate.enter()
        if url.endswith("/fault"):
            raise RuntimeError(PRIVATE_MARKER)
        return dict(url=url, prediction="not_flagged", phishing_score=.1,
                    threshold=.5, calibrated=False, model_version="synthetic-v30",
                    features_analyzed=20)


class AggregateLogObserver(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.WARNING)
        self.errors = 0
        self.private_marker_leaked = False

    def emit(self, record):
        if record.levelno >= logging.ERROR:
            self.errors += 1
        message = record.getMessage()
        if PRIVATE_MARKER in message or FIXTURE in message:
            self.private_marker_leaked = True


class Observations:
    def __init__(self):
        self.http = dict(attempts=0, success=0, cancelled_awaiters=0,
                         capacity_503=0, model_503=0, worker_500=0, invalid_422=0)
        self.probes = dict(health_200=0, ready_200=0, invalid_422=0)
        self.latencies = defaultdict(list)

    async def post(self, client, url, expected, latency_kind=None, detail=None):
        self.http["attempts"] += 1
        start = perf_counter()
        try:
            response = await client.post(ANALYZE, json={"url": url})
        except asyncio.CancelledError:
            self.http["cancelled_awaiters"] += 1
            raise
        elapsed_ms = (perf_counter() - start) * 1000
        assert response.status_code == expected
        if latency_kind:
            self.latencies[latency_kind].append(elapsed_ms)
        data = response.json()
        if expected == 200:
            assert data["url"] == url and data["prediction"] == "not_flagged"
            assert data["model_version"] == "synthetic-v30"
            self.http["success"] += 1
        else:
            assert data == {"detail": detail}
            assert PRIVATE_MARKER not in response.text and FIXTURE not in response.text
            if expected == 503 and detail == SATURATION_DETAIL:
                assert response.headers["Retry-After"] == "1"
                self.http["capacity_503"] += 1
            elif expected == 503:
                self.http["model_503"] += 1
            elif expected == 500:
                self.http["worker_500"] += 1
            elif expected == 422:
                self.http["invalid_422"] += 1
        return response

    async def probe(self, client, path, key, expected, payload):
        start = perf_counter()
        response = await client.get(path)
        assert response.status_code == expected and response.json() == payload
        if path == READINESS:
            assert response.headers["Cache-Control"] == "no-store"
        if key:
            self.probes[key] += 1
            self.latencies[key].append((perf_counter() - start) * 1000)

    def summarized_latency(self):
        return {key: {"count": len(values),
                      "p50": round(percentile(values, .5), 3),
                      "p95": round(percentile(values, .95), 3),
                      "max": round(max(values), 3)}
                for key, values in sorted(self.latencies.items())}


READY = {"status": "ready", "model": "loaded_verified"}
HEALTHY = {"status": "healthy", "service": "PhishGuard AI API", "version": "0.1.0"}


async def wait_drained(capacity):
    deadline = perf_counter() + WORKER_TIMEOUT
    while perf_counter() < deadline:
        if capacity.snapshot()["active"] == 0:
            return
        await asyncio.sleep(.002)
    raise TimeoutError("Analysis gate did not drain")


async def cold_recovery(client, observations):
    await observations.probe(client, READINESS, None, 200,
                             {"status": "ready", "model": "preflight_verified"})
    await observations.post(client, FIXTURE, 503, "cold_model_503", MODEL_DETAIL)
    await observations.probe(client, READINESS, None, 503,
                             {"status": "not_ready", "model": "unavailable"})
    await observations.post(client, FIXTURE, 200, "cold_recovery_200")
    await observations.probe(client, READINESS, None, 200, READY)


async def exercise_round(client, capacity, synthetic, observations, config):
    gate = RoundGate()
    synthetic.gate = gate
    before = capacity.snapshot()
    workers = [asyncio.create_task(observations.post(
        client, f"{FIXTURE}/{i}" if i < ANALYSIS_LIMIT - 1 else FIXTURE + "/fault",
        200 if i < ANALYSIS_LIMIT - 1 else 500,
        "contended_200" if i < ANALYSIS_LIMIT - 1 else "worker_500",
        None if i < ANALYSIS_LIMIT - 1 else ERROR_DETAIL,
    )) for i in range(ANALYSIS_LIMIT)]
    try:
        await gate.wait_until_full()
        await asyncio.sleep(config.hold_seconds)
        for task in workers[:CANCELLED]:
            task.cancel()
        cancelled = await asyncio.gather(*workers[:CANCELLED], return_exceptions=True)
        assert all(isinstance(exc, asyncio.CancelledError) for exc in cancelled)
        assert capacity.snapshot()["active"] == ANALYSIS_LIMIT
        await asyncio.gather(*(observations.post(
            client, FIXTURE, 503, "capacity_503", SATURATION_DETAIL,
        ) for _ in range(EXCESS)))
        await observations.probe(client, HEALTH, "health_200", 200, HEALTHY)
        await observations.probe(client, READINESS, "ready_200", 200, READY)
        await observations.post(client, "ftp://resilience.invalid", 422,
                                "invalid_422", INVALID_ANALYSIS_DETAIL)
        observations.probes["invalid_422"] += 1
        assert capacity.snapshot()["active"] == ANALYSIS_LIMIT
    finally:
        gate.release.set()
        outcomes = await asyncio.gather(*workers, return_exceptions=True)
        # Cancelled awaiters may have already detached; wait for real completion.
        await wait_drained(capacity)
        synthetic.gate = None
    assert not gate.timed_out
    assert all(not isinstance(outcome, BaseException) for outcome in outcomes[CANCELLED:])
    await observations.post(client, FIXTURE, 200, "recovery_200")
    await wait_drained(capacity)
    after = capacity.snapshot()
    assert after["active"] == 0
    assert after["admitted"] - before["admitted"] == ANALYSIS_LIMIT + 1
    assert after["completed"] - before["completed"] == ANALYSIS_LIMIT + 1
    assert after["saturated"] - before["saturated"] == EXCESS
    assert after["failed"] - before["failed"] == 1
    assert after["cancelled_before_start"] == before["cancelled_before_start"]


def memory_sample(phase, completed):
    gc.collect()
    working_set, process_peak = memory_bytes()
    current, peak = tracemalloc.get_traced_memory()
    return dict(phase=phase, rounds_completed=completed,
                working_set_bytes=working_set, process_peak_working_set_bytes=process_peak,
                python_traced_current_bytes=current, python_traced_peak_bytes=peak)


async def run_soak(config=SoakConfig()):
    if tracemalloc.is_tracing():
        raise RuntimeError("Run soak in a process without active tracemalloc")
    capacity = AnalysisCapacity(limit=ANALYSIS_LIMIT)
    synthetic = SyntheticModel()
    observations = Observations()
    log = AggregateLogObserver()
    samples = []
    completed = 0
    wall = perf_counter()
    cpu = process_time()
    service.get_model.cache_clear()
    tracemalloc.start()
    route.logger.addHandler(log)
    try:
        with patch.object(route.logger, "propagate", False),              patch.object(route, "capacity", capacity),              patch.object(service, "_integrity_preflight", synthetic.preflight),              patch.object(service, "load_model", synthetic.load),              patch.object(service, "predict_url", synthetic.predict):
            # Leave a cleanup reserve inside the configured deadline. Each
            # running synthetic worker also has its own hard wait bound.
            async with asyncio.timeout(config.budget_seconds - 4):
                async with app.router.lifespan_context(app):
                    async with httpx.AsyncClient(
                        transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                        base_url="http://offline.invalid",
                    ) as client:
                        await cold_recovery(client, observations)
                        await wait_drained(capacity)
                        samples.append(memory_sample("warm", 0))
                        for _ in range(config.rounds):
                            await exercise_round(client, capacity, synthetic, observations, config)
                            completed += 1
                            if completed % config.sample_every == 0 or completed == config.rounds:
                                samples.append(memory_sample("drained", completed))
    finally:
        if synthetic.gate is not None:
            synthetic.gate.release.set()
        capacity.close()
        service.get_model.cache_clear()
        route.logger.removeHandler(log)
        samples.append(memory_sample("closed", completed))
        tracemalloc.stop()

    assert completed == config.rounds
    assert synthetic.loads == 2 and synthetic.preflights == 1
    assert not log.private_marker_leaked
    stats = capacity.snapshot()
    assert stats["active"] == 0 and stats["admitted"] == stats["completed"]
    return dict(
        rounds_completed=completed, configured_hold_ms=config.hold_seconds * 1000,
        configured_budget_s=config.budget_seconds,
        elapsed_s=round(perf_counter() - wall, 3), process_cpu_s=round(process_time() - cpu, 3),
        http_analysis=observations.http, probes=observations.probes,
        capacity=stats, latency_ms=observations.summarized_latency(),
        synthetic=dict(loads=synthetic.loads, preflights=synthetic.preflights,
                       predictions=synthetic.predictions),
        log_observations=dict(errors=log.errors, private_marker_leaked=log.private_marker_leaked),
        memory=dict(samples=samples,
                    note="GC checkpoints; working set is OS resident memory, tracemalloc is Python allocations only"),
        python=platform.python_version(), platform=platform.system(),
        basis="In-process production ASGI and service with deliberately blocked/failing synthetic loader and prediction. No network, estimator or production load; not SLA.",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=120)
    parser.add_argument("--hold-seconds", type=float, default=.2)
    parser.add_argument("--sample-every", type=int, default=12)
    parser.add_argument("--budget-seconds", type=int, default=90)
    try:
        config = SoakConfig(**vars(parser.parse_args()))
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(asyncio.run(run_soak(config)), indent=2))


if __name__ == "__main__":
    main()
