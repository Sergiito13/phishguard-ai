"""V31 process-local diagnostics: synthetic ASGI traffic, no real URL/model."""
import asyncio
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from importlib import import_module

import httpx
import pytest
from fastapi.testclient import TestClient

from app import main
from app.services import model_service as service
from app.services.analysis_capacity import AnalysisCapacity
from app.services.model_integrity import ModelUnavailableError

route = import_module("app.api.routes.analyze")
SECRET = "SYNTHETIC_PRIVATE_INPUT_V31"
URL = f"https://metrics.invalid/{SECRET}?token={SECRET}"
ANALYZE = "/api/v1/analyze"


def result(url):
    return dict(url=url, prediction="not_flagged", phishing_score=0.1, threshold=0.5,
                calibrated=False, model_version="synthetic", features_analyzed=20)


def test_asgi_aggregate_outcomes_preserve_api_and_privacy(monkeypatch, caplog):
    # Reuse the serving entry point and real admission/validation, never load a model.
    pool = AnalysisCapacity(limit=1)
    monkeypatch.setattr(route, "capacity", pool)
    monkeypatch.setattr(route, "analyze_url", result)
    monkeypatch.setattr(service, "readiness_model", lambda: "unknown")
    monkeypatch.setattr(main.health, "readiness_model", service.readiness_model)
    before = main.operational_snapshot()
    client = TestClient(main.app, raise_server_exceptions=False)
    try:
        assert client.get("/api/v1/health").status_code == 200
        assert client.get("/api/v1/readiness").status_code == 503
        monkeypatch.setattr(service, "readiness_model", lambda: "loaded_verified")
        monkeypatch.setattr(main.health, "readiness_model", service.readiness_model)
        assert client.get("/api/v1/readiness").status_code == 200
        success = client.post(ANALYZE, json={"url": URL})
        assert success.status_code == 200 and success.json()["url"] == URL
        assert client.post(ANALYZE, json={"url": "ftp://metrics.invalid"}).status_code == 422
        assert client.post(ANALYZE, json={"url": URL, "extra": SECRET * 2000}).status_code == 413

        def unavailable(url):
            raise ModelUnavailableError(SECRET)
        monkeypatch.setattr(route, "analyze_url", unavailable)
        assert client.post(ANALYZE, json={"url": URL}).status_code == 503

        def fail(url):
            raise RuntimeError(SECRET)
        monkeypatch.setattr(route, "analyze_url", fail)
        assert client.post(ANALYZE, json={"url": URL}).status_code == 500
        assert client.get(f"/{SECRET}").status_code == 404
        assert client.options(ANALYZE, headers={"Origin": "http://localhost:5173",
                                               "Access-Control-Request-Method": "POST"}).status_code == 200
        assert client.get("/metrics").status_code == 404
        after = main.operational_snapshot()
        assert after["scope"] == "process_local"
        assert set(after["routes"]) == {"analyze", "health", "readiness"}
        assert after["readiness"] == "loaded_verified"
        a, b = after["routes"]["analyze"], before["routes"]["analyze"]
        assert a["observations"] - b["observations"] == 5
        for outcome in ("2xx", "413", "422", "503", "5xx_other"):
            assert a["outcomes"][outcome] - b["outcomes"][outcome] == 1
        assert sum(a["latency_buckets"]) - sum(b["latency_buckets"]) == 5
        assert after["routes"]["health"]["outcomes"]["2xx"] - before["routes"]["health"]["outcomes"]["2xx"] == 1
        assert after["routes"]["readiness"]["outcomes"]["2xx"] - before["routes"]["readiness"]["outcomes"]["2xx"] == 1
        assert after["routes"]["readiness"]["outcomes"]["503"] - before["routes"]["readiness"]["outcomes"]["503"] == 1
        assert after["capacity"]["admitted"] == after["capacity"]["completed"] == 3
        assert after["capacity"]["failed"] == 2
        assert SECRET not in json.dumps(after) and URL not in json.dumps(after)
        assert SECRET not in caplog.text
    finally:
        pool.close()


def test_fixed_histogram_concurrent_updates_and_snapshot_copies(monkeypatch):
    from app.services import operational_metrics as module
    metrics = module.OperationalMetrics()
    limit_ms = module.LATENCY_UPPER_BOUNDS_MS
    assert limit_ms == (1, 5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000)

    def report(_):
        metrics.observe("analyze", "2xx", 1_000_000)
        metrics.observe("analyze", "cancelled", 5_000_000_001)

    with ThreadPoolExecutor(max_workers=4) as executor:
        list(executor.map(report, range(100)))
    snap = metrics.snapshot()["analyze"]
    assert snap["observations"] == 200
    assert snap["outcomes"]["2xx"] == snap["outcomes"]["cancelled"] == 100
    assert snap["latency_buckets"][0] == snap["latency_buckets"][-1] == 100
    assert len(snap["latency_buckets"]) == len(limit_ms) + 1
    assert sum(snap["latency_buckets"]) == 200
    snap["outcomes"]["2xx"] = 0
    snap["latency_buckets"][0] = 0
    assert metrics.snapshot()["analyze"]["outcomes"]["2xx"] == 100
    assert metrics.snapshot()["analyze"]["latency_buckets"][0] == 100

    # A test-local small cap exercises the same saturation logic as 63-bit production.
    monkeypatch.setattr(module, "MAX_COUNTER", 3)
    bounded = module.OperationalMetrics()
    for _ in range(10):
        bounded.observe("health", "2xx", 2)
    health = bounded.snapshot()["health"]
    assert health["observations"] == health["outcomes"]["2xx"] == health["latency_ns_total"] == 3
    assert health["latency_buckets"][0] == 3


def test_unanswered_disconnect_and_cancelled_asgi_are_not_successes():
    from app.services.operational_metrics import OperationalMetrics, OperationalMetricsMiddleware
    metrics = OperationalMetrics()

    async def sink(message):
        return None

    async def disconnect():
        return {"type": "http.disconnect"}

    async def request():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def abandoned(scope, receive, send):
        assert (await receive())["type"] == "http.disconnect"

    async def cancel_after_start(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        raise asyncio.CancelledError()

    async def incomplete(scope, receive, send):
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"x", "more_body": True})

    async def crash(scope, receive, send):
        raise RuntimeError(SECRET)

    scope = {"type": "http", "method": "POST", "root_path": "/mounted",
             "path": "/mounted/api/v1/analyze", "query_string": SECRET.encode()}

    async def run():
        await OperationalMetricsMiddleware(abandoned, metrics)(scope, disconnect, sink)
        with pytest.raises(asyncio.CancelledError):
            await OperationalMetricsMiddleware(cancel_after_start, metrics)(scope, request, sink)
        await OperationalMetricsMiddleware(incomplete, metrics)(scope, request, sink)
        with pytest.raises(RuntimeError, match=SECRET):
            await OperationalMetricsMiddleware(crash, metrics)(scope, request, sink)

    asyncio.run(run())
    snap = metrics.snapshot()["analyze"]
    assert snap["observations"] == 4
    for outcome in ("disconnected", "cancelled", "incomplete", "exception"):
        assert snap["outcomes"][outcome] == 1
    assert snap["outcomes"]["2xx"] == 0
    assert sum(snap["latency_buckets"]) == 4
    assert SECRET not in json.dumps(metrics.snapshot())


def test_opt_in_operator_logging_and_no_new_endpoint(monkeypatch, caplog):
    monkeypatch.setattr(service, "preflight_model", lambda: None)
    monkeypatch.delenv("PHISHGUARD_LOG_METRICS", raising=False)
    caplog.set_level(logging.INFO, logger="uvicorn.error")
    with TestClient(main.app) as client:
        assert client.get("/api/v1/health").status_code == 200
    assert not any(record.message.startswith("PhishGuard metrics: ") for record in caplog.records)

    monkeypatch.setenv("PHISHGUARD_LOG_METRICS", "1")
    with TestClient(main.app) as client:
        assert client.get("/api/v1/health").status_code == 200
        assert client.get("/metrics").status_code == 404
    records = [record.message for record in caplog.records if record.message.startswith("PhishGuard metrics: ")]
    assert len(records) == 1
    payload = json.loads(records[0].removeprefix("PhishGuard metrics: "))
    assert payload["scope"] == "process_local"
    assert payload["routes"]["health"]["outcomes"]["2xx"] >= 2
    assert SECRET not in records[0]


def test_cancelled_waiter_and_saturation_counted_separately(monkeypatch):
    from threading import Event
    pool = AnalysisCapacity(limit=1)
    monkeypatch.setattr(route, "capacity", pool)
    entered, release = Event(), Event()

    def block(url):
        entered.set()
        assert release.wait(5)
        return result(url)

    monkeypatch.setattr(route, "analyze_url", block)
    before = main.operational_snapshot()["routes"]["analyze"]

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app, raise_app_exceptions=False),
                                     base_url="http://offline.invalid") as client:
            first = asyncio.create_task(client.post(ANALYZE, json={"url": URL}))
            try:
                assert await asyncio.to_thread(entered.wait, 2)
                first.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await first
                assert (await client.post(ANALYZE, json={"url": URL})).status_code == 503
                assert pool.snapshot()["active"] == 1
            finally:
                release.set()
                await asyncio.gather(first, return_exceptions=True)

    try:
        asyncio.run(run())
    finally:
        release.set()
        pool.close()
    after = main.operational_snapshot()
    outcomes = after["routes"]["analyze"]["outcomes"]
    assert outcomes["cancelled"] - before["outcomes"]["cancelled"] == 1
    assert outcomes["503"] - before["outcomes"]["503"] == 1
    assert outcomes["2xx"] == before["outcomes"]["2xx"]
    assert after["capacity"]["saturated"] == 1
    assert after["capacity"]["admitted"] == after["capacity"]["completed"] == 1
    assert after["capacity"]["active"] == 0
def test_disconnect_before_final_send_is_not_a_completed_response():
    from app.services.operational_metrics import OperationalMetrics, OperationalMetricsMiddleware
    metrics = OperationalMetrics()

    async def request():
        return {"type": "http.disconnect"}

    async def accepted_but_not_delivered(message):
        return None

    async def app_after_disconnect(scope, receive, send):
        assert (await receive())["type"] == "http.disconnect"
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b""})

    asyncio.run(OperationalMetricsMiddleware(app_after_disconnect, metrics)(
        {"type": "http", "method": "POST", "path": ANALYZE},
        request, accepted_but_not_delivered,
    ))
    outcomes = metrics.snapshot()["analyze"]["outcomes"]
    assert outcomes["disconnected"] == 1
    assert outcomes["2xx"] == 0


def test_periodic_operator_report_stops_without_a_network_endpoint(monkeypatch, caplog):
    # Exercise a real event + timer with a short test-only interval.
    monkeypatch.setattr(main, "METRICS_LOG_INTERVAL_SECONDS", 0.01)
    caplog.set_level(logging.INFO, logger="uvicorn.error")

    async def run():
        stop, emitted = asyncio.Event(), asyncio.Event()

        class Observer(logging.Handler):
            def emit(self, record):
                if record.getMessage().startswith("PhishGuard metrics: "):
                    emitted.set()

        observer = Observer()
        main.metrics_logger.addHandler(observer)
        reporter = asyncio.create_task(main._report_metrics(stop))
        try:
            await asyncio.wait_for(emitted.wait(), 1)
        finally:
            stop.set()
            await asyncio.wait_for(reporter, 1)
            main.metrics_logger.removeHandler(observer)

    asyncio.run(run())
    records = [r for r in caplog.records if r.message.startswith("PhishGuard metrics: ")]
    assert len(records) >= 2  # at least one periodic and one shutdown snapshot


def test_unknown_labels_cannot_expand_metrics_storage():
    from app.services.operational_metrics import OperationalMetrics
    metrics = OperationalMetrics()
    before = metrics.snapshot()
    with pytest.raises(ValueError):
        metrics.observe(SECRET, "2xx", 1)
    with pytest.raises(ValueError):
        metrics.observe("health", SECRET, 1)
    with pytest.raises(ValueError):
        metrics.observe("health", "2xx", -1)
    assert metrics.snapshot() == before
