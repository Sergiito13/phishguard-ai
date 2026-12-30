"""V29 synthetic in-process requests: no actual model, disk scan or URL visit."""

import asyncio
from concurrent.futures import Future
from importlib import import_module
from threading import Condition, Event, Thread

import httpx
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import model_service as service
from app.services.model_integrity import ModelUnavailableError

route = import_module("app.api.routes.analyze")
ENDPOINT = "/api/v1/analyze"
READINESS = "/api/v1/readiness"
URL = "https://capacity.invalid/fixture"
SECRET = "SYNTHETIC_PRIVATE_ERROR"


def result(url):
    return dict(url=url, prediction="not_flagged", phishing_score=0.1, threshold=0.5,
                calibrated=False, model_version="synthetic", features_analyzed=20)


@pytest.fixture(autouse=True)
def reset_state():
    service.get_model.cache_clear()
    yield
    service.get_model.cache_clear()


def test_readiness_without_lifespan_is_unknown_and_liveness_unchanged(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("readiness must never perform preflight, load or inference")
    monkeypatch.setattr(service, "preflight_model", forbidden)
    monkeypatch.setattr(service, "load_model", forbidden)
    monkeypatch.setattr(service, "predict_url", forbidden)
    client = TestClient(app)
    response = client.get(READINESS)
    assert response.status_code == 503
    assert response.json() == {"status": "not_ready", "model": "unknown"}
    assert client.get("/api/v1/health").status_code == 200


def test_preflight_cached_readiness_and_recovery(monkeypatch):
    calls = []
    def preflight():
        calls.append("preflight")
    monkeypatch.setattr(service, "_integrity_preflight", preflight)
    monkeypatch.setattr(service, "load_model", lambda: calls.append("load") or {})
    monkeypatch.setattr(service, "predict_url", lambda url, package: result(url))
    with TestClient(app) as client:
        for _ in range(5):
            response = client.get(READINESS)
            assert response.status_code == 200
            assert response.json() == {"status": "ready", "model": "preflight_verified"}
        assert calls == ["preflight"]
        def unavailable():
            raise ModelUnavailableError(SECRET)
        monkeypatch.setattr(service, "load_model", unavailable)
        assert client.post(ENDPOINT, json={"url": URL}).status_code == 503
        response = client.get(READINESS)
        assert response.status_code == 503
        assert response.json() == {"status": "not_ready", "model": "unavailable"}
        monkeypatch.setattr(service, "load_model", lambda: calls.append("load") or {})
        assert client.post(ENDPOINT, json={"url": URL}).status_code == 200
        response = client.get(READINESS)
        assert response.status_code == 200
        assert response.json() == {"status": "ready", "model": "loaded_verified"}
        assert calls == ["preflight", "load"]


def test_failed_startup_preflight_no_load_and_generic_readiness(monkeypatch, caplog):
    def unavailable():
        raise ModelUnavailableError(SECRET)
    monkeypatch.setattr(service, "_integrity_preflight", unavailable)
    monkeypatch.setattr(service, "load_model", lambda: pytest.fail("unexpected load"))
    with TestClient(app) as client:
        assert client.get("/api/v1/health").status_code == 200
        response = client.get(READINESS)
        assert response.status_code == 503
        assert response.json() == {"status": "not_ready", "model": "unavailable"}
        assert SECRET not in response.text and SECRET not in caplog.text


def test_saturation_bounded_without_queue_and_cancelled_worker_holds_slot(monkeypatch):
    from app.services.analysis_capacity import AnalysisCapacity
    capacity = AnalysisCapacity(limit=2)
    monkeypatch.setattr(route, "capacity", capacity)
    entered = Condition()
    release = Event()
    count = 0
    def block(url):
        nonlocal count
        with entered:
            count += 1
            entered.notify_all()
        assert release.wait(5)
        return result(url)
    monkeypatch.setattr(route, "analyze_url", block)

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                                     base_url="http://offline.invalid") as client:
            async def post():
                return await client.post(ENDPOINT, json={"url": URL})
            first = asyncio.create_task(post())
            second = asyncio.create_task(post())
            def wait_for_workers():
                with entered:
                    return entered.wait_for(lambda: count == 2, timeout=3)
            try:
                assert await asyncio.to_thread(wait_for_workers)
                first.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await first
                for _ in range(4):
                    response = await asyncio.wait_for(post(), timeout=1)
                    assert response.status_code == 503
                    assert response.json() == {"detail": "Analysis capacity temporarily unavailable."}
                    assert response.headers["Retry-After"] == "1"
                    assert "prediction" not in response.json()
                invalid = await client.post(ENDPOINT, json={"url": "ftp://capacity.invalid"})
                assert invalid.status_code == 422
                assert (await asyncio.wait_for(client.get("/api/v1/health"), 1)).status_code == 200
                assert (await asyncio.wait_for(client.get(READINESS), 1)).status_code == 503
                assert capacity.snapshot()["active"] == 2
                assert count == 2
            finally:
                release.set()
                await asyncio.gather(first, second, return_exceptions=True)
            assert second.result().status_code == 200
            for _ in range(100):
                if capacity.snapshot()["active"] == 0:
                    break
                await asyncio.sleep(.01)
            assert capacity.snapshot()["active"] == 0
            assert (await post()).status_code == 200
            stats = capacity.snapshot()
            assert stats["peak_active"] == 2 and stats["saturated"] == 4
            assert stats["admitted"] == 3 and stats["completed"] == 3
            assert all(isinstance(value, int) for value in stats.values())
    try:
        asyncio.run(run())
    finally:
        release.set()
        capacity.close()


def test_worker_error_releases_capacity_and_cors_exposes_retry_after(monkeypatch):
    from app.services.analysis_capacity import AnalysisCapacity
    capacity = AnalysisCapacity(limit=1)
    monkeypatch.setattr(route, "capacity", capacity)
    def fail(url):
        raise RuntimeError(SECRET)
    monkeypatch.setattr(route, "analyze_url", fail)
    try:
        client = TestClient(app, raise_server_exceptions=False)
        response = client.post(ENDPOINT, json={"url": URL})
        assert response.status_code == 500 and SECRET not in response.text
        assert capacity.snapshot()["active"] == 0
        assert capacity.snapshot()["failed"] == 1
        monkeypatch.setattr(route, "analyze_url", result)
        response = client.post(ENDPOINT, json={"url": URL}, headers={"Origin": "http://localhost:5173"})
        assert response.status_code == 200
        assert "retry-after" in response.headers["Access-Control-Expose-Headers"].lower()
        assert capacity.snapshot()["completed"] == 2
    finally:
        capacity.close()


def test_close_waits_for_running_job_and_rejects_admission():
    from app.services.analysis_capacity import AnalysisCapacity, CapacityUnavailable
    capacity = AnalysisCapacity(limit=1)
    started, release, closing, closed = Event(), Event(), Event(), Event()
    def block():
        started.set()
        assert release.wait(5)
        return "done"
    def close():
        closing.set()
        capacity.close()
        closed.set()
    future = capacity.submit(block)
    thread = Thread(target=close)
    try:
        assert started.wait(2)
        thread.start()
        assert closing.wait(2)
        assert not closed.wait(.05)
        assert capacity.snapshot()["active"] == 1
    finally:
        release.set()
        thread.join(timeout=3)
    assert closed.is_set() and future.result() == "done"
    assert capacity.snapshot()["active"] == 0
    with pytest.raises(CapacityUnavailable):
        capacity.submit(lambda: None)


def test_cancelled_unscheduled_future_releases_once(monkeypatch):
    from app.services.analysis_capacity import AnalysisCapacity
    capacity = AnalysisCapacity(limit=1)
    scheduled = Future()
    monkeypatch.setattr(capacity._executor, "submit", lambda work: scheduled)
    try:
        future = capacity.submit(lambda: None)
        assert capacity.snapshot()["active"] == 1
        assert future.cancel()
        stats = capacity.snapshot()
        assert stats["active"] == 0 and stats["completed"] == 1
        assert stats["cancelled_before_start"] == 1
    finally:
        capacity.close()


def test_loaded_verified_survives_later_preflight_failure_and_cache_clear(monkeypatch):
    def unavailable():
        raise ModelUnavailableError(SECRET)
    monkeypatch.setattr(service, "_integrity_preflight", unavailable)
    monkeypatch.setattr(service, "load_model", lambda: {})
    service.get_model()
    with TestClient(app) as client:
        response = client.get(READINESS)
        assert response.status_code == 200
        assert response.json()["model"] == "loaded_verified"
        assert response.headers["Cache-Control"] == "no-store"
        service.get_model.cache_clear()
        assert client.get(READINESS).json() == {"status": "not_ready", "model": "unknown"}
