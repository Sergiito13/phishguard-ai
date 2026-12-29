"""V27 regressions at in-process ASGI boundary: inert URLs and synthetic model only."""

import asyncio
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from threading import Lock
from time import sleep
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services import model_service as service
import predict_url as predictor

ENDPOINT = "/api/v1/analyze"
URL = "https://service.invalid/fixture"
SECRET = "SYNTHETIC_PRIVATE_INPUT_MUST_NOT_BE_ECHOED"
BODY_LIMIT = 32 * 1024


class FixedProbability:
    def predict_proba(self, values):
        assert values.shape == (1, len(predictor.FEATURE_COLUMNS))
        assert np.isfinite(values).all()
        return np.array([[0.75, 0.25]], dtype=np.float64)


@pytest.fixture
def model(monkeypatch):
    counter = SimpleNamespace(loads=0)
    lock = Lock()
    package = {"model": FixedProbability(), "feature_columns": list(predictor.FEATURE_COLUMNS),
               "threshold": 0.5, "calibrated": False, "model_version": "synthetic-v27"}

    def load():
        with lock:
            counter.loads += 1
        return package

    service.get_model.cache_clear()
    monkeypatch.setattr(service, "load_model", load)
    try:
        yield counter
    finally:
        service.get_model.cache_clear()


@pytest.mark.parametrize("body", [
    {}, {"url": None}, {"url": 42}, {"url": True}, {"url": []},
    {"url": {"private": SECRET}}, {"url": ""},
    {"url": "https://service.invalid/" + SECRET + "x" * 2048},
])
def test_invalid_schema_never_echoes_request_or_calls_model(model, body, caplog):
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(ENDPOINT, json=body)
    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid URL or incompatible model configuration."}
    assert SECRET not in response.text and SECRET not in caplog.text
    assert model.loads == 0


@pytest.mark.parametrize("body", [b'{"url":', b'{"url":"\\ud800"}', b'[]', b'null'])
def test_malformed_json_or_unicode_is_controlled(model, body):
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(ENDPOINT, content=body, headers={"Content-Type": "application/json"})
    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid URL or incompatible model configuration."}
    assert model.loads == 0


@pytest.mark.parametrize("url", [" ", "javascript:alert(0)", "ftp://service.invalid/",
                               "https:///path", "https://singlelabel/", "https://bad..invalid/",
                               "https://service.invalid:99999/", "https://[::1/path"])
def test_structurally_invalid_urls_no_verdict(model, url):
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(ENDPOINT, json={"url": url})
    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid URL or incompatible model configuration."}
    assert model.loads == 0


def test_invalid_structure_remains_422_when_model_unavailable(model, monkeypatch):
    def absent():
        raise FileNotFoundError(SECRET)

    monkeypatch.setattr(service, "load_model", absent)
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(ENDPOINT, json={"url": "ftp://service.invalid/"})
    assert response.status_code == 422
    assert response.json() == {"detail": "Invalid URL or incompatible model configuration."}


@pytest.mark.parametrize("suffix", ["x", "😀"])
def test_2048_character_boundary(model, suffix):
    prefix = "https://service.invalid/"
    url = prefix + suffix * (2048 - len(prefix))
    # Worst-case JSON Unicode escaping still fits a 32KiB transport budget.
    raw = json.dumps({"url": url}, ensure_ascii=True).encode("ascii")
    assert len(raw) < BODY_LIMIT
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(ENDPOINT, content=raw, headers={"Content-Type": "application/json"})
        assert response.status_code == 200
        assert response.json()["url"] == url
        too_long = client.post(ENDPOINT, json={"url": url + suffix})
        assert too_long.status_code == 422
    assert model.loads == 1


def test_whitespace_trim_and_legitimate_unicode_path(model):
    url = "https://service.invalid/guía?example=1"
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(ENDPOINT, json={"url": f" {url} "})
    assert response.status_code == 200
    assert response.json()["url"] == url
    assert response.json()["prediction"] == "not_flagged"


def test_oversized_envelope_rejected_before_prediction(model):
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(ENDPOINT, json={"url": URL, "extra": SECRET + "x" * BODY_LIMIT})
        assert response.status_code == 413
        assert response.json() == {"detail": "Request body too large."}
        assert model.loads == 0
        assert client.get("/api/v1/health").status_code == 200
        assert client.post(ENDPOINT, json={"url": URL}).status_code == 200


def test_streamed_body_limit_without_content_length(model):
    async def content():
        yield b'{"url":"https://service.invalid/","extra":"'
        for _ in range(9):
            yield b'x' * 4096
        yield b'"}'

    async def request():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                                     base_url="http://offline.invalid") as client:
            response = await client.post(ENDPOINT, content=content(), headers={"Content-Type": "application/json"})
        assert response.status_code == 413
        assert response.json() == {"detail": "Request body too large."}
    asyncio.run(request())
    assert model.loads == 0


def test_exact_transport_boundary_accepts_valid_url(model):
    raw = json.dumps({"url": URL}).encode("ascii")
    body = raw + b' ' * (BODY_LIMIT - len(raw))
    with TestClient(app, raise_server_exceptions=False) as client:
        assert client.post(ENDPOINT, content=body, headers={"Content-Type": "application/json"}).status_code == 200
        assert client.post(ENDPOINT, content=body + b' ', headers={"Content-Type": "application/json"}).status_code == 413


def test_simultaneous_cold_start_loads_only_once(model, monkeypatch):
    underlying = service.load_model

    def slow_load():
        # Release the GIL to reproduce concurrent misses of lru_cache; no real artifact.
        sleep(0.10)
        return underlying()

    monkeypatch.setattr(service, "load_model", slow_load)

    async def requests():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                                     base_url="http://offline.invalid") as client:
            responses = await asyncio.wait_for(asyncio.gather(*(
                client.post(ENDPOINT, json={"url": f"{URL}/{i}"}) for i in range(8)
            )), timeout=10)
        for i, response in enumerate(responses):
            assert response.status_code == 200
            assert response.json()["url"] == f"{URL}/{i}"
            assert response.json()["phishing_score"] == 0.25
    asyncio.run(requests())
    assert model.loads == 1


def test_concurrent_model_unavailable_and_recovery(model, monkeypatch):
    underlying = service.load_model

    def unavailable():
        raise FileNotFoundError(SECRET)

    monkeypatch.setattr(service, "load_model", unavailable)
    with TestClient(app, raise_server_exceptions=False) as client:
        with ThreadPoolExecutor(max_workers=4) as executor:
            responses = list(executor.map(lambda _: client.post(ENDPOINT, json={"url": URL}), range(4)))
        for response in responses:
            assert response.status_code == 503
            assert response.json() == {"detail": "Machine Learning model is unavailable."}
        monkeypatch.setattr(service, "load_model", underlying)
        response = client.post(ENDPOINT, json={"url": URL})
        assert response.status_code == 200
        assert model.loads == 1


def test_predictor_error_is_private_and_next_request_recovers(model, monkeypatch, caplog):
    underlying = service.predict_url

    def bad(**kwargs):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(service, "predict_url", bad)
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(ENDPOINT, json={"url": URL})
        assert response.status_code == 500
        assert response.json() == {"detail": "An unexpected analysis error occurred."}
        assert SECRET not in response.text and SECRET not in caplog.text
        monkeypatch.setattr(service, "predict_url", underlying)
        assert client.post(ENDPOINT, json={"url": URL}).status_code == 200
        assert model.loads == 1


def test_guard_preserves_cors_headers_on_rejection(model):
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(ENDPOINT, json={"url": URL, "extra": "x" * BODY_LIMIT},
                               headers={"Origin": "http://localhost:5173"})
    assert response.status_code == 413
    assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert model.loads == 0


def test_guard_applies_with_proxy_root_path(model):
    with TestClient(app, raise_server_exceptions=False, root_path="/proxy") as client:
        response = client.post("/proxy" + ENDPOINT, json={"url": URL, "extra": "x" * BODY_LIMIT})
    assert response.status_code == 413
    assert model.loads == 0


def test_unsupported_gzip_is_not_decompressed_or_predicted(model):
    body = gzip.compress(json.dumps({"url": URL, "extra": SECRET + "x" * (BODY_LIMIT * 3)}).encode("utf-8"))
    assert len(body) < BODY_LIMIT
    with TestClient(app, raise_server_exceptions=False) as client:
        response = client.post(ENDPOINT, content=body,
                               headers={"Content-Type": "application/json", "Content-Encoding": "gzip"})
    # The existing API does not handle gzip request content. Do not add a
    # decompressor or claim the encoded byte cap covers an upstream proxy.
    assert response.status_code == 400
    assert set(response.json()) == {"detail"}
    assert SECRET not in response.text
    assert model.loads == 0
