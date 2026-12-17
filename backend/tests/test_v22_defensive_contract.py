"""Offline regression at ASGI boundary using inert URLs and a synthetic model."""
from importlib import import_module

import pytest
from fastapi.testclient import TestClient

from app.main import app

service = import_module("app.services.model_service")
URL = "https://service.invalid/fixture"
ANALYZE = "/api/v1/analyze"


@pytest.fixture
def client():
    service.get_model.cache_clear()
    with TestClient(app, raise_server_exceptions=False) as instance:
        yield instance
    service.get_model.cache_clear()


def assert_failure(response, status, message):
    assert response.status_code == status
    assert response.json() == {"detail": message}


def test_liveness_is_not_model_readiness_and_analysis_recovers(client, monkeypatch):
    package = {}
    calls = []

    def loader():
        calls.append("load")
        if len(calls) == 1:
            raise FileNotFoundError("SYNTHETIC_INTERNAL_LOCATION")
        return package

    def predictor(*, url, package):
        assert package is expected
        assert url == URL
        return _result(url, 0.1, "not_flagged")

    expected = package
    monkeypatch.setattr(service, "load_model", loader)
    monkeypatch.setattr(service, "predict_url", predictor)
    assert client.get("/api/v1/health").status_code == 200
    assert calls == []
    assert_failure(client.post(ANALYZE, json={"url": URL}), 503,
                   "Machine Learning model is unavailable.")
    assert client.get("/api/v1/health").status_code == 200
    for _ in range(2):
        response = client.post(ANALYZE, json={"url": URL})
        assert response.status_code == 200
        assert response.json()["prediction"] == "not_flagged"
    assert calls == ["load", "load"]


def _result(url, score, label):
    return dict(url=url, prediction=label, phishing_score=score,
                threshold=0.5, calibrated=False, features_analyzed=20,
                model_version="synthetic-test-only")


@pytest.mark.parametrize(("score", "label"), [
    (0.1, "not_flagged"), (0.9, "potential_phishing"),
])
def test_success_does_not_change_returned_alert(client, monkeypatch, score, label):
    monkeypatch.setattr(service, "load_model", dict)
    monkeypatch.setattr(service, "predict_url",
                        lambda **kwargs: _result(kwargs["url"], score, label))
    response = client.post(ANALYZE, json={"url": URL})
    assert response.status_code == 200
    payload = response.json()
    assert (payload["prediction"], payload["phishing_score"]) == (label, score)
    assert payload["model_version"] == "synthetic-test-only"


@pytest.mark.parametrize(("exception", "status", "message"), [
    (ValueError, 422, "Invalid URL or incompatible model configuration."),
    (RuntimeError, 500, "An unexpected analysis error occurred."),
])
def test_analysis_failure_is_not_a_verdict(client, monkeypatch, exception, status, message):
    def failed_prediction(**kwargs):
        raise exception("SYNTHETIC_INTERNAL_DETAIL")

    monkeypatch.setattr(service, "load_model", dict)
    monkeypatch.setattr(service, "predict_url", failed_prediction)
    assert_failure(client.post(ANALYZE, json={"url": URL}), status, message)
