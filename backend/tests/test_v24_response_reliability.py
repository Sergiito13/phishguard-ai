"""Offline contract checks: a corrupt model response is never a verdict."""

from importlib import import_module

import pytest
from fastapi.testclient import TestClient

from app.main import app

route = import_module("app.api.routes.analyze")
CLIENT = TestClient(app, raise_server_exceptions=False)
URL = "https://service.invalid/fixture"
ENDPOINT = "/api/v1/analyze"
SECRET = "SYNTHETIC_DETAIL_NEVER_RETURNED"
OK = dict(url=URL, prediction="not_flagged", phishing_score=0.1, threshold=0.5,
          calibrated=False, model_version="synthetic", features_analyzed=20)


@pytest.mark.parametrize("changes", [
    {"phishing_score": float("nan")},
    {"phishing_score": float("inf")},
    {"phishing_score": -0.01},
    {"phishing_score": "0.1"},
    {"phishing_score": True},
    {"threshold": 1.01},
    {"prediction": SECRET},
    {"url": "https://other.invalid/source"},
    {"features_analyzed": 0},
    {"calibrated": "false"},
    {"model_version": "  "},
])
def test_bad_result_is_a_typed_error_without_a_verdict(monkeypatch, changes):
    monkeypatch.setattr(route, "analyze_url", lambda **_: OK | changes)
    response = CLIENT.post(ENDPOINT, json={"url": URL})
    assert response.status_code == 500
    assert response.json() == {"detail": "An unexpected analysis error occurred."}
    assert SECRET not in response.text


@pytest.mark.parametrize("result", [None, {}, ["unavailable"]])
def test_missing_result_is_not_success(monkeypatch, result):
    monkeypatch.setattr(route, "analyze_url", lambda **_: result)
    response = CLIENT.post(ENDPOINT, json={"url": URL})
    assert response.status_code == 500
    assert set(response.json()) == {"detail"}


def test_backend_error_does_not_log_private_detail(monkeypatch, caplog):
    def fail(**_):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(route, "analyze_url", fail)
    response = CLIENT.post(ENDPOINT, json={"url": URL})
    assert response.status_code == 500
    assert SECRET not in response.text
    assert SECRET not in caplog.text
    assert all(record.exc_info is None for record in caplog.records)


@pytest.mark.parametrize("prediction", ["not_flagged", "potential_phishing"])
def test_legacy_verdict_unchanged_at_rounded_threshold(monkeypatch, prediction):
    # The model decides before rounding; the API must not decide again.
    result = OK | {"prediction": prediction, "phishing_score": 0.5}
    monkeypatch.setattr(route, "analyze_url", lambda **_: result)
    response = CLIENT.post(ENDPOINT, json={"url": f" {URL} "})
    assert response.status_code == 200
    assert response.json() == result
