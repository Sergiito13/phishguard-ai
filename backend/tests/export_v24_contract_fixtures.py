"""Emit synthetic ASGI response envelopes for cross-client tests (stdout only)."""

from importlib import import_module
import json
import logging
from unittest.mock import patch
from threading import Event

from fastapi.testclient import TestClient

from app.main import app
from app.services.model_integrity import ModelUnavailableError
from app.services.analysis_capacity import AnalysisCapacity
from app.services import model_service as service

ROUTE = import_module("app.api.routes.analyze")
ENDPOINT = "/api/v1/analyze"
FIXTURE_URL = "https://contract.invalid/"


def synthetic_result(*, url):
    return {
        "url": url,
        "prediction": "not_flagged",
        "phishing_score": 0.125,
        "threshold": 0.625,
        "calibrated": False,
        "model_version": "synthetic-cross-client-fixture",
        "features_analyzed": 20,
    }


def fixtures():
    positive = {
        **synthetic_result(url=FIXTURE_URL),
        "prediction": "potential_phishing",
        "phishing_score": 0.875,
    }
    scenarios = {
        "unflagged": {"side_effect": synthetic_result},
        "flagged": {"return_value": positive},
        "rejected": {"side_effect": ValueError("SYNTHETIC_DETAIL")},
        "internal": {"side_effect": RuntimeError("SYNTHETIC_DETAIL")},
        "unavailable": {"side_effect": FileNotFoundError("SYNTHETIC_DETAIL")},
        "artifact_unavailable": {"side_effect": ModelUnavailableError("SYNTHETIC_DETAIL")},
    }
    samples = {}
    with TestClient(app, raise_server_exceptions=False) as client:
        for name, effect in scenarios.items():
            with patch.object(ROUTE, "analyze_url", **effect) as analyzer:
                response = client.post(ENDPOINT, json={"url": FIXTURE_URL})
                analyzer.assert_called_once_with(url=FIXTURE_URL)
            samples[name] = {
                "status": response.status_code,
                "body": response.json(),
            }
        # V27: rejected envelopes never reach predictor and do not echo input.
        for name, body in {
            "schema_rejected": {"url": {"private": "SYNTHETIC_DETAIL"}},
            "body_too_large": {"url": FIXTURE_URL, "extra": "x" * (32 * 1024)},
        }.items():
            with patch.object(ROUTE, "analyze_url") as analyzer:
                response = client.post(ENDPOINT, json=body)
                analyzer.assert_not_called()
            samples[name] = {"status": response.status_code, "body": response.json()}
        # Real capacity admission rejects before calling the predictor; the
        # occupying work is synthetic and released before leaving the fixture.
        gate = AnalysisCapacity(limit=1)
        release = Event()
        try:
            gate.submit(lambda: release.wait(5))
            with patch.object(ROUTE, "capacity", gate), patch.object(ROUTE, "analyze_url") as analyzer:
                response = client.post(ENDPOINT, json={"url": FIXTURE_URL})
                analyzer.assert_not_called()
            samples["saturated"] = {"status": response.status_code, "body": response.json(),
                                    "retry_after": response.headers["Retry-After"]}
        finally:
            release.set()
            gate.close()
    service.get_model.cache_clear()
    def capture(name, response):
        samples[name] = {"status": response.status_code, "body": response.json()}
    try:
        capture("readiness_unknown", TestClient(app).get("/api/v1/readiness"))
        with patch.object(service, "_integrity_preflight", return_value=None):
            with TestClient(app) as client:
                capture("health", client.get("/api/v1/health"))
                capture("readiness_preflight", client.get("/api/v1/readiness"))
                with patch.object(service, "load_model", side_effect=ModelUnavailableError("SYNTHETIC_DETAIL")):
                    assert client.post(ENDPOINT, json={"url": FIXTURE_URL}).status_code == 503
                capture("readiness_unavailable", client.get("/api/v1/readiness"))
                with patch.object(service, "load_model", return_value={}), patch.object(service, "predict_url", side_effect=lambda url, package: synthetic_result(url=url)):
                    assert client.post(ENDPOINT, json={"url": FIXTURE_URL}).status_code == 200
                capture("readiness_loaded", client.get("/api/v1/readiness"))
    finally:
        service.get_model.cache_clear()
    return samples


if __name__ == "__main__":
    # Error scenarios intentionally produce backend logs; stdout is a fixture protocol.
    logging.disable(logging.CRITICAL)
    print(json.dumps(fixtures()))
