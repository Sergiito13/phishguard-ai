"""Synthetic serialization checks for the ordinary FastAPI loader.

These fixtures do not train a model or use a private artifact.
"""

import joblib
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.model_service import get_model
import predict_url as predictor


URL = "https://service.invalid/rc-loader"
ENDPOINT = "/api/v1/analyze"


class FixedProbability:
    def __init__(self, value):
        self.value = value

    def predict_proba(self, values):
        assert values.shape == (1, len(predictor.FEATURE_COLUMNS))
        return np.array([[1 - self.value, self.value]], dtype=np.float64)


@pytest.fixture
def model_slot(monkeypatch, tmp_path):
    path = tmp_path / "synthetic.joblib"
    monkeypatch.setattr(predictor, "MODEL_FILE", path)
    get_model.cache_clear()
    yield path
    get_model.cache_clear()


def test_bare_estimator_is_not_a_serving_package(model_slot):
    joblib.dump(FixedProbability(0.25), model_slot)
    with pytest.raises(ValueError, match=r"^Invalid model package$"):
        predictor.load_model()

    with TestClient(app) as client:
        response = client.post(ENDPOINT, json={"url": URL})
    assert response.status_code == 422
    assert set(response.json()) == {"detail"}


@pytest.mark.parametrize(
    ("score", "expected"), [(0.25, "not_flagged"), (0.75, "potential_phishing")]
)
def test_serving_package_preserves_verdict_after_reloading(model_slot, score, expected):
    package = {
        "model": FixedProbability(score),
        "feature_columns": list(predictor.FEATURE_COLUMNS),
        "threshold": 0.5,
        "calibrated": False,
        "model_version": "synthetic",
    }
    wanted = predictor.predict_url(URL, package)

    with TestClient(app) as client:
        for _ in range(2):
            joblib.dump(package, model_slot)
            get_model.cache_clear()
            response = client.post(ENDPOINT, json={"url": URL})
            assert response.status_code == 200
            assert response.json() == wanted
            assert response.json()["prediction"] == expected


def test_loader_does_not_accept_reordered_metadata(model_slot):
    package = {
        "model": FixedProbability(0.25),
        "feature_columns": list(reversed(predictor.FEATURE_COLUMNS)),
        "threshold": 0.5,
        "calibrated": False,
    }
    joblib.dump(package, model_slot)
    with pytest.raises(ValueError, match=r"^Feature mismatch between model and extractor$"):
        predictor.load_model()
