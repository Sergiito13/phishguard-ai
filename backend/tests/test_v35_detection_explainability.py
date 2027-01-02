"""V35 verification with invented vectors and reserved URL strings only."""
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import detection_explainability as v35
from app.services.model_integrity import TRUSTED_ARTIFACT


def test_groups_partition_pinned_features():
    names = [name for fields in v35.GROUPS.values() for name in fields]
    assert len(names) == len(set(names)) == len(TRUSTED_ARTIFACT.features)
    assert set(names) == set(TRUSTED_ARTIFACT.features)


@pytest.mark.parametrize("body", [
    b"", b"https://example.net/private\nhttps://example.org/other",
    b"http://localhost\n", b"https://example.net/hi\x00",
    b"https://example.net/space here", b"https://user:pass@example.net/",
    b"https://example.net/" + b"x"*2049, b"\xff", b" https://example.net/",
])
def test_one_url_only_bounded_and_validated(body):
    with pytest.raises(ValueError):
        v35.read_case(io.BytesIO(body))


def test_input_line_endings_and_budget():
    assert v35.read_case(io.BytesIO(b"https://example.net/\r\n")) == "https://example.net/"
    assert v35.read_case(io.BytesIO(b"https://example.net/")) == "https://example.net/"
    assert v35.read_case(io.BytesIO(b"https://example.net/\n")) == "https://example.net/"
    class TinyReader:
        def read(self, n):
            assert n == v35.MAX_INPUT_BYTES + 1
            return b"x" * n
    with pytest.raises(ValueError):
        v35.read_case(TinyReader())


def test_reference_sensitivity_is_grouped_without_raw_details():
    cols = TRUSTED_ARTIFACT.features
    source = np.zeros(len(cols))
    references = np.ones((3, len(cols)))
    index = cols.index("url_length")
    class Model:
        def predict_proba(self, rows):
            scores = .2 + .5 * rows[:, index]
            return np.column_stack((1-scores, scores))
    output = v35.summarize_sensitivity(Model(), source, references, cols)
    assert output == {"structure": "consistent_sensitivity", "composition": "limited",
                      "representation": "limited"}
    # Inputs are never changed; output carries only group names/fixed labels.
    assert not source.any()
    assert references.all()


def test_reference_dependence_reported_not_ranked():
    cols = TRUSTED_ARTIFACT.features
    references = np.zeros((3, len(cols)))
    references[0, cols.index("url_length")] = 1
    class Model:
        def predict_proba(self, rows):
            scores = .2 + rows[:, cols.index("url_length")] * .4
            return np.column_stack((1-scores, scores))
    result = v35.summarize_sensitivity(Model(), np.zeros(len(cols)), references, cols)
    assert result["structure"] == "reference_dependent"
    assert result["composition"] == result["representation"] == "limited"


@pytest.mark.parametrize("bad", [np.nan, np.inf, -1.0, 1.1])
def test_invalid_model_outputs_fail_closed(bad):
    class Model:
        def predict_proba(self, rows):
            return np.full((len(rows), 2), bad)
    with pytest.raises(ValueError):
        v35.summarize_sensitivity(Model(), np.zeros(20), np.ones((3,20)), TRUSTED_ARTIFACT.features)


def test_invalid_input_never_loads_model(monkeypatch, capsys):
    def forbidden():
        pytest.fail("invalid cases must not load a model")
    monkeypatch.setattr(v35, "_local_model", forbidden)
    assert v35.main(["inspect","--approved-case"], stdin=io.BytesIO(b"private-sentinel")) == 2
    assert v35.main(["inspect"], stdin=io.BytesIO(b"https://example.net/")) == 2
    message = capsys.readouterr()
    assert "private-sentinel" not in message.out + message.err
    assert "https://" not in message.out + message.err


def test_cli_unknown_arguments_never_echo_private_input():
    cli = Path(v35.__file__)
    p = subprocess.run([sys.executable, "-B", str(cli), "inspect", "private-argument"],
                       input=b"", capture_output=True, timeout=15)
    assert p.returncode == 2
    assert b"private-argument" not in p.stdout+p.stderr


def test_real_model_single_case_matches_serving_verdict_without_score():
    from predict_url import predict_url
    package = v35._local_model()
    url = "https://example.net/private-marker"
    report = v35.inspect_case(url, package)
    assert report["prediction"] == predict_url(url, package)["prediction"]
    assert report["calibrated"] is False
    assert report["model_sha256"] == TRUSTED_ARTIFACT.sha256
    assert set(report["groups"]) == set(v35.GROUPS)
    assert all(v in v35.BANDS for v in report["groups"].values())
    text = json.dumps(report)
    for forbidden in ("private-marker", "example.net", "https://", "phishing_score", "threshold", "url_length"):
        assert forbidden not in text
    assert set(report) == {"schema_version","protocol","model_sha256","calibrated",
                           "prediction","groups","interpretation"}

def test_features_extracted_once_per_vector(monkeypatch):
    from extract_features import FEATURE_COLUMNS
    import extract_features
    calls = []
    def extract(url):
        calls.append(url)
        return dict.fromkeys(FEATURE_COLUMNS, 1)
    monkeypatch.setattr(extract_features, "extract_url_features", extract)
    assert v35._feature_vector("https://example.net/", FEATURE_COLUMNS).tolist() == [1]*20
    assert len(calls) == 1


def test_private_library_error_is_not_emitted(monkeypatch, capsys):
    def fail(url, package):
        print(url)
        print(url, file=sys.stderr)
        raise ValueError(url)
    monkeypatch.setattr(v35, "_local_model", lambda: {})
    monkeypatch.setattr(v35, "inspect_case", fail)
    assert v35.main(["inspect","--approved-case"],
                    stdin=io.BytesIO(b"https://example.net/private-needle")) == 2
    captured = capsys.readouterr()
    assert "private-needle" not in captured.out + captured.err
    assert captured.out == ""


def test_synthetic_smoke_no_network_and_fixed_summary(monkeypatch, capsys):
    import socket
    def forbidden(*args, **kwargs):
        pytest.fail("No network calls allowed")
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    assert v35.main(["smoke"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data == {"scope": "unlabeled_contract_smoke", "protocol": v35.PROTOCOL,
                    "verified_model_sha256": TRUSTED_ARTIFACT.sha256, "completed": 3,
                    "accuracy_measured": False}
