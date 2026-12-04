"""Regression tests for the read-only, aggregated PhreshPhish V4 evidence audit."""
import csv
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audit_phreshphish_train001_evidence_v4 import _read_metrics, _read_manifest, summarize, run


def _rows():
    rows = []
    for variant in ("v2_27", "v2_31"):
        for source in ("legitphish", "phiusiil", "phishbd", "url_phish"):
            bp = {"legitphish": 100, "phiusiil": 0, "phishbd": 5, "url_phish": 80}[source]
            for arm, tp, fp, fbp in (("A_original", 60, 20, min(bp, 15)),
                                     ("B_enriched", 65, 15, min(bp, 10))):
                precision = tp / (tp + fp)
                recall = tp / 100
                rows.append({
                    "variant": variant, "source": source, "arm": arm,
                    "n": 200, "benign": 100, "phish": 100,
                    "tp": tp, "tn": 100 - fp, "fp": fp, "fn": 100 - tp,
                    "benign_with_path": bp, "false_positives_benign_with_path": fbp,
                    "precision": precision, "recall": recall, "fpr": fp / 100,
                    "f1": 2 * precision * recall / (precision + recall),
                    "fpr_benign_with_path": fbp / bp if bp else "",
                })
    return rows


def _write(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        w = csv.DictWriter(handle, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _manifest(path):
    path.write_text(json.dumps({
        "kind": "exploratory_original_train_leave_one_source_out_with_train001",
        "source_folds": ["legitphish", "phiusiil", "phishbd", "url_phish"],
        "reads_official_validation_test": False,
        "reads_pilot_holdout_labels": False,
        "models_persisted": False,
        "network_requests": False,
    }), encoding="utf-8")


def test_read_valid_and_count_class_path_strata(tmp_path):
    path = tmp_path / "metrics.csv"
    _write(path, _rows())
    detail, summary = summarize(_read_metrics(path))
    assert len(detail) == 8 and len(summary) == 2
    assert {row["path_evidence"] for row in detail} == {"absent", "sparse", "observed"}
    row = next(r for r in detail if r["source"] == "url_phish" and r["variant"] == "v2_27")
    assert row["delta_false_positives"] == -5
    assert row["delta_true_positives"] == 5
    assert row["delta_fpr_pp"] == pytest.approx(-5)


def test_reject_inconsistent_confusion_matrix(tmp_path):
    path = tmp_path / "metrics.csv"
    rows = _rows()
    rows[0]["fp"] = 21
    _write(path, rows)
    with pytest.raises(ValueError, match="confusion matrix"):
        _read_metrics(path)


def test_reject_inconsistent_reported_fpr(tmp_path):
    path = tmp_path / "metrics.csv"
    rows = _rows()
    rows[0]["fpr"] = "0.99"
    _write(path, rows)
    with pytest.raises(ValueError, match="Mismatch"):
        _read_metrics(path)


def test_reject_pair_denominator_shift(tmp_path):
    path = tmp_path / "metrics.csv"
    rows = _rows()
    rows[1]["benign_with_path"] = 9
    rows[1]["false_positives_benign_with_path"] = 9
    rows[1]["fpr_benign_with_path"] = "1"
    _write(path, rows)
    with pytest.raises(ValueError, match="denominators changed"):
        _read_metrics(path)


def test_reject_missing_arm(tmp_path):
    path = tmp_path / "metrics.csv"
    _write(path, _rows()[:-1])
    with pytest.raises(ValueError, match="Missing variant"):
        _read_metrics(path)


def test_reject_duplicate_arm(tmp_path):
    path = tmp_path / "metrics.csv"
    rows = _rows()
    _write(path, rows + rows[:1])
    with pytest.raises(ValueError, match="Duplicate"):
        _read_metrics(path)


def test_manifest_must_certify_no_production_side_effects(tmp_path):
    path = tmp_path / "manifest.json"
    _manifest(path)
    _read_manifest(path)
    doc = json.loads(path.read_text())
    doc["models_persisted"] = True
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="models_persisted"):
        _read_manifest(path)


def test_read_only_audit_emits_aggregate_only(tmp_path):
    metrics, manifest = tmp_path / "metrics.csv", tmp_path / "manifest.json"
    csv_out, json_out = tmp_path / "detail.csv", tmp_path / "detail.json"
    _write(metrics, _rows())
    _manifest(manifest)
    before = metrics.read_bytes()
    result = run(metrics, manifest, csv_out, json_out)
    assert metrics.read_bytes() == before
    assert csv_out.exists() and json_out.exists()
    assert "http://" not in csv_out.read_text().lower() and "https://" not in csv_out.read_text().lower()
    assert result["network_requests"] is False
    assert result["production_modified"] is False


def test_refuses_to_overwrite_source(tmp_path):
    metrics, manifest = tmp_path / "metrics.csv", tmp_path / "manifest.json"
    _write(metrics, _rows())
    _manifest(manifest)
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        run(metrics, manifest, metrics, tmp_path / "output.json")
