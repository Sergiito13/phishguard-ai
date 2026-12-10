"""Offline regression tests for PhishGuard V11E; never open project datasets."""
from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
import sys
sys.path.insert(0, str(SRC))
import audit_v11e_structural_alerts as v11e


class ToyModel:
    classes_ = np.array([0, 1])

    def predict_proba(self, X):
        p = np.clip(np.asarray(X)[:, 0], 0, 1)
        return np.column_stack([1 - p, p])


def features(length=80, path=40, depth=2, auth=0, entropy=4.0, score=.8):
    return {
        "v2_url_length": length, "v2_path_length": path,
        "v2_path_depth": depth, "v2_auth_token_count": auth,
        "v2_url_entropy": entropy, "score": score,
    }


def test_exact_length_bins():
    assert [v11e.assign_bucket("url_length", n) for n in (0, 60, 61, 120, 121)] == [
        "le_60", "le_60", "61_to_120", "61_to_120", "gt_120"]


def test_exact_path_depth_bins():
    assert [v11e.assign_bucket("path_depth", n) for n in (1, 2, 3, 10)] == [
        "depth_1", "depth_2", "depth_3_plus", "depth_3_plus"]


def test_auth_token_bins():
    assert [v11e.assign_bucket("auth_tokens", n) for n in (0, 1, 12)] == [
        "zero", "one_plus", "one_plus"]


def test_entropy_cutoff_half_open():
    assert [v11e.assign_bucket("url_entropy", n) for n in (3.49, 3.5, 4.49, 4.5)] == [
        "lt_3p5", "3p5_to_lt_4p5", "3p5_to_lt_4p5", "ge_4p5"]


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), "notnumeric"])
def test_invalid_feature_values_rejected(value):
    with pytest.raises(ValueError):
        v11e.assign_bucket("url_length", value)


def test_unknown_bin_rejected():
    with pytest.raises(ValueError):
        v11e.assign_bucket("query_length", 1)


def test_strata_sums_are_partitioned_and_paired():
    rows = [features(length=20 if i < 10 else 130, score=i / 100) for i in range(40)]
    score20 = np.array([.9 if i % 2 == 0 else .1 for i in range(40)])
    score27 = np.array([.9 if i % 3 == 0 else .1 for i in range(40)])
    cohort, strata = v11e.structural_diagnostics("angular", rows, score20, score27, min_cell=5)
    assert cohort["n"] == 40
    assert cohort["v1_20_alerts"] == 20
    assert cohort["v2_27_alerts"] == 14
    for dimension, (_, _, labels) in v11e.STRATA.items():
        selected = [s for s in strata if s["dimension"] == dimension]
        assert len(selected) == len(labels)
        assert sum(s["n"] for s in selected) == 40
    assert sum(s["v1_20_alerts"] for s in strata if s["dimension"] == "url_length" and not s["suppressed"]) == 20


def test_cell_suppression_prevents_small_bin_decisions():
    rows = [features(length=20) for _ in range(19)] + [features(length=100) for _ in range(21)]
    _, strata = v11e.structural_diagnostics("astro", rows, [0.9] * 40, [0.1] * 40)
    short = next(s for s in strata if s["dimension"] == "url_length" and s["bucket"] == "le_60")
    medium = next(s for s in strata if s["dimension"] == "url_length" and s["bucket"] == "61_to_120")
    assert short["n"] == 19 and short["suppressed"] is True
    assert all(short[col] == "" for col in v11e.STRATUM_COLUMNS[5:])
    assert medium["n"] == 21 and medium["suppressed"] is False
    assert medium["v1_20_alerts"] == 21 and medium["v2_27_alerts"] == 0


def test_alignment_mismatch_rejected():
    with pytest.raises(ValueError, match="URL-aligned"):
        v11e.structural_diagnostics("angular", [features()], [.2, .4], [.2])


def test_bad_structure_rejected():
    with pytest.raises(ValueError, match="Invalid structural"):
        v11e.structural_diagnostics("angular", [features(path=-4)], [.2], [.4])


def test_bad_cohort_rejected():
    with pytest.raises(ValueError, match="cohort"):
        v11e.structural_diagnostics("private_host", [features()], [.2], [.4])


def test_missing_feature_rejected():
    data = features()
    del data["v2_path_depth"]
    with pytest.raises(ValueError, match="Missing structural"):
        v11e.structural_diagnostics("vite", [data], [.2], [.4])


def test_extractor_once_per_url_paired_no_network():
    counter = {"a": 0, "b": 0}

    def f20(url):
        counter["a"] += 1
        return {"s": float(url)}

    def f27(url):
        counter["b"] += 1
        return {**features(), "t": float(url)}

    cohorts, strata = v11e.compare_cohorts(
        {"vite": ["0.1", "0.9"], "astro": ["0.8"]},
        ToyModel(), ["s"], ToyModel(), ["t"], f20, f27,
        min_cell=2,
    )
    assert len(cohorts) == 2
    assert sum(c["n"] for c in cohorts) == 3
    assert counter == {"a": 3, "b": 3}
    assert len(strata) == 2 * sum(len(spec[2]) for spec in v11e.STRATA.values())


def test_bad_model_scores_rejected():
    class NaNModel:
        classes_ = np.array([0, 1])
        def predict_proba(self, X):
            return np.full((len(X), 2), float("nan"))
    with pytest.raises(ValueError, match="scores"):
        v11e.compare_cohorts({"angular": ["0.4"]}, NaNModel(), ["s"], ToyModel(), ["t"],
                             lambda u: {"s": float(u)}, lambda u: {**features(), "t": float(u)})


def test_reports_written_aggregate_only_and_non_overwriting(tmp_path):
    summary, strata = v11e.structural_diagnostics("angular", [features() for _ in range(30)], [.9] * 30, [.3] * 30)
    manifest = {"kind": "test", "labels_verified": 0}
    files = v11e.write_outputs([summary], strata, manifest, tmp_path, "abcdef123456")
    assert len(files) == 3
    rows = list(csv.DictReader(files[0].open(encoding="utf-8")))
    assert len(rows) == 1 and rows[0]["n"] == "30"
    for file in files[:2]:
        text = file.read_text(encoding="utf-8")
        assert "http://" not in text and "https://" not in text
        assert "url_hash" not in text and "group_key" not in text
    assert json.loads(files[2].read_text(encoding="utf-8"))["labels_verified"] == 0
    with pytest.raises(FileExistsError):
        v11e.write_outputs([summary], strata, manifest, tmp_path, "abcdef123456")


def test_report_rejects_sensitive_manifest(tmp_path):
    summary, strata = v11e.structural_diagnostics("angular", [features()], [.3], [.2])
    with pytest.raises(ValueError, match="Sensitive"):
        v11e.write_outputs([summary], strata, {"urls": ["https://example.com/"]}, tmp_path, "abcdef123456")


def test_short_invalid_report_id(tmp_path):
    summary, strata = v11e.structural_diagnostics("angular", [features()], [.3], [.2])
    with pytest.raises(ValueError):
        v11e.write_outputs([summary], strata, {}, tmp_path, "hello")
