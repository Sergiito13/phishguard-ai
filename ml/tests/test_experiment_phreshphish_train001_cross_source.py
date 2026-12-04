"""Safety gates and quality diagnostics for V2 TRAIN-001 A/B experiment."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import pytest

from experiment_phreshphish_train001_cross_source import (
    summarize_class_path_bias,
    validate_candidate_audit,
)


@pytest.fixture
def candidates():
    return pd.DataFrame({
        "url": ["https://a.example/x", "https://b.example/", "https://c.example/z"],
        "label": [0, 0, 1],
        "has_path": [True, False, True],
        "label_status": ["source_provided_unverified"] * 3,
        "group_key": ["domain:a.example", "domain:b.example", "domain:c.example"],
        "source_shard": ["phreshphish_train_001"] * 3,
        "source_date": ["2024-01-01"] * 3,
        "scheme_inferred_for_grouping": [False] * 3,
    })


@pytest.fixture
def audit():
    return {
        "kind": "phreshphish_train_001_unverified_candidate_preparation",
        "input_sha256": "known-sha",
        "excluded_original_and_reserved_groups": True,
        "excluded_pilot_fit_and_holdout_groups": True,
        "max_per_group": 10,
        "label_status": "source_provided_unverified",
        "training_performed": False,
        "production_modified": False,
        "statistics": {
            "candidates": 3, "candidate_domains": 3, "benign": 2, "phish": 1,
            "benign_with_path": 1, "phish_with_path": 1,
        },
    }


def test_audit_and_candidates_match(candidates, audit):
    validate_candidate_audit(candidates, audit, "known-sha")


def test_reject_stale_source_hash(candidates, audit):
    with pytest.raises(ValueError, match="hash"):
        validate_candidate_audit(candidates, audit, "different-sha")


def test_reject_modified_candidate_labels(candidates, audit):
    candidates.loc[1, "label"] = 1
    with pytest.raises(ValueError, match="aggregate"):
        validate_candidate_audit(candidates, audit, "known-sha")


def test_reject_over_group_cap(candidates, audit):
    candidates.loc[1, "group_key"] = "domain:a.example"
    audit["max_per_group"] = 1
    audit["statistics"]["candidate_domains"] = 2
    with pytest.raises(ValueError, match="group cap"):
        validate_candidate_audit(candidates, audit, "known-sha")


def test_reject_missing_exclusion_certification(candidates, audit):
    audit["excluded_pilot_fit_and_holdout_groups"] = False
    with pytest.raises(ValueError, match="exclusion"):
        validate_candidate_audit(candidates, audit, "known-sha")


def test_reject_wrong_shard(candidates, audit):
    candidates.loc[0, "source_shard"] = "phreshphish_test_001"
    with pytest.raises(ValueError, match="shard"):
        validate_candidate_audit(candidates, audit, "known-sha")


def test_reject_duplicate_urls(candidates, audit):
    candidates.loc[1, "url"] = candidates.loc[0, "url"]
    with pytest.raises(ValueError, match="duplicate"):
        validate_candidate_audit(candidates, audit, "known-sha")


def test_bias_summary_is_aggregate_and_does_not_expose_urls(candidates):
    result = summarize_class_path_bias(candidates)
    assert result["candidate_rows"] == 3
    assert result["candidate_groups"] == 3
    assert result["benign"]["with_path_fraction"] == pytest.approx(0.5)
    assert result["phish"]["with_path_fraction"] == pytest.approx(1.0)
    assert result["absolute_path_fraction_gap"] == pytest.approx(0.5)
    assert "https://a.example" not in str(result)
    assert "domain:a.example" not in str(result)


def test_bias_summary_supports_missing_class(candidates):
    only_benign = candidates.loc[candidates["label"] == 0]
    result = summarize_class_path_bias(only_benign)
    assert result["phish"]["with_path_fraction"] is None
    assert result["absolute_path_fraction_gap"] is None
