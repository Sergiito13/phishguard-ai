"""Focused tests for the PhreshPhish A/B pilot helper functions."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from experiment_phreshphish_enrichment import evaluate, grouping_url


def test_grouping_url_only_infers_for_inspection():
    assert grouping_url("example.com/foo") == "https://example.com/foo"
    assert grouping_url("//example.com/foo") == "https://example.com/foo"
    assert grouping_url("http://example.com/foo") == "http://example.com/foo"
    with pytest.raises(ValueError):
        grouping_url("/relative/path")


def test_evaluate_confusion_and_path_fpr():
    labels = np.asarray([0, 0, 1, 1], dtype=int)
    scores = np.asarray([0.9, 0.2, 0.8, 0.1], dtype=float)
    benign_paths = np.asarray([True, False, False, False])
    result = evaluate(labels, scores, benign_paths)
    assert (result["tp"], result["tn"], result["fp"], result["fn"]) == (1, 1, 1, 1)
    assert result["fpr"] == 0.5
    assert result["recall"] == 0.5
    assert result["fpr_benign_with_path"] == 1.0


def test_evaluate_rejects_nonfinite():
    with pytest.raises(ValueError):
        evaluate(np.asarray([0, 1]), np.asarray([np.nan, 0.2]), np.asarray([True, False]))
