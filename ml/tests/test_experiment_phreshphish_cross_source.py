"""Unit tests for PhreshPhish cross-source A/B safety helpers."""
import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

import numpy as np
import pandas as pd
import pytest

from experiment_phreshphish_cross_source import (
    added_sample_weights,
    assert_fit_isolation,
    aggregate_macro,
)


def test_new_mass_is_two_percent_of_original_fold():
    old = np.array([1.0, 2.0, 3.0])
    new = added_sample_weights(old, 4)
    assert len(new) == 4
    assert new.sum() == pytest.approx(old.sum() * 0.02)


def test_new_mass_rejects_bad_inputs():
    with pytest.raises(ValueError):
        added_sample_weights(np.array([1.0, -1.0]), 3)
    with pytest.raises(ValueError):
        added_sample_weights(np.array([1.0]), 0)


def test_fit_domain_overlap_rejected():
    fit = pd.DataFrame({"url": ["https://fresh.example/a", "https://bad.example/x"],
                        "group_key": ["domain:fresh.example", "domain:bad.example"], "label": [0, 1]})
    old = pd.DataFrame({"url": ["https://old.example"], "group_key": ["domain:old.example"]})
    inventory = pd.DataFrame({"group_key": ["domain:bad.example"]})
    with pytest.raises(ValueError, match="overlaps"):
        assert_fit_isolation(fit, old, inventory)
    inventory = pd.DataFrame({"group_key": ["domain:old.example"]})
    assert_fit_isolation(fit, old, inventory)


def test_aggregate_macro_unweighted_over_sources():
    frame = pd.DataFrame([{
        "variant": "v2_27", "arm": "A_original", "source": source,
        "recall": value, "fpr": value / 2, "f1": value,
        "roc_auc": value, "average_precision": value,
        "fpr_benign_with_path": value / 3,
    } for source, value in (("one", 0.5), ("two", 0.7))])
    out = aggregate_macro(frame)
    assert len(out) == 1
    assert out.iloc[0]["macro_recall"] == pytest.approx(0.6)
    assert out.iloc[0]["n_source_folds"] == 2
