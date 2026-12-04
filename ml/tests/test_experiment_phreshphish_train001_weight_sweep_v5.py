"""Unit/safety tests for fixed V5 candidate weight sensitivity experiment."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

from experiment_phreshphish_train001_weight_sweep_v5 import (
    MIN_PATH_BENIGN_FOR_COMPARISON,
    REPLAY_SHARES,
    WEIGHT_SHARES,
    check_v3_replay,
    paired_deltas,
    summarize_macro,
    weights_for_share,
)


def test_frozen_grid_and_replay_weights():
    assert WEIGHT_SHARES == (0.0, 0.005, 0.01, 0.02, 0.04)
    assert REPLAY_SHARES == {0.0: "A_original", 0.02: "B_enriched"}
    assert MIN_PATH_BENIGN_FOR_COMPARISON == 100


def test_additional_mass_is_relative_to_original_and_constant():
    original = np.array([1.0, 2.0, 3.0])
    for share in WEIGHT_SHARES[1:]:
        w = weights_for_share(original, 5, share)
        assert len(w) == 5
        assert np.all(w == w[0])
        assert w.sum() == pytest.approx(original.sum() * share)


def test_zero_share_does_not_add_candidates():
    assert weights_for_share(np.array([1., 2.]), 50, 0).size == 0


@pytest.mark.parametrize("weights,count,share", [
    (np.array([1., -1.]), 2, 0.01),
    (np.array([float('nan')]), 2, 0.01),
    (np.array([]), 2, 0.01),
    (np.array([1.]), 0, 0.01),
    (np.array([1.]), 2, 0.03),
])
def test_reject_invalid_weights_count_or_unregistered_share(weights, count, share):
    with pytest.raises(ValueError):
        weights_for_share(weights, count, share)


def sample_results():
    rows = []
    for share in WEIGHT_SHARES:
        for source, benign_paths, path_fpr in (("a", 10, 0.5), ("b", 500, 0.2)):
            rows.append(dict(share=share, source=source, f1=0.8, recall=0.9,
                             fpr=0.1, roc_auc=0.8, average_precision=0.75,
                             benign_with_path=benign_paths, fpr_benign_with_path=path_fpr))
    return pd.DataFrame(rows)


def test_macro_ignores_sparse_path_strata_only_for_path_metric():
    macro = summarize_macro(sample_results(), ("a", "b"))
    assert len(macro) == len(WEIGHT_SHARES)
    assert macro.iloc[2]["macro_path_fpr_eligible_only"] == pytest.approx(0.2)
    assert macro.iloc[0]["path_source_folds_eligible"] == 1
    assert macro.iloc[0]["macro_fpr"] == pytest.approx(0.1)
    assert macro.iloc[0]["delta_macro_fpr_vs_0"] == pytest.approx(0)


def test_macro_rejects_missing_fold():
    with pytest.raises(ValueError, match="Incomplete"):
        summarize_macro(sample_results().iloc[:-1], ("a", "b"))


def test_macro_rejects_duplicate_source_pair():
    rows = sample_results()
    rows.loc[1, "source"] = "a"
    with pytest.raises(ValueError, match="duplicated"):
        summarize_macro(rows, ("a", "b"))


def test_paired_deltas_account_for_both_sides_of_each_tradeoff():
    y = np.array([0, 0, 1, 1])
    a = np.array([0.9, 0.1, 0.1, 0.9])
    b = np.array([0.1, 0.9, 0.9, 0.1])
    d = paired_deltas(y, a, b, 0.5)
    assert d == {
        "benign_false_positives_rescued": 1,
        "benign_new_false_positives": 1,
        "phishing_new_detections": 1,
        "phishing_lost_detections": 1,
    }


def test_paired_deltas_rejects_misaligned_inputs():
    with pytest.raises(ValueError):
        paired_deltas(np.array([0, 1]), np.array([0.9]), np.array([0.1, 0.2]), 0.5)


def replay_frames():
    v5, v3 = [], []
    for share, arm in REPLAY_SHARES.items():
        for source in ("a", "b"):
            metrics = dict(tp=5, tn=6, fp=1, fn=2, recall=5 / 7, fpr=1 / 7,
                           f1=10 / 13, roc_auc=0.85, average_precision=0.8)
            v5.append(dict(share=share, source=source, **metrics))
            v3.append(dict(variant="v2_27", source=source, arm=arm, **metrics))
    return pd.DataFrame(v5), pd.DataFrame(v3)


def test_v3_replay_accepts_matching_reference():
    current, previous = replay_frames()
    check_v3_replay(current, previous, ("a", "b"))


def test_v3_replay_rejects_changed_confusion_count():
    current, previous = replay_frames()
    current.loc[1, "fp"] = 2
    with pytest.raises(ValueError, match="replay count mismatch"):
        check_v3_replay(current, previous, ("a", "b"))


def test_v3_replay_rejects_drifted_metric():
    current, previous = replay_frames()
    current.loc[0, "average_precision"] = 0.6
    with pytest.raises(ValueError, match="replay metric mismatch"):
        check_v3_replay(current, previous, ("a", "b"))
