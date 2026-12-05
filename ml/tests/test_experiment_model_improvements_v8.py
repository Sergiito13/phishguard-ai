"""Pure, deterministic and no-network safety tests for V8 model exploration."""

import json
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import pytest

from experiment_model_improvements_v8 import (
    ARMS, CONTROLS, Arm, benign_strata, reweight_original, summarize,
    validate_arms, verify_reports, verify_v5_controls, write_reports,
)


def _rows(sources=("a", "b")):
    data = []
    for i, arm in enumerate(ARMS):
        for source in sources:
            data.append({
                "arm": arm.name, "source": source,
                "f1": 0.8 - i * 0.002, "recall": 0.90 - i * 0.001,
                "fpr": 0.15 - i * 0.003,
                "average_precision": 0.9, "roc_auc": 0.9,
                "n_benign_path": 5 if source == "a" else 150,
                "fpr_benign_path": 0.99 if source == "a" else 0.2,
            })
    return pd.DataFrame(data)


def _safe_manifest():
    return {
        "reads_official_validation_test": False,
        "reads_pilot_holdout_labels": False,
        "models_persisted": False,
        "network_requests": False,
        "candidate_labels_verified": False,
        "note": "Exploratory; not a deployed model",
    }


def test_frozen_arms_share_and_control_order():
    validate_arms()
    assert len(ARMS) == 5
    assert CONTROLS == {"A_original_0": 0.0, "B_phresh_1": 0.01}
    assert all(arm.candidate_share <= 0.01 for arm in ARMS)


def test_reject_changed_control_or_duplicate_names():
    with pytest.raises(ValueError):
        validate_arms((replace(ARMS[0], candidate_share=0.01), *ARMS[1:]))
    with pytest.raises(ValueError):
        validate_arms((ARMS[0], ARMS[1], ARMS[1], *ARMS[3:]))


def test_zero_policy_preserves_original_weights_exactly():
    w = np.array([3.0, 0.5, 1.0, 2.0])
    y = np.array([0, 0, 1, 0])
    p = np.array([0, 3, 5, 1])
    new, n = reweight_original(w, y, p, "none", 1.0)
    assert n == 0
    assert np.array_equal(new, w)
    assert not np.shares_memory(new, w)


def test_benign_all_boosts_only_benign_relative_to_phishing():
    w = np.ones(4)
    y = np.array([0, 0, 1, 1])
    p = np.array([0, 3, 0, 2])
    new, n = reweight_original(w, y, p, "benign_all", 1.25)
    assert n == 2
    assert new.sum() == pytest.approx(w.sum())
    assert new[0] / new[2] == pytest.approx(1.25)
    assert new[1] / new[3] == pytest.approx(1.25)


def test_benign_path_boosts_only_benign_with_nonempty_path():
    w = np.array([2.0, 3.0, 5.0, 7.0])
    y = np.array([0, 0, 1, 1])
    p = np.array([0, 5, 4, 0])
    new, n = reweight_original(w, y, p, "benign_path", 2.0)
    assert n == 1
    assert new.sum() == pytest.approx(w.sum())
    assert (new[1] / new[0]) == pytest.approx((3 / 2) * 2.0)
    assert (new[2] / new[3]) == pytest.approx(5 / 7)


@pytest.mark.parametrize("w,y,p,policy,factor", [
    ([1, -1], [0, 1], [0, 1], "none", 1.0),
    ([1, float("nan")], [0, 1], [0, 1], "none", 1.0),
    ([], [], [], "none", 1.0),
    ([1, 1], [0], [1, 0], "none", 1.0),
    ([1, 1], [0, 2], [1, 0], "none", 1.0),
    ([1, 1], [0, 1], [float("inf"), 0], "none", 1.0),
    ([1, 1], [0, 1], [0, 0], "benign_path", 1.5),
    ([1, 1], [0, 1], [1, 0], "bad_policy", 1.5),
    ([1, 1], [0, 1], [1, 0], "none", 1.2),
    ([1, 1], [0, 1], [1, 0], "benign_all", 5),
])
def test_weight_gate_refuses_invalid_inputs(w, y, p, policy, factor):
    with pytest.raises(ValueError):
        reweight_original(np.array(w), np.array(y), np.array(p), policy, factor)


def test_benign_strata_counts_and_correct_conditional_fpr():
    out = benign_strata(
        np.array([0, 0, 0, 1]),
        np.array([0.6, 0.9, 0.2, 0.9]),
        np.array([0, 5, 3, 0]),
        np.array([0, 2, 0, 0]), 0.5,
    )
    assert out["n_benign_root"] == 1
    assert out["fpr_benign_root"] == 1
    assert out["n_benign_path"] == 2
    assert out["fp_benign_path"] == 1
    assert out["fpr_benign_path"] == 0.5
    assert out["n_benign_query"] == 1
    assert out["fpr_benign_query"] == 1


def test_empty_benign_path_stratum_has_null_fpr():
    out = benign_strata(np.array([0, 1]), np.array([0.4, 0.9]),
                        np.array([0, 0]), np.array([0, 0]), 0.5)
    assert out["n_benign_path"] == 0
    assert out["fpr_benign_path"] is None


@pytest.mark.parametrize("y,s,p,q,t", [
    ([0, 1], [0.2], [0, 1], [0, 0], 0.5),
    ([0, 2], [0.2, 0.9], [0, 1], [0, 0], 0.5),
    ([0, 1], [0.2, 1.1], [0, 1], [0, 0], 0.5),
    ([0, 1], [0.2, 0.9], [0, -1], [0, 0], 0.5),
    ([0, 1], [0.2, 0.9], [0, 1], [0, float("nan")], 0.5),
    ([0, 1], [0.2, 0.9], [0, 1], [0, 0], 1.0),
])
def test_benign_strata_rejects_bad_inputs(y, s, p, q, t):
    with pytest.raises(ValueError):
        benign_strata(np.array(y), np.array(s), np.array(p), np.array(q), t)


def test_summary_complete_grid_and_path_support_gate():
    out = summarize(_rows(), ("a", "b"))
    assert len(out) == 5
    assert all(out["benign_path_supported_sources"].eq(1))
    assert all(out["macro_benign_path_fpr_eligible_only"].eq(0.2))
    assert out.iloc[1]["delta_macro_fpr_vs_B"] == pytest.approx(0.0)
    assert out.iloc[2]["delta_macro_fpr_vs_B"] < 0


def test_summary_rejects_missing_or_duplicated_fold():
    rows = _rows()
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(rows.iloc[:-1], ("a", "b"))
    duplicated = pd.concat([rows, rows.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(duplicated, ("a", "b"))


def _v5_replay_frames():
    current, old = [], []
    for arm, share in CONTROLS.items():
        for source in ("a", "b"):
            metrics = {"tp": 5, "tn": 6, "fp": 1, "fn": 2,
                       "recall": 5 / 7, "fpr": 1 / 7, "f1": 10 / 13,
                       "roc_auc": 0.91, "average_precision": 0.87}
            current.append({"arm": arm, "source": source, **metrics})
            old.append({"share": share, "source": source, **metrics})
    return pd.DataFrame(current), pd.DataFrame(old)


def test_v5_replay_accepts_matching_controls():
    now, ref = _v5_replay_frames()
    verify_v5_controls(now, ref, ("a", "b"))


def test_v5_replay_rejects_changed_counts():
    now, ref = _v5_replay_frames()
    now.loc[0, "fp"] = 2
    with pytest.raises(ValueError, match="count mismatch"):
        verify_v5_controls(now, ref, ("a", "b"))


def test_v5_replay_rejects_changed_metrics():
    now, ref = _v5_replay_frames()
    now.loc[0, "average_precision"] = 0.5
    with pytest.raises(ValueError, match="metric mismatch"):
        verify_v5_controls(now, ref, ("a", "b"))


def test_v5_replay_refuses_duplicate_reference():
    now, ref = _v5_replay_frames()
    ref = pd.concat([ref, ref.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicated"):
        verify_v5_controls(now, ref, ("a", "b"))


def test_report_gate_blocks_url_columns_and_url_values():
    frames = {"by_source": pd.DataFrame([{"url": "secret", "x": 1}]),
              "paired": pd.DataFrame([{"x": 1}]),
              "summary": pd.DataFrame([{"x": 1}])}
    with pytest.raises(ValueError, match="Sensitive"):
        verify_reports(frames)
    frames["by_source"] = pd.DataFrame([{"x": "https://bad.example/path"}])
    with pytest.raises(ValueError, match="URL-shaped"):
        verify_reports(frames)


def test_manifest_guard_and_successful_reports(tmp_path):
    frames = {"by_source": pd.DataFrame([{"arm": "a", "fpr": 0.1}]),
              "paired": pd.DataFrame([{"rescued": 4}]),
              "summary": pd.DataFrame([{"macro_fpr": 0.1}])}
    manifest = _safe_manifest()
    result = write_reports(frames, manifest, tmp_path, set())
    assert set(result) == {"by_source", "paired", "summary", "manifest"}
    assert json.loads(result["manifest"].read_text())["network_requests"] is False
    bad = {**manifest, "reads_official_validation_test": True}
    with pytest.raises(ValueError, match="Unsafe"):
        write_reports(frames, bad, tmp_path, set())


def test_report_writer_does_not_overwrite_protected_path(tmp_path):
    frames = {"by_source": pd.DataFrame([{"a": 1}]),
              "paired": pd.DataFrame([{"a": 1}]),
              "summary": pd.DataFrame([{"a": 1}])}
    protected = {tmp_path / "model_improvements_v8_summary.csv"}
    with pytest.raises(ValueError, match="overwrite"):
        write_reports(frames, _safe_manifest(), tmp_path, protected)
    assert not list(tmp_path.iterdir())
