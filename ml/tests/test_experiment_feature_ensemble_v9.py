"""Synthetic and safety unit tests for exploratory feature-ensemble V9."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from experiment_feature_ensemble_v9 import (
    ARMS, SHARE, PATH_SUPPORT, validate_arms, blended_scores,
    verify_v5_reference, summarize, validate_reports, write_reports,
)


def test_frozen_arms_and_candidate_share():
    assert len(ARMS) == 5
    assert SHARE == .01
    assert ARMS[0] == ("B_27_phresh_1", 1., 0.)
    assert ARMS[-1] == ("F_blend_27_25_25_75", .25, .75)
    validate_arms()


def test_reject_modified_arms():
    with pytest.raises(ValueError, match="pre-registered"):
        validate_arms(ARMS[1:])
    with pytest.raises(ValueError, match="pre-registered"):
        validate_arms(ARMS[:-1] + (("replaced", .25, .75),))


def test_blend_extremes_and_midpoint():
    a, b = [0.0, 0.8, 1.0], [1.0, 0.4, 0.0]
    np.testing.assert_array_equal(blended_scores(a, b, 1), a)
    np.testing.assert_array_equal(blended_scores(a, b, 0), b)
    np.testing.assert_allclose(blended_scores(a, b, .5), [.5, .6, .5])


@pytest.mark.parametrize("a,b,w", [
    ([0.2], [0.2, 0.3], .5),
    ([], [], .5),
    ([[0.2]], [[0.3]], .5),
    ([float("nan")], [0.2], .5),
    ([0.5], [float("inf")], .5),
    ([1.2], [0.5], .5),
    ([0.1], [-.1], .5),
    ([0.5], [0.6], -0.5),
    ([0.5], [0.6], 1.1),
    ([0.5], [0.6], float("nan")),
    ([0.5], [0.6], "0.5"),
])
def test_blend_rejects_bad_scores(a, b, w):
    with pytest.raises(ValueError):
        blended_scores(a, b, w)


def sample_by_source():
    rows = []
    for i, (arm, w27, w25) in enumerate(ARMS):
        for source, npath in (("a", 500), ("b", 0), ("c", 5), ("d", 140)):
            rows.append({"arm": arm, "source": source, "f1": .75 + .001*i,
                         "recall": .80, "fpr": .15 - .001*i,
                         "roc_auc": .85, "average_precision": .86,
                         "n_benign_path": npath,
                         "fpr_benign_path": .3 if npath else np.nan})
    return pd.DataFrame(rows)


def test_summary_complete_and_path_support_gate():
    output = summarize(sample_by_source(), ("a", "b", "c", "d"))
    assert len(output) == len(ARMS)
    assert output.iloc[0]["macro_fpr"] == pytest.approx(.15)
    assert output.iloc[1]["macro_fpr"] == pytest.approx(.149)
    assert output.iloc[0]["supported_benign_path_sources"] == 2
    assert output.iloc[0]["macro_benign_path_fpr_eligible_only"] == pytest.approx(.3)
    assert output.iloc[0]["delta_macro_f1_vs_B"] == pytest.approx(0)


def test_summary_rejects_missing_fold():
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(sample_by_source().iloc[:-1], ("a", "b", "c", "d"))


def test_summary_rejects_duplicate_arm_source():
    rows = sample_by_source()
    rows.loc[0, "source"] = "b"
    with pytest.raises(ValueError, match="duplicate"):
        summarize(rows, ("a", "b", "c", "d"))


def test_summary_rejects_missing_column():
    with pytest.raises(ValueError, match="Incomplete"):
        summarize(sample_by_source().drop(columns=["fpr"]), ("a", "b", "c", "d"))


def test_summary_rejects_source_duplicates():
    with pytest.raises(ValueError, match="Invalid sources"):
        summarize(sample_by_source(), ("a", "a", "b", "c"))


def control_reference():
    rows, reference = [], []
    for source in ("a", "b"):
        data = dict(tp=5, tn=6, fp=1, fn=2, recall=5/7, fpr=1/7,
                    f1=10/13, roc_auc=.9, average_precision=.8)
        rows.append(dict(arm=ARMS[0][0], source=source, **data))
        reference.append(dict(share=SHARE, source=source, **data))
    return pd.DataFrame(rows), pd.DataFrame(reference)


def test_v5_control_replay_valid():
    now, before = control_reference()
    verify_v5_reference(now, before, ("a", "b"))


def test_v5_control_replay_rejects_count_drift():
    now, before = control_reference()
    now.loc[0, "fp"] = 2
    with pytest.raises(ValueError, match="count drift"):
        verify_v5_reference(now, before, ("a", "b"))


def test_v5_control_replay_rejects_metric_drift():
    now, before = control_reference()
    now.loc[0, "roc_auc"] = .81
    with pytest.raises(ValueError, match="metric drift"):
        verify_v5_reference(now, before, ("a", "b"))


def test_v5_control_replay_rejects_missing_and_duplicate_source():
    now, before = control_reference()
    with pytest.raises(ValueError, match="missing or duplicate"):
        verify_v5_reference(now.iloc[:1], before, ("a", "b"))
    before.loc[1, "source"] = "a"
    with pytest.raises(ValueError, match="missing or duplicate"):
        verify_v5_reference(now, before, ("a", "b"))


def reports():
    return {"by_source": pd.DataFrame([{"arm": "a", "source": "b", "fpr": .1}]),
            "paired": pd.DataFrame([{"arm": "a", "source": "b", "phishing_lost_detections": 1}]),
            "summary": pd.DataFrame([{"arm": "a", "macro_fpr": .1}])}


def manifest():
    return {"reads_official_validation_test": False,
            "reads_pilot_holdout_labels": False,
            "uses_unverified_phreshphish_labels": True,
            "models_persisted": False,
            "network_requests": False,
            "production_modified": False}


def test_report_gate_accepts_aggregate_only():
    validate_reports(reports())


def test_report_gate_rejects_url_column():
    r = reports()
    r["summary"]["url"] = "secret"
    with pytest.raises(ValueError, match="Unsafe"):
        validate_reports(r)


def test_report_gate_rejects_url_value():
    r = reports()
    r["by_source"].loc[0, "source"] = "https://bad.example/x"
    with pytest.raises(ValueError, match="URLs"):
        validate_reports(r)


def test_report_gate_rejects_missing_report():
    r = reports()
    del r["paired"]
    with pytest.raises(ValueError, match="Incomplete"):
        validate_reports(r)


def test_report_writer_safe_synthetic(tmp_path):
    output = write_reports(reports(), manifest(), tmp_path, set())
    assert set(output) == {"by_source", "paired", "summary", "manifest"}
    for path in output.values():
        assert path.is_file()


def test_report_writer_rejects_unsafe_manifest(tmp_path):
    m = manifest()
    m["reads_official_validation_test"] = True
    with pytest.raises(ValueError, match="Unsafe"):
        write_reports(reports(), m, tmp_path, set())
    assert not list(tmp_path.iterdir())


def test_report_writer_protects_inputs(tmp_path):
    prohibited = tmp_path / "feature_ensemble_v9_summary.csv"
    with pytest.raises(ValueError, match="protected"):
        write_reports(reports(), manifest(), tmp_path, {prohibited})
    assert not list(tmp_path.iterdir())
