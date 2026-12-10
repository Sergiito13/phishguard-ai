"""Synthetic, offline safety tests for the pre-independent-benchmark protocol gate."""

import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import audit_model_validation_protocol_v6 as mod


def split(kind):
    rows = []
    for i, source in enumerate(mod.SOURCES):
        for label in (0, 1):
            rows.append({"sources": source, "label": label,
                         "group_key": f"{kind}-{i}-{label}",
                         "v2_path_length": 8 if label == 0 else 0})
    return pd.DataFrame(rows)


def candidates():
    return pd.DataFrame({"label": [0, 1], "group_key": ["cand-a", "cand-b"],
                         "has_path": ["true", "false"],
                         "label_status": [mod.UNVERIFIED, mod.UNVERIFIED]})


def test_coverage_counts_and_labels():
    report, meta = mod.make_reports(split("train"), split("val"), candidates())
    assert len(report) == 18
    assert meta["rows"] == {"train": 8, "validation": 8, "candidate_unverified": 2}
    assert all(v == 0 for v in meta["overlap_counts"].values())


def test_refuses_train_validation_group_leakage():
    x, y = split("train"), split("val")
    y.loc[0, "group_key"] = x.loc[0, "group_key"]
    with pytest.raises(ValueError, match="leakage"):
        mod.make_reports(x, y, candidates())


def test_refuses_candidate_group_leakage():
    c = candidates()
    c.loc[0, "group_key"] = split("train").loc[0, "group_key"]
    with pytest.raises(ValueError, match="leakage"):
        mod.make_reports(split("train"), split("val"), c)


def test_rejects_bad_source_memberships():
    frame = split("train")
    frame.loc[0, "sources"] = "legitphish|not_registered"
    with pytest.raises(ValueError, match="source"):
        mod.validate_split(frame)


def test_rejects_duplicate_memberships():
    frame = split("train")
    frame.loc[0, "sources"] = "legitphish|legitphish"
    with pytest.raises(ValueError, match="membership"):
        mod.validate_split(frame)


def test_rejects_invalid_candidate_label_provenance():
    frame = candidates()
    frame.loc[1, "label_status"] = "verified"
    with pytest.raises(ValueError, match="verification"):
        mod.validate_candidates(frame)


def test_rejects_invalid_candidate_path_flag():
    frame = candidates()
    frame.loc[1, "has_path"] = "maybe"
    with pytest.raises(ValueError, match="path flags"):
        mod.validate_candidates(frame)


def test_aggregate_reports_hide_group_keys_and_urls(tmp_path):
    report, manifest = mod.make_reports(split("train"), split("val"), candidates())
    csv, json = mod.write_reports(report, manifest, tmp_path)
    text = csv.read_text(encoding="utf-8") + json.read_text(encoding="utf-8")
    assert "train-0-0" not in text
    assert "cand-a" not in text
    assert "group_key" not in report.columns
    assert "test_labels_read" in text


def test_refuses_to_write_unsafe_manifest(tmp_path):
    report, manifest = mod.make_reports(split("train"), split("val"), candidates())
    manifest["test_split_opened"] = True
    with pytest.raises(ValueError, match="Unsafe"):
        mod.write_reports(report, manifest, tmp_path)


def test_read_split_explicit_test_path_rejection():
    with pytest.raises(ValueError, match="test"):
        mod.read_split(mod.TEST)


def test_missing_source_class_fails():
    frame = split("val")
    frame.loc[0, "sources"] = "phiusiil"
    with pytest.raises(ValueError, match="coverage"):
        mod.make_reports(split("train"), frame, candidates())


def test_refuses_to_hash_official_test_path():
    with pytest.raises(ValueError, match="test"):
        mod.digest(mod.TEST)


def test_rejects_infinite_path_length():
    frame = split("train")
    frame["v2_path_length"] = frame["v2_path_length"].astype(float)
    frame.loc[0, "v2_path_length"] = float("inf")
    with pytest.raises(ValueError, match="path lengths"):
        mod.validate_split(frame)
