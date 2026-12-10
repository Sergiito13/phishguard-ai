"""V14 safety and aggregation tests; synthetic only, never load project corpora."""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

MOD = Path(__file__).resolve().parents[1] / "src" / "validate_v14_enriched_model.py"
spec = importlib.util.spec_from_file_location("validate_v14_enriched_model", MOD)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def project_stub(monkeypatch, name, **values):
    obj = types.ModuleType(name)
    for key, value in values.items():
        setattr(obj, key, value)
    monkeypatch.setitem(sys.modules, name, obj)
    return obj


def toy_rows():
    rows = []
    for i in range(10_000):
        rows.append({"url": f"https://benign-{i // 5}.example/path{i}", "label": "0",
                     "label_status": "source_provided_unverified", "group_key": f"domain:benign-{i // 5}.example",
                     "source_id": "ealvaradob_urls_2024"})
    for i in range(5_000):
        rows.append({"url": f"https://phish-{i // 5}.example/path{i}", "label": "1",
                     "label_status": "source_provided_unverified", "group_key": f"domain:phish-{i // 5}.example",
                     "source_id": "ealvaradob_urls_2024"})
    return rows


def candidate_stub(monkeypatch):
    project_stub(monkeypatch, "experiment_v13_external_enrichment",
                 LABEL_STATUS="source_provided_unverified", SOURCE_ID="ealvaradob_urls_2024",
                 RESERVED_GROUPS={"domain:reserved.example"})


def normalize(url):
    return (url, True, False) if url.startswith("https://") and "/path" in url else None


def group(url):
    return "domain:" + url.split("/")[2]


def test_verifies_exact_v13_claimed_candidates(monkeypatch):
    candidate_stub(monkeypatch)
    rows, groups = m.verify_candidates(toy_rows(), {"domain:protected.example"}, normalize, group)
    assert len(rows) == 15_000
    assert len(groups) == 3000
    assert {label for _, label, _ in rows} == {0, 1}


def test_rejects_candidate_protected_group(monkeypatch):
    candidate_stub(monkeypatch)
    rows = toy_rows()
    with pytest.raises(ValueError, match="protected group"):
        m.verify_candidates(rows, {rows[0]["group_key"]}, normalize, group)


def test_rejects_tampered_label_provenance(monkeypatch):
    candidate_stub(monkeypatch)
    rows = toy_rows()
    rows[0]["label_status"] = "verified"
    with pytest.raises(ValueError, match="provenance"):
        m.verify_candidates(rows, {"domain:protected.example"}, normalize, group)


def test_rejects_duplicate_candidate(monkeypatch):
    candidate_stub(monkeypatch)
    rows = toy_rows()
    rows[1]["url"] = rows[0]["url"]
    with pytest.raises(ValueError, match="Duplicate"):
        m.verify_candidates(rows, {"domain:protected.example"}, normalize, group)


def test_rejects_group_overcap(monkeypatch):
    candidate_stub(monkeypatch)
    rows = toy_rows()
    rows[5]["group_key"] = rows[0]["group_key"]
    rows[5]["url"] = "https://benign-0.example/path-extra"
    with pytest.raises(ValueError, match="cap exceeded"):
        m.verify_candidates(rows, {"domain:protected.example"}, normalize, group)


def test_rejects_cross_class_candidate_group(monkeypatch):
    candidate_stub(monkeypatch)
    rows = toy_rows()
    rows[10_000]["group_key"] = rows[0]["group_key"]
    rows[10_000]["url"] = "https://benign-0.example/path-phish"
    with pytest.raises(ValueError, match="cap exceeded|Conflicting"):
        m.verify_candidates(rows, {"domain:protected.example"}, normalize, group)


def test_rejects_candidate_wrong_balance(monkeypatch):
    candidate_stub(monkeypatch)
    rows = toy_rows()
    for ix in range(10_000, 10_005):
        rows[ix]["label"] = "0"
    with pytest.raises(ValueError, match="class balance"):
        m.verify_candidates(rows, {"domain:protected.example"}, normalize, group)


def test_rejects_wrong_candidate_count(monkeypatch):
    candidate_stub(monkeypatch)
    with pytest.raises(ValueError, match="count"):
        m.verify_candidates(toy_rows()[:-1], {"domain:protected.example"}, normalize, group)


def mock_isolation(train, val):
    if set(train["group_key"]) & set(val["group_key"]):
        raise ValueError("Group leakage")


def test_split_isolation_rejects_candidates_in_validation(monkeypatch):
    project_stub(monkeypatch, "experiment_training_strategies", verify_group_isolation=mock_isolation)
    train = pd.DataFrame({"group_key": ["domain:train"], "label": [0]})
    val = pd.DataFrame({"group_key": ["domain:valid"], "label": [1]})
    # One-class frames are rejected before reaching candidate isolation.
    with pytest.raises(ValueError, match="Invalid TRAIN labels"):
        m.verify_split_isolation(train, val, {"domain:valid"})
    train = pd.DataFrame({"group_key": ["domain:train-a", "domain:train-b"], "label": [0, 1]})
    val = pd.DataFrame({"group_key": ["domain:valid-a", "domain:valid-b"], "label": [0, 1]})
    with pytest.raises(ValueError, match="official VALIDATION"):
        m.verify_split_isolation(train, val, {"domain:valid-a"})
    m.verify_split_isolation(train, val, {"domain:external"})


def test_split_isolation_rejects_train_validation_overlap(monkeypatch):
    project_stub(monkeypatch, "experiment_training_strategies", verify_group_isolation=mock_isolation)
    train = pd.DataFrame({"group_key": ["x", "y"], "label": [0, 1]})
    val = pd.DataFrame({"group_key": ["x", "z"], "label": [0, 1]})
    with pytest.raises(ValueError, match="Group leakage"):
        m.verify_split_isolation(train, val, {"other"})


def test_added_weight_share_exact_no_renormalization():
    old = np.array([3., 1., 2.])
    add = m.added_weights(old, 15_000)
    assert len(add) == 15_000
    assert np.isclose(add.sum() / old.sum(), 0.01)
    with pytest.raises(ValueError):
        m.added_weights(old, 15_000, share=0.1)
    with pytest.raises(ValueError):
        m.added_weights([1, np.nan], 15_000)


def synth_metrics(monkeypatch):
    def score(y, p, path):
        label = np.asarray(y)
        prob = np.asarray(p)
        pred = prob >= 0.5
        n0 = int((label == 0).sum())
        n1 = int((label == 1).sum())
        fp = int(((label == 0) & pred).sum())
        fn = int(((label == 1) & ~pred).sum())
        recall = (n1 - fn) / n1
        precision = (n1 - fn) / (n1 - fn + fp) if n1 - fn + fp else 0.
        f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.
        mask = (label == 0) & (np.asarray(path) > 0)
        denom = int(mask.sum())
        pathfp = int((pred & mask).sum())
        return {"f1":f1, "fpr":fp/n0, "recall":recall,
                "tp":n1-fn, "fn":fn, "fp":fp, "tn":n0-fp,
                "benign_path_count":denom, "benign_path_fp":pathfp,
                "benign_path_fpr":pathfp/denom if denom >=100 else None}
    project_stub(monkeypatch,"experiment_v13_external_enrichment",score_by_source=score, MIN_PATH_SUPPORT=100,
                 gates=lambda c,e:{"fpr_better":e["macro_fpr"]<=c["macro_fpr"]})
    project_stub(monkeypatch,"experiment_training_strategies",
                 belongs_to_source=lambda df,src: df["sources"].eq(src))


def synth_validation():
    names = ("legitphish", "phiusiil", "phishbd", "url_phish")
    return pd.DataFrame({
        "sources": [names[i//300] for i in range(1200)],
        "label": [i % 2 for i in range(1200)],
        "v2_path_length": [12.0]*1200,
    })


def test_metric_rows_three_arms_overall_and_four_sources(monkeypatch):
    synth_metrics(monkeypatch)
    validation = synth_validation()
    scores = {"saved_20":np.full(1200,.6), "control_27":np.full(1200,.6),
              "enriched_27":np.full(1200,.4)}
    rows = m.metric_rows(validation, scores)
    assert len(rows) == 15
    assert sum(x["source"]=="overall" for x in rows) == 3
    assert all(x["benign_path_count"] >= 100 for x in rows)
    summary, gates = m.summarize(rows)
    assert len(summary) == 3 and gates["fpr_better"] is True
    assert [r for r in summary if r["arm"]=="enriched_27"][0]["passes_v13_frozen_gates"]


def test_metric_rows_rejects_missing_model(monkeypatch):
    synth_metrics(monkeypatch)
    scores = {"control_27":np.full(1200,.6)}
    with pytest.raises(ValueError, match="Missing model"):
        m.metric_rows(synth_validation(),scores)


def test_metric_rows_rejects_nan_scores(monkeypatch):
    synth_metrics(monkeypatch)
    scores = {a:np.full(1200,0.6) for a in m.ARMS}
    scores["enriched_27"][7]=np.nan
    with pytest.raises(ValueError, match="Bad scores"):
        m.metric_rows(synth_validation(),scores)


def test_save_report_create_then_refuse_overwrite(tmp_path):
    base = tmp_path / "v14_demo"
    paths = m.save_report(base,[{"arm":"a","n":3}],[{"arm":"a","f1":.8}],
                          {"kind":"unit_test","passed":False})
    assert all(p.is_file() for p in paths)
    assert json.loads(paths[2].read_text())["passed"] is False
    assert list(csv.DictReader(paths[0].open(encoding="utf-8")))[0]["n"] == "3"
    with pytest.raises(FileExistsError):
        m.save_report(base,[{"arm":"b"}],[{"arm":"b"}],{"kind":"test"})


def test_save_report_rejects_identifier_fields(tmp_path):
    with pytest.raises(ValueError, match="Prohibited identifier"):
        m.save_report(tmp_path/"v14_bad",[{"url":"secret"}],[{"f1":0.8}],{"kind":"test"})
    assert not list(tmp_path.iterdir())


def test_save_report_rejects_nan_and_cleans_up(tmp_path):
    with pytest.raises(ValueError, match="Out of range float values"):
        m.save_report(tmp_path/"v14_bad",[{"n":4}],[{"f1":0.8}],
                      {"bad":float("nan")})
    assert not list(tmp_path.iterdir())


def test_cli_requires_explicit_run():
    with pytest.raises(SystemExit) as exc:
        m.main([])
    assert exc.value.code == 2
