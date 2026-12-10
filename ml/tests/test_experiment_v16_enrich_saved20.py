"""Offline regressions for the frozen V16 improvement experiment. No project data."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

MODULE_PATH = Path(__file__).resolve().parents[1] / "src" / "experiment_v16_enrich_saved20.py"
spec = importlib.util.spec_from_file_location("experiment_v16_enrich_saved20", MODULE_PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_weight_mass_one_percent():
    weights = m.candidate_weight_vector(400_000, 15_000)
    assert len(weights) == 15_000
    assert weights.sum() == pytest.approx(4000)
    assert np.unique(weights).size == 1


@pytest.mark.parametrize("n_old,n_new,share", [(0, 100, 0.01), (100, 0, 0.01), (100, 100, 0.02), (1.0, 10, 0.01)])
def test_bad_weights_rejected(n_old, n_new, share):
    with pytest.raises(ValueError):
        m.candidate_weight_vector(n_old, n_new, share)


def test_reproduction_exact():
    assert m.reproduction_error([0.05, 0.5, 0.9], [0.05, 0.5, 0.9]) == 0


def test_reproduction_small_floating_error_allowed():
    assert m.reproduction_error([0.05, 0.6], [0.05 + 1e-10, 0.6]) < 1e-8


def test_reproduction_different_model_fails():
    with pytest.raises(ValueError, match="Cannot reproduce"):
        m.reproduction_error([0.05, 0.6], [0.15, 0.6])


def test_reproduction_classification_change_fails():
    with pytest.raises(ValueError, match="Cannot reproduce"):
        m.reproduction_error([0.5], [0.5-1e-10])


@pytest.mark.parametrize("x,y", [([0.2], [np.nan]), ([0.2], [-0.1]), ([0.2], [1.01]), ([0.2], [0.2, 0.3])])
def test_reproduction_invalid_scores(x,y):
    with pytest.raises(ValueError):
        m.reproduction_error(x, y)


def fake_rows(candidate=False):
    """Four source metrics and one overall per arm; deliberately includes path support."""
    result=[]
    for arm in m.ARMS:
        for source in ("overall", *m.SOURCES):
            target=source == "url_phish"
            if candidate:
                path_fpr = .08 if arm == "enriched_20" else .15
                recall = .96 if arm == "enriched_20" else .961
                fpr = .049 if arm == "enriched_20" else .05
            else:
                path_fpr = .155 if arm == "enriched_20" else .15
                recall = .94 if arm == "enriched_20" else .961
                fpr = .07 if arm == "enriched_20" else .05
            result.append({"arm":arm,"source":source,"f1":.95 if arm == "saved_20" else (.952 if candidate else .92),
                           "recall":recall,"fpr":fpr,"benign_path_count":120 if target else 200,
                           "benign_path_fpr":path_fpr,"n":1000})
    return result


def test_summary_gates_good():
    summary, gates = m.summarize(fake_rows(candidate=True))
    assert len(summary) == 2 and all(gates.values())
    assert summary[1]["passes_exploratory_gates"] is True
    assert summary[1]["url_phish_benign_path_fpr"] == .08


def test_summary_gates_reject_bad():
    summary, gates = m.summarize(fake_rows(candidate=False))
    assert not all(gates.values())
    assert not summary[1]["passes_exploratory_gates"]


def test_summary_refuses_duplicate_or_incomplete_rows():
    rows = fake_rows(candidate=True)
    with pytest.raises(ValueError, match="Incomplete"):
        m.summarize(rows[:-1])
    with pytest.raises(ValueError, match="Incomplete"):
        m.summarize(rows+[rows[0]])


def test_summary_refuses_underpowered_path():
    rows=fake_rows(candidate=True)
    for row in rows:
        if row["source"] == "url_phish":
            row["benign_path_count"] = 2
    with pytest.raises(ValueError, match="Insufficient"):
        m.summarize(rows)


def test_verify_features_rejects_bad_groups():
    df = pd.DataFrame({"label":[0,1],"group_key":["", "domain:test"],"sources":["one","two"],"url_length":[2,3]})
    with pytest.raises(ValueError, match="groups"):
        m.verify_features(df,["url_length"],"TRAIN")


def test_verify_features_rejects_nonfinite():
    df = pd.DataFrame({"label":[0,1],"group_key":["domain:one","domain:two"],"sources":["one","two"],"url_length":[2,np.inf]})
    with pytest.raises(ValueError, match="non-finite"):
        m.verify_features(df,["url_length"],"TRAIN")


def test_verify_features_accepts_valid():
    df = pd.DataFrame({"label":[0,1],"group_key":["domain:one","domain:two"],"sources":["one","two"],"url_length":[2,3]})
    assert m.verify_features(df,["url_length"],"TRAIN") is None


def test_output_paths_and_no_baseline_collision(tmp_path, monkeypatch):
    monkeypatch.setattr(m,"REPORTS",tmp_path/"reports")
    monkeypatch.setattr(m,"MODELS",tmp_path/"models")
    reports, model = m.output_paths("abcdef123456")
    assert len(reports) == 4
    assert model.name == "hgb_v16_candidate_abcdef123456.joblib"
    assert model.name != "hgb_baseline.joblib"


def test_output_paths_reject_malformed_hash():
    for bad in ("", "nothexfooabc", "../abc123456"):
        with pytest.raises(ValueError):
            m.output_paths(bad)


class ToyModel:
    classes_ = np.array([0,1])
    def __init__(self, shift=0):
        self.shift=shift
    def predict_proba(self, X):
        p=np.clip(np.asarray(X,dtype=float)[:,0]+self.shift, 0,1)
        return np.column_stack((1-p,p))


def test_screen_does_not_export_url_identifiers(monkeypatch):
    # The helper imports an existing project scoring function lazily.
    import sys,types
    test_mod=types.ModuleType("evaluate_model_candidates")
    test_mod.score_model=lambda model,x: model.predict_proba(x)[:,1]
    monkeypatch.setitem(sys.modules,"evaluate_model_candidates",test_mod)
    cohorts={name:["0.1", "0.9"] for name in ("angular","astro","conda","fastapi","pydantic","vite")}
    rows=m.screen_unlabeled(cohorts,ToyModel(),ToyModel(-.2),["x"],lambda url: {"x":float(url)})
    assert len(rows)==6 and rows[0]["n"]==2
    assert all("url" not in col for col in rows[0])
    assert all(r["has_verified_labels"] is False for r in rows)


def test_save_outputs_creates_candidate_but_no_baseline(tmp_path,monkeypatch):
    monkeypatch.setattr(m,"REPORTS",tmp_path/"reports")
    monkeypatch.setattr(m,"MODELS",tmp_path/"models")
    reports, model=m.output_paths("ab1234cd5678")
    manifest={"status":"exploratory", "source_labels_verified":False}
    m.save_outputs(reports,model,[{"arm":"saved_20","fpr":.1}],[{"arm":"saved_20","macro_fpr":.1}],
                   [{"cohort":"astro","n":5}],manifest,{"model":"mock","production_ready":False})
    assert all(path.exists() for path in reports)
    assert model.exists() and not (m.MODELS/"hgb_baseline.joblib").exists()
    assert json.loads(reports[-1].read_text())["status"] == "exploratory"
    with pytest.raises(FileExistsError):
        m.save_outputs(reports,model,[{"arm":"saved_20","fpr":.1}],[{"arm":"saved_20","macro_fpr":.1}],
                       [{"cohort":"astro","n":5}],manifest,{"model":"mock"})


def test_save_outputs_blocks_url_level_reports(tmp_path, monkeypatch):
    monkeypatch.setattr(m,"REPORTS",tmp_path/"reports")
    monkeypatch.setattr(m,"MODELS",tmp_path/"models")
    reports, model=m.output_paths("ab1234cd5678")
    with pytest.raises(ValueError, match="forbidden"):
        m.save_outputs(reports,model,[{"url":"https://example.com"}], [{"arm":"saved20"}],
                       [{"cohort":"astro"}],{}, {"model":"mock"})
    assert not model.exists()


def test_fingerprint_deterministic(tmp_path):
    p=tmp_path/"train.csv";p.write_text("x,y\n1,0\n",encoding="utf-8")
    first,digest=m.input_fingerprints({"train":p})
    second,digest2=m.input_fingerprints({"train":p})
    assert first==second and digest==digest2 and len(digest)==12
    p.write_text("x,y\n2,0\n",encoding="utf-8")
    _,changed=m.input_fingerprints({"train":p})
    assert digest!=changed
