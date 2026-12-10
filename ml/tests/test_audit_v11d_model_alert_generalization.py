"""Pure offline regression tests for PhishGuard V11D (no external project data)."""
import csv
import gzip
import importlib.util
from pathlib import Path

import numpy as np
import pytest

MODULE_PATH = Path(__file__).resolve().parents[1] / "src" / "audit_v11d_model_alert_generalization.py"
spec = importlib.util.spec_from_file_location("audit_v11d_model_alert_generalization", MODULE_PATH)
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


class ToyModel:
    classes_ = np.array([0, 1])

    def predict_proba(self, X):
        p = np.clip(np.asarray(X)[:, 0], 0, 1)
        return np.column_stack([1-p, p])


class BadModel:
    classes_ = np.array([1, 0])

    def predict_proba(self, X):
        return np.tile([[0.5, 0.5]], (len(X), 1))


def test_paired_categories_and_rates():
    s = m.paired_summary([0.6, 0.8, 0.4, 0.2], [0.6, 0.1, 0.9, 0.1], 0.5)
    assert (s['both_alert'], s['v1_only_alert'], s['v2_only_alert'], s['neither_alert']) == (1, 1, 1, 1)
    assert s['v1_20_alert_rate'] == s['v2_27_alert_rate'] == 0.5


def test_paired_rejects_bad_scores():
    for a, b in [([0.5], [float('nan')]), ([-0.1], [0.1]), ([1.5], [0.2]), ([.2], [.1, .2])]:
        with pytest.raises(ValueError):
            m.paired_summary(a, b, 0.5)


def test_paired_rejects_bad_threshold():
    with pytest.raises(ValueError):
        m.paired_summary([0.5], [0.5], -0.01)


def test_scoring_validates_shapes_probabilities_and_classes():
    assert list(m.checked_scores(ToyModel(), np.array([[.4], [.9]]))) == [0.4, 0.9]
    with pytest.raises(ValueError):
        m.checked_scores(BadModel(), np.array([[.4]]))
    with pytest.raises(ValueError):
        m.checked_scores(ToyModel(), np.array([[np.inf]]))


def test_cohort_summary_uses_paired_same_urls():
    cohorts = {"angular": ["0.1", "0.9"], "astro": ["0.8"]}
    f20 = lambda u: {"x": float(u)}
    f27 = lambda u: {"y": 1 - float(u)}
    rows, summary = m.summarize_model_cohorts(cohorts, ToyModel(), ["x"], ToyModel(), ["y"], .5, f20, f27)
    assert len(rows) == 2 and summary["n"] == 3
    assert summary["v1_20_alerts"] == 2 and summary["v2_27_alerts"] == 1
    assert summary["training_rows_added"] == 0


def write_candidate_files(base, invalid=False, duplicate=False):
    base.mkdir(parents=True, exist_ok=True)
    for ix, (filename, cohort) in enumerate(sorted(m.SOURCES.items())):
        group_name = "pydantic" if cohort == "pydantic" else cohort
        path = base / filename
        with gzip.open(path, 'wt', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['url', 'label', 'label_status'])
            writer.writeheader()
            for i in range(15):
                url = f'https://{group_name}.example/path-{ix}-{i}'
                if duplicate and filename == 'pydantic_models_paths_unlabeled.csv.gz' and i == 0:
                    url = 'https://pydantic.example/path-4-0'
                writer.writerow({'url': url, 'label': '1' if invalid and ix == 0 and i == 0 else '', 'label_status': 'unverified'})


def norm(url):
    return (url, True, False) if url.startswith('https://') else None


def group(url):
    return 'domain:' + url.split('/')[2]


def test_candidate_file_count_and_group_validation(tmp_path, monkeypatch):
    monkeypatch.setattr(m, 'LOCAL', tmp_path)
    root = tmp_path / 'v11b'
    write_candidate_files(root)
    cohorts, counts = m.read_candidates(root, {'domain:protected.example'}, norm, group)
    assert len(cohorts) == 6 and sum(map(len, cohorts.values())) == 120
    assert counts['input_rows'] == 120 and counts['duplicate_url'] == 0


def test_candidate_missing_file_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(m, 'LOCAL', tmp_path)
    root = tmp_path / 'v11b'
    write_candidate_files(root)
    (root / 'vite_paths_unlabeled.csv.gz').unlink()
    with pytest.raises(ValueError, match='eight precise'):
        m.read_candidates(root, {'domain:protected.example'}, norm, group)


def test_candidate_labeled_row_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(m, 'LOCAL', tmp_path)
    root = tmp_path / 'v11b'
    write_candidate_files(root, invalid=True)
    with pytest.raises(ValueError, match='non-empty label'):
        m.read_candidates(root, {'domain:protected.example'}, norm, group)


def test_candidate_protected_group_refused_as_cohort(tmp_path, monkeypatch):
    monkeypatch.setattr(m, 'LOCAL', tmp_path)
    root = tmp_path / 'v11b'
    write_candidate_files(root)
    with pytest.raises(ValueError, match='Missing cohorts'):
        m.read_candidates(root, {'domain:angular.example'}, norm, group)


def test_candidate_disallows_output_path_escape(tmp_path, monkeypatch):
    monkeypatch.setattr(m, 'LOCAL', tmp_path / 'approved')
    with pytest.raises(ValueError, match='outside'):
        m.require_inside(tmp_path / 'elsewhere', m.LOCAL)


def test_no_duplicate_count_for_unique_urls(tmp_path, monkeypatch):
    monkeypatch.setattr(m, 'LOCAL', tmp_path)
    root = tmp_path / 'v11b'
    write_candidate_files(root)
    cohorts, counts = m.read_candidates(root, {'domain:protected.example'}, norm, group)
    assert counts['duplicate_url'] == 0
    assert len(cohorts['pydantic']) == 45


def test_feature_extractor_called_once_per_url():
    counter = {"a": 0, "b": 0}
    def extract_a(u):
        counter["a"] += 1
        return {"x": .3, "z": .4}
    def extract_b(u):
        counter["b"] += 1
        return {"y": .8, "w": .5}
    rows, _ = m.summarize_model_cohorts({"angular": ["one", "two"]}, ToyModel(), ["x", "z"], ToyModel(), ["y", "w"], .5, extract_a, extract_b)
    assert rows[0]["n"] == 2
    assert counter == {"a": 2, "b": 2}


def test_fit_v2_train_only_does_not_save_model(tmp_path):
    train = tmp_path / 'train.csv'
    with train.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['label', 'feat'])
        writer.writeheader()
        for i in range(1000):
            writer.writerow({'label': i % 2, 'feat': i / 1000})
    class ToyFitter:
        def fit(self, X, y):
            assert X.shape == (1000, 1)
            assert set(y) == {0, 1}
            return self
    model, n = m.fit_v2_only(train, ['feat'], {}, lambda p: ToyFitter())
    assert n == 1000 and isinstance(model, ToyFitter)
    assert list(tmp_path.iterdir()) == [train]
