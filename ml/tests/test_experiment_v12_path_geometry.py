"""Pure unit tests for V12, with no ML project datasets or URLs on disk."""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
spec = importlib.util.spec_from_file_location("experiment_v12_path_geometry", SRC / "experiment_v12_path_geometry.py")
v12 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v12)
SOURCES = ("legitphish", "phiusiil", "phishbd", "url_phish")


def frame():
    return pd.DataFrame({
        "v2_path_length": [0., 10., 8.],
        "v2_path_depth": [0., 2., 1.],
        "v2_hostname_length": [12., 20., 15.],
        "v2_url_length": [12., 32., 25.],
        "label": [0, 1, 0],
        "sources": ["s1", "s1", "s2"],
    })


def example_reports():
    baseline = {
        "legitphish": (0.82, 0.90, 0.12),
        "phiusiil": (0.80, 0.90, 0.15),
        "phishbd": (0.72, 0.74, 0.25),
        "url_phish": (0.76, 0.93, 0.20),
    }
    rows = []
    for arm in v12.ARMS:
        for source in SOURCES:
            f1, recall, fpr = baseline[source]
            if arm == "path_geometry_30":
                fpr -= .02
            rows.append({"arm": arm, "source": source, "f1": f1, "recall": recall, "fpr": fpr})
    paths = []
    for arm in v12.ARMS:
        for source, n, fpr in (("legitphish", 149, .60), ("url_phish", 16236, .78)):
            if arm == "path_geometry_30":
                fpr -= .08
            paths.append({"configuration": arm, "evaluation_source": source, "label": 0,
                          "path_group": "nonempty", "samples": n, "metric_value": fpr})
    return pd.DataFrame(rows), pd.DataFrame(paths)


def test_derived_ratios_root_zeros():
    out = v12.derive_path_geometry(frame())
    assert all(out.loc[0, col] == 0 for col in v12.EXTRA)


def test_derived_ratios_expected():
    out = v12.derive_path_geometry(frame())
    assert out.loc[1, "v12_path_share"] == pytest.approx(10/33)
    assert out.loc[1, "v12_depth_density"] == pytest.approx(2/11)
    assert out.loc[1, "v12_path_vs_host"] == pytest.approx(10/31)


def test_derived_input_untouched():
    inp = frame()
    v12.derive_path_geometry(inp)
    assert not set(v12.EXTRA) & set(inp.columns)


def test_derivation_preserves_labels_and_order():
    f = frame()
    out = v12.derive_path_geometry(f)
    assert out["label"].tolist() == f["label"].tolist()
    assert out["sources"].tolist() == f["sources"].tolist()


def test_derived_is_bounded():
    out = v12.derive_path_geometry(frame())
    assert np.isfinite(out[list(v12.EXTRA)].to_numpy()).all()
    assert out[list(v12.EXTRA)].ge(0).all().all()
    assert out[list(v12.EXTRA)].le(1).all().all()


def test_reject_missing_columns():
    with pytest.raises(ValueError, match="Missing"):
        v12.derive_path_geometry(frame().drop(columns=["v2_path_depth"]))


def test_reject_nonfinite():
    f = frame()
    f.loc[1, "v2_path_length"] = np.inf
    with pytest.raises(ValueError, match="Invalid V2"):
        v12.derive_path_geometry(f)


def test_reject_negative():
    f = frame()
    f.loc[2, "v2_path_length"] = -1
    with pytest.raises(ValueError, match="Invalid V2"):
        v12.derive_path_geometry(f)


def test_reject_inconsistent_path_length():
    f = frame()
    f.loc[2, "v2_path_length"] = 30
    with pytest.raises(ValueError, match="Inconsistent"):
        v12.derive_path_geometry(f)


def test_gates_pass_good_candidate():
    a, b = example_reports()
    summary, verdict = v12.compare_metrics(a, b)
    assert len(summary) == 2
    assert verdict["passed_all_exploratory_gates"]
    assert summary.loc[1, "delta_macro_fpr_vs_control"] == pytest.approx(-.02)


def test_gate_blocks_loss_of_recall():
    a, b = example_reports()
    a.loc[(a.arm == "path_geometry_30") & (a.source == "phishbd"), "recall"] -= .1
    _, verdict = v12.compare_metrics(a, b)
    assert not verdict["passed_all_exploratory_gates"]
    assert not verdict["gates"]["macro_recall"]


def test_gate_blocks_insufficient_path_support():
    a, b = example_reports()
    b.loc[b.evaluation_source == "url_phish", "samples"] = 40
    with pytest.raises(ValueError, match="Insufficient"):
        v12.compare_metrics(a, b)


def test_gate_blocks_unequal_path_population():
    a, b = example_reports()
    b.loc[(b.configuration == "path_geometry_30") & (b.evaluation_source == "url_phish"), "samples"] += 5
    with pytest.raises(ValueError, match="Unequal"):
        v12.compare_metrics(a, b)


def test_reject_duplicate_source_metrics():
    a, b = example_reports()
    a = pd.concat([a, a.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicate"):
        v12.compare_metrics(a, b)


def test_write_reports_aggregate_only(tmp_path, monkeypatch):
    monkeypatch.setattr(v12, "REPORTS", tmp_path)
    a, b = example_reports()
    summary, verdict = v12.compare_metrics(a, b)
    files = v12.write_reports((a, b, summary), {"verdict": verdict}, tmp_path / "trial")
    assert len(files) == 4
    assert all(p.exists() for p in files)
    assert not any(p.name.endswith(".partial") for p in tmp_path.iterdir())


def test_write_reports_reject_row_level_data(tmp_path, monkeypatch):
    monkeypatch.setattr(v12, "REPORTS", tmp_path)
    a, b = example_reports()
    a["url"] = "https://example.test/secret"
    summary, verdict = v12.compare_metrics(a.drop(columns="url"), b)
    with pytest.raises(ValueError, match="private"):
        v12.write_reports((a, b, summary), {"verdict": verdict}, tmp_path / "trial")
    assert not list(tmp_path.iterdir())


def test_write_reports_refuses_overwrite(tmp_path, monkeypatch):
    monkeypatch.setattr(v12, "REPORTS", tmp_path)
    a, b = example_reports()
    summary, verdict = v12.compare_metrics(a, b)
    v12.write_reports((a, b, summary), {"verdict": verdict}, tmp_path / "trial")
    with pytest.raises(FileExistsError):
        v12.write_reports((a, b, summary), {"verdict": verdict}, tmp_path / "trial")
