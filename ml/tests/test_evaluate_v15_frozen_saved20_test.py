"""Pure synthetic regression tests; never reads or opens real TEST."""
import importlib.util
from pathlib import Path
import numpy as np
import pytest

spec = importlib.util.spec_from_file_location('v15',Path(__file__).resolve().parents[1]/'src/evaluate_v15_frozen_saved20_test.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


def test_isolation_valid():
    m.check_isolation({'a'},{'b'},{'c'},{'d'})


def test_isolation_rejects_overlap():
    with pytest.raises(ValueError,match='leakage'):
        m.check_isolation({'a'},{'b'},{'a'},{'d'})


def test_isolation_rejects_empty():
    with pytest.raises(ValueError):
        m.check_isolation(set(),{'b'},{'c'},{'d'})


def test_isolation_rejects_candidate_test_overlap():
    with pytest.raises(ValueError):
        m.check_isolation({'a'},{'b'},{'c'},{'c'})


def test_metrics_confusion_and_path_support():
    y = [0]*100+[1]*100
    p = [.8]*25+[.1]*75+[.9]*80+[.1]*20
    paths = [10]*200
    r=m.checked_metrics(y,p,paths)
    assert (r['tp'],r['tn'],r['fp'],r['fn'])==(80,75,25,20)
    assert r['fpr']==.25 and r['recall']==.8 and r['benign_path_fpr']==.25


def test_metrics_no_benign_path():
    r=m.checked_metrics([0,1],[.3,.7],[0,0])
    assert r['benign_path_fpr'] is None


@pytest.mark.parametrize('bad',[[.5,float('nan')],[-.1,.2],[1.01,.2]])
def test_metrics_bad_score(bad):
    with pytest.raises(ValueError):
        m.checked_metrics([0,1],bad,[0,1])


def test_metrics_rejects_missing_class():
    with pytest.raises(ValueError):
        m.checked_metrics([1,1],[.5,.9],[0,1])


def test_by_source_returns_five_rows():
    # All four cohorts have both classes; repeated groups are not assumed disjoint
    y=[0,1]*4
    p=[.1,.9]*4
    rows=m.by_source_rows(y,p,[0]*8,[s for s in m.SOURCES for _ in range(2)])
    assert len(rows)==5 and all(r['f1']==1 for r in rows)
    summary,gates=m.summary_and_gates(rows)
    assert summary['macro_f1']==1 and gates['overall_benign_path_fpr_max'] is False


def test_by_source_rejects_unknown_source():
    with pytest.raises(ValueError):
        m.by_source_rows([0,1],[.1,.9],[0,0],['unknown','unknown'])


def test_by_source_rejects_duplicate_membership():
    with pytest.raises(ValueError):
        m.by_source_rows([0,1],[.1,.9],[0,0],['phishbd|phishbd','phishbd'])


def test_summary_rejects_incomplete_grid():
    with pytest.raises(ValueError):
        m.summary_and_gates([{'source':'overall'}])


def test_preflight_does_not_read_test(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'REPORTS',tmp_path/'reports')
    monkeypatch.setattr(m,'LOCK',tmp_path/'marker.json')
    paths=[]
    for name in ['train','validation','test','candidate','model']:
        path=tmp_path/name
        path.write_bytes(b'unknown and deliberately non-CSV')
        paths.append(path)
    for key,path in zip(['TRAIN','VALIDATION','TEST','V13_LOCAL','MODEL'],paths):
        monkeypatch.setattr(m,key,path)
    m.preflight()  # Only checks file existence and stat, never parses file


def test_preflight_rejects_existing_mark(tmp_path,monkeypatch):
    monkeypatch.setattr(m,'REPORTS',tmp_path/'reports')
    monkeypatch.setattr(m,'LOCK',tmp_path/'marker.json')
    (tmp_path/'marker.json').write_text('{}')
    with pytest.raises(FileExistsError):
        m.ensure_not_started()
