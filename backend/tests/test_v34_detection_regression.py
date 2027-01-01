"""Deterministic tests on invented fixtures only, not the protected TEST."""
import copy
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from datetime import date as real_date

import pytest

from detection_regression import (aggregate, compare, read_bank, check_development,
                                  validate_manifest, make_report, validate_report)

@pytest.fixture(autouse=True)
def frozen_future_clock(monkeypatch):
    # Test the future admissible workflow without pretending the actual date has passed.
    import detection_regression
    monkeypatch.setattr(detection_regression,"today_utc",lambda:real_date(2027,1,18))

def digest(value):
    return hashlib.sha256(value).hexdigest()

def manifest(raw):
    return {"schema_version":1,"role":"approved-regression","bank_sha256":digest(raw),
            "rows":2,"provenance":"Synthetic fixture only","approval_ref":"test-only",
            "label_evidence":"independently adjudicated by operator",
            "observed_from":"2027-01-16","observed_through":"2027-01-17",
            "development_inventory_complete":True}

def test_reject_manifest_protected_or_incomplete():
    bank=b"url,label\nhttps://alpha.com,0\nhttps://beta.net,1\n"
    m=manifest(bank)
    assert validate_manifest(m)==m
    for changes in ({"role":"test"},{"development_inventory_complete":False},{"approval_ref":""},
                    {"bank_sha256":"4f86216eb09c3134160a32fc81a43924579d468a8bfd7c5289d59c5ac71a82ef"},
                    {"observed_from":"2027-01-15"}):
        with pytest.raises(ValueError):validate_manifest({**m,**changes})

def test_read_bank_and_development_isolation(tmp_path):
    raw=b"url,label\nhttps://alpha.com,0\nhttps://sub.beta.net/a,1\n"
    bank=tmp_path/"regression.csv";bank.write_bytes(raw)
    m=manifest(raw)
    data=read_bank(bank,m,lambda url: {"https://alpha.com":"domain:alpha.com","https://sub.beta.net/a":"domain:beta.net"}[url])
    assert len(data)==2
    dev=tmp_path/"training.csv"
    raw_dev=b"url,group_key\nhttps://example.org,domain:example.org\n"
    dev.write_bytes(raw_dev)
    check_development(dev,digest(raw_dev),1,data)
    overlap=b"url,group_key\nhttps://beta.net,domain:beta.net\n"
    dev.write_bytes(overlap)
    with pytest.raises(ValueError):check_development(dev,digest(overlap),1,data)
    with pytest.raises(ValueError):check_development(dev,digest(raw_dev),1,data)
    with pytest.raises(ValueError):check_development(dev,digest(overlap),2,[])

@pytest.mark.parametrize("body",[
    b"url,label\nhttps://alpha.com,0\nhttps://alpha.com,1\n",
    b"url,label\nhttps://alpha.com,0\nhttps://beta.net,unknown\n",
    b"url,label,source\nhttps://alpha.com,0,private\nhttps://beta.net,1,private\n",
    b"url,label\nhttps://alpha.com,0\nhttps://beta.net,0\n",
])
def test_bad_banks_fail_closed(tmp_path,body):
    p=tmp_path/"regression.csv";p.write_bytes(body)
    with pytest.raises(ValueError):read_bank(p,manifest(body),lambda url:"domain:"+url.split("//")[1])

def test_confusion_matrix_and_null_denominators():
    result=aggregate([(0,0,"root"),(0,1,"path"),(1,1,"root"),(1,0,"path")])
    assert result["overall"]["counts"]=={"tn":1,"fp":1,"tp":1,"fn":1}
    assert result["overall"]["metrics"]==dict(precision=None,recall=None,fpr=None,fnr=None)
    adequate=aggregate([(0,0,"root")]*20+[(0,1,"path")]*5+[(1,1,"path")]*20+[(1,0,"root")]*5)
    assert adequate["overall"]["metrics"]==dict(precision=.8,recall=.8,fpr=.2,fnr=.2)
    assert adequate["root"]["metrics"]["recall"] is None

def fixture_declarations():
    raw=b"url,label\nhttps://alpha.com,0\nhttps://beta.net,1\n"
    return manifest(raw)

def report(matrix):
    m=fixture_declarations();m["rows"]=len(matrix)
    return make_report(m,"0"*64,aggregate(matrix))

def test_compare_compatible_and_degradation():
    baseline=report([(0,0,"root")]*40+[(1,1,"path")]*40)
    worse=report([(0,0,"root")]*38+[(0,1,"root")]*2+[(1,1,"path")]*39+[(1,0,"path")])
    output=compare(baseline,worse)
    assert output["status"]=="comparable"
    assert output["slices"]["overall"]["fpr"]["change_pp"]==5
    assert output["slices"]["overall"]["fpr"]["degradation"] is True
    assert output["slices"]["root"]["recall"]["degradation"] is None
    changed=copy.deepcopy(worse);changed["identity"]["bank_sha256"]="1"*64
    assert compare(baseline,changed)["status"]=="incompatible"

def test_invalid_reports_fail_closed_without_echo(tmp_path):
    good=report([(0,0,"root")]*40+[(1,1,"path")]*40)
    invalid=copy.deepcopy(good);invalid["slices"]["overall"]["metrics"]["fpr"]=.5
    with pytest.raises(ValueError):validate_report(invalid)
    invalid=copy.deepcopy(good);invalid["slices"]["overall"]["counts"]["tn"]=True
    with pytest.raises(ValueError):validate_report(invalid)
    p=tmp_path/"private.json";p.write_text('{"url":"private-data"}')
    cli=Path(__file__).resolve().parents[1]/"detection_regression.py"
    proc=subprocess.run([sys.executable,"-B",str(cli),"compare",str(p),str(p)],capture_output=True,text=True,timeout=10)
    assert proc.returncode==2 and "private-data" not in proc.stdout+proc.stderr

def test_protected_filename_rejected_before_io(tmp_path):
    raw=b"url,label\nhttps://alpha.com,0\nhttps://beta.net,1\n"
    with pytest.raises(ValueError):
        read_bank(tmp_path/"test.csv",manifest(raw),lambda _: "domain:fixture.com")

def test_valid_cli_comparison_emits_only_aggregates(tmp_path):
    report_a=report([(0,0,"root")]*40+[(1,1,"path")]*40)
    path=tmp_path/"report.json"
    path.write_text(json.dumps(report_a),encoding="utf-8")
    cli=Path(__file__).resolve().parents[1]/"detection_regression.py"
    proc=subprocess.run([sys.executable,"-B",str(cli),"compare",str(path),str(path)],capture_output=True,text=True,timeout=10)
    assert proc.returncode==0
    data=json.loads(proc.stdout)
    assert data["status"]=="comparable"
    assert data["slices"]["overall"]["recall"]["change_pp"]==0
    assert "approval_ref" not in proc.stdout and "https://" not in proc.stdout

def test_protected_development_path_rejected_before_io(tmp_path):
    with pytest.raises(ValueError):
        check_development(tmp_path/"test.csv","0"*64,1,[])
