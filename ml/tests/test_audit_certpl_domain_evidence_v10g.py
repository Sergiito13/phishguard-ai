"""Synthetic offline tests for CERT.PL V10G. No network or original data used."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import sqlite3
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "audit_certpl_domain_evidence_v10g.py"
spec = importlib.util.spec_from_file_location("audit_certpl_domain_evidence_v10g", SCRIPT)
v10g = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = v10g
spec.loader.exec_module(v10g)


def test_normalize_hostname():
    assert v10g.canonical_hostname("EXAMPLE.com.") == "example.com"
    assert v10g.canonical_hostname("münchen.de") == "xn--mnchen-3ya.de"
    for value in ("", "example", "https://bad.example", "evil.com:443", "*.example.com", "a..com", "-x.com", "x-.com", "127.0.0.1", "foo.local", "foo.com/path", "a.example.com.evil/test"):
        assert v10g.canonical_hostname(value) is None, value


def test_match_types_and_boundaries():
    hosts = {"mal.example.com", "bad.test"}
    groups = {"example.com", "bad.test"}
    assert v10g.classify_hostname("mal.example.com", "example.com", hosts, groups) == "exact_hostname"
    assert v10g.classify_hostname("child.mal.example.com", "example.com", hosts, groups) == "subdomain_of_listed_hostname"
    assert v10g.classify_hostname("other.example.com", "example.com", hosts, groups) == "same_registered_group"
    assert v10g.classify_hostname("mal.example.com.evil.org", "evil.org", hosts, groups) == "no_match"
    assert v10g.classify_hostname("bad.test", "bad.test", hosts, groups) == "exact_hostname"
    assert v10g.classify_hostname("good.org", "good.org", hosts, groups) == "no_match"


def test_load_feed(tmp_path, monkeypatch):
    monkeypatch.setattr(v10g, "LOCAL", tmp_path)
    path = tmp_path / "feed.txt"
    path.write_text("# comment\n\nBad.Test\nbad.test\nmünchen.de\nhttp://evil.test\n", encoding="utf-8")
    hosts, stats = v10g.load_feed(path)
    assert hosts == {"bad.test", "xn--mnchen-3ya.de"}
    assert stats["feed_lines"] == 6
    assert stats["duplicate_lines"] == 1
    assert stats["invalid_lines"] == 1


def test_max_feed_lines(tmp_path, monkeypatch):
    monkeypatch.setattr(v10g, "LOCAL", tmp_path)
    path = tmp_path / "f.txt"
    path.write_text("one.example\ntwo.example\n", encoding="utf-8")
    with pytest.raises(ValueError, match="bound"):
        v10g.load_feed(path, max_lines=1)


def test_empty_feed_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(v10g, "LOCAL", tmp_path)
    path = tmp_path / "f.txt"
    path.write_text("# only comments", encoding="utf-8")
    with pytest.raises(ValueError, match="no valid"):
        v10g.load_feed(path)


def _build_inputs(tmp_path, monkeypatch):
    local = tmp_path / "local"
    local.mkdir()
    reports = tmp_path / "reports"
    reports.mkdir()
    monkeypatch.setattr(v10g, "LOCAL", local)
    monkeypatch.setattr(v10g, "REPORTS", reports)
    monkeypatch.setattr(v10g, "source_group", lambda host: ".".join(host.split(".")[-2:]))
    dpath, epath = local / "d.sqlite", local / "e.sqlite"
    source_urls = [
        ("https://mal.example.com/login", "example.com", "provider_phishing_claim_review"),
        ("https://child.mal.example.com/a", "example.com", "unlabeled_review"),
        ("https://other.example.com/", "example.com", "unlabeled_review"),
        ("https://good.org/path", "good.org", "unlabeled_review"),
    ]
    with sqlite3.connect(dpath) as d:
        d.execute("CREATE TABLE urls(url_hash TEXT, url TEXT, group_key TEXT)")
        for url, group, _ in source_urls:
            digest = hashlib.sha256(url.encode()).hexdigest()
            d.execute("INSERT INTO urls VALUES(?,?,?)", (digest, url, group))
    with sqlite3.connect(epath) as e:
        e.execute("CREATE TABLE decisions(url_hash TEXT,group_key TEXT,category TEXT)")
        e.execute("CREATE TABLE audit_meta(key TEXT,value TEXT)")
        for url, group, category in source_urls:
            digest = hashlib.sha256(url.encode()).hexdigest()
            e.execute("INSERT INTO decisions VALUES(?,?,?)", (digest, group, category))
        e.execute("INSERT INTO audit_meta VALUES(?,?)", ("input_database_sha256", v10g.sha256_file(dpath)))
    feed = local / "feed.txt"
    feed.write_text("mal.example.com\n", encoding="utf-8")
    return dpath, epath, feed, local / "matches.csv", reports


def test_run_full_pilot(tmp_path, monkeypatch):
    d, e, f, output, reports = _build_inputs(tmp_path, monkeypatch)
    overview, files = v10g.analyze(f, d, e, output, reports)
    assert overview["candidate_urls"] == 4
    assert overview["exact_hostname"] == 1
    assert overview["subdomain_of_listed_hostname"] == 1
    assert overview["same_registered_group"] == 1
    assert overview["no_match"] == 1
    assert overview["independently_verified_labels"] == 0
    assert overview["training_eligible"] == 0
    with output.open(encoding="utf-8") as h:
        rows = list(csv.DictReader(h))
    assert len(rows) == 3
    assert all("url" not in row for row in rows)
    assert all(not row["candidate_hostname"].startswith("https") for row in rows)
    report_txt = "\n".join(file.read_text(encoding="utf-8") for file in files)
    assert "mal.example.com" not in report_txt
    assert "https://mal.example.com/login" not in report_txt
    assert "candidate_hostname" not in report_txt
    assert len(files) == 3
    with pytest.raises(FileExistsError):
        v10g.analyze(f, d, e, output, reports)


def test_input_alignment_failure(tmp_path, monkeypatch):
    d, e, f, output, reports = _build_inputs(tmp_path, monkeypatch)
    with sqlite3.connect(e) as con:
        con.execute("UPDATE audit_meta SET value='incorrect'")
    with pytest.raises(ValueError, match="does not correspond"):
        v10g.analyze(f, d, e, output, reports)
    assert not output.exists()


def test_group_mismatch_failure(tmp_path, monkeypatch):
    d, e, f, output, reports = _build_inputs(tmp_path, monkeypatch)
    with sqlite3.connect(d) as con:
        con.execute("UPDATE urls SET group_key='different.test' WHERE url LIKE 'https://good.org/%'")
    with sqlite3.connect(e) as con:
        con.execute("UPDATE audit_meta SET value=?", (v10g.sha256_file(d),))
    with pytest.raises(ValueError, match="inconsistent"):
        v10g.analyze(f, d, e, output, reports)
    assert not output.exists()


def test_local_path_enforcement(tmp_path, monkeypatch):
    d, e, f, output, reports = _build_inputs(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="inside"):
        v10g.analyze(tmp_path / "outside.txt", d, e, output, reports)
    with pytest.raises(ValueError, match="inside"):
        v10g.analyze(f, d, e, tmp_path / "outside.csv", reports)


def test_no_match_does_not_imply_benign(tmp_path, monkeypatch):
    d, e, f, output, reports = _build_inputs(tmp_path, monkeypatch)
    _, files = v10g.analyze(f, d, e, output, reports)
    manifest = json.loads(files[-1].read_text(encoding="utf-8"))
    assert manifest["no_benign_inference_from_nonmatch"] is True
    assert manifest["no_training_promotion"] is True
    assert manifest["no_network_access"] is True
    assert manifest["no_train_validation_test_reads"] is True


def test_unmatchable_hostname_does_not_abort_or_count_as_no_match(tmp_path, monkeypatch):
    """V10D accepts some URL hostnames the strict CERT.PL feed parser excludes."""
    d, e, f, output, reports = _build_inputs(tmp_path, monkeypatch)
    invalid_url = "https://under_score.example/path"
    digest = hashlib.sha256(invalid_url.encode()).hexdigest()
    with sqlite3.connect(d) as db:
        db.execute("INSERT INTO urls VALUES(?,?,?)", (digest, invalid_url, "under_score.example"))
    with sqlite3.connect(e) as db:
        db.execute("INSERT INTO decisions VALUES(?,?,?)", (digest, "under_score.example", "unlabeled_review"))
        db.execute("UPDATE audit_meta SET value=? WHERE key='input_database_sha256'", (v10g.sha256_file(d),))
    overview, paths = v10g.analyze(f, d, e, output, reports)
    assert overview["candidate_urls"] == 5
    assert overview["unmatchable_hostname"] == 1
    assert overview["no_match"] == 1  # only genuinely comparable good.org
    assert overview["review_rows_local_only"] == 3
    with output.open(encoding="utf-8") as handle:
        matches = list(csv.DictReader(handle))
    assert not any(row["url_hash"] == digest for row in matches)
    categories = list(csv.DictReader(paths[1].open(encoding="utf-8")))
    assert any(int(row["unmatchable_hostname"]) == 1 for row in categories)
    manifest = json.loads(paths[-1].read_text(encoding="utf-8"))
    assert manifest["unmatchable_candidates_never_treated_as_feed_nonmatches"] is True
    reports_blob = "".join(path.read_text(encoding="utf-8") for path in paths)
    assert "under_score.example" not in reports_blob
    assert digest not in reports_blob


def test_multiple_unmatchable_candidates_all_counted_as_quality_exceptions(tmp_path, monkeypatch):
    d, e, f, output, reports = _build_inputs(tmp_path, monkeypatch)
    bad_urls = ["https://under_score.example/path", "https://127.0.0.1/x", "https://localdomain/x"]
    for i, url in enumerate(bad_urls):
        digest = hashlib.sha256(url.encode()).hexdigest()
        group = f"unsupported{i}.test"
        with sqlite3.connect(d) as db:
            db.execute("INSERT INTO urls VALUES(?,?,?)", (digest, url, group))
        with sqlite3.connect(e) as db:
            db.execute("INSERT INTO decisions VALUES(?,?,?)", (digest, group, "unlabeled_review"))
    with sqlite3.connect(e) as db:
        db.execute("UPDATE audit_meta SET value=? WHERE key='input_database_sha256'", (v10g.sha256_file(d),))
    overview, _ = v10g.analyze(f, d, e, output, reports)
    assert overview["candidate_urls"] == 7
    assert overview["unmatchable_hostname"] == 3
    assert overview["no_match"] == 1
    assert overview["review_rows_local_only"] == 3


def test_invalid_category_or_inconsistent_hash_remains_fatal(tmp_path, monkeypatch):
    d, e, f, output, reports = _build_inputs(tmp_path, monkeypatch)
    with sqlite3.connect(e) as db:
        db.execute("UPDATE decisions SET category='unknown' WHERE category='unlabeled_review'")
    with pytest.raises(ValueError, match="Unexpected V10E review category"):
        v10g.analyze(f, d, e, output, reports)
    assert not output.exists()
