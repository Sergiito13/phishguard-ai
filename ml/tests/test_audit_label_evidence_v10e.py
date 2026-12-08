"""Synthetic offline tests for conservative V10E label-evidence triage."""
import csv
import importlib.util
import json
import sqlite3
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[1] / "src" / "audit_label_evidence_v10e.py"
spec = importlib.util.spec_from_file_location("audit_label_evidence_v10e", MODULE)
v10e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v10e)


def _rows(records):
    groups = {}
    for url_hash, url, grp, source, label, status, event_time in records:
        f = groups.setdefault(grp, {"p": 0, "b": 0, "u": 0, "urls": set(), "sources": set()})
        f["urls"].add(url_hash)
        f["sources"].add(source)
        f["p"] |= label == 1
        f["b"] |= label == 0
        f["u"] |= label is None
    return groups


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    ml = tmp_path / "ml"
    local = ml / "data" / "candidate_sources"
    reports = ml / "reports"
    (local / "v10").mkdir(parents=True)
    reports.mkdir(parents=True)
    monkeypatch.setattr(v10e, "LOCAL_DATA", local)
    monkeypatch.setattr(v10e, "REPORTS", reports)
    return local, reports


def build_source(sandbox, records=None):
    local, _ = sandbox
    path = local / "v10" / "v10d_provenance.sqlite"
    if records is None:
        records = [
            ("h1", "https://bad.example/login?secret=TOPSECRET", "domain:bad.example", "phishtank_online_valid", 1, "source_claimed_verified", "2026-11-15T10:00:00+00:00"),
            ("h2", "https://new.example/docs/intro", "domain:new.example", "cc_2026_47", None, "unverified", "2026-11-16T10:00:00+00:00"),
            ("h3", "https://new.example/docs/next", "domain:new.example", "cc_2026_47", None, "unverified", "2026-11-16T11:00:00+00:00"),
        ]
    groups = _rows(records)
    with sqlite3.connect(path) as db:
        db.executescript("""
        CREATE TABLE urls(url_hash TEXT PRIMARY KEY,url TEXT,group_key TEXT,has_path INTEGER,has_query INTEGER);
        CREATE TABLE observations(observation_hash TEXT PRIMARY KEY,url_hash TEXT,source_id TEXT,source_reference TEXT,rights_declaration TEXT,collected_at TEXT,source_event_time TEXT,claimed_label INTEGER,label_status TEXT);
        CREATE TABLE group_diagnostics(group_key TEXT PRIMARY KEY,url_count INTEGER,distinct_sources INTEGER,has_phishing_claim INTEGER,has_benign_claim INTEGER,has_unlabeled INTEGER,status TEXT);
        """)
        for i, (url_hash, url, grp, source, label, status, event_time) in enumerate(records):
            db.execute("INSERT OR IGNORE INTO urls VALUES(?,?,?,?,?)",
                       (url_hash, url, grp, int("/" in url.partition("//")[2]), int("?" in url)))
            db.execute("INSERT INTO observations VALUES(?,?,?,?,?,?,?,?,?)",
                       (f"obs{i}", url_hash, source, "https://example.test/rights", "source provided", "2026-12-07", event_time, label, status))
        for grp, f in groups.items():
            status = "conflicting_label_claims" if f["p"] and f["b"] else "phishing_claim_only" if f["p"] else "benign_claim_only" if f["b"] else "unlabeled_only"
            db.execute("INSERT INTO group_diagnostics VALUES(?,?,?,?,?,?,?)",
                       (grp, len(f["urls"]), len(f["sources"]), int(f["p"]), int(f["b"]), int(f["u"]), status))
    return path


def inspect_decisions(out):
    with sqlite3.connect(out) as db:
        return {row[0]: row[1:] for row in db.execute("SELECT url_hash,category,training_eligible,independently_verified FROM decisions")}


def call(sandbox, input_path=None, **kwargs):
    local, reports = sandbox
    input_path = input_path or build_source(sandbox)
    out = local / "v10" / "v10e_label_evidence.sqlite"
    result, files, count = v10e.audit(input_path, out, reports, **kwargs)
    return result, files, count, out


def test_counts_and_no_label_promotion(sandbox):
    metrics, _, _, out = call(sandbox)
    assert metrics["candidate_urls"] == 3
    assert metrics["candidate_groups"] == 2
    assert metrics["unlabeled_review"] == 2
    assert metrics["provider_phishing_claim_review"] == 1
    assert metrics["train_rows_added"] == metrics["training_eligible"] == 0
    assert all(x[1:] == (0, 0) for x in inspect_decisions(out).values())


def test_provider_claim_is_not_verified(sandbox):
    metrics, files, _, _ = call(sandbox)
    assert metrics["independently_verified_labels"] == 0
    manifest = json.loads(files[-1].read_text())
    assert manifest["independent_verification_performed"] is False
    assert manifest["any_train_eligible"] is False


def test_unlabeled_commoncrawl_never_benign(sandbox):
    _, _, _, out = call(sandbox)
    d = inspect_decisions(out)
    assert d["h2"][0] == "unlabeled_review"


def test_phishing_claim_shared_group_blocks_unlabeled(sandbox):
    rows = [
        ("a", "https://shared.example/attack", "domain:shared.example", "phishtank_online_valid", 1, "source_claimed_verified", "2026-11-15T10:00:00+00:00"),
        ("b", "https://shared.example/blog", "domain:shared.example", "cc_2026_47", None, "unverified", "2026-11-16T10:00:00+00:00"),
    ]
    src = build_source(sandbox, rows)
    _, _, _, out = call(sandbox, src)
    assert inspect_decisions(out)["b"][0] == "unlabeled_in_phishing_claim_group"


def test_conflicting_group_quarantined(sandbox):
    rows = [
        ("a", "https://shared.example/attack", "domain:shared.example", "phishtank_online_valid", 1, "source_claimed_verified", "2026-11-15T10:00:00+00:00"),
        ("b", "https://shared.example/blog", "domain:shared.example", "some_source", 0, "source_provided_unverified", "2026-11-16T10:00:00+00:00"),
        ("c", "https://shared.example/other", "domain:shared.example", "cc_2026_47", None, "unverified", "2026-11-16T10:00:00+00:00"),
    ]
    src = build_source(sandbox, rows)
    metrics, _, _, out = call(sandbox, src)
    assert metrics["conflicting_claims_quarantine"] == 3
    assert {v[0] for v in inspect_decisions(out).values()} == {"conflicting_claims_quarantine"}


def test_other_source_phishing_is_claim_only(sandbox):
    rows = [("a", "https://a.example/attack", "domain:a.example", "new_feed", 1, "source_claimed_verified", "2026-11-15T10:00:00+00:00")]
    src = build_source(sandbox, rows)
    _, _, _, out = call(sandbox, src)
    assert inspect_decisions(out)["a"][0] == "other_phishing_claim_review"


def test_benign_claim_remains_review(sandbox):
    rows = [("a", "https://a.example/blog", "domain:a.example", "benign_feed", 0, "source_claimed_verified", "2026-11-15T10:00:00+00:00")]
    src = build_source(sandbox, rows)
    _, _, _, out = call(sandbox, src)
    assert inspect_decisions(out)["a"][0] == "benign_claim_review"


def test_same_url_conflicting_claim_quarantine(sandbox):
    rows = [
        ("a", "https://a.example/x", "domain:a.example", "bad_feed", 1, "unverified", "2026-11-15T10:00:00+00:00"),
        ("a", "https://a.example/x", "domain:a.example", "good_feed", 0, "unverified", "2026-11-16T10:00:00+00:00"),
    ]
    src = build_source(sandbox, rows)
    metrics, _, _, _ = call(sandbox, src)
    assert metrics["conflicting_claims_quarantine"] == 1
    assert metrics["provenance_observations"] == 2


def test_event_range_and_source_counts(sandbox):
    records = [
        ("a", "https://a.example/x", "domain:a.example", "cc_2026_47", None, "unverified", "2026-11-16T10:00:00+00:00"),
        ("a", "https://a.example/x", "domain:a.example", "cc_second", None, "unverified", "2026-11-18T10:00:00+00:00"),
    ]
    src = build_source(sandbox, records)
    _, files, _, out = call(sandbox, src)
    with sqlite3.connect(out) as db:
        rec = db.execute("SELECT observation_count,distinct_source_count,first_source_event_time,last_source_event_time FROM decisions WHERE url_hash='a'").fetchone()
    assert rec == (2, 2, "2026-11-16T10:00:00+00:00", "2026-11-18T10:00:00+00:00")
    by_source = list(csv.DictReader(files[1].open(encoding="utf-8")))
    assert len(by_source) == 2
    assert all(int(x["unlabeled_observations"]) == 1 for x in by_source)


def test_reports_no_sensitive_urls_or_group_keys(sandbox):
    _, files, _, out = call(sandbox)
    for p in files:
        content = p.read_text(encoding="utf-8")
        assert "TOPSECRET" not in content
        assert "https://bad.example" not in content
        assert "domain:bad.example" not in content
        assert "url_hash" not in content
    with sqlite3.connect(out) as db:
        assert "url" not in [r[1] for r in db.execute("PRAGMA table_info(decisions)")]


def test_source_database_remains_unchanged(sandbox):
    original = build_source(sandbox)
    before = v10e.sha256_file(original)
    call(sandbox, original)
    assert v10e.sha256_file(original) == before


def test_export_review_queue_is_opt_in(sandbox):
    src = build_source(sandbox)
    out = sandbox[0] / "v10e" / "review.csv"
    _, files, count, _ = call(sandbox, src, review_csv=out)
    assert count == 1  # 2 candidate URLs, 1 per domain group
    assert out.exists()
    records = list(csv.DictReader(out.open(encoding="utf-8")))
    assert records[0]["review_status"] == "unreviewed"
    assert records[0]["reviewer_label"] == ""
    assert records[0]["url"].startswith("https://new.example/")
    assert "https://new.example/" not in files[0].read_text(encoding="utf-8")


def test_export_selected_phishing_claim(sandbox):
    src = build_source(sandbox)
    out = sandbox[0] / "v10e" / "phishing_review.csv"
    _, _, count, _ = call(sandbox, src, review_csv=out, review_category="provider_phishing_claim_review")
    assert count == 1
    assert "bad.example" in out.read_text()


def test_unlabeled_review_queue_excludes_phishing_group(sandbox):
    rows = [
        ("a", "https://bad.example/login", "domain:bad.example", "phishtank_online_valid", 1, "source_claimed_verified", "2026-11-15T10:00:00+00:00"),
        ("b", "https://bad.example/docs", "domain:bad.example", "cc_2026_47", None, "unverified", "2026-11-16T10:00:00+00:00"),
    ]
    src = build_source(sandbox, rows)
    out = sandbox[0] / "v10e" / "review.csv"
    _, _, count, _ = call(sandbox, src, review_csv=out)
    assert count == 0
    assert list(csv.DictReader(out.open(encoding="utf-8"))) == []


def test_export_review_limit(sandbox):
    rows = [(f"h{i}", f"https://site{i}.example/test", f"domain:site{i}.example", "cc_2026_47", None, "unverified", "2026-11-16T10:00:00+00:00") for i in range(10)]
    src = build_source(sandbox, rows)
    out = sandbox[0] / "v10e" / "review.csv"
    _, _, count, _ = call(sandbox, src, review_csv=out, review_limit=3)
    assert count == 3


def test_rejects_output_overwrite(sandbox):
    src = build_source(sandbox)
    call(sandbox, src)
    with pytest.raises(FileExistsError):
        call(sandbox, src)


def test_rejects_existing_reports_different_output(sandbox):
    src = build_source(sandbox)
    call(sandbox, src)
    local, reports = sandbox
    with pytest.raises(FileExistsError, match="Reports"):
        v10e.audit(src, local / "v10" / "second.sqlite", reports)


def test_rejects_missing_db(sandbox):
    with pytest.raises(FileNotFoundError):
        v10e.audit(sandbox[0] / "v10" / "missing.sqlite", sandbox[0] / "v10" / "out.sqlite", sandbox[1])


def test_rejects_input_outside_ignored_local(sandbox, tmp_path):
    with pytest.raises(ValueError, match="inside"):
        v10e.audit(tmp_path / "source.sqlite", sandbox[0] / "v10" / "out.sqlite", sandbox[1])


def test_rejects_output_outside_ignored_local(sandbox, tmp_path):
    src = build_source(sandbox)
    with pytest.raises(ValueError, match="inside"):
        v10e.audit(src, tmp_path / "out.sqlite", sandbox[1])


def test_rejects_review_output_outside_ignored_local(sandbox, tmp_path):
    src = build_source(sandbox)
    with pytest.raises(ValueError, match="inside"):
        v10e.audit(src, sandbox[0] / "v10" / "out.sqlite", sandbox[1], review_csv=tmp_path / "queue.csv")


def test_rejects_bad_schema_without_partial_db(sandbox):
    src = sandbox[0] / "v10" / "broken.sqlite"
    with sqlite3.connect(src) as db:
        db.execute("CREATE TABLE observations(foo TEXT)")
    out = sandbox[0] / "v10" / "out.sqlite"
    with pytest.raises(ValueError, match="schema mismatch"):
        v10e.audit(src, out, sandbox[1])
    assert not out.exists() and not Path(str(out) + ".partial").exists()


def test_rejects_empty_source_without_partial_db(sandbox):
    src = build_source(sandbox, [])
    out = sandbox[0] / "v10" / "out.sqlite"
    with pytest.raises(ValueError, match="no candidates"):
        v10e.audit(src, out, sandbox[1])
    assert not out.exists() and not Path(str(out) + ".partial").exists()


def test_rejects_dangling_candidate(sandbox):
    src = build_source(sandbox)
    with sqlite3.connect(src) as db:
        db.execute("INSERT INTO urls VALUES('dangling','https://dangling.example/a','domain:dangling.example',1,0)")
    out = sandbox[0] / "v10" / "out.sqlite"
    with pytest.raises(ValueError, match="without provenance"):
        v10e.audit(src, out, sandbox[1])


def test_rejects_quarantine_review_request(sandbox):
    src = build_source(sandbox)
    with pytest.raises(ValueError, match="Invalid review"):
        v10e.audit(src, sandbox[0] / "v10" / "out.sqlite", sandbox[1],
                   review_csv=sandbox[0] / "v10e" / "x.csv", review_category="conflicting_claims_quarantine")


def test_rejects_unsafe_review_limit(sandbox):
    src = build_source(sandbox)
    with pytest.raises(ValueError, match="Invalid review"):
        v10e.audit(src, sandbox[0] / "v10" / "out.sqlite", sandbox[1],
                   review_csv=sandbox[0] / "v10e" / "x.csv", review_limit=1000000)


def test_review_queue_not_automatically_exported(sandbox):
    src = build_source(sandbox)
    _, _, _, _ = call(sandbox, src)
    assert not (sandbox[0] / "v10e" / "unlabeled_review_queue.csv").exists()


def test_rejects_non_csv_review_queue(sandbox):
    src = build_source(sandbox)
    with pytest.raises(ValueError, match="Review queue output must be CSV"):
        call(sandbox, src, review_csv=sandbox[0] / "v10e" / "out.txt")


def test_export_only_after_initial_audit(sandbox):
    src = build_source(sandbox)
    _, _, _, out = call(sandbox, src)
    queue = sandbox[0] / "v10e" / "later.csv"
    n = v10e.export_existing(src, out, queue, review_limit=1)
    assert n == 1
    assert len(list(csv.DictReader(queue.open(encoding="utf-8")))) == 1


def test_export_only_rejects_mismatched_source(sandbox):
    src = build_source(sandbox)
    _, _, _, out = call(sandbox, src)
    with sqlite3.connect(src) as db:
        db.execute("UPDATE urls SET url='https://changed.example/test' WHERE url_hash='h2'")
    queue = sandbox[0] / "v10e" / "later.csv"
    with pytest.raises(ValueError, match="does not match"):
        v10e.export_existing(src, out, queue)
    assert not queue.exists()


def test_export_only_never_overwrites_existing_queue(sandbox):
    src = build_source(sandbox)
    _, _, _, out = call(sandbox, src)
    queue = sandbox[0] / "v10e" / "later.csv"
    queue.parent.mkdir(parents=True)
    queue.write_text("existing")
    with pytest.raises(FileExistsError):
        v10e.export_existing(src, out, queue)
    assert queue.read_text() == "existing"
