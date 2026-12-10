"""Synthetic, offline, zero-network tests for the V10H URL-level evidence importer."""
import csv
import gzip
import hashlib
import importlib.util
import json
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "src" / "import_phishstats_url_evidence_v10h.py"
spec = importlib.util.spec_from_file_location("phishstats_v10h", SCRIPT)
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)
RIGHTS = "PhishStats ToS reviewed by tester for offline research; no feed redistribution"
NOW = datetime(2026, 12, 9, 12, 0, tzinfo=timezone.utc)


def norm(url):
    p = urlsplit(url)
    if p.scheme.lower() not in {"http", "https"} or not p.hostname or p.username or p.password or ":" in p.hostname:
        return None
    u = urlunsplit((p.scheme.lower(), p.netloc.lower(), p.path, p.query, ""))
    return u, bool(p.path.strip("/")), bool(p.query)


def group(url):
    host = urlsplit(url).hostname
    return ".".join(host.split(".")[-2:]) if host and "." in host else ""


def sample(tmp_path, monkeypatch):
    local = tmp_path / "ml" / "data" / "candidate_sources"
    reports = tmp_path / "ml" / "reports"
    local.mkdir(parents=True)
    reports.mkdir(parents=True)
    monkeypatch.setattr(v, "LOCAL", local)
    monkeypatch.setattr(v, "REPORTS", reports)
    source = local / "v10" / "v10d_provenance.sqlite"
    source.parent.mkdir(parents=True)
    # sqlite3.Connection.__exit__ commits but does NOT close the handle.
    # Windows refuses to delete or rename a database while it remains open.
    with closing(sqlite3.connect(source)) as db:
        db.executescript("""
          CREATE TABLE urls(url_hash TEXT PRIMARY KEY,url TEXT,group_key TEXT);
          CREATE TABLE observations(url_hash TEXT,source_id TEXT,claimed_label INTEGER);
          CREATE TABLE group_diagnostics(group_key TEXT PRIMARY KEY,status TEXT);
        """)
        for url, sid, label in (("https://bad.example.com/login", "phishtank_online_valid", 1),
                                ("https://safe.news.test/article", "cc_2026_47", None)):
            h = hashlib.sha256(url.encode()).hexdigest()
            db.execute("INSERT INTO urls VALUES(?,?,?)", (h,url,group(url)))
            db.execute("INSERT INTO observations VALUES(?,?,?)", (h,sid,label))
            db.execute("INSERT OR IGNORE INTO group_diagnostics VALUES(?,?)", (group(url),"claim"))
        db.commit()  # closing() closes; explicit commit keeps fixture changes.
    src = local / "v10h" / "phishstats_page0.json"
    src.parent.mkdir(parents=True)
    out = src.parent / "phishstats_candidates.csv.gz"
    matches = src.parent / "matches.csv"
    return source, src, out, matches, reports


def run(env, rows, **kw):
    source, src, out, matches, reports = env
    src.write_text(json.dumps(rows), encoding="utf-8")
    return v.audit(src, source, out, matches, RIGHTS, report_dir=reports,
                   grouper=group, normalizer=norm, now=NOW, **kw)


def record(url, id=1, date="2026-12-09T01:00:00Z"):
    return {"id": id, "url": url, "date": date, "score": 10}


def test_exact_url_phishing_claim(tmp_path, monkeypatch):
    env = sample(tmp_path, monkeypatch)
    overview, paths = run(env, [record("https://bad.example.com/login")])
    assert overview["exact_url"] == 1
    assert overview["training_eligible"] == 0
    assert overview["independently_verified_labels"] == 0
    with env[3].open(encoding="utf8", newline="") as f:
        row = next(csv.DictReader(f))
        assert row["existing_category"] == "phishing_claim"
    assert len(paths) == 4


def test_exact_url_unlabeled_not_benign(tmp_path, monkeypatch):
    env = sample(tmp_path, monkeypatch)
    run(env, [record("https://safe.news.test/article")])
    with env[3].open(encoding="utf8", newline="") as f:
        row = next(csv.DictReader(f))
        assert row["existing_category"] == "unlabeled"
    with gzip.open(env[2], "rt", encoding="utf8", newline="") as f:
        item = next(csv.DictReader(f))
        assert item["label_status"] == "source_provided_unverified"
        assert item["label"] == "1"


def test_hostname_and_group_and_new(tmp_path, monkeypatch):
    env = sample(tmp_path, monkeypatch)
    overview, _ = run(env, [record("https://bad.example.com/second", 10),
                            record("https://other.example.com/login", 11),
                            record("https://brand.newdomain.net/verify", 12)])
    assert overview["same_hostname_other_url"] == 1
    assert overview["same_registered_group_only"] == 1
    assert overview["new_registered_group"] == 1
    assert overview["local_matches"] == 2


def test_invalid_urls_dont_write_fake_benign(tmp_path, monkeypatch):
    env = sample(tmp_path, monkeypatch)
    overview, paths = run(env, [record("javascript:evil()"), record("https://bad.example.com/login")])
    with paths[2].open(encoding="utf8") as f:
        reasons = {r["reason"]: int(r["rows"]) for r in csv.DictReader(f)}
    assert reasons["invalid_url"] == 1
    assert overview["valid_provider_claim_urls"] == 1


def test_missing_timezone_discards_record(tmp_path, monkeypatch):
    env = sample(tmp_path, monkeypatch)
    overview, paths = run(env, [record("https://bad.example.com/login", date="2026-12-08T10:00:00"),
                            record("https://brand.newdomain.net/verify")])
    assert overview["valid_provider_claim_urls"] == 1
    with paths[2].open(encoding="utf8") as f:
        reason = {r["reason"]: int(r["rows"]) for r in csv.DictReader(f)}
    assert reason["invalid_date"] == 1


def test_future_timestamp_not_accepted(tmp_path, monkeypatch):
    assert v.parse_event_time("2027-01-01T00:00:00Z", NOW) is None


def test_naive_timestamp_not_accepted(tmp_path, monkeypatch):
    assert v.parse_event_time("2026-12-09T10:00:00", NOW) is None


def test_valid_offset_to_utc(tmp_path):
    assert v.parse_event_time("2026-12-09T10:00:00+02:00", NOW) == "2026-12-09T08:00:00+00:00"


def test_no_valid_record_no_output(tmp_path, monkeypatch):
    env = sample(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="No valid"):
        run(env, [record("invalid")])
    assert not env[2].exists() and not env[3].exists()


def test_duplicates_counted(tmp_path, monkeypatch):
    env = sample(tmp_path, monkeypatch)
    overview, paths = run(env, [record("https://bad.example.com/login", 1),
                            record("https://bad.example.com/login", 2)])
    assert overview["valid_provider_claim_urls"] == 1
    with paths[2].open(encoding="utf8") as f:
        reason = {r["reason"]: int(r["rows"]) for r in csv.DictReader(f)}
    assert reason["duplicate_source_url"] == 1


def test_no_overwrites(tmp_path, monkeypatch):
    env = sample(tmp_path, monkeypatch)
    run(env, [record("https://bad.example.com/login")])
    with pytest.raises(FileExistsError):
        run(env, [record("https://bad.example.com/login")])


def test_reject_outside_ignored_path(tmp_path, monkeypatch):
    env = sample(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="inside ignored"):
        v.audit(tmp_path / "external.json", env[0], env[2], env[3], RIGHTS,
                report_dir=env[4], grouper=group, normalizer=norm, now=NOW)


def test_bad_rights_statement():
    for rights in ("", "todo", "not reviewed", "123"):
        with pytest.raises(ValueError):
            v.validate_rights(rights)


def test_reject_json_error_object(tmp_path, monkeypatch):
    env = sample(tmp_path, monkeypatch)
    env[1].write_text('{"error":"API rate limit exceeded"}', encoding="utf8")
    with pytest.raises(ValueError, match="JSON array"):
        v.audit(env[1], env[0], env[2], env[3], RIGHTS,
                report_dir=env[4], grouper=group, normalizer=norm, now=NOW)


def test_reject_over_budget(tmp_path, monkeypatch):
    env = sample(tmp_path, monkeypatch)
    env[1].write_text(json.dumps([record("https://bad.example.com/login")]*2),encoding="utf8")
    with pytest.raises(ValueError,match="Expected 1..1"):
        v.audit(env[1], env[0], env[2], env[3], RIGHTS, report_dir=env[4],
                max_records=1, grouper=group, normalizer=norm, now=NOW)


def test_original_db_is_read_only(tmp_path, monkeypatch):
    env = sample(tmp_path, monkeypatch)
    db_sha_before = v.sha256_file(env[0])
    run(env, [record("https://bad.example.com/login")])
    assert v.sha256_file(env[0]) == db_sha_before


def test_report_no_urls_group_keys_or_rights(tmp_path, monkeypatch):
    env = sample(tmp_path, monkeypatch)
    _, paths = run(env, [record("https://bad.example.com/login")])
    for p in paths:
        data = p.read_text(encoding="utf8")
        assert "https://bad.example.com/login" not in data
        assert "bad.example.com" not in data
        assert "example.com" not in data
        assert RIGHTS not in data


def test_fixture_sqlite_is_closed_after_setup(tmp_path, monkeypatch):
    """Detect leaked fixture connections: Windows would raise WinError 32."""
    env = sample(tmp_path, monkeypatch)
    original = env[0]
    renamed = original.with_name("renamed_v10d.sqlite")
    original.rename(renamed)
    renamed.rename(original)
    assert original.is_file()


def test_missing_v10d_refused(tmp_path, monkeypatch):
    env = sample(tmp_path, monkeypatch)
    env[0].unlink()
    with pytest.raises(FileNotFoundError):
        run(env, [record("https://bad.example.com/login")])


def test_bad_schema_rejected(tmp_path, monkeypatch):
    env = sample(tmp_path, monkeypatch)
    with closing(sqlite3.connect(env[0])) as db:
        db.execute("DROP TABLE observations")
        db.commit()
    with pytest.raises(ValueError,match="schema"):
        run(env, [record("https://bad.example.com/login")])


def test_no_grouper_invalid_ip_like_hostname(tmp_path, monkeypatch):
    env = sample(tmp_path, monkeypatch)
    overview, paths = run(env, [record("https://bad.example.com/login"),
                            record("https://localhost/login")])
    assert overview["valid_provider_claim_urls"] == 1
    with paths[2].open(encoding="utf8") as f:
        reason = {r["reason"]: int(r["rows"]) for r in csv.DictReader(f)}
    assert reason["unresolved_group"] == 1


def test_collected_date_is_utc(tmp_path, monkeypatch):
    env = sample(tmp_path, monkeypatch)
    run(env, [record("https://bad.example.com/login")])
    with gzip.open(env[2],"rt",encoding="utf8") as f:
        item=next(csv.DictReader(f))
    assert item["collected_at"] == "2026-12-09"
    assert item["source_event_time"] == "2026-12-09T01:00:00+00:00"


def test_url_level_only_in_ignored_storage(tmp_path, monkeypatch):
    env = sample(tmp_path, monkeypatch)
    run(env,[record("https://bad.example.com/login")])
    assert env[2].is_relative_to(v.LOCAL)
    assert env[3].is_relative_to(v.LOCAL)
    assert not any("bad.example.com" in p.read_text(encoding="utf8") for p in env[4].iterdir())


def test_empty_json_list_rejected(tmp_path, monkeypatch):
    env = sample(tmp_path, monkeypatch)
    env[1].write_text("[]",encoding="utf8")
    with pytest.raises(ValueError,match="Expected"):
        v.audit(env[1], env[0], env[2], env[3], RIGHTS,
                report_dir=env[4], grouper=group, normalizer=norm, now=NOW)


def test_invalid_first_date_does_not_hide_valid_second(tmp_path, monkeypatch):
    env = sample(tmp_path, monkeypatch)
    overview, paths = run(env, [record("https://bad.example.com/login", 1, "2035-01-01T00:00:00Z"),
                            record("https://bad.example.com/login", 2, "2026-12-09T01:00:00Z")])
    assert overview["valid_provider_claim_urls"] == 1
    assert overview["exact_url"] == 1
    with paths[2].open(encoding="utf8") as f:
        reasons = {r["reason"]: int(r["rows"]) for r in csv.DictReader(f)}
    assert reasons["invalid_date"] == 1
    assert reasons["duplicate_source_url"] == 0
