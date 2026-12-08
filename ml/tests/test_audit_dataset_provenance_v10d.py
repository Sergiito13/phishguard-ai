"""Synthetic, offline V10D regression suite. Never visits any URL or reads splits."""

from __future__ import annotations

import csv
import gzip
import importlib
import json
import sqlite3
import sys
from pathlib import Path
from urllib.parse import urlsplit

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))
v10d = importlib.import_module("audit_dataset_provenance_v10d")

COLUMNS = ["url", "source_id", "source_reference", "license", "collected_at",
           "label", "label_status", "source_event_time"]
RIGHTS = "Research rights reviewed and documented; no redistribution"
TIMESTAMP = "2025-11-15T12:23:20+00:00"


def row(url="https://fresh.test/a", *, source_id="phishtank_online_valid", label="1", **changes):
    value = {
        "url": url, "source_id": source_id,
        "source_reference": "https://phishtank.org/developer_info.php" if source_id == "phishtank_online_valid" else "https://commoncrawl.org/url-index",
        "license": RIGHTS, "collected_at": "2025-11-17", "label": label,
        "label_status": "source_claimed_verified" if label else "unverified",
        "source_event_time": TIMESTAMP,
    }
    value.update(changes)
    return value


def cc(url="https://other.test/path", **kwargs):
    return row(url, source_id="cc_2025_47", label="", **kwargs)


def write(path, records, *, headers=COLUMNS):
    path.parent.mkdir(parents=True, exist_ok=True)
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=headers)
        writer.writeheader()
        for item in records:
            writer.writerow(item)


def group(url):
    host = urlsplit(url).hostname
    return "domain:" + ".".join(host.split(".")[-2:])


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    root = tmp_path / "ml"
    local = root / "data" / "candidate_sources"
    local.mkdir(parents=True)
    reports = root / "reports"
    reports.mkdir(parents=True)
    inventory = root / "data" / "processed" / "domain_groups.csv"
    inventory.parent.mkdir(parents=True)
    inventory.write_text("group_key,label,url\ndomain:old.test,1,https://SECRET.invalid/path\n", encoding="utf-8")
    monkeypatch.setattr(v10d, "LOCAL_DATA", local)
    monkeypatch.setattr(v10d, "DEFAULT_REPORTS", reports)
    return local, reports, inventory


def run(sandbox, *record_sets, max_rows=None, output="result.sqlite"):
    local, reports, inventory = sandbox
    sources = []
    for i, records in enumerate(record_sets):
        path = local / (f"feed{i}.csv.gz" if i % 2 else f"feed{i}.csv")
        write(path, records)
        sources.append(path)
    db_path = local / "v10" / output
    stats, files = v10d.audit(sources, inventory, db_path, reports, grouper=group, max_rows=max_rows)
    return stats, files, db_path, sources


def get_all(db_path, sql):
    with sqlite3.connect(db_path) as db:
        return db.execute(sql).fetchall()


def test_two_source_disjoint_counts(sandbox):
    stats, files, db, _ = run(sandbox, [row()], [cc()])
    assert stats["input_rows"] == 2
    assert stats["unique_urls"] == 2
    assert stats["distinct_new_domain_groups"] == 2
    assert stats["provenance_observations"] == 2
    assert stats["cross_source_shared_urls"] == 0
    assert stats["cross_source_shared_groups"] == 0
    assert stats["train_rows_added"] == stats["independently_verified_labels"] == 0
    assert len(files) == 5


def test_cross_source_same_url_keeps_both_observations(sandbox):
    url = "https://fresh.test/login"
    stats, _, db, _ = run(sandbox, [row(url)], [cc(url)])
    assert stats["unique_urls"] == 1
    assert stats["cross_source_shared_urls"] == 1
    assert stats["cross_source_shared_groups"] == 1
    assert stats["provenance_observations"] == 2
    assert stats["groups_with_both_phishing_and_unlabeled"] == 1
    assert get_all(db, "SELECT status FROM group_diagnostics") == [("phishing_claim_and_unlabeled",)]


def test_groups_overlap_without_exact_url(sandbox):
    stats, _, _, _ = run(sandbox, [row("https://fresh.test/login")], [cc("https://www.fresh.test/docs")])
    assert stats["cross_source_shared_urls"] == 0
    assert stats["cross_source_shared_groups"] == 1
    assert stats["groups_with_both_phishing_and_unlabeled"] == 1


def test_url_claim_conflict_is_preserved_and_quarantined(sandbox):
    url = "https://fresh.test/login"
    stats, _, db, _ = run(sandbox, [row(url)], [row(url, source_id="another_source", label="0")])
    assert stats["urls_with_conflicting_label_claims"] == 1
    assert stats["groups_with_conflicting_label_claims"] == 1
    assert get_all(db, "SELECT status FROM group_diagnostics") == [("conflicting_label_claims",)]
    assert get_all(db, "SELECT claimed_label FROM observations ORDER BY claimed_label") == [(0,), (1,)]


def test_group_conflict_different_urls(sandbox):
    stats, _, _, _ = run(sandbox, [row("https://fresh.test/a")],
                         [row("https://fresh.test/b", source_id="other_source", label="0")])
    assert stats["urls_with_conflicting_label_claims"] == 0
    assert stats["groups_with_conflicting_label_claims"] == 1


def test_unlabeled_commoncrawl_never_benign(sandbox):
    stats, _, db, _ = run(sandbox, [cc()])
    assert stats["groups_with_unlabeled"] == 1
    assert get_all(db, "SELECT claimed_label,label_status FROM observations") == [(None, "unverified")]
    assert get_all(db, "SELECT status FROM group_diagnostics") == [("unlabeled_only",)]


def test_retains_original_utc_event_times_and_provenance(sandbox):
    values = row(source_event_time="2025-11-15T15:23:20+03:00")
    _, _, db, _ = run(sandbox, [values])
    fields = get_all(db, """
        SELECT source_event_time, collected_at, source_id, source_reference,
               rights_declaration,claimed_label,label_status FROM observations
    """)[0]
    assert fields[0] == TIMESTAMP
    assert fields[1] == "2025-11-17"
    assert fields[2] == "phishtank_online_valid"
    assert fields[3] == "https://phishtank.org/developer_info.php"
    assert fields[4] == RIGHTS
    assert fields[5:] == (1, "source_claimed_verified")


@pytest.mark.parametrize("ts", ["", "2025-11-15", "2025-11-15T11:00:00", "2099-01-01T10:00:00+00:00",
                                "2025-11-18T00:00:00+00:00", "not-a-date", "1988-01-01T00:00:00Z"])
def test_rejects_bad_event_time(sandbox, ts):
    stats, _, db, _ = run(sandbox, [row(source_event_time=ts), cc()])
    assert stats["unique_urls"] == 1
    assert stats["provenance_observations"] == 1


def test_excludes_original_group_using_only_group_key(sandbox):
    stats, files, db, _ = run(sandbox, [row("https://www.old.test/phishing"), cc()])
    assert stats["unique_urls"] == 1
    assert stats["excluded_original_domain_rows"] == 1
    for p in files:
        content = p.read_text(encoding="utf-8")
        assert "SECRET.invalid" not in content
        assert "www.old.test" not in content


def test_duplicate_observation_deduplicated(sandbox):
    stats, files, _, _ = run(sandbox, [row(), row()])
    assert stats["input_rows"] == 2
    assert stats["unique_urls"] == 1
    assert stats["provenance_observations"] == 1
    assert "duplicate_observation,1" in next(p for p in files if "reasons" in p.name).read_text()


def test_distinct_event_observations_retained(sandbox):
    stats, _, _, _ = run(sandbox, [row(), row(source_event_time="2025-11-16T00:00:00Z")])
    assert stats["unique_urls"] == 1
    assert stats["provenance_observations"] == 2


def test_query_and_path_flags(sandbox):
    stats, _, _, _ = run(sandbox, [row("https://fresh.test/a?token=SECRET123")])
    assert stats["urls_with_paths"] == 1
    assert stats["urls_with_queries"] == 1


def test_no_url_or_license_in_reports(sandbox):
    private = "https://fresh.test/login?token=SECRET123"
    _, files, _, _ = run(sandbox, [row(private)])
    for path in files:
        content = path.read_text(encoding="utf-8")
        assert private not in content
        assert "SECRET123" not in content
        assert "fresh.test" not in content
        assert RIGHTS not in content
        assert "https://phishtank.org/developer_info.php" not in content
    manifest = json.loads(next(p for p in files if p.suffix == ".json").read_text())
    assert manifest["no_urls_or_domain_keys_in_aggregate_reports"] is True
    assert manifest["all_labels_are_source_claims"] is True


def test_refuses_to_overwrite_and_keeps_db(sandbox):
    _, _, db, sources = run(sandbox, [row()])
    local, reports, inv = sandbox
    before = db.read_bytes()
    with pytest.raises(FileExistsError):
        v10d.audit(sources, inv, db, reports, grouper=group)
    assert db.read_bytes() == before


def test_rejects_unignored_input_path(sandbox, tmp_path):
    local, reports, inv = sandbox
    outside = tmp_path / "outside.csv"
    write(outside, [row()])
    with pytest.raises(ValueError, match="inside"):
        v10d.audit([outside], inv, local / "v10" / "new.sqlite", reports, grouper=group)


def test_rejects_unignored_output_path(sandbox, tmp_path):
    local, reports, inv = sandbox
    p = local / "feed.csv"
    write(p, [row()])
    with pytest.raises(ValueError, match="inside"):
        v10d.audit([p], inv, tmp_path / "out.sqlite", reports, grouper=group)


def test_rejects_duplicate_source_file(sandbox):
    local, reports, inv = sandbox
    p = local / "feed.csv"
    write(p, [row()])
    with pytest.raises(ValueError, match="Duplicate input"):
        v10d.audit([p, p], inv, local / "v10" / "out.sqlite", reports, grouper=group)


def test_rejects_invalid_report_location(sandbox, tmp_path):
    local, _, inv = sandbox
    p = local / "feed.csv"
    write(p, [row()])
    with pytest.raises(ValueError, match="Reports must remain"):
        v10d.audit([p], inv, local / "v10" / "out.sqlite", tmp_path, grouper=group)


def test_bad_headers_cleanup_windows_safe(sandbox):
    local, reports, inv = sandbox
    source = local / "bad.csv"
    source.write_text("url\nhttps://fresh.test/x\n", encoding="utf-8")
    out = local / "v10" / "bad.sqlite"
    with pytest.raises(ValueError, match="normalized V10B"):
        v10d.audit([source], inv, out, reports, grouper=group)
    assert not out.exists() and not Path(str(out) + ".partial").exists()


def test_partial_run_marked_and_limits_global_rows(sandbox):
    stats, files, _, _ = run(sandbox, [row(f"https://fresh{i}.test/a") for i in range(10)],
                             [cc(f"https://other{i}.test/a") for i in range(10)], max_rows=7)
    assert stats["input_rows"] == 7
    assert stats["partial_run"] == 1
    assert json.loads(next(p for p in files if p.suffix == ".json").read_text())["partial_run"] is True


def test_invalid_url_quarantined(sandbox):
    stats, files, _, _ = run(sandbox, [row("javascript:evil()"), cc()])
    assert stats["unique_urls"] == 1
    assert "invalid_url,1" in next(p for p in files if "reasons" in p.name).read_text()


def test_invalid_provenance_quarantined(sandbox):
    stats, files, _, _ = run(sandbox, [row(license="unknown"), cc()])
    assert stats["unique_urls"] == 1
    assert "invalid_provenance,1" in next(p for p in files if "reasons" in p.name).read_text()


def test_invalid_label_quarantined(sandbox):
    stats, files, _, _ = run(sandbox, [row(label="12"), cc()])
    assert stats["unique_urls"] == 1
    assert "invalid_label_claim,1" in next(p for p in files if "reasons" in p.name).read_text()


def test_new_output_manifest_is_fingerprint_named(sandbox):
    _, files, _, _ = run(sandbox, [row()], [cc()])
    for path in files:
        assert path.name.startswith("dataset_provenance_v10d_")
    manifest = next(p for p in files if p.suffix == ".json")
    assert len(manifest.stem.rsplit("_", 2)[-2]) == 12


def test_source_count_report(sandbox):
    _, files, _, _ = run(sandbox, [row()], [cc()])
    p = next(p for p in files if "by_source" in p.name)
    rows = list(csv.DictReader(p.open(encoding="utf-8")))
    assert len(rows) == 2
    assert {x["source_id"] for x in rows} == {"phishtank_online_valid", "cc_2025_47"}
