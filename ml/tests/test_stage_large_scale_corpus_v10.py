"""V10A tests: synthetic-only, offline, no raw phishing URLs or model data."""

import csv
import gzip
import json
import sqlite3
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import stage_large_scale_corpus_v10 as v10


HEADERS = ["url", "source_id", "source_reference", "license", "collected_at", "label", "label_status"]


def row(url="https://sample-new.test/path", **kwargs):
    value = {
        "url": url, "source_id": "sitemap_a", "source_reference": "https://research.test/dataset",
        "license": "CC-BY-4.0", "collected_at": "2026-11-15", "label": "", "label_status": "",
    }
    value.update(kwargs)
    return value


def write_csv(path, rows, *, headers=HEADERS):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for r in rows:
            writer.writerow({key: r.get(key, "") for key in headers})


def group(url):
    from urllib.parse import urlsplit
    host = urlsplit(url).hostname
    return "domain:" + host if host and host.endswith(".test") else ""


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    local = tmp_path / "ml" / "data" / "candidate_sources"
    reports = tmp_path / "ml" / "reports"
    inventory = tmp_path / "ml" / "data" / "processed" / "domain_groups.csv"
    inventory.parent.mkdir(parents=True)
    inventory.write_text("group_key,url,label\ndomain:old.test,REDACTED,0\n", encoding="utf-8")
    monkeypatch.setattr(v10, "LOCAL_DATA", local)
    monkeypatch.setattr(v10, "DEFAULT_REPORTS", reports)
    return local, reports, inventory


def execute(sandbox, rows, **kwargs):
    local, reports, inventory = sandbox
    source = local / "benign" / "source.csv"
    write_csv(source, rows)
    db_path = local / "v10" / "corpus.sqlite"
    overview, outputs = v10.stage([source], inventory, db_path, reports, grouper=group, **kwargs)
    return overview, outputs, db_path


def test_normalization_and_url_structure():
    assert v10.normalize_url("HTTPS://Example.COM:443/login?p=1#frag") == ("https://example.com/login?p=1", True, True)
    assert v10.normalize_url("http://example.com:80/") == ("http://example.com/", False, False)


@pytest.mark.parametrize("value", ["", "hello", "ftp://example.com/a", "https://user:pass@example.com/",
                                   "http://localhost/", "https://example.com/path with space",
                                   "http://127.0.0.1/", "https://example..com/", "https://example.com:99999/"])
def test_reject_unsafe_url_forms(value):
    assert v10.normalize_url(value) is None


def test_provenance_requires_rights_date_and_reference():
    assert v10.validate_provenance(row())
    assert not v10.validate_provenance(row(license="unknown"))
    assert not v10.validate_provenance(row(collected_at="not-a-date"))
    assert not v10.validate_provenance(row(source_reference="http://research.test/info"))
    assert not v10.validate_provenance(row(source_id="BAD SPACE"))
    assert not v10.validate_provenance(row(collected_at="2100-01-01"))


def test_label_claims_never_promoted_to_truth():
    assert v10.claimed_label(row()) == (None, "unverified")
    assert v10.claimed_label(row(label="0")) == (0, "source_provided_unverified")
    assert v10.claimed_label(row(label="1", label_status="source_claimed_verified")) == (1, "source_claimed_verified")
    assert v10.claimed_label(row(label="1", label_status="trusted")) is None
    assert v10.claimed_label(row(label="X")) is None
    assert v10.claimed_label(row(label_status="source_claimed_verified")) is None


def test_inventory_reads_group_only(sandbox):
    _, _, inventory = sandbox
    assert v10.load_group_inventory(inventory) == {"domain:old.test"}


def test_existing_original_domain_excluded_and_no_labels_read(sandbox):
    data = [row("https://old.test/login"), row("https://fresh.test/a")]
    result, outputs, db = execute(sandbox, data)
    assert result["excluded_original_group_rows"] == 1
    assert result["unique_staged_urls"] == 1
    assert result["confirmed_truth_labels"] == 0
    assert result["training_rows_added"] == 0
    assert all("old.test" not in p.read_text(encoding="utf-8") for p in outputs)
    with sqlite3.connect(db) as conn:
        urls = [x[0] for x in conn.execute("SELECT url FROM candidates")]
    assert urls == ["https://fresh.test/a"]


def test_duplicate_normalized_url_and_domain_cap(sandbox):
    result, _, db = execute(sandbox, [row("HTTPS://FRESH.TEST:443/a#x"), row("https://fresh.test/a"),
                                        row("https://fresh.test/b"), row("https://fresh.test/c")], group_cap=2)
    assert result["unique_staged_urls"] == 2
    assert result["duplicate_observations"] == 1
    assert result["domain_cap_rows"] == 1
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT url_count FROM group_counts").fetchone()[0] == 2


def test_class_conflict_is_quarantined(sandbox):
    entries = [row("https://fresh.test/login", label="0"), row("https://fresh.test/login", label="1")]
    result, outputs, db = execute(sandbox, entries)
    assert result["unique_staged_urls"] == 1
    assert result["staged_label_conflicts"] == 1
    assert result["staged_unverified_label_claims"] == 0
    with sqlite3.connect(db) as con:
        assert con.execute("SELECT claimed_label,label_status FROM candidates").fetchone() == (None, "conflicting")


def test_unverified_candidates_kept_unverified(sandbox):
    result, outputs, db = execute(sandbox, [row("https://fresh.test/login", label="0", label_status="source_claimed_verified")])
    assert result["staged_unverified_label_claims"] == 1
    manifest = json.loads(outputs[-1].read_text(encoding="utf-8"))
    assert manifest["labels_independently_verified"] is False
    assert manifest["read_train_validation_test"] is False
    assert manifest["network_requests"] is False


def test_invalid_provenance_quarantined(sandbox):
    entries = [row("https://bad.test/login", license="unknown"), row("https://good.test/login")]
    result, _, _ = execute(sandbox, entries)
    assert result["unique_staged_urls"] == 1


def test_sensitive_urls_not_written_to_aggregate_reports(sandbox):
    sensitive = "https://fresh.test/login?token=SECRET123"
    result, files, db = execute(sandbox, [row(sensitive)])
    for p in files:
        text = p.read_text(encoding="utf-8")
        assert sensitive not in text
        assert "SECRET123" not in text
        assert "fresh.test" not in text
    assert sensitive in db.read_bytes().decode("utf-8", errors="ignore")


def test_existing_database_not_overwritten(sandbox):
    local, reports, inv = sandbox
    src = local / "benign" / "source.csv"
    write_csv(src, [row()])
    output = local / "v10" / "corpus.sqlite"
    output.parent.mkdir(parents=True)
    output.write_bytes(b"DO NOT OVERWRITE")
    with pytest.raises(FileExistsError):
        v10.stage([src], inv, output, reports, grouper=group)
    assert output.read_bytes() == b"DO NOT OVERWRITE"


def test_refuses_to_stage_input_outside_ignored_data(sandbox, tmp_path):
    _, reports, inv = sandbox
    src = tmp_path / "original_test.csv"
    write_csv(src, [row()])
    with pytest.raises(ValueError, match="Candidate input"):
        v10.stage([src], inv, sandbox[0] / "v10" / "corpus.sqlite", reports, grouper=group)


def test_partial_db_cleaned_when_csv_header_invalid(sandbox):
    local, reports, inv = sandbox
    src = local / "benign" / "source.csv"
    src.parent.mkdir(parents=True)
    src.write_text("url\nhttps://fresh.test/login\n")
    out = local / "v10" / "corpus.sqlite"
    with pytest.raises(ValueError, match="requires"):
        v10.stage([src], inv, out, reports, grouper=group)
    assert not out.exists()
    assert not out.with_suffix(".sqlite.partial").exists()


def test_reports_empty_eligible_database_without_pretending_training_data(sandbox):
    local, reports, inv = sandbox
    src = local / "benign" / "source.csv"
    write_csv(src, [row("https://old.test/a")])
    out = local / "v10" / "corpus.sqlite"
    result, outputs = v10.stage([src], inv, out, reports, grouper=group)
    assert result["unique_staged_urls"] == 0
    assert result["excluded_original_group_rows"] == 1
    assert out.exists()
    assert len(outputs) == 4


def test_multi_inputs_and_gzip(sandbox):
    local, reports, inv = sandbox
    first = local / "one.csv"
    second = local / "two.csv.gz"
    write_csv(first, [row("https://a.test/x", source_id="one")])
    second.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(second, "wt", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=HEADERS)
        w.writeheader()
        w.writerow(row("https://b.test/y", source_id="two"))
    stats, files = v10.stage([first, second], inv, local / "v10" / "corpus.sqlite", reports, grouper=group)
    assert stats["unique_staged_urls"] == 2
    by_source = files[1].read_text(encoding="utf-8")
    assert "one" in by_source and "two" in by_source


def test_partial_scan_max_rows(sandbox):
    result, files, _ = execute(sandbox, [row(f"https://a.test/{i}") for i in range(12)], max_rows=5)
    assert result["input_rows"] == 5
    assert json.loads(files[-1].read_text(encoding="utf-8"))["partial_run"] is True


def test_large_stream_is_deduplicated_without_pandas(sandbox):
    result, files, db = execute(sandbox, (row(f"https://u{i}.test/a") for i in range(12000)))
    assert result["input_rows"] == 12000
    assert result["unique_staged_urls"] == 12000
    assert result["unique_staged_groups"] == 12000
    assert len(files) == 4
    assert db.is_file()


def test_safe_manifest_required(sandbox):
    _, reports, _ = sandbox
    with pytest.raises(ValueError, match="Unsafe"):
        v10.write_reports(reports, [{"x": 1}], [{"x": 1}], [{"x": 1}],
                         {"read_train_validation_test": True, "model_trained": False,
                          "labels_independently_verified": False})


def test_reports_only_aggregate_fields(sandbox):
    _, files, _ = execute(sandbox, [row("https://sample.test/a")])
    banned = {"url", "hostname", "domain", "group_key", "source_reference", "license", "claimed_label"}
    for file in files[:-1]:
        with file.open("r", encoding="utf-8", newline="") as handle:
            headers = set(csv.DictReader(handle).fieldnames)
        assert not banned & headers


def test_sqlite_closed_before_atomic_replace_even_on_posix(sandbox, monkeypatch):
    """Assert Windows-compatible handle lifecycle without needing Windows CI.

    This is essential: `with sqlite3.connect(...)` does NOT close its handle,
    so Windows cannot rename .partial to the final .sqlite path.
    """
    native_connect = sqlite3.connect
    original_replace = Path.replace
    handles = []

    def tracked_connect(*args, **kwargs):
        handle = native_connect(*args, **kwargs)
        handles.append(handle)
        return handle

    def replace_only_after_close(self, target):
        assert handles, "No SQLite handle was opened"
        for handle in handles:
            with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
                handle.execute("SELECT 1")
        return original_replace(self, target)

    monkeypatch.setattr(v10.sqlite3, "connect", tracked_connect)
    monkeypatch.setattr(Path, "replace", replace_only_after_close)

    result, outputs, db_path = execute(sandbox, [row("https://example.test/a")])
    assert result["unique_staged_urls"] == 1
    assert db_path.is_file()
    assert len(outputs) == 4


def test_sqlite_closed_on_bad_input_before_partial_cleanup(sandbox, monkeypatch):
    """Also close handles on rollback/error so Windows can delete partial DBs."""
    local, reports, inv = sandbox
    source = local / "benign" / "bad.csv"
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("url\nhttps://example.test/a\n", encoding="utf-8")
    db_path = local / "v10" / "corpus.sqlite"

    native_connect = sqlite3.connect
    original_unlink = Path.unlink
    handles = []

    def tracked_connect(*args, **kwargs):
        handle = native_connect(*args, **kwargs)
        handles.append(handle)
        return handle

    def unlink_only_after_close(self, *args, **kwargs):
        if self.name.endswith(".sqlite.partial"):
            assert handles
            for handle in handles:
                with pytest.raises(sqlite3.ProgrammingError, match="closed database"):
                    handle.execute("SELECT 1")
        return original_unlink(self, *args, **kwargs)

    monkeypatch.setattr(v10.sqlite3, "connect", tracked_connect)
    monkeypatch.setattr(Path, "unlink", unlink_only_after_close)

    with pytest.raises(ValueError, match="requires"):
        v10.stage([source], inv, db_path, reports, grouper=group)
    assert not db_path.exists()
    assert not db_path.with_suffix(".sqlite.partial").exists()
