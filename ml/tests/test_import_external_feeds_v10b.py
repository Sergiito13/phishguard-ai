"""Offline, synthetic tests for V10B adapters. No remote URLs are contacted."""

import csv
import gzip
import importlib.util
import json
from datetime import date
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[1] / "src" / "import_external_feeds_v10b.py"
spec = importlib.util.spec_from_file_location("import_external_feeds_v10b", MODULE)
v10b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v10b)

PHISH_FIELDS = ["phish_id", "url", "phish_detail_url", "submission_time", "verified", "verification_time", "online", "target"]
CC_FIELDS = ["url", "fetch_status", "content_mime_type", "fetch_time"]
RIGHTS = "Research usage rights reviewed on 2026-12-07; no redistribution"
TIMESTAMP = "2026-11-15T12:23:20+00:00"


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    root = tmp_path / "ml"
    local = root / "data" / "candidate_sources"
    reports = root / "reports"
    local.mkdir(parents=True)
    reports.mkdir(parents=True)
    monkeypatch.setattr(v10b, "LOCAL", local)
    monkeypatch.setattr(v10b, "REPORTS", reports)
    return local, reports


def phish(url="https://fresh-domain.example/login", **changes):
    row = dict(phish_id="123", url=url, phish_detail_url="https://phishtank.org/phish_detail.php?phish_id=123",
               submission_time="2026-11-15T08:00:00+00:00", verified="yes",
               verification_time=TIMESTAMP, online="yes", target="Example")
    row.update(changes)
    return row


def cc(url="https://new-site.example/docs/intro", **changes):
    row = dict(url=url, fetch_status="200", content_mime_type="text/html", fetch_time=TIMESTAMP)
    row.update(changes)
    return row


def write(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.name.endswith(".gz"):
        f = gzip.open(path, "wt", encoding="utf-8", newline="")
    else:
        f = path.open("w", encoding="utf-8", newline="")
    with f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def read(path):
    if path.name.endswith(".gz"):
        f = gzip.open(path, "rt", encoding="utf-8", newline="")
    else:
        f = path.open("r", encoding="utf-8", newline="")
    with f:
        return list(csv.DictReader(f))


def execute(sandbox, kind, rows, *, gz=False, **kwargs):
    local, reports = sandbox
    path = local / ("source.csv.gz" if gz else "source.csv")
    output = local / ("normalized.csv.gz" if gz else "normalized.csv")
    write(path, PHISH_FIELDS if kind == "phishtank" else CC_FIELDS, rows)
    stats, files = v10b.convert(kind, path, output, RIGHTS, report_dir=reports, **kwargs)
    return stats, files, output


def test_community_verified_claim_preserved_not_promoted(sandbox):
    stats, files, output = execute(sandbox, "phishtank", [phish()])
    rows = read(output)
    assert stats["claimed_phishing_rows"] == 1
    assert stats["independently_verified_labels"] == 0
    assert rows[0]["label"] == "1"
    assert rows[0]["label_status"] == "source_claimed_verified"
    assert rows[0]["source_event_time"].startswith("2026-11-15")
    assert rows[0]["source_reference"] == v10b.SOURCE_URLS["phishtank"]
    manifest = json.loads(files[1].read_text())
    assert manifest["reads_train_validation_test"] is False
    assert manifest["network_requests"] is False
    assert manifest["v10a_discards_source_event_time"] is True


def test_commoncrawl_never_promoted_to_benign(sandbox):
    _, files, output = execute(sandbox, "commoncrawl", [cc()], crawl="CC-MAIN-2026-47")
    rows = read(output)
    assert rows[0]["label"] == ""
    assert rows[0]["label_status"] == "unverified"
    assert rows[0]["source_id"] == "cc_2026_47"
    assert json.loads(files[1].read_text())["source_label_status"] == "unverified"


@pytest.mark.parametrize("verified,online", [("no", "yes"), ("yes", "no"), ("", "yes"), ("yes", "")])
def test_reject_phishtank_unverified_or_offline(sandbox, verified, online):
    stats, _, out = execute(sandbox, "phishtank", [phish(), phish("https://other.example/x", verified=verified, online=online)])
    assert stats["candidate_rows_emitted"] == 1
    assert stats["skipped_not_verified_and_online"] == 1
    assert len(read(out)) == 1


@pytest.mark.parametrize("phish_id", ["", "ABC", "0", "-1"])
def test_reject_invalid_phish_ids(sandbox, phish_id):
    stats, _, _ = execute(sandbox, "phishtank", [phish(), phish("https://other.example/a", phish_id=phish_id)])
    assert stats["skipped_invalid_phish_id"] == 1


@pytest.mark.parametrize("status,ctype", [("403", "text/html"), ("301", "text/html"), ("200", "image/png"), ("404", "image/gif")])
def test_commoncrawl_uses_successful_html_only(sandbox, status, ctype):
    stats, _, _ = execute(sandbox, "commoncrawl", [cc(), cc("https://other.example/a", fetch_status=status, content_mime_type=ctype)], crawl="CC-MAIN-2026-47")
    assert stats["candidate_rows_emitted"] == 1
    assert stats["skipped_rows"] == 1


def test_gzip_streaming_both_ways(sandbox):
    stats, _, out = execute(sandbox, "phishtank", [phish()], gz=True)
    assert stats["candidate_rows_emitted"] == 1
    assert len(read(out)) == 1
    assert out.read_bytes()[:2] == b"\x1f\x8b"


def test_missing_source_columns_rejected_no_output(sandbox):
    local, reports = sandbox
    p = local / "bad.csv"
    p.write_text("url\nhttps://example.com/a\n", encoding="utf-8")
    out = local / "out.csv.gz"
    with pytest.raises(ValueError, match="requires"):
        v10b.convert("phishtank", p, out, RIGHTS, report_dir=reports)
    assert not out.exists() and not Path(str(out) + ".partial").exists()


def test_reject_bad_rights_declaration(sandbox):
    local, reports = sandbox
    p = local / "source.csv"
    write(p, PHISH_FIELDS, [phish()])
    with pytest.raises(ValueError, match="rights declaration"):
        v10b.convert("phishtank", p, local / "out.csv", "unknown", report_dir=reports)


def test_refuse_outside_ignored_data(sandbox, tmp_path):
    local, reports = sandbox
    p = local / "source.csv"
    write(p, PHISH_FIELDS, [phish()])
    with pytest.raises(ValueError, match="inside ignored"):
        v10b.convert("phishtank", p, tmp_path / "out.csv", RIGHTS, report_dir=reports)


def test_refuse_outside_input(sandbox, tmp_path):
    local, reports = sandbox
    p = tmp_path / "source.csv"
    write(p, PHISH_FIELDS, [phish()])
    with pytest.raises(ValueError, match="inside ignored"):
        v10b.convert("phishtank", p, local / "out.csv", RIGHTS, report_dir=reports)


def test_refuse_overwrite_output(sandbox):
    local, reports = sandbox
    p = local / "source.csv"
    write(p, PHISH_FIELDS, [phish()])
    with pytest.raises(ValueError, match="Output cannot overwrite input"):
        v10b.convert("phishtank", p, p, RIGHTS, report_dir=reports)
    out = local / "out.csv.gz"
    out.write_bytes(b"existing bytes")
    with pytest.raises(FileExistsError):
        v10b.convert("phishtank", p, out, RIGHTS, report_dir=reports)
    assert out.read_bytes() == b"existing bytes"


def test_cleanup_on_zero_accepted(sandbox):
    local, reports = sandbox
    p = local / "source.csv"
    write(p, PHISH_FIELDS, [phish(verified="no")])
    out = local / "out.csv"
    with pytest.raises(ValueError, match="No valid candidates"):
        v10b.convert("phishtank", p, out, RIGHTS, report_dir=reports)
    assert not out.exists() and not Path(str(out) + ".partial").exists()


def test_reject_future_event_time_and_preserve_good_row(sandbox):
    stats, _, _ = execute(sandbox, "phishtank", [phish(), phish("https://other.example/b", verification_time="2099-01-01T10:00:00Z")])
    assert stats["skipped_invalid_source_time"] == 1


def test_bounded_scan_does_not_read_all_rows(sandbox):
    stats, _, output = execute(sandbox, "commoncrawl", [cc(f"https://site{i}.example/a") for i in range(50)],
                              crawl="CC-MAIN-2026-47", max_input_rows=7, max_output_rows=3)
    assert stats["input_rows_scanned"] == 3
    assert len(read(output)) == 3


def test_report_does_not_expose_phishing_url(sandbox):
    secret_url = "https://bad-website.example/login?session=SECRET123"
    _, files, _ = execute(sandbox, "phishtank", [phish(secret_url)])
    for report in files:
        assert secret_url not in report.read_text()
        assert "SECRET123" not in report.read_text()


def test_invalid_crawl_id_rejected(sandbox):
    local, reports = sandbox
    p = local / "source.csv"
    write(p, CC_FIELDS, [cc()])
    with pytest.raises(ValueError, match="requires --crawl"):
        v10b.convert("commoncrawl", p, local / "output.csv", RIGHTS, report_dir=reports)


def test_crawl_id_not_allowed_for_phishtank(sandbox):
    local, reports = sandbox
    p = local / "source.csv"
    write(p, PHISH_FIELDS, [phish()])
    with pytest.raises(ValueError, match="Do not pass --crawl"):
        v10b.convert("phishtank", p, local / "output.csv", RIGHTS,
                     crawl="CC-MAIN-2026-47", report_dir=reports)


def test_cc_row_with_sql_timestamp(sandbox):
    _, _, output = execute(sandbox, "commoncrawl", [cc(fetch_time="2026-11-16 14:55:02")], crawl="CC-MAIN-2026-47")
    assert read(output)[0]["source_event_time"] == "2026-11-16T14:55:02+00:00"


def test_reject_maliciously_structured_urls(sandbox):
    urls = ["javascript:alert(1)", "http://127.0.0.1/x", "https://a.example/hello world", "https://user:pass@example.org/x"]
    # Note: IP is a valid structural candidate here, but V10A separately quarantines it.
    stats, _, output = execute(sandbox, "phishtank", [phish(), *(phish(u) for u in urls)])
    assert stats["candidate_rows_emitted"] == 2  # valid baseline + IP literal (V10A handles IP)
    assert stats["skipped_invalid_url"] == 3
    assert len(read(output)) == 2


def test_reject_malformed_csv_row(sandbox):
    local, reports = sandbox
    p = local / "source.csv"
    with p.open("w", encoding="utf-8", newline="") as f:
        f.write(",".join(PHISH_FIELDS) + "\n")
        f.write("invalid,https://example.com,too,many,comma,fields,1,2,3,4\n")
        f.write("123,https://valid.example.org/x,detail,t1,yes,2026-11-10T00:00:00Z,yes,target\n")
    stats, _ = v10b.convert("phishtank", p, local / "output.csv", RIGHTS, report_dir=reports)
    assert stats["skipped_malformed_csv_row"] == 1
    assert stats["candidate_rows_emitted"] == 1


def test_reject_unsafe_report_location(sandbox, tmp_path):
    local, _ = sandbox
    p = local / "source.csv"
    write(p, PHISH_FIELDS, [phish()])
    with pytest.raises(ValueError, match="Reports must remain"):
        v10b.convert("phishtank", p, local / "output.csv", RIGHTS, report_dir=tmp_path)


def test_large_generator_streaming(sandbox):
    # 10K synthetic rows without materializing in the conversion routine.
    local, reports = sandbox
    p = local / "bulk.csv.gz"
    write(p, CC_FIELDS, (cc(f"https://d{i}.example/path") for i in range(10000)))
    stats, _ = v10b.convert("commoncrawl", p, local / "bulk_out.csv.gz", RIGHTS,
                            crawl="CC-MAIN-2026-47", report_dir=reports)
    assert stats["candidate_rows_emitted"] == 10000
    assert len(read(local / "bulk_out.csv.gz")) == 10000


def test_actual_schema_compatible_with_v10a_claims(sandbox):
    local, reports = sandbox
    _, _, out = execute(sandbox, "phishtank", [phish()])
    assert set(v10b.SCHEMA) >= {"url", "source_id", "source_reference", "license", "collected_at", "label", "label_status"}
    assert read(out)[0]["license"] == RIGHTS
