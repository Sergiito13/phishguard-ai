"""Synthetic offline regression tests for HTTPS Range-based V10C ingestion."""

import csv
import gzip
import importlib.util
import io
import json
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
import sys
sys.path.insert(0, str(SRC))
import collect_commoncrawl_ranges_v10c as r

SHARD = "cc-index/table/cc-main/warc/crawl=CC-MAIN-2026-47/subset=warc/part-00000.parquet"


class FakeResponse:
    def __init__(self, status, headers, payload):
        self.status = status
        self.headers = headers
        self._data = io.BytesIO(payload)

    def read(self, n=-1):
        return self._data.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False


class FakeOpener:
    def __init__(self, payload, *, ignore_range=False, corrupt_range=False):
        self.payload = payload
        self.ignore_range = ignore_range
        self.corrupt_range = corrupt_range
        self.requests = []

    def open(self, request, timeout=60):
        self.requests.append((request.get_method(), request.full_url, request.get_header("Range")))
        if request.get_method() == "HEAD":
            return FakeResponse(200, {"Content-Length": str(len(self.payload))}, b"")
        header = request.get_header("Range")
        if self.ignore_range:
            return FakeResponse(200, {"Content-Length": str(len(self.payload))}, self.payload)
        assert header and header.startswith("bytes=")
        start, stop = map(int, header[6:].split("-"))
        cr = f"bytes {start}-{stop}/{len(self.payload)}"
        if self.corrupt_range:
            cr = f"bytes {start}-{stop}/{len(self.payload)+1}"
        return FakeResponse(206, {"Content-Range": cr}, self.payload[start:stop+1])


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    root = tmp_path / "ml"
    local = root / "data" / "candidate_sources"
    reports = root / "reports"
    local.mkdir(parents=True)
    reports.mkdir(parents=True)
    monkeypatch.setattr(r.base, "LOCAL", local)
    monkeypatch.setattr(r.base, "REPORTS", reports)
    return local, reports


def make_reader(data=b"abcdefghijklmnop", **kw):
    opener = FakeOpener(data)
    budget = r.NetworkBudget(20000, 100)
    stream = r.HTTPRangeReader(SHARD, budget, opener=opener, block_bytes=4096, **kw)
    return stream, budget, opener


def test_seek_read_and_close():
    data = b"z" * 4096 + b"y" * 4096 + b"x" * 99
    stream, budget, opener = make_reader(data)
    assert stream.seek(-5, io.SEEK_END) == len(data)-5
    assert stream.read() == b"x" * 5
    stream.seek(4094)
    assert stream.read(6) == b"zzyyyy"
    stream.seek(4094)
    assert stream.read(6) == b"zzyyyy"  # cache hit
    assert budget.range_requests == 3  # last + first + second blocks
    assert stream.seek(0, io.SEEK_SET) == 0
    b = bytearray(3)
    assert stream.readinto(b) == 3 and b == b"zzz"
    assert not stream.closed
    stream.close()
    assert stream.closed
    with pytest.raises(ValueError):
        stream.read(1)
    assert all(url.startswith(r.base.DATA_HOST) for _,url,_ in opener.requests)


def test_reject_invalid_location():
    with pytest.raises(ValueError, match="Unapproved"):
        r.HTTPRangeReader("https://evil.example/xx.parquet", r.NetworkBudget(10000, 10), known_size=100)
    with pytest.raises(ValueError, match="Unapproved"):
        r.HTTPRangeReader("cc-index/table/cc-main/warc/crawl=CC-MAIN-2026-47/subset=warc/../../a.parquet",
                          r.NetworkBudget(10000, 10), known_size=100)


def test_reject_ignored_range_without_body_download():
    budget = r.NetworkBudget(20000, 10)
    opener = FakeOpener(b"z" * 4096, ignore_range=True)
    with r.HTTPRangeReader(SHARD, budget, opener=opener) as stream:
        with pytest.raises(r.base.SourceFailure, match="ignored HTTPS byte range"):
            stream.read(1)


def test_reject_inconsistent_range():
    budget = r.NetworkBudget(10000, 10)
    opener = FakeOpener(b"z" * 4096, corrupt_range=True)
    with r.HTTPRangeReader(SHARD, budget, opener=opener) as stream:
        with pytest.raises(r.base.SourceFailure, match="Content-Range"):
            stream.read(1)


def test_budget_prevents_request():
    data = b"x" * 9000
    budget = r.NetworkBudget(5000, 10)
    opener = FakeOpener(data)
    with r.HTTPRangeReader(SHARD, budget, opener=opener, block_bytes=4096) as stream:
        assert stream.read(1) == b"x"
        stream.seek(4096)
        with pytest.raises(r.base.SourceFailure, match="budget exhausted"):
            stream.read(1)
    assert len(opener.requests) == 2  # HEAD + one GET; second GET never emitted


def test_request_limit_prevents_request():
    data = b"x" * 9000
    budget = r.NetworkBudget(20000, 1)
    opener = FakeOpener(data)
    with r.HTTPRangeReader(SHARD, budget, opener=opener, block_bytes=4096) as stream:
        assert stream.read(1) == b"x"
        stream.seek(4096)
        with pytest.raises(r.base.SourceFailure, match="request budget"):
            stream.read(1)


def test_invalid_seek_and_cache_limits():
    stream, _, _ = make_reader()
    with pytest.raises(ValueError, match="Negative"):
        stream.seek(-1)
    with pytest.raises(ValueError, match="seek mode"):
        stream.seek(0, 66)
    stream.close()
    with pytest.raises(ValueError, match="range block/cache"):
        r.HTTPRangeReader(SHARD, r.NetworkBudget(20000, 10), known_size=100, block_bytes=100)


def test_samples_preserve_unverified_label(sandbox):
    local, reports = sandbox
    path = local / "v10c" / "range_raw.csv.gz"
    rows = [
        {"url": "https://aa.example/docs/intro", "url_host_registered_domain": "aa.example",
         "fetch_status": 200, "content_mime_type": "text/html", "fetch_time": "2026-11-25 10:00:00"},
        {"url": "https://bb.example/docs?a=b", "url_host_registered_domain": "bb.example",
         "fetch_status": 200, "content_mime_type": "text/html", "fetch_time": "2026-11-25 10:00:00"},
        {"url": "https://cc.example/", "url_host_registered_domain": "cc.example",
         "fetch_status": 200, "content_mime_type": "text/html", "fetch_time": "2026-11-25 10:00:00"},
    ]
    def fake_batches(path, budget, *, row_groups):
        assert row_groups == 1 and path == SHARD
        yield rows
    budget = r.NetworkBudget(20 * r.MiB, 100)
    summary, files = r.sample_paths([SHARD], path, crawl="CC-MAIN-2026-47",
                                    rights="Rights reviewed; local data research only",
                                    max_output_rows=20, max_scanned=20, max_per_domain=5,
                                    row_groups=1, budget=budget, report_dir=reports,
                                    iterator_factory=fake_batches)
    assert summary["candidate_rows"] == 2 and summary["confirmed_benign_labels"] == 0
    with gzip.open(path, "rt", encoding="utf-8", newline="") as handle:
        normalized = list(csv.DictReader(handle))
    assert len(normalized) == 2 and set(normalized[0]) == set(r.base.OUTPUT_FIELDS)
    assert normalized[0]["url"].startswith("https://aa.example/")
    for file in files:
        assert "https://aa.example/" not in file.read_text()
    assert json.loads(files[1].read_text())["index_html_candidates_are_not_benign_labels"]


def test_refuses_unsafe_or_duplicate_input(sandbox):
    local, reports = sandbox
    target = local / "out.csv.gz"
    with pytest.raises(ValueError, match="Duplicate"):
        r.sample_paths([SHARD, SHARD], target, crawl="CC-MAIN-2026-47", rights="Rights reviewed; local only",
                       max_output_rows=5, max_scanned=5, max_per_domain=1,
                       row_groups=1, budget=r.NetworkBudget(100000, 10), report_dir=reports)
    with pytest.raises(ValueError, match="disallowed"):
        r.sample_paths(["https://evil.example/x"], target, crawl="CC-MAIN-2026-47", rights="Rights reviewed; local only",
                       max_output_rows=5, max_scanned=5, max_per_domain=1,
                       row_groups=1, budget=r.NetworkBudget(100000, 10), report_dir=reports)


def test_no_candidates_rollback(sandbox):
    local, reports = sandbox
    destination = local / "no.csv.gz"
    def empty(path, budget, *, row_groups):
        yield [{"url": "https://bad.example/", "fetch_status": 404}]
    with pytest.raises(r.base.SourceFailure, match="No eligible"):
        r.sample_paths([SHARD], destination, crawl="CC-MAIN-2026-47", rights="Rights reviewed; local only",
                       max_output_rows=5, max_scanned=5, max_per_domain=1,
                       row_groups=1, budget=r.NetworkBudget(100000, 10), report_dir=reports,
                       iterator_factory=empty)
    assert not destination.exists() and not Path(str(destination) + ".partial").exists()


def test_no_overwrite(sandbox):
    local, reports = sandbox
    destination = local / "out.csv.gz"
    destination.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        r.sample_paths([SHARD], destination, crawl="CC-MAIN-2026-47", rights="Rights reviewed; local only",
                       max_output_rows=5, max_scanned=5, max_per_domain=1,
                       row_groups=1, budget=r.NetworkBudget(100000, 10), report_dir=reports)
    assert destination.read_bytes() == b"keep"


def test_ensure_no_output_outside_ignore(sandbox, tmp_path):
    local, reports = sandbox
    with pytest.raises(ValueError, match="within ignored"):
        r.sample_paths([SHARD], tmp_path / "bad.csv.gz", crawl="CC-MAIN-2026-47", rights="Rights reviewed; local only",
                       max_output_rows=5, max_scanned=5, max_per_domain=1,
                       row_groups=1, budget=r.NetworkBudget(100000, 10), report_dir=reports)


def test_reserved_content_length_without_download():
    budget = r.NetworkBudget(1000, 20)
    with pytest.raises(r.base.SourceFailure, match="budget exhausted"):
        budget.reserve(2000)
    assert budget.bytes_used == 0 and budget.range_requests == 0
