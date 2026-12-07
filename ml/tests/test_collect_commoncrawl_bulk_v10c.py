"""Synthetic offline tests for V10C: no network or user URL visits."""

import csv
import gzip
import importlib.util
import io
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parents[1] / "src" / "collect_commoncrawl_bulk_v10c.py"
spec = importlib.util.spec_from_file_location("collect_commoncrawl_bulk_v10c", MODULE)
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)
CRAWL = "CC-MAIN-2026-47"
RIGHTS = "Common Crawl terms reviewed; research-only; no redistribution"
SHARD = f"cc-index/table/cc-main/warc/crawl={CRAWL}/subset=warc/part-00000-abc123.c000.gz.parquet"


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    root = tmp_path / "ml"
    local = root / "data" / "candidate_sources"
    reports = root / "reports"
    local.mkdir(parents=True)
    reports.mkdir(parents=True)
    monkeypatch.setattr(v, "LOCAL", local)
    monkeypatch.setattr(v, "REPORTS", reports)
    file1 = local / "one.parquet"
    file1.write_bytes(b"mock-parquet")
    return local, reports, file1


def row(url="https://samples.example.com/docs/start", domain="example.com", **kw):
    result = {"url": url, "url_host_registered_domain": domain, "fetch_status": 200,
              "content_mime_type": "text/html", "fetch_time": datetime(2026, 11, 12, 12, 1, tzinfo=timezone.utc)}
    result.update(kw)
    return result


def mock_batches(rows):
    return lambda _path: [rows]


def run(sandbox, rows, *, paths=None, output=None, **kw):
    local, reports, first = sandbox
    path_list = paths or [first]
    return v.sample_local_shards(
        path_list, output or local / "v10c" / "cc.csv.gz", crawl=CRAWL,
        rights=RIGHTS, report_dir=reports, network_used=False,
        iterator_factory=mock_batches(rows),
        max_per_domain=kw.get("max_per_domain", 5), max_output_rows=kw.get("max_output_rows", 50),
        max_scanned=kw.get("max_scanned", 100),
    )


def read_csv(path):
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def test_manifest_exact_warc_shard():
    text = "\n".join([SHARD, SHARD.replace("subset=warc", "subset=robotstxt"), SHARD, "../etc/passwd"])
    assert v.parse_manifest(gzip.compress(text.encode()), CRAWL) == [SHARD]


def test_manifest_correct_compression_required():
    with pytest.raises(v.SourceFailure):
        v.parse_manifest(b"plain", CRAWL)


def test_manifest_rejects_empty_or_wrong_crawl():
    with pytest.raises(v.SourceFailure):
        v.parse_manifest(gzip.compress(SHARD.encode()), "CC-MAIN-2026-43")


@pytest.mark.parametrize("value", ["CC-MAIN-latest", "../CC-MAIN-2026-47", "CC-MAIN-2026-471", "CC-MAIN-2026-47/../x"])
def test_reject_invalid_crawl_id(value):
    with pytest.raises(ValueError):
        v.check_crawl(value)


def test_spread_selection_deterministic():
    source = [str(i) for i in range(10)]
    assert v.spread_select(source, 2) == ["2", "7"]
    assert v.spread_select(source, 2) == v.spread_select(source, 2)


def test_spread_selection_rejects_empty():
    with pytest.raises(ValueError):
        v.spread_select([], 2)


@pytest.mark.parametrize("url,domain", [
    ("https://legit.example.com/", "example.com"),
    ("http://127.0.0.1/x", "127.0.0.1"),
    ("https://user:pass@example.com/account", "example.com"),
    ("https://example.com/a b", "example.com"),
    ("ftp://example.com/account", "example.com"),
    ("https://shop.example.net/a", "example.com"),
    ("http://localhost/x", "localhost"),
    ("http://example.com/a", "evil.com"),
])
def test_reject_unsafe_or_irrelevant_urls(url, domain):
    assert v.usable_url(url, domain) is None


def test_keep_https_path_and_query():
    assert v.usable_url("https://shop.example.com/account/login?foo=2", "example.com") == (
        "https://shop.example.com/account/login?foo=2", "example.com", True, True)


def test_timestamp_iso_valid_and_future_invalid():
    assert v.timestamp_utc(datetime(2026, 11, 1)).startswith("2026-11-01")
    assert v.timestamp_utc("2099-12-01T00:00:00Z") is None
    assert v.timestamp_utc("not-a-date") is None


def test_staged_raw_is_unlabeled_compatible_with_v10b(sandbox):
    stats, reports = run(sandbox, [row()])
    assert stats["candidate_rows"] == 1
    p = sandbox[0] / "v10c" / "cc.csv.gz"
    result = read_csv(p)
    assert set(result[0]) == set(v.OUTPUT_FIELDS)
    assert result[0]["url"].startswith("https://")
    assert "label" not in result[0]
    assert result[0]["fetch_status"] == "200"
    assert result[0]["content_mime_type"] == "text/html"
    assert json.loads(reports[1].read_text())["not_benign_ground_truth"] is True
    assert stats["verified_benign_labels"] == 0


def test_domain_cap_and_queries(sandbox):
    stats, _ = run(sandbox, [row(url=f"https://sample.example.com/x/{i}?q=1") for i in range(8)], max_per_domain=3)
    assert stats["candidate_rows"] == 3
    assert stats["skipped_domain_cap"] == 5
    assert stats["url_with_query"] == 3


def test_status_mime_url_timestamp_filters(sandbox):
    rows = [row(), row(url="https://other.example.com/2", fetch_status=404),
            row(url="https://other.example.com/3", content_mime_type="image/png"),
            row(url="https://other.example.com/4", fetch_time="future-thing"),
            row(url="ftp://other.example.com/5")]
    stats, _ = run(sandbox, rows)
    assert stats["candidate_rows"] == 1
    assert stats["skipped_status"] == 1
    assert stats["skipped_mime"] == 1
    assert stats["skipped_timestamp"] == 1
    assert stats["skipped_url_or_root"] == 1


def test_sampling_caps_and_per_shard_distribution(sandbox):
    local, reports, first = sandbox
    second = local / "two.parquet"
    second.write_bytes(b"mock-parquet")
    def factory(path):
        prefix = "a" if path.name.startswith("one") else "b"
        return [[row(url=f"https://{prefix}{i}.sample.com/docs", domain="sample.com") for i in range(30)]]
    stats, files = v.sample_local_shards([first, second], local / "two.csv.gz", crawl=CRAWL, rights=RIGHTS,
                                       max_per_domain=5, max_output_rows=10, max_scanned=100,
                                       report_dir=reports, network_used=False, iterator_factory=factory)
    assert stats["candidate_rows"] == 5 # all rows share sample.com; per-domain cap
    assert stats["shards_read"] == 2
    assert stats["scanned_rows"] <= 100
    assert stats["distinct_index_registered_domains"] == 1


def test_sample_distributes_emissions_between_shards(sandbox):
    local, reports, first = sandbox
    second = local / "two.parquet"
    second.write_bytes(b"mock-parquet")
    def factory(path):
        prefix = "a" if path.name.startswith("one") else "b"
        return [[row(url=f"https://{prefix}{i}.sample{i}.com/docs", domain=f"sample{i}.com") for i in range(50)]]
    stats, files = v.sample_local_shards([first, second], local / "two.csv.gz", crawl=CRAWL, rights=RIGHTS,
                                       max_per_domain=10, max_output_rows=10, max_scanned=100,
                                       report_dir=reports, network_used=False, iterator_factory=factory)
    assert stats["candidate_rows"] == 10
    manifest = json.loads(files[1].read_text())
    assert len(manifest["sampled_shards"]) == 2
    assert [s["emitted"] for s in manifest["sampled_shards"]] == [5, 5]


def test_reject_output_outside_ignored(sandbox, tmp_path):
    with pytest.raises(ValueError, match="within ignored"):
        run(sandbox, [row()], output=tmp_path / "bad.csv.gz")


def test_reject_existing_output_no_overwrite(sandbox):
    local, _, _ = sandbox
    dest = local / "already.csv.gz"
    dest.write_bytes(b"PROTECTED")
    with pytest.raises(FileExistsError):
        run(sandbox, [row()], output=dest)
    assert dest.read_bytes() == b"PROTECTED"


def test_reject_unreviewed_rights(sandbox):
    local, reports, file1 = sandbox
    with pytest.raises(ValueError, match="rights"):
        v.sample_local_shards([file1], local / "data.csv.gz", crawl=CRAWL, rights="",
                               max_per_domain=5, max_output_rows=10, max_scanned=100,
                               report_dir=reports, network_used=False, iterator_factory=mock_batches([row()]))


def test_no_candidate_output_remains_clean(sandbox):
    local, _, _ = sandbox
    with pytest.raises(v.SourceFailure, match="No eligible"):
        run(sandbox, [row(url="https://site.example.com/")])
    assert not (local / "v10c" / "cc.csv.gz").exists()
    assert not (local / "v10c" / "cc.csv.gz.partial").exists()


def test_reports_no_urls_or_domains(sandbox):
    stats, reports = run(sandbox, [row(url="https://private.example.com/login?SECRET123=1")])
    for path in reports:
        text = path.read_text()
        assert "private.example.com" not in text
        assert "SECRET123" not in text


def test_bounded_download_rejects_path_traversal(tmp_path):
    with pytest.raises(ValueError):
        v.bounded_download("https://other.example.com", tmp_path / "x", 100)
    with pytest.raises(ValueError):
        v.bounded_download("cc-index/table/cc-main/warc/crawl=CC-MAIN-2026-47/subset=warc/../../abc.parquet",
                           tmp_path / "x", 100)


def test_bounded_download_with_mock_opener(tmp_path):
    class Response:
        status = 200
        headers = {"Content-Length": "4"}
        def __enter__(self): return self
        def __exit__(self, *exc): return None
        def read(self, n):
            if hasattr(self, "done"): return b""
            self.done = True
            return b"DATA"
    class Opener:
        def open(self, request, timeout):
            assert request.full_url.startswith("https://data.commoncrawl.org/")
            return Response()
    dest = tmp_path / "f.gz"
    got = v.bounded_download(f"crawl-data/{CRAWL}/cc-index-table.paths.gz", dest, 10, opener=Opener())
    assert got == 4
    assert dest.read_bytes() == b"DATA"


def test_download_rejects_size_before_writing(tmp_path):
    class Response:
        status = 200
        headers = {"Content-Length": "1000"}
        def __enter__(self): return self
        def __exit__(self, *exc): return None
    class Opener:
        def open(self, request, timeout): return Response()
    dest = tmp_path / "f.gz"
    with pytest.raises(v.SourceFailure, match="exceeds"):
        v.bounded_download(f"crawl-data/{CRAWL}/cc-index-table.paths.gz", dest, 100, opener=Opener())
    assert not dest.exists()


def test_manifest_ignores_non_warc():
    malicious = SHARD.replace("subset=warc", "subset=crawldiagnostics")
    assert v.parse_manifest(gzip.compress((SHARD + "\n" + malicious).encode()), CRAWL) == [SHARD]


def test_no_validation_test_mentioned_in_outputs(sandbox):
    _, outputs = run(sandbox, [row()])
    manifest = json.loads(outputs[1].read_text())
    assert manifest["no_train_validation_test_access"] is True
    assert manifest["no_model_training_or_deployment"] is True

# --- V10C1: oversized-shard recovery via bounded HEAD preflight ---

def shard(index):
    return SHARD.replace("part-00000", f"part-{index:05d}")


def test_probe_uses_head_only_without_fetching_file(tmp_path):
    class Response:
        status = 200
        headers = {"Content-Length": str(190 * v.MiB)}
        def __enter__(self): return self
        def __exit__(self, *exc): return None
        def read(self, *_):
            raise AssertionError("Never fetch a Parquet body for size checks")
    class Opener:
        def open(self, request, timeout):
            assert request.get_method() == "HEAD"
            assert request.full_url == v.DATA_HOST + SHARD
            return Response()
    assert v.probe_shard_size(SHARD, opener=Opener()) == 190 * v.MiB


def test_probe_rejects_missing_size_and_unsafe_path():
    class Response:
        status = 200
        headers = {}
        def __enter__(self): return self
        def __exit__(self, *exc): return None
    class Opener:
        def open(self, request, timeout): return Response()
    with pytest.raises(v.SourceFailure, match="Content-Length"):
        v.probe_shard_size(SHARD, opener=Opener())
    with pytest.raises(ValueError, match="approved"):
        v.probe_shard_size("https://example.com/other.parquet", opener=Opener())


def test_overlarge_middle_shard_falls_back_to_nearby():
    paths = [shard(i) for i in range(10)]
    seen = []
    def probe(path):
        seen.append(path)
        return (900 if path == paths[5] else 240) * v.MiB
    plan = v.plan_shards_with_size_probe(
        paths, 1, max_shard_bytes=500 * v.MiB,
        remaining_budget=600 * v.MiB, prober=probe,
    )
    assert plan == [(paths[4], 240 * v.MiB)]
    assert seen == [paths[5], paths[4]]


def test_two_shard_regions_respect_total_budget():
    paths = [shard(i) for i in range(10)]
    plan = v.plan_shards_with_size_probe(
        paths, 2, max_shard_bytes=500 * v.MiB,
        remaining_budget=600 * v.MiB, prober=lambda _: 240 * v.MiB,
    )
    assert [path for path, _ in plan] == [paths[2], paths[7]]
    assert sum(size for _, size in plan) <= 600 * v.MiB


def test_shard_probe_fails_closed_when_none_fits():
    paths = [shard(i) for i in range(10)]
    seen = []
    def probe(path):
        seen.append(path)
        return 800 * v.MiB
    with pytest.raises(v.SourceFailure, match="No size-compatible"):
        v.plan_shards_with_size_probe(
            paths, 1, max_shard_bytes=500 * v.MiB,
            remaining_budget=600 * v.MiB, max_probes_per_shard=5, prober=probe,
        )
    assert len(seen) == 5


def test_shard_probe_fails_on_invalid_metadata():
    with pytest.raises(v.SourceFailure, match="Invalid Parquet size"):
        v.plan_shards_with_size_probe(
            [SHARD], 1, max_shard_bytes=500 * v.MiB,
            remaining_budget=600 * v.MiB, prober=lambda _: None,
        )


def test_shard_probe_rejects_unsafe_path_before_network():
    with pytest.raises(v.SourceFailure, match="Invalid shard path"):
        v.plan_shards_with_size_probe(
            ["https://unknown.example/file.parquet"], 1,
            max_shard_bytes=500 * v.MiB, remaining_budget=600 * v.MiB,
            prober=lambda _: (_ for _ in ()).throw(AssertionError("should not probe")),
        )


def test_fetch_shards_skips_oversized_before_get(sandbox, monkeypatch):
    import sys
    import types
    pyarrow = types.ModuleType("pyarrow")
    pyarrow.__path__ = []
    parquet = types.ModuleType("pyarrow.parquet")
    class MockParquet:
        schema_arrow = types.SimpleNamespace(names=v.COLUMNS)
        def __init__(self, _): pass
        def iter_batches(self, **kwargs):
            yield types.SimpleNamespace(to_pylist=lambda: [row()])
    parquet.ParquetFile = MockParquet
    monkeypatch.setitem(sys.modules, "pyarrow", pyarrow)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", parquet)
    local, reports, _ = sandbox
    paths = [shard(i) for i in range(10)]
    downloads = []
    def fake_download(remote, dest, max_bytes):
        downloads.append(remote)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if remote.startswith("crawl-data/"):
            data = gzip.compress("\n".join(paths).encode())
        else:
            assert remote == paths[4]
            data = b"FAKEPARQUET"
        dest.write_bytes(data)
        return len(data)
    monkeypatch.setattr(v, "bounded_download", fake_download)
    monkeypatch.setattr(v, "probe_shard_size", lambda p: (700 if p == paths[5] else 200) * v.MiB)
    monkeypatch.setattr(v, "iter_parquet_batches", mock_batches([row()]))
    result, output_reports = v.acquire_and_sample(
        crawl=CRAWL, destination=local / "v10c" / "new.csv.gz", rights=RIGHTS,
        num_shards=1, max_shard_mb=500, max_total_mb=600,
        max_output_rows=10000, max_per_domain=5, max_scanned=300000,
        report_dir=reports,
    )
    assert result["candidate_rows"] == 1
    assert downloads == [f"crawl-data/{CRAWL}/cc-index-table.paths.gz", paths[4]]
    assert len(read_csv(local / "v10c" / "new.csv.gz")) == 1
    assert not (local / "v10c" / "temporary" / CRAWL / "shard-01.parquet").exists()
    assert json.loads(output_reports[1].read_text())["not_benign_ground_truth"] is True


def test_fetch_shards_all_too_big_leaves_no_url_output(sandbox, monkeypatch):
    import sys
    import types
    pyarrow = types.ModuleType("pyarrow")
    pyarrow.__path__ = []
    monkeypatch.setitem(sys.modules, "pyarrow", pyarrow)
    monkeypatch.setitem(sys.modules, "pyarrow.parquet", types.ModuleType("pyarrow.parquet"))
    local, reports, _ = sandbox
    paths = [shard(i) for i in range(10)]
    downloads = []
    def fake_download(remote, dest, max_bytes):
        downloads.append(remote)
        assert remote.startswith("crawl-data/")
        dest.parent.mkdir(parents=True, exist_ok=True)
        data = gzip.compress("\n".join(paths).encode())
        dest.write_bytes(data)
        return len(data)
    monkeypatch.setattr(v, "bounded_download", fake_download)
    monkeypatch.setattr(v, "probe_shard_size", lambda p: 900 * v.MiB)
    with pytest.raises(v.SourceFailure, match="No size-compatible"):
        v.acquire_and_sample(
            crawl=CRAWL, destination=local / "v10c" / "new.csv.gz", rights=RIGHTS,
            num_shards=1, max_shard_mb=500, max_total_mb=600,
            max_output_rows=10000, max_per_domain=5, max_scanned=300000,
            report_dir=reports,
        )
    assert downloads == [f"crawl-data/{CRAWL}/cc-index-table.paths.gz"]
    assert not (local / "v10c" / "new.csv.gz").exists()
    assert not (local / "v10c" / "temporary" / CRAWL / "index-manifest.paths.gz").exists()
