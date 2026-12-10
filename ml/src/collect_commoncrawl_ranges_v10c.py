"""PhishGuard V10C-R: sample Common Crawl's Parquet URL Index via HTTPS byte ranges.

Designed for huge individual shards: reads Parquet footers and ONLY required
column chunks from a bounded number of row groups, rather than downloading a
complete shard. Requires installed PyArrow. Never opens URLs listed in the
index; all HTTP requests target data.commoncrawl.org. Indexed HTML is UNLABELED.

Acquisition reports exclude complete URLs. Output URLs stay in ignored local
candidate_sources. Does not read the user's train/validation/test data.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import re
import urllib.error
import urllib.request
from collections import Counter, OrderedDict
from pathlib import Path

import collect_commoncrawl_bulk_v10c as base

MiB = 1024 * 1024
RANGE_RE = re.compile(r"bytes (\d+)-(\d+)/(\d+)$")


class NetworkBudget:
    def __init__(self, total_bytes: int, max_gets: int):
        if total_bytes < 1 or max_gets < 1:
            raise ValueError("Positive byte and request budgets required")
        self.total_bytes = total_bytes
        self.max_gets = max_gets
        self.bytes_used = 0
        self.range_requests = 0

    def reserve(self, size: int):
        if size <= 0 or self.bytes_used + size > self.total_bytes:
            raise base.SourceFailure(
                f"Network-byte budget exhausted ({self.bytes_used // MiB} MiB used); "
                "reduce --row-groups or increase --max-network-mb deliberately"
            )
        if self.range_requests >= self.max_gets:
            raise base.SourceFailure("Range request budget reached; adjust --max-range-requests deliberately")
        self.range_requests += 1
        self.bytes_used += size  # reserved, not actual transfer; upper bound


class HTTPRangeReader(io.RawIOBase):
    """Seekable virtual file backed by strictly verified HTTPS 206 responses.

    At most `cache_blocks` blocks in memory; no downloaded whole Parquet file.
    A server that ignores Range is rejected BEFORE its body is downloaded.
    """

    def __init__(self, shard: str, budget: NetworkBudget, *, opener=None,
                 block_bytes: int = 2 * MiB, cache_blocks: int = 4, known_size: int | None = None):
        super().__init__()
        self.cache: OrderedDict[int, bytes] = OrderedDict()  # close-safe on invalid init
        m = re.fullmatch(
            r"cc-index/table/cc-main/warc/crawl=(CC-MAIN-\d{4}-\d{2})/subset=warc/[\w.-]+\.parquet",
            shard,
        )
        if not m or not base.valid_shard_path(shard, m.group(1)):
            raise ValueError("Unapproved Common Crawl shard path")
        if block_bytes < 4096 or block_bytes > 8 * MiB or not 1 <= cache_blocks <= 16:
            raise ValueError("Invalid range block/cache settings")
        self.shard = shard
        self.budget = budget
        self.opener = opener or urllib.request.build_opener(base._NoRedirect(), urllib.request.ProxyHandler({}))
        self.size = known_size if known_size is not None else base.probe_shard_size(shard, opener=self.opener)
        if not isinstance(self.size, int) or self.size <= 0:
            raise base.SourceFailure("Unusable Parquet file size")
        self.block_bytes = block_bytes
        self.cache_blocks = cache_blocks
        self.pos = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        self._checkClosed()
        return self.pos

    def seek(self, offset, whence=io.SEEK_SET):
        self._checkClosed()
        if whence == io.SEEK_SET:
            pos = offset
        elif whence == io.SEEK_CUR:
            pos = self.pos + offset
        elif whence == io.SEEK_END:
            pos = self.size + offset
        else:
            raise ValueError("Invalid seek mode")
        if pos < 0:
            raise ValueError("Negative seek position")
        self.pos = pos
        return self.pos

    def _block(self, index: int) -> bytes:
        if index in self.cache:
            self.cache.move_to_end(index)
            return self.cache[index]
        start = index * self.block_bytes
        stop = min(self.size, start + self.block_bytes) - 1
        expected = stop - start + 1
        self.budget.reserve(expected)
        request = urllib.request.Request(
            base.DATA_HOST + self.shard,
            headers={"User-Agent": base.UA, "Accept": "application/octet-stream",
                     "Range": f"bytes={start}-{stop}", "Accept-Encoding": "identity"},
        )
        try:
            with self.opener.open(request, timeout=60) as response:
                if response.status != 206:
                    raise base.SourceFailure(
                        f"Server ignored HTTPS byte range (HTTP {response.status}); "
                        "refusing whole-shard download"
                    )
                cr = RANGE_RE.fullmatch(response.headers.get("Content-Range", ""))
                if not cr or tuple(map(int, cr.groups())) != (start, stop, self.size):
                    raise base.SourceFailure("Unexpected Content-Range; refusing archive response")
                body = response.read(expected + 1)
                if len(body) != expected:
                    raise base.SourceFailure("Truncated/oversized HTTP Range response")
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
            raise base.SourceFailure(
                f"Common Crawl range read failed: HTTP {getattr(exc, 'code', 'network')}; "
                "do not aggressively retry 429/503"
            ) from exc
        self.cache[index] = body
        self.cache.move_to_end(index)
        if len(self.cache) > self.cache_blocks:
            self.cache.popitem(last=False)
        return body

    def read(self, size=-1):
        self._checkClosed()
        if size is None or size < 0:
            size = max(0, self.size - self.pos)
        if self.pos >= self.size or size == 0:
            return b""
        n = min(size, self.size - self.pos)
        # Avoid an unbounded allocation if a Parquet implementation attempts
        # to read the whole remote file despite the column projection.
        if n > self.budget.total_bytes:
            raise base.SourceFailure("Parquet requested more bytes than the bounded total budget")
        parts = []
        remaining = n
        while remaining:
            block_idx, block_offset = divmod(self.pos, self.block_bytes)
            block = self._block(block_idx)
            fragment = block[block_offset:block_offset + remaining]
            parts.append(fragment)
            self.pos += len(fragment)
            remaining -= len(fragment)
        return b"".join(parts)

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)

    def close(self):
        self.cache.clear()
        super().close()


def iter_remote_batches(shard: str, budget: NetworkBudget, *, row_groups: int, opener=None):
    """A bounded number of Parquet row groups; only the V10C index columns."""
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Install PyArrow in .venv: python -m pip install 'pyarrow>=17,<24'") from exc
    with HTTPRangeReader(shard, budget, opener=opener) as stream:
        parquet = pq.ParquetFile(stream, pre_buffer=False)
        missing = set(base.COLUMNS) - set(parquet.schema_arrow.names)
        if missing:
            raise base.SourceFailure(f"Missing required Common Crawl Parquet columns: {sorted(missing)}")
        for record_batch in parquet.iter_batches(
            row_groups=list(range(min(row_groups, parquet.num_row_groups))),
            columns=list(base.COLUMNS), batch_size=2048, use_threads=False,
        ):
            yield record_batch.to_pylist()


def sample_paths(paths: list[str], destination: Path, *, crawl: str, rights: str,
                 max_output_rows: int, max_scanned: int, max_per_domain: int,
                 row_groups: int, budget: NetworkBudget, report_dir: Path,
                 iterator_factory=iter_remote_batches):
    """Write V10B-compatible CSV.GZ; test seam accepts synthetic row iterators."""
    base.check_crawl(crawl)
    if not paths or not rights or len(rights.strip()) < 12:
        raise ValueError("Nonempty paths and an explicit rights statement required")
    if min(max_output_rows, max_scanned, max_per_domain, row_groups) < 1 or row_groups > 8:
        raise ValueError("Invalid sampling limits")
    base.require_inside(destination, base.LOCAL)
    if not destination.name.lower().endswith(".csv.gz"):
        raise ValueError("Output must be CSV.GZ")
    tmp = Path(str(destination) + ".partial")
    if destination.exists() or tmp.exists():
        raise FileExistsError("Output or partial exists; choose a fresh filename")
    if report_dir.resolve() != base.REPORTS.resolve():
        raise ValueError("Aggregate reports must remain in ml/reports")
    if len(set(paths)) != len(paths):
        raise ValueError("Duplicate index shards")
    for path in paths:
        if not base.valid_shard_path(path, crawl):
            raise ValueError("Manifest contains disallowed shard path")
    counts = Counter()
    domains: dict[str, int] = {}
    per_shard = []
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with gzip.open(tmp, "wt", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=base.OUTPUT_FIELDS)
            writer.writeheader()
            for i, remote in enumerate(paths):
                start_scanned = counts["scanned"]
                start_emitted = counts["emitted"]
                # Spread per-shard quotas; no hard dependence on data file size.
                left = len(paths) - i
                remaining_rows = max_output_rows - counts["emitted"]
                remaining_scanned = max_scanned - counts["scanned"]
                per_emit = max(1, (remaining_rows + left - 1) // left)
                per_scan = max(1, (remaining_scanned + left - 1) // left)
                if not remaining_rows or not remaining_scanned:
                    break
                iterator = iterator_factory(remote, budget, row_groups=row_groups)
                try:
                    base.feed_rows(iterator, writer, domains, counts,
                                   max_per_domain=max_per_domain,
                                   max_output_rows=min(max_output_rows, start_emitted + per_emit),
                                   max_scanned=min(max_scanned, start_scanned + per_scan))
                finally:
                    close = getattr(iterator, "close", None)
                    if close:
                        close()
                per_shard.append({"shard": Path(remote).name,
                                  "scanned": counts["scanned"] - start_scanned,
                                  "emitted": counts["emitted"] - start_emitted})
                if counts["emitted"] >= max_output_rows or counts["scanned"] >= max_scanned:
                    break
        if not counts["emitted"]:
            raise base.SourceFailure("No eligible URL candidates among selected row groups")
        digest = base.digest_file(tmp)
        prefix = f"commoncrawl_v10c_range_{crawl}_{digest[:12]}"
        report_dir.mkdir(parents=True, exist_ok=True)
        summary_path = report_dir / f"{prefix}_summary.csv"
        manifest_path = report_dir / f"{prefix}_manifest.json"
        if summary_path.exists() or manifest_path.exists():
            raise FileExistsError("Aggregate reports already exist for this output")
        tmp.replace(destination)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    summary = {
        "crawl": crawl, "scanned_rows": int(counts["scanned"]),
        "candidate_rows": int(counts["emitted"]),
        "distinct_index_registered_domains": len(domains),
        "url_with_query": int(counts["with_query"]),
        "index_shards_read": len(per_shard),
        "download_reserved_mib": round(budget.bytes_used / MiB, 2),
        "max_network_mib": round(budget.total_bytes / MiB, 2),
        "range_get_requests": budget.range_requests,
        "confirmed_benign_labels": 0, "training_rows_added": 0,
    }
    manifest = {
        "kind": "phishguard_v10c_https_range_parquet_sample",
        "crawl": crawl,
        "sampled_shards": per_shard,
        "output_sha256": base.digest_file(destination),
        "source": "https://commoncrawl.org/url-index",
        "rights_declaration_unverified": rights.strip(),
        "network_data_budget_bytes": budget.total_bytes,
        "range_requests_used": budget.range_requests,
        "data_bytes_reserved": budget.bytes_used,
        "full_parquet_shards_downloaded": False,
        "read_parquet_row_groups_max_each": row_groups,
        "index_html_candidates_are_not_benign_labels": True,
        "labels_independently_verified": False,
        "train_validation_test_accessed": False,
        "model_trained": False,
        "network_target_only": base.DATA_HOST,
        "no_urls_in_aggregate_reports": True,
        "sample_not_representative_random_sample": True,
        "note": "V10B normalization is required before V10A staging. Review cross-source domain conflicts and source-event timestamps before training.",
    }
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary, [summary_path, manifest_path]


def acquire_sample(*, crawl: str, destination: Path, rights: str,
                   shards: int, row_groups: int, max_network_mb: int,
                   max_range_requests: int, max_scanned: int, max_output_rows: int,
                   max_per_domain: int):
    base.check_crawl(crawl)
    if not 1 <= shards <= 8 or not 1 <= row_groups <= 8:
        raise ValueError("Choose 1–8 shards and 1–8 row groups each")
    if max_network_mb < 8 or max_range_requests < 10:
        raise ValueError("Set a budget of >=8 MiB and >=10 range requests")
    base.require_inside(destination, base.LOCAL)
    if destination.exists() or Path(str(destination) + ".partial").exists():
        raise FileExistsError("Output already exists")
    try:
        import pyarrow.parquet  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("PyArrow is needed: .\\.venv\\Scripts\\python.exe -m pip install 'pyarrow>=17,<24'") from exc
    budget = NetworkBudget(max_network_mb * MiB, max_range_requests)
    manifest_path = base.LOCAL / "v10c" / "temporary" / crawl / "manifest.range.paths.gz"
    if manifest_path.exists():
        raise FileExistsError("Temporary manifest remains; inspect before retrying")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        manifest_len = base.bounded_download(f"crawl-data/{crawl}/cc-index-table.paths.gz", manifest_path, 3 * MiB)
        if budget.bytes_used + manifest_len > budget.total_bytes:
            raise base.SourceFailure("Manifest exceeds network budget")
        budget.bytes_used += manifest_len
        candidates = base.parse_manifest(manifest_path.read_bytes(), crawl)
        selection = base.spread_select(candidates, shards)
        print(f"Manifest: {len(candidates)} Parquet shards; using HTTP Range on {len(selection)} shards.", flush=True)
        return sample_paths(selection, destination, crawl=crawl, rights=rights,
                            max_scanned=max_scanned, max_output_rows=max_output_rows,
                            max_per_domain=max_per_domain, row_groups=row_groups,
                            budget=budget, report_dir=base.REPORTS)
    finally:
        manifest_path.unlink(missing_ok=True)
        try:
            manifest_path.parent.rmdir()
        except OSError:
            pass


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crawl", default="CC-MAIN-2026-47")
    parser.add_argument("--rights", required=True)
    parser.add_argument("--output", type=Path, default=base.LOCAL / "v10c" / "commoncrawl_v10c_range_raw.csv.gz")
    parser.add_argument("--shards", type=int, default=2)
    parser.add_argument("--row-groups", type=int, default=1)
    parser.add_argument("--max-network-mb", type=int, default=150)
    parser.add_argument("--max-range-requests", type=int, default=300)
    parser.add_argument("--max-scanned", type=int, default=100_000)
    parser.add_argument("--max-output-rows", type=int, default=10_000)
    parser.add_argument("--max-per-domain", type=int, default=5)
    args = parser.parse_args(argv)
    try:
        summary, paths = acquire_sample(
            crawl=args.crawl, destination=args.output, rights=args.rights,
            shards=args.shards, row_groups=args.row_groups,
            max_network_mb=args.max_network_mb,
            max_range_requests=args.max_range_requests,
            max_scanned=args.max_scanned, max_output_rows=args.max_output_rows,
            max_per_domain=args.max_per_domain,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"V10C-Range stopped safely: {exc}\n")
    print("PHISHGUARD V10C-R — COMMON CRAWL PARTIAL PARQUET SAMPLING")
    for key, value in summary.items():
        print(f"{key}: {value}")
    print("These are unlabeled URL candidates, NOT independently verified benign data.")
    print(f"Local URL-level output (DO NOT COMMIT): {args.output}")
    for path in paths:
        print(f"Aggregate report: {path}")


if __name__ == "__main__":
    main()
