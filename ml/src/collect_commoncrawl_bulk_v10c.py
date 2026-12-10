"""PhishGuard AI V10C — bounded bulk sampling from Common Crawl's Parquet URL Index.

Reads only a fixed Common Crawl data host (optional explicit network mode), never
visits indexed websites. Outputs a local ignored CSV.GZ compatible with the V10B
Common Crawl adapter; successful HTML captures are UNLABELED, never benign truth.
This is a candidate acquisition experiment, not a training/evaluation step.

For *large* Common Crawl exploration the Foundation recommends the URL Index
(Parquet) rather than hammering the rate-limited CDX API. See commoncrawl.org/faq.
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
from collections import Counter
from datetime import datetime, timezone
from ipaddress import ip_address
from pathlib import Path
from urllib.parse import urlsplit

BASE = Path(__file__).resolve().parents[1]
LOCAL = BASE / "data" / "candidate_sources"
REPORTS = BASE / "reports"
DATA_HOST = "https://data.commoncrawl.org/"
UA = "PhishGuardAI-URL-Research/0.1 (+https://github.com/Sergiito13/phishguard-ai)"
CRAWL_PATTERN = re.compile(r"^CC-MAIN-\d{4}-\d{2}$")
PARQUET_PREFIX = "cc-index/table/cc-main/warc/"
COLUMNS = ("url", "url_host_registered_domain", "fetch_status", "content_mime_type", "fetch_time")
OUTPUT_FIELDS = ("url", "fetch_status", "content_mime_type", "fetch_time")
MAX_URL_LENGTH = 2048
VALID_MIME = {"text/html", "application/xhtml+xml"}
MiB = 1024 * 1024


class SourceFailure(ValueError):
    """The selected source file cannot be safely sampled."""


def require_inside(path: Path, parent: Path) -> None:
    if not path.resolve().is_relative_to(parent.resolve()):
        raise ValueError(f"Path must remain within ignored {parent}")


def check_crawl(crawl: str) -> None:
    if not CRAWL_PATTERN.fullmatch(crawl):
        raise ValueError("Invalid crawl ID; expected CC-MAIN-YYYY-NN")


def valid_shard_path(path: str, crawl: str) -> bool:
    check_crawl(crawl)
    prefix = f"{PARQUET_PREFIX}crawl={crawl}/subset=warc/"
    return (path.startswith(prefix) and
            bool(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*\.parquet", path[len(prefix):])))


def parse_manifest(blob: bytes, crawl: str) -> list[str]:
    check_crawl(crawl)
    if len(blob) > 3 * MiB:
        raise SourceFailure("Manifest too large")
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(blob)) as compressed:
            raw_bytes = compressed.read(8 * MiB + 1)
        if len(raw_bytes) > 8 * MiB:
            raise SourceFailure("Manifest decompressed beyond allowed size")
        raw = raw_bytes.decode("utf-8-sig")
    except (OSError, EOFError, UnicodeError) as exc:
        raise SourceFailure("Cannot decode Common Crawl manifest") from exc
    paths = []
    seen = set()
    for line in raw.splitlines():
        line = line.strip()
        if valid_shard_path(line, crawl) and line not in seen:
            paths.append(line)
            seen.add(line)
    if not paths:
        raise SourceFailure("No WARC Parquet index shards found for chosen crawl")
    return sorted(paths)


def spread_select(items: list[str], count: int) -> list[str]:
    if count < 1 or not items:
        raise ValueError("Positive shard count and nonempty index required")
    n = min(count, len(items))
    return [items[(2 * i + 1) * len(items) // (2 * n)] for i in range(n)]


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: ARG002
        raise SourceFailure("Common Crawl redirect denied")


def bounded_download(remote_path: str, destination: Path, max_bytes: int, *, opener=None) -> int:
    """Request a prevalidated Common Crawl path; never follow redirects."""
    if max_bytes <= 0 or not remote_path.startswith("crawl-data/") and not remote_path.startswith(PARQUET_PREFIX):
        raise ValueError("Only Common Crawl data paths with a positive byte limit")
    if remote_path.startswith("crawl-data/") and not re.fullmatch(r"crawl-data/CC-MAIN-\d{4}-\d{2}/cc-index-table\.paths\.gz", remote_path):
        raise ValueError("Only official index manifest paths allowed")
    if remote_path.startswith(PARQUET_PREFIX) and not re.fullmatch(
            r"cc-index/table/cc-main/warc/crawl=CC-MAIN-\d{4}-\d{2}/subset=warc/[\w.-]+\.parquet", remote_path):
        raise ValueError("Only WARC Parquet shard paths allowed")
    if destination.exists():
        raise FileExistsError(destination)
    opener = opener or urllib.request.build_opener(_NoRedirect(), urllib.request.ProxyHandler({}))
    request = urllib.request.Request(DATA_HOST + remote_path, headers={"User-Agent": UA, "Accept": "application/octet-stream"})
    written = 0
    try:
        with opener.open(request, timeout=60) as response:
            if response.status != 200:
                raise SourceFailure(f"Archive returned HTTP {response.status}")
            reported_length = response.headers.get("Content-Length")
            if reported_length and int(reported_length) > max_bytes:
                raise SourceFailure("Archive file exceeds configured per-download limit")
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("xb") as out:
                while True:
                    chunk = response.read(min(MiB, max_bytes - written + 1))
                    if not chunk:
                        break
                    written += len(chunk)
                    if written > max_bytes:
                        raise SourceFailure("Archive file exceeded byte limit while streaming")
                    out.write(chunk)
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
        destination.unlink(missing_ok=True)
        code = getattr(exc, "code", None)
        raise SourceFailure(f"Common Crawl request failed (HTTP {code or 'network'}); stop and retry another day if 429/503") from exc
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    if written == 0:
        destination.unlink(missing_ok=True)
        raise SourceFailure("Empty archive download")
    return written


def probe_shard_size(remote_path: str, *, opener=None) -> int:
    """Validate a Common Crawl Parquet size with HEAD, before downloading bytes.

    Never visits listed websites. Fail closed if the server doesn't provide an
    exact Content-Length; a GET is independently bounded by bounded_download.
    """
    match = re.fullmatch(
        r"cc-index/table/cc-main/warc/crawl=(CC-MAIN-\d{4}-\d{2})/subset=warc/[\w.-]+\.parquet",
        remote_path,
    )
    if match is None or not valid_shard_path(remote_path, match.group(1)):
        raise ValueError("Not an approved Common Crawl WARC Parquet shard")
    opener = opener or urllib.request.build_opener(_NoRedirect(), urllib.request.ProxyHandler({}))
    request = urllib.request.Request(
        DATA_HOST + remote_path,
        headers={"User-Agent": UA, "Accept": "application/octet-stream"},
        method="HEAD",
    )
    try:
        with opener.open(request, timeout=30) as response:
            if response.status != 200:
                raise SourceFailure(f"HEAD request returned HTTP {response.status}")
            value = response.headers.get("Content-Length")
            if value is None or not value.isdecimal() or int(value) < 1:
                raise SourceFailure("Missing/invalid Parquet Content-Length in HEAD response")
            return int(value)
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError) as exc:
        code = getattr(exc, "code", None)
        raise SourceFailure(
            f"Common Crawl HEAD request failed (HTTP {code or 'network'}); "
            "do not aggressively retry rate limits"
        ) from exc


def _nearby_positions(center: int, begin: int, end: int, *, max_probes: int) -> list[int]:
    """Look near the originally chosen shard, expanding to avoid a large one.

    Every slot stays in its own region of the sorted manifest, so multi-shard
    sampling still covers distinct index regions. At most max_probes HEADs.
    """
    result: list[int] = []
    seen: set[int] = set()
    offsets = [0]
    shift = 1
    while len(offsets) < max_probes * 2 + 1:
        offsets.extend([-shift, shift])
        shift *= 2
    for delta in offsets:
        index = center + delta
        if begin <= index < end and index not in seen:
            result.append(index)
            seen.add(index)
            if len(result) >= max_probes:
                break
    return result


def plan_shards_with_size_probe(
    paths: list[str], num_shards: int, *, max_shard_bytes: int,
    remaining_budget: int, max_probes_per_shard: int = 17, prober=None,
) -> list[tuple[str, int]]:
    """Find size-compatible shards without downloading oversized Parquet files.

    HEAD requests are bounded and sequential. If the archive changes between
    HEAD and GET, the GET still has its original hard byte limit.
    """
    if (not paths or not 1 <= num_shards <= len(paths)
            or max_shard_bytes < 1 or remaining_budget < 1
            or not 1 <= max_probes_per_shard <= 50):
        raise ValueError("Invalid Common Crawl size-probe limits")
    prober = prober or probe_shard_size
    result: list[tuple[str, int]] = []
    for i in range(num_shards):
        begin = i * len(paths) // num_shards
        end = (i + 1) * len(paths) // num_shards
        center = (begin + end) // 2
        for index in _nearby_positions(center, begin, end, max_probes=max_probes_per_shard):
            remote = paths[index]
            # This also protects direct usage with a non-manifest list.
            if not re.fullmatch(
                r"cc-index/table/cc-main/warc/crawl=CC-MAIN-\d{4}-\d{2}/subset=warc/[\w.-]+\.parquet",
                remote,
            ):
                raise SourceFailure("Invalid shard path in manifest selection")
            size = prober(remote)
            if not isinstance(size, int) or size <= 0:
                raise SourceFailure("Invalid Parquet size from HEAD probe")
            if size <= min(max_shard_bytes, remaining_budget):
                result.append((remote, size))
                remaining_budget -= size
                break
        else:
            raise SourceFailure(
                f"No size-compatible Common Crawl Parquet shard after "
                f"{max_probes_per_shard} HEAD probes for region {i + 1}/{num_shards}; "
                f"budget left {remaining_budget // MiB} MiB. "
                "Increase --max-shard-mb / --max-total-mb only if you have disk capacity. "
                "No Parquet files were downloaded."
            )
    return result


def usable_url(value: object, registered: object) -> tuple[str, str, bool, bool] | None:
    """Structural screening only; indexed domain metadata is not a benign label."""
    if not isinstance(value, str) or not isinstance(registered, str):
        return None
    if not (1 <= len(value) <= MAX_URL_LENGTH) or any(ord(c) < 33 or ord(c) == 127 for c in value):
        return None
    try:
        parsed = urlsplit(value)
        host = parsed.hostname
        _ = parsed.port
        if (parsed.scheme.lower() not in {"http", "https"} or not host or
                parsed.username is not None or parsed.password is not None):
            return None
        host = host.encode("idna").decode("ascii").lower()
        reg = registered.encode("idna").decode("ascii").lower()
        if ("." not in reg or not (host == reg or host.endswith("." + reg)) or
                any(not x or x.startswith("-") or x.endswith("-") for x in host.split("."))):
            return None
        try:
            ip_address(host)
        except ValueError:
            pass
        else:
            return None
    except (UnicodeError, ValueError, OverflowError):
        return None
    if not parsed.path.strip("/"):
        return None  # preferentially collect the benign-path hard-negative *candidates*
    return value, reg, True, bool(parsed.query)


def timestamp_utc(value: object) -> str | None:
    """Accept Arrow timestamps or ISO timestamps; no future dates."""
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    else:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    dt = dt.astimezone(timezone.utc)
    if dt.year < 1990 or dt.date() > datetime.now(timezone.utc).date():
        return None
    return dt.isoformat()


def feed_rows(batches, writer, domain_counts: dict[str, int], counts: Counter, *,
              max_per_domain: int, max_output_rows: int, max_scanned: int) -> bool:
    """Read a bounded batch iterator, writing unlabeled, diverse candidate URLs.

    Return True when global output/scan limit reached.
    """
    if counts["scanned"] >= max_scanned or counts["emitted"] >= max_output_rows:
        return True
    for rows in batches:
        for row in rows:
            if counts["scanned"] >= max_scanned or counts["emitted"] >= max_output_rows:
                return True
            counts["scanned"] += 1
            if row.get("fetch_status") not in (200, "200"):
                counts["skipped_status"] += 1
                continue
            mime = str(row.get("content_mime_type") or "").split(";", 1)[0].lower().strip()
            if mime not in VALID_MIME:
                counts["skipped_mime"] += 1
                continue
            parsed = usable_url(row.get("url"), row.get("url_host_registered_domain"))
            if parsed is None:
                counts["skipped_url_or_root"] += 1
                continue
            url, domain, _, has_query = parsed
            ts = timestamp_utc(row.get("fetch_time"))
            if ts is None:
                counts["skipped_timestamp"] += 1
                continue
            if domain_counts.get(domain, 0) >= max_per_domain:
                counts["skipped_domain_cap"] += 1
                continue
            domain_counts[domain] = domain_counts.get(domain, 0) + 1
            writer.writerow({"url": url, "fetch_status": "200", "content_mime_type": mime,
                             "fetch_time": ts})
            counts["emitted"] += 1
            counts["with_query"] += int(has_query)
    return False


def iter_parquet_batches(path: Path):
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("Install PyArrow: .\\.venv\\Scripts\\python.exe -m pip install 'pyarrow>=17,<24'") from exc
    parquet = pq.ParquetFile(path)
    missing = set(COLUMNS) - set(parquet.schema_arrow.names)
    if missing:
        raise SourceFailure(f"Missing required Common Crawl Parquet columns: {sorted(missing)}")
    for record_batch in parquet.iter_batches(columns=list(COLUMNS), batch_size=2048):
        yield record_batch.to_pylist()


def digest_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(MiB), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sample_local_shards(paths: list[Path], destination: Path, *, crawl: str,
                        max_per_domain: int, max_output_rows: int, max_scanned: int,
                        report_dir: Path, network_used: bool, names: list[str] | None = None,
                        rights: str, iterator_factory=iter_parquet_batches) -> tuple[dict, list[Path]]:
    check_crawl(crawl)
    if not paths or min(max_per_domain, max_output_rows, max_scanned) < 1:
        raise ValueError("Positive limits and >=1 Parquet file required")
    if not rights or len(rights.strip()) < 12:
        raise ValueError("Explicit source rights statement required")
    if report_dir.resolve() != REPORTS.resolve():
        raise ValueError("Reports must stay in ml/reports")
    require_inside(destination, LOCAL)
    if not destination.name.lower().endswith(".csv.gz"):
        raise ValueError("Expected .csv.gz output")
    if destination.exists():
        raise FileExistsError("Output exists: choose a different --output")
    tmp = Path(str(destination) + ".partial")
    if tmp.exists():
        raise FileExistsError("Partial output exists: inspect manually")
    if len(set(p.resolve() for p in paths)) != len(paths):
        raise ValueError("Duplicated local shard paths")
    for p in paths:
        require_inside(p, LOCAL)
        if not p.is_file() or p.suffix.lower() != ".parquet":
            raise ValueError("Expected a local .parquet file in ignored data folder")
    names = names or [p.name for p in paths]
    if len(names) != len(paths):
        raise ValueError("Manifest names must align with input shards")
    counts: Counter = Counter()
    domain_counts: dict[str, int] = {}
    per_shard = []
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        with gzip.open(tmp, "wt", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
            writer.writeheader()
            for path, name in zip(paths, names):
                before = Counter(counts)
                # Reserve a portion of the scan/output budget for every shard
                # to avoid returning only the first alphabetical SURT range.
                shard_scan_cap = before["scanned"] + max(1, (max_scanned + len(paths) - 1) // len(paths))
                shard_emit_cap = before["emitted"] + max(1, (max_output_rows + len(paths) - 1) // len(paths))
                feed_rows(iterator_factory(path), writer, domain_counts, counts,
                          max_per_domain=max_per_domain,
                          max_output_rows=min(max_output_rows, shard_emit_cap),
                          max_scanned=min(max_scanned, shard_scan_cap))
                per_shard.append({"shard": Path(name).name, "scanned": counts["scanned"] - before["scanned"],
                                  "emitted": counts["emitted"] - before["emitted"]})
                if counts["scanned"] >= max_scanned or counts["emitted"] >= max_output_rows:
                    break
        if not counts["emitted"]:
            raise SourceFailure("No eligible HTML path candidates in sampled shards")
        tmp.replace(destination)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    output_digest = digest_file(destination)
    summary = {"crawl": crawl, "scanned_rows": int(counts["scanned"]),
               "candidate_rows": int(counts["emitted"]),
               "distinct_index_registered_domains": len(domain_counts),
               "url_with_query": int(counts["with_query"]),
               "shards_read": len(per_shard),
               **{k: int(v) for k, v in sorted(counts.items()) if k.startswith("skipped_")},
               "verified_benign_labels": 0, "training_rows_added": 0}
    manifest = {
        "kind": "phishguard_v10c_commoncrawl_url_index_candidate_sample",
        "crawl": crawl, "sampled_shards": per_shard,
        "output_file": destination.name, "output_sha256": output_digest,
        "source": "https://commoncrawl.org/url-index", "source_rights_declaration": rights.strip(),
        "rights_independently_verified": False,
        "candidate_definition": "HTTP 200 HTML with non-root path; source-reported registered domain",
        "not_benign_ground_truth": True, "labels_independently_verified": False,
        "no_train_validation_test_access": True, "no_model_training_or_deployment": True,
        "full_urls_only_in_ignored_local_csv": True, "network_used_for_archive_download_only": network_used,
        "sample_not_representative_random_sample": True,
        "limitations": "Source-indexed captures, not verified benign labels. Domain and URL order may bias sample. V10A will filter existing groups. Sample is not independent evaluation data.",
        "next_step": "Normalize using import_external_feeds_v10b.py commoncrawl --crawl, then stage with V10A and review rights/labels before training.",
    }
    report_dir.mkdir(parents=True, exist_ok=True)
    # Content-addressed report names avoid overwriting the first pilot when
    # running a larger crawl sample from the same monthly archive.
    prefix = f"commoncrawl_v10c_{crawl}_{output_digest[:12]}"
    summary_path = report_dir / f"{prefix}_summary.csv"
    manifest_path = report_dir / f"{prefix}_manifest.json"
    if summary_path.exists() or manifest_path.exists():
        raise FileExistsError("Reports for these candidate bytes already exist")
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary, [summary_path, manifest_path]


def acquire_and_sample(*, crawl: str, destination: Path, rights: str, num_shards: int,
                       max_shard_mb: int, max_total_mb: int, max_output_rows: int,
                       max_per_domain: int, max_scanned: int, report_dir: Path = REPORTS) -> tuple[dict, list[Path]]:
    """Explicit, sequential archive downloads; no CDX API calls."""
    check_crawl(crawl)
    if not 1 <= num_shards <= 12 or min(max_shard_mb, max_total_mb) < 1:
        raise ValueError("Choose 1–12 shards and positive download limits")
    if not rights or len(rights.strip()) < 12:
        raise ValueError("Review source rights and pass an explicit --rights statement")
    if not destination.name.lower().endswith(".csv.gz"):
        raise ValueError("Expected .csv.gz output")
    # Fail before downloading hundreds of MB if the optional Parquet reader
    # is not available in the user's venv.
    try:
        import pyarrow.parquet  # noqa: F401
    except ImportError as exc:
        raise RuntimeError("Install PyArrow before downloading: .\\.venv\\Scripts\\python.exe -m pip install 'pyarrow>=17,<24'") from exc
    require_inside(destination, LOCAL)
    if destination.exists() or Path(str(destination) + ".partial").exists():
        raise FileExistsError("Output or partial exists")
    # Cache only in ignored local data, and remove temporary Parquets afterwards.
    workspace = LOCAL / "v10c" / "temporary" / crawl
    manifest_tmp = workspace / "index-manifest.paths.gz"
    if manifest_tmp.exists():
        raise FileExistsError("Stale manifest cache: inspect v10c/temporary before starting")
    workspace.mkdir(parents=True, exist_ok=True)
    shards: list[Path] = []
    names: list[str] = []
    budget = max_total_mb * MiB
    try:
        length = bounded_download(f"crawl-data/{crawl}/cc-index-table.paths.gz", manifest_tmp, 3 * MiB)
        paths = parse_manifest(manifest_tmp.read_bytes(), crawl)
        budget -= length
        plan = plan_shards_with_size_probe(
            paths, num_shards, max_shard_bytes=max_shard_mb * MiB,
            remaining_budget=budget,
        )
        print(f"Common Crawl: {len(paths)} Parquet shards in manifest; "
              f"{len(plan)} selected by HEAD within byte limits.", flush=True)
        for i, (remote, reported_size) in enumerate(plan, start=1):
            path = workspace / f"shard-{i:02d}.parquet"
            cap = min(max_shard_mb * MiB, budget)
            if cap <= 0:
                raise SourceFailure("Global download budget exhausted")
            print(f"Downloading selected shard {i}/{len(plan)} "
                  f"({reported_size / MiB:.1f} MiB, limit {cap / MiB:.1f} MiB)...", flush=True)
            size = bounded_download(remote, path, cap)
            budget -= size
            shards.append(path)
            names.append(remote)
        return sample_local_shards(shards, destination, crawl=crawl,
                                   max_per_domain=max_per_domain, max_output_rows=max_output_rows,
                                   max_scanned=max_scanned, report_dir=report_dir,
                                   network_used=True, names=names, rights=rights)
    finally:
        for p in shards:
            p.unlink(missing_ok=True)
        manifest_tmp.unlink(missing_ok=True)
        try:
            workspace.rmdir()
        except OSError:
            pass


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--crawl", default="CC-MAIN-2026-47")
    parser.add_argument("--output", type=Path, default=LOCAL / "v10c" / "commoncrawl_v10c_raw.csv.gz")
    parser.add_argument("--rights", required=True, help="Accurate description of reviewed source conditions")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--fetch-shards", action="store_true", help="Explicitly fetch a few index Parquet shards from Common Crawl")
    source.add_argument("--local-parquet", action="append", type=Path, help="Process an existing local .parquet without network")
    parser.add_argument("--shards", type=int, default=2, help="Remote: 1–12 evenly distributed shards (default: 2)")
    parser.add_argument("--max-shard-mb", type=int, default=450)
    parser.add_argument("--max-total-mb", type=int, default=1000)
    parser.add_argument("--max-output-rows", type=int, default=100_000)
    parser.add_argument("--max-scanned", type=int, default=2_000_000)
    parser.add_argument("--max-per-domain", type=int, default=5)
    args = parser.parse_args(argv)
    try:
        if args.fetch_shards:
            summary, reports = acquire_and_sample(
                crawl=args.crawl, destination=args.output, rights=args.rights,
                num_shards=args.shards, max_shard_mb=args.max_shard_mb,
                max_total_mb=args.max_total_mb, max_output_rows=args.max_output_rows,
                max_per_domain=args.max_per_domain, max_scanned=args.max_scanned)
        else:
            summary, reports = sample_local_shards(
                args.local_parquet, args.output, crawl=args.crawl,
                max_per_domain=args.max_per_domain, max_output_rows=args.max_output_rows,
                max_scanned=args.max_scanned, report_dir=REPORTS,
                network_used=False, rights=args.rights)
    except (ValueError, OSError, RuntimeError) as exc:
        parser.exit(1, f"V10C stopped safely: {exc}\n")
    print("PHISHGUARD V10C — COMMON CRAWL BULK URL INDEX SAMPLE")
    for k, v in summary.items():
        print(f"{k}: {v}")
    print("No independently verified benign labels; no train/validation/test accessed.")
    print(f"Local URL-level output (DO NOT COMMIT): {args.output}")
    for p in reports:
        print(f"Aggregate report: {p}")


if __name__ == "__main__":
    main()
