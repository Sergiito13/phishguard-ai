"""PhishGuard AI V10B — convert *local* external index/feed CSVs into V10A candidates.

Two explicitly declared, source-specific adapters:
  phishtank: published online & verified phishing records (SOURCE-CLAIMED label=1).
  commoncrawl: successful HTML capture URLs (NO benign label is inferred).

Only local .csv/.csv.gz inputs. Never connects to the internet, resolves DNS,
visits phishing URLs, loads TRAIN/VALIDATION/TEST, or fits/deploys a model.
Output remains in ignored ml/data/candidate_sources/. Reports contain no URLs.
The user must inspect and supply an explicit source-rights declaration. This
script cannot verify that a declaration or the upstream labels are accurate.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
from collections import Counter
from contextlib import contextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

BASE = Path(__file__).resolve().parents[1]
LOCAL = BASE / "data" / "candidate_sources"
REPORTS = BASE / "reports"
SCHEMA = ("url", "source_id", "source_reference", "license", "collected_at",
          "label", "label_status", "source_event_time")
REQUIRED = {
    "phishtank": {"phish_id", "url", "verified", "online", "verification_time"},
    "commoncrawl": {"url", "fetch_status", "content_mime_type", "fetch_time"},
}
SOURCE_URLS = {
    "phishtank": "https://phishtank.org/developer_info.php",
    "commoncrawl": "https://commoncrawl.org/url-index",
}
MAX_URL_LENGTH = 2048
CRAWL_PATTERN = re.compile(r"^CC-MAIN-\d{4}-\d{2}$")
BAD_RIGHTS = {"unknown", "tbd", "n/a", "none", "unreviewed", "pending", "todo", "replace_me"}


def require_local(path: Path) -> None:
    if not path.resolve().is_relative_to(LOCAL.resolve()):
        raise ValueError(f"Inputs/outputs must be inside ignored {LOCAL}")


def require_csv(path: Path) -> None:
    if not (path.name.lower().endswith(".csv") or path.name.lower().endswith(".csv.gz")):
        raise ValueError("Only .csv and .csv.gz inputs/outputs allowed")


@contextmanager
def open_text(path: Path, mode: str):
    if path.name.lower().endswith(".csv.gz"):
        # gzip opener tolerates e.g. .csv.gz.partial output via explicit use below.
        with gzip.open(path, mode, encoding="utf-8-sig" if "r" in mode else "utf-8", newline="") as handle:
            yield handle
    else:
        with path.open(mode, encoding="utf-8-sig" if "r" in mode else "utf-8", newline="") as handle:
            yield handle


def input_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def event_time(raw: str) -> str | None:
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        dt = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
        if dt.tzinfo is None:
            # CSV exports of Common Crawl may be SQL timestamps (UTC).
            dt = dt.replace(tzinfo=timezone.utc)
        dt = dt.astimezone(timezone.utc)
        if dt.date() > datetime.now(timezone.utc).date() or dt.year < 1990:
            return None
        return dt.isoformat()
    except (ValueError, OverflowError):
        return None


def basic_url_ok(url: object) -> bool:
    if not isinstance(url, str) or not 1 <= len(url) <= MAX_URL_LENGTH or any(ord(c) < 33 or ord(c) == 127 for c in url):
        return False
    try:
        p = urlsplit(url)
        _ = p.port
        if (p.scheme.lower() not in {"http", "https"} or not p.hostname
                or p.username is not None or p.password is not None):
            return False
        host = p.hostname.encode("idna").decode("ascii")
        return "." in host and not host.startswith(".") and ".." not in host
    except (UnicodeError, ValueError, OverflowError):
        return False


def validate_settings(kind: str, input_file: Path, output_file: Path, rights: str,
                      *, crawl: str | None, collected_on: date, max_input_rows: int | None,
                      max_output_rows: int | None) -> str:
    if kind not in REQUIRED:
        raise ValueError("Unknown adapter")
    require_local(input_file)
    require_local(output_file)
    require_csv(input_file)
    require_csv(output_file)
    if input_file.resolve() == output_file.resolve():
        raise ValueError("Output cannot overwrite input")
    if not input_file.is_file():
        raise FileNotFoundError(input_file)
    if output_file.exists() or Path(str(output_file) + ".partial").exists():
        raise FileExistsError("Output/partial exists; choose a fresh output filename")
    if not isinstance(rights, str) or len(rights.strip()) < 12 or rights.strip().lower() in BAD_RIGHTS:
        raise ValueError("An explicit, non-placeholder rights declaration is required")
    if collected_on > datetime.now(timezone.utc).date():
        raise ValueError("Collection date cannot be in future")
    if any(n is not None and n < 1 for n in (max_input_rows, max_output_rows)):
        raise ValueError("Row limits must be positive")
    if kind == "commoncrawl":
        if not crawl or not CRAWL_PATTERN.fullmatch(crawl):
            raise ValueError("Common Crawl requires --crawl CC-MAIN-YYYY-NN")
        return "cc_" + crawl.removeprefix("CC-MAIN-").replace("-", "_")
    if crawl is not None:
        raise ValueError("Do not pass --crawl with PhishTank")
    return "phishtank_online_valid"


def adapt_record(kind: str, row: dict, counts: Counter) -> tuple[str, str, str] | None:
    url = row.get("url")
    if not basic_url_ok(url):
        counts["skipped_invalid_url"] += 1
        return None
    if kind == "phishtank":
        if row.get("verified", "").strip().lower() != "yes" or row.get("online", "").strip().lower() != "yes":
            counts["skipped_not_verified_and_online"] += 1
            return None
        phish_id = str(row.get("phish_id", "")).strip()
        if not phish_id.isdigit() or int(phish_id) < 1:
            counts["skipped_invalid_phish_id"] += 1
            return None
        ts = event_time(row.get("verification_time", ""))
        if ts is None:
            counts["skipped_invalid_source_time"] += 1
            return None
        return url, "1", ts
    if str(row.get("fetch_status", "")).strip() != "200":
        counts["skipped_http_status"] += 1
        return None
    content_type = str(row.get("content_mime_type", "")).strip().lower().split(";", 1)[0].strip()
    if content_type not in {"text/html", "application/xhtml+xml"}:
        counts["skipped_non_html"] += 1
        return None
    ts = event_time(row.get("fetch_time", ""))
    if ts is None:
        counts["skipped_invalid_source_time"] += 1
        return None
    return url, "", ts


def convert(kind: str, input_file: Path, output_file: Path, rights: str, *,
            crawl: str | None = None, collected_on: date | None = None,
            max_input_rows: int | None = None, max_output_rows: int | None = None,
            report_dir: Path = REPORTS) -> tuple[dict, list[Path]]:
    """Stream an untrusted source CSV without accumulating records in memory.

    No URL contents, domains, phishing identifiers or hostnames in reports.
    Caller must independently review source rights before running.
    """
    today = collected_on or datetime.now(timezone.utc).date()
    source_id = validate_settings(kind, input_file, output_file, rights,
                                  crawl=crawl, collected_on=today,
                                  max_input_rows=max_input_rows,
                                  max_output_rows=max_output_rows)
    if report_dir.resolve() != REPORTS.resolve():
        raise ValueError("Reports must remain in ml/reports")
    digest = input_sha256(input_file)
    partial = Path(str(output_file) + ".partial")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    counts: Counter = Counter()
    source_ref = SOURCE_URLS[kind]
    try:
        with open_text(input_file, "rt") as source:
            csv.field_size_limit(1_000_000)
            reader = csv.DictReader(source)
            if (not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames))
                    or not REQUIRED[kind].issubset(reader.fieldnames)):
                raise ValueError(f"Unexpected {kind} CSV headers; requires {sorted(REQUIRED[kind])}")
            # Never depend on temp suffix to detect compression; use chosen output suffix.
            writer_cm = (gzip.open(partial, "wt", encoding="utf-8", newline="")
                         if output_file.name.lower().endswith(".gz") else
                         partial.open("w", encoding="utf-8", newline=""))
            with writer_cm as destination:
                writer = csv.DictWriter(destination, fieldnames=SCHEMA)
                writer.writeheader()
                for row in reader:
                    if max_input_rows is not None and counts["read"] >= max_input_rows:
                        break
                    counts["read"] += 1
                    if None in row:
                        counts["skipped_malformed_csv_row"] += 1
                        continue
                    result = adapt_record(kind, row, counts)
                    if result is None:
                        continue
                    url, label, event_at = result
                    writer.writerow({
                        "url": url, "source_id": source_id, "source_reference": source_ref,
                        "license": rights.strip(), "collected_at": today.isoformat(),
                        "label": label,
                        "label_status": "source_claimed_verified" if kind == "phishtank" else "unverified",
                        "source_event_time": event_at,
                    })
                    counts["emitted"] += 1
                    if max_output_rows is not None and counts["emitted"] >= max_output_rows:
                        break
        if not counts["emitted"]:
            raise ValueError("No valid candidates emitted; output discarded")
        partial.replace(output_file)
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    report_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"external_v10b_{source_id}"
    summary_path = report_dir / f"{prefix}_summary.csv"
    manifest_path = report_dir / f"{prefix}_manifest.json"
    summary = {
        "adapter": kind, "source_id": source_id, "input_rows_scanned": int(counts["read"]),
        "candidate_rows_emitted": int(counts["emitted"]),
        "skipped_rows": int(counts["read"] - counts["emitted"]),
        **{key: int(counts[key]) for key in sorted(counts) if key.startswith("skipped_")},
        "claimed_phishing_rows": int(counts["emitted"] if kind == "phishtank" else 0),
        "independently_verified_labels": 0,
        "train_rows_added": 0,
    }
    with summary_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary))
        writer.writeheader()
        writer.writerow(summary)
    manifest = {
        "kind": "phishguard_v10b_external_candidate_adapter",
        "adapter": kind,
        "source_id": source_id,
        "source_reference": source_ref,
        "input_name": input_file.name,
        "input_sha256": digest,
        "output_name": output_file.name,
        "source_rights_declaration": rights.strip(),
        "source_rights_not_independently_verified": True,
        "crawl_id": crawl,
        "collection_date": today.isoformat(),
        "source_label_status": "source_claimed_verified" if kind == "phishtank" else "unverified",
        "source_event_time_in_output": True,
        "v10a_discards_source_event_time": True,
        "url_level_output_is_local_ignored_data": True,
        "output_contains_urls": True,
        "aggregate_reports_contain_urls": False,
        "network_requests": False,
        "reads_train_validation_test": False,
        "models_trained": False,
        "models_deployed": False,
        "disclaimer": ("PhishTank verification is an upstream claim, not independent ground truth. "
                       "Common Crawl HTML/status 200 is not a benign label. "
                       "Review rights and event-time retention before any model training."),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary, [summary_path, manifest_path]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adapter", choices=sorted(REQUIRED))
    parser.add_argument("--input", type=Path, required=True, help="Local CSV or CSV.GZ inside ml/data/candidate_sources/")
    parser.add_argument("--output", type=Path, required=True, help="Fresh normalized CSV or CSV.GZ inside ml/data/candidate_sources/")
    parser.add_argument("--rights", required=True, help="Explicit rights/terms declaration after reading source terms")
    parser.add_argument("--crawl", help="Required for Common Crawl, e.g. CC-MAIN-2026-47")
    parser.add_argument("--collected-on", help="Collection date YYYY-MM-DD (default UTC today)")
    parser.add_argument("--max-input-rows", type=int)
    parser.add_argument("--max-output-rows", type=int)
    args = parser.parse_args(argv)
    try:
        collection_date = date.fromisoformat(args.collected_on) if args.collected_on else None
        result, reports = convert(
            args.adapter, args.input, args.output, args.rights,
            crawl=args.crawl, collected_on=collection_date,
            max_input_rows=args.max_input_rows, max_output_rows=args.max_output_rows,
        )
    except (ValueError, OSError) as exc:
        parser.exit(1, f"V10B stopped safely: {exc}\n")
    print("PHISHGUARD V10B — OFFLINE FEED NORMALIZATION")
    print(f"Adapter: {result['adapter']} | input: {result['input_rows_scanned']:,} | emitted: {result['candidate_rows_emitted']:,}")
    print("No independently verified labels. No official validation/test or model modified.")
    print(f"Normalized local candidates (DO NOT COMMIT): {args.output}")
    for path in reports:
        print(f"Aggregate report: {path}")


if __name__ == "__main__":
    main()
