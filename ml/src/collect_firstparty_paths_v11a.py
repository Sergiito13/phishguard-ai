"""PhishGuard V11A: offline first-party sitemap path candidate collector.

Produces *unlabeled* candidates. A first-party sitemap proves only that a site
listed a URL; it does not prove that the URL is benign or currently safe.

No network, DNS, HTTP, training/validation/test, or model access. The input XML
must be downloaded/reviewed independently by the researcher. Sensitive URLs
remain in ignored local data; public reports are aggregate-only.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "data" / "candidate_sources"
REPORTS = ROOT / "reports"
MAX_XML_BYTES = 32 * 1024 * 1024
MAX_URLS = 100_000
FIELDS = (
    "url", "source_id", "source_reference", "license", "collected_at",
    "label", "label_status", "source_event_time",
)
SOURCE_ID = "firstparty_sitemap_unlabeled"


def inside(path: Path, parent: Path) -> Path:
    path, parent = path.resolve(), parent.resolve()
    if not path.is_relative_to(parent):
        raise ValueError(f"Path must remain within ignored local directory: {parent}")
    return path


def canonical_host(host: str) -> str:
    try:
        result = host.strip().encode("idna").decode("ascii").lower()
    except (UnicodeError, AttributeError) as err:
        raise ValueError("Invalid expected hostname") from err
    if (len(result) > 253 or not re.fullmatch(
        r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)+",
        result,
    )):
        raise ValueError("Invalid expected hostname")
    return result


def require_reviewed_rights(rights: str) -> str:
    if (not isinstance(rights, str) or not 20 <= len(rights.strip()) <= 512
            or any(ord(char) < 32 for char in rights)):
        raise ValueError("Supply an explicit 20-512 character rights/provenance declaration")
    if any(token in rights.lower() for token in (
        "not reviewed", "unreviewed", "replace_me", "pending", "tbd", "unknown",
    )):
        raise ValueError("Rights declaration cannot be a placeholder")
    return rights.strip()


def validate_reference(ref: str, host: str) -> None:
    try:
        p = urlsplit(ref)
        if (p.scheme.lower() != "https" or p.hostname != host or p.port not in (None, 443)
                or p.username is not None or p.password is not None or p.query or p.fragment):
            raise ValueError("Source reference must be HTTPS on exact expected hostname")
    except (ValueError, AttributeError) as err:
        raise ValueError("Source reference must be HTTPS on exact expected hostname") from err


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def parse_sitemap(path: Path) -> tuple[list[str], str]:
    if not (path.name.endswith(".xml") or path.name.endswith(".xml.gz")):
        raise ValueError("Expected local .xml or .xml.gz sitemap")
    if not path.is_file():
        raise FileNotFoundError(path)
    if path.stat().st_size > MAX_XML_BYTES:
        raise ValueError("Sitemap exceeds input limit")
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rb") as file:
        raw = file.read(MAX_XML_BYTES + 1)
    if len(raw) > MAX_XML_BYTES:
        raise ValueError("Decompressed sitemap exceeds input limit")
    upper = raw.upper()
    if b"<!DOCTYPE" in upper or b"<!ENTITY" in upper:
        raise ValueError("DTD/entities are not allowed in local sitemaps")
    try:
        root = ET.fromstring(raw)
    except ET.ParseError as err:
        raise ValueError("Invalid sitemap XML") from err
    if root.tag.rsplit("}", 1)[-1] != "urlset":
        raise ValueError("Expected URL sitemap <urlset>, not a sitemap index or arbitrary XML")
    urls = []
    for node in root:
        if node.tag.rsplit("}", 1)[-1] != "url":
            continue
        for child in node:
            if child.tag.rsplit("}", 1)[-1] == "loc":
                urls.append((child.text or "").strip())
                break
        if len(urls) > MAX_URLS:
            raise ValueError("Sitemap exceeded maximum URL entries")
    return urls, sha256(raw)


def normalize_project_url(url: str):
    from stage_large_scale_corpus_v10 import normalize_url
    return normalize_url(url)


def collect(input_path: Path, output_path: Path, expected_host: str,
            reference: str, rights: str, *, report_dir: Path = REPORTS,
            today: str | None = None, normalizer=None) -> tuple[dict, list[Path]]:
    input_path = inside(input_path, LOCAL)
    output_path = inside(output_path, LOCAL)
    if input_path == output_path or not output_path.name.endswith(".csv.gz"):
        raise ValueError("Output must be a distinct local .csv.gz file")
    if report_dir.resolve() != REPORTS.resolve():
        raise ValueError("Aggregate reports must remain in ml/reports")
    host = canonical_host(expected_host)
    validate_reference(reference, host)
    rights = require_reviewed_rights(rights)
    collected_date = today or datetime.now(timezone.utc).date().isoformat()
    if datetime.fromisoformat(collected_date).date().isoformat() != collected_date:
        raise ValueError("Invalid collection date")
    entries, file_hash = parse_sitemap(input_path)
    fingerprint = sha256((file_hash + host + reference + rights).encode())[:12]
    base = report_dir / f"firstparty_paths_v11a_{fingerprint}"
    reports = [Path(f"{base}_overview.csv"), Path(f"{base}_manifest.json")]
    all_outputs = [output_path, *reports]
    if any(p.exists() or Path(str(p) + ".partial").exists() for p in all_outputs):
        raise FileExistsError("Output/report already exists; refusing overwrite")
    normalizer = normalizer or normalize_project_url
    seen = set()
    candidates = []
    counter = Counter()
    for raw in entries:
        counter["sitemap_url_entries"] += 1
        try:
            p = urlsplit(raw)
            if p.scheme.lower() != "https":
                counter["non_https"] += 1
                continue
            if p.hostname != host or p.port not in (None, 443):
                counter["off_host"] += 1
                continue
            if p.query or p.username is not None or p.password is not None:
                counter["query_or_credentials"] += 1
                continue
        except ValueError:
            counter["invalid_url"] += 1
            continue
        normalized = normalizer(raw)
        if normalized is None:
            counter["invalid_url"] += 1
            continue
        canon, has_path, has_query = normalized
        if not has_path or has_query:
            counter["no_path"] += 1
            continue
        if canon in seen:
            counter["duplicate_url"] += 1
            continue
        seen.add(canon)
        candidates.append({
            "url": canon, "source_id": SOURCE_ID,
            "source_reference": reference, "license": rights,
            "collected_at": collected_date, "label": "",
            "label_status": "unverified", "source_event_time": "",
        })
        counter["accepted_unlabeled_with_path"] += 1
    if not candidates:
        raise ValueError("No valid first-party path candidates; nothing written")
    overview = {
        "sitemap_url_entries": counter["sitemap_url_entries"],
        "accepted_unlabeled_with_path": counter["accepted_unlabeled_with_path"],
        "off_host": counter["off_host"],
        "non_https": counter["non_https"],
        "query_or_credentials": counter["query_or_credentials"],
        "invalid_url": counter["invalid_url"],
        "no_path": counter["no_path"],
        "duplicate_url": counter["duplicate_url"],
        "independently_verified_benign": 0,
        "training_eligible": 0,
        "training_rows_added": 0,
    }
    manifest = {
        "kind": "phishguard_firstparty_sitemap_unlabeled_v11a",
        "sitemap_sha256": file_hash,
        "source_reference_sha256": sha256(reference.encode()),
        "expected_host_sha256": sha256(host.encode()),
        "rights_declaration_sha256": sha256(rights.encode()),
        "collected_at": collected_date,
        "row_count": len(candidates),
        "source_assertion": "publisher sitemap listing, NOT benign URL verification",
        "labels": "unlabeled",
        "network_used": False,
        "test_validation_accessed": False,
        "model_modified": False,
        "candidate_urls_only_in_ignored_local_csv": True,
        "warning": "Sitemaps do not establish benignness, availability, or permissions for training.",
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    partials = [Path(str(p) + ".partial") for p in all_outputs]
    try:
        with gzip.open(partials[0], "wt", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(candidates)
        with partials[1].open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(overview))
            writer.writeheader()
            writer.writerow(overview)
        partials[2].write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        for temp, dest in zip(partials, all_outputs):
            temp.replace(dest)
    finally:
        for p in partials:
            p.unlink(missing_ok=True)
    return overview, reports


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sitemap", type=Path, required=True)
    parser.add_argument("--expected-host", required=True)
    parser.add_argument("--source-reference", required=True)
    parser.add_argument("--rights", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        overview, reports = collect(args.sitemap, args.output, args.expected_host,
                                    args.source_reference, args.rights)
    except (OSError, ValueError, ET.ParseError) as err:
        parser.exit(1, f"V11A stopped safely: {err}\n")
    print("PHISHGUARD V11A — FIRST-PARTY SITEMAP UNLABELED PATH CANDIDATES")
    for k, v in overview.items():
        print(f"{k}: {v:,}")
    print("Local candidate URLs (DO NOT COMMIT):", args.output)
    for report in reports:
        print("Aggregate report:", report)
    print("No URLs verified as benign. No TRAIN/VALIDATION/TEST or model modified.")


if __name__ == "__main__":
    main()
