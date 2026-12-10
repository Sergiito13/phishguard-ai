"""PhishGuard V10H: offline URL-level cross-check of a LOCAL PhishStats API snapshot.

No network, no URL visiting, no automatic ground truth, no TRAIN/VAL/TEST access.
Requires explicit rights review. Produces ignored URL-level CSV and aggregate reports.
A source assertion is NOT independently confirmed and source independence is unknown.

PhishStats API: https://phishstats.info/api-docs
Terms: https://phishstats.info/terms
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
LOCAL = ROOT / "data" / "candidate_sources"
REPORTS = ROOT / "reports"
V10D = LOCAL / "v10" / "v10d_provenance.sqlite"
DEFAULT_INPUT = LOCAL / "v10h" / "phishstats_page0.json"
DEFAULT_CANDIDATES = LOCAL / "v10h" / "phishstats_candidates.csv.gz"
DEFAULT_MATCHES = LOCAL / "v10h" / "phishstats_crosscheck_local.csv"
PREFIX = "phishstats_url_evidence_v10h"
CLAIM_FIELDS = (
    "url", "source_id", "source_reference", "license", "collected_at",
    "label", "label_status", "source_event_time",
)
MATCH_FIELDS = ("url", "url_hash", "group_key", "match_type", "existing_category", "phishstats_id", "source_event_time")
CATEGORIES = (
    "exact_url", "same_hostname_other_url", "same_registered_group_only",
    "new_registered_group", "invalid_url", "invalid_date", "invalid_record",
    "duplicate_source_url", "unresolved_group",
)
MAX_INPUT_BYTES = 16 * 1024 * 1024
MAX_URL_RECORDS = 10000


def require_inside(path: Path, parent: Path, label: str) -> Path:
    resolved, root = path.resolve(), parent.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"{label} must remain inside ignored {root}")
    return resolved


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_event_time(raw: object, now: datetime) -> str | None:
    if not isinstance(raw, str) or not raw or len(raw) > 60:
        return None
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            return None
        parsed = parsed.astimezone(timezone.utc)
        if parsed.year < 1990 or parsed > now:
            return None
        return parsed.isoformat()
    except (ValueError, TypeError, OverflowError):
        return None


def validate_rights(rights: str) -> str:
    if (not isinstance(rights, str) or len(rights.strip()) < 20
            or len(rights) > 512 or any(ord(char) < 32 for char in rights)):
        raise ValueError("An explicit, reviewed source-rights statement (20-512 chars) is required")
    rejected = {"not reviewed", "unreviewed", "todo", "pending", "unknown", "replace_me"}
    if any(token in rights.lower() for token in rejected):
        raise ValueError("Rights declaration cannot be a placeholder")
    return rights.strip()


def validate_database(db: sqlite3.Connection) -> None:
    required = {
        "urls": {"url", "url_hash", "group_key"},
        "observations": {"url_hash", "source_id", "claimed_label"},
        "group_diagnostics": {"group_key", "status"},
    }
    for table, columns in required.items():
        found = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
        if not columns.issubset(found):
            raise ValueError(f"V10D incompatible schema in {table}")
    if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
        raise ValueError("V10D database failed integrity check")


def inventory(db: sqlite3.Connection) -> tuple[dict[str, tuple[str, str]], set[str], set[str]]:
    """Use V10D only. Keep existing labels as source claims, not ground truth."""
    existing = {}
    hosts = set()
    groups = set()
    phish_hashes = {r[0] for r in db.execute(
        "SELECT DISTINCT url_hash FROM observations WHERE claimed_label=1"
    )}
    benign_hashes = {r[0] for r in db.execute(
        "SELECT DISTINCT url_hash FROM observations WHERE claimed_label=0"
    )}
    for url_hash, url, group in db.execute("SELECT url_hash,url,group_key FROM urls"):
        host = urlsplit(url).hostname
        if host:
            hosts.add(host.lower())
        groups.add(group)
        status = ("contradictory_claims" if url_hash in phish_hashes and url_hash in benign_hashes
                  else "phishing_claim" if url_hash in phish_hashes
                  else "benign_claim" if url_hash in benign_hashes
                  else "unlabeled")
        existing[url_hash] = (group, status)
    return existing, hosts, groups


def read_json_records(path: Path, max_records: int) -> list[dict]:
    if not path.is_file() or path.suffix.lower() != ".json":
        raise FileNotFoundError("Expected a local .json snapshot from the PhishStats API")
    if path.stat().st_size > MAX_INPUT_BYTES:
        raise ValueError("JSON snapshot exceeds the 16 MiB safe limit")
    with path.open("r", encoding="utf-8-sig") as handle:
        data = json.load(handle)
    if not isinstance(data, list):
        raise ValueError("PhishStats snapshot must be a JSON array, not an API error object")
    if not 1 <= len(data) <= max_records:
        raise ValueError(f"Expected 1..{max_records} provider records, got {len(data)}")
    return data


def write_gzip_csv(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    partial = Path(str(path) + ".partial")
    if path.exists() or partial.exists():
        raise FileExistsError(path)
    try:
        with gzip.open(partial, "wt", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        partial.replace(path)
    except Exception:
        partial.unlink(missing_ok=True)
        raise


def write_csv(path: Path, rows: list[dict], fields: tuple[str, ...]) -> None:
    partial = Path(str(path) + ".partial")
    if path.exists() or partial.exists():
        raise FileExistsError(path)
    try:
        with partial.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        partial.replace(path)
    except Exception:
        partial.unlink(missing_ok=True)
        raise


def audit(input_json: Path, v10d_db: Path, candidates: Path, matches_csv: Path,
          rights: str, *, report_dir: Path = REPORTS, max_records: int = MAX_URL_RECORDS,
          grouper=None, normalizer=None, now: datetime | None = None) -> tuple[dict, list[Path]]:
    """Offline audit; all potentially malicious URLs stay in ignored local data."""
    require_inside(input_json, LOCAL, "Input JSON")
    require_inside(v10d_db, LOCAL, "V10D SQLite")
    require_inside(candidates, LOCAL, "Candidate output")
    require_inside(matches_csv, LOCAL, "Match output")
    if (report_dir.resolve() != REPORTS.resolve() and report_dir != REPORTS):
        # Allow isolated temporary report directory in unit tests only if a custom base is provided.
        raise ValueError("Reports must remain in ml/reports")
    if not candidates.name.endswith(".csv.gz") or not matches_csv.name.endswith(".csv"):
        raise ValueError("Invalid output extension")
    if not 1 <= max_records <= MAX_URL_RECORDS:
        raise ValueError("Invalid record budget")
    if len({p.resolve() for p in (input_json, v10d_db, candidates, matches_csv)}) != 4:
        raise ValueError("Input/output paths overlap")
    if not v10d_db.is_file():
        raise FileNotFoundError("V10D SQLite missing")
    rights = validate_rights(rights)
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("Timestamp must be timezone aware")
    now = now.astimezone(timezone.utc)
    rows = read_json_records(input_json, max_records)
    input_sha = sha256_file(input_json)
    reference_sha = sha256_file(v10d_db)
    report_id = hashlib.sha256((input_sha + reference_sha + rights).encode()).hexdigest()[:12]
    base = report_dir / f"{PREFIX}_{report_id}"
    reports = [Path(f"{base}_{suffix}.{ext}") for suffix,ext in (
        ("overview","csv"), ("by_category","csv"), ("reasons","csv"), ("manifest","json")
    )]
    guarded = [candidates, matches_csv, *reports]
    if any(path.exists() or Path(str(path) + ".partial").exists() for path in guarded):
        raise FileExistsError("Output exists: select new outputs, do not overwrite a prior audit")
    if grouper is None or normalizer is None:
        from stage_large_scale_corpus_v10 import default_grouper, normalize_url
        grouper = grouper or default_grouper
        normalizer = normalizer or normalize_url
    with closing(sqlite3.connect(v10d_db.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        validate_database(db)
        existing, hosts, groups = inventory(db)
    counter = Counter()
    by_type = defaultdict(Counter)
    emitted = []
    local_matches = []
    seen = set()
    for record in rows:
        counter["input_records"] += 1
        if not isinstance(record, dict) or not isinstance(record.get("url"), str):
            counter["invalid_record"] += 1
            continue
        normalized = normalizer(record["url"])
        if normalized is None:
            counter["invalid_url"] += 1
            continue
        canonical = normalized[0]
        if canonical in seen:
            counter["duplicate_source_url"] += 1
            continue
        event = parse_event_time(record.get("date"), now)
        if event is None:
            counter["invalid_date"] += 1
            continue
        try:
            group = grouper(canonical)
        except (ValueError, TypeError, UnicodeError):
            group = ""
        if not isinstance(group, str) or not group:
            counter["unresolved_group"] += 1
            continue
        # Deduplicate only usable observations: a malformed/stale first record
        # must not suppress a later valid observation for the same URL.
        seen.add(canonical)
        url_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        hostname = (urlsplit(canonical).hostname or "").lower()
        if url_hash in existing:
            kind = "exact_url"
            existing_type = existing[url_hash][1]
        elif hostname in hosts:
            kind = "same_hostname_other_url"
            existing_type = "unknown_other_url"
        elif group in groups:
            kind = "same_registered_group_only"
            existing_type = "unknown_other_url"
        else:
            kind = "new_registered_group"
            existing_type = "none"
        counter[kind] += 1
        by_type[kind][existing_type] += 1
        emitted.append({
            "url": canonical, "source_id": "phishstats_recent",
            "source_reference": "https://phishstats.info/api-docs",
            "license": rights, "collected_at": now.date().isoformat(),
            "label": "1", "label_status": "source_provided_unverified",
            "source_event_time": event,
        })
        if kind != "new_registered_group":
            local_matches.append({
                "url": canonical, "url_hash": url_hash, "group_key": group,
                "match_type": kind, "existing_category": existing_type,
                "phishstats_id": str(record.get("id", ""))[:64],
                "source_event_time": event,
            })
    if not emitted:
        raise ValueError("No valid source observations; no outputs written")
    overview = {
        "input_records": counter["input_records"],
        "valid_provider_claim_urls": len(emitted),
        "exact_url": counter["exact_url"],
        "same_hostname_other_url": counter["same_hostname_other_url"],
        "same_registered_group_only": counter["same_registered_group_only"],
        "new_registered_group": counter["new_registered_group"],
        "local_matches": len(local_matches),
        "independently_verified_labels": 0,
        "training_eligible": 0,
        "training_rows_added": 0,
    }
    category_rows = [{"match_type": kind, "existing_category": category, "urls": count}
                     for kind, by_category in sorted(by_type.items())
                     for category, count in sorted(by_category.items())]
    reasons = [{"reason": category, "rows": counter[category]} for category in CATEGORIES]
    manifest = {
        "kind": "phishguard_v10h_offline_phishstats_url_claim_crosscheck",
        "schema_version": 1,
        "input_filename": input_json.name,
        "input_sha256": input_sha,
        "v10d_sha256": reference_sha,
        "rights_reviewed_by_user_not_verified_by_script": True,
        "source_event_time_preserved": True,
        "phishstats_score_not_used_as_verified_label": True,
        "source_independence_from_phishtank_not_established": True,
        "phishstats_claims_not_ground_truth": True,
        "all_url_level_data_only_in_ignored_storage": True,
        "no_train_validation_test_access": True,
        "no_network": True,
        "models_trained": False,
        "training_rows_added": 0,
        "note": "An exact match is identical canonical URL, not independent evidence of phishing. No benign labels inferred."
    }
    candidates.parent.mkdir(parents=True, exist_ok=True)
    matches_csv.parent.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    try:
        write_gzip_csv(candidates, emitted, CLAIM_FIELDS)
        write_csv(matches_csv, local_matches, MATCH_FIELDS)
        write_csv(reports[0], [overview], tuple(overview))
        write_csv(reports[1], category_rows, ("match_type", "existing_category", "urls"))
        write_csv(reports[2], reasons, ("reason", "rows"))
        partial = Path(str(reports[3]) + ".partial")
        partial.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        partial.replace(reports[3])
    except Exception:
        # Roll back only outputs from this invocation; none existed beforehand.
        for path in guarded:
            path.unlink(missing_ok=True)
            Path(str(path) + ".partial").unlink(missing_ok=True)
        raise
    return overview, reports


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--v10d", type=Path, default=V10D)
    parser.add_argument("--candidates", type=Path, default=DEFAULT_CANDIDATES)
    parser.add_argument("--matches-csv", type=Path, default=DEFAULT_MATCHES)
    parser.add_argument("--rights", type=str, required=True, help="User-reviewed PhishStats ToS and use declaration")
    parser.add_argument("--max-records", type=int, default=MAX_URL_RECORDS)
    args = parser.parse_args(argv)
    try:
        overview, files = audit(args.input, args.v10d, args.candidates, args.matches_csv,
                                args.rights, max_records=args.max_records)
    except (ValueError, OSError, sqlite3.Error, json.JSONDecodeError) as exc:
        parser.exit(1, f"V10H stopped safely: {exc}\n")
    print("PHISHGUARD V10H — PHISHSTATS OFFLINE EXACT-URL CROSS-CHECK")
    for key, value in overview.items():
        print(f"{key}: {value:,}")
    print(f"Sensitive LOCAL candidate CSV (DO NOT COMMIT): {args.candidates}")
    print(f"Sensitive LOCAL match review (DO NOT COMMIT): {args.matches_csv}")
    for file in files:
        print(f"Aggregate report: {file}")
    print("All source assertions are unverified. No model or official split modified.")


if __name__ == "__main__":
    main()
