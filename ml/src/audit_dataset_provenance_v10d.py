"""PhishGuard AI V10D: streaming, cross-source provenance and label-claim audit.

Reads V10B-normalized local CSV/CSV.GZ (NOT prior V10A SQLite, which lost
source_event_time). Creates an ignored local SQLite corpus and aggregate-only
reports. Never visits URLs, verifies a source's labels/rights, reads TRAIN/
VALIDATION/TEST, modifies official splits, trains, or deploys models.

All labels remain *source claims*, even when the source says "verified".
All rows/groups require further rights and label verification before fitting.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from stage_large_scale_corpus_v10 import (
    LOCAL_DATA, DEFAULT_INVENTORY, DEFAULT_REPORTS, SOURCE_PATTERN,
    claimed_label, default_grouper, fingerprint_file,
    load_group_inventory, normalize_url, open_candidate,
    require_inside, validate_provenance,
)

DEFAULT_INPUTS = (
    LOCAL_DATA / "v10b" / "phishtank_candidates.csv.gz",
    LOCAL_DATA / "v10c" / "commoncrawl_v10c_range_candidates.csv.gz",
)
DEFAULT_OUTPUT = LOCAL_DATA / "v10" / "v10d_provenance.sqlite"
PREFIX = "dataset_provenance_v10d"
REQUIRED = {
    "url", "source_id", "source_reference", "license", "collected_at",
    "label", "label_status", "source_event_time",
}
REASONS = (
    "accepted_observation", "duplicate_observation", "invalid_csv_row",
    "invalid_provenance", "invalid_label_claim", "invalid_url",
    "invalid_domain_group", "invalid_source_event_time", "existing_domain_group",
)
STATUS_SQL = """
    CASE
      WHEN has_phishing_claim=1 AND has_benign_claim=1 THEN 'conflicting_label_claims'
      WHEN has_phishing_claim=1 AND has_unlabeled=1 THEN 'phishing_claim_and_unlabeled'
      WHEN has_phishing_claim=1 THEN 'phishing_claim_only'
      WHEN has_benign_claim=1 AND has_unlabeled=1 THEN 'benign_claim_and_unlabeled'
      WHEN has_benign_claim=1 THEN 'benign_claim_only'
      ELSE 'unlabeled_only'
    END
"""


def event_timestamp(value: str, collected_date: str) -> str | None:
    """Normalize a real source event timestamp; reject missing/naive/future events.

    This is timestamp *syntax* validation, not proof the upstream time is true.
    """
    if not isinstance(value, str) or not value.strip() or len(value) > 60:
        return None
    try:
        event = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        if event.tzinfo is None or event.utcoffset() is None:
            return None
        event = event.astimezone(timezone.utc)
        collected = datetime.fromisoformat(collected_date + "T23:59:59+00:00")
        if event.year < 1990 or event > collected or event > datetime.now(timezone.utc):
            return None
        return event.isoformat()
    except (ValueError, OverflowError, TypeError):
        return None


def initialize_db(db: sqlite3.Connection) -> None:
    db.executescript("""
        PRAGMA journal_mode=DELETE;
        PRAGMA synchronous=NORMAL;
        CREATE TABLE urls (
            url_hash TEXT PRIMARY KEY,
            url TEXT NOT NULL,
            group_key TEXT NOT NULL,
            has_path INTEGER NOT NULL,
            has_query INTEGER NOT NULL
        );
        CREATE INDEX ix_urls_group ON urls(group_key);
        CREATE TABLE observations (
            observation_hash TEXT PRIMARY KEY,
            url_hash TEXT NOT NULL REFERENCES urls(url_hash),
            source_id TEXT NOT NULL,
            source_reference TEXT NOT NULL,
            rights_declaration TEXT NOT NULL,
            collected_at TEXT NOT NULL,
            source_event_time TEXT NOT NULL,
            claimed_label INTEGER,
            label_status TEXT NOT NULL
        );
        CREATE INDEX ix_obs_url ON observations(url_hash);
        CREATE INDEX ix_obs_source ON observations(source_id);
        CREATE TABLE group_diagnostics (
            group_key TEXT PRIMARY KEY,
            url_count INTEGER NOT NULL,
            distinct_sources INTEGER NOT NULL,
            has_phishing_claim INTEGER NOT NULL,
            has_benign_claim INTEGER NOT NULL,
            has_unlabeled INTEGER NOT NULL,
            status TEXT NOT NULL
        );
    """)


def inspect_file(path: Path, inventory: set[str], db: sqlite3.Connection,
                 totals: Counter, source_counts: dict[str, Counter],
                 *, grouper: Callable[[str], str],
                 remaining: int | None = None) -> int:
    scanned = 0
    with open_candidate(path) as handle:
        csv.field_size_limit(1_000_000)
        reader = csv.DictReader(handle)
        if (not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames))
                or not REQUIRED.issubset(reader.fieldnames)):
            raise ValueError(f"V10D requires normalized V10B CSV columns: {sorted(REQUIRED)}")
        for row in reader:
            if remaining is not None and scanned >= remaining:
                break
            scanned += 1
            totals["input_rows"] += 1
            if None in row:
                sid = "invalid_source_id"
                reason = "invalid_csv_row"
            else:
                sid = (row.get("source_id") or "").strip()
                if not SOURCE_PATTERN.fullmatch(sid):
                    sid = "invalid_source_id"
                if not validate_provenance(row) or len(row.get("license", "")) > 512:
                    reason = "invalid_provenance"
                elif (claim := claimed_label(row)) is None:
                    reason = "invalid_label_claim"
                elif (normalized := normalize_url(row.get("url", ""))) is None:
                    reason = "invalid_url"
                elif (timestamp := event_timestamp(row.get("source_event_time", ""), row["collected_at"])) is None:
                    reason = "invalid_source_event_time"
                else:
                    url, has_path, has_query = normalized
                    try:
                        group = grouper(url)
                    except (ValueError, TypeError, UnicodeError):
                        group = ""
                    if not isinstance(group, str) or not group:
                        reason = "invalid_domain_group"
                    elif group in inventory:
                        reason = "existing_domain_group"
                    else:
                        url_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()
                        db.execute(
                            "INSERT OR IGNORE INTO urls(url_hash,url,group_key,has_path,has_query) VALUES(?,?,?,?,?)",
                            (url_hash, url, group, int(has_path), int(has_query)),
                        )
                        # Identical observations are deduplicated; differing labels,
                        # evidence, event times or rights remain separate evidence.
                        contents = [url_hash, row["source_id"].strip(), row["source_reference"].strip(),
                                    row["license"].strip(), row["collected_at"], timestamp,
                                    claim[0], claim[1]]
                        obs_hash = hashlib.sha256(json.dumps(contents, ensure_ascii=False,
                                                              separators=(",", ":")).encode("utf-8")).hexdigest()
                        inserted = db.execute("""
                            INSERT OR IGNORE INTO observations (
                                observation_hash,url_hash,source_id,source_reference,
                                rights_declaration,collected_at,source_event_time,claimed_label,label_status
                            ) VALUES(?,?,?,?,?,?,?,?,?)
                        """, (obs_hash, *contents)).rowcount
                        reason = "accepted_observation" if inserted else "duplicate_observation"
            totals[reason] += 1
            source_counts[sid]["input_rows"] += 1
            source_counts[sid][reason] += 1
            if scanned % 5000 == 0:
                db.commit()
    db.commit()
    return scanned


def build_diagnostics(db: sqlite3.Connection) -> None:
    # All cross-source decisions are group-wide and computed from source claims.
    # No claim is ever interpreted as verified ground truth.
    db.execute("""
        INSERT INTO group_diagnostics (
            group_key,url_count,distinct_sources,has_phishing_claim,
            has_benign_claim,has_unlabeled,status
        )
        WITH flags AS (
            SELECT u.group_key,
                   COUNT(DISTINCT u.url_hash) AS url_count,
                   COUNT(DISTINCT o.source_id) AS distinct_sources,
                   MAX(CASE WHEN o.claimed_label=1 THEN 1 ELSE 0 END) AS has_phishing_claim,
                   MAX(CASE WHEN o.claimed_label=0 THEN 1 ELSE 0 END) AS has_benign_claim,
                   MAX(CASE WHEN o.claimed_label IS NULL THEN 1 ELSE 0 END) AS has_unlabeled
            FROM urls u JOIN observations o ON o.url_hash=u.url_hash
            GROUP BY u.group_key
        )
        SELECT group_key,url_count,distinct_sources,has_phishing_claim,
               has_benign_claim,has_unlabeled,
    """ + STATUS_SQL + " FROM flags")
    db.commit()


def scalar(db: sqlite3.Connection, query: str) -> int:
    return int(db.execute(query).fetchone()[0])


def report_data(db: sqlite3.Connection, totals: Counter, sources: dict[str, Counter],
                *, inventory_count: int, max_rows: int | None) -> tuple[dict, list[dict], list[dict], list[dict]]:
    url_count = scalar(db, "SELECT COUNT(*) FROM urls")
    obs_count = scalar(db, "SELECT COUNT(*) FROM observations")
    group_count = scalar(db, "SELECT COUNT(*) FROM group_diagnostics")
    url_shared = scalar(db, """
        SELECT COUNT(*) FROM (
            SELECT url_hash FROM observations GROUP BY url_hash HAVING COUNT(DISTINCT source_id)>1
        )
    """)
    same_url_label_conflicts = scalar(db, """
        SELECT COUNT(*) FROM (
            SELECT url_hash FROM observations
            GROUP BY url_hash HAVING MIN(claimed_label)=0 AND MAX(claimed_label)=1
        )
    """)
    overview = {
        "input_rows": int(totals["input_rows"]),
        "unique_urls": url_count,
        "distinct_new_domain_groups": group_count,
        "provenance_observations": obs_count,
        "cross_source_shared_urls": url_shared,
        "cross_source_shared_groups": scalar(db, "SELECT COUNT(*) FROM group_diagnostics WHERE distinct_sources>1"),
        "groups_with_phishing_claim": scalar(db, "SELECT COUNT(*) FROM group_diagnostics WHERE has_phishing_claim=1"),
        "groups_with_unlabeled": scalar(db, "SELECT COUNT(*) FROM group_diagnostics WHERE has_unlabeled=1"),
        "groups_with_both_phishing_and_unlabeled": scalar(db, """
            SELECT COUNT(*) FROM group_diagnostics
            WHERE has_phishing_claim=1 AND has_unlabeled=1
        """),
        "groups_with_conflicting_label_claims": scalar(db, """
            SELECT COUNT(*) FROM group_diagnostics
            WHERE has_phishing_claim=1 AND has_benign_claim=1
        """),
        "urls_with_conflicting_label_claims": same_url_label_conflicts,
        "urls_with_paths": scalar(db, "SELECT COUNT(*) FROM urls WHERE has_path=1"),
        "urls_with_queries": scalar(db, "SELECT COUNT(*) FROM urls WHERE has_query=1"),
        "excluded_original_domain_rows": int(totals["existing_domain_group"]),
        "original_domain_inventory_groups": inventory_count,
        "independently_verified_labels": 0,
        "train_rows_added": 0,
        "partial_run": int(max_rows is not None),
    }
    by_source = []
    for sid, c in sorted(sources.items()):
        by_source.append({"source_id": sid, "input_rows": int(c["input_rows"]),
                          **{k: int(c[k]) for k in REASONS}})
    reason_rows = [{"reason": reason, "rows": int(totals[reason])} for reason in REASONS]
    status_rows = [{"group_status": status, "groups": n} for status, n in db.execute(
        "SELECT status, COUNT(*) FROM group_diagnostics GROUP BY status ORDER BY status")]
    return overview, by_source, reason_rows, status_rows


def save_reports(report_dir: Path, prefix: str, overview: dict, by_source: list[dict],
                 reasons: list[dict], statuses: list[dict], manifest: dict) -> list[Path]:
    # Avoid exposing URL-level data, source references, rights declarations, and
    # domain groups in tracked reports; these remain in ignored SQLite only.
    forbidden = {"url", "url_hash", "group_key", "hostname", "source_reference", "rights_declaration"}
    for rows in ([overview], by_source, reasons, statuses):
        for row in rows:
            if forbidden.intersection(row):
                raise ValueError("Unsafe report column")
    report_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for suffix, rows in (("overview", [overview]), ("by_source", by_source),
                         ("reasons", reasons), ("group_status", statuses)):
        path = report_dir / f"{prefix}_{suffix}.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            # Always write headers even for empty group statuses.
            fields = (list(rows[0]) if rows else ["group_status", "groups"])
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
        outputs.append(path)
    dest = report_dir / f"{prefix}_manifest.json"
    dest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    outputs.append(dest)
    return outputs


def audit(inputs: list[Path], inventory_path: Path, output_db: Path,
          report_dir: Path = DEFAULT_REPORTS, *, max_rows: int | None = None,
          grouper: Callable[[str], str] | None = None) -> tuple[dict, list[Path]]:
    """Combine V10B evidence from source files into a new local SQLite audit.

    `max_rows` is for smoke testing only; reports flag any such run as partial.
    """
    if not inputs or max_rows is not None and max_rows < 1:
        raise ValueError("Provide one or more inputs and a positive --max-rows")
    for source in inputs:
        require_inside(source, LOCAL_DATA, "Input")
        if not source.is_file() or not (source.name.lower().endswith(".csv") or source.name.lower().endswith(".csv.gz")):
            raise FileNotFoundError(f"Missing V10B normalized CSV/CSV.GZ: {source}")
    if len({p.resolve() for p in inputs}) != len(inputs):
        raise ValueError("Duplicate input paths are not allowed")
    require_inside(output_db, LOCAL_DATA, "Output SQLite")
    if report_dir.resolve() != DEFAULT_REPORTS.resolve():
        raise ValueError("Reports must remain in ml/reports")
    protected = {p.resolve() for p in inputs} | {inventory_path.resolve()}
    if output_db.resolve() in protected or output_db.exists():
        raise FileExistsError("Output SQLite exists or overlaps an input; use fresh --output-db")
    partial = output_db.with_suffix(output_db.suffix + ".partial")
    if partial.exists():
        raise FileExistsError(f"Partial database exists; inspect before retrying: {partial}")
    inventory = load_group_inventory(inventory_path)
    # Fingerprints let us trace what was read without leaking URL values.
    metadata = [{"input_name": p.name, "bytes": p.stat().st_size, "sha256": fingerprint_file(p)}
                for p in inputs]
    inventory_digest = fingerprint_file(inventory_path)
    run_fingerprint = hashlib.sha256(json.dumps({
        "inputs": metadata, "inventory_sha256": inventory_digest, "max_rows": max_rows
    }, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    prefix = f"{PREFIX}_{run_fingerprint}"
    report_paths = [report_dir / f"{prefix}_{name}.{ext}" for name, ext in (
        ("overview", "csv"), ("by_source", "csv"), ("reasons", "csv"),
        ("group_status", "csv"), ("manifest", "json"))]
    if any(p.exists() or p.resolve() in protected for p in report_paths):
        raise FileExistsError("Aggregate reports already exist for this exact input; preserve prior audit")
    output_db.parent.mkdir(parents=True, exist_ok=True)
    totals = Counter()
    by_source_counts: dict[str, Counter] = defaultdict(Counter)
    try:
        with closing(sqlite3.connect(partial)) as db:
            with db:
                initialize_db(db)
                remaining = max_rows
                for path in inputs:
                    if remaining is not None and remaining <= 0:
                        break
                    scanned = inspect_file(path, inventory, db, totals, by_source_counts,
                                           grouper=grouper or default_grouper, remaining=remaining)
                    if remaining is not None:
                        remaining -= scanned
                if not totals["input_rows"]:
                    raise ValueError("No candidate rows were supplied")
                build_diagnostics(db)
                overview, sources, reasons, statuses = report_data(
                    db, totals, by_source_counts, inventory_count=len(inventory), max_rows=max_rows)
        partial.replace(output_db)  # closed before replace; Windows-compatible
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    manifest = {
        "kind": "phishguard_v10d_combined_provenance_audit",
        "schema_version": 1,
        "input_files": metadata,
        "original_inventory_sha256": inventory_digest,
        "original_inventory_group_count": len(inventory),
        "partial_run": max_rows is not None,
        "source_event_time_retained_in_local_sqlite": True,
        "source_reference_rights_and_claims_retained_in_local_sqlite": True,
        "all_labels_are_source_claims": True,
        "no_independent_truth_verification": True,
        "commoncrawl_is_not_assumed_benign": True,
        "no_urls_or_domain_keys_in_aggregate_reports": True,
        "local_sqlite_must_not_be_committed": True,
        "does_not_access_train_validation_test": True,
        "models_trained": False,
        "rows_promoted_to_training": 0,
        "network_requests": False,
        "note": "Overlaps and label contradictions reflect only input evidence. No benign/phishing label is confirmed; review rights, time validity and independent evidence before training.",
    }
    outputs = save_reports(report_dir, prefix, overview, sources, reasons, statuses, manifest)
    return overview, outputs


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, action="append", dest="inputs",
                   help="Repeat for each V10B-normalized local CSV/CSV.GZ")
    p.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    p.add_argument("--output-db", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--max-rows", type=int, default=None, help="Optional partial smoke test")
    args = p.parse_args(argv)
    inputs = args.inputs or list(DEFAULT_INPUTS)
    try:
        overview, paths = audit(inputs, args.inventory, args.output_db, max_rows=args.max_rows)
    except (ValueError, OSError, sqlite3.Error) as exc:
        p.exit(1, f"V10D stopped safely: {exc}\n")
    print("PHISHGUARD V10D - CROSS-SOURCE DATASET PROVENANCE AUDIT")
    for key, value in overview.items():
        print(f"{key}: {value:,}" if isinstance(value, int) else f"{key}: {value}")
    print("All labels remain unverified source claims; TRAIN/VALIDATION/TEST unchanged.")
    print(f"Local SQLite (DO NOT COMMIT): {args.output_db}")
    for path in paths:
        print(f"Aggregate report: {path}")


if __name__ == "__main__":
    main()
