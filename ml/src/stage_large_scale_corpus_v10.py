"""PhishGuard AI V10A: memory-bounded staging of URL candidates for large-scale ML.

Input: one or more local CSV/CSV.GZ candidate files with per-row provenance.
Output: local SQLite candidate staging + aggregate-only reports.

IMPORTANT:
- Staging NEVER means the URLs are safe/phishing or eligible for TRAIN.
- Label claims remain unverified, even if an input describes them otherwise.
- The full original domain inventory is used to exclude existing/reserved groups.
- Does NOT open train/validation/test, fetch websites, fit a model, or deploy.
- URLs are stored ONLY inside an ignored local SQLite database. Do NOT commit it.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import re
import sqlite3
from contextlib import closing
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

ML_DIR = Path(__file__).resolve().parents[1]
LOCAL_DATA = ML_DIR / "data" / "candidate_sources"
DEFAULT_INVENTORY = ML_DIR / "data" / "processed" / "domain_groups.csv"
DEFAULT_INPUT = LOCAL_DATA / "benign" / "collected_unverified.csv"
DEFAULT_DB = LOCAL_DATA / "v10" / "v10_staging.sqlite"
DEFAULT_REPORTS = ML_DIR / "reports"
PREFIX = "large_scale_v10"

REQUIRED = ("url", "source_id", "source_reference", "license", "collected_at")
OPTIONAL = ("label", "label_status")
SOURCE_PATTERN = re.compile(r"^[a-z0-9][a-z0-9_.-]{1,63}$")
# Explicitly no automatic trusted labels. Even a 'verified' source claim needs review.
ALLOWED_LABEL_STATUS = {"unverified", "source_provided_unverified", "source_claimed_verified"}
REASONS = ("invalid_url", "invalid_provenance", "invalid_label_claim", "invalid_domain_group",
           "existing_domain_group", "duplicate_url", "label_conflict", "domain_cap", "accepted")
MAX_URL_LENGTH = 2048


def require_inside(path: Path, parent: Path, description: str) -> Path:
    resolved, root = path.resolve(), parent.resolve()
    if not resolved.is_relative_to(root):
        raise ValueError(f"{description} must remain inside {root}")
    return resolved


def open_candidate(path: Path):
    if path.suffix.lower() == ".gz" and path.name.lower().endswith(".csv.gz"):
        return gzip.open(path, mode="rt", encoding="utf-8-sig", newline="")
    if path.suffix.lower() == ".csv":
        return path.open(mode="r", encoding="utf-8-sig", newline="")
    raise ValueError("Only .csv and .csv.gz local sources are supported")


def fingerprint_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_group_inventory(path: Path) -> set[str]:
    """Use group identifiers only, never training/test labels or URLs."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing original group inventory: {path}")
    groups: set[str] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "group_key" not in reader.fieldnames:
            raise ValueError("Domain inventory requires group_key")
        for row in reader:
            value = (row.get("group_key") or "").strip()
            if value:
                groups.add(value)
    if not groups:
        raise ValueError("Empty original domain inventory")
    return groups


def normalize_url(value: str) -> tuple[str, bool, bool] | None:
    """Purely structural normalization; no DNS/HTTP, never infers labels."""
    if not isinstance(value, str) or not value or len(value) > MAX_URL_LENGTH or any(
        ord(c) < 33 or ord(c) == 127 for c in value
    ):
        return None
    try:
        parsed = urlsplit(value)
        host = parsed.hostname
        port = parsed.port
        if (parsed.scheme.lower() not in ("http", "https") or not host
                or parsed.username is not None or parsed.password is not None):
            return None
        host_ascii = host.encode("idna").decode("ascii").lower()
    except (ValueError, UnicodeError, OverflowError):
        return None
    if ("." not in host_ascii or host_ascii.startswith(".") or ".." in host_ascii
            or host_ascii.endswith(".") or any(label.startswith("-") or label.endswith("-")
            for label in host_ascii.split("."))):
        return None
    if (port is not None and (port < 1 or port > 65535)):
        return None
    # IP literal hosts are intentionally excluded at this stage. Other ingestion
    # adapters can handle IP-based phishing separately with explicit provenance.
    try:
        from ipaddress import ip_address
        ip_address(host_ascii)
    except ValueError:
        pass
    else:
        return None
    scheme = parsed.scheme.lower()
    default_port = 443 if scheme == "https" else 80
    netloc = host_ascii if port in (None, default_port) else f"{host_ascii}:{port}"
    canonical = urlunsplit((scheme, netloc, parsed.path, parsed.query, ""))
    if len(canonical) > MAX_URL_LENGTH:
        return None
    return canonical, bool(parsed.path.strip("/")), bool(parsed.query)


def validate_provenance(row: dict) -> bool:
    source_id = (row.get("source_id") or "").strip()
    license_value = (row.get("license") or "").strip()
    date_value = (row.get("collected_at") or "").strip()
    ref = (row.get("source_reference") or "").strip()
    if (not SOURCE_PATTERN.fullmatch(source_id)
            or not license_value or license_value.casefold() in {"unknown", "none", "n/a", "tbd"}
            or license_value.upper().startswith("REPLACE_") or not date_value):
        return False
    try:
        d = date.fromisoformat(date_value)
        parsed = urlsplit(ref)
        port = parsed.port
        if d.isoformat() != date_value or d > date.today():
            return False
        return bool(parsed.scheme.lower() == "https" and parsed.hostname
                    and parsed.username is None and parsed.password is None
                    and port in (None, 443))
    except ValueError:
        return False


def claimed_label(row: dict) -> tuple[int | None, str] | None:
    value = str(row.get("label", "") or "").strip()
    status = str(row.get("label_status", "") or "").strip()
    if value not in ("", "0", "1") or (status and status not in ALLOWED_LABEL_STATUS):
        return None
    if not value and status not in ("", "unverified", "source_provided_unverified"):
        return None
    if value and not status:
        # Never silently turn a claim into a verified label.
        status = "source_provided_unverified"
    return (int(value) if value else None, status or "unverified")


def initialize_db(connection: sqlite3.Connection) -> None:
    connection.executescript("""
        PRAGMA journal_mode=DELETE;
        PRAGMA synchronous=NORMAL;
        CREATE TABLE IF NOT EXISTS candidates (
            url_hash TEXT PRIMARY KEY,
            url TEXT NOT NULL,
            group_key TEXT NOT NULL,
            first_source_id TEXT NOT NULL,
            claimed_label INTEGER,
            label_status TEXT NOT NULL,
            has_path INTEGER NOT NULL,
            has_query INTEGER NOT NULL,
            observed_at TEXT NOT NULL,
            license TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS group_counts (
            group_key TEXT PRIMARY KEY,
            url_count INTEGER NOT NULL
        );
        CREATE INDEX IF NOT EXISTS ix_candidates_group ON candidates(group_key);
    """)


def default_grouper(url: str) -> str:
    # Uses project PSL extractor with suffix_list_urls=() and no network calls.
    from extract_domains import extract_domain_info
    _, _, group, status = extract_domain_info(url)
    return group if status in {"domain", "private_suffix_root"} else ""


def inspect_file(path: Path, inventory: set[str], db: sqlite3.Connection,
                 totals: Counter, source_counters: dict[str, Counter],
                 *, group_cap: int = 100, grouper=None, max_rows: int | None = None) -> int:
    """Stream a candidate file, writing accepted candidate rows only to local SQLite."""
    if not path.is_file():
        raise FileNotFoundError(path)
    if group_cap < 1:
        raise ValueError("--max-per-group must be >= 1")
    grouper = grouper or default_grouper
    scanned = 0
    with open_candidate(path) as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError("Missing/duplicate candidate CSV headers")
        if not set(REQUIRED).issubset(reader.fieldnames):
            raise ValueError(f"Candidate input requires {list(REQUIRED)}")
        for row in reader:
            if max_rows is not None and scanned >= max_rows:
                break
            if None in row:
                totals["malformed_row"] += 1
                scanned += 1
                continue
            scanned += 1
            totals["input_rows"] += 1
            sid = (row.get("source_id") or "").strip()
            source_counter = source_counters[sid] if SOURCE_PATTERN.fullmatch(sid) else source_counters["invalid_source_id"]
            source_counter["input_rows"] += 1
            if not validate_provenance(row):
                reason = "invalid_provenance"
            elif (claim := claimed_label(row)) is None:
                reason = "invalid_label_claim"
            elif (normalized := normalize_url(row.get("url", ""))) is None:
                reason = "invalid_url"
            else:
                url, has_path, has_query = normalized
                try:
                    group = grouper(url)
                except (ValueError, TypeError, UnicodeError):
                    group = ""
                if not group or not isinstance(group, str):
                    reason = "invalid_domain_group"
                elif group in inventory:
                    reason = "existing_domain_group"
                else:
                    key = hashlib.sha256(url.encode("utf-8")).hexdigest()
                    previous = db.execute("SELECT claimed_label, label_status FROM candidates WHERE url_hash=?", (key,)).fetchone()
                    if previous is not None:
                        old_label, old_status = previous
                        if old_status == "conflicting" or old_label is not None and claim[0] is not None and old_label != claim[0]:
                            db.execute("UPDATE candidates SET claimed_label=NULL, label_status='conflicting' WHERE url_hash=?", (key,))
                            reason = "label_conflict"
                        else:
                            reason = "duplicate_url"
                    else:
                        count_row = db.execute("SELECT url_count FROM group_counts WHERE group_key=?", (group,)).fetchone()
                        if count_row and count_row[0] >= group_cap:
                            reason = "domain_cap"
                        else:
                            db.execute("""INSERT INTO candidates(url_hash,url,group_key,first_source_id,claimed_label,
                                label_status,has_path,has_query,observed_at,license) VALUES(?,?,?,?,?,?,?,?,?,?)""",
                                (key, url, group, sid, claim[0], claim[1], int(has_path), int(has_query),
                                 row["collected_at"], row["license"]))
                            db.execute("""INSERT INTO group_counts(group_key,url_count) VALUES(?,1)
                                ON CONFLICT(group_key) DO UPDATE SET url_count=url_count+1""", (group,))
                            reason = "accepted"
            totals[reason] += 1
            source_counter[reason] += 1
            if scanned % 5000 == 0:
                db.commit()
    db.commit()
    return scanned


def build_reports(db: sqlite3.Connection, totals: Counter, source_counters: dict[str, Counter],
                  input_metadata: list[dict], inventory_groups: int, max_per_group: int,
                  *, partial_run: bool) -> tuple[list[dict], list[dict], list[dict], dict]:
    unique_rows = db.execute("SELECT COUNT(*) FROM candidates").fetchone()[0]
    unique_groups = db.execute("SELECT COUNT(*) FROM group_counts").fetchone()[0]
    with_path = db.execute("SELECT COUNT(*) FROM candidates WHERE has_path=1").fetchone()[0]
    with_query = db.execute("SELECT COUNT(*) FROM candidates WHERE has_query=1").fetchone()[0]
    unverified_rows = db.execute("SELECT COUNT(*) FROM candidates WHERE label_status!='conflicting'").fetchone()[0]
    conflicted = unique_rows - unverified_rows
    claimed = db.execute("SELECT COUNT(*) FROM candidates WHERE claimed_label IN (0,1)").fetchone()[0]
    overview = [{
        "input_rows": int(totals["input_rows"]),
        "unique_staged_urls": int(unique_rows),
        "unique_staged_groups": int(unique_groups),
        "staged_with_path": int(with_path),
        "staged_with_query": int(with_query),
        "staged_unverified_label_claims": int(claimed),
        "staged_label_conflicts": int(conflicted),
        "original_inventory_groups": inventory_groups,
        "excluded_original_group_rows": int(totals["existing_domain_group"]),
        "duplicate_observations": int(totals["duplicate_url"]),
        "domain_cap_rows": int(totals["domain_cap"]),
        "confirmed_truth_labels": 0,
        "training_rows_added": 0,
    }]
    by_source = []
    for sid, counter in sorted(source_counters.items()):
        item = {"source_id": sid, **{key: int(counter[key]) for key in ("input_rows", "accepted",
                  "invalid_provenance", "invalid_label_claim", "invalid_url", "invalid_domain_group",
                  "existing_domain_group", "duplicate_url", "label_conflict", "domain_cap")}}
        by_source.append(item)
    rejections = [{"reason": name, "rows": int(totals[name])} for name in sorted(totals)
                  if name not in {"input_rows"}]
    manifest = {
        "kind": "phishguard_large_scale_v10a_candidate_staging",
        "schema_version": 1,
        "status": "unverified_candidate_staging_only",
        "inputs": input_metadata,
        "original_inventory_groups": int(inventory_groups),
        "max_urls_per_domain_group": int(max_per_group),
        "partial_run": partial_run,
        "storage": "ignored local SQLite; contains full candidate URLs and must never be committed",
        "no_urls_in_reports": True,
        "labels_independently_verified": False,
        "read_train_validation_test": False,
        "read_original_group_inventory_only": True,
        "model_trained": False,
        "model_deployed": False,
        "network_requests": False,
        "validation_note": "Input evidence/license fields are user supplied and not independently verified. Existing labels are claims, not ground truth.",
        "next_gate": "Review dataset provenance/rights and independently verify labels before producing any training split.",
    }
    return overview, by_source, rejections, manifest


def write_reports(report_dir: Path, overview: list[dict], by_source: list[dict],
                  rejections: list[dict], manifest: dict) -> list[Path]:
    if not overview or not by_source or not rejections:
        raise ValueError("Incomplete aggregate reports")
    if manifest.get("read_train_validation_test") is not False or manifest.get("model_trained") is not False or manifest.get("labels_independently_verified") is not False:
        raise ValueError("Unsafe report manifest")
    report_dir.mkdir(parents=True, exist_ok=True)
    output = []
    for name, rows in (("overview", overview), ("by_source", by_source), ("reasons", rejections)):
        path = report_dir / f"{PREFIX}_{name}.csv"
        with path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        output.append(path)
    path = report_dir / f"{PREFIX}_manifest.json"
    path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    output.append(path)
    return output


def stage(inputs: list[Path], inventory_path: Path, output_db: Path, report_dir: Path,
          *, group_cap: int = 100, max_rows: int | None = None, grouper=None) -> tuple[dict, list[Path]]:
    """Run V10A with atomic DB output; no DATASET splits or models are touched."""
    if not inputs or group_cap < 1 or max_rows is not None and max_rows < 1:
        raise ValueError("Invalid V10A arguments")
    for path in inputs:
        require_inside(path, LOCAL_DATA, "Candidate input")
        if not path.is_file():
            raise FileNotFoundError(path)
        if not (path.name.lower().endswith(".csv") or path.name.lower().endswith(".csv.gz")):
            raise ValueError("Only CSV and CSV.GZ are supported")
    require_inside(output_db, LOCAL_DATA, "Staging DB")
    if report_dir.resolve() != DEFAULT_REPORTS.resolve():
        raise ValueError("Aggregate reports must remain in ml/reports")
    protected = {p.resolve() for p in inputs} | {inventory_path.resolve()}
    if output_db.resolve() in protected or output_db.exists():
        raise FileExistsError("Output SQLite path is protected or already exists; choose a fresh --output-db")
    temp_db = output_db.with_suffix(".sqlite.partial")
    if temp_db.exists():
        raise FileExistsError(f"Leftover partial SQLite database; inspect manually: {temp_db}")
    # Validate report paths are not input data paths.
    report_names = {f"{PREFIX}_{suffix}.{ext}" for suffix, ext in
                    (("overview", "csv"), ("by_source", "csv"), ("reasons", "csv"), ("manifest", "json"))}
    if any((report_dir / name).resolve() in protected for name in report_names):
        raise ValueError("Refusing to overwrite an input with a report")
    inventory = load_group_inventory(inventory_path)
    input_metadata = [{"name": p.name, "bytes": p.stat().st_size, "sha256": fingerprint_file(p)} for p in inputs]
    output_db.parent.mkdir(parents=True, exist_ok=True)
    totals: Counter = Counter()
    per_source: dict[str, Counter] = defaultdict(Counter)
    try:
        # sqlite3.Connection's own context manager commits / rolls back but DOES
        # NOT close the connection. Windows refuses to rename/unlink an open
        # SQLite file (WinError 32); close explicitly before touching paths.
        with closing(sqlite3.connect(temp_db)) as db:
            with db:
                initialize_db(db)
                remaining = max_rows
                for path in inputs:
                    if remaining is not None and remaining <= 0:
                        break
                    n = inspect_file(path, inventory, db, totals, per_source, group_cap=group_cap,
                                     max_rows=remaining, grouper=grouper)
                    if remaining is not None:
                        remaining -= n
                overview, by_source, reasons, manifest = build_reports(
                    db, totals, per_source, input_metadata, len(inventory), group_cap,
                    partial_run=max_rows is not None)
                if not totals["input_rows"]:
                    raise ValueError("Source contains no candidate rows")
        # File handles are now closed on every platform before atomic promotion.
        temp_db.replace(output_db)
    except Exception:
        # Closing must also precede cleanup on errors; do not shadow the
        # original exception with an unlink error caused by a live handle.
        if temp_db.exists():
            temp_db.unlink()
        raise
    outputs = write_reports(report_dir, overview, by_source, reasons, manifest)
    return overview[0], outputs


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, action="append", dest="inputs", help="Local CSV/CSV.GZ candidate input; repeatable")
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument("--output-db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--max-per-group", type=int, default=100)
    parser.add_argument("--max-rows", type=int, default=None, help="Optional smoke-test row cap; use a different --output-db")
    args = parser.parse_args(argv)
    inputs = args.inputs or [DEFAULT_INPUT]
    try:
        result, outputs = stage(inputs, args.inventory, args.output_db, DEFAULT_REPORTS,
                                group_cap=args.max_per_group, max_rows=args.max_rows)
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.exit(status=1, message=f"V10A stopped safely: {exc}\n")
    print("PHISHGUARD AI V10A — LARGE-SCALE CANDIDATE STAGING")
    print(f"Rows read: {result['input_rows']:,}")
    print(f"Unique URLs staged: {result['unique_staged_urls']:,}")
    print(f"Distinct new domain groups: {result['unique_staged_groups']:,}")
    print(f"Existing domain group rows blocked: {result['excluded_original_group_rows']:,}")
    print(f"Candidates with paths: {result['staged_with_path']:,}")
    print("Labels NOT independently verified; no TRAIN/VALIDATION/TEST used or modified.")
    print(f"Local SQLite (do not commit): {args.output_db}")
    for p in outputs:
        print(f"Aggregate report: {p}")


if __name__ == "__main__":
    main()
