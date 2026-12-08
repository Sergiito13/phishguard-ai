"""PhishGuard V10E: conservative label-evidence triage for V10D local SQLite.

Reads V10D *read-only*. Writes a separate ignored SQLite with per-URL hashes,
review decisions and aggregate reports. May optionally export a LOCAL, sensitive
URL-level review CSV. No URL/network visit, no source-claim truth verification,
no label promotion, and no access to TRAIN/VALIDATION/TEST.

Decisions describe *review priority*, NOT ground-truth labels or permission to train.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

ML_DIR = Path(__file__).resolve().parents[1]
LOCAL_DATA = ML_DIR / "data" / "candidate_sources"
REPORTS = ML_DIR / "reports"
DEFAULT_INPUT = LOCAL_DATA / "v10" / "v10d_provenance.sqlite"
DEFAULT_OUTPUT = LOCAL_DATA / "v10" / "v10e_label_evidence.sqlite"
DEFAULT_REVIEW_CSV = LOCAL_DATA / "v10e" / "unlabeled_review_queue.csv"
PREFIX = "label_evidence_v10e"

CATEGORIES = (
    "conflicting_claims_quarantine",
    "unlabeled_in_phishing_claim_group",
    "provider_phishing_claim_review",
    "other_phishing_claim_review",
    "benign_claim_review",
    "unlabeled_review",
)
REVIEWABLE = set(CATEGORIES) - {"conflicting_claims_quarantine"}
REVIEW_CSV_FIELDS = (
    "url", "url_hash", "group_key", "review_category", "source_id",
    "first_source_event_time", "last_source_event_time", "review_status",
    "reviewer_label", "evidence_reference", "reviewed_at", "notes",
)


def require_inside(path: Path, parent: Path, description: str) -> Path:
    full = path.resolve()
    if not full.is_relative_to(parent.resolve()):
        raise ValueError(f"{description} must remain inside {parent.resolve()}")
    return full


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def connect_readonly(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def validate_source(db: sqlite3.Connection) -> None:
    required = {
        "urls": {"url_hash", "url", "group_key", "has_path", "has_query"},
        "observations": {"observation_hash", "url_hash", "source_id", "source_event_time", "claimed_label", "label_status"},
        "group_diagnostics": {"group_key", "has_phishing_claim", "has_benign_claim", "has_unlabeled", "status"},
    }
    for table, columns in required.items():
        found = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
        if not columns.issubset(found):
            raise ValueError(f"V10D schema mismatch in {table}: missing {sorted(columns - found)}")
    if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
        raise ValueError("Invalid V10D database integrity")
    if db.execute("SELECT COUNT(*) FROM urls").fetchone()[0] < 1:
        raise ValueError("V10D contains no candidates")
    dangling = db.execute("""
        SELECT COUNT(*) FROM urls u
        WHERE NOT EXISTS (SELECT 1 FROM observations o WHERE o.url_hash=u.url_hash)
    """).fetchone()[0]
    if dangling:
        raise ValueError("V10D contains candidate URLs without provenance")


def create_decisions(db: sqlite3.Connection) -> None:
    db.executescript("""
        PRAGMA journal_mode=DELETE;
        PRAGMA synchronous=NORMAL;
        CREATE TABLE decisions (
            url_hash TEXT PRIMARY KEY,
            group_key TEXT NOT NULL,
            category TEXT NOT NULL,
            has_path INTEGER NOT NULL,
            has_query INTEGER NOT NULL,
            observation_count INTEGER NOT NULL,
            distinct_source_count INTEGER NOT NULL,
            first_source_event_time TEXT NOT NULL,
            last_source_event_time TEXT NOT NULL,
            claimed_phishing INTEGER NOT NULL,
            claimed_benign INTEGER NOT NULL,
            independently_verified INTEGER NOT NULL DEFAULT 0 CHECK(independently_verified=0),
            training_eligible INTEGER NOT NULL DEFAULT 0 CHECK(training_eligible=0)
        );
        CREATE INDEX ix_decision_category_group ON decisions(category,group_key);
        CREATE TABLE audit_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
    """)


def classify(*, group_phish: int, group_benign: int, url_phish: int,
             url_benign: int, provider_phish: int) -> str:
    """Never treat provider claims, HTML 200 or rights text as verified ground truth."""
    if (group_phish and group_benign) or (url_phish and url_benign):
        return "conflicting_claims_quarantine"
    if url_phish:
        return "provider_phishing_claim_review" if provider_phish else "other_phishing_claim_review"
    if url_benign:
        return "benign_claim_review"
    if group_phish:
        return "unlabeled_in_phishing_claim_group"
    return "unlabeled_review"


SOURCE_EVIDENCE_SQL = """
    SELECT u.url_hash, u.group_key, u.has_path, u.has_query,
           gd.has_phishing_claim, gd.has_benign_claim,
           MAX(CASE WHEN o.claimed_label=1 THEN 1 ELSE 0 END) AS url_phish,
           MAX(CASE WHEN o.claimed_label=0 THEN 1 ELSE 0 END) AS url_benign,
           MAX(CASE WHEN o.claimed_label=1
                     AND o.source_id='phishtank_online_valid'
                     AND o.label_status='source_claimed_verified'
                    THEN 1 ELSE 0 END) AS provider_phish,
           COUNT(*) AS observations,
           COUNT(DISTINCT o.source_id) AS sources,
           MIN(o.source_event_time) AS event_first,
           MAX(o.source_event_time) AS event_last
    FROM urls u
    JOIN observations o ON o.url_hash=u.url_hash
    JOIN group_diagnostics gd ON gd.group_key=u.group_key
    GROUP BY u.url_hash, u.group_key, u.has_path, u.has_query,
             gd.has_phishing_claim, gd.has_benign_claim
    ORDER BY u.url_hash
"""


def write_decisions(source: sqlite3.Connection, dest: sqlite3.Connection) -> dict:
    totals = Counter()
    pending = []
    for item in source.execute(SOURCE_EVIDENCE_SQL):
        (url_hash, group, has_path, has_query, gp, gb, up, ub,
         provider, n_observations, n_sources, event_first, event_last) = item
        category = classify(group_phish=gp, group_benign=gb, url_phish=up,
                            url_benign=ub, provider_phish=provider)
        pending.append((url_hash, group, category, has_path, has_query,
                        n_observations, n_sources, event_first, event_last, up, ub))
        totals[category] += 1
        totals["candidate_urls"] += 1
        totals["observations"] += n_observations
        totals["urls_with_paths"] += bool(has_path)
        totals["urls_with_queries"] += bool(has_query)
        if len(pending) >= 5000:
            dest.executemany("""
                INSERT INTO decisions (url_hash,group_key,category,has_path,has_query,
                    observation_count,distinct_source_count,first_source_event_time,
                    last_source_event_time,claimed_phishing,claimed_benign)
                VALUES (?,?,?,?,?,?,?,?,?,?,?)""", pending)
            pending.clear()
    if pending:
        dest.executemany("""
            INSERT INTO decisions (url_hash,group_key,category,has_path,has_query,
                observation_count,distinct_source_count,first_source_event_time,
                last_source_event_time,claimed_phishing,claimed_benign)
            VALUES (?,?,?,?,?,?,?,?,?,?,?)""", pending)
    totals["candidate_groups"] = dest.execute("SELECT COUNT(DISTINCT group_key) FROM decisions").fetchone()[0]
    totals["independently_verified"] = 0
    totals["training_eligible"] = 0
    if not totals["candidate_urls"]:
        raise ValueError("No candidate decisions were produced")
    dest.commit()
    return dict(totals)


def report_rows(source: sqlite3.Connection, decisions: sqlite3.Connection,
                totals: dict) -> tuple[list[dict], list[dict], list[dict]]:
    overview = [{
        "candidate_urls": totals["candidate_urls"],
        "candidate_groups": totals["candidate_groups"],
        "provenance_observations": totals["observations"],
        "urls_with_paths": totals["urls_with_paths"],
        "urls_with_queries": totals["urls_with_queries"],
        "provider_phishing_claim_review": totals.get("provider_phishing_claim_review", 0),
        "other_phishing_claim_review": totals.get("other_phishing_claim_review", 0),
        "unlabeled_review": totals.get("unlabeled_review", 0),
        "unlabeled_in_phishing_claim_group": totals.get("unlabeled_in_phishing_claim_group", 0),
        "benign_claim_review": totals.get("benign_claim_review", 0),
        "conflicting_claims_quarantine": totals.get("conflicting_claims_quarantine", 0),
        "independently_verified_labels": 0,
        "training_eligible": 0,
        "train_rows_added": 0,
    }]
    by_source = [{
        "source_id": sid,
        "observations": n,
        "phishing_claim_observations": phishing,
        "benign_claim_observations": benign,
        "unlabeled_observations": unlabeled,
    } for sid, n, phishing, benign, unlabeled in source.execute("""
        SELECT source_id, COUNT(*),
               SUM(CASE WHEN claimed_label=1 THEN 1 ELSE 0 END),
               SUM(CASE WHEN claimed_label=0 THEN 1 ELSE 0 END),
               SUM(CASE WHEN claimed_label IS NULL THEN 1 ELSE 0 END)
        FROM observations GROUP BY source_id ORDER BY source_id
    """)]
    # A group can contain candidates with different review priorities.
    by_category = [{
        "review_category": category,
        "urls": n,
        "distinct_groups": ng,
        "with_paths": wp,
        "with_queries": wq,
        "training_eligible": 0,
    } for category, n, ng, wp, wq in decisions.execute("""
        SELECT category, COUNT(*), COUNT(DISTINCT group_key), SUM(has_path), SUM(has_query)
        FROM decisions GROUP BY category ORDER BY category
    """)]
    return overview, by_source, by_category


def write_csv_atomic(path: Path, rows: list[dict], fields: list[str]) -> None:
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


def save_reports(report_dir: Path, prefix: str, overview: list[dict], sources: list[dict],
                 categories: list[dict], manifest: dict) -> list[Path]:
    banned = {"url", "url_hash", "group_key", "hostname", "source_reference", "rights_declaration"}
    for rows in (overview, sources, categories):
        for item in rows:
            if set(item) & banned:
                raise ValueError("Sensitive fields in aggregate reports")
    report_dir.mkdir(parents=True, exist_ok=True)
    entries = [
        ("overview", overview, list(overview[0])),
        ("by_source", sources, ["source_id", "observations", "phishing_claim_observations", "benign_claim_observations", "unlabeled_observations"]),
        ("by_category", categories, ["review_category", "urls", "distinct_groups", "with_paths", "with_queries", "training_eligible"]),
    ]
    output = []
    for suffix, rows, fields in entries:
        path = report_dir / f"{prefix}_{suffix}.csv"
        write_csv_atomic(path, rows, fields)
        output.append(path)
    manifest_path = report_dir / f"{prefix}_manifest.json"
    partial = Path(str(manifest_path) + ".partial")
    try:
        partial.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        partial.replace(manifest_path)
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    output.append(manifest_path)
    return output


def export_review_queue(source: sqlite3.Connection, decisions: sqlite3.Connection,
                        destination: Path, *, category: str = "unlabeled_review",
                        limit: int = 2500, max_per_group: int = 1) -> int:
    """Opt-in LOCAL URL-level queue for OFFLINE manual review. Never visits URLs.

    This is NOT a source of verified labels. Blank review fields are intentional.
    """
    require_inside(destination, LOCAL_DATA, "Review CSV")
    if not destination.name.lower().endswith(".csv"):
        raise ValueError("Review queue output must be CSV")
    if destination.exists() or Path(str(destination) + ".partial").exists():
        raise FileExistsError("Review queue already exists; choose a fresh path")
    if category not in REVIEWABLE:
        raise ValueError("Review queue requires a non-quarantine category")
    if not 1 <= limit <= 100000 or not 1 <= max_per_group <= 100:
        raise ValueError("Review queue limits outside allowed range")
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = Path(str(destination) + ".partial")
    count = 0
    try:
        with partial.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=REVIEW_CSV_FIELDS)
            writer.writeheader()
            # SQLite window function keeps per-group selection bounded without
            # transferring all candidate URLs into Python memory.
            cursor = decisions.execute("""
                WITH ranked AS (
                    SELECT url_hash,group_key,category,first_source_event_time,
                           last_source_event_time,
                           ROW_NUMBER() OVER (
                             PARTITION BY group_key
                             ORDER BY has_path DESC, has_query DESC, url_hash
                           ) AS rn
                    FROM decisions WHERE category=?
                )
                SELECT url_hash,group_key,category,first_source_event_time,
                       last_source_event_time
                FROM ranked WHERE rn<=? ORDER BY group_key,url_hash LIMIT ?
            """, (category, max_per_group, limit))
            for url_hash, group, kind, event_first, event_last in cursor:
                record = source.execute("SELECT url FROM urls WHERE url_hash=?", (url_hash,)).fetchone()
                first_source = source.execute("""
                    SELECT source_id FROM observations WHERE url_hash=? ORDER BY source_id LIMIT 1
                """, (url_hash,)).fetchone()
                if not record or not first_source:
                    raise ValueError("Inconsistent candidate evidence")
                writer.writerow({
                    "url": record[0], "url_hash": url_hash, "group_key": group,
                    "review_category": kind, "source_id": first_source[0],
                    "first_source_event_time": event_first,
                    "last_source_event_time": event_last,
                    "review_status": "unreviewed",
                    "reviewer_label": "", "evidence_reference": "", "reviewed_at": "",
                    "notes": "DO NOT auto-visit. Not an approved training label.",
                })
                count += 1
        partial.replace(destination)
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    return count


def audit(input_db: Path = DEFAULT_INPUT, output_db: Path = DEFAULT_OUTPUT,
          report_dir: Path = REPORTS, *, review_csv: Path | None = None,
          review_category: str = "unlabeled_review", review_limit: int = 2500,
          max_per_group: int = 1) -> tuple[dict, list[Path], int]:
    require_inside(input_db, LOCAL_DATA, "Input V10D SQLite")
    require_inside(output_db, LOCAL_DATA, "Output V10E SQLite")
    if report_dir.resolve() != REPORTS.resolve():
        raise ValueError("Reports must remain in ml/reports")
    if not input_db.is_file():
        raise FileNotFoundError(f"V10D SQLite missing: {input_db}")
    if input_db.resolve() == output_db.resolve() or output_db.exists():
        raise FileExistsError("V10E output overlaps existing data; select a fresh path")
    if review_csv is not None:
        require_inside(review_csv, LOCAL_DATA, "Review CSV")
        if review_csv.resolve() in (input_db.resolve(), output_db.resolve()):
            raise ValueError("Review queue cannot overwrite a database")
        if review_csv.exists() or Path(str(review_csv) + ".partial").exists():
            raise FileExistsError("Review queue output already exists")
        if review_category not in REVIEWABLE or not 1 <= review_limit <= 100000 or not 1 <= max_per_group <= 100:
            raise ValueError("Invalid review queue settings")
    temp_db = Path(str(output_db) + ".partial")
    if temp_db.exists():
        raise FileExistsError("Partial V10E SQLite exists; inspect before retrying")
    source_sha = sha256_file(input_db)
    prefix = f"{PREFIX}_{source_sha[:12]}"
    report_paths = [report_dir / f"{prefix}_{name}.{suffix}" for name, suffix in
                    (("overview", "csv"), ("by_source", "csv"),
                     ("by_category", "csv"), ("manifest", "json"))]
    if any(p.exists() or Path(str(p) + ".partial").exists() for p in report_paths):
        raise FileExistsError("Reports for this exact input already exist")
    output_db.parent.mkdir(parents=True, exist_ok=True)
    try:
        with closing(connect_readonly(input_db)) as original:
            validate_source(original)
            with closing(sqlite3.connect(temp_db)) as dest:
                with dest:
                    create_decisions(dest)
                    totals = write_decisions(original, dest)
                    dest.execute("INSERT INTO audit_meta(key,value) VALUES(?,?)",
                                 ("input_database_sha256", source_sha))
                    overview, sources, categories = report_rows(original, dest, totals)
                    review_rows = 0
                    # Review queue is opt-in. Reads full URLs only from local V10D,
                    # writes them exclusively to ignored local data.
                    if review_csv is not None:
                        review_rows = export_review_queue(original, dest, review_csv,
                            category=review_category, limit=review_limit,
                            max_per_group=max_per_group)
        # Explicit close for Windows before rename.
        temp_db.replace(output_db)
    except Exception:
        temp_db.unlink(missing_ok=True)
        if review_csv is not None:
            review_csv.unlink(missing_ok=True)
        raise
    manifest = {
        "kind": "phishguard_v10e_label_evidence_triage",
        "schema_version": 1,
        "input_database_name": input_db.name,
        "input_database_sha256": source_sha,
        "decision_policy": "No automatic label acceptance. Provider claims remain review-only.",
        "unlabeled_urls_are_not_benign": True,
        "any_train_eligible": False,
        "independent_verification_performed": False,
        "source_rights_not_independently_verified": True,
        "input_opened_read_only": True,
        "no_network_requests": True,
        "no_official_split_access": True,
        "model_trained": False,
        "rows_promoted_to_train": 0,
        "urls_only_in_local_ignored_storage": True,
        "review_queue_exported": review_csv is not None,
        "review_queue_rows": review_rows,
        "review_queue_never_automatically_visited": True,
        "notes": "Local review queue is untrusted and may contain dangerous URLs. Do not open links automatically. A completed review is not itself a verified training label without evidence checks.",
    }
    outputs = save_reports(report_dir, prefix, overview, sources, categories, manifest)
    return overview[0], outputs, review_rows


def export_existing(input_db: Path, output_db: Path, review_csv: Path,
                    *, review_category: str = "unlabeled_review",
                    review_limit: int = 2500, max_per_group: int = 1) -> int:
    """Export an optional local review queue after the original audit is complete.

    This is read-only for both databases and rejects V10D/V10E mismatches.
    """
    require_inside(input_db, LOCAL_DATA, "Input V10D SQLite")
    require_inside(output_db, LOCAL_DATA, "Existing V10E SQLite")
    require_inside(review_csv, LOCAL_DATA, "Review CSV")
    if not input_db.is_file() or not output_db.is_file():
        raise FileNotFoundError("Both V10D and V10E local SQLite files must exist")
    fingerprint = sha256_file(input_db)
    with closing(connect_readonly(input_db)) as original:
        validate_source(original)
        with closing(connect_readonly(output_db)) as decisions:
            try:
                stored = decisions.execute(
                    "SELECT value FROM audit_meta WHERE key='input_database_sha256'"
                ).fetchone()
            except sqlite3.Error as exc:
                raise ValueError("Not a V10E evidence database") from exc
            if stored is None or stored[0] != fingerprint:
                raise ValueError("V10E decision database does not match V10D source")
            return export_review_queue(
                original, decisions, review_csv, category=review_category,
                limit=review_limit, max_per_group=max_per_group)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-db", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-db", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--export-review-queue", action="store_true", help="Opt-in local URL-level CSV (never commit)")
    parser.add_argument("--export-only", action="store_true", help="Use an existing V10E database to export a review CSV later")
    parser.add_argument("--review-csv", type=Path, default=DEFAULT_REVIEW_CSV)
    parser.add_argument("--review-category", choices=sorted(REVIEWABLE), default="unlabeled_review")
    parser.add_argument("--review-limit", type=int, default=2500)
    parser.add_argument("--max-per-group", type=int, default=1)
    args = parser.parse_args(argv)
    try:
        if args.export_only:
            if not args.export_review_queue:
                parser.error("--export-only requires --export-review-queue")
            count = export_existing(args.input_db, args.output_db, args.review_csv,
                review_category=args.review_category, review_limit=args.review_limit,
                max_per_group=args.max_per_group)
            print(f"Sensitive LOCAL review queue (DO NOT COMMIT): {args.review_csv} | rows: {count}")
            print("All labels remain unverified; this only exports a local review queue.")
            return
        overview, files, count = audit(
            args.input_db, args.output_db,
            review_csv=args.review_csv if args.export_review_queue else None,
            review_category=args.review_category,
            review_limit=args.review_limit, max_per_group=args.max_per_group)
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.exit(1, f"V10E stopped safely: {exc}\n")
    print("PHISHGUARD V10E — LABEL EVIDENCE AND REVIEW TRIAGE")
    for key, value in overview.items():
        print(f"{key}: {value:,}")
    print(f"Local decision database (DO NOT COMMIT): {args.output_db}")
    for path in files:
        print(f"Aggregate report: {path}")
    if args.export_review_queue:
        print(f"Sensitive LOCAL review queue (DO NOT COMMIT): {args.review_csv} | rows: {count}")
    print("No independently verified benign/phishing labels. No TRAIN/VALIDATION/TEST or model touched.")


if __name__ == "__main__":
    main()
