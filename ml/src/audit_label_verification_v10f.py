"""PhishGuard V10F: offline, conservative review-attestation registry.

Reads existing V10D and V10E databases read-only; optional locally supplied
review attestations are *claims*, not automatically verified ground truth.
Two independent reviewer/reference attestations can mark an item as ready for
human adjudication; NEVER eligible for training or exported as trusted labels.

No network, no browser automation, no URL fetching, no TRAIN/VALIDATION/TEST.
Only aggregate reports under ml/reports; sensitive identifiers stay in an
ignored SQLite under ml/data/candidate_sources.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sqlite3
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import urlsplit

BASE = Path(__file__).resolve().parents[1]
LOCAL = BASE / "data" / "candidate_sources"
REPORTS = BASE / "reports"
V10D = LOCAL / "v10" / "v10d_provenance.sqlite"
V10E = LOCAL / "v10" / "v10e_label_evidence.sqlite"
DEFAULT_OUTPUT = LOCAL / "v10" / "v10f_verification_review.sqlite"
TEMPLATE = LOCAL / "v10f" / "evidence_template.csv"
PREFIX = "label_verification_v10f"
EVIDENCE_FIELDS = (
    "url_hash", "asserted_label", "evidence_kind", "evidence_reference",
    "reviewer_id", "reviewed_at", "evidence_observed_at", "independent_from_source",
    "review_notes",
)
KIND = {"independent_report", "manual_analyst_review", "site_owner_attestation"}
STATUS = (
    "awaiting_evidence", "one_attestation", "corroborated_needs_adjudication",
    "insufficient_independence", "stale_evidence", "contradictory_evidence_quarantine",
    "source_conflict_quarantine", "group_conflict_quarantine",
)
REVIEWER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,79}$")
HEX = re.compile(r"^[a-f0-9]{64}$")
MAX_NOTE_LEN = 1000


def require_inside(path: Path, parent: Path, description: str) -> Path:
    resolved = path.resolve()
    if not resolved.is_relative_to(parent.resolve()):
        raise ValueError(f"{description} must be inside {parent.resolve()}")
    return resolved


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def readonly(path: Path) -> sqlite3.Connection:
    if not path.is_file():
        raise FileNotFoundError(path)
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def check_columns(db: sqlite3.Connection, table: str, expected: set[str]):
    actual = {row[1] for row in db.execute(f"PRAGMA table_info({table})")}
    if not expected.issubset(actual):
        raise ValueError(f"Incompatible {table} schema: missing {sorted(expected - actual)}")


def validate_sources(v10d: sqlite3.Connection, v10e: sqlite3.Connection, digest: str) -> int:
    for db in (v10d, v10e):
        if db.execute("PRAGMA quick_check").fetchone()[0] != "ok":
            raise ValueError("Invalid upstream database")
    check_columns(v10d, "urls", {"url_hash", "group_key"})
    check_columns(v10d, "group_diagnostics", {"group_key", "has_phishing_claim", "has_benign_claim"})
    check_columns(v10e, "decisions", {"url_hash", "group_key", "category", "claimed_phishing", "claimed_benign"})
    check_columns(v10e, "audit_meta", {"key", "value"})
    found = v10e.execute("SELECT value FROM audit_meta WHERE key='input_database_sha256'").fetchone()
    if found is None or found[0] != digest:
        raise ValueError("V10E and V10D databases do not match (SHA256)")
    n = v10d.execute("SELECT COUNT(*) FROM urls").fetchone()[0]
    m = v10e.execute("SELECT COUNT(*) FROM decisions").fetchone()[0]
    if n < 1 or n != m:
        raise ValueError("V10E decision count differs from V10D URLs")
    # Full referential alignment; do not rely on equal row counts alone.
    v10e.execute("ATTACH DATABASE ? AS upstream", (Path(v10d.execute("PRAGMA database_list").fetchone()[2]).resolve().as_uri() + "?mode=ro",))
    try:
        inconsistent = v10e.execute("""
            SELECT 1 FROM decisions d LEFT JOIN upstream.urls u ON d.url_hash=u.url_hash
            WHERE u.url_hash IS NULL OR d.group_key!=u.group_key LIMIT 1
        """).fetchone()
        if inconsistent:
            raise ValueError("V10E candidate hashes/groups differ from V10D")
    finally:
        v10e.execute("DETACH DATABASE upstream")
    return n


def utc_timestamp(value: str) -> datetime | None:
    if not isinstance(value, str) or not value.strip() or len(value) > 48:
        return None
    try:
        parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        if parsed.tzinfo is None or parsed.utcoffset() is None:
            return None
        return parsed.astimezone(timezone.utc)
    except (ValueError, TypeError, OverflowError):
        return None


def evidence_host(value: str) -> str | None:
    if not isinstance(value, str) or len(value) > 1024:
        return None
    try:
        parts = urlsplit(value.strip())
        if (parts.scheme.lower() != "https" or parts.username is not None
                or parts.password is not None or not parts.hostname
                or parts.port not in (None, 443)):
            return None
        host = parts.hostname.encode("idna").decode("ascii").lower()
        if "." not in host or host.startswith(".") or ".." in host or any(
            not item or item.startswith("-") or item.endswith("-") for item in host.split(".")
        ):
            return None
        return host
    except (ValueError, UnicodeError):
        return None


def create_db(db: sqlite3.Connection):
    db.executescript("""
        PRAGMA journal_mode=DELETE;
        PRAGMA synchronous=NORMAL;
        CREATE TABLE attestations (
            attestation_hash TEXT PRIMARY KEY,
            url_hash TEXT NOT NULL,
            asserted_label INTEGER NOT NULL CHECK(asserted_label IN (0,1)),
            evidence_kind TEXT NOT NULL,
            evidence_reference TEXT NOT NULL,
            evidence_hostname TEXT NOT NULL,
            reviewer_id TEXT NOT NULL,
            reviewed_at TEXT NOT NULL,
            evidence_observed_at TEXT NOT NULL,
            independent_from_source INTEGER NOT NULL CHECK(independent_from_source IN (0,1)),
            review_notes TEXT NOT NULL
        );
        CREATE INDEX ix_attestations_url ON attestations(url_hash);
        CREATE TABLE review_decisions (
            url_hash TEXT PRIMARY KEY,
            group_key TEXT NOT NULL,
            source_review_category TEXT NOT NULL,
            review_status TEXT NOT NULL,
            asserted_label INTEGER,
            attestation_count INTEGER NOT NULL,
            independent_reviewers INTEGER NOT NULL,
            independent_reference_hosts INTEGER NOT NULL,
            independently_verified INTEGER NOT NULL DEFAULT 0 CHECK(independently_verified=0),
            training_eligible INTEGER NOT NULL DEFAULT 0 CHECK(training_eligible=0)
        );
        CREATE INDEX ix_review_status ON review_decisions(review_status);
        CREATE TABLE audit_meta(key TEXT PRIMARY KEY,value TEXT NOT NULL);
    """)


def import_evidence(db: sqlite3.Connection, path: Path | None, v10e: sqlite3.Connection,
                    *, max_age_days: int, now: datetime) -> Counter:
    counts = Counter()
    if path is None:
        return counts
    require_inside(path, LOCAL, "Evidence CSV")
    if not path.is_file() or not (path.name.endswith(".csv") or path.name.endswith(".csv.gz")):
        raise FileNotFoundError("Evidence must be an existing .csv or .csv.gz inside ignored local data")
    import gzip
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)) or set(reader.fieldnames) != set(EVIDENCE_FIELDS):
            raise ValueError(f"Evidence CSV must contain exactly: {', '.join(EVIDENCE_FIELDS)}")
        for row in reader:
            counts["evidence_rows"] += 1
            if None in row or not all(isinstance(v, str) for v in row.values()):
                counts["invalid_row"] += 1
                continue
            url_hash = row["url_hash"].strip()
            label = row["asserted_label"].strip()
            kind = row["evidence_kind"].strip()
            ref = row["evidence_reference"].strip()
            reviewer = row["reviewer_id"].strip()
            reviewed = utc_timestamp(row["reviewed_at"])
            observed = utc_timestamp(row["evidence_observed_at"])
            independent = row["independent_from_source"].strip().lower()
            notes = row["review_notes"].strip()
            host = evidence_host(ref)
            if not HEX.fullmatch(url_hash) or not v10e.execute(
                "SELECT 1 FROM decisions WHERE url_hash=?", (url_hash,)).fetchone():
                counts["unknown_url"] += 1
                continue
            if (label not in ("0", "1") or kind not in KIND or not host
                    or not REVIEWER.fullmatch(reviewer) or independent not in ("yes", "no")
                    or reviewed is None or observed is None or len(notes) > MAX_NOTE_LEN
                    or not notes or reviewed > now or observed > reviewed):
                counts["invalid_attestation"] += 1
                continue
            stale = (now - observed).days > max_age_days
            # Retain stale evidence in local registry but never let it corroborate.
            attestation = (
                url_hash, int(label), kind, ref, host, reviewer,
                reviewed.isoformat(), observed.isoformat(), int(independent == "yes"), notes,
            )
            digest = hashlib.sha256(json.dumps(attestation, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
            inserted = db.execute("""INSERT OR IGNORE INTO attestations (
                attestation_hash,url_hash,asserted_label,evidence_kind,evidence_reference,
                evidence_hostname,reviewer_id,reviewed_at,evidence_observed_at,
                independent_from_source,review_notes
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?)""", (digest, *attestation)).rowcount
            if not inserted:
                counts["duplicate_attestation"] += 1
            elif stale:
                counts["stale_attestation"] += 1
            else:
                counts["stored_current_attestation"] += 1
    db.commit()
    return counts


def review_status(category: str, claim_phish: bool, claim_benign: bool,
                  rows: list[tuple[int, str, str, str, int, str]], cutoff: datetime
                 ) -> tuple[str, int | None, int, int, int]:
    """Return (status, chosen_label, n, independent_reviewers, independent_hosts).

    Distinct reviewer IDs AND distinct reference hosts are necessary but not
    sufficient for human adjudication. This code never confirms truth.
    """
    if category == "conflicting_claims_quarantine":
        return "source_conflict_quarantine", None, len(rows), 0, 0
    if not rows:
        return "awaiting_evidence", None, 0, 0, 0
    current = [r for r in rows if utc_timestamp(r[5]) >= cutoff]
    if not current:
        return "stale_evidence", None, len(rows), 0, 0
    labels = {r[0] for r in current}
    if len(labels) > 1:
        return "contradictory_evidence_quarantine", None, len(rows), 0, 0
    chosen = next(iter(labels))
    if (chosen == 0 and (claim_phish or category == "unlabeled_in_phishing_claim_group")) or (chosen == 1 and claim_benign):
        return "source_conflict_quarantine", None, len(rows), 0, 0
    independent = [r for r in current if r[4] == 1 and r[3] != "manual_analyst_review"]
    n_reviewers = len({r[2] for r in independent})
    n_hosts = len({r[1] for r in independent})
    if len(current) == 1:
        return "one_attestation", chosen, len(rows), n_reviewers, n_hosts
    if n_reviewers >= 2 and n_hosts >= 2:
        return "corroborated_needs_adjudication", chosen, len(rows), n_reviewers, n_hosts
    return "insufficient_independence", chosen, len(rows), n_reviewers, n_hosts


def compute_decisions(dest: sqlite3.Connection, v10e: sqlite3.Connection,
                      *, max_age_days: int, now: datetime) -> dict:
    cutoff = now - timedelta(days=max_age_days)
    totals = Counter()
    # Batched inserts, indexed attestation lookups for ~millions of URLs.
    buffer = []
    for url_hash, group, category, claim_phish, claim_benign in v10e.execute(
        "SELECT url_hash,group_key,category,claimed_phishing,claimed_benign FROM decisions ORDER BY url_hash"
    ):
        rows = list(dest.execute("""
            SELECT asserted_label,evidence_hostname,reviewer_id,evidence_kind,independent_from_source,evidence_observed_at
            FROM attestations WHERE url_hash=?
        """, (url_hash,)))
        status, label, n, reviewers, hosts = review_status(
            category, bool(claim_phish), bool(claim_benign), rows, cutoff
        )
        buffer.append((url_hash, group, category, status, label, n, reviewers, hosts))
        totals[status] += 1
        totals["candidate_urls"] += 1
        if len(buffer) >= 5000:
            dest.executemany("""INSERT INTO review_decisions (
                url_hash,group_key,source_review_category,review_status,asserted_label,
                attestation_count,independent_reviewers,independent_reference_hosts
            ) VALUES (?,?,?,?,?,?,?,?)""", buffer)
            buffer.clear()
    if buffer:
        dest.executemany("""INSERT INTO review_decisions (
            url_hash,group_key,source_review_category,review_status,asserted_label,
            attestation_count,independent_reviewers,independent_reference_hosts
        ) VALUES (?,?,?,?,?,?,?,?)""", buffer)
    # Conservative group quarantine: a human claim of benign that coexists with
    # any phishing *provider claim* in same group is unsafe for promotion.
    # If new review attestations themselves disagree in a group, quarantine all.
    for group, in dest.execute("""
        SELECT group_key FROM review_decisions
        GROUP BY group_key
        HAVING MIN(asserted_label)=0 AND MAX(asserted_label)=1
    """):
        dest.execute("""UPDATE review_decisions
            SET review_status='group_conflict_quarantine', asserted_label=NULL,
                independent_reviewers=0, independent_reference_hosts=0
            WHERE group_key=?""", (group,))
    dest.commit()
    totals = Counter(dict(dest.execute(
        "SELECT review_status,COUNT(*) FROM review_decisions GROUP BY review_status"
    )))
    totals["candidate_urls"] = sum(totals.values())
    totals["candidate_groups"] = dest.execute(
        "SELECT COUNT(DISTINCT group_key) FROM review_decisions"
    ).fetchone()[0]
    totals["evidence_attestations"] = dest.execute("SELECT COUNT(*) FROM attestations").fetchone()[0]
    return dict(totals)


def write_reports(report_dir: Path, prefix: str, overview: dict, by_status: list[dict],
                  evidence_reasons: list[dict], manifest: dict) -> list[Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    outputs = []
    for suffix, rows, columns in (
        ("overview", [overview], list(overview)),
        ("by_status", by_status, ["review_status", "urls"]),
        ("evidence_reasons", evidence_reasons, ["reason", "rows"]),
    ):
        path = report_dir / f"{prefix}_{suffix}.csv"
        if path.exists():
            raise FileExistsError(path)
        partial = Path(str(path) + ".partial")
        try:
            with partial.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)
            partial.replace(path)
        except Exception:
            partial.unlink(missing_ok=True)
            raise
        outputs.append(path)
    file = report_dir / f"{prefix}_manifest.json"
    if file.exists():
        raise FileExistsError(file)
    file.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    outputs.append(file)
    return outputs


def make_template(path: Path = TEMPLATE) -> Path:
    require_inside(path, LOCAL, "Template output")
    if not path.name.endswith(".csv") or path.exists():
        raise ValueError("Template must be a new local .csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerow(EVIDENCE_FIELDS)
    return path


def audit(v10d_path: Path = V10D, v10e_path: Path = V10E,
          output: Path = DEFAULT_OUTPUT, evidence: Path | None = None,
          report_dir: Path = REPORTS, *, max_age_days: int = 180,
          now: datetime | None = None) -> tuple[dict, list[Path]]:
    now = now or datetime.now(timezone.utc)
    if not 1 <= max_age_days <= 3650 or now.utcoffset() is None:
        raise ValueError("Invalid age window or missing timezone")
    now = now.astimezone(timezone.utc)
    require_inside(v10d_path, LOCAL, "V10D input")
    require_inside(v10e_path, LOCAL, "V10E input")
    require_inside(output, LOCAL, "V10F output")
    if report_dir.resolve() != REPORTS.resolve():
        raise ValueError("Aggregate reports must be in ml/reports")
    if output.suffix != ".sqlite" or output.exists() or output.resolve() in (v10d_path.resolve(), v10e_path.resolve()):
        raise FileExistsError("Output must be a new local SQLite database")
    if evidence is not None:
        require_inside(evidence, LOCAL, "Evidence CSV")
        if evidence.resolve() in {v10d_path.resolve(), v10e_path.resolve(), output.resolve()}:
            raise ValueError("Evidence input overlaps databases")
    if not v10d_path.is_file() or not v10e_path.is_file():
        raise FileNotFoundError("V10D and V10E must already exist")
    partial = Path(str(output) + ".partial")
    if partial.exists():
        raise FileExistsError("Partial V10F file exists; inspect before retrying")
    d_hash = file_sha(v10d_path)
    e_hash = file_sha(v10e_path)
    metadata = {"v10d_sha256": d_hash, "v10e_sha256": e_hash,
                "evidence_sha256": file_sha(evidence) if evidence else None,
                "max_age_days": max_age_days}
    run_hash = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()[:12]
    prefix = f"{PREFIX}_{run_hash}"
    paths = [report_dir / f"{prefix}_{name}.{extension}" for name, extension in (
        ("overview", "csv"), ("by_status", "csv"),
        ("evidence_reasons", "csv"), ("manifest", "json")
    )]
    if any(p.exists() or Path(str(p) + ".partial").exists() for p in paths):
        raise FileExistsError("Reports for these inputs already exist; refuse to overwrite")
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        with closing(readonly(v10d_path)) as v10d:
            with closing(readonly(v10e_path)) as v10e:
                n = validate_sources(v10d, v10e, d_hash)
                with closing(sqlite3.connect(partial)) as db:
                    with db:
                        create_db(db)
                        reasons = import_evidence(db, evidence, v10e, max_age_days=max_age_days, now=now)
                        results = compute_decisions(db, v10e, max_age_days=max_age_days, now=now)
                        db.execute("INSERT INTO audit_meta(key,value) VALUES(?,?)", ("input_v10e_sha256", e_hash))
                        db.execute("INSERT INTO audit_meta(key,value) VALUES(?,?)", ("input_v10d_sha256", d_hash))
                        if results["candidate_urls"] != n:
                            raise ValueError("Unexpected candidate count")
        partial.replace(output)
    except Exception:
        partial.unlink(missing_ok=True)
        raise
    overview = {
        "candidate_urls": results["candidate_urls"],
        "candidate_groups": results["candidate_groups"],
        "evidence_rows": reasons["evidence_rows"],
        "evidence_attestations": results["evidence_attestations"],
        "awaiting_evidence": results.get("awaiting_evidence", 0),
        "corroborated_needs_adjudication": results.get("corroborated_needs_adjudication", 0),
        "quarantined": sum(results.get(s, 0) for s in STATUS if s.endswith("quarantine")),
        "independently_verified_labels": 0,
        "training_eligible": 0,
        "training_rows_added": 0,
    }
    by_status = [{"review_status": s, "urls": results.get(s, 0)} for s in STATUS]
    evidence_reasons = [{"reason": k, "rows": v} for k, v in sorted(reasons.items())]
    manifest = {
        "kind": "phishguard_v10f_offline_review_attestation_registry",
        "schema_version": 1,
        "sources": {"v10d_name": v10d_path.name, "v10e_name": v10e_path.name,
                    "v10d_sha256": d_hash, "v10e_sha256": e_hash,
                    "evidence_name": evidence.name if evidence else None,
                    "evidence_sha256": metadata["evidence_sha256"]},
        "policy": {"independent_reviewer_count": 2, "distinct_reference_hosts": 2,
                   "age_window_days": max_age_days, "review_ready_is_not_approval": True},
        "all_external_evidence_is_unverified_user_attestation": True,
        "independently_verified_labels": 0,
        "training_eligible": 0,
        "no_train_validation_test_access": True,
        "no_network_requests": True,
        "no_model_training": True,
        "no_url_or_group_data_in_reports": True,
        "sensitive_data_only_local_in_ignored_storage": True,
        "notes": "Corroborated means review-ready ONLY. Two self-reported references do not establish ground truth; separate source authenticity, rights, temporal and label adjudication gates required.",
    }
    return overview, write_reports(report_dir, prefix, overview, by_status, evidence_reasons, manifest)


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v10d", type=Path, default=V10D)
    parser.add_argument("--v10e", type=Path, default=V10E)
    parser.add_argument("--output-db", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--evidence", type=Path, default=None)
    parser.add_argument("--max-age-days", type=int, default=180)
    parser.add_argument("--make-template", action="store_true", help="Create empty local reviewer evidence template")
    parser.add_argument("--template-output", type=Path, default=TEMPLATE)
    args = parser.parse_args(argv)
    try:
        if args.make_template:
            if args.evidence is not None:
                parser.error("--make-template cannot be combined with --evidence")
            print("Local evidence template (DO NOT COMMIT):", make_template(args.template_output))
            return
        overview, files = audit(args.v10d, args.v10e, args.output_db,
                                args.evidence, max_age_days=args.max_age_days)
    except (ValueError, OSError, sqlite3.Error) as exc:
        parser.exit(1, f"V10F stopped safely: {exc}\n")
    print("PHISHGUARD V10F — OFFLINE VERIFICATION EVIDENCE REGISTRY")
    for k, v in overview.items():
        print(f"{k}: {v:,}")
    print(f"Local review registry (DO NOT COMMIT): {args.output_db}")
    for path in files:
        print(f"Aggregate report: {path}")
    print("No independently verified labels. No automatic training eligibility or model changes.")


if __name__ == "__main__":
    main()
