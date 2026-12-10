"""PhishGuard V18.1: extend the private V18 review queue without altering V18 files.

Read an existing V10 Common Crawl SQLite candidate staging database (read-only).
Common Crawl records are UNLABELED, not evidence that a URL is benign.
Create a separate, immutable V18.1 addendum queue and blank review sheet.
Exclude complete original protected groups, all V13 candidates, every V17
CompPhish group, V13 reserved first-party groups, and the original V18 queue.
The existing V18 queue, reviews and manifest are NEVER overwritten or edited.

--preflight  Check files and DB structure without reading TEST or scoring URLs.
--prepare    Create new private addendum queue and blank reviews exactly once.
--audit      Audit original + addendum reviews, aggregated only.
--export     Export manually documented data iff the unchanged V18 gates pass.

No network, no automatic labels, no model fit, no API or original TEST access.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import sqlite3
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import prepare_v18_verified_training as v18

ML = Path(__file__).resolve().parents[1]
LOCAL = ML / "data" / "candidate_sources"
V10 = LOCAL / "v10" / "v10c_commoncrawl_range.sqlite"
V10_MANIFEST = ML / "reports" / "large_scale_v10_manifest.json"
NEW_QUEUE = v18.V18 / "review_queue_v18_1.csv"
NEW_REVIEWS = v18.V18 / "reviews_v18_1.csv"
NEW_MANIFEST = v18.V18 / "queue_manifest_v18_1.json"
NEW_EXPORT = v18.V18 / "human_reviewed_training_v18_1.csv.gz"
SOURCE_REFERENCE = "https://commoncrawl.org/url-index"
SOURCE_ID = "cc_2026_47"
TARGET_NEW = 200
MAX_DB_ROWS = 150_000
EXPORT_FIELDS = (
    "url", "label", "group_key", "label_status", "source_id",
    "source_reference", "source_license", "reviewer", "review_date",
    "evidence_kind", "evidence_reference", "evidence_note",
)
REQUIRED_DB_COLUMNS = {
    "url_hash", "url", "group_key", "first_source_id", "claimed_label",
    "label_status", "has_path", "has_query", "observed_at", "license",
}


def load_json(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing regular metadata file: {path.name}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("Invalid JSON manifest")
    return value


def read_base() -> tuple[list[dict], list[dict], dict]:
    manifest = load_json(v18.MANIFEST)
    if (manifest.get("kind") != "v18_human_review_queue_not_verified_truth"
            or manifest.get("schema_version") != 1):
        raise ValueError("Unexpected V18 manifest version")
    queue = v18.load_exact_csv(v18.QUEUE, v18.QUEUE_FIELDS)
    reviews = v18.load_exact_csv(v18.REVIEWS, v18.REVIEW_FIELDS)
    if not queue or v18.queue_fingerprint(queue) != manifest.get("queue_fingerprint"):
        raise ValueError("Original V18 queue does not match immutable fingerprint")
    v18.join_reviews(queue, reviews, manifest["queue_fingerprint"])
    return queue, reviews, manifest


def connect_readonly(path: Path):
    if path.is_symlink() or not path.is_file() or path.suffix != ".sqlite":
        raise FileNotFoundError(f"Missing V10 local SQLite staging database: {path}")
    # URI-quote the local Windows/POSIX path for sqlite URI mode.
    uri = path.resolve().as_uri() + "?mode=ro"
    db = sqlite3.connect(uri, uri=True)
    db.execute("PRAGMA query_only=ON")
    columns = {r[1] for r in db.execute("PRAGMA table_info(candidates)")}
    if not REQUIRED_DB_COLUMNS.issubset(columns):
        db.close()
        raise ValueError("V10 SQLite candidates table missing expected columns")
    return db


def read_v10_rows(db_path: Path, manifest_path: Path) -> list[dict]:
    manifest = load_json(manifest_path)
    if (manifest.get("kind") != "phishguard_large_scale_v10a_candidate_staging"
            or manifest.get("status") != "unverified_candidate_staging_only"):
        raise ValueError("V10 manifest is not an unverified-candidate staging run")
    db = connect_readonly(db_path)
    try:
        count = db.execute("SELECT COUNT(*) FROM candidates").fetchone()[0]
        if count < 1 or count > MAX_DB_ROWS:
            raise ValueError("V10 SQLite candidate count outside review limits")
        # Protect against accidentally using other unknown staged inputs.
        identities = db.execute("SELECT DISTINCT first_source_id FROM candidates").fetchall()
        if identities != [(SOURCE_ID,)]:
            raise ValueError("Unexpected V10 staged source IDs: only frozen CC 2026-47 accepted")
        cur = db.execute("""SELECT url, group_key, first_source_id, claimed_label,
                                    label_status, has_path, license FROM candidates
                             ORDER BY url_hash""")
        return [dict(url=u, group_key=g, source_id=sid, claimed_label=claim,
                     label_status=status, has_path=has_path, license=lic)
                for u, g, sid, claim, status, has_path, lic in cur]
    finally:
        db.close()


def select_addendum(rows: list[dict], protected: set[str], old: list[dict],
                    normalizer, grouper, *, max_new: int = TARGET_NEW) -> tuple[list[dict], dict]:
    """One *unlabeled* URL per new domain, deterministic regardless of DB row order."""
    if not protected or not old or max_new < 1 or len(old) + max_new > v18.MAX_TOTAL:
        raise ValueError("Invalid exclusion inventory or review capacity")
    old_groups = {row["group_key"] for row in old}
    old_urls = {row["url"] for row in old}
    old_ids = {row["candidate_id"] for row in old}
    if len(old_urls) != len(old) or len(old_ids) != len(old):
        raise ValueError("Duplicate original review candidates")
    from experiment_v13_external_enrichment import RESERVED_GROUPS
    disallowed = protected | old_groups | set(RESERVED_GROUPS)
    selected_groups: dict[str, dict] = {}
    counts = Counter()
    for row in rows:
        counts["input_rows"] += 1
        if (row.get("source_id") != SOURCE_ID or row.get("label_status") != "unverified"
                or row.get("claimed_label") is not None):
            raise ValueError("V10 candidates must be unlabeled Common Crawl observations")
        if not (isinstance(row.get("license"), str) and row["license"].strip()):
            raise ValueError("V10 candidate missing source usage-rights metadata")
        checked = normalizer(row.get("url"))
        if not checked or not checked[1] or not row.get("has_path"):
            counts["invalid_or_pathless"] += 1
            continue
        url = checked[0]
        if url != row["url"]:
            counts["noncanonical"] += 1
            continue
        try:
            group = grouper(url)
        except (ValueError, TypeError, UnicodeError):
            group = ""
        if not group or group != row.get("group_key"):
            counts["invalid_group"] += 1
            continue
        if group in disallowed or url in old_urls:
            counts["protected_or_existing_group"] += 1
            continue
        candidate = {
            "candidate_id": v18.digest(url), "url": url, "group_key": group,
            "candidate_source": SOURCE_ID, "source_reference": SOURCE_REFERENCE,
            "source_license": row["license"].strip(), "source_claim": "",
            "source_label_status": "unverified",
        }
        old_candidate = selected_groups.get(group)
        # Deterministic best URL within each domain, irrespective of SQLite order.
        if old_candidate is None or v18.digest("v18.1:" + url) < v18.digest("v18.1:" + old_candidate["url"]):
            selected_groups[group] = candidate
    candidates = sorted(selected_groups.values(), key=lambda c: v18.digest("v18.1:group:" + c["group_key"]))
    selected = candidates[:max_new]
    if len({r["candidate_id"] for r in selected}) != len(selected):
        raise ValueError("Hash collision in selected candidate IDs")
    counts["new_eligible_groups"] = len(selected_groups)
    counts["new_selected"] = len(selected)
    counts["new_selected_groups"] = len({r["group_key"] for r in selected})
    return selected, dict(counts)


def write_addendum(queue: list[dict], manifest: dict, base: list[dict], base_manifest: dict,
                   *, target_queue: Path | None = None, target_reviews: Path | None = None,
                   target_manifest: Path | None = None) -> None:
    """Write new files only; original V18 files are not changed."""
    target_queue = target_queue if target_queue is not None else NEW_QUEUE
    target_reviews = target_reviews if target_reviews is not None else NEW_REVIEWS
    target_manifest = target_manifest if target_manifest is not None else NEW_MANIFEST
    if not queue or len(queue) + len(base) > v18.MAX_TOTAL:
        raise ValueError("Invalid new queue length")
    if ({r["candidate_id"] for r in queue} & {r["candidate_id"] for r in base} or
            {r["group_key"] for r in queue} & {r["group_key"] for r in base}):
        raise ValueError("New queue must have completely fresh groups and candidate IDs")
    if manifest.get("base_queue_fingerprint") != base_manifest.get("queue_fingerprint"):
        raise ValueError("New manifest refers to wrong original queue")
    if manifest.get("queue_fingerprint") != v18.queue_fingerprint(queue):
        raise ValueError("New manifest has wrong addendum fingerprint")
    blank = [{"candidate_id": r["candidate_id"],
              **{name: "" for name in v18.REVIEW_FIELDS if name != "candidate_id"}}
             for r in queue]
    outputs = [target_queue, target_reviews, target_manifest]
    partials = [Path(str(p) + ".partial") for p in outputs]
    if any(p.exists() or part.exists() for p, part in zip(outputs, partials)):
        raise FileExistsError("V18.1 addendum already exists; preserve human reviews")
    try:
        for path, data, fields in ((partials[0], queue, v18.QUEUE_FIELDS),
                                   (partials[1], blank, v18.REVIEW_FIELDS)):
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
                writer.writeheader(); writer.writerows(data)
        partials[2].write_text(json.dumps(manifest, indent=2, ensure_ascii=False,
                                          allow_nan=False), encoding="utf-8")
        completed=[]
        try:
            for source, target in zip(partials, outputs):
                source.replace(target)
                completed.append(target)
        except Exception:
            for p in completed:
                p.unlink(missing_ok=True)
            raise
    finally:
        for p in partials:
            p.unlink(missing_ok=True)


def load_combined() -> tuple[list[dict], list[dict], dict]:
    old, old_reviews, base_manifest = read_base()
    meta = load_json(NEW_MANIFEST)
    if (meta.get("kind") != "phishguard_v18_1_unlabeled_commoncrawl_addendum"
            or meta.get("schema_version") != 1
            or meta.get("base_queue_fingerprint") != base_manifest["queue_fingerprint"]):
        raise ValueError("Invalid V18.1 addendum provenance")
    new = v18.load_exact_csv(NEW_QUEUE, v18.QUEUE_FIELDS)
    reviews = v18.load_exact_csv(NEW_REVIEWS, v18.REVIEW_FIELDS)
    if not new or v18.queue_fingerprint(new) != meta.get("queue_fingerprint"):
        raise ValueError("V18.1 addendum queue was modified")
    if {r["candidate_id"] for r in old} & {r["candidate_id"] for r in new}:
        raise ValueError("Duplicate candidate IDs across review batches")
    if {r["group_key"] for r in old} & {r["group_key"] for r in new}:
        raise ValueError("Overlapping domain groups across review batches")
    if len(old) + len(new) > v18.MAX_TOTAL:
        raise ValueError("Exceeded total V18 capacity")
    return old + new, old_reviews + reviews, {"base_count": len(old), "new_count": len(new),
                                               "base_groups": len({r['group_key'] for r in old}),
                                               "new_groups": len({r['group_key'] for r in new})}


def run_preflight() -> None:
    base, _, _ = read_base()
    meta = load_json(V10_MANIFEST)
    if meta.get("status") != "unverified_candidate_staging_only":
        raise ValueError("V10 staging status mismatch")
    db = connect_readonly(V10)
    try:
        count = db.execute("SELECT COUNT(*) FROM candidates").fetchone()[0]
        groups = db.execute("SELECT COUNT(DISTINCT group_key) FROM candidates WHERE has_path=1").fetchone()[0]
    finally:
        db.close()
    if count < 1 or count > MAX_DB_ROWS:
        raise ValueError("V10 candidate count is outside allowed bounds")
    if not v18.INVENTORY.is_file() or not v18.V13_DATA.is_file() or not v18.V17_MAPPING.is_file():
        raise FileNotFoundError("Original/V13/V17 protected-group inputs missing")
    print("V18.1 PREFLIGHT OK", flush=True)
    print(f"Existing V18 queue={len(base)}; V10 staged={count}, groups_with_paths={groups}", flush=True)
    print("No original V18 files modified; no TEST read, no model training, no labels inferred.", flush=True)


def run_prepare() -> None:
    from stage_large_scale_corpus_v10 import normalize_url, default_grouper, load_group_inventory
    if any(p.exists() for p in (NEW_QUEUE, NEW_REVIEWS, NEW_MANIFEST)):
        raise FileExistsError("V18.1 addendum already created; never overwrite existing reviews")
    run_preflight()
    original, _, manifest = read_base()
    excluded = load_group_inventory(v18.INVENTORY)
    excluded.update(v18.read_group_column(v18.V13_DATA))
    excluded.update(v18.read_v17_groups(v18.V17_MAPPING, normalize_url, default_grouper))
    rows = read_v10_rows(V10, V10_MANIFEST)
    limit = min(TARGET_NEW, v18.MAX_TOTAL - len(original))
    additions, stats = select_addendum(rows, excluded, original, normalize_url, default_grouper,
                                       max_new=limit)
    if not additions:
        raise ValueError("No eligible new V10 groups after leakage protection")
    new_meta = {
        "kind": "phishguard_v18_1_unlabeled_commoncrawl_addendum", "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "base_queue_fingerprint": manifest["queue_fingerprint"],
        "queue_fingerprint": v18.queue_fingerprint(additions),
        "v10_database_sha256": v18.hash_file(V10),
        "v10_manifest_sha256": v18.hash_file(V10_MANIFEST),
        "original_inventory_sha256": v18.hash_file(v18.INVENTORY),
        "v13_candidate_sha256": v18.hash_file(v18.V13_DATA),
        "v17_mapping_sha256": v18.hash_file(v18.V17_MAPPING),
        "source_id": SOURCE_ID, "source_reference": SOURCE_REFERENCE,
        "provenance": "V10 staged Common Crawl URLs (UNVERIFIED; not legitimate truth)",
        "base_rows_untouched": len(original), "new_rows": len(additions),
        "new_groups": len({r['group_key'] for r in additions}),
        "counts": stats, "model_trained": False, "test_opened": False,
        "network_used": False, "labels_assigned": False,
        "warning": "All additional URLs are UNLABELED and need human evidence review.",
    }
    write_addendum(additions, new_meta, original, manifest)
    print("V18.1 ADDENDUM CREATED; V18 ORIGINAL FILES UNCHANGED", flush=True)
    print(f"Existing={len(original)} + New={len(additions)} = Total={len(original)+len(additions)}", flush=True)
    print(f"Additional distinct groups={new_meta['new_groups']}", flush=True)
    print("New review queue:", NEW_QUEUE, flush=True)
    print("New blank review decisions:", NEW_REVIEWS, flush=True)
    print("No labels assigned, no model changed, no TEST opened.", flush=True)


def run_review(*, export: bool):
    queue, reviews, context = load_combined()
    approved, summary = v18.join_reviews(queue, reviews, v18.queue_fingerprint(queue))
    summary.update({"existing_v18_rows": context["base_count"],
                    "new_v18_1_rows": context["new_count"],
                    "new_v18_1_groups": context["new_groups"]})
    print(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False), flush=True)
    if not export:
        return
    if not summary["export_ready"]:
        raise ValueError("Not enough manually documented, diverse labels to export")
    if NEW_EXPORT.exists():
        raise FileExistsError("Combined human-reviewed export already exists; do not overwrite")
    partial = Path(str(NEW_EXPORT) + ".partial")
    if partial.exists():
        raise FileExistsError("Partial export exists")
    try:
        with gzip.open(partial, "wt", encoding="utf-8", newline="") as output:
            writer=csv.DictWriter(output, fieldnames=EXPORT_FIELDS, extrasaction="raise")
            writer.writeheader(); writer.writerows(approved)
        partial.replace(NEW_EXPORT)
    finally:
        partial.unlink(missing_ok=True)
    print("Local manually documented CANDIDATE dataset:", NEW_EXPORT, flush=True)
    print("Manual evidence assertions are NOT independently verified truth.", flush=True)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    actions=parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--preflight", action="store_true")
    actions.add_argument("--prepare", action="store_true")
    actions.add_argument("--audit", action="store_true")
    actions.add_argument("--export", action="store_true")
    args=parser.parse_args(argv)
    if args.preflight:
        run_preflight()
    elif args.prepare:
        run_prepare()
    else:
        run_review(export=args.export)


if __name__ == "__main__":
    main()
