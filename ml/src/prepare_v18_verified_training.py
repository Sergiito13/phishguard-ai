"""PhishGuard V18: reproducible review queue for *documented* training labels.

This stage DOES NOT train/score models, infer benign/phishing labels, open TEST,
visit URLs, or change FastAPI. It creates private, gitignored files only.

Prepare from previous V11B unlabeled first-party paths + optional extra local
sources (CSV/CSV.GZ) with provenance. Exclude groups from the complete original
inventory, V13 external training candidates, and ALL V17 CompPhish URLs.
The V17 external benchmark must NEVER be repurposed as train data.

--prepare: generate deterministic queue and blank reviews; fails if already exists
--audit: audit human reviews, no training or exported labels
--export: require an explicit balanced and diverse manual-evidence threshold

Review decisions are *documented human assertions*, not independent verification
of the underlying claims. High-stakes promotion needs separate fresh evaluation.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

ML = Path(__file__).resolve().parents[1]
LOCAL = ML / "data" / "candidate_sources"
FIRSTPARTY = LOCAL / "v11b"
V18 = LOCAL / "v18"
INBOX = V18 / "inbox"
QUEUE = V18 / "review_queue.csv"
REVIEWS = V18 / "reviews.csv"
MANIFEST = V18 / "queue_manifest.json"
EXPORT = V18 / "human_reviewed_training.csv.gz"
AUDIT = V18 / "review_progress.json"
INVENTORY = ML / "data" / "processed" / "domain_groups.csv"
V13_DATA = LOCAL / "v13" / "ealvaradob_labeled_claims.csv.gz"
V17_MAPPING = LOCAL / "v17" / "Mapping_File.xlsx"

FIRSTPARTY_FILES = {
    "angular_paths_unlabeled.csv.gz": "angular",
    "astro_pages_paths_unlabeled.csv.gz": "astro",
    "conda_paths_unlabeled.csv.gz": "conda",
    "fastapi_paths_unlabeled.csv.gz": "fastapi",
    "pydantic_paths_unlabeled.csv.gz": "pydantic",
    "pydantic_docs_paths_unlabeled.csv.gz": "pydantic",
    "pydantic_models_paths_unlabeled.csv.gz": "pydantic",
    "vite_paths_unlabeled.csv.gz": "vite",
}
QUEUE_FIELDS = (
    "candidate_id", "url", "group_key", "candidate_source", "source_reference",
    "source_license", "source_claim", "source_label_status",
)
REVIEW_FIELDS = (
    "candidate_id", "decision", "reviewer", "review_date", "evidence_kind",
    "evidence_reference", "evidence_note",
)
APPROVALS = {"benign": "0", "phishing": "1"}
EVIDENCE_KINDS = {"first_party_content", "corroborated_abuse_report", "manual_documented"}
MAX_PER_GROUP = 20
MAX_TOTAL = 500
MIN_APPROVED = 100
MIN_EACH_CLASS = 40
MIN_GROUPS_EACH = 5
MIN_TOTAL_GROUPS = 15
MAX_INPUT_ROWS = 150_000


def digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def csv_reader(path: Path):
    if path.is_symlink() or not path.is_file() or path.suffix not in {".gz", ".csv"}:
        raise ValueError(f"Not a regular CSV/CSV.GZ file: {path.name}")
    if path.stat().st_size > 48_000_000:
        raise ValueError("Input CSV larger than permitted cap")
    if path.suffix == ".gz" and not path.name.endswith(".csv.gz"):
        raise ValueError("Input gzip must be CSV.GZ")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)):
            raise ValueError(f"Invalid CSV headings: {path.name}")
        if "url" not in reader.fieldnames:
            raise ValueError("Candidate CSV requires url column")
        for row in reader:
            if None in row:
                raise ValueError("Malformed candidate CSV row")
            yield row


def read_group_column(path: Path) -> set[str]:
    result = set()
    for row in csv_reader(path):
        key = (row.get("group_key") or "").strip()
        if key:
            result.add(key)
    if not result:
        raise ValueError(f"No protected groups found in {path.name}")
    return result


def read_v17_groups(path: Path, normalize, grouper) -> set[str]:
    if not path.is_file():
        raise FileNotFoundError(f"V17 Mapping_File.xlsx needed to keep benchmark groups reserved: {path}")
    from benchmark_v17_compphish import read_mapping
    groups = set()
    for row in read_mapping(path):
        normalized = normalize(row.get("url", ""))
        if normalized:
            try:
                key = grouper(normalized[0])
            except (ValueError, TypeError, UnicodeError):
                key = ""
            if key:
                groups.add(key)
    if len(groups) < 100:
        raise ValueError("V17 reserve inventory unexpectedly small")
    return groups


def provenance(row: dict, fallback: str) -> dict:
    """Retain source claims only. Never auto-assert a verified label."""
    return {
        "candidate_source": (row.get("source_id") or fallback).strip(),
        "source_reference": (row.get("source_reference") or "").strip(),
        "source_license": (row.get("license") or "").strip(),
        "source_claim": (row.get("label") or "").strip(),
        "source_label_status": (row.get("label_status") or "unverified").strip(),
    }


def select_queue(inputs: list[tuple[str, list[dict]]], excluded: set[str], normalize, grouper,
                 max_per_group: int = MAX_PER_GROUP, max_total: int = MAX_TOTAL):
    """Deterministic group-balanced queue; protected groups always excluded."""
    if not excluded or max_per_group < 1 or max_total < 1:
        raise ValueError("Must supply protected groups and positive limits")
    collected: dict[str, dict] = {}
    counts = Counter()
    for source_name, rows in inputs:
        for row in rows:
            counts["input_rows"] += 1
            if counts["input_rows"] > MAX_INPUT_ROWS:
                raise ValueError("Too many input rows")
            claim = provenance(row, source_name)
            if claim["source_claim"] not in {"", "0", "1"} or claim["source_label_status"] not in {
                    "unverified", "source_provided_unverified"}:
                raise ValueError("Invalid/incorrectly trusted source label or status")
            normalized = normalize(row.get("url", ""))
            if not normalized or not normalized[1]:
                counts["invalid_or_pathless"] += 1
                continue
            url = normalized[0]
            try:
                key = grouper(url)
            except (ValueError, TypeError, UnicodeError):
                key = ""
            if not key:
                counts["unresolved"] += 1
                continue
            if key in excluded:
                counts["protected_group"] += 1
                continue
            if url in collected:
                old = collected[url]
                if (old["source_claim"] and claim["source_claim"]
                        and old["source_claim"] != claim["source_claim"]):
                    raise ValueError("Conflicting source label claims on same URL")
                counts["duplicate"] += 1
                continue
            collected[url] = {
                "candidate_id": digest(url), "url": url, "group_key": key, **claim,
            }
    grouped = defaultdict(list)
    for row in collected.values():
        grouped[row["group_key"]].append(row)
    for key in grouped:
        grouped[key].sort(key=lambda row: digest("v18-review-v1:" + row["url"]))
        grouped[key] = grouped[key][:max_per_group]
    # Round-robin across registrable groups to prevent the six V11B domains
    # from filling the whole queue before newer groups can contribute.
    groups = sorted(grouped)
    result = []
    for index in range(max_per_group):
        for group in groups:
            if index < len(grouped[group]):
                result.append(grouped[group][index])
                if len(result) >= max_total:
                    break
        if len(result) >= max_total:
            break
    counts["eligible_groups"] = len(groups)
    counts["selected"] = len(result)
    counts["selected_groups"] = len({row["group_key"] for row in result})
    return result, dict(counts)


def queue_fingerprint(rows: list[dict]) -> str:
    h = hashlib.sha256()
    for row in sorted(rows, key=lambda x: x["candidate_id"]):
        h.update(json.dumps({k: row[k] for k in QUEUE_FIELDS}, sort_keys=True,
                            ensure_ascii=False).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def validate_review(record: dict):
    decision = record["decision"].strip().lower()
    meta = [record[k].strip() for k in REVIEW_FIELDS if k not in {"candidate_id", "decision"}]
    if decision == "":
        if any(meta):
            raise ValueError("Unreviewed row unexpectedly contains evidence")
        return "unreviewed"
    if decision == "reject":
        if not record["reviewer"].strip():
            raise ValueError("Rejected row must identify a reviewer")
        return "reject"
    if decision not in APPROVALS:
        raise ValueError(f"Unknown review decision: {decision}")
    reviewer = record["reviewer"].strip()
    note = record["evidence_note"].strip()
    kind = record["evidence_kind"].strip()
    ref = record["evidence_reference"].strip()
    if not 2 <= len(reviewer) <= 120 or len(note) < 25 or len(note) > 2500:
        raise ValueError("Approval needs reviewer and an evidence note of >=25 chars")
    if kind not in EVIDENCE_KINDS:
        raise ValueError("Unknown evidence kind")
    if ((decision == "benign" and kind == "corroborated_abuse_report") or
            (decision == "phishing" and kind == "first_party_content")):
        raise ValueError("Evidence kind inconsistent with claimed decision")
    try:
        d = date.fromisoformat(record["review_date"].strip())
    except (ValueError, TypeError) as err:
        raise ValueError("Review date must be YYYY-MM-DD") from err
    if d > date.today():
        raise ValueError("Review date cannot be in the future")
    parsed = urlsplit(ref)
    if (parsed.scheme not in {"https", "http"} or not parsed.hostname
            or parsed.username or parsed.password or any(ord(c) < 33 for c in ref)):
        raise ValueError("Evidence reference must be an HTTP(S) URL to a documented source")
    return decision


def join_reviews(queue: list[dict], decisions: list[dict], fingerprint: str):
    if queue_fingerprint(queue) != fingerprint:
        raise ValueError("Immutable queue has been modified")
    by_id = {}
    ids = {x["candidate_id"] for x in queue}
    if len(ids) != len(queue):
        raise ValueError("Duplicate candidate ID")
    for row in decisions:
        if set(row) != set(REVIEW_FIELDS):
            raise ValueError("Changed review schema")
        cid = row["candidate_id"]
        if cid not in ids or cid in by_id:
            raise ValueError("Unknown or duplicate candidate ID")
        by_id[cid] = row
    if set(by_id) != ids:
        raise ValueError("Review queue does not match decisions file")
    counters = Counter()
    accepted = []
    groups_by_label = defaultdict(set)
    for candidate in queue:
        response = by_id[candidate["candidate_id"]]
        decision = validate_review(response)
        counters[decision] += 1
        if decision in APPROVALS:
            if not candidate["source_license"]:
                raise ValueError("Cannot accept a record without source usage-rights metadata")
            label = APPROVALS[decision]
            group = candidate["group_key"]
            groups_by_label[group].add(label)
            accepted.append({
                "url": candidate["url"], "label": label, "group_key": group,
                "label_status": "documented_manual_review_not_independently_verified",
                "source_id": candidate["candidate_source"],
                "source_reference": candidate["source_reference"],
                "source_license": candidate["source_license"],
                "reviewer": response["reviewer"].strip(),
                "review_date": response["review_date"].strip(),
                "evidence_kind": response["evidence_kind"].strip(),
                "evidence_reference": response["evidence_reference"].strip(),
                "evidence_note": response["evidence_note"].strip(),
            })
    if any(len(labels) > 1 for labels in groups_by_label.values()):
        raise ValueError("Conflicting manually reviewed labels within a domain group")
    group_counts = {label: len({r["group_key"] for r in accepted if r["label"] == label})
                    for label in ("0", "1")}
    label_counts = {label: sum(r["label"] == label for r in accepted) for label in ("0", "1")}
    ready = bool(len(accepted) >= MIN_APPROVED and min(label_counts.values()) >= MIN_EACH_CLASS
                 and min(group_counts.values()) >= MIN_GROUPS_EACH
                 and len(groups_by_label) >= MIN_TOTAL_GROUPS)
    public = {
        "queue_size": len(queue), "reviews": dict(counters),
        "approved_total": len(accepted), "approved_by_class": label_counts,
        "groups_by_class": group_counts, "approved_distinct_groups": len(groups_by_label),
        "export_ready": ready,
        "requirements": {"min_approved": MIN_APPROVED, "min_each_class": MIN_EACH_CLASS,
                         "min_groups_each": MIN_GROUPS_EACH, "min_total_groups": MIN_TOTAL_GROUPS},
        "labels_independently_verified": False,
        "test_opened": False, "models_trained": False, "network_used": False,
    }
    return accepted, public


def load_exact_csv(path: Path, fields: tuple[str, ...]) -> list[dict]:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"Missing regular review file {path.name}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != fields:
            raise ValueError(f"Unexpected {path.name} columns")
        rows = list(reader)
    if len(rows) > MAX_TOTAL or any(None in row for row in rows):
        raise ValueError("Invalid review file rows")
    return rows


def atomic_csv(path: Path, rows: list[dict], fields: tuple[str, ...]):
    if path.exists():
        raise FileExistsError(f"Refuse to overwrite {path.name}")
    temp = path.with_suffix(path.suffix + ".partial")
    if temp.exists():
        raise FileExistsError(f"Partial output exists: {temp.name}")
    try:
        with temp.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def run_prepare():
    from stage_large_scale_corpus_v10 import normalize_url, default_grouper, load_group_inventory
    if any(path.exists() for path in (QUEUE, REVIEWS, MANIFEST)):
        raise FileExistsError("Review queue already exists: do not overwrite reviewed work")
    if not FIRSTPARTY.is_dir():
        raise FileNotFoundError("Missing earlier V11B first-party paths")
    expected = set(FIRSTPARTY_FILES)
    found = {p.name for p in FIRSTPARTY.glob("*_paths_unlabeled.csv.gz")}
    if found != expected:
        raise ValueError("V11B source inventory changed; inspect missing/extra source files")
    excluded = load_group_inventory(INVENTORY)
    excluded.update(read_group_column(V13_DATA))
    excluded.update(read_v17_groups(V17_MAPPING, normalize_url, default_grouper))
    paths = [(FIRSTPARTY / name, f"v11b_{cohort}") for name, cohort in sorted(FIRSTPARTY_FILES.items())]
    if INBOX.is_dir():
        for p in sorted(INBOX.iterdir()):
            if p.is_file() and (p.name.endswith(".csv") or p.name.endswith(".csv.gz")):
                paths.append((p, f"inbox_{p.stem}"))
    if not paths:
        raise ValueError("No candidate source files")
    input_data = []
    hashes = {}
    for path, source in paths:
        if path.is_symlink():
            raise ValueError("Symlinked candidate file refused")
        data = list(csv_reader(path))
        if path.parent == FIRSTPARTY:
            if any(row.get("label", "").strip() or row.get("label_status") != "unverified" for row in data):
                raise ValueError("V11B first-party source must remain unlabeled")
        else:
            required = {"url", "source_id", "source_reference", "license", "collected_at", "label", "label_status"}
            if not data or not required.issubset(data[0]):
                raise ValueError("New sources must use V11A provenance schema")
            if any(not x["source_id"].strip() or not x["source_reference"].strip()
                   or not x["license"].strip() or not x["collected_at"].strip() for x in data):
                raise ValueError("New sources lack required provenance")
        input_data.append((source, data))
        hashes[str(path.relative_to(LOCAL))] = hash_file(path)
    queue, counts = select_queue(input_data, excluded, normalize_url, default_grouper)
    if not queue:
        raise ValueError("No new path URLs after protected-group exclusion")
    V18.mkdir(parents=True, exist_ok=True)
    blank_reviews = [{"candidate_id": r["candidate_id"],
                      **{k: "" for k in REVIEW_FIELDS if k != "candidate_id"}} for r in queue]
    manifest = {
        "kind": "v18_human_review_queue_not_verified_truth", "schema_version": 1,
        "queue_fingerprint": queue_fingerprint(queue), "source_sha256": hashes,
        "v13_candidates_sha256": hash_file(V13_DATA),
        "v17_mapping_sha256": hash_file(V17_MAPPING),
        "inventory_sha256": hash_file(INVENTORY),
        "selection": {"max_per_group": MAX_PER_GROUP, "max_total": MAX_TOTAL,
                      "algorithm": "sha256_order_and_group_round_robin"},
        "counts": counts, "models_trained": False, "test_opened": False,
        "labels_assigned": False, "network_used": False,
        "warning": "All queue entries are UNVERIFIED. Human review fields are deliberately blank. V17 benchmark groups excluded.",
    }
    # Stage all outputs before publishing any one of them. Never overwrite
    # an existing review queue or human annotations, even after a crash.
    outputs = [QUEUE, REVIEWS, MANIFEST]
    partials = [Path(str(p) + ".partial") for p in outputs]
    if any(p.exists() or part.exists() for p, part in zip(outputs, partials)):
        raise FileExistsError("Review queue or partial output already exists; refusing overwrite")
    completed = []
    try:
        for path, rows, fields in ((partials[0], queue, QUEUE_FIELDS),
                                   (partials[1], blank_reviews, REVIEW_FIELDS)):
            with path.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="raise")
                writer.writeheader()
                writer.writerows(rows)
        partials[2].write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        for part, path in zip(partials, outputs):
            part.replace(path)
            completed.append(path)
    except Exception:
        for path in completed:
            path.unlink(missing_ok=True)
        raise
    finally:
        for part in partials:
            part.unlink(missing_ok=True)
    print("V18 REVIEW QUEUE PREPARED; NO LABELS ASSIGNED", flush=True)
    print(f"Candidates={len(queue)} groups={counts['selected_groups']} (limited to {MAX_PER_GROUP}/group)", flush=True)
    print(f"Local queue: {QUEUE}\nLocal review decisions: {REVIEWS}", flush=True)
    print("No model trained, no original TEST opened, no web requests. These files are gitignored.", flush=True)


def run_review(*, export: bool):
    if not MANIFEST.is_file():
        raise FileNotFoundError("First run --prepare")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("kind") != "v18_human_review_queue_not_verified_truth" or manifest.get("schema_version") != 1:
        raise ValueError("Invalid queue manifest")
    queue = load_exact_csv(QUEUE, QUEUE_FIELDS)
    reviews = load_exact_csv(REVIEWS, REVIEW_FIELDS)
    accepted, stats = join_reviews(queue, reviews, manifest["queue_fingerprint"])
    print(json.dumps(stats, indent=2, ensure_ascii=False), flush=True)
    if not export:
        return
    if not stats["export_ready"]:
        raise ValueError("Insufficient documented evidence, class coverage or domain diversity for training export")
    if EXPORT.exists():
        raise FileExistsError("Reviewed training export already exists; no overwrite")
    fields = ("url", "label", "group_key", "label_status", "source_id", "source_reference",
              "source_license", "reviewer", "review_date", "evidence_kind", "evidence_reference", "evidence_note")
    partial = Path(str(EXPORT) + ".partial")
    if partial.exists():
        raise FileExistsError("Previous partial training export exists")
    try:
        with gzip.open(partial, "wt", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=fields, extrasaction="raise")
            writer.writeheader()
            writer.writerows(accepted)
        partial.replace(EXPORT)
    finally:
        partial.unlink(missing_ok=True)
    print("LOCAL human-reviewed *candidate* training export:", EXPORT, flush=True)
    print("Manual evidence recorded is not independent truth verification or production approval.", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--prepare", action="store_true", help="Create a private deterministic review queue")
    actions.add_argument("--audit", action="store_true", help="Check current manual review progress")
    actions.add_argument("--export", action="store_true", help="Export documented data only if strict gates are met")
    args = parser.parse_args(argv)
    if args.prepare:
        run_prepare()
    else:
        run_review(export=args.export)


if __name__ == "__main__":
    main()
