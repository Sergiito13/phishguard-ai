"""Offline audit of a *separate* Jarvis URL proposal file (not the 293-review queue).

Reads only URL/provenance metadata plus protected domain-group inventories.
Does NOT modify reviews, infer truth, train, score or visit URLs.

Usage: python -u ml/src/audit_v18_3_extra_proposals.py --input ml/data/candidate_sources/v18/ai_review_extra_168.csv
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import prepare_v18_verified_training as v18
import expand_v18_review_queue as v181
from review_ui_v18_3 import AI_FIELDS


def audit(rows: list[dict], existing: list[dict], protected: set[str], normalize, grouper) -> dict:
    seen = set()
    existing_ids = {row["candidate_id"] for row in existing}
    existing_groups = {row["group_key"] for row in existing}
    counts = Counter()
    groups = set()
    by_label_groups = {"0": set(), "1": set()}
    for row in rows:
        counts["input_rows"] += 1
        if set(row) != set(AI_FIELDS):
            raise ValueError("Extra CSV schema mismatch")
        url = row["url"]
        cid = row["candidate_id"]
        if not cid or len(cid) != 64 or cid in seen or cid != hashlib.sha256(url.encode()).hexdigest():
            raise ValueError("Invalid, duplicate or inconsistent candidate ID")
        seen.add(cid)
        checked = normalize(url)
        if not checked or not checked[1] or checked[0] != url:
            counts["invalid_or_pathless_urls"] += 1
            continue
        actual = grouper(url)
        if not actual or actual != row["group_key"]:
            counts["bad_group_key"] += 1
            continue
        groups.add(actual)
        if cid in existing_ids:
            counts["overlap_existing_review_urls"] += 1
        if actual in existing_groups:
            counts["overlap_existing_review_groups"] += 1
        if actual in protected:
            counts["overlap_reserved_groups"] += 1
        if "not assessed" in row["source_license"].lower() or not row["source_license"].strip():
            counts["rights_unresolved"] += 1
        if row["label"] not in {"0", "1", ""}:
            raise ValueError("Unexpected label")
        if row["label"]:
            if row["label_status"] != "ai_proposed_unverified" or row["confidence"] not in {"high", "medium", "low"}:
                raise ValueError("AI labels must remain proposed and unverified")
            if not row["evidence_reference"] or len(row["evidence_note"]) < 25:
                counts["labeled_with_incomplete_evidence"] += 1
            by_label_groups[row["label"]].add(actual)
        else:
            if row["label_status"] != "unverified":
                raise ValueError("Unclassified rows must remain unverified")
        counts["proposed_benign" if row["label"] == "0" else "proposed_phishing" if row["label"] == "1" else "unclassified"] += 1
    return {
        "kind": "v18_3_additional_ai_candidate_audit_not_training_approval",
        "rows": counts["input_rows"],
        "distinct_groups": len(groups),
        "proposed_benign": counts["proposed_benign"],
        "proposed_phishing": counts["proposed_phishing"],
        "unclassified": counts["unclassified"],
        "benign_groups": len(by_label_groups["0"]),
        "phishing_groups": len(by_label_groups["1"]),
        "overlap_existing_review_urls": counts["overlap_existing_review_urls"],
        "overlap_existing_review_groups": counts["overlap_existing_review_groups"],
        "overlap_reserved_groups": counts["overlap_reserved_groups"],
        "rights_unresolved": counts["rights_unresolved"],
        "invalid_or_pathless_urls": counts["invalid_or_pathless_urls"],
        "bad_group_key": counts["bad_group_key"],
        "labeled_with_incomplete_evidence": counts["labeled_with_incomplete_evidence"],
        "all_labels_unverified": True,
        "training_approval": False,
        "test_opened": False,
        "model_trained": False,
        "network_used": False,
    }


def run(input_path: Path):
    from stage_large_scale_corpus_v10 import normalize_url, default_grouper, load_group_inventory
    if (not input_path.is_file() or input_path.is_symlink() or input_path.stat().st_size > 3_000_000
            or input_path.resolve().parent != v18.V18.resolve()):
        raise ValueError("Extra candidate file must be a regular CSV in ignored local V18 data folder")
    with input_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != AI_FIELDS:
            raise ValueError("Extra candidate CSV has unexpected columns")
        rows = list(reader)
    if not rows or len(rows) > 500 or any(None in row for row in rows):
        raise ValueError("Extra candidate CSV empty, malformed or oversized")
    existing, _, _ = v181.load_combined()
    protected = load_group_inventory(v18.INVENTORY)
    protected.update(v18.read_group_column(v18.V13_DATA))
    protected.update(v18.read_v17_groups(v18.V17_MAPPING, normalize_url, default_grouper))
    summary = audit(rows, existing, protected, normalize_url, default_grouper)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print("Additional candidates remain separate; no changes or label approvals made.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    args = parser.parse_args(argv)
    run(args.input)


if __name__ == "__main__":
    main()
