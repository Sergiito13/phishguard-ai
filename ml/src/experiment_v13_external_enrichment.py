"""PhishGuard V13: controlled TRAIN-only enrichment with *source-claimed* URL labels.

Input: an externally downloaded, hash-pinned Hugging Face urls.json file.
Never visits URLs, accesses official VALIDATION/TEST rows, modifies production,
or exports raw URL-level data to public reports. Incoming labels are NOT verified.

Usage:
  python ml/src/experiment_v13_external_enrichment.py --prepare
  python ml/src/experiment_v13_external_enrichment.py --experiment
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ML = Path(__file__).resolve().parents[1]
LOCAL = ML / "data" / "candidate_sources" / "v13"
RAW = LOCAL / "urls.json"
PREPARED = LOCAL / "ealvaradob_labeled_claims.csv.gz"
AUDIT = LOCAL / "ealvaradob_local_audit.json"
REPORTS = ML / "reports"
ORIGINAL_INVENTORY = ML / "data" / "processed" / "domain_groups.csv"
SOURCE_REFERENCE = "https://huggingface.co/datasets/ealvaradob/phishing-dataset"
SOURCE_FILE_REFERENCE = SOURCE_REFERENCE + "/resolve/main/urls.json"
# SHA-256 displayed by the publisher for urls.json at the time the V13 intervention was frozen.
PINNED_SHA256 = "32cfba42892c915b041a3f0ca6ffd0f484b2590c4c2ca91b13d3ea1330b2c9bd"
SOURCE_ID = "ealvaradob_urls_2024"
LABEL_STATUS = "source_provided_unverified"
MAX_RAW_BYTES = 110 * 1024 * 1024
MAX_INPUT_ROWS = 1_500_000
CAP_PER_GROUP = 5
MAX_BENIGN = 10_000
MAX_PHISH = 5_000
WEIGHT_SHARE = 0.01
THRESHOLD = 0.50
MIN_PATH_SUPPORT = 100
MIN_CANDIDATES = 100
MIN_GROUPS_PER_CLASS = 30
# V11B public source diagnostics and previous source/pilot reservations must not be used to fit.
RESERVED_GROUPS = frozenset({
    "domain:angular.dev", "domain:astro.build", "domain:conda.io",
    "domain:pydantic.dev", "domain:tiangolo.com", "domain:vite.dev",
    "domain:jupyter.org",
})
FIELDS = ("url", "label", "label_status", "group_key", "source_id")


def require_inside(path: Path, parent: Path) -> Path:
    p, base = path.resolve(), parent.resolve()
    if not p.is_relative_to(base):
        raise ValueError(f"Path must remain within ignored V13 local directory: {base}")
    return p


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def source_label(value) -> int | None:
    # Reject bools: in Python True == 1, but a JSON boolean is not a class label.
    if isinstance(value, bool):
        return None
    if value in (0, 1) and isinstance(value, int):
        return value
    if isinstance(value, str) and value in ("0", "1"):
        return int(value)
    return None


def read_raw(path: Path, expected_sha: str):
    require_inside(path, LOCAL)
    if not path.is_file() or path.is_symlink():
        raise FileNotFoundError("Expected a regular local urls.json file")
    if path.stat().st_size > MAX_RAW_BYTES or path.stat().st_size < 10:
        raise ValueError("Invalid source file size")
    actual = sha256_file(path)
    if actual.lower() != expected_sha.lower():
        raise ValueError(f"Source SHA256 mismatch: got {actual}; expected {expected_sha}")
    with path.open("r", encoding="utf-8-sig") as f:
        rows = json.load(f)
    if not isinstance(rows, list) or not 1 <= len(rows) <= MAX_INPUT_ROWS:
        raise ValueError("Expected a bounded JSON array of records")
    return rows, actual


def select_candidates(rows, inventory: set[str], normalizer, grouper):
    """Strict URL+source-label filter; deterministic group/URL hash sampling.

    Returns URL-level rows for ignored LOCAL only and a safe aggregate summary.
    Mixed-label domain groups are removed entirely, not relabeled.
    """
    if not inventory:
        raise ValueError("Protected group inventory is empty")
    counts = Counter()
    per_group: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    groups_labels: dict[str, set[int]] = defaultdict(set)
    seen: dict[str, int] = {}
    for row in rows:
        counts["input_rows"] += 1
        if not isinstance(row, dict):
            counts["invalid_record"] += 1
            continue
        label = source_label(row.get("label"))
        url_value = row.get("text")
        if label is None or not isinstance(url_value, str):
            counts["invalid_schema_or_label"] += 1
            continue
        candidate = normalizer(url_value)
        if candidate is None:
            counts["invalid_or_unschemed_url"] += 1
            continue
        url, has_path, _ = candidate
        if not has_path:
            counts["without_path"] += 1
            continue
        try:
            group = grouper(url)
        except (ValueError, TypeError, UnicodeError):
            group = ""
        if not group:
            counts["unresolved_group"] += 1
            continue
        if group in inventory or group in RESERVED_GROUPS:
            counts["protected_or_reserved_group"] += 1
            continue
        if url in seen:
            if seen[url] != label:
                counts["conflicting_url_claim"] += 1
                groups_labels[group].add(label)
                groups_labels[group].add(seen[url])
            else:
                counts["duplicate_url"] += 1
            continue
        seen[url] = label
        groups_labels[group].add(label)
        rank = hashlib.sha256(url.encode("utf-8")).hexdigest()
        selected = per_group[group]
        if len(selected) < CAP_PER_GROUP:
            selected.append((rank, label, url))
        elif rank < max(selected)[0]:
            selected.remove(max(selected))
            selected.append((rank, label, url))
        else:
            counts["group_cap"] += 1
    by_class: dict[int, list[tuple[str, str, int, str]]] = {0: [], 1: []}
    for group, selected in per_group.items():
        if len(groups_labels[group]) != 1:
            counts["mixed_label_groups_excluded"] += 1
            counts["mixed_label_rows_excluded"] += len(selected)
            continue
        label = next(iter(groups_labels[group]))
        group_rank = hashlib.sha256(group.encode("utf-8")).hexdigest()
        for rank, _, url in selected:
            by_class[label].append((group_rank, group, label, url))
    # Fairness: order groups deterministically, then limit global numbers.
    accepted = []
    for label, limit in ((0, MAX_BENIGN), (1, MAX_PHISH)):
        values = sorted(by_class[label])[:limit]
        for _, group, _, url in values:
            accepted.append({"url": url, "label": label, "label_status": LABEL_STATUS,
                             "group_key": group, "source_id": SOURCE_ID})
    groups0 = {r["group_key"] for r in accepted if r["label"] == 0}
    groups1 = {r["group_key"] for r in accepted if r["label"] == 1}
    if groups0 & groups1:
        raise ValueError("Cross-class domain-group leak")
    if len(accepted) < MIN_CANDIDATES or min(len(groups0), len(groups1)) < MIN_GROUPS_PER_CLASS:
        raise ValueError("Insufficient independent source-claimed groups; cannot train V13")
    if len({r["url"] for r in accepted}) != len(accepted):
        raise ValueError("Duplicate URLs in candidate selection")
    summary = dict(counts)
    summary.update({
        "accepted_total": len(accepted),
        "accepted_benign_with_path": sum(r["label"] == 0 for r in accepted),
        "accepted_phish_with_path": sum(r["label"] == 1 for r in accepted),
        "benign_groups": len(groups0), "phish_groups": len(groups1),
        "source_claims_not_verified": True, "training_eligible_verified": 0,
        "official_validation_test_accessed": False,
    })
    return accepted, summary


def atomic_write_csv_gz(path: Path, rows: list[dict]):
    temp = Path(str(path) + ".partial")
    try:
        with gzip.open(temp, "wt", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)


def prepare():
    from stage_large_scale_corpus_v10 import load_group_inventory, normalize_url, default_grouper
    LOCAL.mkdir(parents=True, exist_ok=True)
    if PREPARED.exists() or AUDIT.exists():
        raise FileExistsError("V13 prepared outputs exist; do not overwrite")
    raw, source_hash = read_raw(RAW, PINNED_SHA256)
    candidates, summary = select_candidates(raw, load_group_inventory(ORIGINAL_INVENTORY), normalize_url, default_grouper)
    audit = {**summary, "kind": "v13_source_claimed_urls_selection", "source": SOURCE_REFERENCE,
             "source_file_sha256": source_hash, "label_status": LABEL_STATUS,
             "source_license_claimed": "Apache-2.0 metadata; upstream rights need review",
             "source_labels_verified": False, "source_terms_review_required_before_redistribution": True,
             "max_per_group": CAP_PER_GROUP, "max_benign": MAX_BENIGN, "max_phish": MAX_PHISH,
             "reserved_groups_excluded": True, "original_inventory_groups_excluded": True,
             "created_at_utc": datetime.now(timezone.utc).isoformat()}
    atomic_write_csv_gz(PREPARED, candidates)
    audit["prepared_file_sha256"] = sha256_file(PREPARED)
    AUDIT.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nPHISHGUARD V13 — SOURCE-CLAIMED URL CANDIDATES (NO VERIFIED TRUTH)")
    for key in ("input_rows", "accepted_total", "accepted_benign_with_path", "accepted_phish_with_path",
                "benign_groups", "phish_groups", "protected_or_reserved_group", "mixed_label_groups_excluded"):
        print(f"{key}: {summary.get(key, 0):,}")
    print("Local candidates (DO NOT COMMIT):", PREPARED)
    print("No model trained or saved; official VALIDATION/TEST unopened.")


def load_prepared(path: Path, audit_path: Path):
    require_inside(path, LOCAL)
    require_inside(audit_path, LOCAL)
    if not path.is_file() or not audit_path.is_file():
        raise FileNotFoundError("Run --prepare first")
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("kind") != "v13_source_claimed_urls_selection" or audit.get("source_file_sha256") != PINNED_SHA256:
        raise ValueError("Unrecognized or modified V13 audit")
    if audit.get("label_status") != LABEL_STATUS or audit.get("source_labels_verified") is not False:
        raise ValueError("Unexpected source label provenance")
    if sha256_file(path) != audit.get("prepared_file_sha256"):
        raise ValueError("Prepared candidate file does not match local audit hash")
    with gzip.open(path, "rt", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != list(FIELDS):
            raise ValueError("Invalid prepared candidate schema")
        rows = list(reader)
    if len(rows) != int(audit["accepted_total"]):
        raise ValueError("Candidate count does not match local audit")
    return rows, audit


def score_by_source(labels, scores, path_lengths):
    """Guarded binary metrics with a conditional benign-path FPR."""
    from experiment_path_feature_ablation import binary_metrics
    y = np.asarray(labels, dtype=int)
    p = np.asarray(scores, dtype=float)
    path = np.asarray(path_lengths, dtype=float)
    if y.shape != p.shape or y.shape != path.shape or not np.isfinite(path).all():
        raise ValueError("Misaligned evaluation inputs")
    result = binary_metrics(y, p)
    mask = (y == 0) & (path > 0)
    n = int(mask.sum())
    result["benign_path_count"] = n
    result["benign_path_fp"] = int(((p >= THRESHOLD) & mask).sum())
    result["benign_path_fpr"] = float(result["benign_path_fp"] / n) if n >= MIN_PATH_SUPPORT else None
    return result


def gates(control, candidate):
    """Predeclared exploratory STOP/GO criteria. Never approves deployment."""
    c, e = control, candidate
    return {
        "url_phish_path_fpr_improved_3pp": (
            c["url_phish_path_fpr"] is not None and e["url_phish_path_fpr"] is not None
            and e["url_phish_path_fpr"] <= c["url_phish_path_fpr"] - 0.03),
        "macro_fpr_not_worse_0p5pp": e["macro_fpr"] <= c["macro_fpr"] + 0.005,
        "macro_recall_not_worse_0p5pp": e["macro_recall"] >= c["macro_recall"] - 0.005,
        "macro_f1_not_worse_0p5pp": e["macro_f1"] >= c["macro_f1"] - 0.005,
        "worst_source_recall_not_worse_1p5pp": e["worst_source_recall"] >= c["worst_source_recall"] - 0.015,
        "worst_source_fpr_not_worse_2pp": e["worst_source_fpr"] <= c["worst_source_fpr"] + 0.02,
    }


def summarize(by_source: list[dict]):
    frame = pd.DataFrame(by_source)
    rows = []
    for arm in ("control_27", "enriched_27"):
        f = frame.loc[frame["arm"] == arm]
        if len(f) != 4 or f["source"].nunique() != 4:
            raise ValueError("Expected four unique held-out source folds per arm")
        row = {"arm": arm, "macro_fpr": float(f["fpr"].mean()),
               "macro_recall": float(f["recall"].mean()), "macro_f1": float(f["f1"].mean()),
               "worst_source_fpr": float(f["fpr"].max()),
               "worst_source_recall": float(f["recall"].min())}
        eligible = f.loc[f["benign_path_count"].ge(MIN_PATH_SUPPORT)]
        row["macro_path_fpr_eligible_only"] = (float(eligible["benign_path_fpr"].mean()) if len(eligible) else None)
        target = f.loc[f["source"] == "url_phish"]
        row["url_phish_path_fpr"] = target.iloc[0]["benign_path_fpr"] if len(target) == 1 else None
        rows.append(row)
    decisions = {key: bool(value) for key, value in gates(rows[0], rows[1]).items()}
    rows[0]["passes_exploratory_gates"] = False
    rows[1]["passes_exploratory_gates"] = bool(all(decisions.values()))
    return rows, decisions


def experiment():
    from stage_large_scale_corpus_v10 import load_group_inventory, normalize_url, default_grouper
    from experiment_hyperparameters import load_training_data, create_source_folds, create_model
    from experiment_path_feature_ablation import build_configurations
    from evaluate_optimized_models import load_best_parameters
    from evaluate_model_candidates import score_model
    from experiment_source_bias_mitigation import calculate_weights
    from experiment_training_strategies import verify_group_isolation
    from extract_features_v2 import extract_url_features_v2

    rows, audit = load_prepared(PREPARED, AUDIT)
    inventory = load_group_inventory(ORIGINAL_INVENTORY)
    normalized = []
    groups = set()
    seen = set()
    for row in rows:
        if row.get("label_status") != LABEL_STATUS or row.get("source_id") != SOURCE_ID or row["label"] not in ("0", "1"):
            raise ValueError("Candidate label was changed")
        checked = normalize_url(row["url"])
        if checked is None or not checked[1]:
            raise ValueError("Invalid source candidate URL")
        group = default_grouper(checked[0])
        if group != row["group_key"] or group in inventory or group in RESERVED_GROUPS:
            raise ValueError("Candidate group overlaps original/reserved inventory")
        if row["url"] in seen:
            raise ValueError("Duplicate candidate URL")
        groups.add(group)
        seen.add(row["url"])
        normalized.append((row["url"], int(row["label"]), group))
    if not normalized:
        raise ValueError("No candidate URLs")
    label_group = defaultdict(set)
    for _, label, group in normalized:
        label_group[group].add(label)
    if any(len(v) != 1 for v in label_group.values()):
        raise ValueError("Mixed-label groups in prepared candidates")

    original = load_training_data()  # only original TRAIN and V2 TRAIN
    folds = create_source_folds(original)  # originals are already source/group-isolated
    features = list(build_configurations()["without_direct_path"])
    if len(features) != 27:
        raise ValueError("Expected frozen 27-feature schema")
    parameters = load_best_parameters()["extended_v2"]
    X_new = np.asarray([[f[col] for col in features]
                        for f in (extract_url_features_v2(url) for url, _, _ in normalized)], dtype=np.float64)
    y_new = np.asarray([label for _, label, _ in normalized], dtype=int)
    if not np.isfinite(X_new).all() or set(y_new) != {0, 1}:
        raise ValueError("Invalid enrichment features or source labels")
    by_source = []
    for fold in folds:
        source = fold["source"]
        fit = original.iloc[fold["training_indices"]]
        held = original.iloc[fold["validation_indices"]]
        verify_group_isolation(fit, held)
        if groups & set(fit["group_key"]) or groups & set(held["group_key"]):
            raise ValueError("Candidate/domain group contamination of original data")
        X_old = fit[features].to_numpy(dtype=np.float64)
        y_old = fit["label"].to_numpy(dtype=int)
        X_held = held[features].to_numpy(dtype=np.float64)
        y_held = held["label"].to_numpy(dtype=int)
        path = held["v2_path_length"].to_numpy(dtype=float)
        weights = calculate_weights(fit, "source_class")
        if weights is None or not np.isfinite(weights).all() or (weights <= 0).any():
            raise ValueError("Invalid original weighting")
        added = np.full(len(y_new), float(weights.sum() * WEIGHT_SHARE / len(y_new)))
        for arm in ("control_27", "enriched_27"):
            model = create_model(parameters)
            if arm == "control_27":
                model.fit(X_old, y_old, sample_weight=weights)
            else:
                model.fit(np.concatenate((X_old, X_new)), np.concatenate((y_old, y_new)),
                          sample_weight=np.concatenate((weights, added)))
            scores = score_model(model, X_held)
            m = score_by_source(y_held, scores, path)
            by_source.append({"arm": arm, "source": source, "training_original": len(X_old),
                              "source_claimed_added": 0 if arm == "control_27" else len(y_new), **m})
            print(f"{source:<11} {arm:<12} FPR={m['fpr']:.4f} Recall={m['recall']:.4f} "
                  f"F1={m['f1']:.4f} path_FPR={m['benign_path_fpr']}", flush=True)
    summary, decisions = summarize(by_source)
    fingerprint = hashlib.sha256(json.dumps({
        "source": audit["source_file_sha256"], "prepared": sha256_file(PREPARED),
        "train": len(original), "features": features, "parameters": parameters, "weight_share": WEIGHT_SHARE
    }, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    REPORTS.mkdir(parents=True, exist_ok=True)
    base = REPORTS / f"v13_source_enrichment_{fingerprint}"
    paths = (Path(f"{base}_by_source.csv"), Path(f"{base}_summary.csv"), Path(f"{base}_manifest.json"))
    if any(path.exists() or Path(str(path) + ".partial").exists() for path in paths):
        raise FileExistsError("V13 report already generated; will not overwrite")
    def _write_csv(path, records):
        part = Path(str(path) + ".partial")
        with part.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(records[0]))
            w.writeheader(); w.writerows(records)
        part.replace(path)
    try:
        _write_csv(paths[0], by_source)
        _write_csv(paths[1], summary)
        manifest = {"kind": "v13_source_claimed_training_exploration", "created_at_utc": datetime.now(timezone.utc).isoformat(),
                    "source": SOURCE_REFERENCE, "source_file_sha256": audit["source_file_sha256"],
                    "prepared_file_sha256": sha256_file(PREPARED), "source_label_status": LABEL_STATUS,
                    "source_claims_verified": False, "added_weight_share": WEIGHT_SHARE,
                    "n_candidates": len(normalized), "n_domain_groups": len(groups),
                    "feature_count": len(features), "model_parameters": parameters,
                    "decision_gates": decisions, "passed_exploratory_gates": all(decisions.values()),
                    "reads_official_validation_or_test": False, "model_saved": False,
                    "network_used": False, "production_changed": False,
                    "warning": "TRAIN-only repeated held-out-source experiment; source labels unverified. Not independent production approval."}
        paths[2].write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    finally:
        for path in paths:
            Path(str(path) + ".partial").unlink(missing_ok=True)
    print("\n=== V13 PREDECLARED MACRO COMPARISON ===")
    for row in summary:
        print(f"{row['arm']:<12} F1={row['macro_f1']:.4f} Recall={row['macro_recall']:.4f} "
              f"FPR={row['macro_fpr']:.4f} url_phish_path_FPR={row['url_phish_path_fpr']}")
    print("Experimental gates:", decisions)
    print("ALL exploratory gates passed:", all(decisions.values()))
    for path in paths:
        print("Aggregate report:", path)
    print("NO official VALIDATION/TEST; no model saved; no production changes; labels NOT verified.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare", action="store_true", help="Prepare local source-claimed candidate corpus")
    group.add_argument("--experiment", action="store_true", help="Run TRAIN-only controlled A/B experiment")
    args = parser.parse_args(argv)
    if args.prepare:
        prepare()
    else:
        experiment()


if __name__ == "__main__":
    main()
