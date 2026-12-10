"""PhishGuard V14: one frozen A/B/C evaluation on existing official VALIDATION.

A: currently saved 20-feature production/alpha model (read-only).
B: fresh 27-feature control fitted on all original TRAIN.
C: same fresh 27-feature model with V13's frozen 15k source-claimed examples.

No tuning of features, hyperparameters, candidate selection, threshold, or weight
share after looking at VALIDATION. Source-class weighting and the 27 features
match V13. The existing official VALIDATION was used in older project research;
thus this is a confirmatory check, NOT a pristine external independent test.

Incoming labels are SOURCE-CLAIMED, NOT VERIFIED. This script NEVER reads TEST,
visits URLs, writes model files or replaces production. Reports are aggregates.
Do not repeat or tune on the same VALIDATION result to manufacture a pass.

Usage: python -u ml/src/validate_v14_enriched_model.py --run
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ML = Path(__file__).resolve().parents[1]
REPORTS = ML / "reports"
PREFIX = "v14_enrichment_validation"
ARMS = ("saved_20", "control_27", "enriched_27")
SOURCES = ("legitphish", "phiusiil", "phishbd", "url_phish")
# Before looking at the validation scores: carry over V13's frozen STOP/GO gates.
THRESHOLD = 0.50
ADDED_WEIGHT_SHARE = 0.01
EXPECTED_CANDIDATES = 15_000
EXPECTED_COUNTS = {0: 10_000, 1: 5_000}
MAX_PER_GROUP = 5


def verify_candidates(rows: list[dict], inventory: set[str], normalizer, grouper):
    """Reject tampered, relabeled, overlapping or inconsistent candidate corpus."""
    from experiment_v13_external_enrichment import LABEL_STATUS, SOURCE_ID, RESERVED_GROUPS

    if not inventory or len(rows) != EXPECTED_CANDIDATES:
        raise ValueError("Missing protected group inventory or unexpected V13 candidate count")
    urls = set()
    groups_by_label = defaultdict(set)
    per_group = Counter()
    normalized = []
    for row in rows:
        if (row.get("source_id") != SOURCE_ID
                or row.get("label_status") != LABEL_STATUS
                or row.get("label") not in ("0", "1")):
            raise ValueError("Changed candidate provenance or invalid label claim")
        value = row.get("url")
        checked = normalizer(value)
        if checked is None or not checked[1] or checked[0] != value:
            raise ValueError("Noncanonical or pathless candidate URL")
        group = grouper(value)
        if (not group or group != row.get("group_key")
                or group in inventory or group in RESERVED_GROUPS):
            raise ValueError("Candidate domain overlaps protected group or has invalid grouping")
        if value in urls:
            raise ValueError("Duplicate candidate URL")
        urls.add(value)
        label = int(row["label"])
        groups_by_label[group].add(label)
        per_group[group] += 1
        if per_group[group] > MAX_PER_GROUP:
            raise ValueError("Domain cap exceeded in candidate corpus")
        normalized.append((value, label, group))
    if any(len(labels) != 1 for labels in groups_by_label.values()):
        raise ValueError("Conflicting source labels within candidate domain")
    if Counter(label for _, label, _ in normalized) != EXPECTED_COUNTS:
        raise ValueError("Unexpected V13 candidate class balance")
    return normalized, set(groups_by_label)


def verify_split_isolation(original, validation, candidate_groups: set[str]):
    from experiment_training_strategies import verify_group_isolation

    if original.empty or validation.empty or not candidate_groups:
        raise ValueError("Missing nonempty train/validation/candidate groups")
    for label, frame in (("TRAIN", original), ("VALIDATION", validation)):
        if frame["group_key"].isna().any() or frame["group_key"].eq("").any():
            raise ValueError(f"Missing {label} group key")
        if not frame["label"].isin((0, 1)).all() or set(frame["label"]) != {0, 1}:
            raise ValueError(f"Invalid {label} labels")
    verify_group_isolation(original, validation)
    if candidate_groups & set(original["group_key"]):
        raise ValueError("Candidate group overlaps original TRAIN")
    if candidate_groups & set(validation["group_key"]):
        raise ValueError("Candidate group overlaps official VALIDATION")


def added_weights(original_weights: np.ndarray, candidate_count: int,
                  share: float = ADDED_WEIGHT_SHARE) -> np.ndarray:
    old = np.asarray(original_weights, dtype=np.float64)
    if (old.ndim != 1 or old.size == 0 or not np.isfinite(old).all()
            or (old <= 0).any() or not isinstance(candidate_count, int)
            or candidate_count < 1 or share != ADDED_WEIGHT_SHARE):
        raise ValueError("Invalid source-class weights or V13 sample-weight policy")
    added = np.full(candidate_count, float(old.sum() * share / candidate_count))
    if not np.isfinite(added).all() or (added <= 0).any():
        raise ValueError("Invalid external candidate weights")
    if not np.isclose(added.sum() / old.sum(), share, atol=1e-12, rtol=1e-10):
        raise ValueError("Candidate mass deviates from frozen V13 policy")
    return added


def metric_rows(validation: pd.DataFrame, scores: dict[str, np.ndarray]):
    """Build aggregate overall + per-source metrics, no row-level exports."""
    from experiment_v13_external_enrichment import score_by_source
    from experiment_training_strategies import belongs_to_source

    n = len(validation)
    if n < 1000 or set(scores) != set(ARMS):
        raise ValueError("Missing model arms or too little VALIDATION support")
    labels = validation["label"].to_numpy(dtype=int)
    path = validation["v2_path_length"].to_numpy(dtype=float)
    if not np.isfinite(path).all() or (path < 0).any():
        raise ValueError("Invalid held-out path lengths")
    source_masks = {"overall": np.ones(n, dtype=bool)}
    for source in SOURCES:
        source_masks[source] = belongs_to_source(validation, source).to_numpy(dtype=bool)
        if not source_masks[source].any():
            raise ValueError(f"Source {source} absent from VALIDATION")
    rows = []
    for arm in ARMS:
        values = np.asarray(scores[arm], dtype=float)
        if values.shape != (n,) or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError(f"Bad scores for {arm}")
        for source, mask in source_masks.items():
            if set(labels[mask]) != {0, 1}:
                raise ValueError(f"Held-out {source} lacks both labels")
            m = score_by_source(labels[mask], values[mask], path[mask])
            rows.append({"arm": arm, "source": source, "n": int(mask.sum()),
                         "benign": int((labels[mask] == 0).sum()),
                         "phish": int((labels[mask] == 1).sum()), **m})
    if len(rows) != len(ARMS) * (len(SOURCES) + 1):
        raise ValueError("Incomplete comparison grid")
    return rows


def summarize(rows: list[dict]):
    """Predeclared V13-vs-V14 control gate; saved20 is descriptive comparator."""
    from experiment_v13_external_enrichment import gates, MIN_PATH_SUPPORT

    frame = pd.DataFrame(rows)
    expected = {(arm, source) for arm in ARMS for source in ("overall", *SOURCES)}
    if (len(frame) != len(expected) or
            set(zip(frame["arm"], frame["source"])) != expected or
            frame.duplicated(["arm", "source"]).any()):
        raise ValueError("Incomplete or duplicate model/source grid")
    out = []
    for arm in ARMS:
        four = frame.loc[(frame["arm"] == arm) & (frame["source"] != "overall")]
        if len(four) != len(SOURCES):
            raise ValueError("Expected four source summaries")
        overall = frame.loc[(frame["arm"] == arm) & (frame["source"] == "overall")].iloc[0]
        eligible = four.loc[four["benign_path_count"].ge(MIN_PATH_SUPPORT)]
        target = four.loc[four["source"] == "url_phish"].iloc[0]
        out.append({
            "arm": arm,
            "macro_fpr": float(four["fpr"].mean()),
            "macro_recall": float(four["recall"].mean()),
            "macro_f1": float(four["f1"].mean()),
            "worst_source_fpr": float(four["fpr"].max()),
            "worst_source_recall": float(four["recall"].min()),
            "macro_path_fpr_eligible_only": (
                float(eligible["benign_path_fpr"].mean()) if len(eligible) else None
            ),
            "eligible_path_sources": int(len(eligible)),
            "url_phish_path_fpr": (
                float(target["benign_path_fpr"]) if pd.notna(target["benign_path_fpr"]) else None
            ),
            "overall_fpr": float(overall["fpr"]),
            "overall_recall": float(overall["recall"]),
            "overall_f1": float(overall["f1"]),
            "overall_benign_path_count": int(overall["benign_path_count"]),
            "overall_benign_path_fpr": (
                float(overall["benign_path_fpr"]) if pd.notna(overall["benign_path_fpr"]) else None
            ),
        })
    control = next(x for x in out if x["arm"] == "control_27")
    enriched = next(x for x in out if x["arm"] == "enriched_27")
    decisions = {key: bool(value) for key, value in gates(control, enriched).items()}
    for x in out:
        x["passes_v13_frozen_gates"] = bool(x["arm"] == "enriched_27" and all(decisions.values()))
    return out, decisions


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def save_report(base: Path, by_source: list[dict], summary: list[dict], manifest: dict):
    """No overwrite, URL-free report contract, write staged files first."""
    if not by_source or not summary or not isinstance(manifest, dict):
        raise ValueError("Missing report payload")
    forbidden = {"url", "urls", "hostname", "domain", "group_key", "source_reference"}
    if (forbidden & set(by_source[0])) or (forbidden & set(summary[0])):
        raise ValueError("Prohibited identifier in aggregate report")
    paths = [Path(f"{base}_by_source.csv"), Path(f"{base}_summary.csv"),
             Path(f"{base}_manifest.json")]
    partials = [Path(f"{p}.partial") for p in paths]
    if any(p.exists() or part.exists() for p, part in zip(paths, partials)):
        raise FileExistsError("V14 report already exists; no overwrite or repeat validation")
    try:
        for p, data in zip(partials[:2], (by_source, summary)):
            with p.open("w", encoding="utf-8", newline="") as handle:
                w = csv.DictWriter(handle, fieldnames=list(data[0]), extrasaction="raise")
                w.writeheader()
                w.writerows(data)
        partials[2].write_text(json.dumps(manifest, indent=2, ensure_ascii=False,
                                          allow_nan=False), encoding="utf-8")
        for temp, final in zip(partials, paths):
            temp.replace(final)
    except Exception:
        # Failure must not leave misleading 'complete' partial reports.
        for p in paths:
            p.unlink(missing_ok=True)
        raise
    finally:
        for p in partials:
            p.unlink(missing_ok=True)
    return paths


def run():
    # Project imports are intentionally lazy: pure verification/aggregation tests
    # can run without reading project data or model artifacts.
    from experiment_features_v2 import (load_dataset, TRAIN_FILE, VALIDATION_FILE,
                                        V2_TRAIN_FILE, V2_VALIDATION_FILE)
    from experiment_hyperparameters import create_model
    from experiment_path_feature_ablation import build_configurations
    from experiment_source_bias_mitigation import calculate_weights
    from evaluate_optimized_models import load_best_parameters
    from evaluate_model_candidates import score_model
    from extract_features_v2 import extract_url_features_v2
    from extract_features import FEATURE_COLUMNS
    from stage_large_scale_corpus_v10 import (normalize_url, default_grouper,
                                              load_group_inventory)
    from predict_url import load_model
    from experiment_v13_external_enrichment import (PREPARED, AUDIT,
               ORIGINAL_INVENTORY, load_prepared, LABEL_STATUS, SOURCE_REFERENCE,
               SOURCE_FILE_REFERENCE, PINNED_SHA256)

    print("PHISHGUARD V14 — FROZEN VALIDATION CHECK", flush=True)
    print("A saved20 vs B control27 vs C V13-enriched27; no hyperparameter tuning.", flush=True)
    print("Existing VALIDATION (used historically); TEST remains unopened.", flush=True)
    raw_candidates, audit = load_prepared(PREPARED, AUDIT)
    if (audit.get("source_file_sha256") != PINNED_SHA256 or
            audit.get("label_status") != LABEL_STATUS or
            audit.get("source_labels_verified") is not False):
        raise ValueError("V13 source provenance changed")
    normalized, candidate_groups = verify_candidates(
        raw_candidates, load_group_inventory(ORIGINAL_INVENTORY), normalize_url, default_grouper
    )
    train = load_dataset(TRAIN_FILE, V2_TRAIN_FILE)
    validation = load_dataset(VALIDATION_FILE, V2_VALIDATION_FILE)
    verify_split_isolation(train, validation, candidate_groups)

    columns = list(build_configurations()["without_direct_path"])
    if len(columns) != 27 or len(set(columns)) != 27:
        raise ValueError("Unexpected frozen 27-feature schema")
    params = load_best_parameters()["extended_v2"]
    X_old = train[columns].to_numpy(dtype=np.float64)
    X_val = validation[columns].to_numpy(dtype=np.float64)
    X_20 = validation[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float64)
    y_old = train["label"].to_numpy(dtype=int)
    if not (np.isfinite(X_old).all() and np.isfinite(X_val).all() and np.isfinite(X_20).all()):
        raise ValueError("Non-finite original TRAIN or VALIDATION features")
    X_new = np.asarray([
        [f[col] for col in columns]
        for f in (extract_url_features_v2(url) for url, _, _ in normalized)
    ], dtype=np.float64)
    y_new = np.asarray([label for _, label, _ in normalized], dtype=int)
    if X_new.shape != (EXPECTED_CANDIDATES, 27) or not np.isfinite(X_new).all():
        raise ValueError("Malformed candidate feature matrix")

    weights = calculate_weights(train, "source_class")
    if weights is None or len(weights) != len(train):
        raise ValueError("Source/class weighting did not produce expected rows")
    candidate_weights = added_weights(weights, len(y_new))

    saved = load_model()  # trusted project-versioned model; joblib loads are unsafe from untrusted sources
    if (saved.get("feature_columns") != list(FEATURE_COLUMNS)
            or float(saved.get("threshold", -1)) != THRESHOLD):
        raise ValueError("Saved 20-feature model does not match frozen contract")
    predictions = {"saved_20": score_model(saved["model"], X_20)}
    for arm in ("control_27", "enriched_27"):
        model = create_model(params)
        if arm == "control_27":
            model.fit(X_old, y_old, sample_weight=weights)
        else:
            model.fit(np.concatenate((X_old, X_new)), np.concatenate((y_old, y_new)),
                      sample_weight=np.concatenate((weights, candidate_weights)))
        predictions[arm] = score_model(model, X_val)
        print(f"Fitted {arm}: original={len(X_old):,}, added={len(X_new) if arm == 'enriched_27' else 0:,}", flush=True)

    rows = metric_rows(validation, predictions)
    summary, decisions = summarize(rows)
    for row in summary:
        print(f"{row['arm']:<12} macro F1={row['macro_f1']:.4f} "
              f"Recall={row['macro_recall']:.4f} FPR={row['macro_fpr']:.4f} "
              f"url_phish_path_FPR={row['url_phish_path_fpr']}", flush=True)
    print("V13 frozen gates on VALIDATION:", decisions, flush=True)
    print("ALL exploratory gates passed:", bool(all(decisions.values())), flush=True)

    hashes = {"v13_prepared_sha256": sha256_file(PREPARED),
              "v13_source_sha256": PINNED_SHA256,
              "original_train_sha256": sha256_file(TRAIN_FILE),
              "v2_train_sha256": sha256_file(V2_TRAIN_FILE),
              "original_validation_sha256": sha256_file(VALIDATION_FILE),
              "v2_validation_sha256": sha256_file(V2_VALIDATION_FILE)}
    digest = hashlib.sha256(json.dumps({
        "hashes": hashes, "features": columns, "params": params,
        "weight_share": ADDED_WEIGHT_SHARE, "threshold": THRESHOLD,
    }, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    REPORTS.mkdir(exist_ok=True, parents=True)
    base = REPORTS / f"{PREFIX}_{digest}"
    manifest = {
        "kind": "phishguard_v14_predeclared_existing_validation_comparison",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs_sha256": hashes,
        "source": SOURCE_REFERENCE,
        "source_file_reference": SOURCE_FILE_REFERENCE,
        "source_claims_verified": False,
        "candidate_rows": len(normalized), "candidate_groups": len(candidate_groups),
        "original_training_rows": len(train), "validation_rows": len(validation),
        "features_27": columns, "added_weight_share": ADDED_WEIGHT_SHARE,
        "threshold": THRESHOLD, "model_params_27": params,
        "decision_gates_vs_control27": decisions,
        "passed_exploratory_gates": bool(all(decisions.values())),
        "existing_validation_used_in_prior_project_development": True,
        "official_test_read": False, "candidate_derived_from_official_validation": False,
        "trained_model_saved": False, "production_modified": False, "network_used": False,
        "model_promotion_allowed_from_this_report": False,
        "note": "Historical VALIDATION is not a pristine independent holdout; source labels are unverified. Only a read-only comparison. Do not select/tune then rerun the same validation.",
    }
    paths = save_report(base, rows, summary, manifest)
    for p in paths:
        print("Aggregate report:", p, flush=True)
    print("TEST unopened, no model saved, FastAPI/extension unchanged. Not production approval.", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, action="store_true", help="Run the frozen V14 comparison once")
    args = parser.parse_args(argv)
    if args.run:
        run()


if __name__ == "__main__":
    main()
