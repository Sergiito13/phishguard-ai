"""PhishGuard AI — TRAIN-001 candidate-enrichment A/B, original TRAIN folds only.

Uses the *prepared* 3,108 candidate rows from PhreshPhish V2, not the historical
pilot. Contrasts original-only vs original+candidate fit on the original four
leave-one-source-out folds, using the existing pretrained hyperparameter choice
and fixed 2% addition of the original fold's sample-weight mass.

Limits: original source folds were used during earlier development; candidate
labels are source-provided, not verified. These are exploratory diagnostics,
NOT an independent test and NOT a basis for silent production deployment.

Does not load official validation/test rows or historical pilot holdout labels,
visit URLs, or persist any model. Writes only URL-free aggregate reports.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_optimized_models import load_best_parameters
from experiment_hyperparameters import create_model, create_source_folds, load_training_data
from experiment_path_feature_ablation import build_configurations
from experiment_phreshphish_cross_source import (
    added_sample_weights,
    aggregate_macro,
    assert_fit_isolation,
)
from experiment_phreshphish_enrichment import (
    FEATURE_VARIANTS,
    INVENTORY_PATH,
    NEW_DATA_WEIGHT_SHARE,
    PILOT_DIR,
    REPORT_DIR,
    RESERVED_GROUPS,
    THRESHOLD,
    evaluate,
    extract_new_features,
    load_pilot,
    sha256_file,
)
from experiment_source_bias_mitigation import calculate_weights
from experiment_training_strategies import SOURCES, verify_group_isolation

ML_DIR = Path(__file__).resolve().parents[1]
CANDIDATE_PATH = PILOT_DIR / "train_001_review_candidates.csv"
AUDIT_PATH = REPORT_DIR / "phreshphish_ingestion_001_audit.json"
RAW_PATH = ML_DIR / "data" / "raw" / "phreshphish" / "train_001_metadata.csv"

REPORT_PREFIX = "phreshphish_train001_cross_source"
REQUIRED_EXTRA = {"source_shard", "source_date", "scheme_inferred_for_grouping"}
EXPECTED_AUDIT_KIND = "phreshphish_train_001_unverified_candidate_preparation"


def _source_group_set(path: Path) -> set[str]:
    """Only load group keys from historical pilots, not URLs or labels."""
    if not path.is_file():
        raise FileNotFoundError(f"Missing historical pilot inventory: {path}")
    frame = pd.read_csv(path, usecols=["group_key"], dtype=str, keep_default_na=False)
    if frame.empty or frame["group_key"].eq("").any():
        raise ValueError(f"Missing group keys in {path.name}")
    return set(frame["group_key"])


def validate_candidate_audit(frame: pd.DataFrame, audit: dict, raw_sha: str) -> None:
    """Fail closed if provenance or aggregate counts differ from the V2 audit."""
    if audit.get("kind") != EXPECTED_AUDIT_KIND:
        raise ValueError("Wrong candidate preparation report kind")
    if audit.get("input_sha256") != raw_sha:
        raise ValueError("TRAIN-001 source hash differs from the V2 audit")
    if not audit.get("excluded_original_and_reserved_groups"):
        raise ValueError("Original/reserved-group exclusion not certified")
    if not audit.get("excluded_pilot_fit_and_holdout_groups"):
        raise ValueError("Pilot-group exclusion not certified")
    if audit.get("label_status") != "source_provided_unverified":
        raise ValueError("Unexpected audit label provenance")
    if audit.get("training_performed") is not False or audit.get("production_modified") is not False:
        raise ValueError("Unexpected candidate-preparation side effects")
    if not REQUIRED_EXTRA.issubset(frame):
        raise ValueError(f"Candidate metadata missing: {sorted(REQUIRED_EXTRA - set(frame))}")
    if frame.empty or not frame["source_shard"].eq("phreshphish_train_001").all():
        raise ValueError("Wrong source shard or empty candidate set")
    if not frame["label_status"].eq("source_provided_unverified").all():
        raise ValueError("Unexpected label status")
    if not frame["scheme_inferred_for_grouping"].astype(str).str.lower().isin(("true", "false")).all():
        raise ValueError("Invalid scheme-inferred flags")
    if frame["group_key"].eq("").any() or frame["url"].duplicated().any():
        raise ValueError("Blank groups or duplicate candidate URLs")
    stats = audit.get("statistics", {})
    computed = {
        "candidates": len(frame),
        "candidate_domains": int(frame["group_key"].nunique()),
        "benign": int(frame["label"].eq(0).sum()),
        "phish": int(frame["label"].eq(1).sum()),
        "benign_with_path": int((frame["label"].eq(0) & frame["has_path"]).sum()),
        "phish_with_path": int((frame["label"].eq(1) & frame["has_path"]).sum()),
    }
    mismatches = {key: (value, stats.get(key)) for key, value in computed.items()
                  if value != stats.get(key)}
    if mismatches:
        raise ValueError(f"V2 audit aggregate counts differ: {mismatches}")
    counts = frame.groupby("group_key").size()
    cap = audit.get("max_per_group")
    if not isinstance(cap, int) or cap < 1 or counts.max() > cap:
        raise ValueError("Candidate group cap exceeded or missing")


def summarize_class_path_bias(frame: pd.DataFrame) -> dict:
    """Aggregate-only class/path counts; never export URLs or domains."""
    summary: dict = {"candidate_rows": int(len(frame)),
                     "candidate_groups": int(frame["group_key"].nunique()),
                     "label_status": "source_provided_unverified"}
    fractions = {}
    for value, key in ((0, "benign"), (1, "phish")):
        sub = frame.loc[frame["label"] == value]
        count = int(len(sub))
        with_path = int(sub["has_path"].sum())
        summary[key] = {"rows": count, "with_path": with_path,
                        "with_path_fraction": with_path / count if count else None}
        fractions[key] = with_path / count if count else None
    summary["absolute_path_fraction_gap"] = (
        abs(fractions["benign"] - fractions["phish"])
        if fractions["benign"] is not None and fractions["phish"] is not None else None
    )
    summary["caveat"] = (
        "Class/path imbalance may be a dataset shortcut, not a phishing signal. "
        "Labels remain unverified. Compare feature sets with and without direct-path features."
    )
    return summary


def load_checked_candidates() -> tuple[pd.DataFrame, dict]:
    if not (CANDIDATE_PATH.is_file() and AUDIT_PATH.is_file() and RAW_PATH.is_file()):
        raise FileNotFoundError("Missing V2 candidate, V2 audit or source metadata")
    candidates = load_pilot(CANDIDATE_PATH)  # Existing strict URL/group/label validator.
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8-sig"))
    validate_candidate_audit(candidates, audit, sha256_file(RAW_PATH))
    pilot_groups = _source_group_set(PILOT_DIR / "pilot_fit.csv") | _source_group_set(
        PILOT_DIR / "pilot_holdout.csv"
    )
    overlap = set(candidates["group_key"]) & (pilot_groups | RESERVED_GROUPS)
    if overlap:
        raise ValueError(f"Candidate groups overlap historical pilot/diagnostics ({len(overlap)} groups)")
    return candidates, audit


def run() -> None:
    print("PHISHGUARD AI — TRAIN-001 EXPLORATORY CROSS-SOURCE A/B")
    print("TRAIN-only source folds; unverified labels; no production artifacts.\n")
    candidates, audit = load_checked_candidates()
    original = load_training_data()  # Original TRAIN and V2 TRAIN features only.
    if not INVENTORY_PATH.is_file():
        raise FileNotFoundError(INVENTORY_PATH)
    inventory = pd.read_csv(INVENTORY_PATH, usecols=["group_key"], dtype=str, keep_default_na=False)
    assert_fit_isolation(candidates, original, inventory)

    folds = create_source_folds(original)
    if len(folds) != len(SOURCES) or {fold["source"] for fold in folds} != set(SOURCES):
        raise ValueError("Unexpected source-fold construction")

    print(f"Candidate rows: {len(candidates)} | groups: {candidates['group_key'].nunique()}")
    bias = summarize_class_path_bias(candidates)
    print("With-path share: benign={:.1%} | phishing={:.1%} (unverified)".format(
        bias["benign"]["with_path_fraction"], bias["phish"]["with_path_fraction"]
    ))
    if bias["absolute_path_fraction_gap"] > 0.2:
        print("WARNING: large class/path imbalance; compare both feature variants.")
    print("Original TRAIN/global inventory/pilot groups: isolated")

    configurations = build_configurations()
    features_by_variant = {variant: list(configurations[key])
                           for variant, key in FEATURE_VARIANTS.items()}
    parameters = load_best_parameters()["extended_v2"]
    candidate_features = extract_new_features(candidates)
    candidate_labels = candidates["label"].to_numpy(dtype=int)
    rows, deltas = [], []

    for variant, columns in features_by_variant.items():
        if set(columns) - set(original.columns) or set(columns) - set(candidate_features.columns):
            raise ValueError(f"Required {variant} features missing")
        candidate_X = candidate_features[columns].to_numpy(dtype=np.float64)
        if not np.isfinite(candidate_X).all():
            raise ValueError("Non-finite candidate feature values")
        print(f"\n{variant}: {len(columns)} features")
        for fold in folds:
            source = fold["source"]
            old = original.iloc[fold["training_indices"]]
            held = original.iloc[fold["validation_indices"]]
            verify_group_isolation(old, held)
            if set(candidates["group_key"]) & set(held["group_key"]):
                raise ValueError(f"Candidate/held-out group overlap: {source}")
            X_old = old[columns].to_numpy(dtype=np.float64)
            X_held = held[columns].to_numpy(dtype=np.float64)
            if not np.isfinite(X_old).all() or not np.isfinite(X_held).all():
                raise ValueError("Non-finite original feature values")
            y_old = old["label"].to_numpy(dtype=int)
            y_held = held["label"].to_numpy(dtype=int)
            if set(y_old) != {0, 1} or set(y_held) != {0, 1}:
                raise ValueError("Both labels required per fold")
            weights_old = calculate_weights(old, "source_class")
            if weights_old is None or not np.isfinite(weights_old).all() or (weights_old <= 0).any():
                raise ValueError("Invalid old source/class weights")
            weights_new = added_sample_weights(weights_old, len(candidates))
            benign_paths = (y_held == 0) & (held["v2_path_length"].to_numpy(dtype=float) > 0)

            score = {}
            metrics = {}
            for arm in ("A_original", "B_enriched"):
                model = create_model(parameters)
                if arm == "A_original":
                    model.fit(X_old, y_old, sample_weight=weights_old)
                else:
                    model.fit(
                        np.vstack([X_old, candidate_X]),
                        np.concatenate([y_old, candidate_labels]),
                        sample_weight=np.concatenate([weights_old, weights_new]),
                    )
                p = model.predict_proba(X_held)[:, 1]
                score[arm] = p
                metrics[arm] = evaluate(y_held, p, benign_paths)
                rows.append({
                    "variant": variant, "source": source, "arm": arm,
                    "n_features": len(columns),
                    "n_training": len(old) + (len(candidates) if arm == "B_enriched" else 0),
                    **metrics[arm],
                })

            a, b = metrics["A_original"], metrics["B_enriched"]
            apred, bpred = score["A_original"] >= THRESHOLD, score["B_enriched"] >= THRESHOLD
            deltas.append({
                "variant": variant, "source": source,
                "delta_recall_B_minus_A": b["recall"] - a["recall"],
                "delta_fpr_B_minus_A": b["fpr"] - a["fpr"],
                "delta_f1_B_minus_A": b["f1"] - a["f1"],
                "delta_auc_B_minus_A": b["roc_auc"] - a["roc_auc"],
                "delta_ap_B_minus_A": b["average_precision"] - a["average_precision"],
                "delta_benign_path_fpr_B_minus_A": (
                    b["fpr_benign_with_path"] - a["fpr_benign_with_path"]),
                "benign_false_positives_rescued": int(((y_held == 0) & apred & ~bpred).sum()),
                "benign_new_false_positives": int(((y_held == 0) & ~apred & bpred).sum()),
                "phishing_new_detections": int(((y_held == 1) & ~apred & bpred).sum()),
                "phishing_lost_detections": int(((y_held == 1) & apred & ~bpred).sum()),
            })
            print(" {:<12} recall A/B={:.3f}/{:.3f} | FPR A/B={:.3f}/{:.3f}".format(
                source, a["recall"], b["recall"], a["fpr"], b["fpr"]
            ))

    results = pd.DataFrame(rows)
    delta = pd.DataFrame(deltas)
    if len(results) != len(SOURCES) * len(FEATURE_VARIANTS) * 2:
        raise ValueError("Incomplete folds/variants/arms; refusing partial output")
    macro = aggregate_macro(results)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    paths = {
        "metrics": REPORT_DIR / f"{REPORT_PREFIX}_metrics.csv",
        "deltas": REPORT_DIR / f"{REPORT_PREFIX}_deltas.csv",
        "macro": REPORT_DIR / f"{REPORT_PREFIX}_macro.csv",
        "manifest": REPORT_DIR / f"{REPORT_PREFIX}_manifest.json",
    }
    results.to_csv(paths["metrics"], index=False)
    delta.to_csv(paths["deltas"], index=False)
    macro.to_csv(paths["macro"], index=False)
    manifest = {
        "kind": "exploratory_original_train_leave_one_source_out_with_train001",
        "candidate_input_sha256": sha256_file(CANDIDATE_PATH),
        "source_input_sha256": audit["input_sha256"],
        "candidate_rows": len(candidates),
        "candidate_groups": int(candidates["group_key"].nunique()),
        "candidate_bias": bias,
        "source_folds": list(SOURCES),
        "features": features_by_variant,
        "preselected_hyperparameters": parameters,
        "relative_candidate_weight_share": NEW_DATA_WEIGHT_SHARE,
        "classification_threshold": THRESHOLD,
        "reads_official_validation_test": False,
        "reads_pilot_holdout_labels": False,
        "models_persisted": False,
        "network_requests": False,
        "limitations": (
            "TRAIN source-held-out folds reused in earlier development. "
            "PhreshPhish labels unverified. Scores exploratory, not an untouched test."
        ),
    }
    paths["manifest"].write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSOURCE-LEVEL DELTAS (B minus A):")
    cols = ["variant", "source", "delta_recall_B_minus_A", "delta_fpr_B_minus_A",
            "delta_auc_B_minus_A", "delta_ap_B_minus_A", "delta_benign_path_fpr_B_minus_A"]
    print(delta[cols].to_string(index=False, float_format=lambda x: f"{x:+.4f}"))
    print("\nMACRO SUMMARY:")
    print(macro.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nSaved URL-free reports:")
    for path in paths.values():
        print(path)
    print("No production model, official validation/test or network access used.")


if __name__ == "__main__":
    run()
