"""PhishGuard AI: PhreshPhish FIT enrichment across original source-held-out folds.

Exploratory TRAIN-only cross-source A/B check. The original source-folds have
already been used in prior model development; not an untouched final test.

Uses ORIGINAL TRAIN, local PhreshPhish pilot_fit.csv and best preselected V2
hyperparameters. Never accesses pilot_holdout, official validation/test, network,
or writes model artifacts. Emits aggregate reports without URLs/domain IDs.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_optimized_models import load_best_parameters
from experiment_hyperparameters import create_model, create_source_folds, load_training_data
from experiment_phreshphish_enrichment import (
    FEATURE_VARIANTS,
    FIT_PATH,
    INVENTORY_PATH,
    NEW_DATA_WEIGHT_SHARE,
    REPORT_DIR,
    RESERVED_GROUPS,
    THRESHOLD,
    evaluate,
    extract_new_features,
    load_pilot,
    sha256_file,
)
from experiment_path_feature_ablation import build_configurations
from experiment_source_bias_mitigation import calculate_weights
from experiment_training_strategies import SOURCES, verify_group_isolation

REPORT_NAME = "phreshphish_cross_source_metrics.csv"
DELTA_NAME = "phreshphish_cross_source_deltas.csv"
MACRO_NAME = "phreshphish_cross_source_macro.csv"
MANIFEST_NAME = "phreshphish_cross_source_manifest.json"


def assert_fit_isolation(fit: pd.DataFrame, original: pd.DataFrame, inventory: pd.DataFrame) -> None:
    """Reject any original/reserved group overlap before fitting."""
    if fit.empty or original.empty:
        raise ValueError("Empty FIT or original data")
    fit_groups = set(fit["group_key"])
    if not fit_groups or "" in fit_groups:
        raise ValueError("Invalid candidate groups")
    protected = set(original["group_key"]) | set(inventory["group_key"]) | RESERVED_GROUPS
    if fit_groups & protected:
        raise ValueError("Pilot FIT overlaps the original or reserved domain inventory")
    if set(fit["url"]) & set(original["url"]):
        raise ValueError("Pilot FIT shares exact URLs with original TRAIN")
    if set(fit["label"]) != {0, 1}:
        raise ValueError("Pilot FIT must contain both labels")


def added_sample_weights(old_weights: np.ndarray, n_new: int) -> np.ndarray:
    """Allocate 2% of pre-weighted ORIGINAL fold mass to local pilot FIT."""
    old_weights = np.asarray(old_weights, dtype=np.float64)
    if not n_new or old_weights.size == 0:
        raise ValueError("Nonempty training data required")
    if not np.isfinite(old_weights).all() or (old_weights <= 0).any():
        raise ValueError("Invalid original weights")
    return np.full(n_new, old_weights.sum() * NEW_DATA_WEIGHT_SHARE / n_new, dtype=np.float64)


def aggregate_macro(rows: pd.DataFrame) -> pd.DataFrame:
    """Unweighted mean across original four source-held-out folds."""
    metrics = ["recall", "fpr", "f1", "roc_auc", "average_precision", "fpr_benign_with_path"]
    return (rows.groupby(["variant", "arm"], as_index=False, sort=True)
            .agg(**{f"macro_{m}": (m, "mean") for m in metrics},
                 n_source_folds=("source", "nunique")))


def main() -> None:
    print("PHISHGUARD AI — PHRESHPHISH CROSS-SOURCE A/B")
    print("Original TRAIN source-held-out folds; exploratory, NOT untouched evaluation.\n")

    fit = load_pilot(FIT_PATH)
    original = load_training_data()  # Original TRAIN and V2 TRAIN only.
    if not INVENTORY_PATH.is_file():
        raise FileNotFoundError(INVENTORY_PATH)
    inventory = pd.read_csv(INVENTORY_PATH, usecols=["group_key"], dtype=str, keep_default_na=False)
    assert_fit_isolation(fit, original, inventory)

    folds = create_source_folds(original)  # Four original-source held-outs.
    if {fold["source"] for fold in folds} != set(SOURCES) or len(folds) != len(SOURCES):
        raise ValueError("Unexpected source folds")

    configs = build_configurations()
    features_by_variant = {variant: list(configs[key]) for variant, key in FEATURE_VARIANTS.items()}
    params = load_best_parameters()["extended_v2"]
    fit_features = extract_new_features(fit)
    y_new = fit["label"].to_numpy(dtype=int)

    rows, deltas = [], []
    for variant, features in features_by_variant.items():
        if set(features) - set(original.columns):
            raise ValueError("Missing original features")
        X_new = fit_features[features].to_numpy(dtype=np.float64)
        if not np.isfinite(X_new).all():
            raise ValueError("Non-finite pilot features")
        print(f"\n{variant} ({len(features)} features)")

        for fold in folds:
            source = fold["source"]
            old = original.iloc[fold["training_indices"]]
            held = original.iloc[fold["validation_indices"]]
            verify_group_isolation(old, held)
            if set(fit["group_key"]) & set(held["group_key"]):
                raise ValueError(f"FIT overlaps held-out source: {source}")

            X_old = old[features].to_numpy(dtype=np.float64)
            X_held = held[features].to_numpy(dtype=np.float64)
            y_old = old["label"].to_numpy(dtype=int)
            y_held = held["label"].to_numpy(dtype=int)
            if not (np.isfinite(X_old).all() and np.isfinite(X_held).all()):
                raise ValueError("Non-finite original features")
            if set(y_held) != {0, 1} or set(y_old) != {0, 1}:
                raise ValueError("Both labels required per fold")

            weights_old = calculate_weights(old, "source_class")
            if weights_old is None:
                raise ValueError("Source-class weights unavailable")
            weights_new = added_sample_weights(weights_old, len(fit))
            benign_paths = (y_held == 0) & (held["v2_path_length"].to_numpy(dtype=float) > 0)

            scores = {}
            metrics = {}
            for arm in ("A_original", "B_enriched"):
                model = create_model(params)
                if arm == "A_original":
                    model.fit(X_old, y_old, sample_weight=weights_old)
                else:
                    model.fit(np.vstack([X_old, X_new]), np.concatenate([y_old, y_new]),
                              sample_weight=np.concatenate([weights_old, weights_new]))
                probabilities = model.predict_proba(X_held)[:, 1]
                scores[arm] = probabilities
                metrics[arm] = evaluate(y_held, probabilities, benign_paths)
                rows.append({"variant": variant, "source": source, "arm": arm,
                             "n_features": len(features), "n_training": len(old) + (len(fit) if arm == "B_enriched" else 0),
                             **metrics[arm]})

            a, b = metrics["A_original"], metrics["B_enriched"]
            pred_a = scores["A_original"] >= THRESHOLD
            pred_b = scores["B_enriched"] >= THRESHOLD
            deltas.append({
                "variant": variant, "source": source,
                "delta_recall_B_minus_A": b["recall"] - a["recall"],
                "delta_fpr_B_minus_A": b["fpr"] - a["fpr"],
                "delta_f1_B_minus_A": b["f1"] - a["f1"],
                "delta_auc_B_minus_A": b["roc_auc"] - a["roc_auc"],
                "delta_ap_B_minus_A": b["average_precision"] - a["average_precision"],
                "delta_benign_path_fpr_B_minus_A": b["fpr_benign_with_path"] - a["fpr_benign_with_path"],
                "benign_false_positives_rescued": int(((y_held == 0) & pred_a & ~pred_b).sum()),
                "benign_new_false_positives": int(((y_held == 0) & ~pred_a & pred_b).sum()),
                "phishing_new_detections": int(((y_held == 1) & ~pred_a & pred_b).sum()),
                "phishing_lost_detections": int(((y_held == 1) & pred_a & ~pred_b).sum()),
            })
            print(f" {source:<12} A: recall={a['recall']:.3f} fpr={a['fpr']:.3f} "
                  f"| B: recall={b['recall']:.3f} fpr={b['fpr']:.3f}")

    result = pd.DataFrame(rows)
    delta = pd.DataFrame(deltas)
    macro = aggregate_macro(result)
    if len(result) != len(SOURCES) * len(FEATURE_VARIANTS) * 2:
        raise ValueError("Incomplete source evaluation")

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    result.to_csv(REPORT_DIR / REPORT_NAME, index=False)
    delta.to_csv(REPORT_DIR / DELTA_NAME, index=False)
    macro.to_csv(REPORT_DIR / MACRO_NAME, index=False)
    (REPORT_DIR / MANIFEST_NAME).write_text(json.dumps({
        "kind": "exploratory_original_train_leave_one_source_out",
        "source_folds": list(SOURCES), "fit_rows": len(fit), "fit_sha256": sha256_file(FIT_PATH),
        "features": features_by_variant, "parameters": params,
        "new_data_weight_share_relative_to_original": NEW_DATA_WEIGHT_SHARE,
        "threshold": THRESHOLD,
        "limitations": "Original source folds reused in prior development; source-provided PhreshPhish labels unverified; not final independent validation.",
        "reads_pilot_holdout": False, "reads_official_validation_test": False,
        "model_artifacts_saved": False,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nSOURCE-LEVEL DIFFERENCES (B minus A):")
    print(delta[["variant", "source", "delta_recall_B_minus_A", "delta_fpr_B_minus_A",
                 "delta_auc_B_minus_A", "delta_ap_B_minus_A"]].to_string(index=False, float_format=lambda x: f"{x:+.4f}"))
    print("\nMACRO ACROSS ORIGINAL TRAIN SOURCE FOLDS:")
    print(macro.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nSaved aggregated reports:")
    for name in (REPORT_NAME, DELTA_NAME, MACRO_NAME, MANIFEST_NAME):
        print(REPORT_DIR / name)
    print("\nNo model artifacts saved; neither pilot_holdout nor official validation/test accessed.")


if __name__ == "__main__":
    main()
