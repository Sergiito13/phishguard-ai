"""PhishGuard AI — PhreshPhish A/B training-only pilot.

Uses the original PhishGuard TRAIN and the local PhreshPhish pilot_fit.csv.
Scores both models against pilot_holdout.csv (source labels, NOT verified truth).
Does not read official validation/test, save model artifacts or make HTTP requests.

Fixed intervention: add pilot FIT at 2% of original training sample-weight mass.
No tuning against the pilot holdout: a repeatedly used pilot ceases to be an
independent final evaluation set.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from evaluate_optimized_models import load_best_parameters
from experiment_hyperparameters import create_model, load_training_data
from experiment_path_feature_ablation import build_configurations
from experiment_source_bias_mitigation import calculate_weights
from extract_domains import extract_domain_info
from extract_features_v2 import FEATURE_COLUMNS_V2, extract_url_features_v2
from validate_urls import validate_url

ML_DIR = Path(__file__).resolve().parents[1]
PILOT_DIR = ML_DIR / "data" / "candidate_sources" / "phreshphish"
FIT_PATH = PILOT_DIR / "pilot_fit.csv"
HOLDOUT_PATH = PILOT_DIR / "pilot_holdout.csv"
INVENTORY_PATH = ML_DIR / "data" / "processed" / "domain_groups.csv"
REPORT_DIR = ML_DIR / "reports"

# Predeclared pilot setting, not tuned using the holdout.
NEW_DATA_WEIGHT_SHARE = 0.02
THRESHOLD = 0.50
RESERVED_GROUPS = {"domain:astro.build", "domain:tiangolo.com", "domain:jupyter.org"}
FEATURE_VARIANTS = {"v2_27": "without_direct_path", "v2_31": "v2_full"}
REQUIRED_PILOT = {"url", "label", "source_label", "group_key", "has_path", "label_status"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def grouping_url(url: str) -> str:
    """Produce a synthetic scheme only for structural group verification.

    Never use this synthetic URL for feature extraction: the source URL is kept.
    """
    if url.lower().startswith(("http://", "https://")):
        return url
    if url.startswith("//"):
        return "https:" + url
    if "://" not in url and not url.startswith(("/", "\\", "?", "#")):
        return "https://" + url
    raise ValueError("Invalid candidate URL representation")


def load_pilot(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing pilot: {path}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not REQUIRED_PILOT.issubset(frame):
        raise ValueError(f"Missing columns in {path.name}: {sorted(REQUIRED_PILOT - set(frame))}")
    if frame.empty or frame["url"].str.strip().eq("").any():
        raise ValueError(f"Empty dataset or URL in {path.name}")
    if not frame["label"].isin(["0", "1"]).all():
        raise ValueError(f"Invalid binary labels in {path.name}")
    if not frame["source_label"].isin(["benign", "phish"]).all():
        raise ValueError(f"Unknown source labels in {path.name}")
    if not ((frame["source_label"] == "benign") == (frame["label"] == "0")).all():
        raise ValueError(f"Inconsistent source labels in {path.name}")
    if not frame["label_status"].eq("source_provided_unverified").all():
        raise ValueError(f"Unexpected label provenance in {path.name}")
    if not frame["has_path"].isin(["True", "False", "true", "false"]).all():
        raise ValueError(f"Invalid has_path in {path.name}")
    if frame["url"].duplicated().any():
        raise ValueError(f"Repeated original URLs in {path.name}")
    if frame["group_key"].eq("").any():
        raise ValueError(f"Blank grouping key in {path.name}")

    # The previously generated CSV is checked, not blindly trusted.
    for row in frame.itertuples(index=False):
        parsed = grouping_url(row.url)
        status, _ = validate_url(parsed)
        if status != "valid_structure":
            raise ValueError(f"Structurally invalid URL in {path.name}")
        expected_group = extract_domain_info(parsed)[2]
        expected_path = bool(urlsplit(parsed).path.strip("/"))
        if row.group_key != expected_group or row.has_path.lower() != str(expected_path).lower():
            raise ValueError(f"Inconsistent domain/path metadata in {path.name}")

    frame["label"] = frame["label"].astype(int)
    frame["has_path"] = frame["has_path"].str.lower().eq("true")
    return frame


def check_isolation(fit: pd.DataFrame, held: pd.DataFrame, original: pd.DataFrame) -> None:
    original_groups = set(original["group_key"])
    fit_groups, held_groups = set(fit["group_key"]), set(held["group_key"])
    if fit_groups & held_groups:
        raise ValueError("Fit/holdout group leakage")
    if set(fit["url"]) & set(held["url"]):
        raise ValueError("Fit/holdout URL leakage")
    if (fit_groups | held_groups) & original_groups:
        raise ValueError("Pilot shares a domain group with original TRAIN")
    if (fit_groups | held_groups) & RESERVED_GROUPS:
        raise ValueError("Pilot shares a reserved diagnostic domain")
    if not INVENTORY_PATH.is_file():
        raise FileNotFoundError(INVENTORY_PATH)
    inventory = pd.read_csv(INVENTORY_PATH, usecols=["group_key"], dtype=str, keep_default_na=False)
    if (fit_groups | held_groups) & set(inventory["group_key"]):
        raise ValueError("Pilot shares a group with original global inventory")
    if set(fit["label"]) != {0, 1} or set(held["label"]) != {0, 1}:
        raise ValueError("Both labels are required in fit and holdout")
    if not ((fit["label"].eq(0)) & fit["has_path"]).any():
        raise ValueError("Pilot fit needs benign URLs with paths")
    if not ((held["label"].eq(0)) & held["has_path"]).any():
        raise ValueError("Pilot holdout needs benign URLs with paths")


def extract_new_features(frame: pd.DataFrame) -> pd.DataFrame:
    features = []
    for ix, url in enumerate(frame["url"]):
        try:
            features.append(extract_url_features_v2(url))
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"Feature extraction failed at pilot row {ix}") from exc
    generated = pd.DataFrame.from_records(features)
    missing = set(FEATURE_COLUMNS_V2) - set(generated)
    if missing:
        raise ValueError(f"Missing computed V2 features: {sorted(missing)}")
    numeric = generated[list(FEATURE_COLUMNS_V2)].to_numpy(dtype=np.float64)
    if not np.isfinite(numeric).all():
        raise ValueError("Non-finite computed pilot features")
    return generated


def evaluate(y: np.ndarray, scores: np.ndarray, benign_paths: np.ndarray) -> dict:
    if y.shape != scores.shape or not np.isfinite(scores).all():
        raise ValueError("Invalid score shape or values")
    pred = scores >= THRESHOLD
    tp = int(((y == 1) & pred).sum())
    tn = int(((y == 0) & ~pred).sum())
    fp = int(((y == 0) & pred).sum())
    fn = int(((y == 1) & ~pred).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    n_benign_path = int(benign_paths.sum())
    fp_benign_path = int((benign_paths & pred).sum())
    return {
        "n": int(len(y)), "benign": int((y == 0).sum()), "phish": int((y == 1).sum()),
        "tp": tp, "tn": tn, "fp": fp, "fn": fn,
        "precision": precision, "recall": recall, "fpr": fpr, "f1": f1,
        "roc_auc": float(roc_auc_score(y, scores)),
        "average_precision": float(average_precision_score(y, scores)),
        "benign_with_path": n_benign_path,
        "false_positives_benign_with_path": fp_benign_path,
        "fpr_benign_with_path": fp_benign_path / n_benign_path if n_benign_path else float("nan"),
    }


def main() -> None:
    print("PHISHGUARD AI — PHRESHPHISH CONTROLLED A/B PILOT")
    print("Labels: source-provided, UNVERIFIED. Evaluation is exploratory.\n")
    fit = load_pilot(FIT_PATH)
    holdout = load_pilot(HOLDOUT_PATH)
    original = load_training_data()  # Original TRAIN only, via existing project loader.
    check_isolation(fit, holdout, original)
    print(f"Original TRAIN: {len(original):,} | FIT: {len(fit)} | HOLDOUT: {len(holdout)}")
    print(f"FIT groups: {fit['group_key'].nunique()} | HOLDOUT groups: {holdout['group_key'].nunique()}")
    print("Isolation with original TRAIN, global inventory, and diagnostics: OK")

    configs = build_configurations()
    feature_sets = {variant: list(configs[key]) for variant, key in FEATURE_VARIANTS.items()}
    parameters = load_best_parameters()["extended_v2"]
    required = set().union(*map(set, feature_sets.values()))
    if required - set(original.columns):
        raise ValueError(f"Original TRAIN missing features: {sorted(required - set(original.columns))}")
    if not original["label"].isin([0, 1]).all() or original["label"].nunique() != 2:
        raise ValueError("Invalid original binary labels")
    y_old = original["label"].to_numpy(dtype=int)
    y_new = fit["label"].to_numpy(dtype=int)
    y_holdout = holdout["label"].to_numpy(dtype=int)
    benign_paths = (y_holdout == 0) & holdout["has_path"].to_numpy(dtype=bool)
    weights_old = calculate_weights(original, "source_class")
    if weights_old is None or not np.isfinite(weights_old).all() or (weights_old <= 0).any():
        raise ValueError("Invalid original sample weights")
    # Fixed mass relative to ORIGINAL weights, not a row-dependent guess.
    weight_per_new = float(weights_old.sum() * NEW_DATA_WEIGHT_SHARE / len(fit))
    weights_new = np.full(len(fit), weight_per_new, dtype=np.float64)
    new_fit_features = extract_new_features(fit)
    new_holdout_features = extract_new_features(holdout)
    results = []
    comparison = []

    for variant, columns in feature_sets.items():
        print(f"\nTRAINING {variant} ({len(columns)} features)")
        X_old = original[columns].to_numpy(dtype=np.float64)
        X_new = new_fit_features[columns].to_numpy(dtype=np.float64)
        X_held = new_holdout_features[columns].to_numpy(dtype=np.float64)
        if not (np.isfinite(X_old).all() and np.isfinite(X_new).all() and np.isfinite(X_held).all()):
            raise ValueError("Non-finite feature matrix")
        scores = {}
        for arm in ("A_original", "B_enriched"):
            model = create_model(parameters)
            if arm == "A_original":
                model.fit(X_old, y_old, sample_weight=weights_old)
            else:
                model.fit(
                    np.vstack([X_old, X_new]), np.concatenate([y_old, y_new]),
                    sample_weight=np.concatenate([weights_old, weights_new]),
                )
            p = model.predict_proba(X_held)[:, 1]
            scores[arm] = p
            row = {"variant": variant, "arm": arm, "n_features": len(columns),
                   "n_training": len(original) + (len(fit) if arm == "B_enriched" else 0),
                   **evaluate(y_holdout, p, benign_paths)}
            results.append(row)
            print(f" {arm:11} Recall={row['recall']:.3f} FPR={row['fpr']:.3f} "
                  f"F1={row['f1']:.3f} benign-with-path FPR={row['fpr_benign_with_path']:.3f} "
                  f"FP={row['fp']} FN={row['fn']}")
        a, b = scores["A_original"] >= THRESHOLD, scores["B_enriched"] >= THRESHOLD
        am = evaluate(y_holdout, scores["A_original"], benign_paths)
        bm = evaluate(y_holdout, scores["B_enriched"], benign_paths)
        comparison.append({
            "variant": variant,
            "delta_recall_B_minus_A": bm["recall"] - am["recall"],
            "delta_fpr_B_minus_A": bm["fpr"] - am["fpr"],
            "delta_f1_B_minus_A": bm["f1"] - am["f1"],
            "delta_benign_path_fpr_B_minus_A": bm["fpr_benign_with_path"] - am["fpr_benign_with_path"],
            "benign_false_positives_rescued": int(((y_holdout == 0) & a & ~b).sum()),
            "benign_new_false_positives": int(((y_holdout == 0) & ~a & b).sum()),
            "phishing_new_detections": int(((y_holdout == 1) & ~a & b).sum()),
            "phishing_lost_detections": int(((y_holdout == 1) & a & ~b).sum()),
        })

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    metrics_path = REPORT_DIR / "phreshphish_enrichment_metrics.csv"
    deltas_path = REPORT_DIR / "phreshphish_enrichment_deltas.csv"
    manifest_path = REPORT_DIR / "phreshphish_enrichment_manifest.json"
    pd.DataFrame(results).to_csv(metrics_path, index=False)
    pd.DataFrame(comparison).to_csv(deltas_path, index=False)
    manifest_path.write_text(json.dumps({
        "dataset": "PhreshPhish local train-000.parquet, pilot FIT/HOLDOUT only",
        "original_training_rows": len(original),
        "pilot_fit_rows": len(fit), "pilot_holdout_rows": len(holdout),
        "pilot_fit_sha256": sha256_file(FIT_PATH),
        "pilot_holdout_sha256": sha256_file(HOLDOUT_PATH),
        "weighting": "source_class for original; added 2% original weight mass from unverified pilot FIT",
        "pilot_candidate_mass_fraction": NEW_DATA_WEIGHT_SHARE,
        "pilot_sample_weight": weight_per_new,
        "features": {name: columns for name, columns in feature_sets.items()},
        "parameters": parameters, "threshold": THRESHOLD,
        "eval_limitations": "135 source-labeled holdout samples; exploratory, reused for development",
        "models_persisted": False,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nDELTA B minus A (negative FPR is better; positive recall is better):")
    print(pd.DataFrame(comparison).to_string(index=False, float_format=lambda x: f"{x:+.4f}"))
    print("\nAGGREGATE REPORTS (NO URL ROWS):")
    print(metrics_path)
    print(deltas_path)
    print(manifest_path)
    print("\nNo production model, official validation/test, or external service was used.")


if __name__ == "__main__":
    main()
