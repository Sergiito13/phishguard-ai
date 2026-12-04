"""PhishGuard AI — PhreshPhish TRAIN-001 exploratory weight sensitivity (V5).

TRAIN-only leave-one-source-out folds, already reused during development.
Compare fixed candidate sample-weight shares 0%, 0.5%, 1%, 2%, and 4% for
V2's 27-feature configuration, with fixed model parameters and threshold.

Candidate labels remain source-provided and unverified. This experiment is NOT
independent model selection or evidence for production deployment. Never reads
official validation/test, pilot holdout labels, network or model artifacts.
Emits aggregate reports only; does not persist predictions, URLs or models.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

WEIGHT_SHARES = (0.0, 0.005, 0.01, 0.02, 0.04)
REPLAY_SHARES = {0.0: "A_original", 0.02: "B_enriched"}
MIN_PATH_BENIGN_FOR_COMPARISON = 100
REPORT_PREFIX = "phreshphish_train001_v5_weight_sweep"

ML_DIR = Path(__file__).resolve().parents[1]
REPORT_DIR = ML_DIR / "reports"
REPLAY_PATH = REPORT_DIR / "phreshphish_train001_cross_source_metrics.csv"


def weights_for_share(old_weights: np.ndarray, candidate_count: int, share: float) -> np.ndarray:
    """Constant weight per candidate; added mass / original mass == share.

    Share is relative to the *unchanged* original fold mass, consistent with V3.
    No renormalization occurs after adding the candidates.
    """
    old = np.asarray(old_weights, dtype=np.float64)
    if old.ndim != 1 or old.size == 0 or not np.isfinite(old).all() or (old <= 0).any():
        raise ValueError("Invalid original fold weights")
    if not isinstance(candidate_count, int) or candidate_count < 1:
        raise ValueError("Candidate count must be positive")
    if share not in WEIGHT_SHARES:
        raise ValueError("Unregistered candidate weight share")
    if share == 0:
        return np.empty(0, dtype=np.float64)
    weights = np.full(candidate_count, float(old.sum() * share / candidate_count))
    if not np.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError("Invalid candidate weights")
    return weights


def summarize_macro(rows: pd.DataFrame, sources: tuple[str, ...]) -> pd.DataFrame:
    """Unweighted source mean; path-FPR excludes underpowered source strata."""
    mandatory = {"share", "source", "f1", "recall", "fpr", "roc_auc",
                 "average_precision", "benign_with_path", "fpr_benign_with_path"}
    if mandatory - set(rows):
        raise ValueError(f"Missing metric fields: {sorted(mandatory - set(rows))}")
    if not sources or len(set(sources)) != len(sources):
        raise ValueError("Invalid source inventory")
    if len(rows) != len(sources) * len(WEIGHT_SHARES):
        raise ValueError("Incomplete result grid")
    expected = {(share, src) for share in WEIGHT_SHARES for src in sources}
    observed = list(zip(rows["share"], rows["source"]))
    if len(set(observed)) != len(observed) or set(observed) != expected:
        raise ValueError("Missing or duplicated source/weight pair")
    output = []
    for share in WEIGHT_SHARES:
        sub = rows.loc[rows["share"].eq(share)]
        eligible_path = sub.loc[sub["benign_with_path"].ge(MIN_PATH_BENIGN_FOR_COMPARISON)]
        output.append({
            "share": share,
            "n_source_folds": int(sub["source"].nunique()),
            "macro_f1": float(sub["f1"].mean()),
            "macro_recall": float(sub["recall"].mean()),
            "macro_fpr": float(sub["fpr"].mean()),
            "macro_roc_auc": float(sub["roc_auc"].mean()),
            "macro_average_precision": float(sub["average_precision"].mean()),
            "worst_source_fpr": float(sub["fpr"].max()),
            "worst_source_recall": float(sub["recall"].min()),
            "macro_path_fpr_eligible_only": (
                float(eligible_path["fpr_benign_with_path"].mean())
                if len(eligible_path) else None
            ),
            "path_source_folds_eligible": len(eligible_path),
        })
    out = pd.DataFrame(output)
    baseline = out.iloc[0]
    for m in ("macro_f1", "macro_recall", "macro_fpr", "macro_average_precision",
              "worst_source_fpr", "worst_source_recall"):
        out[f"delta_{m}_vs_0"] = out[m] - baseline[m]
    return out


def paired_deltas(y: np.ndarray, baseline_scores: np.ndarray, candidate_scores: np.ndarray,
                  threshold: float) -> dict:
    """Row-matched changes on the same held-out fold; no predictions exported."""
    y = np.asarray(y, dtype=np.int64)
    a = np.asarray(baseline_scores, dtype=np.float64)
    b = np.asarray(candidate_scores, dtype=np.float64)
    if y.ndim != 1 or a.shape != y.shape or b.shape != y.shape or y.size == 0:
        raise ValueError("Prediction vectors must be nonempty and aligned")
    if not np.isin(y, [0, 1]).all() or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Invalid labels or probabilities")
    if not (0 < threshold < 1) or not (((a >= 0) & (a <= 1)).all() and ((b >= 0) & (b <= 1)).all()):
        raise ValueError("Invalid threshold or probabilities")
    pred_a = a >= threshold
    pred_b = b >= threshold
    benign = y == 0
    malicious = y == 1
    return {
        "benign_false_positives_rescued": int((benign & pred_a & ~pred_b).sum()),
        "benign_new_false_positives": int((benign & ~pred_a & pred_b).sum()),
        "phishing_new_detections": int((malicious & ~pred_a & pred_b).sum()),
        "phishing_lost_detections": int((malicious & pred_a & ~pred_b).sum()),
    }


def check_v3_replay(v5_rows: pd.DataFrame, v3_rows: pd.DataFrame,
                    sources: tuple[str, ...]) -> None:
    """Enforce that 0% and 2% exactly replicate the established V3 pipeline.

    Numeric comparison allows insignificant platform rounding in probability
    metrics. Confusion-matrix counts must match exactly.
    """
    required = {"variant", "source", "arm", "tp", "tn", "fp", "fn",
                "fpr", "recall", "f1", "average_precision", "roc_auc"}
    if required - set(v3_rows):
        raise ValueError("V3 report lacks required replay metrics")
    baseline = v3_rows.loc[v3_rows["variant"].eq("v2_27")]
    if len(baseline) != 2 * len(sources):
        raise ValueError("V3 replay reference has incomplete source coverage")
    for share, arm in REPLAY_SHARES.items():
        for source in sources:
            now = v5_rows.loc[v5_rows["share"].eq(share) & v5_rows["source"].eq(source)]
            before = baseline.loc[baseline["arm"].eq(arm) & baseline["source"].eq(source)]
            if len(now) != 1 or len(before) != 1:
                raise ValueError(f"V3 replay has missing/duplicated rows: {source}, {arm}")
            now, before = now.iloc[0], before.iloc[0]
            for metric in ("tp", "tn", "fp", "fn"):
                if int(now[metric]) != int(before[metric]):
                    raise ValueError(f"V3 replay count mismatch: {source}, {arm}, {metric}")
            for metric in ("fpr", "recall", "f1", "average_precision", "roc_auc"):
                if not np.isclose(float(now[metric]), float(before[metric]), atol=1e-10, rtol=1e-10):
                    raise ValueError(f"V3 replay metric mismatch: {source}, {arm}, {metric}")


def run() -> None:
    # Lazy project imports keep pure V5 analysis helpers unit-testable.
    from evaluate_optimized_models import load_best_parameters
    from experiment_hyperparameters import create_model, create_source_folds, load_training_data
    from experiment_path_feature_ablation import build_configurations
    from experiment_phreshphish_cross_source import assert_fit_isolation
    from experiment_phreshphish_enrichment import (INVENTORY_PATH, RESERVED_GROUPS,
                                                  THRESHOLD, evaluate, extract_new_features,
                                                  sha256_file)
    from experiment_phreshphish_train001_cross_source import (
        CANDIDATE_PATH, load_checked_candidates, summarize_class_path_bias,
    )
    from experiment_source_bias_mitigation import calculate_weights
    from experiment_training_strategies import SOURCES, verify_group_isolation

    print("PHISHGUARD AI — TRAIN-001 V5 WEIGHT SENSITIVITY (EXPLORATORY)")
    print("Fixed 27 features; candidate mass 0%, 0.5%, 1%, 2%, 4% of original fold weights.")
    print("Reused TRAIN source folds; unverified source labels; NOT final model selection.\n")

    candidates, audit = load_checked_candidates()  # V3 source-hash, label and group audit.
    original = load_training_data()                # TRAIN only; official validation/test unopened.
    if not INVENTORY_PATH.is_file() or not REPLAY_PATH.is_file():
        raise FileNotFoundError("Missing required group inventory or V3 replay report")
    inventory = pd.read_csv(INVENTORY_PATH, usecols=["group_key"], dtype=str, keep_default_na=False)
    assert_fit_isolation(candidates, original, inventory)
    if set(candidates["group_key"]) & RESERVED_GROUPS:
        raise ValueError("Candidate groups overlap reserved diagnostics")

    source_names = tuple(SOURCES)
    folds = create_source_folds(original)
    if len(folds) != len(source_names) or {fold["source"] for fold in folds} != set(source_names):
        raise ValueError("Incomplete original source folds")

    columns = list(build_configurations()["without_direct_path"])
    if len(columns) != 27:
        raise ValueError("V5 requires exactly the frozen 27-feature configuration")
    candidate_features = extract_new_features(candidates)
    if (set(columns) - set(original.columns)) or (set(columns) - set(candidate_features.columns)):
        raise ValueError("Missing V2-27 features")
    candidate_X = candidate_features[columns].to_numpy(dtype=np.float64)
    if not np.isfinite(candidate_X).all():
        raise ValueError("Invalid candidate feature matrix")
    candidate_y = candidates["label"].to_numpy(dtype=np.int64)
    parameters = load_best_parameters()["extended_v2"]
    rows: list[dict] = []
    deltas: list[dict] = []

    for fold in folds:
        source = fold["source"]
        train = original.iloc[fold["training_indices"]]
        held = original.iloc[fold["validation_indices"]]
        verify_group_isolation(train, held)
        if set(candidates["group_key"]) & set(held["group_key"]):
            raise ValueError("Candidate group overlaps held-out fold")
        X_old = train[columns].to_numpy(dtype=np.float64)
        X_held = held[columns].to_numpy(dtype=np.float64)
        if not (np.isfinite(X_old).all() and np.isfinite(X_held).all()):
            raise ValueError("Non-finite training/held-out features")
        y_old = train["label"].to_numpy(dtype=int)
        y_held = held["label"].to_numpy(dtype=int)
        if set(y_old) != {0, 1} or set(y_held) != {0, 1}:
            raise ValueError("Missing a binary class in a source fold")
        old_weights = calculate_weights(train, "source_class")
        if old_weights is None:
            raise ValueError("Missing original source/class weights")
        old_weights = np.asarray(old_weights, dtype=np.float64)
        weights_for_share(old_weights, len(candidates), 0.005)  # Fail fast before fitting.
        benign_with_path = (y_held == 0) & (held["v2_path_length"].to_numpy(dtype=float) > 0)
        baseline_scores = None
        baseline_metrics = None
        print(f"\n{source} (held-out n={len(held):,}; benign-path n={benign_with_path.sum():,})")

        for share in WEIGHT_SHARES:
            model = create_model(parameters)
            if share == 0:
                model.fit(X_old, y_old, sample_weight=old_weights)
            else:
                new_weights = weights_for_share(old_weights, len(candidates), share)
                model.fit(np.vstack([X_old, candidate_X]),
                          np.concatenate([y_old, candidate_y]),
                          sample_weight=np.concatenate([old_weights, new_weights]))
            probabilities = model.predict_proba(X_held)[:, 1]
            scores = np.asarray(probabilities, dtype=np.float64)
            metrics = evaluate(y_held, scores, benign_with_path)
            rows.append({"share": share, "source": source,
                         "n_features": 27, "n_training": len(train) + (len(candidates) if share else 0),
                         "candidate_rows": len(candidates) if share else 0,
                         "benign_path_support": "observed" if benign_with_path.sum() >= MIN_PATH_BENIGN_FOR_COMPARISON else "sparse_or_absent",
                         **metrics})
            if share == 0:
                baseline_scores = scores
                baseline_metrics = metrics
            assert baseline_scores is not None and baseline_metrics is not None
            deltas.append({
                "share": share, "source": source,
                "delta_recall_vs_0": metrics["recall"] - baseline_metrics["recall"],
                "delta_fpr_vs_0": metrics["fpr"] - baseline_metrics["fpr"],
                "delta_f1_vs_0": metrics["f1"] - baseline_metrics["f1"],
                "delta_tp_vs_0": metrics["tp"] - baseline_metrics["tp"],
                "delta_fp_vs_0": metrics["fp"] - baseline_metrics["fp"],
                **paired_deltas(y_held, baseline_scores, scores, THRESHOLD),
            })
            print(" {:>4.1f}%  recall={:.4f} fpr={:.4f} f1={:.4f}  ΔTP={:+d} ΔFP={:+d}".format(
                share * 100, metrics["recall"], metrics["fpr"], metrics["f1"],
                metrics["tp"] - baseline_metrics["tp"],
                metrics["fp"] - baseline_metrics["fp"]))

    results = pd.DataFrame(rows)
    delta_results = pd.DataFrame(deltas)
    macro = summarize_macro(results, source_names)
    previous_v3 = pd.read_csv(REPLAY_PATH)
    check_v3_replay(results, previous_v3, source_names)
    print("\nV3 REPLAY: 0% and 2% reproducible (counts and metrics OK)")

    outputs = {
        "by_source": REPORT_DIR / f"{REPORT_PREFIX}_by_source.csv",
        "deltas": REPORT_DIR / f"{REPORT_PREFIX}_deltas.csv",
        "macro": REPORT_DIR / f"{REPORT_PREFIX}_macro.csv",
        "manifest": REPORT_DIR / f"{REPORT_PREFIX}_manifest.json",
    }
    protected = {INVENTORY_PATH.resolve(), CANDIDATE_PATH.resolve(), REPLAY_PATH.resolve()}
    if any(p.resolve() in protected for p in outputs.values()):
        raise ValueError("Refusing to overwrite inputs")
    # No raw URL/host/group fields in output frames.
    forbidden = {"url", "domain", "hostname", "group_key", "sources", "source_label"}
    for frame in (results, delta_results, macro):
        if forbidden & set(frame.columns) or frame.empty:
            raise ValueError("Invalid sensitive or incomplete report")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    results.to_csv(outputs["by_source"], index=False)
    delta_results.to_csv(outputs["deltas"], index=False)
    macro.to_csv(outputs["macro"], index=False)
    outputs["manifest"].write_text(json.dumps({
        "kind": "exploratory_train001_v5_weight_sensitivity",
        "candidate_rows": len(candidates),
        "candidate_groups": int(candidates["group_key"].nunique()),
        "candidate_sha256": sha256_file(CANDIDATE_PATH),
        "v2_input_sha256": audit["input_sha256"],
        "v3_reference_report_sha256": sha256_file(REPLAY_PATH),
        "v3_replay_passed": True,
        "shares_relative_to_original_training_weight_mass": list(WEIGHT_SHARES),
        "features": columns,
        "hyperparameters": parameters,
        "threshold": THRESHOLD,
        "source_folds": list(source_names),
        "candidate_label_status": "source_provided_unverified",
        "benign_path_candidate_bias": summarize_class_path_bias(candidates),
        "minimum_benign_path_source_support": MIN_PATH_BENIGN_FOR_COMPARISON,
        "model_artifacts_saved": False,
        "reads_official_validation_test": False,
        "reads_pilot_holdout_labels": False,
        "network_requests": False,
        "limitations": "Reused source folds and unverified labels. Sensitivity analysis only. Do not select or deploy a production model based on these results.",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nMACRO SUMMARY (UNWEIGHTED AVERAGE OVER SOURCES)")
    print(macro.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))
    print("\nReports:")
    for p in outputs.values():
        print(p)
    print("No production model, official test/validation, holdout labels or network used.")


if __name__ == "__main__":
    run()
