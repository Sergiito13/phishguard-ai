"""PhishGuard AI V9: exploratory 27/25-feature ensemble, TRAIN-only LOSO.

Hypothesis: removing URL-wide length/entropy proxies may complement the 27-feature
model and reduce cross-source false alarms. Five frozen score blends are assessed
on group-disjoint source folds that have ALREADY been reused in development.

The 3,108 PhreshPhish TRAIN-001 labels remain SOURCE-PROVIDED UNVERIFIED. This
experiment cannot justify model promotion. Neither official validation/test,
PhreshPhish pilot holdout labels, live URLs, network nor model files are used.
Models are ephemeral and reports contain aggregate-only metrics.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ML_DIR = Path(__file__).resolve().parents[1]
REPORT_DIR = ML_DIR / "reports"
PREFIX = "feature_ensemble_v9"
V5_CONTROL_FILE = REPORT_DIR / "phreshphish_train001_v5_weight_sweep_by_source.csv"
SHARE = 0.01
THRESHOLD = 0.50
PATH_SUPPORT = 100

# Frozen weights (27-feature score, 25-feature score): not tuned after seeing V9 output.
ARMS = (
    ("B_27_phresh_1", 1.00, 0.00),
    ("C_25_phresh_1", 0.00, 1.00),
    ("D_blend_27_75_25_25", 0.75, 0.25),
    ("E_blend_27_50_25_50", 0.50, 0.50),
    ("F_blend_27_25_25_75", 0.25, 0.75),
)
FORBIDDEN_COLUMNS = {"url", "urls", "hostname", "domain", "registered_domain", "group_key",
                     "sources", "source_label", "raw_url", "normalized_url", "full_url"}


def validate_arms(arms=ARMS) -> None:
    if tuple(arms) != ARMS:
        raise ValueError("V9 requires exact pre-registered arms")
    for _, w27, w25 in arms:
        if not (np.isfinite(w27) and np.isfinite(w25)) or w27 < 0 or w25 < 0:
            raise ValueError("Invalid ensemble weights")
        if not np.isclose(w27 + w25, 1.0, rtol=0, atol=1e-12):
            raise ValueError("Ensemble weights must sum to 1")


def blended_scores(scores27, scores25, weight27: float) -> np.ndarray:
    """Deterministic convex score average; NOT calibrated risk probabilities."""
    a = np.asarray(scores27, dtype=np.float64)
    b = np.asarray(scores25, dtype=np.float64)
    if a.ndim != 1 or a.size == 0 or a.shape != b.shape:
        raise ValueError("Invalid or misaligned score arrays")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Non-finite score")
    if ((a < 0) | (a > 1)).any() or ((b < 0) | (b > 1)).any():
        raise ValueError("Score outside [0,1]")
    if not isinstance(weight27, (float, int, np.floating)) or not np.isfinite(weight27) or not 0 <= weight27 <= 1:
        raise ValueError("Invalid weight")
    return weight27 * a + (1.0 - weight27) * b


def verify_v5_reference(frame: pd.DataFrame, reference: pd.DataFrame, sources: tuple[str, ...]) -> None:
    """27-feature arm must replay V5's 1% source confusion counts and scores."""
    required = {"share", "source", "tp", "tn", "fp", "fn", "recall", "fpr",
                "f1", "roc_auc", "average_precision"}
    if required - set(reference):
        raise ValueError("Missing V5 control reference columns")
    chosen = reference.loc[np.isclose(reference["share"].astype(float), SHARE)]
    expected_sources = set(sources)
    if len(chosen) != len(sources) or len(set(chosen["source"])) != len(chosen) or set(chosen["source"]) != expected_sources:
        raise ValueError("V5 reference has missing or duplicate source")
    ctrl = frame.loc[frame["arm"].eq(ARMS[0][0])]
    if len(ctrl) != len(sources) or len(set(ctrl["source"])) != len(ctrl) or set(ctrl["source"]) != expected_sources:
        raise ValueError("V9 reference has missing or duplicate source")
    for source in sources:
        now = ctrl.loc[ctrl["source"].eq(source)].iloc[0]
        old = chosen.loc[chosen["source"].eq(source)].iloc[0]
        for key in ("tp", "tn", "fp", "fn"):
            if int(now[key]) != int(old[key]):
                raise ValueError(f"V5 control count drift: {source}/{key}")
        for key in ("recall", "fpr", "f1", "roc_auc", "average_precision"):
            if not np.isclose(float(now[key]), float(old[key]), rtol=1e-10, atol=1e-10):
                raise ValueError(f"V5 control metric drift: {source}/{key}")


def summarize(by_source: pd.DataFrame, sources: tuple[str, ...]) -> pd.DataFrame:
    required = {"arm", "source", "f1", "recall", "fpr", "average_precision", "roc_auc",
                "n_benign_path", "fpr_benign_path"}
    if required - set(by_source):
        raise ValueError("Incomplete result columns")
    if not sources or len(set(sources)) != len(sources):
        raise ValueError("Invalid sources")
    seen = list(zip(by_source["arm"], by_source["source"]))
    expected = {(arm, src) for arm, _, _ in ARMS for src in sources}
    if len(seen) != len(expected) or len(set(seen)) != len(seen) or set(seen) != expected:
        raise ValueError("Incomplete or duplicate V9 source/arm grid")
    result = []
    for arm, w27, w25 in ARMS:
        part = by_source.loc[by_source["arm"].eq(arm)]
        paths = part.loc[part["n_benign_path"].ge(PATH_SUPPORT)]
        result.append({
            "arm": arm, "weight_27": w27, "weight_25": w25,
            "source_folds": int(part["source"].nunique()),
            "macro_f1": float(part["f1"].mean()),
            "macro_recall": float(part["recall"].mean()),
            "macro_fpr": float(part["fpr"].mean()),
            "worst_source_fpr": float(part["fpr"].max()),
            "worst_source_recall": float(part["recall"].min()),
            "macro_average_precision": float(part["average_precision"].mean()),
            "macro_roc_auc": float(part["roc_auc"].mean()),
            "supported_benign_path_sources": int(len(paths)),
            "macro_benign_path_fpr_eligible_only": (
                float(paths["fpr_benign_path"].mean()) if len(paths) else None
            ),
        })
    summary = pd.DataFrame(result)
    reference = summary.iloc[0]
    for name in ("macro_f1", "macro_recall", "macro_fpr", "worst_source_fpr", "worst_source_recall"):
        summary[f"delta_{name}_vs_B"] = summary[name] - float(reference[name])
    # Diagnostic guardrails; not a model-promotion approval.
    summary["passes_exploratory_guardrails"] = (
        summary["delta_macro_f1_vs_B"].ge(-0.005)
        & summary["delta_macro_recall_vs_B"].ge(-0.01)
        & summary["delta_macro_fpr_vs_B"].le(0.0)
        & summary["delta_worst_source_fpr_vs_B"].le(0.01)
        & summary["delta_worst_source_recall_vs_B"].ge(-0.02)
    )
    return summary


def validate_reports(reports: dict[str, pd.DataFrame]) -> None:
    if set(reports) != {"by_source", "paired", "summary"}:
        raise ValueError("Incomplete report set")
    for name, frame in reports.items():
        if frame.empty or frame.columns.duplicated().any():
            raise ValueError(f"Empty or duplicate fields: {name}")
        if FORBIDDEN_COLUMNS & set(frame.columns):
            raise ValueError(f"Unsafe output columns: {name}")
        if frame.astype(str).apply(lambda c: c.str.contains(r"(?i)https?://", regex=True)).any().any():
            raise ValueError(f"Output contains URLs: {name}")


def write_reports(reports: dict[str, pd.DataFrame], manifest: dict, directory: Path,
                  protected: set[Path]) -> dict[str, Path]:
    validate_reports(reports)
    if not (manifest.get("reads_official_validation_test") is False
            and manifest.get("reads_pilot_holdout_labels") is False
            and manifest.get("uses_unverified_phreshphish_labels") is True
            and manifest.get("models_persisted") is False
            and manifest.get("network_requests") is False
            and manifest.get("production_modified") is False):
        raise ValueError("Unsafe model provenance manifest")
    output = {key: directory / f"{PREFIX}_{key}.csv" for key in reports}
    output["manifest"] = directory / f"{PREFIX}_manifest.json"
    blocked = {Path(p).resolve() for p in protected}
    if any(p.resolve() in blocked for p in output.values()) or len(set(p.resolve() for p in output.values())) != 4:
        raise ValueError("Output would overwrite protected input")
    directory.mkdir(parents=True, exist_ok=True)
    for name, frame in reports.items():
        frame.to_csv(output[name], index=False)
    output["manifest"].write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return output


def run() -> None:
    # Only existing repo TRAIN loaders. Avoid TEST even as an inspection input.
    from evaluate_optimized_models import load_best_parameters
    from experiment_hyperparameters import create_model, create_source_folds, load_training_data
    from experiment_path_feature_ablation import build_configurations
    from experiment_phreshphish_cross_source import assert_fit_isolation
    from experiment_phreshphish_enrichment import (INVENTORY_PATH, RESERVED_GROUPS,
                                                  evaluate, extract_new_features, sha256_file)
    from experiment_phreshphish_train001_cross_source import (CANDIDATE_PATH,
                                                             load_checked_candidates)
    from experiment_phreshphish_train001_weight_sweep_v5 import (paired_deltas, weights_for_share)
    from experiment_source_bias_mitigation import calculate_weights
    from experiment_training_strategies import SOURCES, belongs_to_source, verify_group_isolation
    from experiment_model_improvements_v8 import benign_strata

    validate_arms()
    if not INVENTORY_PATH.is_file() or not V5_CONTROL_FILE.is_file():
        raise FileNotFoundError("Missing training group inventory or V5 control")
    print("PHISHGUARD AI — V9 27/25 FEATURE ENSEMBLE, TRAIN-ONLY LOSO")
    print("Unverified candidate labels; reused development folds; exploratory only.")
    print("Two HGB fits per source; five frozen score blends; TEST/validation unopened.\n")

    candidates, audit = load_checked_candidates()
    original = load_training_data()
    inventory = pd.read_csv(INVENTORY_PATH, usecols=["group_key"], dtype=str, keep_default_na=False)
    assert_fit_isolation(candidates, original, inventory)
    if set(candidates["group_key"]) & RESERVED_GROUPS:
        raise ValueError("Candidates overlap reserved diagnostic groups")
    configs = build_configurations()
    features27 = list(configs["without_direct_path"])
    features25 = list(configs["without_direct_path_and_url_proxies"])
    if (len(features27) != 27 or len(features25) != 25 or
            len(set(features27)) != 27 or len(set(features25)) != 25 or
            not set(features25).issubset(features27)):
        raise ValueError("Unexpected frozen 27/25 feature definitions")
    needed = set(features27)
    generated = extract_new_features(candidates)
    if needed - set(original.columns) or needed - set(generated.columns):
        raise ValueError("Required 27-feature data is missing")
    cand_X = {27: generated[features27].to_numpy(dtype=np.float64),
              25: generated[features25].to_numpy(dtype=np.float64)}
    for values in cand_X.values():
        if not np.isfinite(values).all():
            raise ValueError("Non-finite candidate features")
    cand_y = candidates["label"].to_numpy(dtype=int)
    if set(cand_y) != {0, 1}:
        raise ValueError("Both candidate labels are required")

    params = load_best_parameters()["extended_v2"]
    folds = create_source_folds(original)
    sources = tuple(SOURCES)
    if len(folds) != len(sources) or {fold["source"] for fold in folds} != set(sources):
        raise ValueError("Unexpected source folds")
    rows: list[dict] = []
    pairs: list[dict] = []
    for fold in folds:
        source = fold["source"]
        fit = original.iloc[fold["training_indices"]]
        held = original.iloc[fold["validation_indices"]]
        verify_group_isolation(fit, held)
        if belongs_to_source(fit, source).any():
            raise ValueError("Training fold contains held-out source")
        if set(candidates["group_key"]) & set(held["group_key"]):
            raise ValueError("Candidate/held-out domain overlap")
        y_fit = fit["label"].to_numpy(dtype=int)
        y_held = held["label"].to_numpy(dtype=int)
        if set(y_fit) != {0, 1} or set(y_held) != {0, 1}:
            raise ValueError("Missing binary label class")
        original_weights = calculate_weights(fit, "source_class")
        if original_weights is None:
            raise ValueError("No source/class sample weights")
        extra_weights = weights_for_share(original_weights, len(candidates), SHARE)
        if not np.isclose(extra_weights.sum(), SHARE * original_weights.sum(), rtol=1e-12):
            raise ValueError("Wrong candidate weight mass")
        fit_y = np.concatenate((y_fit, cand_y))
        fit_weights = np.concatenate((original_weights, extra_weights))
        scores: dict[int, np.ndarray] = {}
        print(f"\n{source}: held-out={len(held):,}")
        for n_features, columns in ((27, features27), (25, features25)):
            X_fit = fit[columns].to_numpy(dtype=np.float64)
            X_held = held[columns].to_numpy(dtype=np.float64)
            if not np.isfinite(X_fit).all() or not np.isfinite(X_held).all():
                raise ValueError("Non-finite TRAIN fold features")
            model = create_model(params)
            model.fit(np.vstack((X_fit, cand_X[n_features])), fit_y, sample_weight=fit_weights)
            scores[n_features] = np.asarray(model.predict_proba(X_held)[:, 1], dtype=np.float64)
        path = held["v2_path_length"].to_numpy(dtype=np.float64)
        query = held["v2_query_length"].to_numpy(dtype=np.float64)
        reference = scores[27]
        for arm, weight27, weight25 in ARMS:
            probability_like_score = blended_scores(scores[27], scores[25], weight27)
            path_selection = (y_held == 0) & (path > 0)
            metrics = evaluate(y_held, probability_like_score, path_selection)
            strata = benign_strata(y_held, probability_like_score, path, query, THRESHOLD)
            rows.append({"arm": arm, "source": source, "training_original_rows": int(len(fit)),
                         "training_candidate_rows": int(len(candidates)),
                         "features_27_weight": weight27, "features_25_weight": weight25,
                         **metrics, **strata})
            paired = paired_deltas(y_held, reference, probability_like_score, THRESHOLD)
            baseline_disagree = np.mean((reference >= THRESHOLD) != (probability_like_score >= THRESHOLD))
            pairs.append({"arm": arm, "source": source, "decision_disagreement_fraction": float(baseline_disagree),
                          **paired})
            print(f"  {arm:<25s} FPR={metrics['fpr']:.4f} recall={metrics['recall']:.4f} F1={metrics['f1']:.4f}")

    by_source = pd.DataFrame(rows)
    paired = pd.DataFrame(pairs)
    summary = summarize(by_source, sources)
    control = pd.read_csv(V5_CONTROL_FILE)
    verify_v5_reference(by_source, control, sources)
    print("\nV5 1% CONTROL REPLAY: PASSED")
    manifest = {
        "kind": "phishguard_train_only_feature_ensemble_v9",
        "hypothesis": "27/25 feature predictions may have complementary cross-source errors",
        "original_training_rows": int(len(original)),
        "unverified_candidate_rows": int(len(candidates)),
        "unverified_candidate_groups": int(candidates["group_key"].nunique()),
        "candidate_label_provenance": "source_provided_unverified",
        "candidate_sha256": sha256_file(CANDIDATE_PATH),
        "candidate_source_sha256": audit["input_sha256"],
        "v5_reference_sha256": sha256_file(V5_CONTROL_FILE),
        "features_27": features27, "features_25": features25,
        "hyperparameters": params, "source_folds": list(sources),
        "candidate_weight_share": SHARE, "fixed_threshold": THRESHOLD,
        "arms_frozen": [{"name": a, "weight_27": w27, "weight_25": w25} for a, w27, w25 in ARMS],
        "probabilities_calibrated": False,
        "v5_control_replayed": True,
        "reads_official_validation_test": False,
        "reads_pilot_holdout_labels": False,
        "uses_unverified_phreshphish_labels": True,
        "models_persisted": False,
        "network_requests": False,
        "production_modified": False,
        "independent_evidence": False,
        "limitations": "Repeated source folds and unverified labels; blends are not calibrated probabilities. Do not select or deploy based on this study.",
    }
    reports = {"by_source": by_source, "paired": paired, "summary": summary}
    protected = {INVENTORY_PATH, CANDIDATE_PATH, V5_CONTROL_FILE,
                 ML_DIR / "data" / "splits" / "train.csv",
                 ML_DIR / "data" / "splits" / "validation.csv",
                 ML_DIR / "data" / "splits" / "test.csv",
                 ML_DIR / "data" / "splits" / "v2" / "train.csv",
                 ML_DIR / "data" / "splits" / "v2" / "validation.csv",
                 ML_DIR / "models" / "hgb_baseline.joblib"}
    saved = write_reports(reports, manifest, REPORT_DIR, protected)
    print("\nMACRO SUMMARY (exploratory, no automatic winner):")
    print(summary[["arm", "macro_f1", "macro_recall", "macro_fpr", "worst_source_fpr",
                   "worst_source_recall", "passes_exploratory_guardrails"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nSaved reports:")
    for path in saved.values():
        print(" ", path)
    print("TEST and validation untouched. No model artifact created. No network used.")


if __name__ == "__main__":
    run()
