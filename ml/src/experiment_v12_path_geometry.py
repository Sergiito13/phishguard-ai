"""PhishGuard V12: ONE predeclared path-geometry intervention on labeled TRAIN.

A: frozen V8-style 27-feature (without_direct_path) HGB reference.
B: same 27 columns, plus three bounded, relative path-geometry features.

Both arms: same TRAIN-only four source-held-out domain-isolated folds,
source_class weights, optimized V2 parameters, 0.50 threshold.
No external candidate labels, official VALIDATION/TEST, network, model writes,
or individual URLs in reports. This is exploratory repeated-source research,
NOT an independent production-validation result.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ML = Path(__file__).resolve().parents[1]
REPORTS = ML / "reports"
PREFIX = "v12_path_geometry"
THRESHOLD = 0.50
MIN_BENIGN_PATH = 100
EXTRA = (
    "v12_path_share",
    "v12_depth_density",
    "v12_path_vs_host",
)
ARMS = ("control_27", "path_geometry_30")
SOURCES = ("legitphish", "phiusiil", "phishbd", "url_phish")
# All gates frozen before running this experiment. Lower FPR is better;
# higher recall/F1 is better. These are exploratory criteria, not a p-value.
GATES = {
    "url_phish_path_fpr_reduction_min": 0.03,
    "macro_fpr_reduction_min": 0.01,
    "macro_path_fpr_reduction_min": 0.03,
    "macro_recall_loss_max": 0.005,
    "worst_source_recall_loss_max": 0.015,
    "worst_source_fpr_increase_max": 0.015,
    "macro_f1_loss_max": 0.005,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def derive_path_geometry(frame: pd.DataFrame) -> pd.DataFrame:
    """Only deterministic numeric features; no labels or source identities used."""
    required = ("v2_path_length", "v2_path_depth", "v2_hostname_length", "v2_url_length")
    if not set(required).issubset(frame):
        raise ValueError(f"Missing V2 base features: {sorted(set(required) - set(frame))}")
    values = frame[list(required)].to_numpy(dtype=np.float64)
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid V2 input values")
    path, depth, host, full = (values[:, i] for i in range(4))
    if (path > full).any() or (host > full).any():
        raise ValueError("Inconsistent URL / path / hostname lengths")
    out = frame.copy()
    out[EXTRA[0]] = path / (full + 1.0)
    out[EXTRA[1]] = depth / (path + 1.0)
    out[EXTRA[2]] = path / (path + host + 1.0)
    derived = out[list(EXTRA)].to_numpy(dtype=np.float64)
    if not np.isfinite(derived).all() or (derived < 0).any() or (derived > 1).any():
        raise ValueError("Invalid derived path geometry features")
    return out


def compare_metrics(by_source: pd.DataFrame, by_path: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Two-arm macro evaluation and preregistered guardrail decision."""
    required = {"arm", "source", "f1", "recall", "fpr"}
    if not required.issubset(by_source) or by_source.duplicated(["arm", "source"]).any():
        raise ValueError("Missing or duplicate source evaluation rows")
    expected = {(arm, source) for arm in ARMS for source in SOURCES}
    if set(zip(by_source.arm, by_source.source)) != expected:
        raise ValueError("Incomplete source folds")
    if (by_source[["f1", "recall", "fpr"]].isna().any().any()
            or not by_source[["f1", "recall", "fpr"]].apply(lambda s: s.between(0, 1).all()).all()):
        raise ValueError("Invalid source metric")

    pr = by_path.loc[
        (by_path["label"] == 0) &
        (by_path["path_group"] == "nonempty") &
        (by_path["samples"] >= MIN_BENIGN_PATH)
    ].copy()
    if pr.duplicated(["configuration", "evaluation_source"]).any():
        raise ValueError("Duplicate path rows")
    eligible = set(pr.loc[pr.configuration == ARMS[0], "evaluation_source"])
    if eligible != set(pr.loc[pr.configuration == ARMS[1], "evaluation_source"]):
        raise ValueError("Unequal path-support groups")
    if not {"url_phish", "legitphish"}.issubset(eligible):
        raise ValueError("Insufficient benign-with-path support")
    if not pr["metric_value"].between(0, 1).all():
        raise ValueError("Invalid path FPR")
    control_path = pr.loc[pr.configuration == ARMS[0]]
    candidate_path = pr.loc[pr.configuration == ARMS[1]]
    for key in eligible:
        a = control_path.loc[control_path.evaluation_source == key].iloc[0]
        b = candidate_path.loc[candidate_path.evaluation_source == key].iloc[0]
        if a["samples"] != b["samples"]:
            raise ValueError("Unequal path populations")

    summary = []
    for arm in ARMS:
        rows = by_source.loc[by_source.arm == arm]
        paths = pr.loc[pr.configuration == arm]
        url_phish = paths.loc[paths.evaluation_source == "url_phish"].iloc[0]
        summary.append({
            "arm": arm,
            "folds": len(rows),
            "supported_path_sources": len(paths),
            "macro_f1": float(rows.f1.mean()),
            "macro_recall": float(rows.recall.mean()),
            "macro_fpr": float(rows.fpr.mean()),
            "worst_source_recall": float(rows.recall.min()),
            "worst_source_fpr": float(rows.fpr.max()),
            "macro_benign_path_fpr": float(paths.metric_value.mean()),
            "url_phish_benign_path_n": int(url_phish.samples),
            "url_phish_benign_path_fpr": float(url_phish.metric_value),
        })
    result = pd.DataFrame(summary)
    a, b = result.iloc[0], result.iloc[1]
    decisions = {
        "url_phish_path_fpr": a.url_phish_benign_path_fpr - b.url_phish_benign_path_fpr >= GATES["url_phish_path_fpr_reduction_min"],
        "macro_fpr": a.macro_fpr - b.macro_fpr >= GATES["macro_fpr_reduction_min"],
        "macro_path_fpr": a.macro_benign_path_fpr - b.macro_benign_path_fpr >= GATES["macro_path_fpr_reduction_min"],
        "macro_recall": b.macro_recall >= a.macro_recall - GATES["macro_recall_loss_max"],
        "worst_source_recall": b.worst_source_recall >= a.worst_source_recall - GATES["worst_source_recall_loss_max"],
        "worst_source_fpr": b.worst_source_fpr <= a.worst_source_fpr + GATES["worst_source_fpr_increase_max"],
        "macro_f1": b.macro_f1 >= a.macro_f1 - GATES["macro_f1_loss_max"],
    }
    result["delta_macro_f1_vs_control"] = result["macro_f1"] - float(a.macro_f1)
    result["delta_macro_recall_vs_control"] = result["macro_recall"] - float(a.macro_recall)
    result["delta_macro_fpr_vs_control"] = result["macro_fpr"] - float(a.macro_fpr)
    result["delta_url_phish_path_fpr_vs_control"] = result["url_phish_benign_path_fpr"] - float(a.url_phish_benign_path_fpr)
    return result, {
        "passed_all_exploratory_gates": bool(all(decisions.values())),
        "gates": {key: bool(v) for key, v in decisions.items()},
        "eligible_path_sources": sorted(eligible),
    }


def evaluate(frame: pd.DataFrame, params: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    from experiment_hyperparameters import create_model, create_source_folds
    from experiment_path_feature_ablation import build_configurations, binary_metrics, path_group_rows
    from experiment_source_bias_mitigation import calculate_weights
    from experiment_training_strategies import SOURCES as PROJECT_SOURCES, belongs_to_source, verify_group_isolation
    from evaluate_model_candidates import score_model

    if set(PROJECT_SOURCES) != set(SOURCES):
        raise ValueError("Project source list changed")
    cols27 = list(build_configurations()["without_direct_path"])
    if len(cols27) != 27 or len(set(cols27)) != 27 or set(EXTRA) & set(cols27):
        raise ValueError("Unexpected 27-feature reference schema")
    required = set(cols27) | set(EXTRA) | {"label", "sources", "group_key", "v2_path_length", "is_https"}
    if frame.empty or not required.issubset(frame):
        raise ValueError(f"Missing required input columns: {sorted(required - set(frame))}")
    folds = create_source_folds(frame)
    if len(folds) != len(SOURCES) or {f["source"] for f in folds} != set(SOURCES):
        raise ValueError("Invalid source-held-out folds")
    rows = []
    paths = []
    columns = {ARMS[0]: cols27, ARMS[1]: [*cols27, *EXTRA]}
    for fold in folds:
        source = fold["source"]
        fit = frame.iloc[fold["training_indices"]]
        held = frame.iloc[fold["validation_indices"]]
        verify_group_isolation(fit, held)
        if belongs_to_source(fit, source).any():
            raise ValueError("Source leakage")
        y_fit = fit.label.to_numpy(dtype=int)
        y_held = held.label.to_numpy(dtype=int)
        if set(y_fit) != {0, 1} or set(y_held) != {0, 1}:
            raise ValueError("Both labels required per fold")
        weights = calculate_weights(fit, "source_class")
        for arm in ARMS:
            cols = columns[arm]
            x_fit = fit[cols].to_numpy(dtype=np.float64)
            x_held = held[cols].to_numpy(dtype=np.float64)
            if not np.isfinite(x_fit).all() or not np.isfinite(x_held).all():
                raise ValueError("Non-finite model features")
            model = create_model(params)
            model.fit(x_fit, y_fit, sample_weight=weights)
            scores = score_model(model, x_held)
            metrics = binary_metrics(y_held, scores, THRESHOLD)
            rows.append({
                "arm": arm, "source": source, "feature_count": len(cols),
                "fit_n": len(fit), "held_n": len(held),
                "held_benign_with_path": int(((y_held == 0) & (held.v2_path_length.to_numpy(dtype=float) > 0)).sum()),
                **metrics,
            })
            paths.extend(path_group_rows(source, arm, held, scores))
            print(f"{source:<11} {arm:<17} FPR={metrics['fpr']:.4f} Recall={metrics['recall']:.4f} F1={metrics['f1']:.4f}", flush=True)
    source_report = pd.DataFrame(rows)
    path_report = pd.DataFrame(paths)
    summary_report, verdict = compare_metrics(source_report, path_report)
    return source_report, path_report, summary_report, verdict


def write_reports(reports: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame], manifest: dict, base: Path) -> list[Path]:
    files = [Path(str(base) + suffix) for suffix in ("_by_source.csv", "_by_path.csv", "_summary.csv", "_manifest.json")]
    if any(p.exists() or Path(str(p) + ".partial").exists() for p in files):
        raise FileExistsError("Reports exist; refusing overwrite")
    REPORTS.mkdir(parents=True, exist_ok=True)
    partials = [Path(str(p) + ".partial") for p in files]
    prohibited = {"url", "urls", "hostname", "domain", "group_key", "sources", "raw_url"}
    try:
        for frame, partial in zip(reports, partials):
            if frame.empty or set(frame.columns) & prohibited:
                raise ValueError("Invalid or private report schema")
            frame.to_csv(partial, index=False)
        partials[3].write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        for partial, file in zip(partials, files):
            partial.replace(file)
    finally:
        for partial in partials:
            partial.unlink(missing_ok=True)
    return files


def execute():
    from experiment_hyperparameters import load_training_data
    from evaluate_optimized_models import load_best_parameters, BEST_PARAMS_FILE
    from experiment_features_v2 import TRAIN_FILE, V2_TRAIN_FILE
    from experiment_path_feature_ablation import build_configurations

    print("PHISHGUARD V12 — TRAIN-only LABELED PATH-GEOMETRY TEST")
    print("Frozen 27-feature control vs 30-feature path-geometry intervention")
    print("Four source-held-out folds, domain group isolation, source_class weights")
    print("Official VALIDATION and TEST excluded; no new candidate labels; no saved model\n")
    frame = load_training_data()  # Reads original TRAIN and V2 TRAIN ONLY
    transformed = derive_path_geometry(frame)
    params = load_best_parameters()["extended_v2"]
    source, paths, summary, verdict = evaluate(transformed, params)
    if set(source.source) != set(SOURCES):
        raise ValueError("Unrecognized evaluation source")
    print("\n=== MACRO COMPARISON ===")
    print(summary[["arm", "macro_f1", "macro_recall", "macro_fpr", "macro_benign_path_fpr", "url_phish_benign_path_fpr"]].to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("\nExploratory gates:", verdict["gates"])
    print("All gates passed:", verdict["passed_all_exploratory_gates"])
    # Named hashes distinguish the two files named train.csv.
    hashes = {"original_train": sha256_file(TRAIN_FILE), "v2_train": sha256_file(V2_TRAIN_FILE), "optimized_parameters": sha256_file(BEST_PARAMS_FILE)}
    digest = hashlib.sha256(json.dumps({"files": hashes, "features": EXTRA, "gates": GATES}, sort_keys=True).encode()).hexdigest()[:12]
    manifest = {
        "kind": "phishguard_v12_train_only_labeled_path_geometry",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_sha256": hashes,
        "feature_counts": {ARMS[0]: len(build_configurations()["without_direct_path"]), ARMS[1]: len(build_configurations()["without_direct_path"]) + len(EXTRA)},
        "additional_features": list(EXTRA),
        "decision_threshold": THRESHOLD,
        "weights_policy": "source_class",
        "frozen_gate_thresholds": GATES,
        "gate_results": verdict,
        "new_training_samples": 0,
        "uses_only_original_train_and_v2_train": True,
        "reads_official_validation_or_test": False,
        "network_requests": False,
        "models_persisted": False,
        "only_aggregate_reports": True,
        "interpretation": "Exploratory TRAIN-source holdout repeated from prior development, not an independent test. Source-provided existing labels, not independently verified truth. Passing gates does NOT authorize deployment.",
    }
    files = write_reports((source, paths, summary), manifest, REPORTS / f"{PREFIX}_{digest}")
    for p in files:
        print("Aggregate report:", p)
    print("\nNo official VALIDATION/TEST used. No model saved or changed.")


if __name__ == "__main__":
    execute()
