"""PhishGuard AI V8 — controlled TRAIN-only benign reweighting experiment.

Five predeclared arms, four leave-one-source-out folds, 27 fixed V2 features,
fixed HGB hyperparameters and threshold 0.50. The 0% and 1% controls must replay
V5's published confusion counts and probability metrics before results are saved.

This is EXPLORATORY: folds have been used for prior experiments, and the 3,108
PhreshPhish TRAIN-001 candidate labels are unverified. Only the original TRAIN
split and screened TRAIN-001 candidates are fitted; no official VALIDATION/TEST,
PhreshPhish pilot holdout labels, network or production models are accessed.
No per-URL predictions, groups or hostnames are exported.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

ML_DIR = Path(__file__).resolve().parents[1]
REPORT_DIR = ML_DIR / "reports"
REPORT_PREFIX = "model_improvements_v8"
V5_REFERENCE = REPORT_DIR / "phreshphish_train001_v5_weight_sweep_by_source.csv"
FEATURE_COUNT = 27
MIN_BENIGN_PATH_SUPPORT = 100


@dataclass(frozen=True)
class Arm:
    name: str
    candidate_share: float
    weighting: str
    factor: float


# Frozen *before* running V8. The 1% arm is a V5 control, not a new discovery.
ARMS = (
    Arm("A_original_0", 0.0, "none", 1.0),
    Arm("B_phresh_1", 0.01, "none", 1.0),
    Arm("C_phresh_1_benign_all_1p25", 0.01, "benign_all", 1.25),
    Arm("D_phresh_1_benign_path_1p50", 0.01, "benign_path", 1.50),
    Arm("E_phresh_1_benign_path_2p00", 0.01, "benign_path", 2.00),
)
CONTROLS = {"A_original_0": 0.0, "B_phresh_1": 0.01}
FORBIDDEN_REPORT_COLUMNS = frozenset({
    "url", "urls", "hostname", "domain", "registered_domain", "group_key",
    "sources", "source_label", "raw_url", "normalized_url", "full_url",
})


def validate_arms(arms: tuple[Arm, ...] = ARMS) -> None:
    if len(arms) != 5 or len({a.name for a in arms}) != len(arms):
        raise ValueError("V8 requires five distinct frozen arms")
    if arms[0] != Arm("A_original_0", 0.0, "none", 1.0):
        raise ValueError("Invalid baseline arm")
    if arms[1] != Arm("B_phresh_1", 0.01, "none", 1.0):
        raise ValueError("Invalid 1% control arm")
    for arm in arms:
        if arm.candidate_share not in (0.0, 0.01):
            raise ValueError("Unexpected candidate share")
        if arm.weighting not in ("none", "benign_all", "benign_path"):
            raise ValueError("Unknown weighting policy")
        if not np.isfinite(arm.factor) or arm.factor < 1.0 or arm.factor > 2.0:
            raise ValueError("Invalid benign multiplier")
        if arm.weighting == "none" and arm.factor != 1.0:
            raise ValueError("Unweighted control has a multiplier")


def reweight_original(
    original_weights: np.ndarray,
    labels: np.ndarray,
    path_lengths: np.ndarray,
    policy: str,
    factor: float,
) -> tuple[np.ndarray, int]:
    """Change *original TRAIN* weights, keeping their total mass invariant.

    This isolates the benign reweighting intervention from PhreshPhish's fixed
    1%-of-original-mass intervention. Candidate weights are not reweighted.
    No held-out labels or path flags are consulted for weight calculation.
    """
    old = np.asarray(original_weights, dtype=np.float64)
    y = np.asarray(labels)
    path = np.asarray(path_lengths, dtype=np.float64)
    if old.ndim != 1 or old.size == 0 or y.shape != old.shape or path.shape != old.shape:
        raise ValueError("Misaligned or empty training arrays")
    if not np.isfinite(old).all() or (old <= 0).any():
        raise ValueError("Invalid original sample weights")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("Invalid training labels")
    if not np.isfinite(path).all() or (path < 0).any():
        raise ValueError("Invalid training path lengths")
    if policy not in ("none", "benign_all", "benign_path"):
        raise ValueError("Unknown weighting policy")
    if not np.isfinite(factor) or factor < 1.0 or factor > 2.0:
        raise ValueError("Invalid multiplier")
    if policy == "none":
        if factor != 1.0:
            raise ValueError("Unweighted arm must use multiplier 1.0")
        return old.copy(), 0
    selector = (y == 0) if policy == "benign_all" else ((y == 0) & (path > 0))
    count = int(selector.sum())
    if count == 0:
        raise ValueError(f"No TRAIN examples for {policy}; refusing meaningless intervention")
    adjusted = old.copy()
    adjusted[selector] *= factor
    adjusted *= float(old.sum() / adjusted.sum())
    if not np.isfinite(adjusted).all() or (adjusted <= 0).any():
        raise ValueError("Invalid reweighted sample weights")
    if not np.isclose(adjusted.sum(), old.sum(), rtol=1e-12, atol=1e-10):
        raise ValueError("Original weight mass changed")
    return adjusted, count


def benign_strata(labels: np.ndarray, scores: np.ndarray,
                  path_lengths: np.ndarray, query_lengths: np.ndarray,
                  threshold: float) -> dict:
    """Aggregate FPR by benign URL structure. Strata can overlap."""
    y = np.asarray(labels)
    p = np.asarray(scores, dtype=np.float64)
    path = np.asarray(path_lengths, dtype=np.float64)
    query = np.asarray(query_lengths, dtype=np.float64)
    if y.ndim != 1 or y.size == 0 or any(v.shape != y.shape for v in (p, path, query)):
        raise ValueError("Misaligned held-out score arrays")
    if not np.isin(y, (0, 1)).all() or not (np.isfinite(p).all() and np.isfinite(path).all() and np.isfinite(query).all()):
        raise ValueError("Invalid held-out data")
    if ((p < 0) | (p > 1)).any() or (path < 0).any() or (query < 0).any() or not (0 < threshold < 1):
        raise ValueError("Invalid probabilities, lengths or threshold")
    benign = y == 0
    predicted = p >= threshold
    result: dict[str, int | float | None] = {}
    for label, selection in (
        ("benign_root", benign & (path == 0)),
        ("benign_path", benign & (path > 0)),
        ("benign_query", benign & (query > 0)),
    ):
        n = int(selection.sum())
        fp = int((selection & predicted).sum())
        result[f"n_{label}"] = n
        result[f"fp_{label}"] = fp
        result[f"fpr_{label}"] = fp / n if n else None
    return result


def verify_v5_controls(rows: pd.DataFrame, reference: pd.DataFrame,
                       sources: tuple[str, ...]) -> None:
    """Replay V5 0% and 1% exactly before permitting publication."""
    required = {"share", "source", "tp", "tn", "fp", "fn", "recall", "fpr",
                "f1", "roc_auc", "average_precision"}
    if required - set(reference):
        raise ValueError("Missing V5 reference columns")
    for arm, share in CONTROLS.items():
        for source in sources:
            current = rows.loc[rows["arm"].eq(arm) & rows["source"].eq(source)]
            previous = reference.loc[
                np.isclose(reference["share"].astype(float).to_numpy(), share)
                & reference["source"].eq(source)
            ]
            if len(current) != 1 or len(previous) != 1:
                raise ValueError(f"Missing or duplicated replay rows for {arm}/{source}")
            c, p = current.iloc[0], previous.iloc[0]
            for k in ("tp", "tn", "fp", "fn"):
                if int(c[k]) != int(p[k]):
                    raise ValueError(f"V5 replay count mismatch: {arm}/{source}/{k}")
            for k in ("recall", "fpr", "f1", "roc_auc", "average_precision"):
                if not np.isclose(float(c[k]), float(p[k]), rtol=1e-10, atol=1e-10):
                    raise ValueError(f"V5 replay metric mismatch: {arm}/{source}/{k}")


def summarize(rows: pd.DataFrame, sources: tuple[str, ...]) -> pd.DataFrame:
    """Complete-grid macro scores plus *diagnostic-only* acceptance guards."""
    required = {"arm", "source", "recall", "fpr", "f1", "average_precision", "roc_auc",
                "n_benign_path", "fpr_benign_path"}
    if required - set(rows):
        raise ValueError("Missing V8 metrics")
    if not sources or len(set(sources)) != len(sources):
        raise ValueError("Invalid sources")
    expected = {(a.name, source) for a in ARMS for source in sources}
    observed = list(zip(rows["arm"], rows["source"]))
    if len(observed) != len(expected) or len(set(observed)) != len(observed) or set(observed) != expected:
        raise ValueError("Incomplete or duplicated V8 arm/source grid")
    macro = []
    for arm in ARMS:
        part = rows.loc[rows["arm"].eq(arm.name)]
        supported = part.loc[part["n_benign_path"].ge(MIN_BENIGN_PATH_SUPPORT)]
        macro.append({
            "arm": arm.name,
            "candidate_share": arm.candidate_share,
            "original_benign_weighting": arm.weighting,
            "original_benign_multiplier": arm.factor,
            "source_folds": int(part["source"].nunique()),
            "macro_f1": float(part["f1"].mean()),
            "macro_recall": float(part["recall"].mean()),
            "macro_fpr": float(part["fpr"].mean()),
            "macro_average_precision": float(part["average_precision"].mean()),
            "macro_roc_auc": float(part["roc_auc"].mean()),
            "worst_source_fpr": float(part["fpr"].max()),
            "worst_source_recall": float(part["recall"].min()),
            "benign_path_supported_sources": int(len(supported)),
            "macro_benign_path_fpr_eligible_only": (
                float(supported["fpr_benign_path"].mean()) if len(supported) else None
            ),
        })
    result = pd.DataFrame(macro)
    ctrl = result.loc[result["arm"].eq("B_phresh_1")].iloc[0]
    for k in ("macro_f1", "macro_recall", "macro_fpr", "worst_source_fpr", "worst_source_recall"):
        result[f"delta_{k}_vs_B"] = result[k] - float(ctrl[k])
    result["passes_exploratory_guardrails"] = (
        (result["delta_macro_fpr_vs_B"] <= 0)
        & (result["delta_macro_recall_vs_B"] >= -0.01)
        & (result["delta_worst_source_fpr_vs_B"] <= 0.01)
        & (result["delta_worst_source_recall_vs_B"] >= -0.01)
    )
    return result


def verify_reports(frames: dict[str, pd.DataFrame]) -> None:
    if set(frames) != {"by_source", "paired", "summary"}:
        raise ValueError("Incomplete reports")
    for name, frame in frames.items():
        if frame.empty or frame.columns.duplicated().any():
            raise ValueError(f"Empty or duplicated-column report: {name}")
        if FORBIDDEN_REPORT_COLUMNS & set(frame.columns):
            raise ValueError(f"Sensitive data in {name}")
        if frame.astype(str).apply(lambda col: col.str.contains(r"(?i)https?://", regex=True)).any().any():
            raise ValueError(f"URL-shaped value in {name}")


def write_reports(frames: dict[str, pd.DataFrame], manifest: dict,
                  directory: Path, protected: set[Path]) -> dict[str, Path]:
    verify_reports(frames)
    if not (manifest.get("reads_official_validation_test") is False
            and manifest.get("reads_pilot_holdout_labels") is False
            and manifest.get("models_persisted") is False
            and manifest.get("network_requests") is False
            and manifest.get("candidate_labels_verified") is False):
        raise ValueError("Unsafe V8 manifest claims")
    output = {key: directory / f"{REPORT_PREFIX}_{key}.csv" for key in frames}
    output["manifest"] = directory / f"{REPORT_PREFIX}_manifest.json"
    protected_resolved = {p.resolve() for p in protected}
    if any(p.resolve() in protected_resolved for p in output.values()):
        raise ValueError("Refusing to overwrite an input dataset")
    directory.mkdir(parents=True, exist_ok=True)
    for key, frame in frames.items():
        frame.to_csv(output[key], index=False)
    output["manifest"].write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return output


def run() -> None:
    # Project dependencies are intentionally lazy: pure helpers stay unit-testable.
    from evaluate_optimized_models import load_best_parameters
    from experiment_hyperparameters import create_model, create_source_folds, load_training_data
    from experiment_path_feature_ablation import build_configurations
    from experiment_phreshphish_cross_source import assert_fit_isolation
    from experiment_phreshphish_enrichment import (INVENTORY_PATH, RESERVED_GROUPS,
                                                  THRESHOLD, evaluate, extract_new_features,
                                                  sha256_file)
    from experiment_phreshphish_train001_cross_source import (CANDIDATE_PATH,
                                                             load_checked_candidates,
                                                             summarize_class_path_bias)
    from experiment_phreshphish_train001_weight_sweep_v5 import (paired_deltas,
                                                                 weights_for_share)
    from experiment_source_bias_mitigation import calculate_weights
    from experiment_training_strategies import SOURCES, belongs_to_source, verify_group_isolation

    validate_arms()
    if not V5_REFERENCE.is_file() or not INVENTORY_PATH.is_file():
        raise FileNotFoundError("Missing V5 reference report or domain-group inventory")
    print("PHISHGUARD AI — V8 BENIGN REWEIGHTING / FALSE POSITIVE MITIGATION")
    print("EXPLORATORY TRAIN-only LOSO; 27 frozen features; 0.50 threshold; no production changes.")
    print("Control arms must replay V5 0%/1%. Unverified PhreshPhish TRAIN-001 labels.\n")

    candidates, audit = load_checked_candidates()
    original = load_training_data()
    inventory = pd.read_csv(INVENTORY_PATH, usecols=["group_key"], dtype=str, keep_default_na=False)
    assert_fit_isolation(candidates, original, inventory)
    if set(candidates["group_key"]) & RESERVED_GROUPS:
        raise ValueError("Candidate groups overlap reserved diagnostics")
    columns = list(build_configurations()["without_direct_path"])
    if len(columns) != FEATURE_COUNT or len(set(columns)) != FEATURE_COUNT:
        raise ValueError("Unexpected V8 27-feature schema")
    candidate_features = extract_new_features(candidates)
    if set(columns) - set(original.columns) or set(columns) - set(candidate_features.columns):
        raise ValueError("Missing model features")
    X_candidates = candidate_features[columns].to_numpy(dtype=np.float64)
    if not np.isfinite(X_candidates).all():
        raise ValueError("Non-finite candidate features")
    y_candidates = candidates["label"].to_numpy(dtype=int)
    if set(y_candidates) != {0, 1}:
        raise ValueError("Invalid candidate labels")
    parameters = load_best_parameters()["extended_v2"]
    folds = create_source_folds(original)
    source_names = tuple(SOURCES)
    if len(folds) != len(source_names) or {f["source"] for f in folds} != set(source_names):
        raise ValueError("Unexpected original TRAIN LOSO folds")
    by_source: list[dict] = []
    deltas: list[dict] = []
    for fold in folds:
        source = fold["source"]
        fit = original.iloc[fold["training_indices"]]
        held = original.iloc[fold["validation_indices"]]
        verify_group_isolation(fit, held)
        if belongs_to_source(fit, source).any():
            raise ValueError(f"Source leakage in {source}")
        if set(candidates["group_key"]) & set(held["group_key"]):
            raise ValueError(f"Candidate/group leakage in {source}")
        y_fit = fit["label"].to_numpy(dtype=int)
        y_held = held["label"].to_numpy(dtype=int)
        if set(y_fit) != {0, 1} or set(y_held) != {0, 1}:
            raise ValueError(f"Both classes required: {source}")
        path_fit = fit["v2_path_length"].to_numpy(dtype=float)
        path_held = held["v2_path_length"].to_numpy(dtype=float)
        query_held = held["v2_query_length"].to_numpy(dtype=float)
        X_fit = fit[columns].to_numpy(dtype=np.float64)
        X_held = held[columns].to_numpy(dtype=np.float64)
        if not np.isfinite(X_fit).all() or not np.isfinite(X_held).all():
            raise ValueError("Non-finite original TRAIN feature values")
        base_weights = calculate_weights(fit, "source_class")
        if base_weights is None:
            raise ValueError("Missing source/class base weights")
        base_weights = np.asarray(base_weights, dtype=float)
        new_weights = weights_for_share(base_weights, len(candidates), 0.01)
        expected_mass = 0.01 * base_weights.sum()
        if not np.isclose(new_weights.sum(), expected_mass, rtol=1e-12):
            raise ValueError("Candidate mass is not fixed at 1%")
        benign_with_path = (y_held == 0) & (path_held > 0)
        print(f"\n{source}: held-out={len(held):,}; benign paths held-out={int(benign_with_path.sum()):,}")
        baseline_scores: np.ndarray | None = None
        for arm in ARMS:
            fit_weights, boosted_n = reweight_original(
                base_weights, y_fit, path_fit, arm.weighting, arm.factor,
            )
            if not np.isclose(fit_weights.sum(), base_weights.sum(), rtol=1e-12):
                raise ValueError("Original training mass drift")
            model = create_model(parameters)
            if arm.candidate_share == 0.0:
                model.fit(X_fit, y_fit, sample_weight=fit_weights)
            else:
                model.fit(np.vstack([X_fit, X_candidates]),
                          np.concatenate([y_fit, y_candidates]),
                          sample_weight=np.concatenate([fit_weights, new_weights]))
            scores = np.asarray(model.predict_proba(X_held)[:, 1], dtype=np.float64)
            metrics = evaluate(y_held, scores, benign_with_path)
            strata = benign_strata(y_held, scores, path_held, query_held, THRESHOLD)
            by_source.append({
                "arm": arm.name, "source": source, "training_original_rows": len(fit),
                "training_candidate_rows": len(candidates) if arm.candidate_share else 0,
                "original_benign_path_rows": int(((y_fit == 0) & (path_fit > 0)).sum()),
                "boosted_original_rows": boosted_n, "features": FEATURE_COUNT,
                "candidate_share": arm.candidate_share,
                "original_benign_weighting": arm.weighting,
                "original_benign_multiplier": arm.factor,
                **metrics, **strata,
            })
            if arm.name == ARMS[0].name:
                baseline_scores = scores
            assert baseline_scores is not None
            change = paired_deltas(y_held, baseline_scores, scores, THRESHOLD)
            deltas.append({"arm": arm.name, "source": source, **change})
            print(" {:35s} recall={:.4f} fpr={:.4f} f1={:.4f} | original benign boosted={:,}".format(
                arm.name, metrics["recall"], metrics["fpr"], metrics["f1"], boosted_n,
            ))

    rows = pd.DataFrame(by_source)
    paired = pd.DataFrame(deltas)
    macro = summarize(rows, source_names)
    v5_rows = pd.read_csv(V5_REFERENCE)
    verify_v5_controls(rows, v5_rows, source_names)
    print("\nV5 CONTROL REPLAY: 0% AND 1% match V5 counts and metrics")
    frames = {"by_source": rows, "paired": paired, "summary": macro}
    manifest = {
        "kind": "phishguard_v8_train_only_benign_reweighting_exploration",
        "baseline_reference": V5_REFERENCE.name,
        "baseline_reference_sha256": sha256_file(V5_REFERENCE),
        "candidate_input_sha256": sha256_file(CANDIDATE_PATH),
        "source_input_sha256": audit["input_sha256"],
        "n_original_training_rows": int(len(original)),
        "n_unverified_candidate_rows": int(len(candidates)),
        "n_unverified_candidate_groups": int(candidates["group_key"].nunique()),
        "candidate_label_provenance": "source_provided_unverified",
        "candidate_labels_verified": False,
        "candidate_class_path_bias": summarize_class_path_bias(candidates),
        "feature_names": columns,
        "feature_count": FEATURE_COUNT,
        "hyperparameters": parameters,
        "fixed_threshold": THRESHOLD,
        "folds": list(source_names),
        "interventions": [vars(a) for a in ARMS],
        "candidate_share_denominator": "original TRAIN fold weight mass (pre-benign-reweight)",
        "original_training_mass_normalized_to_baseline": True,
        "benign_path_fpr_support_floor": MIN_BENIGN_PATH_SUPPORT,
        "v5_0pct_1pct_replay_passed": True,
        "reads_official_validation_test": False,
        "reads_pilot_holdout_labels": False,
        "models_persisted": False,
        "network_requests": False,
        "no_auto_model_promotion": True,
        "limitations": (
            "Repeated TRAIN-held-out source folds are exploratory, not independent. "
            "PhreshPhish labels unverified; benign-with-path training support is sparse "
            "when URL_PHISH is held out. Guardrails are exploratory and do not "
            "authorize deployment. TEST is reserved."
        ),
    }
    protected = {INVENTORY_PATH, CANDIDATE_PATH, V5_REFERENCE,
                 ML_DIR / "data" / "splits" / "train.csv",
                 ML_DIR / "data" / "splits" / "validation.csv",
                 ML_DIR / "data" / "splits" / "test.csv",
                 ML_DIR / "data" / "splits" / "v2" / "train.csv",
                 ML_DIR / "data" / "splits" / "v2" / "validation.csv"}
    files = write_reports(frames, manifest, REPORT_DIR, protected)
    print("\nEXPLORATORY MACRO SUMMARY (no automatic winner):")
    print(macro.to_string(index=False, float_format=lambda x: f"{x:+.4f}"))
    print("\nReport files:")
    for file in files.values():
        print(file)
    print("TEST and official validation untouched. No model artifact created. No network used.")


if __name__ == "__main__":
    run()
