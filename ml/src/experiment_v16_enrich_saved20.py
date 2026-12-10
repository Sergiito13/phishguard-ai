"""PhishGuard V16: ONE frozen 20-feature A/B enrichment experiment.

Question: can V13's source-claimed 15k path examples improve the ACTUAL 20-feature
HGB model without the severe cross-source recall drop of experimental 27-feature
models? This is not a new feature search or a deployment approval.

A: saved original 20-feature model, with strict reproduction of its training recipe.
B: same HGB hyperparameters and original TRAIN, plus frozen V13 candidates with
   exactly 1% of the original sample-weight mass.

Evaluates on historically-used VALIDATION and separately screens six UNLABELED
first-party cohorts. Never reads TEST or contacts target URLs. Saves ONLY a new
ignored experimental .joblib; never replaces hgb_baseline.joblib or changes API.
Only aggregate reports without URLs are written to ml/reports.

Run: python -u ml/src/experiment_v16_enrich_saved20.py --run
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ML = Path(__file__).resolve().parents[1]
REPORTS = ML / "reports"
MODELS = ML / "models"
PREFIX = "v16_saved20_path_enrichment"
ARMS = ("saved_20", "enriched_20")
SOURCES = ("legitphish", "phiusiil", "phishbd", "url_phish")
WEIGHT_SHARE = 0.01
THRESHOLD = 0.5
MIN_BENIGN_PATH = 100
EXPECTED_CANDIDATES = 15_000
# Frozen before running V16. Old VALIDATION has been used repeatedly.
MIN_PATH_FPR_IMPROVEMENT = 0.015
MAX_MACRO_RECALL_LOSS = 0.003
MAX_WORST_RECALL_LOSS = 0.010
MAX_MACRO_F1_LOSS = 0.003
MAX_MACRO_FPR_INCREASE = 0.002
MAX_WORST_FPR_INCREASE = 0.010
MAX_REPLAY_SCORE_ERROR = 1e-7


def verify_features(frame: pd.DataFrame, columns: list[str], title: str) -> None:
    if frame.empty or frame.columns.duplicated().any():
        raise ValueError(f"{title}: empty data or duplicate columns")
    if set(columns) - set(frame) or {"group_key", "sources", "label"} - set(frame):
        raise ValueError(f"{title}: missing required columns")
    if frame["group_key"].isna().any() or frame["group_key"].astype(str).eq("").any():
        raise ValueError(f"{title}: invalid domain groups")
    if frame["sources"].isna().any() or frame["sources"].astype(str).eq("").any():
        raise ValueError(f"{title}: invalid source memberships")
    if set(frame["label"].unique()) != {0, 1}:
        raise ValueError(f"{title}: both binary labels required")
    values = frame[columns].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError(f"{title}: non-finite features")


def candidate_weight_vector(n_old: int, n_new: int, share: float = WEIGHT_SHARE) -> np.ndarray:
    if (not isinstance(n_old, int) or not isinstance(n_new, int)
            or n_old < 1 or n_new < 1 or share != WEIGHT_SHARE):
        raise ValueError("Invalid candidate weight configuration")
    new_weights = np.full(n_new, n_old * share / n_new, dtype=np.float64)
    if not np.isfinite(new_weights).all() or (new_weights <= 0).any():
        raise ValueError("Invalid positive candidate weights")
    if not np.isclose(new_weights.sum() / n_old, share, atol=1e-12, rtol=1e-10):
        raise ValueError("New sample-weight mass mismatch")
    return new_weights


def reproduction_error(expected: np.ndarray, reproduced: np.ndarray) -> float:
    expected, reproduced = np.asarray(expected, dtype=float), np.asarray(reproduced, dtype=float)
    if (expected.ndim != 1 or expected.size == 0 or expected.shape != reproduced.shape
            or not np.isfinite(expected).all() or not np.isfinite(reproduced).all()
            or ((expected < 0) | (expected > 1)).any()
            or ((reproduced < 0) | (reproduced > 1)).any()):
        raise ValueError("Invalid baseline/reproduced score vectors")
    delta = float(np.max(np.abs(expected - reproduced)))
    if delta > MAX_REPLAY_SCORE_ERROR or not np.array_equal(expected >= THRESHOLD,
                                                            reproduced >= THRESHOLD):
        raise ValueError(f"Cannot reproduce saved original 20-feature model (max_abs_error={delta:.9g}); do not compare")
    return delta


def metrics_by_source(validation: pd.DataFrame, predictions: dict[str, np.ndarray]) -> list[dict]:
    from experiment_v13_external_enrichment import score_by_source
    from experiment_training_strategies import belongs_to_source

    if set(predictions) != set(ARMS) or len(validation) < 1000:
        raise ValueError("Missing model arms or insufficient validation rows")
    labels = validation["label"].to_numpy(dtype=int)
    # Match V14/V13 path-FPR definition: V2 treats an exact "/" as root.
    path = validation["v2_path_length"].to_numpy(dtype=float)
    if not np.isfinite(path).all() or (path < 0).any():
        raise ValueError("Invalid path lengths")
    masks = {"overall": np.ones(len(validation), dtype=bool)}
    for source in SOURCES:
        masks[source] = belongs_to_source(validation, source).to_numpy(dtype=bool)
        if set(labels[masks[source]]) != {0, 1}:
            raise ValueError(f"Missing binary labels for {source}")
    rows = []
    for arm in ARMS:
        scores = np.asarray(predictions[arm], dtype=float)
        if (scores.shape != (len(validation),) or not np.isfinite(scores).all()
                or ((scores < 0) | (scores > 1)).any()):
            raise ValueError(f"Invalid scores for {arm}")
        for source, mask in masks.items():
            result = score_by_source(labels[mask], scores[mask], path[mask])
            rows.append({"arm": arm, "source": source, "n": int(mask.sum()),
                         "benign": int((labels[mask] == 0).sum()),
                         "phishing": int((labels[mask] == 1).sum()), **result})
    return rows


def summarize(rows: list[dict]) -> tuple[list[dict], dict[str, bool]]:
    table = pd.DataFrame(rows)
    expected = {(arm, source) for arm in ARMS for source in ("overall", *SOURCES)}
    if (set(zip(table.get("arm", []), table.get("source", []))) != expected
            or len(table) != len(expected) or table.duplicated(["arm", "source"]).any()):
        raise ValueError("Incomplete result grid")
    summary = []
    for arm in ARMS:
        subs = table.loc[(table.arm == arm) & (table.source != "overall")]
        total = table.loc[(table.arm == arm) & (table.source == "overall")].iloc[0]
        target = subs.loc[subs.source == "url_phish"].iloc[0]
        path_eligible = subs.loc[subs.benign_path_count >= MIN_BENIGN_PATH]
        summary.append({
            "arm": arm,
            "macro_f1": float(subs.f1.mean()), "macro_recall": float(subs.recall.mean()),
            "macro_fpr": float(subs.fpr.mean()), "worst_source_fpr": float(subs.fpr.max()),
            "worst_source_recall": float(subs.recall.min()),
            "overall_f1": float(total.f1), "overall_recall": float(total.recall),
            "overall_fpr": float(total.fpr),
            "overall_benign_path_n": int(total.benign_path_count),
            "overall_benign_path_fpr": float(total.benign_path_fpr) if pd.notna(total.benign_path_fpr) else None,
            "url_phish_benign_path_n": int(target.benign_path_count),
            "url_phish_benign_path_fpr": float(target.benign_path_fpr) if pd.notna(target.benign_path_fpr) else None,
            "eligible_path_sources": int(len(path_eligible)),
        })
    before, after = summary
    if (before["overall_benign_path_n"] < MIN_BENIGN_PATH
            or after["overall_benign_path_n"] != before["overall_benign_path_n"]
            or before["url_phish_benign_path_n"] < MIN_BENIGN_PATH
            or before["url_phish_benign_path_fpr"] is None
            or after["url_phish_benign_path_fpr"] is None):
        raise ValueError("Insufficient labeled benign-path support")
    gates = {
        "overall_benign_path_fpr_down_1p5pp": bool(
            after["overall_benign_path_fpr"] <= before["overall_benign_path_fpr"] - MIN_PATH_FPR_IMPROVEMENT),
        "url_phish_benign_path_fpr_down_1p5pp": bool(
            after["url_phish_benign_path_fpr"] <= before["url_phish_benign_path_fpr"] - MIN_PATH_FPR_IMPROVEMENT),
        "macro_f1_loss_le_0p3pp": bool(after["macro_f1"] >= before["macro_f1"] - MAX_MACRO_F1_LOSS),
        "macro_recall_loss_le_0p3pp": bool(after["macro_recall"] >= before["macro_recall"] - MAX_MACRO_RECALL_LOSS),
        "worst_source_recall_loss_le_1pp": bool(
            after["worst_source_recall"] >= before["worst_source_recall"] - MAX_WORST_RECALL_LOSS),
        "macro_fpr_increase_le_0p2pp": bool(after["macro_fpr"] <= before["macro_fpr"] + MAX_MACRO_FPR_INCREASE),
        "worst_source_fpr_increase_le_1pp": bool(
            after["worst_source_fpr"] <= before["worst_source_fpr"] + MAX_WORST_FPR_INCREASE),
    }
    summary[0]["passes_exploratory_gates"] = False
    summary[1]["passes_exploratory_gates"] = bool(all(gates.values()))
    return summary, gates


def screen_unlabeled(cohorts: dict[str, list[str]], model_saved, model_candidate,
                     columns: list[str], extractor) -> list[dict]:
    """Observational safety screen only; never treat these as verified benign URLs."""
    from evaluate_model_candidates import score_model
    result = []
    for cohort, urls in sorted(cohorts.items()):
        if not urls:
            raise ValueError("Empty first-party screen cohort")
        old, new = [], []
        for start in range(0, len(urls), 256):
            batch = urls[start:start + 256]
            x = np.asarray([[f[col] for col in columns]
                            for f in (extractor(url) for url in batch)], dtype=np.float64)
            if not np.isfinite(x).all():
                raise ValueError("Invalid unlabeled features")
            old.extend(score_model(model_saved, x))
            new.extend(score_model(model_candidate, x))
        first = np.asarray(old) >= THRESHOLD
        second = np.asarray(new) >= THRESHOLD
        result.append({
            "cohort": cohort, "n": len(urls),
            "saved20_alerts": int(first.sum()), "candidate20_alerts": int(second.sum()),
            "saved20_alert_rate": round(float(first.mean()), 8),
            "candidate20_alert_rate": round(float(second.mean()), 8),
            "saved_only": int((first & ~second).sum()),
            "candidate_only": int((~first & second).sum()),
            "has_verified_labels": False,
        })
    if len(result) != 6:
        raise ValueError("Expected six first-party cohorts")
    return result


def input_fingerprints(paths: dict[str, Path]) -> tuple[dict[str, str], str]:
    def sha256_file(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(block)
        return h.hexdigest()
    fingerprints = {name: sha256_file(path) for name, path in paths.items()}
    fingerprint = hashlib.sha256(json.dumps({
        "inputs": fingerprints, "version": "v16-saved20-v1", "features": 20,
        "weight_share": WEIGHT_SHARE, "threshold": THRESHOLD,
    }, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    return fingerprints, fingerprint


def output_paths(digest: str) -> tuple[list[Path], Path]:
    if len(digest) != 12 or not all(c in "0123456789abcdef" for c in digest):
        raise ValueError("Invalid fingerprint")
    base = REPORTS / f"{PREFIX}_{digest}"
    reports = [Path(f"{base}_by_source.csv"), Path(f"{base}_summary.csv"),
               Path(f"{base}_firstparty_screen.csv"), Path(f"{base}_manifest.json")]
    model = MODELS / f"hgb_v16_candidate_{digest}.joblib"
    return reports, model


def save_outputs(reports: list[Path], model_path: Path, by_source: list[dict], summary: list[dict],
                 screen: list[dict], manifest: dict, model_package: dict) -> None:
    """Write new reports and a local ignored model atomically; NEVER modify baseline."""
    import joblib

    if len(reports) != 4 or not by_source or not summary or not screen:
        raise ValueError("Incomplete outputs")
    forbidden = {"url", "urls", "hostname", "domain", "group_key", "source_reference"}
    if any(forbidden & set(records[0]) for records in (by_source, summary, screen)):
        raise ValueError("Identifiers forbidden in reports")
    if model_path.name == "hgb_baseline.joblib" or model_path.parent.resolve() != MODELS.resolve():
        raise ValueError("Refusing to overwrite baseline model")
    files = [*reports, model_path]
    parts = [Path(str(path) + ".partial") for path in files]
    if any(path.exists() or part.exists() for path, part in zip(files, parts)):
        raise FileExistsError("Experiment already exists; no overwrite or tuning-by-repetition")
    REPORTS.mkdir(exist_ok=True, parents=True)
    MODELS.mkdir(exist_ok=True, parents=True)
    try:
        for part, records in zip(parts[:3], (by_source, summary, screen)):
            with part.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(records[0]), extrasaction="raise")
                writer.writeheader(); writer.writerows(records)
        parts[3].write_text(json.dumps(manifest, indent=2, ensure_ascii=False,
                                       allow_nan=False), encoding="utf-8")
        joblib.dump(model_package, parts[4], compress=3)
        for part, path in zip(parts, files):
            part.replace(path)
    except Exception:
        for path in files:
            path.unlink(missing_ok=True)
        raise
    finally:
        for part in parts:
            part.unlink(missing_ok=True)


def run() -> None:
    from compare_models import create_models
    from evaluate_model_candidates import score_model
    from experiment_training_strategies import verify_group_isolation
    from extract_features import FEATURE_COLUMNS, extract_url_features
    from predict_url import load_model, MODEL_FILE
    from experiment_v13_external_enrichment import (PREPARED, AUDIT, ORIGINAL_INVENTORY,
               PINNED_SHA256, LABEL_STATUS, load_prepared)
    from validate_v14_enriched_model import verify_candidates, verify_split_isolation
    from stage_large_scale_corpus_v10 import (load_group_inventory, normalize_url, default_grouper)
    from audit_v11d_model_alert_generalization import (INPUT as FIRSTPARTY_INPUT, SOURCES as SITEMAP_FILES,
                                                      read_candidates)
    from train_model import TRAIN_FILE, VALIDATION_FILE
    from experiment_features_v2 import V2_VALIDATION_FILE

    print("PHISHGUARD V16 — 20-feature baseline versus source-enriched 20-feature candidate", flush=True)
    print("One controlled 1% addition; existing VALIDATION reused. TEST never read. Nothing deployed.", flush=True)
    columns = list(FEATURE_COLUMNS)
    if len(columns) != 20 or len(set(columns)) != 20:
        raise ValueError("Unexpected 20-feature extraction schema")
    if FIRSTPARTY_INPUT.is_symlink() or PREPARED.is_symlink():
        raise ValueError("Refusing symlinked candidate directories/files")
    file_map = {"original_train": TRAIN_FILE, "old_validation": VALIDATION_FILE,
                "saved20_model": MODEL_FILE, "v2_validation": V2_VALIDATION_FILE,
                "v13_prepared": PREPARED, "v13_local_audit": AUDIT}
    file_map.update({f"firstparty_{name}": FIRSTPARTY_INPUT / name for name in sorted(SITEMAP_FILES)})
    if any(not p.is_file() for p in file_map.values()):
        missing = [key for key, path in file_map.items() if not path.is_file()]
        raise FileNotFoundError(f"Missing local files: {missing}")
    hashes, digest = input_fingerprints(file_map)
    report_files, new_model_file = output_paths(digest)
    if any(p.exists() or Path(str(p) + ".partial").exists()
           for p in [*report_files, new_model_file]):
        raise FileExistsError("This V16 comparison was already completed; refusing to repeat")

    raw, audit = load_prepared(PREPARED, AUDIT)
    if (audit.get("source_file_sha256") != PINNED_SHA256 or
            audit.get("label_status") != LABEL_STATUS or
            audit.get("source_labels_verified") is not False):
        raise ValueError("Changed candidate provenance")
    inventory = load_group_inventory(ORIGINAL_INVENTORY)
    new, candidate_groups = verify_candidates(raw, inventory, normalize_url, default_grouper)
    if len(new) != EXPECTED_CANDIDATES:
        raise ValueError("Unexpected candidate count")
    cohorts, counters = read_candidates(FIRSTPARTY_INPUT, inventory, normalize_url, default_grouper)
    train = pd.read_csv(TRAIN_FILE, usecols=["label", "sources", "group_key", *columns],
                        keep_default_na=False, dtype={"sources": "string", "group_key": "string"})
    validation = pd.read_csv(VALIDATION_FILE, usecols=["url", "label", "sources", "group_key", *columns],
                             keep_default_na=False, dtype={"url": "string", "sources": "string", "group_key": "string"})
    v2_path = pd.read_csv(V2_VALIDATION_FILE, usecols=["url", "label", "sources", "group_key", "v2_path_length"],
                          keep_default_na=False, dtype={"url": "string", "sources": "string", "group_key": "string"})
    # Cross-version alignment is mandatory; V2 strips a lone root slash from path length.
    pd.testing.assert_frame_equal(validation[["url", "label", "sources", "group_key"]],
                                  v2_path[["url", "label", "sources", "group_key"]], check_exact=True)
    validation["v2_path_length"] = v2_path["v2_path_length"].to_numpy(dtype=np.float64)
    validation.drop(columns=["url"], inplace=True)
    verify_features(train, columns, "TRAIN")
    verify_features(validation, columns, "VALIDATION")
    verify_split_isolation(train, validation, candidate_groups)
    verify_group_isolation(train, validation)
    X_old, y_old = train[columns].to_numpy(dtype=np.float64), train.label.to_numpy(dtype=int)
    X_val = validation[columns].to_numpy(dtype=np.float64)
    X_new = np.asarray([[row[col] for col in columns]
                        for row in (extract_url_features(url) for url, _, _ in new)], dtype=np.float64)
    y_new = np.asarray([label for _, label, _ in new], dtype=int)
    if X_new.shape != (EXPECTED_CANDIDATES, 20) or set(y_new) != {0, 1} or not np.isfinite(X_new).all():
        raise ValueError("Malformed candidate features or labels")
    existing = load_model()  # trusted versioned project joblib; never download an untrusted pickle
    if (existing.get("feature_columns") != columns or float(existing.get("threshold", -1)) != THRESHOLD
            or existing.get("calibrated") is not False or existing.get("production_ready") is not False):
        raise ValueError("Saved 20-feature model package changed")
    print(f"Loaded: TRAIN={len(train):,}, VALIDATION={len(validation):,}, extra={len(new):,}", flush=True)

    # Control replay is essential: the saved model was trained without weighting.
    # Only the enrichment arm may differ (with frozen 1% candidate mass).
    control = create_models()["HistGradientBoosting"]
    control.fit(X_old, y_old)
    old_scores = score_model(existing["model"], X_val)
    replay_error = reproduction_error(old_scores, score_model(control, X_val))
    print(f"Saved20 recipe reproduced; max_abs_probability_delta={replay_error:.3g}", flush=True)

    enriched = create_models()["HistGradientBoosting"]
    enriched.fit(np.concatenate((X_old, X_new)), np.concatenate((y_old, y_new)),
                 sample_weight=np.concatenate((np.ones(len(X_old)),
                                               candidate_weight_vector(len(X_old), len(y_new)))))
    new_scores = score_model(enriched, X_val)
    by_source = metrics_by_source(validation, {"saved_20": old_scores, "enriched_20": new_scores})
    summary, gates = summarize(by_source)
    print("\n=== LABELLED VALIDATION (historically reused, exploratory) ===", flush=True)
    for row in summary:
        print(f"{row['arm']:<12} macro F1={row['macro_f1']:.4f} recall={row['macro_recall']:.4f} "
              f"FPR={row['macro_fpr']:.4f} path_FPR={row['overall_benign_path_fpr']:.4f} "
              f"url_phish_path_FPR={row['url_phish_benign_path_fpr']:.4f}", flush=True)
    print("Exploratory gates:", gates, flush=True)
    print("All gates met (NOT production approval):", all(gates.values()), flush=True)

    firstparty = screen_unlabeled(cohorts, existing["model"], enriched, columns, extract_url_features)
    print("\n=== FIRST-PARTY COHORT ALERT SCREEN (no verified labels) ===", flush=True)
    for row in firstparty:
        print(f"{row['cohort']:<10} n={row['n']:>5} saved={100*row['saved20_alert_rate']:6.2f}% "
              f"candidate={100*row['candidate20_alert_rate']:6.2f}%", flush=True)

    manifest = {
        "kind": "phishguard_v16_saved20_controlled_enrichment", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "inputs_sha256": hashes, "input_candidate_labels": LABEL_STATUS, "candidate_verified_labels": 0,
        "original_training_rows": len(train), "validation_rows": len(validation),
        "candidate_rows": len(new), "candidate_distinct_domain_groups": len(candidate_groups),
        "firstparty_unlabeled_rows": sum(map(len, cohorts.values())),
        "firstparty_input_rows": int(counters["input_rows"]),
        "frozen_feature_columns": columns, "candidate_weight_share": WEIGHT_SHARE,
        "threshold": THRESHOLD, "replayed_baseline_max_score_error": replay_error,
        "frozen_exploratory_gates": gates, "passed_exploratory_gates": bool(all(gates.values())),
        "test_opened": False, "validation_is_independent": False,
        "firstparty_labels_verified": False, "new_model_is_production_ready": False,
        "existing_saved20_overwritten": False, "backend_changed": False,
        "network_requests": False, "url_level_reports": False,
        "interpretation": "Exploratory: historically-used VALIDATION and source-claimed labels. First-party screens are unlabeled alert rates, NOT FPR. Never promote from this report alone.",
    }
    package = {"model": enriched, "model_name": "HistGradientBoosting", "model_version": "v16-candidate-experimental",
               "feature_columns": columns, "threshold": THRESHOLD, "calibrated": False,
               "production_ready": False, "approved_for_deployment": False,
               "training_samples": len(train) + len(new), "training_original": len(train),
               "training_unverified_extra": len(new), "validation_samples": len(validation),
               "validation_independent": False, "input_sha256": hashes,
               "exploratory_gates_met": bool(all(gates.values())),
               "label_mapping": {0: "legitimate", 1: "phishing"}}
    save_outputs(report_files, new_model_file, by_source, summary, firstparty, manifest, package)
    for path in report_files:
        print("Aggregate report:", path, flush=True)
    print("Ignored local *experimental* model:", new_model_file, flush=True)
    print("No production model/ API modified. Never reuse TEST for tuning.", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", required=True)
    args = parser.parse_args(argv)
    if args.run:
        run()


if __name__ == "__main__":
    main()
