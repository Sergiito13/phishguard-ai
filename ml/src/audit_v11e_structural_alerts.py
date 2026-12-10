"""PhishGuard V11E: structural alert diagnostics on UNLABELED sitemap candidates.

Uses exactly the V11D six group-disjoint cohorts. Compares saved V1 20-feature
HGB against an ephemeral V2 27-feature HGB trained on original TRAIN only.
Reports associations between URL structure and alert decisions; NOT feature
attributions, false-positive rates, independent evaluation, or model selection.

No network/URL visits. No official validation/test read. Never adds training
labels, persists models, or exports URLs, hashes, hostnames or scores per URL.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import audit_v11d_model_alert_generalization as v11d

PREFIX = "v11e_structural_alert_diagnostics"
THRESHOLD = 0.50
MIN_CELL = 20
CHUNK = 256
# Bins and cutoffs frozen before observing V11E results.
STRATA = {
    "url_length": ("v2_url_length", (60, 120), ("le_60", "61_to_120", "gt_120")),
    "path_length": ("v2_path_length", (30, 80), ("le_30", "31_to_80", "gt_80")),
    "path_depth": ("v2_path_depth", (1, 2), ("depth_1", "depth_2", "depth_3_plus")),
    "auth_tokens": ("v2_auth_token_count", (0,), ("zero", "one_plus")),
    "url_entropy": ("v2_url_entropy", (3.5, 4.5), ("lt_3p5", "3p5_to_lt_4p5", "ge_4p5")),
}
COHORT_COLUMNS = (
    "cohort", "n", "v1_20_alerts", "v2_27_alerts", "v1_20_alert_rate", "v2_27_alert_rate",
    "both_alert", "v1_only_alert", "v2_only_alert", "neither_alert", "median_url_length",
    "p90_url_length", "median_path_length", "p90_path_length", "median_path_depth",
    "share_with_auth_tokens", "interpretation",
)
STRATUM_COLUMNS = (
    "cohort", "dimension", "bucket", "n", "suppressed", "v1_20_alerts",
    "v2_27_alerts", "v1_20_alert_rate", "v2_27_alert_rate", "both_alert",
    "v1_only_alert", "v2_only_alert", "neither_alert",
)


def assign_bucket(dimension: str, value: float) -> str:
    if dimension not in STRATA:
        raise ValueError(f"Unknown structural dimension: {dimension}")
    if not isinstance(value, (int, float, np.number)) or not np.isfinite(value) or value < 0:
        raise ValueError("Structural value must be finite and non-negative")
    feature, edges, labels = STRATA[dimension]
    # Entropy buckets use half-open cutoffs; integer/count buckets use <=.
    if dimension == "url_entropy":
        idx = int(np.searchsorted(edges, value, side="right"))
    else:
        idx = int(np.searchsorted(edges, value, side="left"))
    return labels[idx]


def structural_diagnostics(cohort: str, feature_rows: list[dict], scores20, scores27,
                           threshold: float = THRESHOLD, min_cell: int = MIN_CELL):
    """Aggregate ONLY: rows, feature values and predictions are never persisted."""
    if not isinstance(cohort, str) or not cohort or cohort not in set(v11d.SOURCES.values()):
        raise ValueError("Unexpected cohort label")
    if not isinstance(min_cell, int) or min_cell < 2:
        raise ValueError("Minimum publication cell must be >= 2")
    if not isinstance(feature_rows, list) or not feature_rows:
        raise ValueError("Expected non-empty feature rows")
    scores20 = np.asarray(scores20, dtype=float)
    scores27 = np.asarray(scores27, dtype=float)
    if len(feature_rows) != len(scores20) or len(feature_rows) != len(scores27):
        raise ValueError("Scores and structure rows must be URL-aligned")
    base = v11d.paired_summary(scores20, scores27, threshold)
    stats = {}
    for dimension, (feature, _, _) in STRATA.items():
        if any(feature not in record for record in feature_rows):
            raise ValueError(f"Missing structural feature: {feature}")
        values = np.array([record[feature] for record in feature_rows], dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid structural feature: {feature}")
        stats[dimension] = values
    summary = {
        "cohort": cohort, "n": base["n"], "v1_20_alerts": base["v1_20_alerts"],
        "v2_27_alerts": base["v2_27_alerts"], "v1_20_alert_rate": base["v1_20_alert_rate"],
        "v2_27_alert_rate": base["v2_27_alert_rate"], "both_alert": base["both_alert"],
        "v1_only_alert": base["v1_only_alert"], "v2_only_alert": base["v2_only_alert"],
        "neither_alert": base["neither_alert"],
        "median_url_length": round(float(np.median(stats["url_length"])), 3),
        "p90_url_length": round(float(np.percentile(stats["url_length"], 90)), 3),
        "median_path_length": round(float(np.median(stats["path_length"])), 3),
        "p90_path_length": round(float(np.percentile(stats["path_length"], 90)), 3),
        "median_path_depth": round(float(np.median(stats["path_depth"])), 3),
        "share_with_auth_tokens": round(float(np.mean(stats["auth_tokens"] > 0)), 8),
        "interpretation": "unlabeled_alerts_not_false_positives",
    }
    rows = []
    for dimension, (feature, edges, labels) in STRATA.items():
        bucket_lists = defaultdict(list)
        for idx, value in enumerate(stats[dimension]):
            bucket_lists[assign_bucket(dimension, float(value))].append(idx)
        if sum(len(ids) for ids in bucket_lists.values()) != len(feature_rows):
            raise ValueError("A URL did not map to exactly one stratum")
        for bucket in labels:
            ids = bucket_lists[bucket]
            n = len(ids)
            if n < min_cell:
                # Small cells publish only n; not near-identifying model decisions.
                rows.append({
                    "cohort": cohort, "dimension": dimension, "bucket": bucket, "n": n,
                    "suppressed": True,
                    **{column: "" for column in STRATUM_COLUMNS[5:]},
                })
                continue
            pair = v11d.paired_summary(scores20[ids], scores27[ids], threshold)
            rows.append({
                "cohort": cohort, "dimension": dimension, "bucket": bucket, "n": n,
                "suppressed": False,
                **{column: pair[column] for column in STRATUM_COLUMNS[5:]},
            })
    return summary, rows


def compare_cohorts(cohorts, model20, columns20, model27, columns27, extract20, extract27,
                    threshold: float = THRESHOLD, min_cell: int = MIN_CELL):
    """Score paired URLs, in memory, using the original extractors for each arm."""
    if not cohorts or not 0 <= threshold <= 1:
        raise ValueError("Missing cohorts or invalid threshold")
    by_cohort, by_stratum = [], []
    for cohort, urls in sorted(cohorts.items()):
        if not urls:
            raise ValueError("Empty cohort")
        all20, all27, structures = [], [], []
        for start in range(0, len(urls), CHUNK):
            batch = urls[start:start + CHUNK]
            f20 = [extract20(url) for url in batch]
            f27 = [extract27(url) for url in batch]
            x20 = np.asarray([[row[col] for col in columns20] for row in f20], dtype=float)
            x27 = np.asarray([[row[col] for col in columns27] for row in f27], dtype=float)
            all20.extend(v11d.checked_scores(model20, x20))
            all27.extend(v11d.checked_scores(model27, x27))
            structures.extend(f27)
        summary, rows = structural_diagnostics(cohort, structures, all20, all27, threshold, min_cell)
        by_cohort.append(summary)
        by_stratum.extend(rows)
    return by_cohort, by_stratum


def write_outputs(by_cohort: list[dict], by_stratum: list[dict], manifest: dict,
                  directory: Path, identifier: str) -> list[Path]:
    if not by_cohort or not by_stratum or len(identifier) != 12 or not all(c in "0123456789abcdef" for c in identifier):
        raise ValueError("Incomplete diagnostics")
    if set(by_cohort[0]) != set(COHORT_COLUMNS) or set(by_stratum[0]) != set(STRATUM_COLUMNS):
        raise ValueError("Unexpected report fields")
    if set(manifest) & {"urls", "url", "url_hashes", "hostnames", "raw_scores"}:
        raise ValueError("Sensitive data in manifest")
    directory.mkdir(parents=True, exist_ok=True)
    base = directory / f"{PREFIX}_{identifier}"
    paths = [Path(f"{base}_by_cohort.csv"), Path(f"{base}_by_stratum.csv"), Path(f"{base}_manifest.json")]
    if any(p.exists() or Path(f"{p}.partial").exists() for p in paths):
        raise FileExistsError("Reports exist; refusing to overwrite an earlier run")
    temps = [Path(str(p) + ".partial") for p in paths]
    try:
        for temp, data, columns in (
            (temps[0], by_cohort, COHORT_COLUMNS),
            (temps[1], by_stratum, STRATUM_COLUMNS),
        ):
            with temp.open("x", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="raise")
                writer.writeheader()
                writer.writerows(data)
        temps[2].write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        for src, dest in zip(temps, paths):
            src.replace(dest)
    finally:
        for temp in temps:
            temp.unlink(missing_ok=True)
    return paths


def execute():
    from stage_large_scale_corpus_v10 import default_grouper, load_group_inventory, normalize_url
    from predict_url import load_model
    from extract_features import extract_url_features
    from extract_features_v2 import extract_url_features_v2
    from experiment_path_feature_ablation import build_configurations
    from evaluate_optimized_models import load_best_parameters
    from experiment_hyperparameters import create_model

    if not v11d.V2_TRAIN.is_file() or not v11d.MODEL.is_file():
        raise FileNotFoundError("Expected original V2 TRAIN and trusted saved model")
    cohorts, counters = v11d.read_candidates(
        v11d.INPUT, load_group_inventory(v11d.INVENTORY), normalize_url, default_grouper,
    )
    package = load_model()  # trusted local package ONLY; do not load untrusted joblib.
    columns20 = list(package["feature_columns"])
    if (len(columns20) != 20 or len(set(columns20)) != 20 or
            package.get("calibrated") is not False or float(package["threshold"]) != THRESHOLD):
        raise ValueError("Unexpected V1 20-feature package")
    columns27 = list(build_configurations()["without_direct_path"])
    if len(columns27) != 27 or len(set(columns27)) != 27:
        raise ValueError("Unexpected V2 27-feature schema")
    params = load_best_parameters()["extended_v2"]
    fingerprints = {p.name: v11d.sha256_file(p) for p in sorted(v11d.INPUT.glob("*_paths_unlabeled.csv.gz"))}
    fingerprints["v2_train.csv"] = v11d.sha256_file(v11d.V2_TRAIN)
    fingerprints["baseline.joblib"] = v11d.sha256_file(v11d.MODEL)
    # Any results produced with these frozen inputs and code should be immutable.
    fingerprint_material = {
        "inputs": fingerprints, "version": PREFIX, "threshold": THRESHOLD,
        "min_cell": MIN_CELL, "strata": STRATA, "features20": columns20, "features27": columns27,
        "v2_hgb_params": params,
    }
    identifier = hashlib.sha256(json.dumps(fingerprint_material, sort_keys=True).encode()).hexdigest()[:12]
    base = v11d.REPORTS / f"{PREFIX}_{identifier}"
    if any(Path(f"{base}_{suffix}").exists() for suffix in ("by_cohort.csv", "by_stratum.csv", "manifest.json")):
        raise FileExistsError("V11E report already exists for the frozen inputs")
    model27, train_rows = v11d.fit_v2_only(v11d.V2_TRAIN, columns27, params, create_model)
    cohort_rows, strata_rows = compare_cohorts(
        cohorts, package["model"], columns20, model27, columns27,
        extract_url_features, extract_url_features_v2,
    )
    if len(cohort_rows) != 6 or sum(x["n"] for x in cohort_rows) != len(set().union(*[set(xs) for xs in cohorts.values()])):
        raise ValueError("Incomplete or overlapping cohort diagnostics")
    expected_strata = len(cohort_rows) * sum(len(spec[2]) for spec in STRATA.values())
    if len(strata_rows) != expected_strata:
        raise ValueError("Incomplete strata table")
    manifest = {
        "kind": "phishguard_v11e_unlabeled_structural_alert_diagnostics",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_fingerprints_sha256": fingerprints,
        "v2_training_rows_original_only": train_rows,
        "baseline_20_features": columns20, "ephemeral_v2_27_features": columns27,
        "v2_hgb_parameters": params,
        "fixed_threshold": THRESHOLD, "small_cell_suppression_min_n": MIN_CELL,
        "frozen_strata": {name: {"feature": spec[0], "edges": list(spec[1]), "labels": list(spec[2])}
                          for name, spec in STRATA.items()},
        "cohorts": [row["cohort"] for row in cohort_rows],
        "candidate_urls_scored": sum(row["n"] for row in cohort_rows),
        "labels_verified": 0, "training_rows_added": 0,
        "network_requests": False, "official_validation_test_read": False,
        "model_artifacts_saved": False, "production_model_modified": False,
        "output_excludes_url_level_data": True,
        "limitations": "Unlabeled association only, NOT causal feature attribution, false-positive rate, recall, or independent model selection. V1/V2 training and feature sets differ. Scores are not calibrated. Group sample sizes are unequal; thresholds and source folds were reused during development.",
    }
    files = write_outputs(cohort_rows, strata_rows, manifest, v11d.REPORTS, identifier)
    print("\nPHISHGUARD V11E — STRUCTURAL ALERT DIAGNOSTICS (UNLABELED)")
    print(f"Candidate URLs: {sum(row['n'] for row in cohort_rows):,}; cohorts: {len(cohort_rows)}")
    for row in cohort_rows:
        print(f"{row['cohort']:<10} n={row['n']:>5} 20f={row['v1_20_alert_rate']*100:6.2f}% 27f={row['v2_27_alert_rate']*100:6.2f}% "
              f"p90_url_length={row['p90_url_length']:>6.1f} p90_path_length={row['p90_path_length']:>6.1f}")
    print(f"Strata rows: {len(strata_rows)} (n<{MIN_CELL} cells have decisions suppressed)")
    print("No verified labels: rates are alerts, NOT false positives; associations are NOT causality.")
    for path in files:
        print("Aggregate report:", path)
    print("TRAIN used for ephemeral V2 fit. Official VALIDATION/TEST unopened. No model saved.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    try:
        execute()
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"V11E stopped safely: {error}\n")


if __name__ == "__main__":
    main()
