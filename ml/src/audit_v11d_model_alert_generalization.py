"""PhishGuard V11D: offline *unlabeled* alert comparison (20 vs V2 27 features).

Scores the same six new first-party domain groups using the saved 20-feature
HGB model and an ephemeral V2 27-feature HGB model fitted on original TRAIN.
No TRAIN extension, official validation/test, network, URLs visited, model
persistence, automatic benign labels, or production modification.

This is NOT a false-positive or improvement estimate. The two models have
not been independently selected/calibrated, and their training policies differ.
Only aggregate, domain-name-free reports are written; never export row scores.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ML = Path(__file__).resolve().parents[1]
LOCAL = ML / "data" / "candidate_sources"
INPUT = LOCAL / "v11b"
INVENTORY = ML / "data" / "processed" / "domain_groups.csv"
V2_TRAIN = ML / "data" / "splits" / "v2" / "train.csv"
MODEL = ML / "models" / "hgb_baseline.joblib"
REPORTS = ML / "reports"
PREFIX = "v11d_unlabeled_alert_comparison"
SOURCES = {
    "angular_paths_unlabeled.csv.gz": "angular",
    "astro_pages_paths_unlabeled.csv.gz": "astro",
    "conda_paths_unlabeled.csv.gz": "conda",
    "fastapi_paths_unlabeled.csv.gz": "fastapi",
    "pydantic_paths_unlabeled.csv.gz": "pydantic",
    "pydantic_docs_paths_unlabeled.csv.gz": "pydantic",
    "pydantic_models_paths_unlabeled.csv.gz": "pydantic",
    "vite_paths_unlabeled.csv.gz": "vite",
}
REQUIRED = {"url", "label", "label_status"}
MAX_ROWS = 100_000


def require_inside(path: Path, parent: Path) -> Path:
    path, parent = path.resolve(), parent.resolve()
    if not path.is_relative_to(parent):
        raise ValueError(f"Path outside allowed local data directory: {path}")
    return path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_candidates(directory: Path, inventory: set[str], normalizer, grouper):
    """Return six anonymous cohort arrays and aggregate structural counters."""
    require_inside(directory, LOCAL)
    expected = set(SOURCES)
    found = {p.name for p in directory.glob("*_paths_unlabeled.csv.gz")}
    if found != expected:
        raise ValueError(f"Expected eight precise V11B source files, missing={sorted(expected-found)}, extra={sorted(found-expected)}")
    if not inventory:
        raise ValueError("Protected group inventory must not be empty")
    groups: dict[str, list[str]] = defaultdict(list)
    by_group = defaultdict(set)
    seen: set[str] = set()
    counters = Counter()
    for filename, cohort in sorted(SOURCES.items()):
        path = directory / filename
        if path.is_symlink() or not path.is_file():
            raise ValueError("Source must be a regular local file")
        with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or len(reader.fieldnames) != len(set(reader.fieldnames)) or not REQUIRED.issubset(reader.fieldnames):
                raise ValueError(f"Invalid candidate schema: {filename}")
            for row in reader:
                counters["input_rows"] += 1
                if counters["input_rows"] > MAX_ROWS:
                    raise ValueError("Candidate count exceeds audit limit")
                if None in row or row.get("label", "").strip() or row.get("label_status") != "unverified":
                    raise ValueError("A source row contains a non-empty label or invalid provenance")
                checked = normalizer(row.get("url", ""))
                if checked is None or not checked[1]:
                    counters["invalid_or_no_path"] += 1
                    continue
                url = checked[0]
                try:
                    group = grouper(url)
                except (ValueError, TypeError, UnicodeError):
                    group = ""
                if not group:
                    counters["unresolved"] += 1
                    continue
                if group in inventory:
                    counters["protected_blocked"] += 1
                    continue
                if url in seen:
                    counters["duplicate_url"] += 1
                    continue
                seen.add(url)
                groups[cohort].append(url)
                by_group[cohort].add(group)
    if set(groups) != set(SOURCES.values()) or len(seen) < 100:
        raise ValueError("Missing cohorts or too few eligible candidates")
    # The six cohorts each correspond to a distinct registrable group, in
    # accordance with the preceding V11B group-isolation report.
    unique_groups = set().union(*by_group.values())
    if len(unique_groups) != sum(map(len, by_group.values())) or len(unique_groups) != 6:
        raise ValueError("Expected six group-disjoint source cohorts")
    return dict(groups), counters


def checked_scores(model, X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or not X.shape[0] or not X.shape[1] or not np.isfinite(X).all():
        raise ValueError("Invalid feature matrix")
    if hasattr(model, "classes_") and list(model.classes_) != [0, 1]:
        raise ValueError("Unexpected model label order")
    prob = np.asarray(model.predict_proba(X), dtype=np.float64)
    if prob.shape != (len(X), 2) or not np.isfinite(prob).all() or ((prob < 0) | (prob > 1)).any():
        raise ValueError("Invalid model scores")
    if not np.allclose(prob.sum(axis=1), 1.0, atol=1e-8):
        raise ValueError("Model class probabilities do not sum to one")
    return prob[:, 1]


def paired_summary(reference: np.ndarray, experimental: np.ndarray, threshold: float) -> dict:
    a, b = np.asarray(reference, dtype=float), np.asarray(experimental, dtype=float)
    if a.ndim != 1 or a.size == 0 or a.shape != b.shape or not 0 <= threshold <= 1:
        raise ValueError("Incompatible scores/threshold")
    if not np.isfinite(a).all() or not np.isfinite(b).all() or ((a < 0) | (a > 1)).any() or ((b < 0) | (b > 1)).any():
        raise ValueError("Scores must be finite values in [0,1]")
    ap, bp = a >= threshold, b >= threshold
    both = int((ap & bp).sum())
    baseline_only = int((ap & ~bp).sum())
    v2_only = int((~ap & bp).sum())
    neither = int((~ap & ~bp).sum())
    n = len(a)
    return {
        "n": n, "v1_20_alerts": int(ap.sum()), "v1_20_alert_rate": round(float(ap.mean()), 8),
        "v2_27_alerts": int(bp.sum()), "v2_27_alert_rate": round(float(bp.mean()), 8),
        "both_alert": both, "v1_only_alert": baseline_only, "v2_only_alert": v2_only,
        "neither_alert": neither,
        "v1_median_score": round(float(np.median(a)), 8),
        "v2_median_score": round(float(np.median(b)), 8),
    }


def fit_v2_only(train_path: Path, features: list[str], parameters: dict, model_factory):
    """Fit TRAIN only. No official validation/test or model persistence."""
    if not train_path.is_file():
        raise FileNotFoundError(train_path)
    df = pd.read_csv(train_path, usecols=["label", *features])
    if len(df) < 1000 or not df["label"].isin((0, 1)).all() or set(df["label"]) != {0, 1}:
        raise ValueError("V2 TRAIN is empty or has invalid class labels")
    X = df[features].to_numpy(dtype=np.float64)
    if not np.isfinite(X).all():
        raise ValueError("Non-finite training features")
    model = model_factory(parameters)
    model.fit(X, df["label"].to_numpy(dtype=int))
    return model, len(df)


def summarize_model_cohorts(cohorts, model20, columns20, model27, columns27, threshold, extract20, extract27):
    rows = []
    global20, global27 = [], []
    for cohort, urls in sorted(cohorts.items()):
        first, second = [], []
        for start in range(0, len(urls), 256):
            batch = urls[start:start + 256]
            # One extraction per URL, not one per feature (important for PSL work).
            features20 = [extract20(url) for url in batch]
            features27 = [extract27(url) for url in batch]
            x20 = np.asarray([[row[f] for f in columns20] for row in features20], dtype=float)
            x27 = np.asarray([[row[f] for f in columns27] for row in features27], dtype=float)
            first.extend(checked_scores(model20, x20))
            second.extend(checked_scores(model27, x27))
        s = paired_summary(first, second, threshold)
        rows.append({"cohort": cohort, **s})
        global20.extend(first)
        global27.extend(second)
    overall = paired_summary(global20, global27, threshold)
    overall["cohorts"] = len(rows)
    overall["no_verified_labels"] = True
    overall["training_rows_added"] = 0
    return rows, overall


def execute():
    from stage_large_scale_corpus_v10 import load_group_inventory, normalize_url, default_grouper
    from predict_url import load_model
    from extract_features import extract_url_features
    from extract_features_v2 import extract_url_features_v2
    from experiment_path_feature_ablation import build_configurations
    from evaluate_optimized_models import load_best_parameters
    from experiment_hyperparameters import create_model

    if not V2_TRAIN.is_file() or not MODEL.is_file():
        raise FileNotFoundError("Expected existing V2 TRAIN and trusted saved baseline model")
    cohort_urls, counts = read_candidates(INPUT, load_group_inventory(INVENTORY), normalize_url, default_grouper)
    package = load_model()  # trusted local model; joblib packages must not be loaded from unknown providers
    model20 = package["model"]
    cols20 = list(package["feature_columns"])
    if len(cols20) != 20 or len(set(cols20)) != 20 or package.get("calibrated") is not False:
        raise ValueError("Unexpected 20-feature uncalibrated baseline package")
    threshold = float(package["threshold"])
    if threshold != 0.5:
        raise ValueError("V11D requires the frozen 0.50 threshold for both arms")
    cols27 = list(build_configurations()["without_direct_path"])
    if len(cols27) != 27 or len(set(cols27)) != 27:
        raise ValueError("Unexpected V8 27-feature subset")
    params = load_best_parameters()["extended_v2"]
    model27, train_rows = fit_v2_only(V2_TRAIN, cols27, params, create_model)
    cohort_summaries, overview = summarize_model_cohorts(
        cohort_urls, model20, cols20, model27, cols27, threshold,
        extract_url_features, extract_url_features_v2,
    )
    overview.update({"input_rows": int(counts["input_rows"]),
                     "duplicates": int(counts["duplicate_url"]),
                     "excluded_protected": int(counts["protected_blocked"]),
                     "invalid_or_unresolved": int(counts["invalid_or_no_path"] + counts["unresolved"]),
                     "v2_train_rows": train_rows})
    fingerprints = {p.name: sha256_file(p) for p in sorted(INPUT.glob("*_paths_unlabeled.csv.gz"))}
    fingerprints["v2_train.csv"] = sha256_file(V2_TRAIN)
    fingerprints["baseline.joblib"] = sha256_file(MODEL)
    digest = hashlib.sha256(json.dumps(fingerprints, sort_keys=True).encode()).hexdigest()[:12]
    REPORTS.mkdir(parents=True, exist_ok=True)
    base = REPORTS / f"{PREFIX}_{digest}"
    outputs = [Path(f"{base}_overview.csv"), Path(f"{base}_by_cohort.csv"), Path(f"{base}_manifest.json")]
    if any(p.exists() or Path(f"{p}.partial").exists() for p in outputs):
        raise FileExistsError("Aggregate reports already exist; do not overwrite")
    manifest = {
        "kind": "phishguard_v11d_unlabeled_model_alert_comparison", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_sha256": fingerprints, "threshold": threshold, "cohorts": [r["cohort"] for r in cohort_summaries],
        "baseline_20_features": cols20, "experimental_27_features": cols27, "v2_hgb_parameters": params,
        "new_labels_verified": 0, "training_rows_added": 0,
        "reads_official_validation_or_test": False, "uses_new_candidates_for_training": False,
        "models_persisted": False, "network_requests": False,
        "production_model_modified": False, "only_aggregate_reports": True,
        "interpretation": "UNLABELED alert screening only; not FPR, not evidence of improved recall, not a deployment decision. Model hyperparameters and training policies differ; scores are uncalibrated.",
    }
    try:
        for file, records in ((outputs[0], [overview]), (outputs[1], cohort_summaries)):
            partial = Path(str(file) + ".partial")
            with partial.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(records[0]))
                writer.writeheader(); writer.writerows(records)
        temp_manifest = Path(str(outputs[2]) + ".partial")
        temp_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        for file in outputs:
            Path(str(file) + ".partial").replace(file)
    finally:
        for file in outputs:
            Path(str(file) + ".partial").unlink(missing_ok=True)

    print("\nPHISHGUARD V11D — UNLABELED ALERT COMPARISON (20 vs V2 27)")
    for row in cohort_summaries:
        print(f"{row['cohort']:<10} n={row['n']:>5} 20f={row['v1_20_alert_rate']*100:6.2f}% 27f={row['v2_27_alert_rate']*100:6.2f}% "
              f"20-only={row['v1_only_alert']:>5} 27-only={row['v2_only_alert']:>5}")
    print(f"OVERALL: n={overview['n']}, v1_alert_rate={overview['v1_20_alert_rate']*100:.2f}%, "
          f"v2_alert_rate={overview['v2_27_alert_rate']*100:.2f}%")
    for p in outputs:
        print("Aggregate report:", p)
    print("No verified labels; these are not false-positive rates or evidence of improved detection.")
    print("TRAIN used for ephemeral V2 fit; official VALIDATION and TEST unopened. No model saved.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    try:
        execute()
    except (OSError, ValueError, KeyError) as err:
        parser.exit(1, f"V11D stopped safely: {err}\n")


if __name__ == "__main__":
    main()
