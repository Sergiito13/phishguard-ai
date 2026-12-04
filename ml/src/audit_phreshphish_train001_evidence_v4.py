"""PhishGuard AI — V4: audit the evidence from the PhreshPhish TRAIN-001 A/B.

Reads only V3 *aggregate* reports. Does not read URLs, train, access network,
read official validation/test, choose a threshold, or change model artifacts.
The original leave-one-source-out folds have been used in prior development:
this is descriptive/exploratory evidence, NOT final model validation.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

ML_DIR = Path(__file__).resolve().parents[1]
DEFAULT_METRICS = ML_DIR / "reports/phreshphish_train001_cross_source_metrics.csv"
DEFAULT_MANIFEST = ML_DIR / "reports/phreshphish_train001_cross_source_manifest.json"
DEFAULT_CSV = ML_DIR / "reports/phreshphish_train001_v4_evidence.csv"
DEFAULT_JSON = ML_DIR / "reports/phreshphish_train001_v4_evidence.json"
SOURCES = frozenset({"legitphish", "phiusiil", "phishbd", "url_phish"})
VARIANTS = frozenset({"v2_27", "v2_31"})
ARMS = frozenset({"A_original", "B_enriched"})
COUNTS = ("n", "benign", "phish", "tp", "tn", "fp", "fn", "benign_with_path", "false_positives_benign_with_path")
METRICS = ("recall", "fpr", "f1", "precision", "fpr_benign_with_path")
PATH_MIN_OBSERVATIONS = 100


def _ratio(top: int, bottom: int) -> float | None:
    return top / bottom if bottom else None


def _read_metrics(path: Path) -> dict[tuple[str, str], dict[str, dict]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    results: dict[tuple[str, str], dict[str, dict]] = defaultdict(dict)
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        required = {"variant", "source", "arm", *COUNTS, *METRICS}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Missing V3 metrics columns: {sorted(required - set(reader.fieldnames or []))}")
        for row in reader:
            variant, source, arm = (row[k].strip() for k in ("variant", "source", "arm"))
            if variant not in VARIANTS or source not in SOURCES or arm not in ARMS:
                raise ValueError("Unknown variant/source/arm in V3 metrics")
            if arm in results[(variant, source)]:
                raise ValueError("Duplicate variant/source/arm")
            for k in COUNTS:
                try:
                    row[k] = int(row[k])
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid integer count: {k}") from exc
                if row[k] < 0:
                    raise ValueError(f"Negative count: {k}")
            n, benign, phish = (row[k] for k in ("n", "benign", "phish"))
            if not benign or not phish or n != benign + phish:
                raise ValueError("Invalid class totals")
            if row["tp"] + row["fn"] != phish or row["tn"] + row["fp"] != benign:
                raise ValueError("Inconsistent confusion matrix")
            bp, fbp = row["benign_with_path"], row["false_positives_benign_with_path"]
            if bp > benign or fbp > bp or fbp > row["fp"]:
                raise ValueError("Inconsistent legitimate-path counts")
            actual = {
                "recall": _ratio(row["tp"], phish),
                "fpr": _ratio(row["fp"], benign),
                "precision": _ratio(row["tp"], row["tp"] + row["fp"]),
                "fpr_benign_with_path": _ratio(fbp, bp),
            }
            p, r = actual["precision"], actual["recall"]
            actual["f1"] = 2 * p * r / (p + r) if p is not None and r is not None and p + r else 0.0
            for k, expected in actual.items():
                try:
                    observed = float(row[k]) if row[k].strip() else None
                except (ValueError, AttributeError) as exc:
                    raise ValueError(f"Invalid metric {k}") from exc
                if expected is None:
                    if observed is not None:
                        raise ValueError(f"Metric {k} must be undefined with zero denominator")
                elif observed is None or abs(observed - expected) > 1e-8:
                    raise ValueError(f"Mismatch between {k} and confusion matrix")
            results[(variant, source)][arm] = row
    expected_pairs = {(v, s) for v in VARIANTS for s in SOURCES}
    if set(results) != expected_pairs or any(set(pair) != ARMS for pair in results.values()):
        raise ValueError("Missing variant/source/arm combination")
    for (variant, source), pair in results.items():
        a, b = pair["A_original"], pair["B_enriched"]
        for k in ("n", "benign", "phish", "benign_with_path"):
            if a[k] != b[k]:
                raise ValueError(f"A/B denominators changed for {variant}/{source}: {k}")
    return results


def _read_manifest(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(path)
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    if manifest.get("kind") != "exploratory_original_train_leave_one_source_out_with_train001":
        raise ValueError("Wrong V3 experiment manifest")
    for key in ("reads_official_validation_test", "reads_pilot_holdout_labels", "models_persisted", "network_requests"):
        if manifest.get(key) is not False:
            raise ValueError(f"Unexpected V3 side effect or uncertified field: {key}")
    if set(manifest.get("source_folds", [])) != SOURCES:
        raise ValueError("Unexpected V3 folds")
    return manifest


def summarize(rows: dict[tuple[str, str], dict[str, dict]]) -> tuple[list[dict], list[dict]]:
    detailed: list[dict] = []
    summaries: list[dict] = []
    for variant in sorted(VARIANTS):
        for source in sorted(SOURCES):
            a = rows[(variant, source)]["A_original"]
            b = rows[(variant, source)]["B_enriched"]
            bp = a["benign_with_path"]
            path_a = _ratio(a["false_positives_benign_with_path"], bp)
            path_b = _ratio(b["false_positives_benign_with_path"], bp)
            detailed.append({
                "variant": variant, "source": source,
                "heldout_rows": a["n"], "benign": a["benign"], "phish": a["phish"],
                "legitimate_path_n": bp,
                "path_evidence": "absent" if bp == 0 else ("sparse" if bp < PATH_MIN_OBSERVATIONS else "observed"),
                "original_recall": _ratio(a["tp"], a["phish"]),
                "enriched_recall": _ratio(b["tp"], b["phish"]),
                "delta_recall_pp": 100 * (b["tp"] - a["tp"]) / a["phish"],
                "original_fpr": _ratio(a["fp"], a["benign"]),
                "enriched_fpr": _ratio(b["fp"], b["benign"]),
                "delta_fpr_pp": 100 * (b["fp"] - a["fp"]) / a["benign"],
                "delta_true_positives": b["tp"] - a["tp"],
                "delta_false_positives": b["fp"] - a["fp"],
                "original_path_fpr": path_a, "enriched_path_fpr": path_b,
                "delta_path_fpr_pp": 100 * (path_b - path_a) if bp else None,
            })
        fold_rows = [r for r in detailed if r["variant"] == variant]
        # Equal-fold macro: independently of fold size. These folds can reuse
        # some multi-source examples, so weighted results are NOT independent.
        summaries.append({
            "variant": variant,
            "macro_recall_original": sum(r["original_recall"] for r in fold_rows) / 4,
            "macro_recall_enriched": sum(r["enriched_recall"] for r in fold_rows) / 4,
            "macro_fpr_original": sum(r["original_fpr"] for r in fold_rows) / 4,
            "macro_fpr_enriched": sum(r["enriched_fpr"] for r in fold_rows) / 4,
            "macro_delta_fpr_pp": sum(r["delta_fpr_pp"] for r in fold_rows) / 4,
            "legitimate_path_folds_with_n_0": sum(r["path_evidence"] == "absent" for r in fold_rows),
            "legitimate_path_folds_with_n_below_100": sum(r["path_evidence"] == "sparse" for r in fold_rows),
            "legitimate_path_folds_with_n_at_least_100": sum(r["path_evidence"] == "observed" for r in fold_rows),
            "path_coverage_caveat": "Source folds overlap for multi-source URLs; sparse/absent path strata must not be interpreted as robust domain-general evidence.",
        })
    return detailed, summaries


def run(metrics: Path = DEFAULT_METRICS, manifest: Path = DEFAULT_MANIFEST,
        output_csv: Path = DEFAULT_CSV, output_json: Path = DEFAULT_JSON) -> dict:
    _read_manifest(manifest)
    detail, macro = summarize(_read_metrics(metrics))
    if output_csv.resolve() in {metrics.resolve(), manifest.resolve()} or output_json.resolve() in {metrics.resolve(), manifest.resolve()} or output_csv.resolve() == output_json.resolve():
        raise ValueError("Refusing to overwrite source reports")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(detail[0]))
        writer.writeheader()
        writer.writerows(detail)
    result = {
        "kind": "phreshphish_train001_v4_evidence_audit",
        "fold_level": detail,
        "macro_level": macro,
        "limitations": [
            "Source-provided PhreshPhish candidate labels are unverified.",
            "Original TRAIN source folds were previously used for model development.",
            "Multi-source examples may appear in multiple held-out source folds.",
            "No paired confidence interval is available from aggregate confusion matrices.",
            "A 5-example or zero-example legitimate-path stratum provides insufficient evidence for robust comparison.",
            "No official validation/test split accessed; no production readiness claim.",
        ],
        "model_trained": False, "production_modified": False, "network_requests": False,
    }
    output_json.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print("PHISHGUARD AI — PHRESHPHISH TRAIN-001 V4 EVIDENCE AUDIT")
    for row in detail:
        print(f"{row['variant']:6} {row['source']:12} Δrecall={row['delta_recall_pp']:+.2f} pp "
              f"ΔFPR={row['delta_fpr_pp']:+.2f} pp ΔTP={row['delta_true_positives']:+d} "
              f"ΔFP={row['delta_false_positives']:+d} legitimate-path n={row['legitimate_path_n']} "
              f"({row['path_evidence']})")
    print("\nReports:", output_csv, "and", output_json)
    print("No training, URLs, external requests, or model changes. Exploratory folds only.")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=DEFAULT_METRICS)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output-csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--output-json", type=Path, default=DEFAULT_JSON)
    args = parser.parse_args()
    run(args.metrics, args.manifest, args.output_csv, args.output_json)


if __name__ == "__main__":
    main()
