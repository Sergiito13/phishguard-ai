"""One-shot CompPhish v4 URL benchmark: saved20 versus V16, no training or network.

CompPhish labels are source-provided, not independently verified. Original
TRAIN/VALIDATION/TEST group inventory and V13 candidate groups are excluded.
The historical TEST file is NEVER opened. Reports contain aggregates only.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

ML = Path(__file__).resolve().parents[1]
LOCAL = ML / "data" / "candidate_sources" / "v17"
MAPPING = LOCAL / "Mapping_File.xlsx"
REPORTS = ML / "reports"
BASELINE = ML / "models" / "hgb_baseline.joblib"
V16 = ML / "models" / "hgb_v16_candidate_441b0b44b81e.joblib"
INVENTORY = ML / "data" / "processed" / "domain_groups.csv"
V13_DATA = ML / "data" / "candidate_sources" / "v13" / "ealvaradob_labeled_claims.csv.gz"
V13_AUDIT = ML / "data" / "candidate_sources" / "v13" / "ealvaradob_local_audit.json"
SOURCE_URL = "https://data.mendeley.com/datasets/fmbs4kp9wz/4"
S = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
RESERVED = {"domain:angular.dev", "domain:astro.build", "domain:conda.io",
            "domain:pydantic.dev", "domain:tiangolo.com", "domain:vite.dev",
            "domain:jupyter.org"}

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def colidx(r):
    m = re.fullmatch(r"([A-Z]+)[1-9]\d*", r.upper())
    if not m:
        raise ValueError("Invalid XLSX cell coordinate")
    k = 0
    for ch in m.group(1):
        k = k * 26 + ord(ch) - 64
    return k - 1

def read_mapping(path):
    """Standard-library XLSX parser: read cells only, never evaluate macros/formulas."""
    if (path.resolve().parent != LOCAL.resolve() or path.is_symlink() or
            not path.is_file() or path.stat().st_size > 30_000_000 or
            not zipfile.is_zipfile(path)):
        raise ValueError("Expected an ordinary Mapping_File.xlsx in ignored V17 folder")
    with zipfile.ZipFile(path) as z:
        names = z.namelist()
        if (sum(i.file_size for i in z.infolist()) > 120_000_000 or
                any("vbaProject" in n or "externalLink" in n for n in names)):
            raise ValueError("Unsafe/oversized XLSX")
        shared = []
        if "xl/sharedStrings.xml" in names:
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            shared = ["".join(t.text or "" for t in node.findall(".//x:t", S))
                      for node in root.findall("x:si", S)]
        sheets = sorted(n for n in names if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n))
        for name in sheets:
            root = ET.fromstring(z.read(name))
            rows = []
            for row in root.findall(".//x:sheetData/x:row", S):
                cells = {}
                for c in row.findall("x:c", S):
                    if c.find("x:f", S) is not None:
                        raise ValueError("Formula found in mapping XLSX")
                    val = c.findtext("x:v", default="", namespaces=S)
                    typ = c.get("t", "")
                    if typ == "s":
                        val = shared[int(val)]
                    elif typ == "inlineStr":
                        val = "".join(t.text or "" for t in c.findall(".//x:t", S))
                    cells[colidx(c.get("r", ""))] = str(val).strip()
                if cells:
                    rows.append(cells)
                if len(rows) > 100_000:
                    raise ValueError("Mapping exceeds row limit")
            if not rows:
                continue
            h = {re.sub(r"[^a-z0-9]", "", v.lower()): k for k, v in rows[0].items()}
            if {"url", "label"}.issubset(h):
                return [{"url": row.get(h["url"], ""), "label": row.get(h["label"], "")}
                        for row in rows[1:]]
    raise ValueError("No sheet with URL and Label columns; inspect official Mapping_File.xlsx")

def select(rows, protected, added_groups, norm, grouper):
    if not protected or not added_groups:
        raise ValueError("Missing protected group inventories")
    counts = Counter()
    seen = {}
    conflicts = set()
    for r in rows:
        counts["input"] += 1
        value, raw_label = r.get("url", ""), r.get("label", "")
        if raw_label not in ("0", "1") or not value:
            counts["bad_schema"] += 1; continue
        if not value.lower().startswith(("https://", "http://")):
            counts["no_scheme"] += 1; continue
        try:
            x = norm(value)
            if x is None:
                counts["bad_url"] += 1; continue
            url, path, _ = x
            group = grouper(url)
        except (ValueError, TypeError, UnicodeError, OverflowError):
            counts["bad_url"] += 1; continue
        if not group or group in protected or group in added_groups or group in RESERVED:
            counts["protected_or_unresolved"] += 1; continue
        label = int(raw_label)
        if url in seen:
            if seen[url][0] != label:
                conflicts.add(url); counts["conflicting_label"] += 1
            else:
                counts["duplicate"] += 1
            continue
        seen[url] = (label, group, bool(path))
    bygroup = defaultdict(list)
    for url, (label, group, path) in seen.items():
        if url not in conflicts:
            bygroup[group].append((sha_str(url), url, label, path, group))
    out = []
    for group in sorted(bygroup):
        for _, url, label, path, g in sorted(bygroup[group])[:25]:
            out.append((url, label, path, g))
    for label in (0, 1):
        eligible = [r for r in out if r[1] == label]
        counts[f"class_{label}"] = len(eligible)
        counts[f"class_{label}_groups"] = len({r[3] for r in eligible})
        counts[f"class_{label}_with_path"] = sum(r[2] for r in eligible)
    counts["included"] = len(out)
    if any(counts[f"class_{i}"] < 50 or counts[f"class_{i}_groups"] < 25 for i in (0, 1)):
        raise ValueError(f"Too few disjoint, schemed URLs to benchmark: {dict(counts)}")
    return out, dict(counts)

def sha_str(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()

def metrics(labels, scores, paths):
    y = np.asarray(labels, dtype=int); s = np.asarray(scores, dtype=float)
    p = np.asarray(paths, dtype=bool)
    if y.shape != s.shape or y.shape != p.shape or set(y) != {0, 1} or (
            not np.isfinite(s).all()) or ((s < 0) | (s > 1)).any():
        raise ValueError("Invalid evaluation data")
    hit = s >= 0.5
    tp = int(((y == 1) & hit).sum()); fn = int(((y == 1) & ~hit).sum())
    fp = int(((y == 0) & hit).sum()); tn = int(((y == 0) & ~hit).sum())
    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn)
    fpr = fp / (fp + tn)
    f1 = 2*precision*recall/(precision+recall) if precision+recall else 0
    path_mask = (y == 0) & p
    n = int(path_mask.sum()); path_fp = int((path_mask & hit).sum())
    return {"n": len(y), "benign": int((y==0).sum()), "phishing": int((y==1).sum()),
            "tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "f1": f1, "recall": recall, "fpr": fpr, "precision": precision,
            "benign_path_n": n, "benign_path_fp": path_fp,
            "benign_path_fpr": path_fp/n if n >= 100 else None}

def preflight():
    for path in (MAPPING, BASELINE, V16, INVENTORY, V13_DATA, V13_AUDIT):
        if not path.is_file():
            raise FileNotFoundError(f"Missing: {path}")
        print(f"Present: {path.relative_to(ML)}")
    print("Preflight passed. No source/TEST rows scored.")

def evaluate():
    from stage_large_scale_corpus_v10 import load_group_inventory, normalize_url, default_grouper
    from experiment_v13_external_enrichment import load_prepared
    from extract_features import FEATURE_COLUMNS, extract_url_features
    from predict_url import load_model
    from evaluate_model_candidates import score_model
    import joblib

    preflight()
    rows = read_mapping(MAPPING)
    v13_rows, _ = load_prepared(V13_DATA, V13_AUDIT)
    chosen, counts = select(rows, load_group_inventory(INVENTORY),
                            {row["group_key"] for row in v13_rows},
                            normalize_url, default_grouper)
    baseline = load_model()
    v16 = joblib.load(V16)  # Only project-created, trusted artifact.
    if (v16.get("model_version") != "v16-candidate-experimental" or
            v16.get("feature_columns") != FEATURE_COLUMNS or
            v16.get("threshold") != 0.5 or v16.get("production_ready") is not False):
        raise ValueError("V16 artifact contract mismatch")
    if baseline.get("feature_columns") != FEATURE_COLUMNS or baseline.get("threshold") != 0.5:
        raise ValueError("Baseline artifact contract mismatch")
    a, b = [], []
    for start in range(0, len(chosen), 256):
        batch = chosen[start:start+256]
        X = np.array([[f[col] for col in FEATURE_COLUMNS]
                      for f in (extract_url_features(row[0]) for row in batch)], dtype=float)
        if not np.isfinite(X).all():
            raise ValueError("Nonfinite extracted features")
        a.extend(score_model(baseline["model"], X).tolist())
        b.extend(score_model(v16["model"], X).tolist())
    y = [r[1] for r in chosen]; paths = [r[2] for r in chosen]
    old = metrics(y, a, paths); new = metrics(y, b, paths)
    both_paths = old["benign_path_fpr"] is not None and new["benign_path_fpr"] is not None
    gates = {"benign_path_support": bool(both_paths),
             "benign_path_fpr_down_2pp": bool(both_paths and new["benign_path_fpr"] <= old["benign_path_fpr"] - .02),
             "recall_loss_le_0p5pp": bool(new["recall"] >= old["recall"]-.005),
             "f1_loss_le_0p5pp": bool(new["f1"] >= old["f1"]-.005),
             "fpr_not_worse_0p5pp": bool(new["fpr"] <= old["fpr"]+.005)}
    summaries = [{"arm": "saved_20", **old}, {"arm": "v16_20", **new}]
    print("\nV17 — CompPhish external group-isolated benchmark (SOURCE CLAIMS, not verified truth)")
    print("Input:", counts)
    for row in summaries:
        print(f"{row['arm']:<10} F1={row['f1']:.4f} recall={row['recall']:.4f} "
              f"FPR={row['fpr']:.4f} benign_path_FPR={row['benign_path_fpr']}")
    print("Frozen exploratory criteria:", gates)
    print("TEST not opened; no model training; no network; no production changes.")

    hashes = {"mapping": sha(MAPPING), "baseline": sha(BASELINE), "v16": sha(V16),
              "inventory": sha(INVENTORY), "v13": sha(V13_DATA)}
    digest = sha_str(json.dumps(hashes, sort_keys=True))[:12]
    base = REPORTS / f"v17_compphish_{digest}"
    files = [Path(f"{base}_summary.csv"), Path(f"{base}_counts.csv"),
             Path(f"{base}_manifest.json")]
    if any(p.exists() or Path(f"{p}.partial").exists() for p in files):
        raise FileExistsError("V17 reports already exist; do not overwrite")
    REPORTS.mkdir(exist_ok=True, parents=True)
    manifest = {"kind": "v17_compphish_external", "source": SOURCE_URL,
                "time_utc": datetime.now(timezone.utc).isoformat(),
                "source_claimed_label_not_verified": True,
                "source_license_according_to_provider": "CC BY 4.0; upstream attribution review required",
                "hashes": hashes, "counts": counts, "gates": gates,
                "passes_exploratory_gates": bool(all(gates.values())),
                "no_test_or_validation_rows_read": True, "model_saved": False,
                "production_modified": False, "network_used": False,
                "warning": "Not independent ground truth or production approval; same upstream phishing feeds may recur in original sources."}
    try:
        for file, records in ((files[0], summaries), (files[1], [{"name": k, "count": v} for k, v in sorted(counts.items())])):
            with Path(f"{file}.partial").open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(records[0]))
                w.writeheader(); w.writerows(records)
        Path(f"{files[2]}.partial").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
        for file in files: Path(f"{file}.partial").replace(file)
    except Exception:
        for file in files: file.unlink(missing_ok=True)
        raise
    finally:
        for file in files: Path(f"{file}.partial").unlink(missing_ok=True)
    for file in files: print("Aggregate report:", file)

def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument("--preflight", action="store_true")
    group.add_argument("--evaluate", action="store_true")
    args = cli.parse_args(argv)
    if args.preflight: preflight()
    else: evaluate()

if __name__ == "__main__":
    main()
