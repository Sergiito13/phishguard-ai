"""PhishGuard AI V6: TRAIN / existing VALIDATION / PhreshPhish protocol audit.

This is a leakage and coverage gate before preparing a *new*, independent
benchmark. The original validation split and source folds have already been
used for development and are NOT independent model-selection evidence.

Only reads group keys, source memberships, labels, and structural path metadata
from TRAIN/VALIDATION; only reads the same metadata from unverified candidates.
Never opens test.csv, never loads raw URLs, never trains or deploys models,
never performs network requests, and exports aggregate reports only.
"""

from __future__ import annotations

import hashlib
import json
import numpy as np
from pathlib import Path

import pandas as pd

ML_DIR = Path(__file__).resolve().parents[1]
TRAIN = ML_DIR / "data" / "splits" / "v2" / "train.csv"
VALIDATION = ML_DIR / "data" / "splits" / "v2" / "validation.csv"
TEST = ML_DIR / "data" / "splits" / "v2" / "test.csv"  # Presence check ONLY; never opened.
CANDIDATES = ML_DIR / "data" / "candidate_sources" / "phreshphish" / "train_001_review_candidates.csv"
REPORT_DIR = ML_DIR / "reports"
REPORT_CSV = "model_validation_protocol_v6_coverage.csv"
REPORT_JSON = "model_validation_protocol_v6_manifest.json"
SOURCES = ("legitphish", "phiusiil", "phishbd", "url_phish")
SPLIT_COLUMNS = ("sources", "label", "group_key", "v2_path_length")
CANDIDATE_COLUMNS = ("label", "group_key", "has_path", "label_status")
UNVERIFIED = "source_provided_unverified"
FORBIDDEN_EXPORT = frozenset({"url", "urls", "hostname", "domain", "group_key", "sources", "raw_url"})


def digest(path: Path) -> str:
    """Fingerprint TRAIN/VALIDATION only. Never call with TEST."""
    if path.resolve() == TEST.resolve():
        raise ValueError("Refusing to hash the official test split")
    h = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_split(path: Path) -> pd.DataFrame:
    if path.resolve() == TEST.resolve():
        raise ValueError("Refusing to read the official test split")
    if not path.is_file():
        raise FileNotFoundError(f"Missing TRAIN/VALIDATION split: {path}")
    frame = pd.read_csv(
        path,
        usecols=list(SPLIT_COLUMNS),
        dtype={"sources": "string", "group_key": "string"},
        keep_default_na=False,
    )
    validate_split(frame)
    return frame


def validate_split(frame: pd.DataFrame) -> None:
    if frame.empty or frame.columns.duplicated().any():
        raise ValueError("Empty or duplicate-column split")
    if not set(SPLIT_COLUMNS).issubset(frame):
        raise ValueError("Missing split metadata")
    if not frame["label"].isin((0, 1)).all() or set(frame["label"].unique()) != {0, 1}:
        raise ValueError("Split requires binary labels with both classes")
    if frame["group_key"].isna().any() or frame["group_key"].astype(str).str.strip().eq("").any():
        raise ValueError("Split contains empty domain groups")
    if frame["sources"].isna().any() or frame["sources"].astype(str).str.strip().eq("").any():
        raise ValueError("Split contains missing source memberships")
    for value in frame["sources"].unique():
        members = str(value).split("|")
        if len(set(members)) != len(members) or any(m not in SOURCES for m in members):
            raise ValueError("Invalid source membership")
    length = pd.to_numeric(frame["v2_path_length"], errors="coerce")
    if length.isna().any() or not np.isfinite(length.to_numpy(dtype=float)).all() or (length < 0).any():
        raise ValueError("Invalid path lengths")


def read_candidates(path: Path) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"Missing V2 prepared PhreshPhish candidates: {path}")
    frame = pd.read_csv(path, usecols=list(CANDIDATE_COLUMNS),
                        dtype={"group_key": "string", "has_path": "string", "label_status": "string"},
                        keep_default_na=False)
    return validate_candidates(frame)


def validate_candidates(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or frame.columns.duplicated().any() or not set(CANDIDATE_COLUMNS).issubset(frame):
        raise ValueError("Missing candidate metadata")
    if not frame["label"].isin((0, 1)).all() or set(frame["label"].unique()) != {0, 1}:
        raise ValueError("Candidates require two binary classes")
    if frame["group_key"].isna().any() or frame["group_key"].astype(str).str.strip().eq("").any():
        raise ValueError("Empty candidate group key")
    if not frame["label_status"].eq(UNVERIFIED).all():
        raise ValueError("Unexpected candidate label verification status")
    flag = frame["has_path"].astype(str).str.lower()
    if not flag.isin(("true", "false", "1", "0")).all():
        raise ValueError("Invalid candidate path flags")
    safe = frame.copy()
    safe["has_path"] = flag.isin(("true", "1"))
    return safe


def make_reports(train: pd.DataFrame, validation: pd.DataFrame,
                 candidates: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    validate_split(train)
    validate_split(validation)
    candidates = validate_candidates(candidates)
    sets = {"train": set(train["group_key"]),
            "validation": set(validation["group_key"]),
            "candidate_unverified": set(candidates["group_key"])}
    pairs = (("train", "validation"), ("train", "candidate_unverified"),
             ("validation", "candidate_unverified"))
    overlaps = {f"{a}_vs_{b}": len(sets[a] & sets[b]) for a, b in pairs}
    if any(overlaps.values()):
        raise ValueError(f"Domain-group leakage across splits/candidates: {overlaps}")
    rows = []
    for split, frame in (("train", train), ("validation", validation)):
        members = frame["sources"].str.split("|", regex=False)
        has_path = pd.to_numeric(frame["v2_path_length"]) > 0
        for source in SOURCES:
            source_mask = members.apply(lambda group: source in group)
            if not source_mask.any():
                raise ValueError(f"Source absent: {source} in {split}")
            for label in (0, 1):
                subset = frame.loc[source_mask & frame["label"].eq(label)]
                if subset.empty:
                    raise ValueError(f"Missing class coverage: {source}/{label} in {split}")
                with_path = int(has_path.loc[subset.index].sum())
                rows.append({"split": split, "source": source, "label": label,
                             "rows": len(subset), "domain_groups": subset["group_key"].nunique(),
                             "rows_with_path": with_path,
                             "path_fraction": with_path / len(subset),
                             "path_support": "sparse" if with_path < 100 else "observed"})
    for label in (0, 1):
        subset = candidates.loc[candidates["label"].eq(label)]
        with_path = int(subset["has_path"].sum())
        rows.append({"split": "candidate_unverified", "source": "phreshphish_train_001",
                     "label": label, "rows": len(subset),
                     "domain_groups": subset["group_key"].nunique(),
                     "rows_with_path": with_path,
                     "path_fraction": with_path / len(subset),
                     "path_support": "sparse" if with_path < 100 else "observed"})
    report = pd.DataFrame(rows)
    if report.empty or FORBIDDEN_EXPORT & set(report.columns):
        raise ValueError("Sensitive fields in coverage report")
    manifest = {
        "kind": "phishguard_model_validation_protocol_v6",
        "status": "pre-independent-benchmark_audit_only",
        "source_folds_previously_used_for_development": True,
        "existing_validation_previously_used_for_development": True,
        "phreshphish_labels_verified": False,
        "test_split_opened": False,
        "test_labels_read": False,
        "production_model_modified": False,
        "models_trained": False,
        "network_requests": False,
        "overlap_counts": overlaps,
        "rows": {"train": len(train), "validation": len(validation),
                 "candidate_unverified": len(candidates)},
        "domain_groups": {name: len(groups) for name, groups in sets.items()},
        "coverage_caveat": "Source memberships may overlap; source-level rows must not be added together.",
        "sparse_path_support_threshold_rows": 100,
        "limitations": [
            "TRAIN/VALIDATION group isolation does not prove TEST isolation because TEST was not opened.",
            "Existing VALIDATION and TRAIN-held-out folds have informed prior work and are not fresh independent evidence.",
            "PhreshPhish candidate labels are unverified, and candidate fit must not be promoted automatically.",
        ],
        "next_gate": "Prepare a NEW source/temporal independent benchmark with trusted labels and frozen provenance before model promotion.",
    }
    return report, manifest


def write_reports(report: pd.DataFrame, manifest: dict, directory: Path) -> tuple[Path, Path]:
    if report.empty or FORBIDDEN_EXPORT & set(report.columns):
        raise ValueError("Refusing sensitive or empty report")
    csv_path = directory / REPORT_CSV
    json_path = directory / REPORT_JSON
    protected = {TRAIN.resolve(), VALIDATION.resolve(), TEST.resolve(), CANDIDATES.resolve()}
    if csv_path.resolve() in protected or json_path.resolve() in protected:
        raise ValueError("Refusing to overwrite an input split or candidates")
    if not (manifest.get("test_split_opened") is False and
            manifest.get("test_labels_read") is False and
            manifest.get("production_model_modified") is False):
        raise ValueError("Unsafe protocol audit manifest")
    directory.mkdir(parents=True, exist_ok=True)
    report.to_csv(csv_path, index=False)
    json_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return csv_path, json_path


def run() -> None:
    print("PHISHGUARD AI — MODEL VALIDATION V6 PROTOCOL AUDIT")
    print("TRAIN + existing VALIDATION metadata only; official TEST is not opened.\n")
    train, validation = read_split(TRAIN), read_split(VALIDATION)
    candidates = read_candidates(CANDIDATES)
    report, manifest = make_reports(train, validation, candidates)
    # Record hashes only for inputs we intentionally opened.
    manifest["sha256"] = {"train": digest(TRAIN), "validation": digest(VALIDATION),
                          "candidate_unverified": digest(CANDIDATES)}
    # Check that test exists, without opening it or deriving a hash.
    manifest["official_test_present_not_opened"] = TEST.is_file()
    saved = write_reports(report, manifest, REPORT_DIR)
    print(report.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\nGroup isolation: PASS (TRAIN vs VALIDATION vs candidate groups)")
    print(f"Official test present (not opened): {TEST.is_file()}")
    print("New independent benchmark still required; previously used folds are exploratory.")
    print("Reports:", *saved, sep="\n  ")


if __name__ == "__main__":
    run()
