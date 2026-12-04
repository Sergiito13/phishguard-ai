"""PhishGuard AI: local-only PhreshPhish TRAIN-shard candidate quality gate.

Reads CSV exports of train shards (url, label, optional date), existing domain
inventory, and historical pilot FIT/HOLDOUT group lists. Does not read original
train/validation/test data rows, visit websites, assign trusted labels, or fit
models. Private row-level candidates remain inside the git-ignored ml/data/.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

import pandas as pd

ML_DIR = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ML_DIR / "data/raw/phreshphish/train_001_metadata.csv"
DEFAULT_INVENTORY = ML_DIR / "data/processed/domain_groups.csv"
DEFAULT_PILOT = ML_DIR / "data/candidate_sources/phreshphish"
DEFAULT_OUTPUT = DEFAULT_PILOT / "train_001_review_candidates.csv"
DEFAULT_REPORT = ML_DIR / "reports/phreshphish_ingestion_001_audit.json"
RESERVED_DIAGNOSTICS = frozenset({
    "domain:astro.build", "domain:tiangolo.com", "domain:jupyter.org"
})
EXPECTED_LABELS = {"benign": 0, "phish": 1}
MAX_URL_LENGTH = 4096


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def grouping_url(raw: str) -> tuple[str, bool]:
    """Return structural inspection URL and whether HTTPS was inferred.

    This is never used for ML feature extraction, nor is the synthetic scheme
    exported in place of the input URL.
    """
    if not isinstance(raw, str) or not raw or len(raw) > MAX_URL_LENGTH:
        raise ValueError("Empty/oversized URL")
    if any(ord(c) < 32 or ord(c) == 127 for c in raw):
        raise ValueError("Control characters in URL")
    if any(c.isspace() for c in raw):
        raise ValueError("Whitespace in URL")
    low = raw.lower()
    if low.startswith(("http://", "https://")):
        return raw, False
    if raw.startswith("//"):
        return "https:" + raw, True
    if "://" in raw or raw.startswith(("/", "\\", "?", "#")):
        raise ValueError("Unsupported scheme or relative URL")
    return "https://" + raw, True


def safe_url_identity(raw: str) -> str:
    """Conservative duplicate identity: preserve scheme, www, query, fragment.

    Normalizes host case and root trailing slash ONLY. Never merges http/https,
    www/non-www, or query variations. Does not change the stored original URL.
    """
    candidate, inferred = grouping_url(raw)
    p = urlsplit(candidate)
    host = p.hostname
    _ = p.port
    if not host:
        raise ValueError("Missing host")
    # Keep userinfo, ports, etc. untouched if present; those cases are rare and
    # should never be auto-merged with simple host-only URLs.
    if "@" in p.netloc:
        return raw
    host = host.lower()
    port = f":{p.port}" if p.port is not None else ""
    path = p.path if p.path != "/" else ""
    scheme = "missing" if inferred else p.scheme.lower()
    return f"{scheme}|{host}{port}|{path}|{p.query}|{p.fragment}"


def load_group_column(path: Path, column: str = "group_key", *, strict: bool = True) -> set[str]:
    if not path.is_file():
        raise FileNotFoundError(f"Required group inventory missing: {path}")
    frame = pd.read_csv(path, usecols=[column], dtype=str, keep_default_na=False)
    if frame.empty or (strict and frame[column].eq("").any()):
        raise ValueError(f"Empty or invalid group inventory: {path}")
    groups = set(frame[column]) - {""}
    if not groups:
        raise ValueError(f"No usable groups in inventory: {path}")
    return groups


def classify_candidates(frame: pd.DataFrame, domain_group, forbidden: set[str],
                        max_per_group: int = 10) -> tuple[pd.DataFrame, dict]:
    """Validate + filter source-labeled URL rows without elevating label trust."""
    if max_per_group < 1:
        raise ValueError("max_per_group must be positive")
    if not {"url", "label"}.issubset(frame):
        raise ValueError("Expected url and label columns")
    if frame.empty:
        raise ValueError("Empty input")
    stats = Counter()
    rows = []
    for row in frame.itertuples(index=False):
        stats["total"] += 1
        raw = str(row.url).strip() if pd.notna(row.url) else ""
        label = str(row.label).strip().lower() if pd.notna(row.label) else ""
        if label not in EXPECTED_LABELS:
            stats["bad_label"] += 1
            continue
        try:
            candidate, inferred = grouping_url(raw)
            # Never resolve DNS or visit URLs. Reuse project's public suffix
            # grouping and structural validator via dependency injection.
            group = domain_group(candidate)
            p = urlsplit(candidate)
            if not group or not p.hostname:
                raise ValueError("Invalid domain")
            identity = safe_url_identity(raw)
        except (ValueError, TypeError, OverflowError):
            stats["bad_url_or_domain"] += 1
            continue
        if group in forbidden:
            stats["excluded_known_or_reserved_group"] += 1
            continue
        rows.append({
            "url": raw,
            "label": EXPECTED_LABELS[label],
            "source_label": label,
            "group_key": group,
            "has_path": bool(p.path.strip("/")),
            "scheme_inferred_for_grouping": inferred,
            "label_status": "source_provided_unverified",
            "source_shard": "phreshphish_train_001",
            "source_date": str(getattr(row, "date", "")) if pd.notna(getattr(row, "date", "")) else "",
            "_identity": identity,
        })
        stats["structurally_eligible"] += 1
    cols = ["url", "label", "source_label", "group_key", "has_path",
            "scheme_inferred_for_grouping", "label_status", "source_shard", "source_date"]
    if not rows:
        return pd.DataFrame(columns=cols), dict(stats)
    df = pd.DataFrame(rows)
    # A conflict contaminates the entire identity group, not just one row.
    conflicted = set(df.groupby("_identity")["label"].nunique().loc[lambda s: s > 1].index)
    bad = df["_identity"].isin(conflicted)
    stats["conflicting_label_rows"] = int(bad.sum())
    df = df.loc[~bad].copy()
    # Keep one representative for exact/conservatively equivalent duplicates.
    n_before = len(df)
    df = df.drop_duplicates("_identity", keep="first")
    stats["duplicate_rows_dropped"] = n_before - len(df)
    # Deterministic, order-independent per-group cap. Avoid source-order bias.
    df["_selection_hash"] = df["_identity"].map(
        lambda s: hashlib.sha256(("pg-v2-42|" + s).encode("utf-8")).hexdigest()
    )
    df = df.sort_values(["group_key", "_selection_hash", "url"], kind="stable")
    positions = df.groupby("group_key").cumcount()
    stats["over_group_limit"] = int((positions >= max_per_group).sum())
    df = df.loc[positions < max_per_group, cols].reset_index(drop=True)
    stats["candidates"] = len(df)
    stats["candidate_domains"] = int(df["group_key"].nunique())
    stats["benign"] = int(df["label"].eq(0).sum())
    stats["phish"] = int(df["label"].eq(1).sum())
    stats["benign_with_path"] = int((df["label"].eq(0) & df["has_path"]).sum())
    stats["phish_with_path"] = int((df["label"].eq(1) & df["has_path"]).sum())
    return df, dict(stats)


def run(input_path: Path, inventory: Path, pilot_dir: Path,
        output: Path, report: Path, max_per_group: int) -> dict:
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    # Strictly only one identified TRAIN shard; never use test/val here.
    if input_path.name != "train_001_metadata.csv":
        raise ValueError("Expected PhreshPhish TRAIN 001 metadata CSV only")
    # Original inventory may include structurally invalid URL rows without a group.
    original_groups = load_group_column(inventory, strict=False)
    fit_groups = load_group_column(pilot_dir / "pilot_fit.csv")
    holdout_groups = load_group_column(pilot_dir / "pilot_holdout.csv")
    if fit_groups & holdout_groups:
        raise ValueError("Historical pilot FIT/HOLDOUT groups overlap")
    forbidden = original_groups | fit_groups | holdout_groups | RESERVED_DIAGNOSTICS
    if output.resolve() in {(pilot_dir / "pilot_fit.csv").resolve(), (pilot_dir / "pilot_holdout.csv").resolve(), input_path.resolve()}:
        raise ValueError("Refusing to overwrite original input or historical pilot")
    from extract_domains import extract_domain_info  # project's PSL/grouping rules
    from validate_urls import validate_url

    def get_group(candidate: str) -> str:
        status, _ = validate_url(candidate)
        if status != "valid_structure":
            raise ValueError(f"Invalid URL structure: {status}")
        return extract_domain_info(candidate)[2]

    source = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    out, counts = classify_candidates(source, get_group, forbidden, max_per_group)
    if not out.empty and (set(out["group_key"]) & forbidden):
        raise AssertionError("Group leakage")
    if out["url"].duplicated().any():
        raise AssertionError("Duplicate URLs in candidate output")
    # Data stay private: no row-level URLs or domain names in aggregate report.
    report_data = {
        "kind": "phreshphish_train_001_unverified_candidate_preparation",
        "input_sha256": digest_file(input_path),
        "excluded_original_and_reserved_groups": True,
        "excluded_pilot_fit_and_holdout_groups": True,
        "max_per_group": max_per_group,
        "statistics": counts,
        "no_urls_visited": True,
        "label_status": "source_provided_unverified",
        "training_performed": False,
        "production_modified": False,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    report.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output, index=False, encoding="utf-8")
    report.write_text(json.dumps(report_data, indent=2, ensure_ascii=False), encoding="utf-8")
    print("PHISHGUARD AI - PHRESHPHISH TRAIN 001 CANDIDATE GATE")
    for key, value in counts.items():
        print(f"{key}: {value}")
    print(f"Private candidates: {output}")
    print(f"Aggregate report: {report}")
    print("Labels remain unverified. No training or network requests.")
    return report_data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY)
    parser.add_argument("--pilot-dir", type=Path, default=DEFAULT_PILOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT)
    parser.add_argument("--max-per-group", type=int, default=10)
    args = parser.parse_args()
    run(args.input, args.inventory, args.pilot_dir, args.output, args.report, args.max_per_group)


if __name__ == "__main__":
    main()
