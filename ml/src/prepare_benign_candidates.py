"""PhishGuard AI — read-only preparation of *unverified* benign URL candidates.

This tool is a data-quality gate, NOT a source of ground-truth labels.
It neither visits websites nor touches train/validation/test files or model artifacts.
The existing domain-group inventory is used to conservatively screen candidates
against ANY domain already represented in the original dataset, including
reserved evaluation groups. Reports contain aggregates only; an optional
review queue containing URLs stays in an ignored local data directory.
"""

from __future__ import annotations

import argparse
import re
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import pandas as pd

from extract_domains import extract_domain_info

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_INVENTORY = BASE_DIR / "data" / "processed" / "domain_groups.csv"
DEFAULT_REPORT_DIR = BASE_DIR / "reports"
DEFAULT_REVIEW_QUEUE = BASE_DIR / "data" / "candidate_sources" / "benign" / "review_queue.csv"

REQUIRED_COLUMNS = (
    "url", "source_id", "source_reference", "license", "collected_at"
)
MAX_URL_LENGTH = 2048
VALID_SOURCE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,63}$")
REPORT_FILES = {
    "overview": "benign_candidate_quality_overview.csv",
    "reasons": "benign_candidate_quality_reasons.csv",
    "sources": "benign_candidate_quality_by_source.csv",
}
REVIEW_COLUMNS = (
    "url", "source_id", "source_reference", "license", "collected_at",
    "group_key", "review_status",
)


def load_candidates(path: Path) -> pd.DataFrame:
    """Load only explicitly provided input; never infer or assign benign labels."""
    if not path.is_file():
        raise FileNotFoundError(f"Candidate input not found: {path}")
    frame = pd.read_csv(path, dtype="string", keep_default_na=False)
    if frame.empty:
        raise ValueError("Candidate input is empty")
    if not set(REQUIRED_COLUMNS).issubset(frame.columns):
        raise ValueError(f"Candidate CSV requires: {list(REQUIRED_COLUMNS)}")
    if frame.columns.duplicated().any():
        raise ValueError("Duplicate column headings")
    if any(c in frame.columns for c in ("label", "prediction", "is_legitimate")):
        raise ValueError("Do not supply presumed ground-truth labels")
    return frame[list(REQUIRED_COLUMNS)].copy()


def load_existing_groups(path: Path) -> set[str]:
    """Read only grouping keys from full existing inventory; no held-out labels."""
    if not path.is_file():
        raise FileNotFoundError(f"Domain inventory not found: {path}")
    frame = pd.read_csv(
        path, usecols=["group_key"], dtype={"group_key": "string"},
        keep_default_na=False,
    )
    if frame.empty:
        raise ValueError("Domain inventory is empty")
    return {str(value) for value in frame["group_key"] if str(value).strip()}


def valid_provenance(row: dict) -> bool:
    source = str(row["source_id"]).strip()
    license_value = str(row["license"]).strip()
    ref = str(row["source_reference"]).strip()
    collected = str(row["collected_at"]).strip()
    if not VALID_SOURCE.fullmatch(source) or not license_value or not collected:
        return False
    try:
        parsed_date = date.fromisoformat(collected)
    except ValueError:
        return False
    if parsed_date.isoformat() != collected:
        return False
    try:
        reference = urlsplit(ref)
        _ = reference.port
    except ValueError:
        return False
    return bool(
        reference.scheme == "https" and reference.hostname
        and not reference.username and not reference.password
    )


def parse_candidate_url(value: object) -> tuple[str | None, str]:
    """Return canonical duplicate-check key and validation reason.

    Fragments are not part of HTTP requests; the key intentionally ignores them.
    Paths are preserved. No DNS queries or website requests are performed.
    """
    if not isinstance(value, str):
        return None, "invalid_url"
    url = value.strip()
    if not url or len(url) > MAX_URL_LENGTH or any(c.isspace() for c in url):
        return None, "invalid_url"
    try:
        parsed = urlsplit(url)
        hostname = parsed.hostname
        port = parsed.port  # force port syntax/range validation
    except ValueError:
        return None, "invalid_url"
    if (
        parsed.scheme.lower() not in {"http", "https"}
        or not hostname or parsed.username is not None
        or parsed.password is not None
        or hostname.startswith(".") or ".." in hostname
    ):
        return None, "invalid_url"
    if parsed.path in {"", "/"}:
        return None, "root_only"
    default_port = 443 if parsed.scheme.lower() == "https" else 80
    host = hostname.lower()
    if ":" in host:  # bracket IPv6 syntax
        host = f"[{host}]"
    authority = host if port in {None, default_port} else f"{host}:{port}"
    key = urlunsplit((parsed.scheme.lower(), authority, parsed.path, parsed.query, ""))
    return key, ""


def classify_candidates(
    frame: pd.DataFrame,
    existing_groups: set[str],
    domain_extractor=extract_domain_info,
) -> pd.DataFrame:
    """Apply deterministic filtering. Suitable rows remain UNVERIFIED."""
    if not set(REQUIRED_COLUMNS).issubset(frame.columns):
        raise ValueError("Candidate columns missing")
    if frame.empty:
        raise ValueError("Candidates must not be empty")
    results = []
    seen_keys: set[str] = set()
    for row in frame[list(REQUIRED_COLUMNS)].to_dict("records"):
        reason = ""
        key, url_reason = parse_candidate_url(row["url"])
        group_key = ""
        if not valid_provenance(row):
            reason = "invalid_provenance"
        elif url_reason:
            reason = url_reason
        elif key in seen_keys:
            reason = "duplicate_candidate"
        else:
            seen_keys.add(key)
            try:
                _hostname, _domain, group_key, status = domain_extractor(key)
            except (ValueError, TypeError):
                reason = "invalid_domain_group"
            else:
                if status not in {"domain", "private_suffix_root"} or not group_key:
                    reason = "invalid_domain_group"
                elif group_key in existing_groups:
                    reason = "existing_domain_group"
        results.append({**row, "group_key": group_key if not reason else "",
                        "reason": reason or "eligible_for_review"})
    return pd.DataFrame(results)


def aggregate_reports(classified: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Aggregate-only CSV reports; never leak URL, hostname, or group identifiers."""
    if classified.empty or not {"source_id", "reason", "group_key"}.issubset(classified):
        raise ValueError("Invalid classified candidates")
    eligible = classified[classified["reason"] == "eligible_for_review"]
    overview = pd.DataFrame([{
        "input_rows": len(classified),
        "eligible_for_review": len(eligible),
        "rejected_rows": len(classified) - len(eligible),
        "eligible_domain_groups": eligible["group_key"].nunique(),
        "eligible_source_ids": eligible["source_id"].nunique(),
        "reviewed_and_confirmed_labels": 0,
    }])
    reasons = classified.groupby("reason", dropna=False).size().rename("rows").reset_index()
    grouped = classified.assign(eligible=classified["reason"].eq("eligible_for_review"))
    sources = (
        grouped.groupby("source_id", dropna=False)
        .agg(rows=("reason", "size"), eligible_for_review=("eligible", "sum"))
        .reset_index()
        .sort_values("source_id")
    )
    sources["rejected_rows"] = sources["rows"] - sources["eligible_for_review"]
    return {"overview": overview, "reasons": reasons, "sources": sources}


def save_reports(reports: dict[str, pd.DataFrame], output_dir: Path) -> None:
    if set(reports) != set(REPORT_FILES):
        raise ValueError("Unexpected report set")
    banned = {"url", "group_key", "hostname", "domain", "source_reference", "license"}
    for name, report in reports.items():
        if report.empty or banned.intersection(report.columns):
            raise ValueError(f"Unsafe or empty aggregate report: {name}")
    output_dir.mkdir(parents=True, exist_ok=True)
    for key, filename in REPORT_FILES.items():
        dest = output_dir / filename
        reports[key].to_csv(dest, index=False)
        print(f"Saved: {dest}")


def save_review_queue(classified: pd.DataFrame, destination: Path) -> int:
    """Explicit opt-in export; contains URL-level sensitive data, never commit it."""
    eligible = classified.loc[
        classified["reason"] == "eligible_for_review", list(REQUIRED_COLUMNS) + ["group_key"]
    ].copy()
    eligible["review_status"] = "unverified"
    destination.parent.mkdir(parents=True, exist_ok=True)
    eligible[list(REVIEW_COLUMNS)].to_csv(destination, index=False)
    return len(eligible)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Unverified source CSV")
    parser.add_argument("--inventory", type=Path, default=DEFAULT_INVENTORY,
                        help="Existing domain_groups.csv, all existing sources")
    parser.add_argument("--reports", type=Path, default=DEFAULT_REPORT_DIR)
    parser.add_argument("--export-review-queue", action="store_true",
                        help="Explicitly write URL-level unverified candidates locally")
    parser.add_argument("--review-queue", type=Path, default=DEFAULT_REVIEW_QUEUE)
    args = parser.parse_args(argv)

    if args.export_review_queue:
        # Never output individual URLs to reports or the repository automatically.
        expected = DEFAULT_REVIEW_QUEUE.parent.resolve()
        if args.review_queue.resolve().parent != expected:
            parser.error("The review queue must remain in ml/data/candidate_sources/benign/")

    candidates = load_candidates(args.input)
    groups = load_existing_groups(args.inventory)
    classified = classify_candidates(candidates, groups)
    reports = aggregate_reports(classified)
    save_reports(reports, args.reports)
    print("\nBENIGN CANDIDATE QUALITY AUDIT")
    print(reports["overview"].to_string(index=False))
    print("\nFILTER REASONS")
    print(reports["reasons"].to_string(index=False))
    if args.export_review_queue:
        n = save_review_queue(classified, args.review_queue)
        print(f"Saved {n} unverified URLs locally: {args.review_queue}")
    print("\nNo data has been labeled benign, added to TRAIN, or used for fitting.")


if __name__ == "__main__":
    main()
