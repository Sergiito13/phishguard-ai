"""Read-only diversity audit for PhishGuard AI's *unverified* review queue.

Input is the local, ignored review_queue CSV produced by prepare_benign_candidates.py.
No network calls, no labels, no model fitting, no split data, no file writes.
Only aggregate statistics are printed (never URL/domain/path strings).

Run from the repository root:
  python ml/src/audit_candidate_source_diversity.py
  python ml/src/audit_candidate_source_diversity.py --input ml/data/candidate_sources/benign/review_queue.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlsplit

BASE_DIR = Path(__file__).resolve().parents[1]
LOCAL_DIRECTORY = BASE_DIR / "data" / "candidate_sources" / "benign"
DEFAULT_INPUT = LOCAL_DIRECTORY / "review_queue.csv"
REQUIRED_COLUMNS = {
    "url", "source_id", "source_reference", "license", "collected_at",
    "group_key", "review_status",
}
BLOCKED_COLUMNS = {"label", "prediction", "is_legitimate"}
LOCALE_PREFIX_RE = re.compile(r"^[a-z]{2}(?:-[a-z]{2})?$", flags=re.IGNORECASE)
MAX_INPUT_BYTES = 50_000_000
MAX_ROWS = 200_000


def locale_and_path(url: str) -> tuple[str, str, str, int]:
    """Return a heuristic locale, locale-neutral path, section and depth.

    This is not language detection: two-letter first components may be slugs.
    No URL contents are ever sent to stdout.
    """
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("Invalid candidate URL")
    if parsed.query or parsed.fragment or parsed.path in {"", "/"}:
        raise ValueError("Unexpected query, fragment, or root URL")
    pieces = [part for part in parsed.path.split("/") if part]
    if not pieces:
        raise ValueError("Missing URL path")
    locale = "_other"
    if len(pieces) > 1 and LOCALE_PREFIX_RE.fullmatch(pieces[0]):
        locale = pieces.pop(0).lower()
    if not pieces:
        raise ValueError("Missing path after locale")
    # Path comparisons are heuristics, not proof of equivalent documents.
    norm_path = "/".join(pieces)
    section = pieces[0].lower()
    return locale, norm_path, section, len(pieces)


def load_review_queue(path: Path, *, allowed_root: Path | None = None) -> list[dict[str, str]]:
    """Read *only* ignored local candidate files and reject label columns."""
    root = (allowed_root if allowed_root is not None else LOCAL_DIRECTORY).resolve()
    file = path.resolve()
    if not file.is_relative_to(root):
        raise ValueError("Input must remain inside ml/data/candidate_sources/benign/")
    if not file.is_file():
        raise FileNotFoundError(f"Review queue not found: {path}")
    if file.stat().st_size > MAX_INPUT_BYTES:
        raise ValueError("Review queue exceeds maximum input size")
    rows: list[dict[str, str]] = []
    with file.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        cols = reader.fieldnames or []
        if len(cols) != len(set(cols)) or not REQUIRED_COLUMNS.issubset(cols):
            raise ValueError("Review queue has missing or duplicate columns")
        if BLOCKED_COLUMNS.intersection(cols):
            raise ValueError("Do not audit data carrying labels or predictions")
        for number, row in enumerate(reader, 1):
            if number > MAX_ROWS:
                raise ValueError("Review queue exceeds maximum row count")
            if None in row or not all(isinstance(row[k], str) for k in REQUIRED_COLUMNS):
                raise ValueError("Malformed review queue row")
            rows.append(row)
    if not rows:
        raise ValueError("Review queue contains no candidates")
    return rows


def pct(numerator: int, denominator: int) -> float:
    return round(100.0 * numerator / denominator, 2) if denominator else 0.0


def analyze_rows(rows: list[dict[str, str]]) -> dict[str, object]:
    """Compute aggregate metrics without storing or printing raw URL identifiers."""
    if not rows:
        raise ValueError("No review queue rows to audit")
    groups: Counter[str] = Counter()
    sources: Counter[str] = Counter()
    locales: Counter[str] = Counter()
    sections: Counter[str] = Counter()
    depths: Counter[int] = Counter()
    paths_by_group: dict[tuple[str, str], set[str]] = defaultdict(set)
    rows_per_path: Counter[tuple[str, str]] = Counter()
    urls: set[str] = set()
    duplicate_urls = 0

    for row in rows:
        if not REQUIRED_COLUMNS.issubset(row):
            raise ValueError("Required candidate metadata missing")
        if row["review_status"] != "unverified":
            raise ValueError("This auditor only supports unverified review queues")
        if not row["source_id"].strip() or not row["license"].strip():
            raise ValueError("Missing source provenance")
        group = row["group_key"]
        if not group or not group.startswith(("domain:", "host:")):
            raise ValueError("Invalid or missing group key")
        url = row["url"]
        locale, path, section, depth = locale_and_path(url)
        if url in urls:
            duplicate_urls += 1
        urls.add(url)
        groups[group] += 1
        sources[row["source_id"]] += 1
        locales[locale] += 1
        sections[section] += 1
        depths[depth] += 1
        family = group, path
        paths_by_group[family].add(locale)
        rows_per_path[family] += 1

    total = len(rows)
    cross_locale_families = {
        family for family, language_set in paths_by_group.items()
        if len(language_set) > 1 and "_other" not in language_set
    }
    # Counts of potentially translated routes, not verified document duplicates.
    multi_locale_rows = sum(rows_per_path[family] for family in cross_locale_families)
    report = {
        "candidate_rows": total,
        "unverified_rows": total,
        "unique_urls": len(urls),
        "duplicate_url_rows": duplicate_urls,
        "unique_sources": len(sources),
        "unique_domain_groups": len(groups),
        "largest_domain_group_rows": max(groups.values()),
        "largest_domain_group_share_pct": pct(max(groups.values()), total),
        "largest_source_share_pct": pct(max(sources.values()), total),
        "locale_buckets": len(locales),
        "locale_distribution": dict(sorted(locales.items())),
        "unique_locale_neutral_paths": len(paths_by_group),
        "potential_multilingual_path_families": len(cross_locale_families),
        "rows_in_potential_multilingual_families": multi_locale_rows,
        "unique_route_sections": len(sections),
        "largest_route_section_share_pct": pct(max(sections.values()), total),
        "path_depth_distribution": {str(depth): count for depth, count in sorted(depths.items())},
        "label_verification_performed": False,
        "model_training_performed": False,
    }
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT,
                        help="Local, unverified review queue CSV")
    args = parser.parse_args(argv)
    try:
        rows = load_review_queue(args.input)
        report = analyze_rows(rows)
    except (ValueError, FileNotFoundError, UnicodeError, csv.Error) as exc:
        parser.error(str(exc))
    print("PHISHGUARD AI - UNVERIFIED CANDIDATE DIVERSITY AUDIT")
    print(json.dumps(report, indent=2, sort_keys=False, ensure_ascii=False))
    print("No URLs, domain names, or labels have been exported. No training has occurred.")


if __name__ == "__main__":
    main()
